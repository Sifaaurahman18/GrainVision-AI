"""Inspeksi satu file gambar: format, dimensi, kerusakan, SHA-256, perceptual hash.

Setiap gambar dibuka satu per satu lalu ditutup, sehingga pemakaian RAM tetap kecil
berapapun ukuran dataset.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image, UnidentifiedImageError

from .common import sha256_file
from .config import AuditSettings

# 8 transformasi dihedral: rotasi 0/90/180/270 dan versi cerminnya.
# Roboflow sering membuat augmentasi berupa flip/rotasi 90 derajat.
_DIHEDRAL = (
    None,
    Image.Transpose.ROTATE_90,
    Image.Transpose.ROTATE_180,
    Image.Transpose.ROTATE_270,
    Image.Transpose.FLIP_LEFT_RIGHT,
    Image.Transpose.FLIP_TOP_BOTTOM,
    Image.Transpose.TRANSPOSE,
    Image.Transpose.TRANSVERSE,
)

_EXT_TO_FORMAT = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".bmp": "BMP", ".webp": "WEBP", ".tif": "TIFF", ".tiff": "TIFF"}


@dataclass
class ImageInfo:
    file_size: int
    sha256: str
    readable: bool = False
    pil_format: str | None = None
    width: int | None = None
    height: int | None = None
    error: str | None = None
    phash: np.ndarray | None = None  # uint8 packed bits, shape (nbytes,)
    phash_variants: np.ndarray | None = None  # shape (V, nbytes)
    warnings: list[tuple[str, str]] = field(default_factory=list)

    @property
    def phash_hex(self) -> str | None:
        return None if self.phash is None else self.phash.tobytes().hex()


def _packed_phash(img: Image.Image, hash_size: int) -> np.ndarray:
    bits = imagehash.phash(img, hash_size=hash_size).hash.flatten()
    return np.packbits(bits)


def inspect_image(path: Path, settings: AuditSettings) -> ImageInfo:
    info = ImageInfo(file_size=path.stat().st_size, sha256=sha256_file(path))
    ext = path.suffix.lower()
    if ext not in settings.image_extensions:
        info.error = f"unsupported_format: ekstensi '{ext or '(tanpa ekstensi)'}' tidak didukung"
        return info

    Image.MAX_IMAGE_PIXELS = settings.max_image_pixels
    try:
        with Image.open(path) as im:
            info.pil_format = im.format
            info.width, info.height = im.size
            im.verify()  # harus dipanggil langsung setelah open
        with Image.open(path) as im:
            im.load()  # memaksa decode penuh -> mendeteksi file terpotong
            orientation = im.getexif().get(0x0112)
            gray = im.convert("L")
    except Image.DecompressionBombError as exc:
        info.error = f"too_large: {exc}"
        return info
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        info.error = f"corrupt: {type(exc).__name__}: {exc}"
        return info

    info.readable = True
    expected = _EXT_TO_FORMAT.get(ext)
    if expected and info.pil_format and expected != info.pil_format:
        info.warnings.append(("extension_format_mismatch", f"Ekstensi {ext} tetapi isi file {info.pil_format}"))
    if orientation not in (None, 1):
        info.warnings.append(
            ("exif_orientation", f"EXIF orientation={orientation}; posisi bbox bisa tidak sesuai jika viewer memutar gambar")
        )
    if info.width < 32 or info.height < 32:
        info.warnings.append(("very_small_image", f"Ukuran {info.width}x{info.height} px"))

    gray.thumbnail((512, 512))  # mempercepat 8 varian hash; pHash tetap me-resize ke ukuran kecil
    transforms = _DIHEDRAL if settings.phash_dihedral else (None,)
    variants = [_packed_phash(gray if t is None else gray.transpose(t), settings.phash_hash_size) for t in transforms]
    info.phash = variants[0]
    info.phash_variants = np.stack(variants)
    return info
