from pathlib import Path

from ml.dataset.images import inspect_image

from .conftest import pattern_image, save_image


def test_valid_image(tmp_path: Path, settings):
    path = save_image(tmp_path / "ok.png", pattern_image(1, (320, 240)))
    info = inspect_image(path, settings)
    assert info.readable and info.error is None
    assert (info.width, info.height) == (320, 240)
    assert info.pil_format == "PNG"
    assert len(info.sha256) == 64
    assert info.phash_variants.shape == (8, 8)  # 8 transformasi dihedral, 64 bit


def test_corrupt_random_bytes(tmp_path: Path, settings):
    path = tmp_path / "bad.jpg"
    path.write_bytes(b"\x00\x01 bukan gambar sama sekali" * 10)
    info = inspect_image(path, settings)
    assert not info.readable
    assert info.error.startswith("corrupt")
    assert info.sha256  # checksum tetap dihitung untuk deteksi duplikat


def test_truncated_jpeg_detected(tmp_path: Path, settings):
    full = save_image(tmp_path / "full.jpg", pattern_image(2, (400, 400)), quality=90)
    data = full.read_bytes()
    truncated = tmp_path / "trunc.jpg"
    truncated.write_bytes(data[: len(data) // 2])
    info = inspect_image(truncated, settings)
    assert not info.readable and info.error.startswith("corrupt")


def test_unsupported_format(tmp_path: Path, settings):
    path = save_image(tmp_path / "anim.gif", pattern_image(3))
    info = inspect_image(path, settings)
    assert not info.readable
    assert info.error.startswith("unsupported_format")


def test_extension_mismatch_warning(tmp_path: Path, settings):
    path = save_image(tmp_path / "actually_png.jpg", pattern_image(4), fmt="PNG")
    info = inspect_image(path, settings)
    assert info.readable
    assert any(code == "extension_format_mismatch" for code, _ in info.warnings)


def test_empty_file_is_corrupt(tmp_path: Path, settings):
    path = tmp_path / "empty.png"
    path.write_bytes(b"")
    info = inspect_image(path, settings)
    assert not info.readable and info.error.startswith("corrupt")
