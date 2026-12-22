"""Akuisisi dataset: impor manual (ZIP / folder) dan unduhan via Roboflow SDK.

Setiap dataset disimpan di data/external/<slug>/v<versi>/ dengan manifest
_grainvision_source.json yang mencatat sumber, versi, metode, lisensi, dan checksum.
API key TIDAK PERNAH dicetak atau ditulis ke manifest/laporan.
"""

from __future__ import annotations

import os
import re
import shutil
import stat
import zipfile
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import Any

from .audit import parse_export_readme
from .common import EXTERNAL_DIR, MANIFEST_NAME, PROJECT_ROOT, TOOL_VERSION, DatasetError, sha256_file, utc_now_iso, write_json
from .config import ImportSettings, SourceConfig
from .readers import detect_format

API_KEY_ENV = "ROBOFLOW_API_KEY"
_VERSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,40}$")

MANUAL_DOWNLOAD_HELP = """Cara unduh manual:
  1. Buka {url} di browser (login akun Roboflow gratis bila diminta).
  2. Pilih tab Dataset -> pilih versi (utamakan versi TANPA augmentasi) -> Download Dataset.
  3. Format: "COCO" (disarankan) atau "YOLOv8"; pilih "Download zip to computer".
  4. Simpan ZIP ke data/raw/roboflow/ lalu jalankan:
     python -m ml.dataset import-zip --source {source_id} --version <nomor-versi> --zip data/raw/roboflow/<nama>.zip"""


def _target_dir(source: SourceConfig, version: str, external_dir: Path) -> Path:
    if not _VERSION_RE.match(version):
        raise DatasetError(f"Label versi '{version}' tidak valid (huruf/angka/._- saja).")
    target = external_dir / source.slug / f"v{version}"
    if target.exists() and any(target.iterdir()):
        raise DatasetError(
            f"{target} sudah berisi data. Data lama tidak ditimpa; gunakan label versi lain "
            "atau hapus folder itu secara manual jika memang ingin mengganti."
        )
    return target


def _write_manifest(target: Path, source: SourceConfig, version: str, method: str, fmt: str, extra: dict[str, Any]) -> dict[str, Any]:
    readme = parse_export_readme(target)
    manifest = {
        "source_id": source.id,
        "version": version,
        "method": method,
        "format": fmt,
        "imported_at": utc_now_iso(),
        "tool_version": TOOL_VERSION,
        "url": source.url,
        "license_config": source.license,
        "license_verified": source.license_verified,
        "attribution": source.attribution,
        "license_export_readme": readme.get("license"),
        "augmentation_applied_per_readme": readme.get("augmentation_applied"),
        "declared_images_per_readme": readme.get("declared_images"),
        **extra,
    }
    write_json(target / MANIFEST_NAME, manifest)
    return manifest


def _finalize(partial: Path, target: Path, source: SourceConfig, version: str, method: str, fmt_hint: str, extra: dict[str, Any]) -> dict[str, Any]:
    fmt = detect_format(partial) if fmt_hint == "auto" else fmt_hint
    if fmt == "empty":
        raise DatasetError("Hasil impor tidak berisi file. Tidak dianggap berhasil.")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        target.rmdir()  # dijamin kosong oleh _target_dir
    partial.rename(target)
    return _write_manifest(target, source, version, method, fmt, extra)


def _safe_members(zf: zipfile.ZipFile, settings: ImportSettings) -> list[zipfile.ZipInfo]:
    members = [m for m in zf.infolist() if not m.is_dir()]
    if len(members) > settings.max_zip_members:
        raise DatasetError(f"ZIP berisi {len(members)} file, melebihi batas {settings.max_zip_members}.")
    total = sum(m.file_size for m in members)
    if total > settings.max_zip_uncompressed_bytes:
        raise DatasetError(f"Ukuran ZIP setelah ekstrak {total / 1e9:.2f} GB melebihi batas konfigurasi.")
    safe = []
    for m in members:
        name = PurePosixPath(m.filename.replace("\\", "/"))
        if name.is_absolute() or ".." in name.parts or (name.parts and ":" in name.parts[0]):
            raise DatasetError(f"ZIP ditolak: path berbahaya '{m.filename}'.")
        if stat.S_ISLNK(m.external_attr >> 16):
            raise DatasetError(f"ZIP ditolak: berisi symlink '{m.filename}'.")
        if name.parts and name.parts[0] == "__MACOSX":
            continue
        safe.append(m)
    return safe


def import_zip(
    source: SourceConfig,
    zip_path: Path,
    version: str,
    settings: ImportSettings,
    fmt: str = "auto",
    external_dir: Path = EXTERNAL_DIR,
) -> dict[str, Any]:
    zip_path = Path(zip_path)
    if not zip_path.is_file():
        raise DatasetError(f"File ZIP tidak ditemukan: {zip_path}")
    if not zipfile.is_zipfile(zip_path):
        raise DatasetError(f"{zip_path} bukan file ZIP yang valid.")
    target = _target_dir(source, version, external_dir)
    partial = target.with_name(target.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)  # sisa impor gagal milik tool ini sendiri
    partial.mkdir(parents=True)
    try:
        with zipfile.ZipFile(zip_path) as zf:
            members = _safe_members(zf, settings)
            for m in members:
                dest = partial / PurePosixPath(m.filename.replace("\\", "/"))
                dest.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(m) as src, open(dest, "wb") as out:
                    shutil.copyfileobj(src, out, length=1 << 20)
        # ZIP yang membungkus semuanya dalam satu folder tunggal -> ratakan satu level.
        children = [p for p in partial.iterdir() if p.name != "__MACOSX"]
        if len(children) == 1 and children[0].is_dir():
            inner = children[0]
            for child in inner.iterdir():
                child.rename(partial / child.name)
            inner.rmdir()
        try:
            zip_display = str(zip_path.resolve().relative_to(PROJECT_ROOT))
        except ValueError:
            zip_display = zip_path.name
        return _finalize(partial, target, source, version, "manual_zip", fmt, {
            "zip_file": zip_display,
            "zip_sha256": sha256_file(zip_path),
            "zip_size_bytes": zip_path.stat().st_size,
            "zip_members": len(members),
        })
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise


def import_dir(
    source: SourceConfig,
    folder: Path,
    version: str,
    fmt: str = "auto",
    external_dir: Path = EXTERNAL_DIR,
) -> dict[str, Any]:
    """Salin folder dataset yang sudah diekstrak (data asli tidak diubah)."""
    folder = Path(folder)
    if not folder.is_dir():
        raise DatasetError(f"Folder tidak ditemukan: {folder}")
    target = _target_dir(source, version, external_dir)
    partial = target.with_name(target.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)
    try:
        shutil.copytree(folder, partial, symlinks=False, ignore=shutil.ignore_patterns(".DS_Store", "__MACOSX"))
        return _finalize(partial, target, source, version, "manual_dir", fmt, {"copied_from": folder.name})
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise


# ------------------------------------------------------------------ Roboflow API

class AccessDeniedError(DatasetError):
    pass


def _redact(text: str, secret: str) -> str:
    return text.replace(secret, "***") if secret else text


def classify_error(exc: BaseException, secret: str) -> DatasetError:
    status = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
    message = _redact(str(exc), secret)
    lowered = message.lower()
    if status == 403 or "403" in lowered or "forbidden" in lowered:
        return AccessDeniedError(
            "Roboflow menolak akses (HTTP 403). Dataset mungkin privat, dihapus, atau API key tidak berhak. "
            "Unduhan DIHENTIKAN tanpa retry; tidak ada dataset yang tersimpan. Coba metode manual lewat browser."
        )
    if status == 401 or "401" in lowered or "unauthorized" in lowered or "api key" in lowered:
        return DatasetError("API key Roboflow ditolak (401/unauthorized). Periksa ROBOFLOW_API_KEY di .env.")
    if status == 404 or "404" in lowered or "not found" in lowered or "not available" in lowered or "does not exist" in lowered:
        return DatasetError(f"Proyek/versi tidak ditemukan di Roboflow: {message}")
    return DatasetError(f"Unduhan Roboflow gagal ({type(exc).__name__}): {message}")


def _default_client_factory(api_key: str):
    try:
        from roboflow import Roboflow  # import lambat: paket besar, hanya saat dibutuhkan
    except ImportError as exc:
        raise DatasetError("Paket 'roboflow' belum terpasang. Jalankan: pip install roboflow") from exc
    return Roboflow(api_key=api_key)


def download_roboflow(
    source: SourceConfig,
    version: str,
    export_format: str = "coco",
    external_dir: Path = EXTERNAL_DIR,
    client_factory: Callable[[str], Any] = _default_client_factory,
    env_file: Path | None = PROJECT_ROOT / ".env",
) -> dict[str, Any]:
    if not (source.roboflow_workspace and source.roboflow_project):
        raise DatasetError(f"{source.id}: 'roboflow.workspace' dan 'roboflow.project' belum diisi di config.")
    if not str(version).isdigit():
        raise DatasetError("Versi Roboflow harus berupa angka (lihat tab Versions di halaman dataset).")
    if env_file and env_file.exists():
        from dotenv import load_dotenv

        load_dotenv(env_file, override=False)  # hanya memuat ke environment, tidak mencetak apa pun
    api_key = (os.environ.get(API_KEY_ENV) or "").strip()
    if not api_key:
        raise DatasetError(
            f"{API_KEY_ENV} belum diisi. API key tidak wajib: gunakan metode manual.\n"
            + MANUAL_DOWNLOAD_HELP.format(url=source.url, source_id=source.id)
        )
    fmt_map = {"coco": "coco", "yolo": "yolov8", "yolov8": "yolov8"}
    if export_format not in fmt_map:
        raise DatasetError("Format unduhan harus 'coco' atau 'yolov8'.")
    target = _target_dir(source, str(version), external_dir)
    partial = target.with_name(target.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)
    try:
        try:
            client = client_factory(api_key)
            project = client.workspace(source.roboflow_workspace).project(source.roboflow_project)
            project.version(int(version)).download(fmt_map[export_format], location=str(partial), overwrite=True)
        except DatasetError:
            raise
        except Exception as exc:  # SDK melempar RuntimeError/HTTPError/RoboflowError dengan teks bebas
            raise classify_error(exc, api_key) from None
        if not partial.exists() or not any(p.is_file() for p in partial.rglob("*")):
            raise DatasetError("Roboflow tidak mengembalikan file apa pun. Unduhan TIDAK dianggap berhasil.")
        sdk_version = None
        try:
            from importlib.metadata import version as pkg_version

            sdk_version = pkg_version("roboflow")
        except Exception:
            pass
        return _finalize(partial, target, source, str(version), "roboflow_api", "auto", {
            "roboflow_export_format": fmt_map[export_format],
            "roboflow_sdk_version": sdk_version,
        })
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
