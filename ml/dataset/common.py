"""Utilitas bersama untuk pipeline dataset GrainVision AI."""

from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "config"
DATA_DIR = PROJECT_ROOT / "data"
EXTERNAL_DIR = DATA_DIR / "external"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SPLITS_DIR = DATA_DIR / "splits"
REPORTS_DIR = PROJECT_ROOT / "reports"

MANIFEST_NAME = "_grainvision_source.json"
TOOL_VERSION = "0.5.0"

# File yang tidak pernah dianggap sebagai gambar saat memindai folder dataset.
META_EXTENSIONS = {".txt", ".json", ".yaml", ".yml", ".xml", ".md", ".csv", ".zip"}
IGNORED_NAMES = {".DS_Store", "Thumbs.db", MANIFEST_NAME, ".gitkeep"}
IGNORED_DIRS = {"__MACOSX", ".git"}


class DatasetError(Exception):
    """Error yang ditampilkan ke pengguna sebagai pesan jelas (tanpa traceback)."""


def source_slug(source_id: str) -> str:
    """'workspace/project' -> 'workspace__project' (aman untuk nama folder)."""
    return source_id.replace("/", "__")


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """SHA-256 dibaca bertahap per 1 MiB agar tidak memuat file utuh ke RAM."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise DatasetError(f"File konfigurasi tidak ditemukan: {path}")
    with open(path, encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise DatasetError(f"Isi {path} harus berupa mapping YAML.")
    return data


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False, default=str)
        handle.write("\n")


def read_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def write_csv(path: Path, fieldnames: list[str], rows: Iterable[dict[str, Any]]) -> int:
    """Tulis CSV dengan header tetap. Mengembalikan jumlah baris data."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in fieldnames})
            count += 1
    return count


def iter_files(root: Path) -> Iterable[Path]:
    """Semua file di bawah root (urut, deterministik), melewati folder/file sistem."""
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(root).parts
        if any(part in IGNORED_DIRS for part in rel_parts):
            continue
        if path.name in IGNORED_NAMES or path.name.startswith("._"):
            continue
        yield path


def rel_posix(path: Path, base: Path) -> str:
    return path.relative_to(base).as_posix()
