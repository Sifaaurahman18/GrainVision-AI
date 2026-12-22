"""Fixture SINTETIS untuk menguji pipeline dataset.

Gambar di sini dibuat secara prosedural (pola acak), BUKAN gambar gabah, dan tidak pernah
dipakai untuk evaluasi model. Semua dibuat di folder sementara pytest; tanpa internet.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageEnhance

from ml.dataset.audit import run_audit
from ml.dataset.common import MANIFEST_NAME, source_slug
from ml.dataset.config import AuditSettings, SourceConfig
from ml.dataset.labels import parse_label_map

SOURCE_ID = "test/src"
CLASS_NAMES = ["grain", "empty", "broken"]


def pattern_image(seed: int, size: tuple[int, int] = (256, 256)) -> Image.Image:
    """Pola frekuensi rendah yang deterministik; seed berbeda -> pHash sangat berbeda."""
    rng = np.random.default_rng(seed)
    low = (rng.random((8, 8, 3)) * 255).astype(np.uint8)
    return Image.fromarray(low).resize(size, Image.Resampling.BICUBIC)


def save_image(path: Path, img: Image.Image, fmt: str | None = None, **kwargs) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format=fmt, **kwargs)
    return path


def similar_copy(img: Image.Image) -> Image.Image:
    """Variasi kecil: kecerahan +4% (setara simpan ulang/kompresi ringan)."""
    return ImageEnhance.Brightness(img).enhance(1.04)


def write_yolo_labels(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")


def write_data_yaml(root: Path, names: list[str] = CLASS_NAMES) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "data.yaml").write_text("names: [" + ", ".join(names) + "]\n", encoding="utf-8")


def register(external: Path, source_id: str = SOURCE_ID, version: str = "1", fmt: str = "auto") -> Path:
    root = external / source_slug(source_id) / f"v{version}"
    root.mkdir(parents=True, exist_ok=True)
    (root / MANIFEST_NAME).write_text(json.dumps({"source_id": source_id, "version": version, "format": fmt, "method": "test"}))
    return root


@pytest.fixture
def settings() -> AuditSettings:
    return AuditSettings(phash_threshold=6, bbox_tolerance_px=1.0, min_box_side_px=2.0)


@pytest.fixture
def label_map():
    lm = parse_label_map(
        {
            "canonical_classes": {
                "normal_grain": {"id": 0, "definition": "gabah normal"},
                "empty_grain": {"id": 1, "definition": "gabah hampa"},
            },
            "sources": {
                SOURCE_ID: {
                    "grain": {"status": "unverified", "canonical": "normal_grain", "reason": "uji"},
                    "empty": {"status": "unverified", "canonical": "empty_grain", "reason": "uji"},
                    "broken": {"status": "quarantined", "reason": "gabah atau beras?"},
                },
                "test/other": {
                    "grain": {"status": "unverified", "canonical": "normal_grain", "reason": "uji"},
                },
            },
        }
    )
    lm.sha256 = "test-sha"
    lm.path = "test"
    return lm


@pytest.fixture
def external(tmp_path: Path) -> Path:
    return tmp_path / "external"


@pytest.fixture
def audit_runner(external, settings, label_map):
    def _run(source_ids=(SOURCE_ID,), overrides=None, settings_override=None):
        sources = [SourceConfig(id=s) for s in source_ids]
        return run_audit(sources, settings_override or settings, label_map, overrides, external_dir=external)

    return _run


def issue_codes(result, source_id: str = SOURCE_ID) -> dict[str, int]:
    audit = next(a for a in result.sources if a.source_id == source_id)
    counts: dict[str, int] = {}
    for issue in audit.issues:
        counts[issue.code] = counts.get(issue.code, 0) + 1
    return counts
