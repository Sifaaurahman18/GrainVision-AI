"""Pemuatan konfigurasi pipeline dataset (sumber, audit, split)."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from .common import CONFIG_DIR, DatasetError, load_yaml, source_slug

PIPELINE_CONFIG = CONFIG_DIR / "dataset_pipeline.yaml"
SOURCES_CONFIG = CONFIG_DIR / "dataset_sources.yaml"
LABEL_MAP_CONFIG = CONFIG_DIR / "label_map.yaml"
DUPLICATE_REVIEW_CONFIG = CONFIG_DIR / "duplicate_review.yaml"


def _from_mapping(cls, data: dict[str, Any] | None, section: str):
    data = data or {}
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise DatasetError(f"Kunci tidak dikenal di bagian '{section}': {sorted(unknown)}")
    kwargs = {}
    for key, value in data.items():
        if isinstance(value, list):
            value = tuple(value)
        kwargs[key] = value
    return cls(**kwargs)


@dataclass(frozen=True)
class AuditSettings:
    image_extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp")
    phash_hash_size: int = 8
    phash_threshold: int = 6
    phash_dihedral: bool = True
    bbox_tolerance_px: float = 1.0
    min_box_side_px: float = 2.0
    max_image_pixels: int = 64_000_000
    group_by_roboflow_stem: bool = True

    def validate(self) -> None:
        if self.phash_hash_size < 4 or self.phash_hash_size % 2:
            raise DatasetError("audit.phash_hash_size harus genap dan >= 4.")
        max_bits = self.phash_hash_size**2
        if not 0 <= self.phash_threshold < max_bits // 2:
            raise DatasetError(f"audit.phash_threshold harus di antara 0 dan {max_bits // 2 - 1}.")
        if self.bbox_tolerance_px < 0:
            raise DatasetError("audit.bbox_tolerance_px tidak boleh negatif.")


@dataclass(frozen=True)
class SplitSettings:
    name: str = "v0"
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15)
    seed: int = 42
    sources: tuple[str, ...] = ()
    include_statuses: tuple[str, ...] = ("verified", "unverified")
    non_included_label_policy: str = "exclude_image"
    invalid_annotation_policy: str = "exclude_image"
    include_background_images: bool = True
    leave_source_out: str | None = None
    max_class_share_deviation: float = 0.10

    def validate(self) -> None:
        if len(self.ratios) != 3 or any(r < 0 for r in self.ratios):
            raise DatasetError("split.ratios harus 3 angka non-negatif [train, val, test].")
        if abs(sum(self.ratios) - 1.0) > 1e-6:
            raise DatasetError("Jumlah split.ratios harus 1.0.")
        for key in ("non_included_label_policy", "invalid_annotation_policy"):
            if getattr(self, key) not in {"exclude_image", "drop_annotation"}:
                raise DatasetError(f"split.{key} harus 'exclude_image' atau 'drop_annotation'.")
        bad = set(self.include_statuses) - {"verified", "unverified"}
        if bad:
            raise DatasetError(f"split.include_statuses hanya boleh verified/unverified, bukan {sorted(bad)}.")


@dataclass(frozen=True)
class ImportSettings:
    max_zip_uncompressed_bytes: int = 8 * 1024**3
    max_zip_members: int = 300_000


@dataclass(frozen=True)
class PipelineConfig:
    audit: AuditSettings = field(default_factory=AuditSettings)
    split: SplitSettings = field(default_factory=SplitSettings)
    imports: ImportSettings = field(default_factory=ImportSettings)


def load_pipeline_config(path: Path = PIPELINE_CONFIG) -> PipelineConfig:
    raw = load_yaml(path)
    unknown = set(raw) - {"audit", "split", "import"}
    if unknown:
        raise DatasetError(f"Bagian tidak dikenal di {path.name}: {sorted(unknown)}")
    audit = _from_mapping(AuditSettings, raw.get("audit"), "audit")
    split = _from_mapping(SplitSettings, raw.get("split"), "split")
    imports = _from_mapping(ImportSettings, raw.get("import"), "import")
    audit = AuditSettings(**{**audit.__dict__, "image_extensions": tuple(e.lower() for e in audit.image_extensions)})
    audit.validate()
    split.validate()
    return PipelineConfig(audit=audit, split=split, imports=imports)


@dataclass(frozen=True)
class SourceConfig:
    id: str
    url: str | None = None
    roboflow_workspace: str | None = None
    roboflow_project: str | None = None
    version: str | None = None
    license: str | None = None
    license_verified: bool = False
    attribution: str | None = None
    notes: str | None = None

    @property
    def slug(self) -> str:
        return source_slug(self.id)


def load_sources(path: Path = SOURCES_CONFIG) -> list[SourceConfig]:
    raw = load_yaml(path)
    items = raw.get("sources") or []
    result: list[SourceConfig] = []
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, dict) or not item.get("id"):
            raise DatasetError(f"Setiap sumber di {path.name} wajib memiliki 'id'.")
        sid = str(item["id"])
        if sid in seen:
            raise DatasetError(f"ID sumber duplikat: {sid}")
        seen.add(sid)
        rf = item.get("roboflow") or {}
        version = item.get("version")
        result.append(
            SourceConfig(
                id=sid,
                url=item.get("url"),
                roboflow_workspace=rf.get("workspace"),
                roboflow_project=rf.get("project"),
                version=None if version is None else str(version),
                license=item.get("license"),
                license_verified=bool(item.get("license_verified", False)),
                attribution=item.get("attribution"),
                notes=item.get("notes"),
            )
        )
    return result


def get_source(source_id: str, sources: list[SourceConfig]) -> SourceConfig:
    for source in sources:
        if source.id == source_id or source.slug == source_id:
            return source
    known = ", ".join(s.id for s in sources) or "(kosong)"
    raise DatasetError(f"Sumber '{source_id}' tidak ada di config/dataset_sources.yaml. Tersedia: {known}")


def load_duplicate_overrides(path: Path = DUPLICATE_REVIEW_CONFIG) -> set[frozenset[str]]:
    """Pasangan gambar yang sudah diperiksa manual sebagai BUKAN duplikat."""
    if not path.exists():
        return set()
    raw = load_yaml(path)
    pairs: set[frozenset[str]] = set()
    for entry in raw.get("not_duplicate_pairs") or []:
        images = entry.get("images") if isinstance(entry, dict) else None
        if not images or len(images) != 2 or images[0] == images[1]:
            raise DatasetError(f"Entri not_duplicate_pairs tidak valid di {path.name}: {entry}")
        if not entry.get("reviewed_by"):
            raise DatasetError(f"Override duplikasi wajib mencantumkan 'reviewed_by': {images}")
        pairs.add(frozenset(images))
    return pairs
