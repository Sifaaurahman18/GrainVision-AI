"""Audit dataset per sumber + deteksi duplikasi lintas seluruh sumber.

Alur: temukan folder sumber -> baca format anotasi -> inspeksi tiap gambar (bertahap)
-> validasi bbox -> petakan label -> kelompokkan duplikat -> catat semua masalah.
Semua angka berasal dari file yang benar-benar dibaca.
"""

from __future__ import annotations

import csv
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .common import EXTERNAL_DIR, MANIFEST_NAME, PROCESSED_DIR, TOOL_VERSION, read_json, utc_now_iso, write_json
from .config import AuditSettings, SourceConfig
from .duplicates import Edge, UnionFind, chain_edges, near_duplicate_pairs, roboflow_stem
from .images import inspect_image
from .labels import QUARANTINED, UNMAPPED, LabelMap
from .readers import DatasetIndex, RawAnnotation, read_dataset

NOT_DOWNLOADED = "NOT_DOWNLOADED"
IMPORTED = "IMPORTED"  # sudah diimpor, belum diaudit
AUDITED = "AUDITED"
FAILED = "FAILED"

AUDIT_CACHE = PROCESSED_DIR / "audit" / "audit_index.json"

ProgressFn = Callable[[str], None]


@dataclass
class Issue:
    source_id: str
    severity: str  # error | warning | info
    code: str
    path: str
    detail: str


@dataclass
class ImageRecord:
    source_id: str
    image_id: str
    rel_path: str
    orig_split: str | None
    extension: str
    file_size: int
    sha256: str
    readable: bool
    pil_format: str | None
    width: int | None
    height: int | None
    error: str | None
    phash: str | None
    rf_stem: str | None
    batch_id: str | None
    annotation_ref: str | None
    has_annotation_source: bool
    n_annotations: int = 0
    n_valid_annotations: int = 0
    dup_group: str | None = None
    split_group: str | None = None


@dataclass
class AnnotationRecord:
    source_id: str
    image_id: str
    image_rel_path: str
    ann_ref: str
    original_class_id: int | None
    original_label: str | None
    canonical_label: str | None
    mapping_status: str
    x_min: float | None
    y_min: float | None
    x_max: float | None
    y_max: float | None
    box_w: float | None
    box_h: float | None
    rel_area: float | None
    valid: bool
    issues: str


@dataclass
class SourceAudit:
    source_id: str
    status: str
    version: str | None = None
    root: str | None = None
    manifest: dict[str, Any] | None = None
    format: str | None = None
    class_names: dict[int, str] = field(default_factory=dict)
    images: list[ImageRecord] = field(default_factory=list)
    annotations: list[AnnotationRecord] = field(default_factory=list)
    issues: list[Issue] = field(default_factory=list)
    error: str | None = None
    available_versions: list[str] = field(default_factory=list)


@dataclass
class AuditResult:
    generated_at: str
    settings: AuditSettings
    label_map_sha256: str | None
    sources: list[SourceAudit]
    dup_edges: list[Edge]
    phash_data: dict[str, tuple[np.ndarray, np.ndarray]]  # image_id -> (hash, variants)

    def all_images(self) -> list[ImageRecord]:
        return [img for s in self.sources for img in s.images]


# ------------------------------------------------------------------ lokasi sumber

def locate_source(source: SourceConfig, external_dir: Path = EXTERNAL_DIR) -> SourceAudit:
    base = external_dir / source.slug
    versions = sorted(p.name for p in base.iterdir() if (p / MANIFEST_NAME).is_file()) if base.is_dir() else []
    audit = SourceAudit(source_id=source.id, status=NOT_DOWNLOADED, available_versions=versions)
    unregistered = (
        sorted(p.name for p in base.iterdir() if p.is_dir() and not (p / MANIFEST_NAME).exists() and not p.name.endswith(".partial"))
        if base.is_dir()
        else []
    )
    if unregistered:
        audit.issues.append(
            Issue(source.id, "warning", "unregistered_folder", str(base),
                  f"Folder {unregistered} tanpa manifest diabaikan. Gunakan perintah import-zip / import-dir.")
        )
    if not versions:
        return audit
    if source.version is not None:
        wanted = f"v{source.version}"
        if wanted not in versions:
            audit.error = f"Versi {wanted} belum diimpor. Versi tersedia: {versions}"
            return audit
        chosen = wanted
    elif len(versions) == 1:
        chosen = versions[0]
    else:
        audit.status = FAILED
        audit.error = f"Ada beberapa versi {versions}; isi 'version' di config/dataset_sources.yaml."
        return audit
    audit.status = IMPORTED
    audit.version = chosen
    audit.root = str(base / chosen)
    audit.manifest = read_json(base / chosen / MANIFEST_NAME)
    return audit


# ------------------------------------------------------------------ validasi bbox

def validate_annotation(
    raw: RawAnnotation, width: int | None, height: int | None, settings: AuditSettings
) -> tuple[tuple[float, float, float, float] | None, list[tuple[str, str, str]]]:
    """Kembalikan (bbox xyxy piksel atau None, daftar (severity, code, detail))."""
    issues = [("error", c, d) for c, d in raw.parse_issues] + [("warning", c, d) for c, d in raw.warnings]
    known = bool(width and height)
    box: tuple[float, float, float, float] | None = None
    if raw.yolo_norm is not None:
        cx, cy, w, h = raw.yolo_norm
        scale_w, scale_h = (width, height) if known else (1.0, 1.0)
        tol_x = settings.bbox_tolerance_px / scale_w if known else 1e-6
        tol_y = settings.bbox_tolerance_px / scale_h if known else 1e-6
        x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
        if w <= 0 or h <= 0:
            issues.append(("error", "zero_or_negative_area", f"w={w:.6g}, h={h:.6g} (ternormalisasi)"))
        elif x1 < -tol_x or y1 < -tol_y or x2 > 1 + tol_x or y2 > 1 + tol_y:
            issues.append(("error", "bbox_out_of_bounds", f"xyxy ternormalisasi=({x1:.4f},{y1:.4f},{x2:.4f},{y2:.4f})"))
        if known:
            box = (x1 * scale_w, y1 * scale_h, x2 * scale_w, y2 * scale_h)
    elif raw.abs_xywh is not None:
        x, y, w, h = raw.abs_xywh
        box = (x, y, x + w, y + h)
        tol = settings.bbox_tolerance_px
        if w <= 0 or h <= 0:
            issues.append(("error", "zero_or_negative_area", f"w={w:.4g}, h={h:.4g} piksel"))
        elif known and (x < -tol or y < -tol or x + w > width + tol or y + h > height + tol):
            issues.append(("error", "bbox_out_of_bounds", f"xyxy=({x:.1f},{y:.1f},{x + w:.1f},{y + h:.1f}) gambar {width}x{height}"))
    if box is not None and not any(c == "zero_or_negative_area" for _, c, _ in issues):
        side = min(box[2] - box[0], box[3] - box[1])
        if side < settings.min_box_side_px:
            issues.append(("warning", "tiny_box", f"sisi terpendek {side:.2f} px"))
    return box, issues


# ------------------------------------------------------------------ metadata lokal

def load_metadata(root: Path) -> dict[str, dict[str, str]]:
    """metadata.csv opsional (dataset lokal mitra): kolom wajib file_name, opsional batch_id dll."""
    path = root / "metadata.csv"
    if not path.exists():
        return {}
    with open(path, encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "file_name" not in reader.fieldnames:
            return {}
        return {row["file_name"]: row for row in reader if row.get("file_name")}


def parse_export_readme(root: Path) -> dict[str, Any]:
    """Baca README ekspor Roboflow (jika ada) untuk lisensi, jumlah gambar terdeklarasi, augmentasi."""
    info: dict[str, Any] = {"files": [], "license": None, "declared_images": None, "augmentation_applied": None, "urls": []}
    for path in sorted(root.glob("README*.txt")):
        text = path.read_text(encoding="utf-8", errors="replace")
        info["files"].append(path.name)
        if info["license"] is None and (m := re.search(r"^\s*License:\s*(.+?)\s*$", text, re.IGNORECASE | re.MULTILINE)):
            info["license"] = m.group(1)
        if info["declared_images"] is None and (m := re.search(r"includes\s+([\d,]+)\s+images", text, re.IGNORECASE)):
            info["declared_images"] = int(m.group(1).replace(",", ""))
        lowered = text.lower()
        if "no image augmentation" in lowered:
            info["augmentation_applied"] = False
        elif "augmentation was applied" in lowered:
            info["augmentation_applied"] = True
        info["urls"] += [u for u in re.findall(r"https?://universe\.roboflow\.com/\S+", text) if u not in info["urls"]]
    return info


# ------------------------------------------------------------------ audit per sumber

def audit_dataset_dir(
    audit: SourceAudit,
    settings: AuditSettings,
    label_map: LabelMap,
    phash_data: dict[str, tuple[np.ndarray, np.ndarray]],
    fmt: str = "auto",
    progress: ProgressFn | None = None,
) -> SourceAudit:
    """Isi `audit` (status AUDITED) dari folder audit.root."""
    root = Path(audit.root or "")
    sid = audit.source_id
    index: DatasetIndex = read_dataset(root, fmt)
    audit.status = AUDITED
    audit.format = index.format
    audit.class_names = index.class_names
    metadata = load_metadata(root)
    add = audit.issues.append

    for severity, code, detail in index.notes:
        add(Issue(sid, severity, code, ".", detail))
    if not index.images:
        add(Issue(sid, "error", "empty_dataset", ".", "Tidak ada file gambar di dataset."))

    total = len(index.images)
    for n, entry in enumerate(index.images, start=1):
        if progress and (n % 200 == 0 or n == total):
            progress(f"  [{sid}] gambar {n}/{total}")
        path = root / entry.rel_path
        image_id = f"{sid}:{entry.rel_path}"
        info = inspect_image(path, settings)
        meta = metadata.get(entry.rel_path) or metadata.get(Path(entry.rel_path).name) or {}
        record = ImageRecord(
            source_id=sid,
            image_id=image_id,
            rel_path=entry.rel_path,
            orig_split=entry.orig_split,
            extension=path.suffix.lower(),
            file_size=info.file_size,
            sha256=info.sha256,
            readable=info.readable,
            pil_format=info.pil_format,
            width=info.width,
            height=info.height,
            error=info.error,
            phash=info.phash_hex,
            rf_stem=roboflow_stem(path.name) if settings.group_by_roboflow_stem else None,
            batch_id=(meta.get("batch_id") or None),
            annotation_ref=entry.annotation_ref,
            has_annotation_source=entry.has_annotation_source,
        )
        if info.phash is not None:
            phash_data[image_id] = (info.phash, info.phash_variants)
        if info.error:
            code = info.error.split(":", 1)[0]
            add(Issue(sid, "error", code, entry.rel_path, info.error))
        for code, detail in info.warnings:
            add(Issue(sid, "warning", code, entry.rel_path, detail))
        if index.format in ("yolo", "coco") and not entry.has_annotation_source:
            add(Issue(sid, "warning", "image_without_annotation_file", entry.rel_path, "Tidak ada file/entri anotasi untuk gambar ini."))
        elif entry.has_annotation_source and not entry.annotations:
            add(Issue(sid, "info", "empty_annotation", entry.rel_path, "Anotasi kosong (gambar latar atau objek terlewat?)."))
        if entry.declared_size and info.readable and entry.declared_size != (info.width, info.height):
            add(Issue(sid, "error", "declared_size_mismatch", entry.rel_path,
                      f"COCO menyatakan {entry.declared_size}, file sebenarnya {(info.width, info.height)}"))

        for raw in entry.annotations:
            box, ann_issues = validate_annotation(raw, info.width, info.height, settings)
            rule = label_map.resolve(sid, raw.label)
            valid = not any(sev == "error" for sev, _, _ in ann_issues)
            bw = bh = area = None
            if box:
                bw, bh = box[2] - box[0], box[3] - box[1]
                if info.width and info.height:
                    area = (bw * bh) / (info.width * info.height)
            audit.annotations.append(
                AnnotationRecord(
                    source_id=sid,
                    image_id=image_id,
                    image_rel_path=entry.rel_path,
                    ann_ref=raw.ann_ref,
                    original_class_id=raw.class_id,
                    original_label=raw.label,
                    canonical_label=rule.canonical,
                    mapping_status=rule.status,
                    x_min=None if box is None else round(box[0], 3),
                    y_min=None if box is None else round(box[1], 3),
                    x_max=None if box is None else round(box[2], 3),
                    y_max=None if box is None else round(box[3], 3),
                    box_w=None if bw is None else round(bw, 3),
                    box_h=None if bh is None else round(bh, 3),
                    rel_area=None if area is None else round(area, 6),
                    valid=valid,
                    issues=";".join(code for _, code, _ in ann_issues),
                )
            )
            record.n_annotations += 1
            record.n_valid_annotations += int(valid)
            for sev, code, detail in ann_issues:
                add(Issue(sid, sev, code, raw.ann_ref, detail))
        audit.images.append(record)

    for orphan in index.orphans:
        add(Issue(sid, "error", orphan.code, orphan.ref, orphan.detail))

    label_status = Counter((a.original_label, a.mapping_status) for a in audit.annotations)
    for (label, status), count in sorted(label_status.items(), key=lambda kv: str(kv[0])):
        if status == UNMAPPED:
            add(Issue(sid, "warning", "unmapped_label", str(label), f"{count} anotasi berlabel '{label}' belum punya aturan."))
        elif status == QUARANTINED:
            add(Issue(sid, "info", "quarantined_label", str(label), f"{count} anotasi berlabel '{label}' dikarantina."))
    return audit


def _license_issues(audit: SourceAudit, source: SourceConfig, readme: dict[str, Any]) -> None:
    sid = audit.source_id
    from_export = readme.get("license")
    if not source.license and not from_export:
        audit.issues.append(Issue(sid, "warning", "license_unknown", ".", "Lisensi tidak tercatat di config maupun README ekspor."))
    elif source.license and from_export and source.license.strip().lower() != from_export.strip().lower():
        audit.issues.append(Issue(sid, "warning", "license_mismatch", ".", f"Config: '{source.license}' vs README: '{from_export}'"))
    if not source.license_verified:
        audit.issues.append(Issue(sid, "info", "license_not_verified", ".", "license_verified=false di config/dataset_sources.yaml."))
    if readme.get("augmentation_applied"):
        audit.issues.append(Issue(sid, "warning", "augmented_export", ".",
                                  "README menyatakan augmentasi diterapkan. Unduh versi tanpa augmentasi bila tersedia."))
    declared = readme.get("declared_images")
    if declared is not None and declared != len(audit.images):
        audit.issues.append(Issue(sid, "info", "declared_count_differs", ".",
                                  f"README menyatakan {declared} gambar; terbaca {len(audit.images)} file gambar."))


# ------------------------------------------------------------------ orkestrasi

def run_audit(
    sources: list[SourceConfig],
    settings: AuditSettings,
    label_map: LabelMap,
    overrides: set[frozenset[str]] | None = None,
    external_dir: Path = EXTERNAL_DIR,
    progress: ProgressFn | None = None,
) -> AuditResult:
    phash_data: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    audits: list[SourceAudit] = []
    for source in sources:
        audit = locate_source(source, external_dir)
        if audit.root:
            if progress:
                progress(f"Audit {source.id} ({audit.version}) ...")
            fmt = (audit.manifest or {}).get("format") or "auto"
            audit_dataset_dir(audit, settings, label_map, phash_data, fmt=fmt, progress=progress)
            readme = parse_export_readme(Path(audit.root))
            (audit.manifest or {}).setdefault("export_readme", readme)
            _license_issues(audit, source, readme)
        elif progress:
            progress(f"Lewati {source.id}: {audit.status}" + (f" ({audit.error})" if audit.error else ""))
        audits.append(audit)

    result = AuditResult(
        generated_at=utc_now_iso(),
        settings=settings,
        label_map_sha256=label_map.sha256,
        sources=audits,
        dup_edges=[],
        phash_data=phash_data,
    )
    assign_groups(result, overrides or set(), progress)
    return result


def assign_groups(result: AuditResult, overrides: set[frozenset[str]], progress: ProgressFn | None = None) -> None:
    """Bentuk kelompok duplikat (sha256/phash/roboflow_stem) dan kelompok split (+batch)."""
    images = result.all_images()
    by_id = {img.image_id: img for img in images}
    edges: list[Edge] = []
    edges += chain_edges({i.image_id: i.sha256 for i in images}, "sha256")
    edges += chain_edges({i.image_id: f"{i.source_id}|{i.rf_stem}" if i.rf_stem else None for i in images}, "roboflow_stem")
    ids = sorted(result.phash_data)
    if len(ids) > 1:
        if progress:
            progress(f"Membandingkan perceptual hash {len(ids)} gambar ...")
        hashes = np.stack([result.phash_data[i][0] for i in ids])
        variants = np.stack([result.phash_data[i][1] for i in ids])
        for edge in near_duplicate_pairs(ids, hashes, variants, result.settings.phash_threshold):
            if frozenset((edge.a, edge.b)) not in overrides:
                edges.append(edge)
    result.dup_edges = edges

    dup_uf = UnionFind(by_id)
    for edge in edges:
        dup_uf.union(edge.a, edge.b)
    split_uf = UnionFind(by_id)
    for edge in edges + chain_edges({i.image_id: f"{i.source_id}|{i.batch_id}" if i.batch_id else None for i in images}, "batch"):
        split_uf.union(edge.a, edge.b)

    dup_groups = {root: members for root, members in dup_uf.groups().items() if len(members) > 1}
    group_names = {root: f"D{n:05d}" for n, root in enumerate(sorted(dup_groups), start=1)}
    for img in images:
        img.dup_group = group_names.get(dup_uf.find(img.image_id))
        img.split_group = f"G:{split_uf.find(img.image_id)}"

    audits = {a.source_id: a for a in result.sources}
    for root, members in dup_groups.items():
        sources = {by_id[m].source_id for m in members}
        if len(sources) > 1:
            for sid in sources:
                audits[sid].issues.append(Issue(sid, "warning", "cross_source_duplicate", group_names[root],
                                                f"Kelompok {group_names[root]} berisi gambar dari {sorted(sources)}"))
        for sid in sources:
            splits = {by_id[m].orig_split for m in members if by_id[m].source_id == sid}
            if len(splits) > 1:
                audits[sid].issues.append(Issue(sid, "warning", "source_split_leakage", group_names[root],
                                                f"Split bawaan sumber bocor: kelompok {group_names[root]} ada di {sorted(map(str, splits))}"))


# ------------------------------------------------------------------ cache untuk tahap split

def save_audit_cache(result: AuditResult, path: Path = AUDIT_CACHE) -> None:
    ann_by_image: dict[str, list[dict[str, Any]]] = {}
    for source in result.sources:
        for ann in source.annotations:
            ann_by_image.setdefault(ann.image_id, []).append(
                {"canonical": ann.canonical_label, "status": ann.mapping_status, "valid": ann.valid, "label": ann.original_label}
            )
    images = []
    for img in result.all_images():
        variants = result.phash_data.get(img.image_id)
        images.append(
            {
                "image_id": img.image_id,
                "source_id": img.source_id,
                "rel_path": img.rel_path,
                "readable": img.readable,
                "sha256": img.sha256,
                "phash_variants": None if variants is None else [v.tobytes().hex() for v in variants[1]],
                "rf_stem": img.rf_stem,
                "batch_id": img.batch_id,
                "orig_split": img.orig_split,
                "has_annotation_source": img.has_annotation_source,
                "split_group": img.split_group,
                "annotations": ann_by_image.get(img.image_id, []),
            }
        )
    write_json(
        path,
        {
            "tool_version": TOOL_VERSION,
            "generated_at": result.generated_at,
            "label_map_sha256": result.label_map_sha256,
            "phash_threshold": result.settings.phash_threshold,
            "sources": {
                s.source_id: {"status": s.status, "version": s.version, "root": s.root} for s in result.sources
            },
            "images": images,
        },
    )
