"""Pembaca format anotasi object detection: YOLO (txt + data.yaml) dan COCO JSON.

Reader HANYA membaca dan mem-parsing struktur. Validasi geometri bbox terhadap
ukuran gambar sebenarnya dilakukan di audit.py setelah gambar dibuka.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

from .common import META_EXTENSIONS, DatasetError, iter_files, rel_posix

SUPPORTED_FORMATS = ("yolo", "coco")


@dataclass
class RawAnnotation:
    ann_ref: str
    class_id: int | None
    label: str | None
    yolo_norm: tuple[float, float, float, float] | None = None  # cx, cy, w, h (0..1)
    abs_xywh: tuple[float, float, float, float] | None = None  # x, y, w, h (piksel)
    parse_issues: list[tuple[str, str]] = field(default_factory=list)  # (code, detail)
    warnings: list[tuple[str, str]] = field(default_factory=list)


@dataclass
class ImageEntry:
    rel_path: str
    orig_split: str | None
    annotation_ref: str | None  # file label / file JSON yang memuat anotasinya
    has_annotation_source: bool
    annotations: list[RawAnnotation] = field(default_factory=list)
    declared_size: tuple[int, int] | None = None  # (w, h) dari COCO


@dataclass
class OrphanAnnotation:
    code: str  # annotation_without_image | image_listed_but_missing
    ref: str
    detail: str


@dataclass
class DatasetIndex:
    root: Path
    format: str
    class_names: dict[int, str]
    images: list[ImageEntry]
    orphans: list[OrphanAnnotation]
    notes: list[tuple[str, str, str]] = field(default_factory=list)  # (severity, code, detail)


# ---------------------------------------------------------------- deteksi format

_COCO_KEYS = ("images", "annotations", "categories")
_LARGE_JSON_BYTES = 20 * 1024 * 1024
_HEAD_BYTES = 8 * 1024 * 1024


def _is_coco_json(path: Path) -> bool:
    """Cek struktur COCO. File besar (>20 MB) tidak di-parse penuh: cukup cari kunci di 8 MB pertama,
    agar deteksi format tidak menghabiskan RAM (JSON 300 MB bisa memakai >2 GB saat di-parse)."""
    try:
        if path.stat().st_size > _LARGE_JSON_BYTES:
            with open(path, encoding="utf-8", errors="replace") as handle:
                head = handle.read(_HEAD_BYTES)
            return head.lstrip().startswith("{") and all(f'"{k}"' in head for k in _COCO_KEYS)
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and all(k in data for k in _COCO_KEYS)


def _yolo_yaml_files(root: Path) -> list[Path]:
    found = []
    for path in iter_files(root):
        if path.suffix.lower() in {".yaml", ".yml"}:
            try:
                with open(path, encoding="utf-8") as handle:
                    data = yaml.safe_load(handle)
            except (OSError, yaml.YAMLError):
                continue
            if isinstance(data, dict) and "names" in data:
                found.append(path)
    return found


def detect_format(root: Path) -> str:
    """Kembalikan 'yolo', 'coco', 'empty', atau 'unknown'. Ambigu -> DatasetError."""
    files = list(iter_files(root))
    if not files:
        return "empty"
    has_coco = any(p.suffix.lower() == ".json" and _is_coco_json(p) for p in files)
    has_yolo = bool(_yolo_yaml_files(root)) and any("labels" in p.relative_to(root).parts for p in files)
    if has_coco and has_yolo:
        raise DatasetError(
            f"Format ambigu di {root}: ditemukan COCO JSON dan struktur YOLO sekaligus. "
            "Tentukan format secara eksplisit (--format)."
        )
    if has_coco:
        return "coco"
    if has_yolo:
        return "yolo"
    return "unknown"


def _candidate_images(root: Path) -> list[Path]:
    """Semua file non-metadata = kandidat gambar (format didukung atau tidak dicek di audit)."""
    return [p for p in iter_files(root) if p.suffix.lower() not in META_EXTENSIONS]


def _split_from_parts(parts: tuple[str, ...], anchor: str | None) -> str | None:
    if anchor and anchor in parts:
        idx = parts.index(anchor)
        return parts[idx - 1] if idx > 0 else None
    return parts[0] if len(parts) > 1 else None


# ---------------------------------------------------------------- YOLO

def _parse_names(data: dict[str, Any]) -> dict[int, str]:
    names = data.get("names")
    if isinstance(names, list):
        return {i: str(n) for i, n in enumerate(names)}
    if isinstance(names, dict):
        return {int(k): str(v) for k, v in names.items()}
    raise DatasetError("Field 'names' di data.yaml harus list atau dict.")


def parse_yolo_line(line: str, ann_ref: str, class_names: dict[int, str]) -> RawAnnotation:
    tokens = line.split()
    ann = RawAnnotation(ann_ref=ann_ref, class_id=None, label=None)
    try:
        values = [float(t) for t in tokens]
    except ValueError:
        ann.parse_issues.append(("malformed_line", f"Nilai bukan angka: '{line.strip()}'"))
        return ann
    if not values:
        ann.parse_issues.append(("malformed_line", "Baris kosong"))
        return ann
    cls_value = values[0]
    if not math.isfinite(cls_value) or cls_value != int(cls_value) or cls_value < 0:
        ann.parse_issues.append(("unknown_class_id", f"Class id tidak valid: {tokens[0]}"))
    else:
        ann.class_id = int(cls_value)
        ann.label = class_names.get(ann.class_id)
        if ann.label is None:
            ann.parse_issues.append(("unknown_class_id", f"Class id {ann.class_id} tidak ada di data.yaml"))
    coords = values[1:]
    if any(not math.isfinite(v) for v in coords):
        ann.parse_issues.append(("invalid_value", "Koordinat NaN/Inf"))
        return ann
    if len(coords) == 4:
        ann.yolo_norm = (coords[0], coords[1], coords[2], coords[3])
    elif len(coords) >= 6 and len(coords) % 2 == 0:
        xs, ys = coords[0::2], coords[1::2]
        x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
        ann.yolo_norm = ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)
        ann.warnings.append(("polygon_converted_to_bbox", f"Poligon {len(coords) // 2} titik dikonversi ke bbox"))
    else:
        ann.parse_issues.append(("malformed_line", f"Jumlah token {len(tokens)} tidak sesuai format YOLO"))
    return ann


def read_yolo(root: Path) -> DatasetIndex:
    notes: list[tuple[str, str, str]] = []
    yaml_files = _yolo_yaml_files(root)
    class_names: dict[int, str] = {}
    if not yaml_files:
        notes.append(("error", "missing_class_names", "Tidak ada data.yaml berisi 'names'; nama kelas tidak diketahui."))
    for path in yaml_files:
        with open(path, encoding="utf-8") as handle:
            names = _parse_names(yaml.safe_load(handle))
        if class_names and names != class_names:
            notes.append(("error", "class_names_conflict", f"{rel_posix(path, root)} memiliki daftar kelas berbeda."))
        class_names = class_names or names

    label_files = {
        rel_posix(p, root): p
        for p in iter_files(root)
        if p.suffix.lower() == ".txt" and "labels" in p.relative_to(root).parts
    }
    used_labels: set[str] = set()
    images: list[ImageEntry] = []
    for img_path in _candidate_images(root):
        rel = PurePosixPath(rel_posix(img_path, root))
        parts = rel.parts
        label_rel: str | None = None
        if "images" in parts:
            idx = len(parts) - 1 - parts[::-1].index("images")
            label_parts = list(parts)
            label_parts[idx] = "labels"
            label_rel = str(PurePosixPath(*label_parts).with_suffix(".txt"))
        entry = ImageEntry(
            rel_path=str(rel),
            orig_split=_split_from_parts(parts, "images"),
            annotation_ref=label_rel if label_rel in label_files else None,
            has_annotation_source=label_rel in label_files,
        )
        if entry.has_annotation_source:
            used_labels.add(label_rel)
            with open(label_files[label_rel], encoding="utf-8", errors="replace") as handle:
                for line_no, line in enumerate(handle, start=1):
                    if not line.strip():
                        continue
                    entry.annotations.append(parse_yolo_line(line, f"{label_rel}:{line_no}", class_names))
        images.append(entry)

    orphans = [
        OrphanAnnotation("annotation_without_image", rel, "File label tidak memiliki gambar pasangan.")
        for rel in sorted(set(label_files) - used_labels)
    ]
    return DatasetIndex(root=root, format="yolo", class_names=class_names, images=images, orphans=orphans, notes=notes)


# ---------------------------------------------------------------- COCO

def read_coco(root: Path) -> DatasetIndex:
    notes: list[tuple[str, str, str]] = []
    class_names: dict[int, str] = {}
    entries: dict[str, ImageEntry] = {}
    orphans: list[OrphanAnnotation] = []
    json_files = [p for p in iter_files(root) if p.suffix.lower() == ".json" and _is_coco_json(p)]

    for json_path in json_files:
        json_rel = rel_posix(json_path, root)
        with open(json_path, encoding="utf-8") as handle:
            data = json.load(handle)
        for cat in data.get("categories") or []:
            cid, name = cat.get("id"), str(cat.get("name"))
            if cid in class_names and class_names[cid] != name:
                notes.append(("error", "class_names_conflict", f"Kategori id {cid} bernama berbeda di {json_rel}."))
            class_names.setdefault(cid, name)
        base = json_path.parent
        id_to_rel: dict[Any, str] = {}
        for img in data.get("images") or []:
            file_name = img.get("file_name")
            if not file_name:
                notes.append(("error", "malformed_coco_image", f"Entri gambar tanpa file_name di {json_rel}."))
                continue
            img_path = (base / file_name).resolve()
            try:
                rel = rel_posix(img_path, root.resolve())
            except ValueError:
                notes.append(("error", "path_outside_dataset", f"{file_name} menunjuk ke luar folder dataset."))
                continue
            id_to_rel[img.get("id")] = rel
            if not img_path.exists():
                orphans.append(OrphanAnnotation("image_listed_but_missing", f"{json_rel}#image_id={img.get('id')}", rel))
                continue
            w, h = img.get("width"), img.get("height")
            parts = PurePosixPath(rel).parts
            entries[rel] = ImageEntry(
                rel_path=rel,
                orig_split=parts[0] if len(parts) > 1 else None,
                annotation_ref=json_rel,
                has_annotation_source=True,
                declared_size=(int(w), int(h)) if isinstance(w, int) and isinstance(h, int) else None,
            )
        for ann in data.get("annotations") or []:
            ref = f"{json_rel}#ann_id={ann.get('id')}"
            rel = id_to_rel.get(ann.get("image_id"))
            if rel is None:
                orphans.append(OrphanAnnotation("annotation_without_image", ref, f"image_id {ann.get('image_id')} tidak ada."))
                continue
            if rel not in entries:
                continue  # gambarnya hilang; sudah dicatat sebagai image_listed_but_missing
            cid = ann.get("category_id")
            raw = RawAnnotation(ann_ref=ref, class_id=cid if isinstance(cid, int) else None, label=class_names.get(cid))
            if raw.label is None:
                raw.parse_issues.append(("unknown_class_id", f"category_id {cid} tidak ada di categories"))
            bbox = ann.get("bbox")
            if (
                not isinstance(bbox, list)
                or len(bbox) != 4
                or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in bbox)
            ):
                raw.parse_issues.append(("malformed_bbox", f"bbox tidak valid: {bbox}"))
            elif not all(math.isfinite(v) for v in bbox):
                raw.parse_issues.append(("invalid_value", "bbox NaN/Inf"))
            else:
                raw.abs_xywh = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
            entries[rel].annotations.append(raw)

    for img_path in _candidate_images(root):
        rel = rel_posix(img_path, root)
        if rel not in entries:
            parts = PurePosixPath(rel).parts
            entries[rel] = ImageEntry(rel, parts[0] if len(parts) > 1 else None, None, False)

    images = [entries[k] for k in sorted(entries)]
    return DatasetIndex(root=root, format="coco", class_names=class_names, images=images, orphans=orphans, notes=notes)


def read_dataset(root: Path, fmt: str = "auto") -> DatasetIndex:
    if fmt == "auto":
        fmt = detect_format(root)
    if fmt == "empty":
        return DatasetIndex(root=root, format="empty", class_names={}, images=[], orphans=[])
    if fmt == "yolo":
        return read_yolo(root)
    if fmt == "coco":
        return read_coco(root)
    if fmt == "unknown":
        index = DatasetIndex(
            root=root,
            format="unknown",
            class_names={},
            images=[ImageEntry(rel_posix(p, root), None, None, False) for p in _candidate_images(root)],
            orphans=[],
        )
        index.notes.append(("error", "unknown_annotation_format", "Format anotasi tidak dikenali (didukung: YOLO, COCO)."))
        return index
    raise DatasetError(f"Format '{fmt}' tidak didukung. Gunakan salah satu: auto, {', '.join(SUPPORTED_FORMATS)}.")
