import json

import pytest

from ml.dataset.audit import validate_annotation
from ml.dataset.common import DatasetError
from ml.dataset.readers import RawAnnotation, detect_format, parse_yolo_line, read_dataset

from .conftest import SOURCE_ID, issue_codes, pattern_image, register, save_image, write_data_yaml, write_yolo_labels

NAMES = {0: "grain", 1: "empty", 2: "broken"}


# ------------------------------------------------------------------ parsing baris YOLO

def test_yolo_valid_line():
    ann = parse_yolo_line("0 0.5 0.5 0.2 0.1", "l.txt:1", NAMES)
    assert ann.class_id == 0 and ann.label == "grain"
    assert ann.yolo_norm == (0.5, 0.5, 0.2, 0.1)
    assert not ann.parse_issues


def test_yolo_unknown_class_id():
    ann = parse_yolo_line("7 0.5 0.5 0.2 0.1", "l.txt:1", NAMES)
    assert ("unknown_class_id" in [c for c, _ in ann.parse_issues])
    assert ann.label is None


@pytest.mark.parametrize("line", ["0 0.5 0.5", "0 a b c d", "0 0.5 0.5 0.2 0.1 0.3"])
def test_yolo_malformed(line):
    ann = parse_yolo_line(line, "l.txt:1", NAMES)
    assert [c for c, _ in ann.parse_issues] == ["malformed_line"]


def test_yolo_polygon_converted():
    ann = parse_yolo_line("1 0.1 0.1 0.3 0.1 0.3 0.4", "l.txt:1", NAMES)
    assert not ann.parse_issues
    assert ann.warnings[0][0] == "polygon_converted_to_bbox"
    cx, cy, w, h = ann.yolo_norm
    assert w == pytest.approx(0.2) and h == pytest.approx(0.3)


# ------------------------------------------------------------------ geometri bbox

def test_bbox_valid(settings):
    box, issues = validate_annotation(RawAnnotation("r", 0, "grain", yolo_norm=(0.5, 0.5, 0.2, 0.1)), 200, 100, settings)
    assert box == pytest.approx((80, 45, 120, 55))
    assert not issues


def test_bbox_out_of_bounds(settings):
    _, issues = validate_annotation(RawAnnotation("r", 0, "grain", yolo_norm=(0.95, 0.5, 0.3, 0.1)), 200, 100, settings)
    assert ("error", "bbox_out_of_bounds") in [(s, c) for s, c, _ in issues]


def test_bbox_within_tolerance_ok(settings):
    # melewati tepi kanan 0.5 px, toleransi 1 px -> valid
    _, issues = validate_annotation(RawAnnotation("r", 0, "grain", abs_xywh=(150, 10, 50.5, 20)), 200, 100, settings)
    assert not [c for s, c, _ in issues if s == "error"]


def test_bbox_zero_area(settings):
    _, issues = validate_annotation(RawAnnotation("r", 0, "grain", yolo_norm=(0.5, 0.5, 0.0, 0.1)), 200, 100, settings)
    assert ("error", "zero_or_negative_area") in [(s, c) for s, c, _ in issues]


def test_bbox_negative_coco(settings):
    _, issues = validate_annotation(RawAnnotation("r", 0, "grain", abs_xywh=(10, 10, -5, 20)), 200, 100, settings)
    assert "zero_or_negative_area" in [c for _, c, _ in issues]


def test_tiny_box_warning(settings):
    _, issues = validate_annotation(RawAnnotation("r", 0, "grain", abs_xywh=(10, 10, 1, 1)), 200, 100, settings)
    assert ("warning", "tiny_box") in [(s, c) for s, c, _ in issues]


def test_unknown_image_size_still_checks_normalized(settings):
    box, issues = validate_annotation(RawAnnotation("r", 0, "grain", yolo_norm=(0.5, 0.5, 1.5, 0.1)), None, None, settings)
    assert box is None
    assert "bbox_out_of_bounds" in [c for _, c, _ in issues]


# ------------------------------------------------------------------ dataset YOLO end-to-end

def _build_yolo(root):
    write_data_yaml(root)
    save_image(root / "train/images/a.png", pattern_image(10))
    write_yolo_labels(root / "train/labels/a.txt", ["0 0.5 0.5 0.2 0.2", "1 0.3 0.3 0.1 0.1"])
    save_image(root / "train/images/empty.png", pattern_image(11))
    write_yolo_labels(root / "train/labels/empty.txt", [])  # anotasi kosong
    save_image(root / "train/images/nolabel.png", pattern_image(12))  # tanpa file label
    write_yolo_labels(root / "train/labels/ghost.txt", ["0 0.5 0.5 0.1 0.1"])  # label tanpa gambar
    save_image(root / "valid/images/bad.png", pattern_image(13))
    write_yolo_labels(root / "valid/labels/bad.txt", ["0 0.5 0.5 0 0.1", "9 0.5 0.5 0.1 0.1", "0 1.2 0.5 0.2 0.2"])
    (root / "valid/images/corrupt.jpg").write_bytes(b"rusak")
    write_yolo_labels(root / "valid/labels/corrupt.txt", ["0 0.5 0.5 0.1 0.1"])


def test_yolo_dataset_audit(external, audit_runner):
    root = register(external)
    _build_yolo(root)
    result = audit_runner()
    audit = result.sources[0]
    assert audit.status == "AUDITED" and audit.format == "yolo"
    assert len(audit.images) == 5
    by_name = {i.rel_path: i for i in audit.images}
    assert by_name["train/images/a.png"].n_valid_annotations == 2
    assert by_name["train/images/a.png"].orig_split == "train"
    codes = issue_codes(result)
    assert codes["empty_annotation"] == 1
    assert codes["image_without_annotation_file"] == 1
    assert codes["annotation_without_image"] == 1
    assert codes["zero_or_negative_area"] == 1
    assert codes["unknown_class_id"] == 1
    assert codes["bbox_out_of_bounds"] == 1
    assert codes["corrupt"] == 1
    assert len(audit.annotations) == 6
    assert sum(a.valid for a in audit.annotations) == 3  # 2 di a.png + 1 di corrupt (geometri normalisasi valid)


def test_empty_dataset(external, audit_runner):
    register(external)  # folder versi hanya berisi manifest
    result = audit_runner()
    audit = result.sources[0]
    assert audit.status == "AUDITED" and audit.images == [] and audit.annotations == []
    assert issue_codes(result)["empty_dataset"] == 1


def test_not_downloaded(audit_runner):
    result = audit_runner()
    assert result.sources[0].status == "NOT_DOWNLOADED"
    assert result.sources[0].images == []


# ------------------------------------------------------------------ COCO

def _coco(root, images, annotations, categories=({"id": 0, "name": "grain"}, {"id": 1, "name": "empty"})):
    split = root / "train"
    split.mkdir(parents=True, exist_ok=True)
    (split / "_annotations.coco.json").write_text(json.dumps(
        {"images": images, "annotations": annotations, "categories": list(categories)}))


def test_coco_dataset_audit(external, audit_runner):
    root = register(external)
    save_image(root / "train/x.png", pattern_image(20, (200, 100)))
    save_image(root / "train/y.png", pattern_image(21, (200, 100)))
    _coco(
        root,
        images=[
            {"id": 1, "file_name": "x.png", "width": 200, "height": 100},
            {"id": 2, "file_name": "missing.png", "width": 200, "height": 100},
            {"id": 3, "file_name": "y.png", "width": 999, "height": 100},
        ],
        annotations=[
            {"id": 1, "image_id": 1, "category_id": 0, "bbox": [10, 10, 30, 20]},
            {"id": 2, "image_id": 1, "category_id": 5, "bbox": [10, 10, 30, 20]},
            {"id": 3, "image_id": 1, "category_id": 1, "bbox": [190, 10, 30, 20]},
            {"id": 4, "image_id": 42, "category_id": 0, "bbox": [1, 1, 5, 5]},
            {"id": 5, "image_id": 1, "category_id": 0, "bbox": "rusak"},
        ],
    )
    result = audit_runner()
    audit = result.sources[0]
    assert audit.format == "coco"
    assert len(audit.images) == 2
    codes = issue_codes(result)
    assert codes["image_listed_but_missing"] == 1
    assert codes["annotation_without_image"] == 1
    assert codes["unknown_class_id"] == 1
    assert codes["bbox_out_of_bounds"] == 1
    assert codes["malformed_bbox"] == 1
    assert codes["declared_size_mismatch"] == 1
    assert codes["empty_annotation"] == 1  # y.png tercantum tanpa anotasi
    assert [a.valid for a in audit.annotations].count(True) == 1


def test_ambiguous_format_raises(tmp_path):
    write_data_yaml(tmp_path)
    write_yolo_labels(tmp_path / "train/labels/a.txt", [])
    _coco(tmp_path, [], [])
    with pytest.raises(DatasetError):
        detect_format(tmp_path)


def test_unknown_format_reported(tmp_path):
    save_image(tmp_path / "foto.png", pattern_image(30))
    index = read_dataset(tmp_path)
    assert index.format == "unknown"
    assert index.notes[0][1] == "unknown_annotation_format"


def test_source_id_label_used(external, audit_runner):
    root = register(external)
    write_data_yaml(root)
    save_image(root / "train/images/a.png", pattern_image(40))
    write_yolo_labels(root / "train/labels/a.txt", ["2 0.5 0.5 0.2 0.2"])
    result = audit_runner()
    ann = result.sources[0].annotations[0]
    assert ann.original_label == "broken" and ann.mapping_status == "quarantined"
    assert ann.canonical_label is None
    assert issue_codes(result, SOURCE_ID)["quarantined_label"] == 1
