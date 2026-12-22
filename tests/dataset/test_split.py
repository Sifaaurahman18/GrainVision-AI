import json

import numpy as np
import pytest

from ml.dataset.audit import save_audit_cache
from ml.dataset.common import DatasetError, read_json
from ml.dataset.config import SplitSettings
from ml.dataset.split import check_leakage, greedy_group_assignment, make_split, write_split

from .conftest import SOURCE_ID, pattern_image, register, save_image, similar_copy, write_data_yaml, write_yolo_labels


def _dataset(external, n=40, with_dupes=True, quarantined=1):
    root = register(external)
    write_data_yaml(root)
    for i in range(n):
        cls = 1 if i % 4 == 0 else 0  # 25% empty_grain
        img = pattern_image(1000 + i)
        save_image(root / f"train/images/img{i:03d}.png", img)
        write_yolo_labels(root / f"train/labels/img{i:03d}.txt", [f"{cls} 0.5 0.5 0.2 0.2", "0 0.2 0.2 0.1 0.1"])
        if with_dupes and i < 6:  # pasangan mirip yang wajib masuk split sama
            save_image(root / f"train/images/img{i:03d}_dup.png", similar_copy(img))
            write_yolo_labels(root / f"train/labels/img{i:03d}_dup.txt", [f"{cls} 0.5 0.5 0.2 0.2"])
    for q in range(quarantined):
        save_image(root / f"train/images/broken{q}.png", pattern_image(5000 + q))
        write_yolo_labels(root / f"train/labels/broken{q}.txt", ["2 0.5 0.5 0.2 0.2"])
    return root


def _cache(result, tmp_path):
    path = tmp_path / "cache.json"
    save_audit_cache(result, path)
    return read_json(path)


def test_split_no_leakage_and_duplicates_together(external, audit_runner, label_map, tmp_path):
    _dataset(external)
    cache = _cache(audit_runner(), tmp_path)
    result = make_split(cache, label_map, SplitSettings(name="t"))
    assert sum(result.leakage.values()) == 0
    for i in range(6):
        a = f"{SOURCE_ID}:train/images/img{i:03d}.png"
        b = f"{SOURCE_ID}:train/images/img{i:03d}_dup.png"
        assert result.assignments[a] == result.assignments[b]
    assert all(result.image_counts[s] > 0 for s in ("train", "val", "test"))
    for s in ("val", "test"):
        assert result.class_counts[s]["empty_grain"] > 0


def test_quarantined_image_excluded(external, audit_runner, label_map, tmp_path):
    _dataset(external, quarantined=2)
    cache = _cache(audit_runner(), tmp_path)
    result = make_split(cache, label_map, SplitSettings())
    excluded = [i for i in result.excluded if "broken" in i]
    assert len(excluded) == 2
    assert all("quarantined" in result.excluded[i] for i in excluded)
    assert result.unverified_objects > 0


def test_split_deterministic(external, audit_runner, label_map, tmp_path):
    _dataset(external)
    cache = _cache(audit_runner(), tmp_path)
    a = make_split(cache, label_map, SplitSettings(seed=7)).assignments
    b = make_split(cache, label_map, SplitSettings(seed=7)).assignments
    assert a == b


def test_leave_source_out(external, audit_runner, label_map, tmp_path):
    _dataset(external, n=12, with_dupes=False, quarantined=0)
    other = register(external, "test/other")
    write_data_yaml(other)
    for i in range(5):
        save_image(other / f"train/images/o{i}.png", pattern_image(7000 + i))
        write_yolo_labels(other / f"train/labels/o{i}.txt", ["0 0.5 0.5 0.2 0.2"])
    cache = _cache(audit_runner(source_ids=(SOURCE_ID, "test/other")), tmp_path)
    result = make_split(cache, label_map, SplitSettings(leave_source_out="test/other"))
    for iid, split in result.assignments.items():
        assert (split == "test") == iid.startswith("test/other:")


def test_label_map_change_requires_reaudit(external, audit_runner, label_map, tmp_path):
    _dataset(external, n=8)
    cache = _cache(audit_runner(), tmp_path)
    label_map.sha256 = "berubah"
    with pytest.raises(DatasetError, match="audit ulang"):
        make_split(cache, label_map, SplitSettings())


def test_empty_dataset_split_fails_clearly(external, audit_runner, label_map, tmp_path):
    register(external)
    cache = _cache(audit_runner(), tmp_path)
    with pytest.raises(DatasetError, match="Tidak ada gambar"):
        make_split(cache, label_map, SplitSettings())


def test_not_downloaded_split_fails_clearly(audit_runner, label_map, tmp_path):
    cache = _cache(audit_runner(), tmp_path)
    with pytest.raises(DatasetError):
        make_split(cache, label_map, SplitSettings())


def test_check_leakage_detects_planted_leak():
    images = [
        {"image_id": "a", "source_id": "s", "sha256": "x", "rf_stem": None, "batch_id": None, "phash_variants": None},
        {"image_id": "b", "source_id": "s", "sha256": "x", "rf_stem": None, "batch_id": None, "phash_variants": None},
        {"image_id": "c", "source_id": "s", "sha256": "y", "rf_stem": None, "batch_id": "B1", "phash_variants": None},
        {"image_id": "d", "source_id": "s", "sha256": "z", "rf_stem": None, "batch_id": "B1", "phash_variants": None},
    ]
    leaks = check_leakage(images, {"a": "train", "b": "test", "c": "train", "d": "val"}, 6)
    assert leaks["sha256"] == 1 and leaks["batch"] == 1


def test_greedy_balances_rare_class():
    rng = np.random.default_rng(0)
    vectors = {f"g{i}": np.array([rng.integers(1, 5), 1 if i % 10 == 0 else 0]) for i in range(100)}
    sizes = {k: 1 for k in vectors}
    assign = greedy_group_assignment(vectors, sizes, (0.7, 0.15, 0.15), seed=1)
    rare_per_split = [sum(vectors[k][1] for k, s in assign.items() if s == idx) for idx in range(3)]
    assert all(r >= 1 for r in rare_per_split)
    counts = np.bincount(list(assign.values()), minlength=3)
    assert abs(counts[0] / 100 - 0.7) < 0.1


def test_write_split_outputs(external, audit_runner, label_map, tmp_path):
    _dataset(external, n=20)
    cache = _cache(audit_runner(), tmp_path)
    result = make_split(cache, label_map, SplitSettings(name="unit"))
    out, rep = write_split(result, cache, tmp_path / "splits", tmp_path / "reports")
    manifest = json.loads((out / "split_manifest.json").read_text())
    assert manifest["leakage_check"]["status"] == "PASS"
    listed = sum(len((out / f"{s}.txt").read_text().split()) for s in ("train", "val", "test"))
    assert listed == len(result.assignments)
    assert "UNVERIFIED" in (rep / "split_report.md").read_text()
