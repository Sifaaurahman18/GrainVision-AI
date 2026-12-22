import shutil

from PIL import Image

from ml.dataset.duplicates import roboflow_stem

from .conftest import (
    SOURCE_ID,
    issue_codes,
    pattern_image,
    register,
    save_image,
    similar_copy,
    write_data_yaml,
    write_yolo_labels,
)


def _groups(result):
    return {i.rel_path: i.dup_group for s in result.sources for i in s.images}


def _labelled(root, rel_img, seed=None, img=None, split="train"):
    img = img if img is not None else pattern_image(seed)
    save_image(root / split / "images" / rel_img, img)
    write_yolo_labels(root / split / "labels" / (rel_img.rsplit(".", 1)[0] + ".txt"), ["0 0.5 0.5 0.2 0.2"])


def test_identical_files_grouped(external, audit_runner):
    root = register(external)
    write_data_yaml(root)
    _labelled(root, "a.png", seed=1)
    _labelled(root, "b.png", seed=2)
    shutil.copy(root / "train/images/a.png", root / "train/images/a_copy.png")
    shutil.copy(root / "train/labels/a.txt", root / "train/labels/a_copy.txt")
    result = audit_runner()
    groups = _groups(result)
    assert groups["train/images/a.png"] == groups["train/images/a_copy.png"] is not None
    assert groups["train/images/b.png"] is None
    reasons = {e.reason for e in result.dup_edges}
    assert "sha256" in reasons


def test_similar_images_grouped_but_different_not(external, audit_runner):
    root = register(external)
    write_data_yaml(root)
    base = pattern_image(5)
    _labelled(root, "orig.png", img=base)
    _labelled(root, "bright.png", img=similar_copy(base))
    _labelled(root, "rot90.png", img=base.transpose(Image.Transpose.ROTATE_90))
    _labelled(root, "other.png", seed=99)
    result = audit_runner()
    groups = _groups(result)
    g = groups["train/images/orig.png"]
    assert g is not None
    assert groups["train/images/bright.png"] == g
    assert groups["train/images/rot90.png"] == g  # dihedral pHash
    assert groups["train/images/other.png"] is None
    phash_edges = [e for e in result.dup_edges if e.reason == "phash"]
    assert all(e.distance <= 6 for e in phash_edges)


def test_threshold_configurable(external, audit_runner, settings):
    from dataclasses import replace

    root = register(external)
    write_data_yaml(root)
    base = pattern_image(5)
    _labelled(root, "orig.png", img=base)
    _labelled(root, "bright.png", img=similar_copy(base))
    strict = audit_runner(settings_override=replace(settings, phash_threshold=0, phash_dihedral=False))
    exact_hash_equal = strict.phash_data["test/src:train/images/orig.png"][0].tobytes() == \
        strict.phash_data["test/src:train/images/bright.png"][0].tobytes()
    grouped = _groups(strict)["train/images/orig.png"] is not None
    assert grouped == exact_hash_equal


def test_override_removes_phash_pair(external, audit_runner):
    root = register(external)
    write_data_yaml(root)
    base = pattern_image(5)
    _labelled(root, "orig.png", img=base)
    _labelled(root, "bright.png", img=similar_copy(base))
    pair = frozenset({f"{SOURCE_ID}:train/images/orig.png", f"{SOURCE_ID}:train/images/bright.png"})
    result = audit_runner(overrides={pair})
    assert _groups(result)["train/images/orig.png"] is None


def test_roboflow_stem_parsing():
    assert roboflow_stem("IMG_001_jpg.rf.0123456789abcdef0123456789abcdef.jpg") == "IMG_001_jpg"
    assert roboflow_stem("IMG_001.jpg") is None


def test_roboflow_augmentations_grouped_and_split_leak_flagged(external, audit_runner):
    root = register(external)
    write_data_yaml(root)
    # Dua "augmentasi" visual berbeda dari sumber yang sama, di split bawaan berbeda.
    _labelled(root, "s1_jpg.rf.aaaaaaaaaaaaaaaa.png", seed=1, split="train")
    _labelled(root, "s1_jpg.rf.bbbbbbbbbbbbbbbb.png", seed=2, split="valid")
    result = audit_runner()
    groups = _groups(result)
    assert groups["train/images/s1_jpg.rf.aaaaaaaaaaaaaaaa.png"] == groups["valid/images/s1_jpg.rf.bbbbbbbbbbbbbbbb.png"]
    assert issue_codes(result)["source_split_leakage"] == 1


def test_cross_source_duplicate(external, audit_runner):
    for sid in (SOURCE_ID, "test/other"):
        root = register(external, sid)
        write_data_yaml(root)
        _labelled(root, "same.png", seed=7)
    result = audit_runner(source_ids=(SOURCE_ID, "test/other"))
    assert issue_codes(result, SOURCE_ID)["cross_source_duplicate"] == 1
    assert issue_codes(result, "test/other")["cross_source_duplicate"] == 1
