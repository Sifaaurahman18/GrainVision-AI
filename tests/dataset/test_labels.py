import pytest

from ml.dataset.common import CONFIG_DIR, DatasetError
from ml.dataset.labels import load_label_map, parse_label_map

from .conftest import SOURCE_ID

BASE = {"canonical_classes": {"normal_grain": {"id": 0, "definition": "x"}}}


def test_resolve_statuses(label_map):
    assert label_map.resolve(SOURCE_ID, "grain").canonical == "normal_grain"
    assert label_map.resolve(SOURCE_ID, "grain").status == "unverified"
    rule = label_map.resolve(SOURCE_ID, "broken")
    assert rule.status == "quarantined" and rule.canonical is None


def test_unmapped_and_exact_match(label_map):
    assert label_map.resolve(SOURCE_ID, "Grain").status == "unmapped"  # beda huruf besar = beda label
    assert label_map.resolve(SOURCE_ID, "rice").status == "unmapped"
    assert label_map.resolve("unknown/source", "grain").status == "unmapped"
    assert label_map.resolve(SOURCE_ID, None).status == "unmapped"


@pytest.mark.parametrize(
    "rule, message",
    [
        ({"status": "verified", "canonical": "normal_grain"}, "verified_by"),
        ({"status": "unverified", "canonical": "nope", "reason": "r"}, "canonical"),
        ({"status": "quarantined", "canonical": "normal_grain", "reason": "r"}, "candidate_canonical"),
        ({"status": "quarantined"}, "reason"),
        ({"status": "merged", "canonical": "normal_grain"}, "status"),
    ],
)
def test_invalid_rules_rejected(rule, message):
    with pytest.raises(DatasetError, match=message):
        parse_label_map({**BASE, "sources": {"s": {"lbl": rule}}})


def test_verified_rule_ok():
    lm = parse_label_map({**BASE, "sources": {"s": {"lbl": {
        "status": "verified", "canonical": "normal_grain", "verified_by": "A", "verified_at": "2026-12-19"}}}})
    assert lm.resolve("s", "lbl").status == "verified"


def test_duplicate_canonical_ids_rejected():
    with pytest.raises(DatasetError, match="duplikat"):
        parse_label_map({"canonical_classes": {"a": {"id": 0, "definition": "x"}, "b": {"id": 0, "definition": "y"}}})


def test_project_label_map_is_valid_and_conservative():
    lm = load_label_map(CONFIG_DIR / "label_map.yaml")
    assert lm.canonical_names == ["normal_grain", "empty_grain", "damaged_discolored_grain", "foreign_material"]
    all_rules = [r for rules in lm.rules.values() for r in rules.values()]
    assert all(r.status != "verified" for r in all_rules), "Belum ada pemeriksaan visual; tidak boleh ada label verified."
    assert lm.resolve("paddy-labelling/grain-label", "Broken grain").status == "quarantined"
    assert lm.changelog
