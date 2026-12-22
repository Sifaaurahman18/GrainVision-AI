"""Normalisasi label: label asli sumber -> kelas kanonik GrainVision, dengan status eksplisit.

Pencocokan label SELALU persis (case-sensitive) per sumber. Tidak ada penggabungan
otomatis berdasarkan kemiripan nama.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .common import DatasetError, load_yaml, sha256_file
from .config import LABEL_MAP_CONFIG

VERIFIED = "verified"
UNVERIFIED = "unverified"
QUARANTINED = "quarantined"
EXCLUDED = "excluded"
UNMAPPED = "unmapped"  # otomatis: label ditemukan di data tetapi tidak ada di label_map.yaml

RULE_STATUSES = {VERIFIED, UNVERIFIED, QUARANTINED, EXCLUDED}
CANONICAL_STATUSES = {VERIFIED, UNVERIFIED}  # status yang memiliki kelas kanonik

STATUS_DESCRIPTIONS = {
    VERIFIED: "Sudah diperiksa visual; dipetakan ke kelas kanonik.",
    UNVERIFIED: "Pemetaan sementara; belum diperiksa visual. Hanya untuk eksperimen.",
    QUARANTINED: "Ditahan; makna objek belum jelas (mis. mungkin beras, bukan gabah).",
    EXCLUDED: "Sengaja tidak dipakai (bukan objek target / label teknis).",
    UNMAPPED: "Belum ada aturan di config/label_map.yaml. Wajib diputuskan.",
}


@dataclass(frozen=True)
class LabelRule:
    original_label: str
    status: str
    canonical: str | None = None
    reason: str | None = None
    verified_by: str | None = None
    verified_at: str | None = None
    candidate_canonical: str | None = None


@dataclass
class LabelMap:
    canonical_classes: dict[str, dict[str, Any]]
    rules: dict[str, dict[str, LabelRule]]
    changelog: list[dict[str, Any]] = field(default_factory=list)
    sha256: str | None = None
    path: str | None = None

    @property
    def canonical_names(self) -> list[str]:
        return sorted(self.canonical_classes, key=lambda n: self.canonical_classes[n]["id"])

    def resolve(self, source_id: str, original_label: str | None) -> LabelRule:
        if original_label is None:
            return LabelRule(original_label="", status=UNMAPPED, reason="Label tidak diketahui (class id tidak dikenal).")
        rule = self.rules.get(source_id, {}).get(original_label)
        if rule is None:
            return LabelRule(original_label=original_label, status=UNMAPPED, reason=STATUS_DESCRIPTIONS[UNMAPPED])
        return rule


def parse_label_map(raw: dict[str, Any]) -> LabelMap:
    problems: list[str] = []
    classes_raw = raw.get("canonical_classes") or {}
    canonical: dict[str, dict[str, Any]] = {}
    seen_ids: set[int] = set()
    for name, spec in classes_raw.items():
        if not isinstance(spec, dict) or not isinstance(spec.get("id"), int):
            problems.append(f"Kelas kanonik '{name}' wajib memiliki 'id' integer.")
            continue
        if spec["id"] in seen_ids:
            problems.append(f"ID kelas kanonik duplikat: {spec['id']}")
        seen_ids.add(spec["id"])
        if not spec.get("definition"):
            problems.append(f"Kelas kanonik '{name}' wajib memiliki 'definition'.")
        canonical[name] = spec

    rules: dict[str, dict[str, LabelRule]] = {}
    for source_id, mapping in (raw.get("sources") or {}).items():
        rules[source_id] = {}
        for original, spec in (mapping or {}).items():
            original = str(original)
            if not isinstance(spec, dict):
                problems.append(f"[{source_id}] '{original}': aturan harus berupa mapping.")
                continue
            status = spec.get("status")
            target = spec.get("canonical")
            where = f"[{source_id}] '{original}'"
            if status not in RULE_STATUSES:
                problems.append(f"{where}: status '{status}' tidak valid ({sorted(RULE_STATUSES)}).")
                continue
            if status in CANONICAL_STATUSES:
                if target not in canonical:
                    problems.append(f"{where}: status {status} wajib memiliki 'canonical' yang terdaftar.")
            elif target is not None:
                problems.append(f"{where}: status {status} tidak boleh memiliki 'canonical' (pakai candidate_canonical).")
            if status == VERIFIED and not (spec.get("verified_by") and spec.get("verified_at")):
                problems.append(f"{where}: status verified wajib mengisi verified_by dan verified_at.")
            if status in {QUARANTINED, EXCLUDED, UNVERIFIED} and not spec.get("reason"):
                problems.append(f"{where}: status {status} wajib mengisi 'reason'.")
            rules[source_id][original] = LabelRule(
                original_label=original,
                status=status,
                canonical=target if status in CANONICAL_STATUSES else None,
                reason=spec.get("reason"),
                verified_by=spec.get("verified_by"),
                verified_at=None if spec.get("verified_at") is None else str(spec.get("verified_at")),
                candidate_canonical=spec.get("candidate_canonical"),
            )
    if problems:
        raise DatasetError("label_map.yaml tidak valid:\n  - " + "\n  - ".join(problems))
    return LabelMap(canonical_classes=canonical, rules=rules, changelog=list(raw.get("changelog") or []))


def load_label_map(path: Path = LABEL_MAP_CONFIG) -> LabelMap:
    label_map = parse_label_map(load_yaml(path))
    label_map.sha256 = sha256_file(path)
    label_map.path = str(path)
    return label_map
