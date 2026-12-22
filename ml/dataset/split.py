"""Pembagian train/val/test berbasis kelompok (group-aware) dengan stratifikasi greedy.

Kelompok = gabungan (union) dari: batch yang sama (metadata lokal), SHA-256 identik,
pHash mirip, dan nama asal Roboflow yang sama (gambar sumber + augmentasinya).
Satu kelompok selalu masuk ke satu split. Setelah split, kebocoran diperiksa ULANG
secara independen dari hash, bukan dari label kelompok.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .audit import AUDIT_CACHE, AUDITED
from .common import REPORTS_DIR, SPLITS_DIR, TOOL_VERSION, DatasetError, read_json, utc_now_iso, write_csv, write_json
from .config import SplitSettings
from .duplicates import _POPCOUNT
from .labels import LabelMap

SPLIT_NAMES = ("train", "val", "test")
SPLIT_REPORT_DIR = REPORTS_DIR / "dataset_split"


@dataclass
class SplitResult:
    settings: SplitSettings
    classes: list[str]
    assignments: dict[str, str]  # image_id -> split
    group_of: dict[str, str]
    excluded: dict[str, str]  # image_id -> alasan
    class_counts: dict[str, dict[str, int]]  # split -> kelas -> objek
    image_counts: dict[str, int]
    leakage: dict[str, int]
    warnings: list[str] = field(default_factory=list)
    unverified_objects: int = 0
    stratification_note: str = ""


def _image_class_vector(annotations: list[dict[str, Any]], classes: list[str], settings: SplitSettings) -> tuple[np.ndarray | None, str | None, int]:
    """Vektor jumlah objek per kelas; None + alasan jika gambar dikecualikan."""
    vec = np.zeros(len(classes), dtype=np.int64)
    unverified = 0
    for ann in annotations:
        if not ann["valid"]:
            if settings.invalid_annotation_policy == "exclude_image":
                return None, "anotasi tidak valid", 0
            continue
        if ann["status"] not in settings.include_statuses:
            if settings.non_included_label_policy == "exclude_image":
                return None, f"label berstatus {ann['status']} ('{ann['label']}')", 0
            continue
        vec[classes.index(ann["canonical"])] += 1
        unverified += ann["status"] == "unverified"
    return vec, None, unverified


def greedy_group_assignment(
    group_vectors: dict[str, np.ndarray],
    group_sizes: dict[str, int],
    ratios: tuple[float, ...],
    seed: int,
) -> dict[str, int]:
    """Tempatkan kelompok ke split dengan memaksimalkan 'kebutuhan' kelas & jumlah gambar tersisa.

    Kelompok yang berisi kelas paling langka ditempatkan lebih dulu (mirip iterative
    stratification), lalu kelompok besar. Deterministik untuk seed yang sama.
    """
    keys = sorted(group_vectors)
    if not keys:
        return {}
    rng = np.random.default_rng(seed)
    keys = [keys[i] for i in rng.permutation(len(keys))]
    mat = np.stack([group_vectors[k] for k in keys]).astype(float)
    sizes = np.array([group_sizes[k] for k in keys], dtype=float)
    r = np.array(ratios, dtype=float)
    total_c = mat.sum(axis=0)
    total_img = sizes.sum()
    target_c = np.outer(r, total_c)
    target_img = r * total_img
    safe_total = np.where(total_c > 0, total_c, 1.0)

    def rarity(idx: int) -> float:
        present = mat[idx] > 0
        return float(total_c[present].min()) if present.any() else float("inf")

    order = sorted(range(len(keys)), key=lambda i: (rarity(i), -sizes[i]))
    cur_c = np.zeros_like(target_c)
    cur_img = np.zeros_like(target_img)
    result: dict[str, int] = {}
    for idx in order:
        vec = mat[idx]
        present = np.nonzero(vec > 0)[0]
        need_img = (target_img - cur_img) / max(total_img, 1.0)
        if present.size:
            # Kebutuhan relatif untuk kelas paling langka di kelompok ini menentukan pilihan.
            rare = present[np.argmin(total_c[present])]
            need_c = (target_c[:, rare] - cur_c[:, rare]) / safe_total[rare]
        else:
            need_c = np.zeros_like(need_img)
        score = need_c + 0.25 * need_img
        score[r == 0] = -np.inf
        choice = int(np.argmax(score))
        result[keys[idx]] = choice
        cur_c[choice] += vec
        cur_img[choice] += sizes[idx]
    return result


def check_leakage(
    images: list[dict[str, Any]],
    assignments: dict[str, str],
    phash_threshold: int,
    overrides: set[frozenset[str]] | None = None,
) -> dict[str, int]:
    """Hitung pasangan lintas split yang berbagi sha256 / rf_stem / batch / pHash mirip.

    Pasangan pHash yang sudah ditinjau manual sebagai bukan duplikat (overrides) dilewati.
    """
    overrides = overrides or set()
    assigned = [img for img in images if img["image_id"] in assignments]
    leaks: dict[str, int] = {}
    for key_name, key_fn in (
        ("sha256", lambda i: i["sha256"]),
        ("roboflow_stem", lambda i: f"{i['source_id']}|{i['rf_stem']}" if i["rf_stem"] else None),
        ("batch", lambda i: f"{i['source_id']}|{i['batch_id']}" if i["batch_id"] else None),
    ):
        buckets: dict[str, set[str]] = defaultdict(set)
        for img in assigned:
            key = key_fn(img)
            if key:
                buckets[key].add(assignments[img["image_id"]])
        leaks[key_name] = sum(1 for s in buckets.values() if len(s) > 1)
    with_hash = [img for img in assigned if img.get("phash_variants")]
    count = 0
    if len(with_hash) > 1:
        variants = np.stack([np.stack([np.frombuffer(bytes.fromhex(h), dtype=np.uint8) for h in img["phash_variants"]]) for img in with_hash])
        base = variants[:, 0, :]
        splits = np.array([SPLIT_NAMES.index(assignments[img["image_id"]]) for img in with_hash])
        for i in range(len(with_hash) - 1):
            other = splits[i + 1 :] != splits[i]
            if not other.any():
                continue
            d1 = _POPCOUNT[np.bitwise_xor(variants[i + 1 :], base[i])].sum(axis=-1).min(axis=-1)
            d2 = _POPCOUNT[np.bitwise_xor(base[i + 1 :, None, :], variants[i][None])].sum(axis=-1).min(axis=-1)
            hits = np.nonzero((np.minimum(d1, d2) <= phash_threshold) & other)[0]
            for offset in hits:
                pair = frozenset((with_hash[i]["image_id"], with_hash[i + 1 + int(offset)]["image_id"]))
                count += pair not in overrides
    leaks["phash"] = count
    return leaks


def make_split(cache: dict[str, Any], label_map: LabelMap, settings: SplitSettings, overrides: set[frozenset[str]] | None = None) -> SplitResult:
    if cache.get("label_map_sha256") != label_map.sha256:
        raise DatasetError("label_map.yaml berubah sejak audit terakhir. Jalankan audit ulang sebelum split.")
    audited = {sid for sid, info in cache["sources"].items() if info["status"] == AUDITED}
    wanted = set(settings.sources) if settings.sources else audited
    missing = wanted - audited
    if missing:
        raise DatasetError(f"Sumber belum diaudit/tersedia: {sorted(missing)}")
    if settings.leave_source_out and settings.leave_source_out not in wanted:
        raise DatasetError(f"leave_source_out '{settings.leave_source_out}' tidak termasuk sumber split.")
    classes = label_map.canonical_names
    images = [img for img in cache["images"] if img["source_id"] in wanted]
    if not images:
        raise DatasetError("Tidak ada gambar untuk di-split (dataset kosong atau belum diaudit).")

    excluded: dict[str, str] = {}
    vectors: dict[str, np.ndarray] = {}
    unverified_total = 0
    for img in images:
        iid = img["image_id"]
        if not img["readable"]:
            excluded[iid] = "gambar tidak terbaca/tidak didukung"
            continue
        if not img["has_annotation_source"]:
            excluded[iid] = "tidak memiliki file anotasi (belum dilabeli)"
            continue
        vec, reason, unverified = _image_class_vector(img["annotations"], classes, settings)
        if vec is None:
            excluded[iid] = reason or "dikecualikan"
            continue
        if vec.sum() == 0 and not settings.include_background_images:
            excluded[iid] = "gambar tanpa objek (include_background_images=false)"
            continue
        vectors[iid] = vec
        unverified_total += unverified

    # Kelompok dari audit; kelompok dengan anggota yang dikecualikan tetap utuh untuk sisanya.
    group_of = {img["image_id"]: img["split_group"] for img in images if img["image_id"] in vectors}
    group_vec: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(len(classes), dtype=np.int64))
    group_size: Counter[str] = Counter()
    group_sources: dict[str, set[str]] = defaultdict(set)
    src_of = {img["image_id"]: img["source_id"] for img in images}
    for iid, gid in group_of.items():
        group_vec[gid] = group_vec[gid] + vectors[iid]
        group_size[gid] += 1
        group_sources[gid].add(src_of[iid])

    warnings: list[str] = []
    assignment_idx: dict[str, int] = {}
    ratios = settings.ratios
    if settings.leave_source_out:
        held = {g for g, srcs in group_sources.items() if settings.leave_source_out in srcs}
        rest = {g: group_vec[g] for g in group_vec if g not in held}
        tv = ratios[0] + ratios[1]
        sub = greedy_group_assignment(rest, dict(group_size), (ratios[0] / tv, ratios[1] / tv, 0.0), settings.seed)
        assignment_idx = {**sub, **{g: 2 for g in held}}
        note = f"Leave-source-out: seluruh kelompok yang menyentuh '{settings.leave_source_out}' masuk test."
    else:
        assignment_idx = greedy_group_assignment(dict(group_vec), dict(group_size), ratios, settings.seed)
        note = "Stratified group split (greedy, kelas langka ditempatkan lebih dulu)."

    assignments = {iid: SPLIT_NAMES[assignment_idx[gid]] for iid, gid in group_of.items()}
    class_counts = {s: {c: 0 for c in classes} for s in SPLIT_NAMES}
    image_counts = {s: 0 for s in SPLIT_NAMES}
    for iid, split in assignments.items():
        image_counts[split] += 1
        for c, n in zip(classes, vectors[iid]):
            class_counts[split][c] += int(n)

    totals = {c: sum(class_counts[s][c] for s in SPLIT_NAMES) for c in classes}
    if not settings.leave_source_out:
        for c in classes:
            if totals[c] == 0:
                warnings.append(f"Kelas '{c}' tidak memiliki objek sama sekali di data yang di-split.")
                continue
            for s, r in zip(SPLIT_NAMES, ratios):
                share = class_counts[s][c] / totals[c]
                if abs(share - r) > settings.max_class_share_deviation:
                    warnings.append(
                        f"Kelas '{c}': porsi {s} = {share:.2f} (target {r:.2f}). Stratifikasi tidak tercapai "
                        f"(total objek {totals[c]}, kelompok besar/kelas langka membatasi pilihan)."
                    )
                if r > 0 and class_counts[s][c] == 0:
                    warnings.append(f"Kelas '{c}' tidak ada di split {s}.")
    if group_size:
        biggest = max(group_size.values())
        n_total = sum(group_size.values())
        min_ratio = min(r for r in ratios if r > 0)
        if biggest / n_total > min_ratio / 2:
            warnings.append(f"Kelompok terbesar berisi {biggest} dari {n_total} gambar; dapat mengganggu proporsi split.")

    leakage = check_leakage(images, assignments, cache["phash_threshold"], overrides)
    return SplitResult(
        settings=settings,
        classes=classes,
        assignments=assignments,
        group_of=group_of,
        excluded=excluded,
        class_counts=class_counts,
        image_counts=image_counts,
        leakage=leakage,
        warnings=warnings,
        unverified_objects=unverified_total,
        stratification_note=note,
    )


def write_split(result: SplitResult, cache: dict[str, Any], splits_dir: Path = SPLITS_DIR, report_dir: Path = SPLIT_REPORT_DIR) -> tuple[Path, Path]:
    name = result.settings.name
    out = splits_dir / name
    rep = report_dir / name
    out.mkdir(parents=True, exist_ok=True)
    rep.mkdir(parents=True, exist_ok=True)
    for split in SPLIT_NAMES:
        ids = sorted(i for i, s in result.assignments.items() if s == split)
        (out / f"{split}.txt").write_text("".join(f"{i}\n" for i in ids), encoding="utf-8")
    leak_total = sum(result.leakage.values())
    manifest = {
        "name": name,
        "created_at": utc_now_iso(),
        "tool_version": TOOL_VERSION,
        "audit_generated_at": cache["generated_at"],
        "label_map_sha256": cache["label_map_sha256"],
        "settings": asdict(result.settings),
        "classes": result.classes,
        "image_counts": result.image_counts,
        "class_counts": result.class_counts,
        "excluded_images": len(result.excluded),
        "unverified_objects": result.unverified_objects,
        "leakage_check": {"status": "PASS" if leak_total == 0 else "FAIL", **result.leakage},
        "warnings": result.warnings,
        "sources": {sid: info for sid, info in cache["sources"].items()},
    }
    write_json(out / "split_manifest.json", manifest)
    src_of = {img["image_id"]: img for img in cache["images"]}
    write_csv(rep / "split_assignments.csv", ["image_id", "source_id", "rel_path", "split", "group"], (
        {"image_id": i, "source_id": src_of[i]["source_id"], "rel_path": src_of[i]["rel_path"], "split": s, "group": result.group_of[i]}
        for i, s in sorted(result.assignments.items())
    ))
    write_csv(rep / "excluded_images.csv", ["image_id", "reason"], (
        {"image_id": i, "reason": r} for i, r in sorted(result.excluded.items())
    ))
    write_csv(rep / "split_class_distribution.csv", ["split", "class", "n_objects", "share_of_class"], (
        {"split": s, "class": c, "n_objects": result.class_counts[s][c],
         "share_of_class": round(result.class_counts[s][c] / t, 4) if (t := sum(result.class_counts[x][c] for x in SPLIT_NAMES)) else ""}
        for s in SPLIT_NAMES for c in result.classes
    ))
    lines = [
        f"# Laporan Split Dataset — `{name}`",
        "",
        f"- Dibuat: {manifest['created_at']} · audit: {cache['generated_at']}",
        f"- Metode: {result.stratification_note}",
        f"- Rasio target train/val/test: {result.settings.ratios} · seed {result.settings.seed}",
        f"- Status label yang dipakai: {list(result.settings.include_statuses)}",
        f"- **Pemeriksaan kebocoran: {manifest['leakage_check']['status']}** "
        f"(sha256={result.leakage['sha256']}, roboflow_stem={result.leakage['roboflow_stem']}, "
        f"batch={result.leakage['batch']}, phash={result.leakage['phash']})",
        "",
    ]
    if result.unverified_objects:
        lines += [f"> **Peringatan:** {result.unverified_objects} objek masih berlabel UNVERIFIED. Split ini hanya untuk "
                  "eksperimen pipeline, bukan untuk evaluasi yang dilaporkan ke mitra.", ""]
    lines += ["| Split | Gambar | " + " | ".join(result.classes) + " |", "|---|---|" + "---|" * len(result.classes)]
    for s in SPLIT_NAMES:
        lines.append(f"| {s} | {result.image_counts[s]} | " + " | ".join(str(result.class_counts[s][c]) for c in result.classes) + " |")
    lines += ["", f"Gambar dikecualikan: {len(result.excluded)} (lihat `excluded_images.csv`)."]
    reasons = Counter(result.excluded.values())
    lines += [f"- {r}: {n}" for r, n in reasons.most_common()]
    lines += ["", "## Peringatan", ""] + ([f"- {w}" for w in result.warnings] or ["- Tidak ada."])
    (rep / "split_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out, rep


def load_cache(path: Path = AUDIT_CACHE) -> dict[str, Any]:
    if not path.exists():
        raise DatasetError("Belum ada hasil audit. Jalankan dulu: python -m ml.dataset audit")
    return read_json(path)
