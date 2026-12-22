"""Penulisan laporan audit (Markdown, JSON, CSV, HTML review duplikat).

Laporan ditulis untuk agregat semua sumber di reports/dataset_audit/ dan per sumber di
reports/dataset_audit/sources/<slug>/. Sumber yang belum diunduh tampil NOT DOWNLOADED
tanpa angka apa pun.
"""

from __future__ import annotations

import html
import os
import statistics
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .audit import AUDITED, AuditResult, Issue, SourceAudit
from .common import REPORTS_DIR, TOOL_VERSION, source_slug, write_csv, write_json
from .config import SourceConfig
from .labels import STATUS_DESCRIPTIONS, LabelMap

AUDIT_REPORT_DIR = REPORTS_DIR / "dataset_audit"

ISSUE_DESCRIPTIONS = {
    "empty_dataset": "Folder dataset tidak berisi gambar.",
    "unsupported_format": "Ekstensi file tidak termasuk audit.image_extensions.",
    "corrupt": "Gambar gagal dibuka/didekode penuh (rusak atau terpotong).",
    "too_large": "Jumlah piksel melebihi audit.max_image_pixels.",
    "extension_format_mismatch": "Ekstensi file tidak sesuai isi sebenarnya.",
    "exif_orientation": "Ada tag rotasi EXIF; bbox bisa tidak cocok dengan tampilan.",
    "very_small_image": "Gambar lebih kecil dari 32 px.",
    "image_without_annotation_file": "Gambar tanpa file/entri anotasi.",
    "empty_annotation": "File anotasi ada tetapi kosong (latar atau objek terlewat).",
    "annotation_without_image": "Anotasi/file label tanpa gambar pasangan.",
    "image_listed_but_missing": "COCO mencantumkan gambar yang filenya tidak ada.",
    "declared_size_mismatch": "Ukuran di COCO berbeda dari ukuran file sebenarnya.",
    "malformed_line": "Baris label YOLO tidak sesuai format.",
    "malformed_bbox": "bbox COCO tidak berupa 4 angka.",
    "invalid_value": "Koordinat NaN/Inf.",
    "unknown_class_id": "Class id tidak terdaftar di daftar kelas.",
    "zero_or_negative_area": "Lebar atau tinggi bbox <= 0.",
    "bbox_out_of_bounds": "bbox keluar dari batas gambar (melewati toleransi).",
    "tiny_box": "Sisi bbox lebih kecil dari audit.min_box_side_px.",
    "polygon_converted_to_bbox": "Anotasi poligon (segmentasi) dikonversi ke bbox.",
    "missing_class_names": "Tidak ada daftar nama kelas.",
    "class_names_conflict": "Daftar kelas berbeda antar file.",
    "unknown_annotation_format": "Format anotasi tidak dikenali.",
    "unmapped_label": "Label belum punya aturan di config/label_map.yaml.",
    "quarantined_label": "Label sedang dikarantina.",
    "license_unknown": "Lisensi belum tercatat.",
    "license_mismatch": "Lisensi di config berbeda dari README ekspor.",
    "license_not_verified": "Lisensi belum diverifikasi manusia.",
    "augmented_export": "Ekspor berisi gambar augmentasi.",
    "declared_count_differs": "Jumlah gambar di README berbeda dari yang terbaca.",
    "cross_source_duplicate": "Gambar duplikat/mirip ditemukan di lebih dari satu sumber.",
    "source_split_leakage": "Split bawaan sumber (train/valid/test) berisi gambar duplikat/mirip lintas split.",
    "unregistered_folder": "Folder dataset tanpa manifest; tidak diaudit.",
    "path_outside_dataset": "Path gambar menunjuk ke luar folder dataset.",
    "malformed_coco_image": "Entri gambar COCO tidak lengkap.",
}

ANNOTATION_CODES = {
    "malformed_line", "malformed_bbox", "invalid_value", "unknown_class_id", "zero_or_negative_area",
    "bbox_out_of_bounds", "annotation_without_image", "image_listed_but_missing",
}

IMAGE_FIELDS = [
    "source_id", "image_id", "rel_path", "orig_split", "extension", "pil_format", "file_size", "width", "height",
    "readable", "error", "sha256", "phash", "rf_stem", "batch_id", "annotation_ref", "has_annotation_source",
    "n_annotations", "n_valid_annotations", "dup_group",
]
ANNOTATION_FIELDS = [
    "source_id", "image_id", "image_rel_path", "ann_ref", "original_class_id", "original_label", "canonical_label",
    "mapping_status", "x_min", "y_min", "x_max", "y_max", "box_w", "box_h", "rel_area", "valid", "issues",
]
CLASS_FIELDS = [
    "source_id", "original_class_id", "original_label", "mapping_status", "canonical_label", "n_objects",
    "n_valid_objects", "n_images", "median_box_w_px", "median_box_h_px", "min_box_side_px", "median_rel_area",
]
DUP_FIELDS = [
    "group_id", "group_size", "image_id", "source_id", "rel_path", "orig_split", "reasons", "min_phash_distance",
    "cross_source", "split_leak_in_source",
]
INVALID_FIELDS = ["source_id", "severity", "code", "ref", "detail"]


def _median(values: list[float]) -> float | None:
    return round(statistics.median(values), 3) if values else None


# ------------------------------------------------------------------ statistik

def class_rows(audit: SourceAudit, label_map: LabelMap) -> list[dict[str, Any]]:
    per_label: dict[tuple[Any, Any], list] = defaultdict(list)
    for ann in audit.annotations:
        per_label[(ann.original_class_id, ann.original_label)].append(ann)
    for cid, name in audit.class_names.items():
        per_label.setdefault((cid, name), [])
    rows = []
    for (cid, label), anns in sorted(per_label.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1]))):
        rule = label_map.resolve(audit.source_id, label)
        boxes = [a for a in anns if a.valid and a.box_w is not None]
        rows.append(
            {
                "source_id": audit.source_id,
                "original_class_id": cid,
                "original_label": label,
                "mapping_status": rule.status,
                "canonical_label": rule.canonical,
                "n_objects": len(anns),
                "n_valid_objects": sum(a.valid for a in anns),
                "n_images": len({a.image_id for a in anns}),
                "median_box_w_px": _median([a.box_w for a in boxes]),
                "median_box_h_px": _median([a.box_h for a in boxes]),
                "min_box_side_px": round(min(min(a.box_w, a.box_h) for a in boxes), 3) if boxes else None,
                "median_rel_area": _median([a.rel_area for a in boxes if a.rel_area is not None]),
            }
        )
    return rows


def source_stats(audit: SourceAudit, cfg: SourceConfig | None, label_map: LabelMap) -> dict[str, Any]:
    base: dict[str, Any] = {
        "source_id": audit.source_id,
        "status": audit.status,
        "version": audit.version,
        "error": audit.error,
        "available_versions": audit.available_versions,
        "url": cfg.url if cfg else None,
        "license_config": cfg.license if cfg else None,
        "license_verified": cfg.license_verified if cfg else False,
    }
    if audit.status != AUDITED:
        return base
    imgs = audit.images
    readable = [i for i in imgs if i.readable]
    errors = Counter((i.error or "").split(":", 1)[0] for i in imgs if i.error)
    issue_counts = Counter((iss.severity, iss.code) for iss in audit.issues)
    sha_counts = Counter(i.sha256 for i in imgs)
    dup_groups = {i.dup_group for i in imgs if i.dup_group}
    readme = (audit.manifest or {}).get("export_readme") or {}
    base.update(
        {
            "root": audit.root,
            "format": audit.format,
            "import_method": (audit.manifest or {}).get("method"),
            "imported_at": (audit.manifest or {}).get("imported_at"),
            "license_export_readme": readme.get("license"),
            "augmentation_applied_per_readme": readme.get("augmentation_applied"),
            "declared_images_per_readme": readme.get("declared_images"),
            "images": {
                "files": len(imgs),
                "readable": len(readable),
                "corrupt": errors.get("corrupt", 0),
                "unsupported_format": errors.get("unsupported_format", 0),
                "too_large": errors.get("too_large", 0),
                "by_extension": dict(Counter(i.extension for i in imgs)),
                "by_decoded_format": dict(Counter(i.pil_format for i in readable)),
                "by_original_split": dict(Counter(str(i.orig_split) for i in imgs)),
                "width": {"min": min((i.width for i in readable), default=None),
                          "median": _median([i.width for i in readable]),
                          "max": max((i.width for i in readable), default=None)},
                "height": {"min": min((i.height for i in readable), default=None),
                           "median": _median([i.height for i in readable]),
                           "max": max((i.height for i in readable), default=None)},
                "top_sizes": [f"{w}x{h}: {n}" for (w, h), n in Counter((i.width, i.height) for i in readable).most_common(5)],
                "with_annotation_source": sum(i.has_annotation_source for i in imgs),
                "without_annotation_source": sum(not i.has_annotation_source for i in imgs),
                "with_zero_annotations": sum(i.has_annotation_source and i.n_annotations == 0 for i in imgs),
            },
            "annotations": {
                "total": len(audit.annotations),
                "valid": sum(a.valid for a in audit.annotations),
                "invalid": sum(not a.valid for a in audit.annotations),
                "orphan_annotations": issue_counts.get(("error", "annotation_without_image"), 0),
                "listed_images_missing": issue_counts.get(("error", "image_listed_but_missing"), 0),
                "by_mapping_status": dict(Counter(a.mapping_status for a in audit.annotations)),
            },
            "class_names": {str(k): v for k, v in sorted(audit.class_names.items(), key=lambda kv: str(kv[0]))},
            "classes": class_rows(audit, label_map),
            "duplicates": {
                "exact_sha256_groups": sum(1 for n in sha_counts.values() if n > 1),
                "images_in_exact_groups": sum(n for n in sha_counts.values() if n > 1),
                "duplicate_groups_any_reason": len(dup_groups),
                "images_in_duplicate_groups": sum(1 for i in imgs if i.dup_group),
                "source_split_leakage_groups": issue_counts.get(("warning", "source_split_leakage"), 0),
                "cross_source_groups": issue_counts.get(("warning", "cross_source_duplicate"), 0),
            },
            "issues": {f"{sev}:{code}": n for (sev, code), n in sorted(issue_counts.items())},
        }
    )
    return base


# ------------------------------------------------------------------ duplikat

def duplicate_rows(result: AuditResult, source_ids: set[str]) -> list[dict[str, Any]]:
    images = {i.image_id: i for i in result.all_images()}
    reasons: dict[str, set[str]] = defaultdict(set)
    min_dist: dict[str, int] = {}
    for e in result.dup_edges:
        for node in (e.a, e.b):
            reasons[node].add(e.reason)
            if e.reason == "phash" and e.distance is not None:
                min_dist[node] = min(min_dist.get(node, 999), e.distance)
    groups: dict[str, list[str]] = defaultdict(list)
    for img in images.values():
        if img.dup_group:
            groups[img.dup_group].append(img.image_id)
    rows = []
    for gid in sorted(groups):
        members = sorted(groups[gid])
        if not any(images[m].source_id in source_ids for m in members):
            continue
        srcs = {images[m].source_id for m in members}
        for m in members:
            img = images[m]
            same_src_splits = {images[x].orig_split for x in members if images[x].source_id == img.source_id}
            rows.append(
                {
                    "group_id": gid,
                    "group_size": len(members),
                    "image_id": m,
                    "source_id": img.source_id,
                    "rel_path": img.rel_path,
                    "orig_split": img.orig_split,
                    "reasons": ";".join(sorted(reasons.get(m, []))),
                    "min_phash_distance": min_dist.get(m),
                    "cross_source": len(srcs) > 1,
                    "split_leak_in_source": len(same_src_splits) > 1,
                    "review_decision": "",
                }
            )
    return rows


def write_duplicate_review_html(path: Path, rows: list[dict[str, Any]], result: AuditResult) -> None:
    roots = {s.source_id: Path(s.root) for s in result.sources if s.root}
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row["group_id"]].append(row)
    parts = [
        "<!DOCTYPE html><html lang='id'><head><meta charset='utf-8'><title>Review duplikat — GrainVision</title>",
        "<style>body{font-family:system-ui,sans-serif;margin:24px;color:#0f172a}"
        ".g{border:1px solid #cbd5e1;border-radius:8px;padding:12px;margin:12px 0}"
        ".imgs{display:flex;flex-wrap:wrap;gap:12px}figure{margin:0;width:200px;font-size:11px}"
        "img{width:200px;height:200px;object-fit:contain;background:#f1f5f9}.warn{color:#c2410c;font-weight:600}</style>",
        "</head><body><h1>Review kelompok duplikat / mirip</h1>",
        f"<p>Ambang pHash: {result.settings.phash_threshold} bit (hash {result.settings.phash_hash_size}x"
        f"{result.settings.phash_hash_size}, dihedral={result.settings.phash_dihedral}). "
        "Tidak ada gambar yang dihapus. Jika sebuah pasangan pHash ternyata <b>bukan</b> duplikat, catat di "
        "<code>config/duplicate_review.yaml</code> lalu jalankan audit ulang. Duplikat SHA-256 tidak dapat di-override.</p>",
        f"<p>Jumlah kelompok: {len(groups)}</p>",
    ]
    for gid, members in groups.items():
        flags = []
        if members[0]["cross_source"]:
            flags.append("LINTAS SUMBER")
        if any(m["split_leak_in_source"] for m in members):
            flags.append("BOCOR SPLIT BAWAAN")
        parts.append(f"<div class='g'><h3>{gid} — {len(members)} gambar <span class='warn'>{' · '.join(flags)}</span></h3><div class='imgs'>")
        for m in members:
            src = roots.get(m["source_id"])
            img_src = os.path.relpath(src / m["rel_path"], path.parent) if src else ""
            parts.append(
                f"<figure><img loading='lazy' src='{html.escape(Path(img_src).as_posix())}'>"
                f"<figcaption>{html.escape(m['image_id'])}<br>split: {html.escape(str(m['orig_split']))} · "
                f"alasan: {html.escape(m['reasons'])} · jarak pHash min: {m['min_phash_distance']}</figcaption></figure>"
            )
        parts.append("</div></div>")
    parts.append("</body></html>")
    path.write_text("".join(parts), encoding="utf-8")


# ------------------------------------------------------------------ markdown

def _summary_md(stats: list[dict[str, Any]], result: AuditResult) -> str:
    lines = [
        "# Ringkasan Audit Dataset — GrainVision AI",
        "",
        f"- Dibuat: {result.generated_at} (tool v{TOOL_VERSION})",
        f"- label_map.yaml SHA-256: `{result.label_map_sha256}`",
        f"- Ambang pHash: {result.settings.phash_threshold} (hash {result.settings.phash_hash_size}, dihedral={result.settings.phash_dihedral})",
        "",
        "> Semua angka di bawah dihitung dari file yang benar-benar dibaca. Sumber berstatus",
        "> NOT DOWNLOADED tidak memiliki angka apa pun.",
        "",
        "| Sumber | Status | Versi | Format | Gambar | Terbaca | Anotasi (valid/total) | Kelompok duplikat |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for s in stats:
        if s["status"] == AUDITED:
            a = s["annotations"]
            lines.append(
                f"| `{s['source_id']}` | {s['status']} | {s['version']} | {s['format']} | {s['images']['files']} | "
                f"{s['images']['readable']} | {a['valid']}/{a['total']} | {s['duplicates']['duplicate_groups_any_reason']} |"
            )
        else:
            lines.append(f"| `{s['source_id']}` | **{s['status'].replace('_', ' ')}** | — | — | — | — | — | — |")
    for s in stats:
        lines += ["", f"## {s['source_id']}", ""]
        if s["status"] != AUDITED:
            lines.append(f"**Status: {s['status'].replace('_', ' ')}.** Belum ada angka audit.")
            if s.get("error"):
                lines.append(f"\nCatatan: {s['error']}")
            if s.get("url"):
                lines.append(f"\nURL: {s['url']}")
            continue
        im, an, du = s["images"], s["annotations"], s["duplicates"]
        lines += [
            f"- Folder: `{s['root']}` · metode impor: {s['import_method']} · diimpor: {s['imported_at']}",
            f"- Lisensi (config): {s['license_config'] or 'BELUM DIISI'} · verified: {s['license_verified']} · "
            f"(README ekspor): {s['license_export_readme'] or 'tidak ada'}",
            f"- Augmentasi menurut README: {s['augmentation_applied_per_readme']}",
            f"- Gambar: {im['files']} file, {im['readable']} terbaca, {im['corrupt']} rusak, "
            f"{im['unsupported_format']} format tidak didukung, {im['too_large']} terlalu besar",
            f"- Split bawaan: {im['by_original_split']}",
            f"- Dimensi (W): min {im['width']['min']} / median {im['width']['median']} / max {im['width']['max']}; "
            f"(H): min {im['height']['min']} / median {im['height']['median']} / max {im['height']['max']}",
            f"- Ukuran terbanyak: {', '.join(im['top_sizes']) or '-'}",
            f"- Gambar tanpa file anotasi: {im['without_annotation_source']} · anotasi kosong: {im['with_zero_annotations']}",
            f"- Anotasi: {an['total']} total, {an['valid']} valid, {an['invalid']} tidak valid, "
            f"{an['orphan_annotations']} tanpa gambar, {an['listed_images_missing']} gambar tercantum tetapi hilang",
            f"- Status pemetaan: {an['by_mapping_status']}",
            f"- Duplikat SHA-256: {du['exact_sha256_groups']} kelompok ({du['images_in_exact_groups']} gambar); "
            f"semua alasan: {du['duplicate_groups_any_reason']} kelompok ({du['images_in_duplicate_groups']} gambar); "
            f"bocor split bawaan: {du['source_split_leakage_groups']}; lintas sumber: {du['cross_source_groups']}",
            "",
            "| Class id | Label asli | Status | Kanonik | Objek | Valid | Gambar | Median W×H px | Sisi min px |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for c in s["classes"]:
            lines.append(
                f"| {c['original_class_id']} | {c['original_label']} | {c['mapping_status']} | {c['canonical_label'] or '—'} | "
                f"{c['n_objects']} | {c['n_valid_objects']} | {c['n_images']} | {c['median_box_w_px']}×{c['median_box_h_px']} | {c['min_box_side_px']} |"
            )
    return "\n".join(lines) + "\n"


def _issues_md(audits: list[SourceAudit]) -> str:
    lines = ["# Masalah Dataset", "", "Daftar masalah dari audit. Severity: **error** (harus ditangani sebelum training), "
             "**warning** (perlu ditinjau), **info** (catatan).", ""]
    for audit in audits:
        lines += [f"## {audit.source_id}", ""]
        if audit.status != AUDITED:
            lines.append(f"Status {audit.status.replace('_', ' ')} — tidak ada data untuk diperiksa.")
            for iss in audit.issues:
                lines.append(f"- {iss.severity}: `{iss.code}` — {iss.detail}")
            lines.append("")
            continue
        by_code: dict[tuple[str, str], list[Issue]] = defaultdict(list)
        for iss in audit.issues:
            by_code[(iss.severity, iss.code)].append(iss)
        if not by_code:
            lines += ["Tidak ada masalah terdeteksi.", ""]
            continue
        order = {"error": 0, "warning": 1, "info": 2}
        lines += ["| Severity | Kode | Jumlah | Arti |", "|---|---|---|---|"]
        for (sev, code), items in sorted(by_code.items(), key=lambda kv: (order[kv[0][0]], kv[0][1])):
            lines.append(f"| {sev} | `{code}` | {len(items)} | {ISSUE_DESCRIPTIONS.get(code, '')} |")
        lines.append("")
        for (sev, code), items in sorted(by_code.items(), key=lambda kv: (order[kv[0][0]], kv[0][1])):
            lines.append(f"<details><summary>{sev} · {code} ({len(items)}) — contoh maks. 20</summary>\n")
            for iss in items[:20]:
                lines.append(f"- `{iss.path}` — {iss.detail}")
            lines.append("\n</details>\n")
    return "\n".join(lines) + "\n"


def _label_md(audits: list[SourceAudit], label_map: LabelMap) -> str:
    lines = [
        "# Laporan Pemetaan Label",
        "",
        f"- Konfigurasi: `{label_map.path}`",
        f"- SHA-256: `{label_map.sha256}`",
        "- Pencocokan label persis per sumber (case-sensitive). Tidak ada penggabungan otomatis berdasarkan nama.",
        "",
        "## Status",
        "",
        "| Status | Arti |",
        "|---|---|",
    ]
    lines += [f"| `{k}` | {v} |" for k, v in STATUS_DESCRIPTIONS.items()]
    lines += ["", "## Kelas kanonik", "", "| ID | Nama | Definisi |", "|---|---|---|"]
    for name in label_map.canonical_names:
        spec = label_map.canonical_classes[name]
        lines.append(f"| {spec['id']} | `{name}` | {' '.join(str(spec['definition']).split())} |")
    for audit in audits:
        lines += ["", f"## {audit.source_id}", ""]
        configured = label_map.rules.get(audit.source_id, {})
        if audit.status != AUDITED:
            lines.append(f"Status {audit.status.replace('_', ' ')}: label sebenarnya belum diketahui. Aturan yang sudah disiapkan:")
            lines.append("")
            if not configured:
                lines.append("_(belum ada aturan)_")
            for label, rule in configured.items():
                lines.append(f"- `{label}` → {rule.status} / {rule.canonical or rule.candidate_canonical or '—'} — {rule.reason or ''}")
            continue
        counts = Counter(a.original_label for a in audit.annotations)
        labels = set(counts) | set(audit.class_names.values())
        lines += ["| Label asli | Objek | Status | Kanonik | Alasan | Diverifikasi |", "|---|---|---|---|---|---|"]
        for label in sorted(labels, key=str):
            rule = label_map.resolve(audit.source_id, label)
            verified = f"{rule.verified_by} ({rule.verified_at})" if rule.verified_by else "—"
            lines.append(
                f"| `{label}` | {counts.get(label, 0)} | {rule.status} | {rule.canonical or '—'} | "
                f"{' '.join((rule.reason or '').split())} | {verified} |"
            )
        unused = sorted(set(configured) - labels)
        if unused:
            lines += ["", f"Aturan di config yang labelnya **tidak ditemukan** di data: {', '.join(f'`{u}`' for u in unused)}"]
    lines += ["", "## Riwayat perubahan (changelog label_map.yaml)", ""]
    if not label_map.changelog:
        lines.append("_(kosong)_")
    for entry in label_map.changelog:
        lines.append(f"- {entry.get('date')} · {entry.get('author')}: {entry.get('change')}")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ bundel

def _write_bundle(out_dir: Path, audits: list[SourceAudit], result: AuditResult, label_map: LabelMap,
                  cfg_by_id: dict[str, SourceConfig]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = {a.source_id for a in audits}
    stats = [source_stats(a, cfg_by_id.get(a.source_id), label_map) for a in audits]
    write_json(out_dir / "dataset_summary.json", {
        "generated_at": result.generated_at,
        "tool_version": TOOL_VERSION,
        "label_map_sha256": result.label_map_sha256,
        "audit_settings": asdict(result.settings),
        "sources": stats,
    })
    (out_dir / "dataset_summary.md").write_text(_summary_md(stats, result), encoding="utf-8")
    write_csv(out_dir / "image_inventory.csv", IMAGE_FIELDS, (asdict(i) for a in audits for i in a.images))
    write_csv(out_dir / "annotation_inventory.csv", ANNOTATION_FIELDS, (asdict(x) for a in audits for x in a.annotations))
    write_csv(out_dir / "class_distribution.csv", CLASS_FIELDS,
              (row for a in audits if a.status == AUDITED for row in class_rows(a, label_map)))
    dup_rows = duplicate_rows(result, ids)
    write_csv(out_dir / "duplicate_groups.csv", DUP_FIELDS + ["review_decision"], dup_rows)
    write_duplicate_review_html(out_dir / "duplicate_review.html", dup_rows, result)
    write_csv(out_dir / "invalid_annotations.csv", INVALID_FIELDS, (
        {"source_id": i.source_id, "severity": i.severity, "code": i.code, "ref": i.path, "detail": i.detail}
        for a in audits for i in a.issues if i.code in ANNOTATION_CODES
    ))
    (out_dir / "label_mapping_report.md").write_text(_label_md(audits, label_map), encoding="utf-8")
    (out_dir / "dataset_issues.md").write_text(_issues_md(audits), encoding="utf-8")


def write_audit_reports(result: AuditResult, label_map: LabelMap, sources: list[SourceConfig],
                        out_dir: Path = AUDIT_REPORT_DIR) -> list[Path]:
    cfg_by_id = {s.id: s for s in sources}
    _write_bundle(out_dir, result.sources, result, label_map, cfg_by_id)
    written = [out_dir]
    for audit in result.sources:
        sub = out_dir / "sources" / source_slug(audit.source_id)
        _write_bundle(sub, [audit], result, label_map, cfg_by_id)
        written.append(sub)
    return written
