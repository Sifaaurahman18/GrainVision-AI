"""CLI pipeline dataset GrainVision AI.

Contoh:
  python -m ml.dataset status
  python -m ml.dataset import-zip --source paddy-labelling/grain-label --version 1 --zip data/raw/roboflow/x.zip
  python -m ml.dataset download --source paddy-labelling/grain-label --version 1
  python -m ml.dataset audit
  python -m ml.dataset split
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from . import acquire
from .audit import AUDIT_CACHE, locate_source, run_audit, save_audit_cache
from .common import PROJECT_ROOT, DatasetError
from .config import get_source, load_duplicate_overrides, load_pipeline_config, load_sources
from .labels import load_label_map
from .reporting import AUDIT_REPORT_DIR, write_audit_reports
from .split import load_cache, make_split, write_split


def _rel(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def cmd_status(args: argparse.Namespace) -> int:
    sources = load_sources()
    print(f"{'SUMBER':45} {'STATUS':15} {'VERSI':8} {'FORMAT':7} LISENSI (config / README)")
    for source in sources:
        audit = locate_source(source)
        fmt = (audit.manifest or {}).get("format", "-")
        lic_export = (audit.manifest or {}).get("license_export_readme") or "-"
        status = audit.status.replace("_", " ")
        print(f"{source.id:45} {status:15} {audit.version or '-':8} {fmt:7} {source.license or 'BELUM DIISI'} / {lic_export}")
        if audit.error:
            print(f"    catatan: {audit.error}")
    return 0


def cmd_import_zip(args: argparse.Namespace) -> int:
    cfg = load_pipeline_config()
    source = get_source(args.source, load_sources())
    manifest = acquire.import_zip(source, Path(args.zip), args.version, cfg.imports, fmt=args.format)
    print(f"OK: {source.id} v{args.version} diimpor (format {manifest['format']}, {manifest['zip_members']} file).")
    print(f"    lisensi di README ekspor: {manifest['license_export_readme'] or 'tidak ditemukan'}")
    print("Langkah berikut: isi 'license' & 'version' di config/dataset_sources.yaml, lalu: python -m ml.dataset audit")
    return 0


def cmd_import_dir(args: argparse.Namespace) -> int:
    source = get_source(args.source, load_sources())
    manifest = acquire.import_dir(source, Path(args.path), args.version, fmt=args.format)
    print(f"OK: {source.id} v{args.version} disalin (format {manifest['format']}).")
    return 0


def cmd_download(args: argparse.Namespace) -> int:
    source = get_source(args.source, load_sources())
    print(f"Mengunduh {source.id} versi {args.version} via Roboflow API (API key dibaca dari environment, tidak ditampilkan) ...")
    try:
        manifest = acquire.download_roboflow(source, args.version, args.format)
    except acquire.AccessDeniedError as exc:
        print(f"DITOLAK: {exc}", file=sys.stderr)
        print(acquire.MANUAL_DOWNLOAD_HELP.format(url=source.url, source_id=source.id), file=sys.stderr)
        return 3
    print(f"OK: tersimpan sebagai v{manifest['version']} (format {manifest['format']}).")
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    cfg = load_pipeline_config()
    sources = load_sources()
    if args.source:
        sources = [get_source(s, sources) for s in args.source]
    label_map = load_label_map()
    overrides = load_duplicate_overrides()
    result = run_audit(sources, cfg.audit, label_map, overrides, progress=print)
    out = Path(args.out) if args.out else AUDIT_REPORT_DIR
    write_audit_reports(result, label_map, sources, out)
    save_audit_cache(result)
    print()
    for audit in result.sources:
        if audit.status == "AUDITED":
            errors = sum(i.severity == "error" for i in audit.issues)
            warns = sum(i.severity == "warning" for i in audit.issues)
            print(f"  {audit.source_id}: AUDITED {audit.version} — {len(audit.images)} gambar, "
                  f"{len(audit.annotations)} anotasi, {errors} error, {warns} warning")
        else:
            print(f"  {audit.source_id}: {audit.status.replace('_', ' ')}" + (f" ({audit.error})" if audit.error else ""))
    print(f"\nLaporan: {_rel(out)}/dataset_summary.md")
    print(f"Cache untuk split: {_rel(AUDIT_CACHE)}")
    return 0


def cmd_split(args: argparse.Namespace) -> int:
    cfg = load_pipeline_config()
    settings = cfg.split
    if args.name:
        settings = replace(settings, name=args.name)
    if args.leave_source_out:
        settings = replace(settings, leave_source_out=args.leave_source_out)
    settings.validate()
    result = make_split(load_cache(), load_label_map(), settings, load_duplicate_overrides())
    out, rep = write_split(result, load_cache())
    leak = sum(result.leakage.values())
    print(f"Split '{settings.name}': train={result.image_counts['train']} val={result.image_counts['val']} "
          f"test={result.image_counts['test']} · dikecualikan={len(result.excluded)}")
    print(f"Pemeriksaan kebocoran: {'PASS' if leak == 0 else 'FAIL'} {result.leakage}")
    for warning in result.warnings:
        print(f"  PERINGATAN: {warning}")
    print(f"Daftar split: {_rel(out)} · laporan: {_rel(rep)}/split_report.md")
    return 0 if leak == 0 else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m ml.dataset", description="Pipeline dataset GrainVision AI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("status", help="Tampilkan status setiap sumber dataset").set_defaults(func=cmd_status)

    p = sub.add_parser("import-zip", help="Impor ZIP yang diunduh manual dari browser")
    p.add_argument("--source", required=True)
    p.add_argument("--version", required=True, help="Nomor versi dataset di Roboflow, mis. 1")
    p.add_argument("--zip", required=True)
    p.add_argument("--format", default="auto", choices=["auto", "coco", "yolo"])
    p.set_defaults(func=cmd_import_zip)

    p = sub.add_parser("import-dir", help="Impor folder dataset yang sudah diekstrak (disalin)")
    p.add_argument("--source", required=True)
    p.add_argument("--version", required=True)
    p.add_argument("--path", required=True)
    p.add_argument("--format", default="auto", choices=["auto", "coco", "yolo"])
    p.set_defaults(func=cmd_import_dir)

    p = sub.add_parser("download", help="Unduh via Roboflow API (butuh ROBOFLOW_API_KEY)")
    p.add_argument("--source", required=True)
    p.add_argument("--version", required=True)
    p.add_argument("--format", default="coco", choices=["coco", "yolov8"])
    p.set_defaults(func=cmd_download)

    p = sub.add_parser("audit", help="Audit semua sumber dan tulis laporan")
    p.add_argument("--source", action="append", help="Batasi ke sumber tertentu (boleh berulang)")
    p.add_argument("--out", help="Folder laporan (default reports/dataset_audit)")
    p.set_defaults(func=cmd_audit)

    p = sub.add_parser("split", help="Buat split train/val/test bebas kebocoran dari hasil audit")
    p.add_argument("--name")
    p.add_argument("--leave-source-out")
    p.set_defaults(func=cmd_split)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except DatasetError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
