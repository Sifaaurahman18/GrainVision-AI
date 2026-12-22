# GrainVision AI

**AI-Powered Paddy Quality Inspection and Robotic Sorting System**: sistem pendukung inspeksi kualitas gabah berbasis Computer Vision, dimulai sebagai prototipe digital.

> **Proyek ini masih dalam proses pengembangan (work in progress).** Belum ada produk yang siap dipakai.
>
> Status saat ini: **Phase 0.5, dataset engineering dan audit.**
> - Sudah ada: pipeline impor, audit, pemetaan label, dan split dataset (dengan unit test).
> - Belum ada: model terlatih, backend, frontend, simulator. Tidak ada metrik performa model, karena model belum dilatih.
> - Dataset publik yang baru diaudit berasal dari sedikit foto asli, jadi belum cukup untuk klaim akurasi.
>
> Laporan aplikasi ini nantinya **bukan** sertifikat SNI dan **bukan** hasil uji laboratorium resmi.

## Dokumen
- [docs/PHASE0_TECHNICAL_DESIGN.md](docs/PHASE0_TECHNICAL_DESIGN.md): arsitektur, stack, strategi dataset & ML, roadmap, risiko.
- [docs/DATASET_PIPELINE.md](docs/DATASET_PIPELINE.md): cara mengunduh, mengaudit, memetakan label, dan membagi dataset.

Dataset, bobot model, dan laporan audit **tidak** disertakan di repositori ini. Semuanya dibuat ulang secara lokal dengan perintah di bawah.
Dataset publik memiliki lisensi masing-masing (lihat `config/dataset_sources.yaml`).

## Setup (macOS)
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements/dev.txt      # tanpa PyTorch
cp .env.example .env                     # opsional: ROBOFLOW_API_KEY
python -m pytest tests                   # semua test harus lulus
```

## Perintah dataset
```bash
python -m ml.dataset status
python -m ml.dataset import-zip --source paddy-labelling/grain-label --version 1 --zip data/raw/roboflow/x.zip
python -m ml.dataset audit
python -m ml.dataset split
```

## Struktur
```
config/       konfigurasi yang bisa ditinjau: sumber dataset, label map, pipeline, review duplikat, ambang mutu
ml/dataset/   pipeline akuisisi, audit, label, split (Phase 0.5)
ml/           preprocessing · training · evaluation · inference · experiments (fase berikutnya)
backend/ frontend/ simulation/ hardware/   (fase berikutnya)
data/         TIDAK di-commit: raw (ZIP), external (hasil impor), processed (cache), splits
models/       TIDAK di-commit
reports/      laporan audit & split
docs/ scripts/ tests/
```
