# Pipeline Dataset & Audit (Phase 0.5)

Status: **terimplementasi dan teruji dengan fixture sintetis.** Belum ada dataset gabah asli yang diaudit
(lihat [reports/dataset_audit/dataset_summary.md](../reports/dataset_audit/dataset_summary.md)).

PyTorch tidak dibutuhkan pada tahap ini. Dependensinya ada di [requirements/dataset.txt](../requirements/dataset.txt).

## 1. Alur

```mermaid
flowchart LR
  Z[ZIP dari browser<br>data/raw/roboflow/] -->|import-zip| E
  API[Roboflow API<br>opsional] -->|download| E
  E[data/external/&lt;slug&gt;/v&lt;N&gt;/<br>+ _grainvision_source.json] -->|audit| R[reports/dataset_audit/]
  E -->|audit| C[data/processed/audit/audit_index.json]
  L[config/label_map.yaml] --> R
  DR[config/duplicate_review.yaml] --> R
  C -->|split| S[data/splits/&lt;nama&gt;/train.txt val.txt test.txt]
  S --> SR[reports/dataset_split/&lt;nama&gt;/]
```

| Modul | Tanggung jawab |
|---|---|
| [ml/dataset/acquire.py](../ml/dataset/acquire.py) | Impor ZIP/folder, unduhan Roboflow SDK, manifest sumber |
| [ml/dataset/readers.py](../ml/dataset/readers.py) | Deteksi & parsing format YOLO dan COCO |
| [ml/dataset/images.py](../ml/dataset/images.py) | Buka gambar satu per satu: format, dimensi, rusak, SHA-256, pHash 8 varian |
| [ml/dataset/audit.py](../ml/dataset/audit.py) | Validasi bbox, pemetaan label, issue, pengelompokan duplikat |
| [ml/dataset/duplicates.py](../ml/dataset/duplicates.py) | SHA-256, jarak Hamming pHash, nama asal Roboflow, union-find |
| [ml/dataset/labels.py](../ml/dataset/labels.py) | Label map berstatus (verified/unverified/quarantined/excluded/unmapped) |
| [ml/dataset/split.py](../ml/dataset/split.py) | Stratified group split + pemeriksaan kebocoran independen |
| [ml/dataset/reporting.py](../ml/dataset/reporting.py) | 9 laporan wajib + `duplicate_review.html` |
| [ml/dataset/cli.py](../ml/dataset/cli.py) | Perintah `status`, `import-zip`, `import-dir`, `download`, `audit`, `split` |

## 2. Mengunduh dataset secara manual (disarankan)

API key tidak wajib.

1. Buka halaman dataset di browser, misalnya https://universe.roboflow.com/paddy-labelling/grain-label. Login dengan akun Roboflow gratis bila diminta.
2. Catat dari halaman itu: **lisensi**, **nomor versi**, jumlah gambar, dan apakah versi tersebut memakai augmentasi.
   **Utamakan versi tanpa augmentasi.**
3. Klik **Download Dataset**, pilih format **COCO** (disarankan) atau **YOLOv8**, lalu pilih *Download zip to computer*.
4. Pindahkan ZIP ke `data/raw/roboflow/`, kemudian jalankan:

```bash
source .venv/bin/activate
python -m ml.dataset import-zip --source paddy-labelling/grain-label --version 1 \
    --zip data/raw/roboflow/<nama-file>.zip
```

5. Isi `license` (persis seperti di halaman), `attribution`, dan `version` di
   [config/dataset_sources.yaml](../config/dataset_sources.yaml). Set `license_verified: true` hanya setelah Anda memeriksanya sendiri.

Jika halaman dataset tidak bisa dibuka atau tombol unduh tidak ada, catat hal itu di `notes` sumber tersebut. Sumbernya akan tetap berstatus NOT DOWNLOADED.

### Lewat API (opsional)
Isi `ROBOFLOW_API_KEY=` di `.env` (file ini di-*ignore* Git), lalu:
```bash
python -m ml.dataset download --source paddy-labelling/grain-label --version 1 --format coco
```
- API key tidak pernah dicetak dan tidak ditulis ke manifest maupun laporan. Pesan error dari SDK disensor (`***`).
- HTTP 403: proses berhenti **tanpa retry**, folder sementara dihapus, dan exit code bernilai 3.
- Unduhan yang kosong tidak dianggap berhasil.

## 3. Audit

```bash
python -m ml.dataset status   # status tiap sumber: NOT DOWNLOADED / IMPORTED
python -m ml.dataset audit    # audit semua sumber -> reports/dataset_audit/
```

Laporan agregat ditulis ke `reports/dataset_audit/`, dan laporan per sumber ke `reports/dataset_audit/sources/<slug>/`:

| File | Isi |
|---|---|
| `dataset_summary.md` / `.json` | Status, jumlah gambar, dimensi, format, anotasi, kelas, duplikat, lisensi |
| `image_inventory.csv` | Satu baris per file: format, ukuran, rusak, SHA-256, pHash, kelompok duplikat |
| `annotation_inventory.csv` | Satu baris per anotasi: label asli, kanonik, status, bbox piksel, validitas |
| `class_distribution.csv` | Objek per kelas, termasuk kelas dengan 0 objek, plus median ukuran bbox |
| `duplicate_groups.csv` | Anggota kelompok, alasan (`sha256`/`phash`/`roboflow_stem`), jarak, flag lintas sumber/split |
| `duplicate_review.html` | Thumbnail per kelompok untuk peninjauan manual (dibuka lokal di browser) |
| `invalid_annotations.csv` | Anotasi bermasalah (error) dan anotasi tanpa gambar |
| `label_mapping_report.md` | Label asli → status → kanonik, alasan, label yang belum dipetakan, changelog |
| `dataset_issues.md` | Semua issue per kode beserta contohnya |

### Pemeriksaan yang dilakukan
- **Gambar:** ekstensi yang didukung, decode penuh (file terpotong terdeteksi), batas piksel, ekstensi yang tidak sesuai isi, tag rotasi EXIF, gambar sangat kecil.
- **Anotasi:** format baris, class id yang tidak dikenal, NaN/Inf, luas ≤ 0, bbox di luar gambar (toleransi `bbox_tolerance_px`), bbox kecil, poligon yang dikonversi ke bbox, ukuran gambar di COCO yang berbeda dari ukuran file, gambar tanpa anotasi, anotasi tanpa gambar.
- **Duplikasi:**
  - SHA-256 untuk file yang identik.
  - pHash 64-bit dengan ambang `phash_threshold`, dibandingkan terhadap 8 rotasi/flip.
  - Nama asal Roboflow (`<nama>_jpg.rf.<hash>`). Semua augmentasi dari satu gambar sumber digabung ke satu kelompok.
  - Kelompok yang melintasi split bawaan sumber ditandai `source_split_leakage`.
  - Kelompok yang melintasi lebih dari satu sumber ditandai `cross_source_duplicate`.
  - **Tidak ada gambar yang dihapus.**

### Meninjau false positive pHash
Buka `reports/dataset_audit/duplicate_review.html`. Jika sebuah pasangan ternyata bukan duplikat, tambahkan pasangan itu ke
[config/duplicate_review.yaml](../config/duplicate_review.yaml) dengan `reviewed_by`, lalu jalankan audit ulang.
Duplikat SHA-256 dan nama asal Roboflow yang sama tidak dapat di-override.

## 4. Normalisasi label

Aturan ada di [config/label_map.yaml](../config/label_map.yaml). Pencocokan label **persis per sumber**, sehingga `grain` dan `Grain` dianggap berbeda.

| Status | Masuk split? | Syarat |
|---|---|---|
| `verified` | ya | `canonical`, `verified_by`, `verified_at` (setelah pemeriksaan visual) |
| `unverified` | ya, dengan peringatan "hanya eksperimen" | `canonical`, `reason` |
| `quarantined` | tidak; gambarnya dikecualikan | `reason`, opsional `candidate_canonical` |
| `excluded` | tidak; gambarnya dikecualikan | `reason` |
| `unmapped` (otomatis) | tidak; gambarnya dikecualikan | label ada di data tetapi tidak ada di config |

Gambar yang berisi label non-aktif **dikecualikan seluruhnya** (`non_included_label_policy: exclude_image`). Alasannya: kalau hanya anotasinya yang dibuang, objek itu akan dipelajari model sebagai "latar".

Setiap perubahan pada label map wajib dicatat di `changelog`. Split menolak berjalan bila SHA-256 label map berbeda dari yang dipakai saat audit terakhir.

Catatan ekspor COCO Roboflow: biasanya ada kategori "induk" (nama proyek) dengan 0 objek. Kategori itu muncul sebagai `unmapped` dengan 0 objek dan sebaiknya diberi status `excluded`.

## 5. Split

```bash
python -m ml.dataset split                         # memakai bagian split di config/dataset_pipeline.yaml
python -m ml.dataset split --name v0-lso --leave-source-out paddy-labelling/grain-label
```

- Unit penempatan adalah **kelompok**, yaitu gabungan dari batch (`metadata.csv`), SHA-256, pHash, dan nama asal Roboflow. Satu kelompok selalu masuk ke satu split. Augmentasi dari gambar train karena itu tidak mungkin masuk test.
- Stratifikasi greedy: kelompok yang berisi kelas paling langka ditempatkan lebih dulu, ke split yang paling membutuhkan kelas itu.
- Bila porsi kelas menyimpang lebih dari `max_class_share_deviation`, atau ada kelas yang hilang dari salah satu split, laporan mencatatnya beserta alasannya. Penyebab umumnya: kelompok yang besar atau kelas yang terlalu langka.
- **Pemeriksaan kebocoran dijalankan ulang secara independen** dari hash (SHA-256, nama asal Roboflow, batch, dan pHash lintas split). Hasilnya `PASS`/`FAIL` di `split_manifest.json`. Jika hasilnya `FAIL`, exit code bernilai 1.

## 6. Dataset lokal mitra (nanti)
Letakkan `metadata.csv` di root dataset dengan kolom wajib `file_name` dan, sangat disarankan, `batch_id`. Gambar dengan `batch_id` yang sama selalu masuk ke split yang sama. Skema metadata lengkap ada di PHASE0_TECHNICAL_DESIGN.md bagian C.6.

## 7. Testing

```bash
python -m pytest tests          # 65 test, tanpa internet
```
Fixture di [tests/dataset/conftest.py](../tests/dataset/conftest.py) membuat gambar pola sintetis saat test berjalan. Gambar ini **bukan gabah** dan tidak pernah dipakai untuk evaluasi model.

Uji end-to-end pada ZIP sintetis bergaya Roboflow (66 gambar, augmentasi yang sengaja ditanam di train dan valid) menghasilkan:
- Keenam kebocoran bawaan terdeteksi sebagai `source_split_leakage`.
- Gambar `Broken grain` dikecualikan.
- Split baru lolos pemeriksaan kebocoran (PASS).
- Waktu audit sekitar 17 ms per gambar di MacBook Air i3.
