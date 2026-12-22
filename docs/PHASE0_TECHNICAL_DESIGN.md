# GrainVision AI — Phase 0: Desain Teknis & Keputusan Arsitektur

Status: **DRAFT v0.1** · Tanggal: 2026-12-19
Status implementasi: **belum ada kode aplikasi**. Dokumen ini adalah rencana, bukan klaim fitur.

---

## 0. Temuan penting sebelum mulai

| # | Temuan | Dampak | Keputusan |
|---|--------|--------|-----------|
| 1 | Mesin terdeteksi sebagai **Intel Core i3-1000NG4 @1.1 GHz**, RAM 8 GB (bukan i5). Tidak ada GPU NVIDIA, GPU Intel Iris tidak didukung PyTorch. | Training lokal sangat lambat. | Laptop = pengembangan, smoke test, inferensi. Training penuh di **Kaggle Notebooks / Google Colab tier gratis** (GPU gratis, tanpa langganan) atau komputer kampus. |
| 2 | **PyTorch berhenti merilis wheel untuk macOS Intel setelah versi 2.2.2.** | `pip install torch` versi terbaru akan gagal di laptop ini. | Pin `torch==2.2.2`, `torchvision==0.17.2`, `numpy<2` di laptop. Kode ditulis agar kompatibel dengan versi lebih baru di Kaggle/Colab. |
| 3 | Halaman Roboflow Universe menolak akses otomatis (HTTP 403). | Audit dataset belum bisa diverifikasi dari sini. | Dataset diunduh dengan API key Roboflow gratis milik Anda, lalu diaudit **secara lokal dengan skrip** (lihat bagian C). |
| 4 | Dataset `daton-comdi/paddy-grading-system` tidak muncul di hasil pencarian. | Bisa saja privat, dihapus, atau berganti nama. | Verifikasi manual di browser. Jika tidak tersedia, dicatat di laporan audit. |

---

## A. Product Architecture

### A.1 Prinsip
1. **Dua jalur analisis yang terpisah total**: *Visual AI Analysis* (hitungan objek) ≠ *Physical Quality Measurement* (persentase berat + kadar air). Keduanya tidak pernah dicampur dalam satu angka.
2. **AI tidak tahu soal hardware.** Logika AI menerima *gambar*, bukan "kamera ESP32". Hardware masuk lewat interface (`CameraProvider`, dll.).
3. **Hasil selalu berlabel asalnya**: `source = model | simulation | manual_correction`. Hasil simulasi tidak pernah tampil sebagai hasil AI.
4. **Monolit modular**: satu backend FastAPI, modul dipisah per folder. Tidak memakai microservices, karena berlebihan untuk tahap ini.

### A.2 Diagram komponen

```mermaid
flowchart LR
  subgraph FE[Frontend React + Vite]
    D[Dashboard] --- I[AI Inspection]
    I --- Q[Quality Analysis]
    Q --- B[Batch & Reports]
    B --- M[Model Monitoring]
    M --- S[Virtual Simulator]
  end

  FE -- REST/JSON --> API[FastAPI Backend]

  subgraph BE[Backend - Python]
    API --> INS[Inspection Service]
    API --> QA[Quality Engine]
    API --> REP[Report Service PDF/CSV]
    API --> REG[Model Registry]
    INS --> INF[Inference Engine]
    INF --> MOD[(models/ *.pt + model_card.json)]
    INS --> HW[Hardware Layer: interfaces]
    HW --> MOCK[MockCamera / SimulatorProvider]
    HW -. masa depan .-> REAL[USB Camera / Serial / MQTT adapter]
    INS --> DB[(SQLite via SQLAlchemy)]
    QA --> DB
    QA --> CFG[config/quality_standard.yaml]
    INS --> FS[(Local filesystem: uploads)]
  end

  subgraph ML[ML Pipeline - offline]
    RAW[data/external] --> AUD[Audit & Normalisasi Label]
    AUD --> SPL[Group-aware Split]
    SPL --> TR[Training: laptop smoke test / Kaggle-Colab]
    TR --> EV[Evaluasi: mAP, P/R/F1, CM, latency]
    EV --> MOD
  end
```

### A.3 Alur inspeksi (sequence)

```mermaid
sequenceDiagram
  actor Op as Operator
  participant FE as Frontend
  participant API as Backend
  participant INF as Inference Engine
  participant DB as SQLite
  Op->>FE: Buat inspeksi (batch, GKP/GKG)
  FE->>API: POST /inspections
  Op->>FE: Unggah gambar
  FE->>API: POST /inspections/{id}/images
  API->>API: Validasi (format, ukuran, file rusak)
  API->>INF: predict(image)
  alt Model belum tersedia
    INF-->>API: ModelUnavailable
    API-->>FE: status "model belum tersedia", tidak ada angka
  else Model tersedia
    INF-->>API: detections[] (box, class, score) + model_version
    API->>DB: simpan (source=model)
    API-->>FE: deteksi + hitungan per kelas
  end
  Op->>FE: Koreksi deteksi (tambah/hapus/ganti kelas)
  FE->>API: PATCH /detections (source=manual_correction, audit log)
  Op->>FE: Input berat & kadar air (opsional)
  FE->>API: POST /inspections/{id}/physical-measurement
  API-->>FE: % berat + status kelengkapan; kelas mutu HANYA jika data & ambang resmi lengkap
```

### A.4 Model data inti (ringkas, detail di DATABASE_DESIGN.md nanti)
`Batch` 1—N `Inspection` 1—N `InspectionImage` 1—N `Detection`
`Inspection` 1—1 `PhysicalMeasurement` · `ModelVersion` 1—N `Inspection` · `AuditLog` (semua perubahan).
`Detection` menyimpan: bbox, class, score, `source`, `is_deleted`, `corrected_from`.

---

## B. Technology Stack (keputusan final + alasan)

| Lapisan | Pilihan | Lisensi | Alasan |
|---|---|---|---|
| Bahasa backend/ML | Python 3.12 (sudah terpasang) | PSF | Satu bahasa untuk ML + API. |
| API | **FastAPI + Pydantic v2 + Uvicorn** | MIT / MIT / BSD | Validasi otomatis, dokumentasi OpenAPI gratis (`/docs`) = API_DOCUMENTATION hidup. |
| ORM & migrasi | **SQLAlchemy 2.x + Alembic** | MIT | Mudah migrasi SQLite → PostgreSQL saat multi-user. |
| Database | **SQLite** | Public domain | Nol instalasi, cukup untuk 1 lokasi. |
| CV/ML | **PyTorch 2.2.2 + TorchVision 0.17.2** (laptop) | BSD-3 | Detektor siap pakai dengan lisensi permisif; versi terakhir untuk Intel Mac. |
| Metrik deteksi | **torchmetrics** (`MeanAveragePrecision`, backend `pycocotools`/`faster_coco_eval`) | Apache-2.0 / BSD | mAP@50 & mAP@50-95 standar COCO, tidak perlu menulis ulang sendiri. |
| Image I/O | Pillow, OpenCV (headless) | HPND / Apache-2.0 | Validasi file rusak, resize, anotasi visual. |
| Data | NumPy (<2 di laptop), Pandas, scikit-learn | BSD | Audit, split grup, confusion matrix. |
| Duplikasi gambar | **imagehash** (pHash) | BSD-2 | Deteksi near-duplicate & kebocoran antar split. |
| Laporan | **ReportLab** (PDF), `csv` stdlib | BSD | Tanpa layanan eksternal. |
| Frontend | **React + TypeScript + Vite + Tailwind CSS + Recharts** | MIT | Sesuai brief, ekosistem besar. |
| Ikon | **lucide-react** | ISC | Konsisten dan ringan. |
| Simulator | **Canvas 2D** di React (tanpa Three.js / engine fisika) | — | Cukup untuk visual logis; tidak berpura-pura jadi simulasi fisika. |
| Hardware (nanti) | `pyserial` (BSD), `paho-mqtt` (EPL-2.0/EDL-1.0, lisensi ganda; boleh komersial) | — | Hanya dipasang saat adapter fisik dibuat. |
| Testing | pytest, httpx; Vitest + Testing Library (frontend) | MIT | Standar. |
| Kualitas kode | ruff, mypy (opsional) | MIT | Cepat. |

**Ditolak / ditunda:**
- **Ultralytics YOLO (AGPL-3.0)**: jika dipakai di produk tertutup yang didistribusikan atau dilayani lewat jaringan, seluruh kode produk wajib dibuka di bawah AGPL, atau Anda harus membeli lisensi Enterprise. **Tidak dipakai di kode produk.** Boleh dipakai sebagai *benchmark riset terpisah* di `ml/experiments/` tanpa digabung ke produk, tetapi tetap tidak direkomendasikan supaya tidak tercampur.
- **Cloud inference / Roboflow hosted API**: melanggar prinsip lokal dan gratis. Roboflow hanya dipakai untuk **mengunduh** dataset.
- **Docker**: ditunda. Di MacBook Air 8 GB, Docker Desktop memakan RAM besar. Akan ditambahkan saat deployment ke mitra.

### Catatan lisensi bobot pretrained
- Kode TorchVision: BSD-3 (aman untuk komersial).
- Bobot pretrained COCO/ImageNet di TorchVision: TorchVision tidak memberi jaminan lisensi atas dataset sumbernya. COCO memakai anotasi CC BY 4.0, sedangkan gambarnya berasal dari Flickr dengan lisensi campuran. Praktik industri umum adalah memakainya untuk fine-tuning, tetapi **risiko ini harus dicatat di MODEL_CARD** dan ditinjau ulang sebelum komersialisasi. Mitigasi jangka panjang: model final dilatih ulang terutama pada dataset milik sendiri yang dikumpulkan dari mitra.
- Dataset Roboflow Universe: lisensi **per proyek** (sering CC BY 4.0, tetapi ada juga yang lain). Harus dicek satu per satu, dan atribusi wajib dicantumkan.

---

## C. Dataset Strategy

### C.1 Status audit kandidat (jujur: belum terverifikasi)

| Dataset | Info yang ditemukan lewat pencarian | Belum diketahui |
|---|---|---|
| `paddy-labelling/grain-label` | Object detection. Kelas disebut: *Broken grain, Discoloured Grain, Empty Shell*. Sitasi tahun 2025. Lisensi disebut CC BY 4.0 di hasil pencarian. | Jumlah gambar, jumlah anotasi, distribusi kelas, ukuran gambar, augmentasi, lisensi pasti |
| `paddy-labelling/my-first-project-a4alr` | Tidak ada data. | Semua |
| `daton-comdi/paddy-grading-system` | **Tidak ditemukan** di hasil pencarian. | Semua (cek apakah masih publik) |
| *(Tambahan ditemukan)* `paddy-labelling/combined-hojnm` | Workspace yang sama. Kelas: *Broken grain, Discoloured Grain, Empty Shell, Foreign Matter, grain*. Kemungkinan gabungan dua proyek di atas. | Semua angka; perlu dicek tumpang tindih gambar dengan dataset lain (risiko kebocoran) |
| *(Tambahan)* `grainanalyser/paddy_analyser` | Kelas: *D, FM-I, FM-O* (kemungkinan Damaged, Foreign Material Inorganic/Organic). | Arti label harus dikonfirmasi lewat inspeksi visual |

Laporan audit lengkap akan dihasilkan **oleh skrip**, bukan ditulis tangan: `reports/dataset_audit/<dataset>/audit.md`.

### C.2 Pemetaan label awal (hipotesis, wajib dicek visual)

| Kelas kanonik GrainVision | Kandidat label sumber | Catatan |
|---|---|---|
| `normal_grain` | `grain` | Pastikan objeknya **gabah berkulit**, bukan beras. |
| `empty_grain` | `Empty Shell` | Cek apakah yang dimaksud gabah hampa utuh atau sekam pecah, karena keduanya berbeda. |
| `damaged_discolored_grain` | `Discoloured Grain`, `D` | Di SNI, "rusak" dan "berubah warna" bisa merupakan parameter berbeda. Di anotasi simpan **sub-atribut** `damaged` / `discolored`; untuk training v0 digabung ke satu kelas induk. |
| `foreign_material` | `Foreign Matter`, `FM-I`, `FM-O` | Data organik/anorganik terpisah kemungkinan sedikit. **v0: satu kelas `foreign_material`.** Pemisahan organik/anorganik menunggu data lokal. Label FM-I/FM-O tetap disimpan agar tidak hilang. |
| *(karantina)* | `Broken grain` | **Tidak dimasukkan** sampai terverifikasi apakah ini gabah patah atau beras patah/menir. Jika ternyata beras, label ini dibuang dari pipeline gabah. |

Aturan: pemetaan dilakukan lewat file `config/label_map.yaml` yang bisa ditinjau, **tidak pernah** berdasarkan kemiripan nama saja.

### C.3 Pipeline data

```
data/external/<sumber>/<versi>/      ← hasil unduhan asli, tidak diubah (read-only)
data/annotated/                      ← dataset lokal mitra (nanti)
data/processed/<dataset_id>/         ← label sudah dinormalisasi ke kelas kanonik (format COCO JSON)
data/splits/<dataset_id>/{train,val,test}.json   ← daftar ID gambar, bukan salinan file
data/samples/                        ← beberapa gambar kecil untuk demo/test (lisensi dicek)
```
(`data/splits/` menggantikan folder fisik train/validation/test supaya gambar tidak disalin dua kali, menghemat disk di laptop.)

Langkah skrip (Phase 2): `inspect` → hitung gambar/anotasi/kelas → cek file rusak → cek bbox (di luar gambar, luas nol, terlalu kecil) → pHash duplikasi → normalisasi label → split → laporan distribusi.

### C.4 Anti-kebocoran data (krusial)
- Roboflow sering menyimpan **gambar hasil augmentasi** (flip/rotasi dari gambar yang sama) di versi yang diekspor. Akibatnya gambar "kembar" bisa masuk train dan test sekaligus. **Keputusan:** unduh versi **tanpa augmentasi** jika ada. Jika tidak ada, kelompokkan gambar dengan pHash (rotasi/flip dinormalisasi), lalu split **per kelompok**.
- Prioritas kunci grup: `batch_id` (data lokal) → `source_dataset` → kluster pHash.
- Untuk menilai generalisasi lintas sumber: satu sumber dijadikan *held-out test* (leave-one-source-out) jika jumlah datanya memungkinkan.

### C.5 Augmentasi (realistis)
Ya: flip horizontal/vertikal, rotasi 90°, rotasi kecil (±15°), scale/crop ringan, blur ringan, noise sensor, brightness ±10%.
**Tidak**: hue shift, color jitter kuat, grayscale. Warna adalah fitur utama untuk membedakan gabah rusak atau berubah warna.

### C.6 Dataset lokal (mitra)
Metadata per gambar disimpan sebagai CSV/SQLite: `image_id, batch_id, origin, variety, sample_type(GKP/GKG), captured_at, lighting, camera_device, moisture_meter_value, moisture_meter_device, annotator, annotation_version, license/consent`.
Protokol foto (dirancang di ANNOTATION_GUIDE): latar seragam (matte, kontras), butir **tidak saling menumpuk**, pencahayaan diffuse, kamera tegak lurus, penanda skala (penggaris/marker) di setiap foto.

### C.7 Data sintetis
Boleh untuk **test perangkat lunak** (misalnya gambar dengan kotak berwarna untuk unit test pipeline), disimpan di `tests/fixtures/`, dan **tidak pernah** dipakai di evaluasi model.

---

## D. Machine Learning Strategy

### D.1 Pilihan model (keputusan)
**Baseline: TorchVision `fasterrcnn_mobilenet_v3_large_fpn`** (pretrained COCO), fine-tune pada 4 kelas + background.

| Kandidat | Kelebihan | Kekurangan | Keputusan |
|---|---|---|---|
| Faster R-CNN MobileNetV3-Large FPN | BSD, ringan untuk CPU, FPN bagus untuk objek kecil (butir) | Akurasi di bawah ResNet50 | **Baseline v0** |
| Faster R-CNN ResNet50 FPN v2 | Akurasi lebih tinggi | Berat untuk CPU 8 GB | Pembanding di Kaggle/Colab GPU |
| SSDLite320 MobileNetV3 | Sangat cepat | Input 320 px, butir kecil hilang | Ditolak |
| RetinaNet / FCOS ResNet50 | Bagus untuk kelas tak seimbang | Berat | Kandidat fase lanjut |
| YOLOX / RT-DETR / D-FINE (Apache-2.0) | Akurasi dan kecepatan modern, lisensi permisif | Integrasi lebih rumit, perlu GPU untuk training | Dievaluasi setelah baseline jalan |
| Ultralytics YOLOv8/11 | Mudah | AGPL-3.0 | Tidak dipakai di produk |

**Pertimbangan arsitektur khusus gabah:** butir bisa sangat kecil relatif terhadap gambar. Jika gambar resolusi tinggi berisi ratusan butir, diterapkan **tiling** (potong 640×640 dengan overlap, lalu gabungkan hasil dengan NMS), daripada me-resize seluruh gambar sampai butirnya hilang. Keputusan dibuat setelah audit ukuran bbox.

### D.2 Konfigurasi ramah laptop
- `min_size=640`, `max_size=800`; `batch_size=2`; `num_workers=0..2`.
- Dataset di-*lazy load* per item (tidak memuat semua gambar ke RAM).
- `torch.set_num_threads(4)`; freeze backbone di epoch awal (`trainable_backbone_layers=0..3`).
- Mode `--smoke-test`: 20 gambar, 1 epoch, untuk memastikan pipeline benar sebelum dijalankan di GPU gratis.
- Notebook Kaggle/Colab memanggil **skrip yang sama** dari repo, bukan menyalin kode ke notebook.

### D.3 Pipeline (12 langkah → modul)
1–4 `ml/dataset/` (validasi, preprocessing, konversi ke COCO, split) → 5 `ml/training/config/*.yaml` → 6–7 `ml/training/train.py` → 8–9 `ml/evaluation/evaluate.py` → 10 `ml/inference/export.py` (TorchScript; ONNX dievaluasi nanti) → 11 salin ke `models/<version>/` → 12 `models/<version>/model_card.json` (dataset hash, config, metrik, commit git).

### D.4 Metrik (semuanya dari eksperimen nyata)
Precision, Recall, F1 (pada IoU 0.5 dan threshold confidence terpilih), mAP@50, mAP@50-95, per-class AP, confusion matrix deteksi (termasuk kolom "missed" dan "background FP"), kurva loss train/val, latency inferensi (median dan p95 di laptop ini), serta galeri error analysis (FP/FN terburuk).
Selama belum ada eksperimen, UI dan dokumen menampilkan: **"Belum tersedia — model belum dilatih."**

### D.5 Ekspektasi yang jujur
Akurasi di dataset publik **tidak** menjamin performa di gabah Indonesia dengan kamera dan pencahayaan berbeda. Model v0 adalah *proof of pipeline*. Klaim performa untuk mitra hanya boleh berasal dari evaluasi pada data mitra yang di-hold-out.

---

## E. UI/UX Blueprint

**Identitas visual:** hijau padi tua `#1F6F4A` (primer), hijau aksen `#3FA06B`, netral industri slate `#0F172A`/`#334155`/`#F1F5F9`, kuning sekam `#D9A441` untuk peringatan, merah `#C2410C` untuk defect. Font **Inter** (UI) + **JetBrains Mono** (angka/ID). Grid 8 px, radius 6–8 px, border tipis, bayangan minimal. Kartu angka (KPI) memakai angka tabular.

**Label sumber hasil (wajib di setiap angka):** badge `AI · model v0.1`, `KOREKSI MANUAL`, `SIMULASI`, `INPUT OPERATOR`.

**Layout:** sidebar kiri (ikon + label), header berisi status model (titik hijau/abu-abu), konten maksimal 1440 px. Di mobile, sidebar menjadi bottom nav.

| Halaman | Isi utama |
|---|---|
| Dashboard | 4 KPI (inspeksi, batch, gambar, status model) · tren deteksi per minggu · distribusi kelas (bar, **berbasis hitungan**) · aktivitas terbaru |
| Inspeksi Baru | stepper: 1 Info batch → 2 Unggah → 3 Hasil AI → 4 Koreksi → 5 Simpan |
| Viewer deteksi | kanvas gambar + bbox berwarna per kelas, slider threshold confidence, toggle kelas, klik bbox untuk ganti kelas/hapus, gambar kotak baru, panel hitungan per kelas |
| Analisis Mutu | dua panel berdampingan: **"Analisis Visual (hitungan objek)"** dan **"Mutu Fisik (berat)"**, serta checklist kelengkapan data. Kelas mutu tampil abu-abu "tidak dapat ditentukan" jika data atau ambang belum lengkap. |
| Batch | tabel (filter, sort), detail batch, riwayat perubahan, ekspor PDF/CSV |
| Model | kartu model aktif, tabel eksperimen, grafik metrik per kelas, confusion matrix |
| Simulator | lihat F |

---

## F. Virtual Robotics Blueprint

**Dibangun di Phase 6**, setelah inferensi AI berfungsi.

```mermaid
flowchart LR
  H[Feeding hopper] --> V[Vibrating feeder] --> C[Conveyor belt]
  C --> K[Camera zone + LED lighting] --> A[AI detection station]
  A -->|normal| N[Normal output bin]
  A -->|defect| J[Air-jet / flap sorter] --> X[Defect output bin]
  CTRL[Control panel: Start/Pause/Stop, speed, status] -.-> V & C & J
```

- **Mesin status:** `IDLE → RUNNING ⇄ PAUSED → STOPPING → IDLE`, plus `FAULT` (misalnya model tidak tersedia).
- **Sumber data butir** (dipilih user, ditampilkan sebagai badge):
  1. `REPLAY`: deteksi nyata dari inspeksi tersimpan (crop bbox asli menjadi "butir" yang mengalir).
  2. `LIVE MODEL`: gambar sampel dikirim ke `/inference` lalu hasilnya dialirkan.
  3. `DEMO`: data acak dengan banner permanen **"MODE DEMO — DATA SIMULASI, BUKAN HASIL AI"**.
- **Logika:** setiap objek punya posisi x di conveyor. Saat melewati zona kamera, kelasnya diambil dari sumber data. Di posisi sorter, `ActuatorProvider.trigger("reject")` dipanggil (di simulator = animasi flap).
- **Panel:** counter diproses / normal / defect, throughput (objek per menit simulasi), log event.
- **Batas klaim:** "Simulasi visual-logis, bukan simulasi fisika dan bukan kontrol perangkat sebenarnya."
- **Kontrak backend:** simulator berbicara ke backend lewat `SimulatorProvider` yang mengimplementasikan interface hardware yang sama, sehingga saat ESP32 datang hanya provider-nya yang diganti.

---

## G. Hardware Integration Roadmap

### G.1 Interface (Python `Protocol`, di `hardware/interfaces/`)
```python
class CameraProvider(Protocol):
    def capture(self) -> Frame: ...          # Frame = numpy array + timestamp + metadata
class ActuatorProvider(Protocol):
    def trigger(self, action: str, at_ms: int | None = None) -> None: ...
class SensorProvider(Protocol):
    def read(self) -> dict[str, float]: ...   # mis. {"moisture": 14.2} dari alat ukur
class DeviceCommunicationProvider(Protocol):
    def send(self, topic: str, payload: dict) -> None: ...
    def subscribe(self, topic: str, handler: Callable[[dict], None]) -> None: ...
```
Implementasi sekarang: `hardware/mocks/` (`FolderCameraProvider` membaca gambar dari folder, `SimulatorActuator`, `ManualSensorProvider`). Pemilihan lewat konfigurasi (`GV_CAMERA_PROVIDER=folder`).

### G.2 Tahapan fisik (Phase 8, bersama komunitas robotik)
| Tahap | Perangkat | Tujuan uji |
|---|---|---|
| H1 | Webcam USB + kotak foto LED (light box) | Validasi protokol akuisisi gambar statis (paling murah, paling bernilai untuk dataset) |
| H2 | + mikrokontroler (ESP32) + servo flap, komunikasi **Serial** | Uji latensi deteksi → aktuasi, tanpa conveyor |
| H3 | + conveyor kecil + motor DC + driver, vibrating feeder sederhana | Uji throughput & ketepatan sortir |
| H4 | Edge computer (mis. Raspberry Pi 5 / mini PC) + **MQTT** | Deploy di lokasi mitra |

Prinsip: H1 jauh lebih penting daripada robot sortir. **Kualitas data gambar menentukan segalanya.**

---

## H. Development Roadmap (disesuaikan dengan hardware Anda)

| Phase | Isi | Kriteria selesai (Definition of Done) | Dimana dijalankan |
|---|---|---|---|
| 0 | Dokumen ini + unduh & audit dataset | Laporan audit dihasilkan skrip; label map disetujui | Laptop |
| 1 | Backend FastAPI + SQLite + upload & validasi gambar; frontend shell + routing | `pytest` hijau; unggah gambar → tersimpan → tampil | Laptop |
| 2 | Skrip dataset: inspect, dedupe, normalisasi, split, laporan | Split bebas kebocoran (dibuktikan oleh tes pHash lintas split) | Laptop |
| 3 | Training baseline + evaluasi | `model_card.json` dengan metrik nyata | Laptop (smoke) → Kaggle/Colab (penuh) |
| 4 | Inference API + viewer bbox + koreksi manual | Inspeksi end-to-end dengan model nyata; status "model belum tersedia" teruji | Laptop |
| 5 | Mutu fisik + laporan PDF/CSV | Rumus % berat teruji; kelas mutu terkunci bila data/ambang kosong | Laptop |
| 6 | Simulator | 3 mode sumber data; badge simulasi selalu tampil | Laptop |
| 7 | Integration test, refinement, dokumentasi | Demo siap; TESTING_REPORT dari hasil nyata | Laptop |
| 8 | Dokumen kebutuhan prototipe fisik | BOM + skema + rencana uji | — |

Fase 1 dan 2 bisa berjalan paralel karena tidak saling bergantung. Fase 4 **bergantung** pada Fase 3 untuk hasil nyata, tetapi UI-nya sudah bisa diuji dengan status "model belum tersedia".

### MVP vs ditunda
**MVP (target demo ke mitra):** upload gambar → deteksi 4 kelas → koreksi manual → input berat & kadar air → % berat → laporan PDF/CSV → dashboard dasar → status/metrik model.
**Ditunda:** pemisahan FM organik/anorganik, autentikasi multi-user & role, simulator (Phase 6), kamera live, PostgreSQL, Docker, aplikasi mobile, prediksi kadar air dari gambar (**tidak direncanakan**, karena tidak valid secara ilmiah tanpa riset khusus).

---

## I. Risiko & Mitigasi

| Kategori | Risiko | Kemungkinan | Mitigasi |
|---|---|---|---|
| Ilmiah | Dataset publik bukan gabah Indonesia (varietas, warna, kamera berbeda) → domain shift | Tinggi | Evaluasi terpisah di data lokal; kumpulkan data mitra sejak dini |
| Ilmiah | Label publik tidak konsisten (mis. "Broken grain" = beras?) | Tinggi | Audit visual, label map eksplisit, karantina kelas ambigu |
| Ilmiah | Hitungan objek disalahartikan sebagai % berat SNI | Sedang | Dua modul terpisah, label UI tegas, tidak ada konversi otomatis |
| Ilmiah | Butir menumpuk/bersentuhan → deteksi buruk | Tinggi | Protokol foto (butir disebar), tiling, metrik dipisah per kepadatan |
| Ilmiah | Kebocoran data → metrik terlalu optimistis | Tinggi | Group split + tes pHash lintas split |
| Teknis | CPU i3 + 8 GB terlalu lambat untuk training | Pasti | Kaggle/Colab gratis, smoke test lokal, model ringan |
| Teknis | PyTorch tidak lagi mendukung Intel Mac | Pasti | Pin 2.2.2 di laptop, kode kompatibel lintas versi |
| Teknis | Kuota GPU gratis berubah/habis | Sedang | Komputer kampus sebagai cadangan; checkpoint per epoch |
| Lisensi | Lisensi dataset Universe beragam / tidak jelas | Sedang | `DATASET_CARD` per sumber; buang sumber tanpa lisensi jelas |
| Lisensi | Bobot pretrained COCO | Rendah–sedang | Dicatat di MODEL_CARD; jangka panjang latih ulang dengan data milik sendiri |
| Bisnis | Mitra belum percaya hasil AI | Tinggi | Human-in-the-loop, audit log, laporan transparan "bukan uji resmi" |
| Bisnis | Nilai ekonomi belum terbukti | Tinggi | Ukur waktu inspeksi manual vs. dengan alat, serta variasi antaroperator, di mitra (pilot) |
| Bisnis | Laporan dikira sertifikat SNI | Sedang | Disclaimer tetap di setiap PDF; ambang mutu hanya dari dokumen resmi |
| Proyek | Scope creep (simulator cantik sebelum AI jalan) | Sedang | Urutan fase + Definition of Done |

**Metrik bisnis yang akan diuji saat pilot (belum ada angka):** menit per sampel (manual vs. GrainVision), koefisien variasi hasil antaroperator, persentase deteksi yang perlu dikoreksi operator, persentase batch dengan dokumentasi lengkap, dan kepuasan operator (skala Likert).

---

## J. Langkah pertama di VS Code

Lihat bagian "Langkah berikutnya" di README.md.
