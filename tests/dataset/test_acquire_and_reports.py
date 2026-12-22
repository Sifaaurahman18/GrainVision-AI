import csv
import json
import zipfile

import pytest

from ml.dataset import acquire
from ml.dataset.audit import locate_source
from ml.dataset.common import MANIFEST_NAME, DatasetError
from ml.dataset.config import ImportSettings, SourceConfig
from ml.dataset.reporting import write_audit_reports

from .conftest import SOURCE_ID, pattern_image, register, save_image, write_data_yaml, write_yolo_labels

SOURCE = SourceConfig(id=SOURCE_ID, url="https://example.invalid/ds", roboflow_workspace="ws", roboflow_project="proj")
README = "Dataset x\nThe dataset includes 1 images.\nLicense: CC BY 4.0\nNo image augmentation techniques were applied.\n"
REQUIRED = [
    "dataset_summary.md", "dataset_summary.json", "image_inventory.csv", "annotation_inventory.csv",
    "class_distribution.csv", "duplicate_groups.csv", "invalid_annotations.csv", "label_mapping_report.md",
    "dataset_issues.md",
]


def _make_zip(tmp_path, members=None, wrap=None):
    src = tmp_path / "src"
    write_data_yaml(src)
    save_image(src / "train/images/a.png", pattern_image(1))
    write_yolo_labels(src / "train/labels/a.txt", ["0 0.5 0.5 0.2 0.2"])
    (src / "README.roboflow.txt").write_text(README)
    zpath = tmp_path / "ds.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        for f in src.rglob("*"):
            if f.is_file():
                arc = f.relative_to(src).as_posix()
                zf.write(f, f"{wrap}/{arc}" if wrap else arc)
        for name, data in (members or {}).items():
            zf.writestr(name, data)
    return zpath


# ------------------------------------------------------------------ impor manual

@pytest.mark.parametrize("wrap", [None, "grain-label.v1i.yolov8"])
def test_import_zip(tmp_path, external, wrap):
    manifest = acquire.import_zip(SOURCE, _make_zip(tmp_path, wrap=wrap), "1", ImportSettings(), external_dir=external)
    root = external / "test__src" / "v1"
    assert (root / "train/images/a.png").exists()
    assert manifest["format"] == "yolo" and manifest["method"] == "manual_zip"
    assert manifest["license_export_readme"] == "CC BY 4.0"
    assert manifest["augmentation_applied_per_readme"] is False
    assert len(manifest["zip_sha256"]) == 64
    assert json.loads((root / MANIFEST_NAME).read_text())["version"] == "1"
    assert locate_source(SOURCE, external).status == "IMPORTED"
    assert locate_source(SOURCE, external).root == str(root)


def test_import_zip_refuses_overwrite(tmp_path, external):
    z = _make_zip(tmp_path)
    acquire.import_zip(SOURCE, z, "1", ImportSettings(), external_dir=external)
    with pytest.raises(DatasetError, match="tidak ditimpa"):
        acquire.import_zip(SOURCE, z, "1", ImportSettings(), external_dir=external)


def test_import_zip_rejects_zip_slip(tmp_path, external):
    z = _make_zip(tmp_path, members={"../../evil.txt": "x"})
    with pytest.raises(DatasetError, match="berbahaya"):
        acquire.import_zip(SOURCE, z, "1", ImportSettings(), external_dir=external)
    assert not (external / "test__src" / "v1").exists()
    assert not (external / "test__src" / "v1.partial").exists()


def test_import_zip_size_limit(tmp_path, external):
    with pytest.raises(DatasetError, match="melebihi"):
        acquire.import_zip(SOURCE, _make_zip(tmp_path), "1", ImportSettings(max_zip_uncompressed_bytes=10), external_dir=external)


def test_import_not_a_zip(tmp_path, external):
    bad = tmp_path / "x.zip"
    bad.write_text("bukan zip")
    with pytest.raises(DatasetError, match="bukan file ZIP"):
        acquire.import_zip(SOURCE, bad, "1", ImportSettings(), external_dir=external)


def test_import_dir(tmp_path, external):
    src = tmp_path / "folder"
    write_data_yaml(src)
    save_image(src / "train/images/a.png", pattern_image(2))
    write_yolo_labels(src / "train/labels/a.txt", [])
    manifest = acquire.import_dir(SOURCE, src, "2", external_dir=external)
    assert manifest["method"] == "manual_dir"
    assert (src / "train/images/a.png").exists()  # sumber tidak dipindah


# ------------------------------------------------------------------ unduhan API (tanpa internet)

def test_download_without_key_gives_manual_instructions(tmp_path, external, monkeypatch):
    monkeypatch.delenv(acquire.API_KEY_ENV, raising=False)
    with pytest.raises(DatasetError, match="metode manual"):
        acquire.download_roboflow(SOURCE, "1", external_dir=external, env_file=None)


class _FakeHTTPError(Exception):
    def __init__(self, msg, code):
        super().__init__(msg)
        self.status_code = code


def _client_raising(exc):
    calls = {"n": 0}

    class Version:
        def download(self, *a, **k):
            calls["n"] += 1
            raise exc

    class Client:
        def workspace(self, _):
            return self

        def project(self, _):
            return self

        def version(self, _):
            return Version()

    return (lambda key: Client()), calls


def test_download_403_stops_without_retry_and_hides_key(tmp_path, external, monkeypatch):
    secret = "rf_SUPERSECRET123"
    monkeypatch.setenv(acquire.API_KEY_ENV, secret)
    factory, calls = _client_raising(_FakeHTTPError(f"403 Forbidden for key {secret}", 403))
    with pytest.raises(acquire.AccessDeniedError) as info:
        acquire.download_roboflow(SOURCE, "1", external_dir=external, client_factory=factory, env_file=None)
    assert calls["n"] == 1  # tidak ada retry
    assert secret not in str(info.value)
    assert "403" in str(info.value)
    assert not (external / "test__src" / "v1").exists()
    assert not (external / "test__src" / "v1.partial").exists()


def test_download_other_error_redacts_key(tmp_path, external, monkeypatch):
    secret = "rf_ANOTHERSECRET"
    monkeypatch.setenv(acquire.API_KEY_ENV, secret)
    factory, _ = _client_raising(RuntimeError(f"server error, key={secret}"))
    with pytest.raises(DatasetError) as info:
        acquire.download_roboflow(SOURCE, "1", external_dir=external, client_factory=factory, env_file=None)
    assert secret not in str(info.value) and "***" in str(info.value)


def test_download_empty_result_not_success(tmp_path, external, monkeypatch):
    monkeypatch.setenv(acquire.API_KEY_ENV, "k")

    class Client:
        def workspace(self, _):
            return self

        def project(self, _):
            return self

        def version(self, _):
            return self

        def download(self, fmt, location, overwrite):
            pass  # tidak menulis apa pun

    with pytest.raises(DatasetError, match="tidak dianggap berhasil|TIDAK dianggap berhasil"):
        acquire.download_roboflow(SOURCE, "1", external_dir=external, client_factory=lambda k: Client(), env_file=None)


# ------------------------------------------------------------------ laporan

def test_reports_written_for_audited_and_not_downloaded(external, audit_runner, label_map, tmp_path):
    root = register(external)
    write_data_yaml(root)
    save_image(root / "train/images/a.png", pattern_image(3))
    write_yolo_labels(root / "train/labels/a.txt", ["0 0.5 0.5 0.2 0.2", "2 0.4 0.4 0.1 0.1", "0 0.5 0.5 0 0"])
    result = audit_runner(source_ids=(SOURCE_ID, "test/missing"))
    out = tmp_path / "reports"
    write_audit_reports(result, label_map, [SourceConfig(id=SOURCE_ID), SourceConfig(id="test/missing")], out)
    for name in REQUIRED:
        assert (out / name).exists(), name
        assert (out / "sources" / "test__src" / name).exists()
        assert (out / "sources" / "test__missing" / name).exists()

    summary = json.loads((out / "dataset_summary.json").read_text())
    by_id = {s["source_id"]: s for s in summary["sources"]}
    assert by_id[SOURCE_ID]["images"]["files"] == 1
    assert by_id[SOURCE_ID]["annotations"] == {**by_id[SOURCE_ID]["annotations"], "total": 3, "valid": 2, "invalid": 1}
    assert by_id["test/missing"]["status"] == "NOT_DOWNLOADED"
    assert "images" not in by_id["test/missing"]  # tidak ada angka untuk sumber yang belum diunduh
    assert "NOT DOWNLOADED" in (out / "dataset_summary.md").read_text()

    with open(out / "class_distribution.csv") as fh:
        rows = {r["original_label"]: r for r in csv.DictReader(fh)}
    assert rows["grain"]["n_objects"] == "2" and rows["grain"]["n_valid_objects"] == "1"
    assert rows["broken"]["mapping_status"] == "quarantined"
    assert rows["empty"]["n_objects"] == "0"  # kelas terdaftar tanpa objek tetap dilaporkan
    with open(out / "invalid_annotations.csv") as fh:
        assert [r["code"] for r in csv.DictReader(fh)] == ["zero_or_negative_area"]
    label_md = (out / "label_mapping_report.md").read_text()
    assert "quarantined" in label_md and "test/missing" in label_md
