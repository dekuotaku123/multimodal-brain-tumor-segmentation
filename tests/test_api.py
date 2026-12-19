"""API tests with an untrained, randomly initialised tiny checkpoint (mechanics only)."""
import importlib
import os

import nibabel as nib
import numpy as np
import pytest
import torch


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("api")
    from src.models import build_model
    cfg = {"name": "test_tiny", "data": {"context": 1, "crop": 192},
           "model": {"name": "unet", "base": 4, "levels": 3}}
    torch.save({"model": build_model(cfg).state_dict(), "config": cfg, "epoch": 0, "best_metric": 0.0}, tmp / "m.pt")
    os.environ.update(MODEL_CHECKPOINT=str(tmp / "m.pt"), RESULTS_DIR=str(tmp / "res"), DEVICE="cpu",
                      MAX_UPLOAD_MB="5", SAMPLES_DIR=str(tmp / "samples"))
    import backend.app.config as c
    importlib.reload(c)
    import backend.app.service as s
    importlib.reload(s)
    import backend.app.main as m
    importlib.reload(m)
    from fastapi.testclient import TestClient
    with TestClient(m.app) as cl:
        yield cl


def _files(phantom_files, drop=None):
    paths, lp = phantom_files
    f = {k: (f"{k}.nii.gz", open(p, "rb"), "application/gzip") for k, p in paths.items() if k != drop}
    return f, lp


def test_health_and_info(client):
    h = client.get("/health").json()
    assert h["model_loaded"] is True
    info = client.get("/model/info").json()
    assert info["experiment"] == "test_tiny" and info["parameters"] > 0


def test_predict_full_flow(client, phantom_files):
    files, lp = _files(phantom_files)
    files["label"] = ("seg.nii.gz", open(lp, "rb"), "application/gzip")
    r = client.post("/predict", files=files, data={"label_convention": "brats"})
    assert r.status_code == 200, r.text
    res = r.json()
    pid = res["prediction_id"]
    assert res["has_ground_truth"] and set(res["metrics"]) == {"WT", "TC", "ET"}
    assert client.get(f"/results/{pid}").status_code == 200
    rep = client.get(f"/results/{pid}/report").json()
    assert "disclaimer" in rep and "region_statistics" in rep
    assert client.get(f"/results/{pid}/report?format=md").text.startswith("# Segmentation report")
    png = client.get(f"/results/{pid}/slice/flair/axial/20.png")
    assert png.status_code == 200 and png.content[:4] == b"\x89PNG"
    assert client.get(f"/results/{pid}/slice/gt/coronal/40.png").status_code == 200
    assert client.get(f"/results/{pid}/slice/flair/axial/999.png").status_code == 416
    assert client.get(f"/results/{pid}/mesh?source=gt").json()["regions"]["WT"]["n_faces"] > 0
    assert client.get(f"/results/{pid}/download/prediction_seg.nii.gz").status_code == 200


def test_missing_modality_rejected(client, phantom_files):
    files, _ = _files(phantom_files, drop="t2")
    r = client.post("/predict", files=files)
    assert r.status_code == 422 and "t2" in r.text


def test_wrong_extension_rejected(client, phantom_files):
    files, _ = _files(phantom_files)
    files["t1"] = ("t1.png", b"\x89PNG....", "image/png")
    assert client.post("/predict", files=files).status_code == 400


def test_non_nifti_content_rejected(client, phantom_files, tmp_path):
    import gzip
    bad = tmp_path / "x.nii.gz"
    bad.write_bytes(gzip.compress(b"hello world" * 100))
    files, _ = _files(phantom_files)
    files["t1"] = ("t1.nii.gz", open(bad, "rb"), "application/gzip")
    r = client.post("/predict", files=files)
    assert r.status_code == 400 and "NIfTI" in r.text


def test_upload_limit(client, phantom_files):
    files, _ = _files(phantom_files)
    files["t1"] = ("t1.nii", b"\x00" * (6 * 2 ** 20), "application/octet-stream")
    assert client.post("/predict", files=files).status_code == 413


def test_misaligned_rejected(client, phantom_files, tmp_path):
    paths, _ = phantom_files
    v = nib.load(str(paths["t2"])).get_fdata().astype(np.float32)
    aff = np.eye(4)
    aff[1, 3] = 7
    p = tmp_path / "t2.nii.gz"
    nib.save(nib.Nifti1Image(v, aff), str(p))
    files, _ = _files(phantom_files)
    files["t2"] = ("t2.nii.gz", open(p, "rb"), "application/gzip")
    r = client.post("/predict", files=files)
    assert r.status_code == 422 and "affine" in r.text


def test_unknown_and_malformed_ids(client):
    assert client.get("/results/" + "0" * 32).status_code == 404
    assert client.get("/results/..%2f..%2fetc").status_code == 404
    assert client.get("/results/abc/report").status_code == 404


def test_predicted_regions_are_nested(client, phantom_files):
    files, _ = _files(phantom_files)
    pid = client.post("/predict", files=files).json()["prediction_id"]
    s = client.get(f"/results/{pid}/report").json()["region_statistics"]
    assert s["ET"]["voxels"] <= s["TC"]["voxels"] <= s["WT"]["voxels"]
