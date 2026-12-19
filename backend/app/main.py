"""FastAPI backend for multimodal brain tumour segmentation (research prototype).

Run (from repo root):  uvicorn backend.app.main:app --port 8000
Interactive docs:      http://localhost:8000/docs
"""
from __future__ import annotations

import gzip
import shutil
import sys
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import FileResponse, PlainTextResponse, Response  # noqa: E402
from starlette.concurrency import run_in_threadpool  # noqa: E402

from backend.app.config import settings  # noqa: E402
from backend.app.service import InferenceService  # noqa: E402
from src.data.preprocess import ValidationError, load_msd_case, load_separate_modalities  # noqa: E402

service = InferenceService(settings)


@asynccontextmanager
async def lifespan(app: FastAPI):
    service.load()  # model weights loaded once and cached for all requests
    yield


app = FastAPI(title="Brain Tumor Segmentation API", version="1.0.0", lifespan=lifespan,
              description="Research prototype: Swin-Transformer/U-Net 2.5D segmentation of WT/TC/ET from "
                          "T1, T1ce, T2, FLAIR MRI. Not for clinical use.")
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["*"], allow_headers=["*"])

NIFTI_GZ_MAGIC = b"\x1f\x8b"


async def _save_upload(upload: UploadFile, dst_dir: Path, name: str) -> Path:
    """Stream to disk with a size limit; accept only .nii / .nii.gz with a valid header."""
    fname = (upload.filename or "").lower()
    if not (fname.endswith(".nii.gz") or fname.endswith(".nii")):
        raise HTTPException(400, f"{name}: file must be .nii or .nii.gz (got '{upload.filename}')")
    ext = ".nii.gz" if fname.endswith(".gz") else ".nii"
    dst = dst_dir / f"{name}{ext}"  # server-chosen name: no user path components touch the filesystem
    limit = settings.max_upload_mb * 2 ** 20
    size = 0
    with open(dst, "wb") as f:
        while chunk := await upload.read(2 ** 20):
            size += len(chunk)
            if size > limit:
                raise HTTPException(413, f"{name}: exceeds {settings.max_upload_mb} MB upload limit")
            f.write(chunk)
    with open(dst, "rb") as f:
        raw_head = f.read(4)
    try:
        if ext == ".nii.gz":
            if raw_head[:2] != NIFTI_GZ_MAGIC:
                raise HTTPException(400, f"{name}: not a gzip file")
            with gzip.open(dst) as g:
                head = g.read(4)
        else:
            head = raw_head
    except OSError:
        raise HTTPException(400, f"{name}: corrupt gzip stream")
    # NIfTI-1 / NIfTI-2 header size field (sizeof_hdr = 348 or 540), either endianness
    if len(head) < 4 or {int.from_bytes(head, "little"), int.from_bytes(head, "big")}.isdisjoint({348, 540}):
        raise HTTPException(400, f"{name}: not a valid NIfTI file")
    return dst


@app.get("/health")
def health():
    import torch
    return {"status": "ok" if service.predictor else "degraded", "model_loaded": service.predictor is not None,
            "model_error": service.load_error, "cuda_available": torch.cuda.is_available()}


@app.get("/model/info")
def model_info():
    if not service.predictor:
        raise HTTPException(503, f"Model not loaded: {service.load_error}")
    return {**service.predictor.info, "checkpoint": Path(service.predictor.ckpt_path).name,
            "regions": {"WT": "labels 1+2+4", "TC": "labels 1+4", "ET": "label 4"},
            "label_convention": "BraTS: 1 NCR/NET, 2 edema, 4 enhancing",
            "training_data": "MSD Task01_BrainTumour (BraTS 2016/2017-derived), CC-BY-SA 4.0",
            "disclaimer": "Research prototype; not a medical device."}


@app.post("/predict")
async def predict(
    t1: Optional[UploadFile] = File(None, description="T1 NIfTI"),
    t1ce: Optional[UploadFile] = File(None, description="T1 contrast-enhanced NIfTI"),
    t2: Optional[UploadFile] = File(None, description="T2 NIfTI"),
    flair: Optional[UploadFile] = File(None, description="FLAIR NIfTI"),
    image4d: Optional[UploadFile] = File(None, description="Alternative: one 4D NIfTI, MSD channel order FLAIR,T1,T1ce,T2"),
    label: Optional[UploadFile] = File(None, description="Optional ground-truth segmentation for metrics"),
    label_convention: Literal["brats", "msd"] = Form("brats"),
):
    """Segment WT/TC/ET. Provide either all four modalities (co-registered, skull-stripped, same grid,
    BraTS-style) or a single 4D MSD-style file."""
    mods = {"t1": t1, "t1ce": t1ce, "t2": t2, "flair": flair}
    given = {k: v for k, v in mods.items() if v is not None}
    if image4d is None and len(given) != 4:
        missing = [k for k, v in mods.items() if v is None]
        raise HTTPException(422, f"Provide all four modalities (missing: {missing}) or a single 'image4d' file")
    if image4d is not None and given:
        raise HTTPException(422, "Provide either 'image4d' or the four separate modalities, not both")
    tmp = Path(tempfile.mkdtemp(prefix="bts_"))
    try:
        lab_path = await _save_upload(label, tmp, "label") if label is not None else None
        if image4d is not None:
            p = await _save_upload(image4d, tmp, "image4d")
            loader = lambda: load_msd_case(p, lab_path)  # noqa: E731
        else:
            paths = {k: await _save_upload(v, tmp, k) for k, v in given.items()}
            loader = lambda: load_separate_modalities(paths, lab_path)  # noqa: E731
        try:
            vols, aff, zooms, lab = await run_in_threadpool(loader)
            return await run_in_threadpool(service.run, vols, aff, zooms, lab, label_convention, "upload")
        except (ValidationError, ValueError) as e:
            raise HTTPException(422, f"Invalid input: {e}")
        except RuntimeError as e:
            raise HTTPException(503, str(e))
        except Exception as e:  # nibabel parse errors etc.
            raise HTTPException(400, f"Could not read NIfTI input: {type(e).__name__}: {e}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


@app.get("/samples")
def samples():
    """Bundled demo cases (held-out test-split patients), if a samples directory is mounted."""
    return {"samples": service.samples()}


@app.post("/predict/sample/{name}")
async def predict_sample(name: str):
    if name not in service.samples():
        raise HTTPException(404, "Unknown sample")
    d = settings.samples_dir / name
    lab = d / "label.nii.gz"
    vols, aff, zooms, l = await run_in_threadpool(load_msd_case, d / "image.nii.gz", lab if lab.exists() else None)
    try:
        return await run_in_threadpool(service.run, vols, aff, zooms, l, "msd", f"sample:{name}")
    except RuntimeError as e:
        raise HTTPException(503, str(e))


@app.get("/results/{prediction_id}")
def get_result(prediction_id: str):
    r = service.result(prediction_id)
    if r is None:
        raise HTTPException(404, "Prediction not found")
    return r


@app.get("/results/{prediction_id}/report")
def get_report(prediction_id: str, format: Literal["json", "md"] = Query("json")):
    r = service.report(prediction_id, format)
    if r is None:
        raise HTTPException(404, "Prediction not found")
    return PlainTextResponse(r, media_type="text/markdown") if format == "md" else r


@app.get("/results/{prediction_id}/slice/{layer}/{axis}/{index}.png")
def get_slice(prediction_id: str, layer: Literal["t1", "t1ce", "t2", "flair", "pred", "gt"],
              axis: Literal["axial", "coronal", "sagittal"], index: int):
    """Modality slices are 8-bit windowed grayscale; 'pred'/'gt' PNG pixel values are BraTS labels (0,1,2,4)."""
    try:
        png = service.slice_png(prediction_id, layer, axis, index)
    except IndexError as e:
        raise HTTPException(416, str(e))
    if png is None:
        raise HTTPException(404, "Not found")
    return Response(png, media_type="image/png", headers={"Cache-Control": "max-age=3600"})


@app.get("/results/{prediction_id}/mesh")
def get_mesh(prediction_id: str, source: Literal["pred", "gt"] = "pred"):
    m = service.meshes(prediction_id, source)
    if m is None:
        raise HTTPException(404, "Not found")
    return m


@app.get("/results/{prediction_id}/download/prediction_seg.nii.gz")
def download(prediction_id: str):
    d = service.result_dir(prediction_id)
    if not d:
        raise HTTPException(404, "Not found")
    return FileResponse(d / "prediction_seg.nii.gz", media_type="application/gzip", filename=f"{prediction_id}_seg.nii.gz")
