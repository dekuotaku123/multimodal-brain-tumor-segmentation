"""Inference service: model cache, prediction persistence, slice/mesh rendering."""
from __future__ import annotations

import io
import json
import shutil
import threading
import uuid
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image

from src.data.labels import brats_to_regions, msd_to_brats, validate_brats_labels
from src.data.preprocess import MODALITIES
from src.evaluation.metrics import case_metrics
from src.inference.predictor import Predictor
from src.inference.visualize import region_mesh
from src.reporting.report import build_report, report_markdown

ID_CHARS = set("0123456789abcdef")


def _np_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def valid_id(pid: str) -> bool:
    return len(pid) == 32 and set(pid) <= ID_CHARS


class InferenceService:
    def __init__(self, settings):
        self.s = settings
        self.s.results_dir.mkdir(parents=True, exist_ok=True)
        self.predictor: Predictor | None = None
        self.load_error = None
        self._lock = threading.Lock()  # one GPU inference at a time

    def load(self):
        try:
            self.predictor = Predictor(self.s.model_checkpoint, self.s.device)
        except Exception as e:  # keep API up; /health reports the problem
            self.load_error = f"{type(e).__name__}: {e}"

    # ---------- prediction ----------
    def run(self, vols, affine, zooms, label=None, label_convention="brats", source="upload"):
        if self.predictor is None:
            raise RuntimeError(f"Model not loaded: {self.load_error}")
        gt = None
        if label is not None:
            lab = msd_to_brats(label) if label_convention == "msd" else label.astype(np.uint8)
            validate_brats_labels(lab)
            gt = brats_to_regions(lab)
        pid = uuid.uuid4().hex
        with self._lock:
            r = self.predictor.predict(pid, vols, affine, zooms)
        meta = r["meta"]
        if gt is not None and gt.shape[1:] != r["regions"].shape[1:]:
            raise ValueError("Ground-truth label shape does not match the image")
        metrics = case_metrics(r["regions"], gt, tuple(meta["spacing"])) if gt is not None else None
        brain = np.zeros(meta["orig_shape"], dtype=bool)
        for v in vols.values():
            brain |= v != 0
        d = self.s.results_dir / pid
        d.mkdir(parents=True)
        # viewer volumes: per-modality uint8 (0.5-99.5 percentile window inside brain)
        view = np.zeros((4,) + tuple(meta["orig_shape"]), dtype=np.uint8)
        for i, m in enumerate(MODALITIES):
            v = vols[m]
            lo, hi = np.percentile(v[brain], [0.5, 99.5]) if brain.any() else (v.min(), v.max())
            view[i] = (np.clip((v - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)
        np.save(d / "view.npy", view)
        np.save(d / "pred.npy", r["labelmap"])
        if gt is not None:
            from src.data.labels import regions_to_brats
            np.save(d / "gt.npy", regions_to_brats(gt))
        nib.save(nib.Nifti1Image(r["labelmap"], affine), str(d / "prediction_seg.nii.gz"))
        report = build_report(pid, r["regions"], r["probs"], meta, brain, metrics,
                              figures={"viewer_2d": f"/results/{pid}/slice/{{modality}}/{{axis}}/{{index}}.png",
                                       "meshes_3d": f"/results/{pid}/mesh",
                                       "segmentation_nifti": f"/results/{pid}/download/prediction_seg.nii.gz"})
        (d / "report.json").write_text(json.dumps(report, indent=1, default=_np_default))
        info = {"prediction_id": pid, "source": source, "meta": meta, "timing": r["timing"],
                "has_ground_truth": gt is not None, "metrics": metrics,
                "model": {k: self.predictor.info[k] for k in ("experiment", "epoch", "device")},
                "region_volumes_ml": {k: v["volume_ml"] for k, v in report["region_statistics"].items()}}
        txt = json.dumps(info, indent=1, default=_np_default)
        (d / "result.json").write_text(txt)
        self._prune()
        return json.loads(txt)

    def _prune(self):
        dirs = sorted((p for p in self.s.results_dir.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime)
        for p in dirs[:-self.s.max_results]:
            shutil.rmtree(p, ignore_errors=True)

    # ---------- retrieval ----------
    def result_dir(self, pid) -> Path | None:
        if not valid_id(pid):
            return None
        d = self.s.results_dir / pid
        return d if (d / "result.json").exists() else None

    def result(self, pid):
        d = self.result_dir(pid)
        return json.loads((d / "result.json").read_text()) if d else None

    def report(self, pid, fmt="json"):
        d = self.result_dir(pid)
        if not d:
            return None
        rep = json.loads((d / "report.json").read_text())
        return report_markdown(rep) if fmt == "md" else rep

    @staticmethod
    def _slice(vol, axis, index):
        ax = {"sagittal": 0, "coronal": 1, "axial": 2}[axis]
        if not 0 <= index < vol.shape[ax]:
            raise IndexError(f"index out of range 0..{vol.shape[ax] - 1}")
        s = np.take(vol, index, axis=ax)
        return np.ascontiguousarray(np.rot90(s))  # display orientation (superior/anterior up)

    def slice_png(self, pid, layer, axis, index):
        d = self.result_dir(pid)
        if not d:
            return None
        if layer in MODALITIES:
            vol = np.load(d / "view.npy", mmap_mode="r")[MODALITIES.index(layer)]
        elif layer in ("pred", "gt"):
            f = d / f"{layer}.npy"
            if not f.exists():
                return None
            vol = np.load(f, mmap_mode="r")  # label values 0,1,2,4 encoded directly in grayscale
        else:
            raise KeyError(layer)
        buf = io.BytesIO()
        Image.fromarray(self._slice(vol, axis, index).astype(np.uint8), mode="L").save(buf, format="PNG")
        return buf.getvalue()

    def meshes(self, pid, source="pred"):
        d = self.result_dir(pid)
        if not d:
            return None
        cache = d / f"mesh_{source}.json"
        if cache.exists():
            return json.loads(cache.read_text())
        f = d / f"{source}.npy"
        if not f.exists():
            return None
        lab = np.load(f)
        meta = json.loads((d / "result.json").read_text())["meta"]
        reg = brats_to_regions(lab)
        out = {"shape": list(lab.shape), "spacing": meta["spacing"],
               "regions": {r: region_mesh(reg[i], meta["spacing"]) for i, r in enumerate(("WT", "TC", "ET"))}}
        cache.write_text(json.dumps(out))
        return out

    def samples(self):
        if not self.s.samples_dir.exists():
            return []
        return sorted(p.name for p in self.s.samples_dir.iterdir() if p.is_dir() and (p / "image.nii.gz").exists())
