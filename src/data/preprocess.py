"""NIfTI loading, validation, normalisation and cropping.

All steps here are shared by offline caching (training) and online inference
(API), so training and serving preprocessing are identical by construction.

Pipeline for one case:
 1. Load the 4 modalities (either one 4D MSD file or 4 separate 3D files).
 2. Validate: 3D shape agreement, finite values, affine agreement between
    modalities, orientation codes recorded (no reorientation is applied because
    BraTS/MSD volumes are already co-registered to the same SRI24 grid; a
    mismatch between modalities is treated as an error).
 3. Resample to 1 mm isotropic only if voxel spacing deviates (BraTS/MSD are
    already 1 mm; resampling uses linear interp for images, nearest for labels).
 4. Brain mask = union of non-zero voxels across modalities (data are skull
    stripped, background is exactly 0).
 5. Per-modality z-score normalisation using brain voxels only, values clipped
    to [-5, 5], background set to 0.
 6. In-plane crop of CROP x CROP centred on the brain bounding box (offsets are
    stored so predictions can be pasted back into the original grid), axial
    slices restricted to the brain extent.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

MODALITIES = ("t1", "t1ce", "t2", "flair")
# MSD Task01 4D channel order (dataset.json): 0 FLAIR, 1 T1w, 2 T1gd(=T1ce), 3 T2w
MSD_CHANNEL_ORDER = {"flair": 0, "t1": 1, "t1ce": 2, "t2": 3}
CROP = 192
CLIP = 5.0


@dataclass
class CaseMeta:
    case_id: str
    orig_shape: tuple  # (X, Y, Z)
    spacing: tuple
    orientation: str
    y0: int  # crop offsets in original grid (axis 0 / axis 1 of X,Y)
    x0: int
    z_min: int  # first kept axial slice (inclusive)
    z_max: int  # last kept axial slice (exclusive)
    brain_voxels: int
    resampled: bool

    def to_dict(self):
        d = asdict(self)
        d["orig_shape"] = list(self.orig_shape)
        d["spacing"] = [float(s) for s in self.spacing]
        return d


class ValidationError(ValueError):
    pass


def load_msd_case(image_path: str | Path, label_path: str | Path | None = None):
    """Return (dict modality->3D array, affine, zooms, label or None)."""
    img = nib.load(str(image_path))
    if img.ndim != 4 or img.shape[3] != 4:
        raise ValidationError(f"Expected 4D image with 4 channels, got {img.shape}")
    data = np.asarray(img.dataobj, dtype=np.float32)
    vols = {m: data[..., c] for m, c in MSD_CHANNEL_ORDER.items()}
    label = None
    if label_path is not None:
        lab = nib.load(str(label_path))
        label = np.asarray(lab.dataobj).astype(np.uint8)
    return vols, img.affine, img.header.get_zooms()[:3], label


def load_separate_modalities(paths: dict, label_path=None):
    """paths: modality -> nifti path. Validates affine/shape agreement."""
    missing = [m for m in MODALITIES if m not in paths]
    if missing:
        raise ValidationError(f"Missing modalities: {missing}")
    vols, affine, zooms = {}, None, None
    for m in MODALITIES:
        im = nib.load(str(paths[m]))
        if im.ndim != 3:
            if im.ndim == 4 and im.shape[3] == 1:
                arr = np.asarray(im.dataobj, dtype=np.float32)[..., 0]
            else:
                raise ValidationError(f"{m}: expected a 3D volume, got shape {im.shape}")
        else:
            arr = np.asarray(im.dataobj, dtype=np.float32)
        if affine is None:
            affine, zooms = im.affine, im.header.get_zooms()[:3]
        else:
            if arr.shape != next(iter(vols.values())).shape:
                raise ValidationError(f"{m}: shape {arr.shape} differs from other modalities")
            if not np.allclose(im.affine, affine, atol=1e-3):
                raise ValidationError(f"{m}: affine differs from other modalities (not co-registered)")
        vols[m] = arr
    label = None
    if label_path is not None:
        label = np.asarray(nib.load(str(label_path)).dataobj).astype(np.uint8)
    return vols, affine, zooms, label


def validate_volumes(vols: dict, label: np.ndarray | None = None):
    shapes = {m: v.shape for m, v in vols.items()}
    if len(set(shapes.values())) != 1:
        raise ValidationError(f"Modality shapes differ: {shapes}")
    shape = next(iter(shapes.values()))
    if len(shape) != 3:
        raise ValidationError(f"Volumes must be 3D, got {shape}")
    if min(shape[:2]) < 64 or shape[2] < 16:
        raise ValidationError(f"Volume too small: {shape}")
    for m, v in vols.items():
        if not np.isfinite(v).all():
            raise ValidationError(f"{m}: contains NaN/Inf")
        if v.max() == v.min():
            raise ValidationError(f"{m}: constant volume (empty or wrong file?)")
    if label is not None and label.shape != shape:
        raise ValidationError(f"Label shape {label.shape} != image shape {shape}")
    return shape


def resample_if_needed(vols, label, zooms, target=(1.0, 1.0, 1.0)):
    zooms = tuple(float(z) for z in zooms)
    if np.allclose(zooms, target, atol=0.05):
        return vols, label, False
    factors = [z / t for z, t in zip(zooms, target)]
    vols = {m: ndimage.zoom(v, factors, order=1) for m, v in vols.items()}
    if label is not None:
        label = ndimage.zoom(label, factors, order=0)
    return vols, label, True


def normalize(vols: dict, brain: np.ndarray) -> np.ndarray:
    """Return (4, X, Y, Z) float32 in MODALITIES order, z-scored inside brain."""
    out = np.zeros((len(MODALITIES),) + brain.shape, dtype=np.float32)
    for i, m in enumerate(MODALITIES):
        v = vols[m]
        vals = v[brain]
        mu, sd = float(vals.mean()), float(vals.std())
        sd = sd if sd > 1e-6 else 1.0
        z = np.clip((v - mu) / sd, -CLIP, CLIP)
        z[~brain] = 0.0
        out[i] = z
    return out


def _crop_offset(lo, hi, size, crop):
    centre = (lo + hi) // 2
    start = centre - crop // 2
    return int(np.clip(start, 0, max(size - crop, 0)))


def preprocess_case(case_id, vols, affine, zooms, label=None, crop=CROP):
    """Full preprocessing. Returns (image (Zk,4,crop,crop) f32, seg (Zk,crop,crop) or None, meta).

    Axis convention: arrays are (X, Y, Z) as stored in NIfTI; slices are taken
    along Z (axial for BraTS/MSD RAS/LPS volumes)."""
    validate_volumes(vols, label)
    vols, label, resampled = resample_if_needed(vols, label, zooms)
    shape = next(iter(vols.values())).shape
    brain = np.zeros(shape, dtype=bool)
    for v in vols.values():
        brain |= v != 0
    if brain.sum() < 1000:
        raise ValidationError("Brain mask has <1000 voxels; is the input skull-stripped MRI?")
    norm = normalize(vols, brain)

    xs, ys, zs = np.where(brain)
    y0 = _crop_offset(xs.min(), xs.max() + 1, shape[0], crop)
    x0 = _crop_offset(ys.min(), ys.max() + 1, shape[1], crop)
    z_min, z_max = int(zs.min()), int(zs.max()) + 1

    def crop_pad(a):  # a: (..., X, Y, Z) -> (..., crop, crop, Zk)
        sub = a[..., y0:y0 + crop, x0:x0 + crop, z_min:z_max]
        pad = [(0, 0)] * (sub.ndim - 3) + [(0, crop - sub.shape[-3]), (0, crop - sub.shape[-2]), (0, 0)]
        return np.pad(sub, pad) if any(p[1] for p in pad) else sub

    img = crop_pad(norm)  # (4, crop, crop, Zk)
    img = np.ascontiguousarray(np.transpose(img, (3, 0, 1, 2)))  # (Zk, 4, crop, crop)
    seg = None
    if label is not None:
        s = crop_pad(label)
        seg = np.ascontiguousarray(np.transpose(s, (2, 0, 1)))  # (Zk, crop, crop)

    meta = CaseMeta(
        case_id=case_id,
        orig_shape=tuple(int(s) for s in shape),
        spacing=(1.0, 1.0, 1.0) if resampled else tuple(float(z) for z in zooms),
        orientation="".join(nib.aff2axcodes(affine)),
        y0=y0, x0=x0, z_min=z_min, z_max=z_max,
        brain_voxels=int(brain.sum()), resampled=resampled,
    )
    return img, seg, meta


def uncrop(pred_crop: np.ndarray, meta: CaseMeta | dict, fill=0) -> np.ndarray:
    """pred_crop: (C, Zk, crop, crop) or (Zk, crop, crop) -> original grid (..., X, Y, Z)."""
    m = meta if isinstance(meta, dict) else meta.to_dict()
    X, Y, Z = m["orig_shape"]
    lead = pred_crop.shape[:-3]
    out = np.full(lead + (X, Y, Z), fill, dtype=pred_crop.dtype)
    zk, cy, cx = pred_crop.shape[-3:]
    y0, x0, z0 = m["y0"], m["x0"], m["z_min"]
    hy, hx = min(cy, X - y0), min(cx, Y - x0)
    p = np.moveaxis(pred_crop, -3, -1)  # (..., crop, crop, Zk)
    out[..., y0:y0 + hy, x0:x0 + hx, z0:z0 + zk] = p[..., :hy, :hx, :]
    return out
