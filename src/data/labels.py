"""Label conventions and region construction.

Two label schemes are relevant:

BraTS (2017-2021) convention, used internally everywhere in this project:
    0 background, 1 necrotic / non-enhancing tumor core (NCR/NET),
    2 peritumoral edema (ED), 4 enhancing tumor (ET)

Medical Segmentation Decathlon (MSD) Task01_BrainTumour convention (the data we
actually have, derived from BraTS 2016/2017), per its dataset.json:
    0 background, 1 edema, 2 non-enhancing tumor, 3 enhancing tumour

MSD -> BraTS mapping: {0:0, 1:2, 2:1, 3:4}. After mapping, the standard BraTS
evaluation regions are built:
    WT = {1, 2, 4}, TC = {1, 4}, ET = {4}
"""
from __future__ import annotations

import numpy as np

REGIONS = ("WT", "TC", "ET")
BRATS_LABELS = (0, 1, 2, 4)
MSD_TO_BRATS = {0: 0, 1: 2, 2: 1, 3: 4}


def msd_to_brats(seg: np.ndarray) -> np.ndarray:
    seg = np.asarray(seg)
    uniq = set(np.unique(seg).tolist())
    if not uniq.issubset(MSD_TO_BRATS):
        raise ValueError(f"Unexpected MSD labels {sorted(uniq)}")
    lut = np.zeros(4, dtype=np.uint8)
    for k, v in MSD_TO_BRATS.items():
        lut[k] = v
    return lut[seg.astype(np.int64)]


def validate_brats_labels(seg: np.ndarray) -> None:
    uniq = set(np.unique(seg).tolist())
    if not uniq.issubset(BRATS_LABELS):
        raise ValueError(f"Labels {sorted(uniq)} not in BraTS set {BRATS_LABELS}")


def brats_to_regions(seg: np.ndarray) -> np.ndarray:
    """BraTS label map (..., ) -> stacked binary regions (3, ...) ordered WT, TC, ET."""
    seg = np.asarray(seg)
    wt = (seg == 1) | (seg == 2) | (seg == 4)
    tc = (seg == 1) | (seg == 4)
    et = seg == 4
    return np.stack([wt, tc, et]).astype(np.uint8)


def regions_to_brats(regions: np.ndarray) -> np.ndarray:
    """Binary regions (3, ...) -> BraTS label map, enforcing ET ⊆ TC ⊆ WT.

    ET voxels -> 4; TC\\ET -> 1; WT\\TC -> 2. A voxel predicted TC (or ET) but not
    WT is still assigned to the inner class, i.e. inner regions take priority, which
    makes the reconstructed map hierarchically consistent.
    """
    wt, tc, et = (np.asarray(r).astype(bool) for r in regions)
    out = np.zeros(wt.shape, dtype=np.uint8)
    out[wt] = 2
    out[tc] = 1
    out[et] = 4
    return out
