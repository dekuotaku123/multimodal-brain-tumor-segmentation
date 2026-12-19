import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# NOTE: synthetic arrays below are used ONLY to unit-test code mechanics
# (shapes, label logic, I/O validation). They are never used as patient data,
# for training, or for any reported metric.


def make_phantom(shape=(96, 96, 40), seed=0):
    rng = np.random.default_rng(seed)
    X, Y, Z = np.meshgrid(*[np.arange(s) for s in shape], indexing="ij")
    c = np.array(shape) / 2
    brain = ((X - c[0]) / 40) ** 2 + ((Y - c[1]) / 44) ** 2 + ((Z - c[2]) / 18) ** 2 < 1
    vols = {}
    for i, m in enumerate(("t1", "t1ce", "t2", "flair")):
        v = (rng.normal(100 + 20 * i, 10, shape) * brain).astype(np.float32)
        vols[m] = v
    r = np.sqrt((X - 55) ** 2 + (Y - 50) ** 2 + (Z - 20) ** 2)
    seg = np.zeros(shape, np.uint8)
    seg[(r < 12) & brain] = 2
    seg[(r < 7) & brain] = 1
    seg[(r < 4) & brain] = 4
    return vols, seg


@pytest.fixture
def phantom():
    return make_phantom()


@pytest.fixture
def phantom_files(tmp_path, phantom):
    vols, seg = phantom
    aff = np.eye(4)
    paths = {}
    for m, v in vols.items():
        p = tmp_path / f"{m}.nii.gz"
        nib.save(nib.Nifti1Image(v, aff), str(p))
        paths[m] = p
    lp = tmp_path / "seg.nii.gz"
    nib.save(nib.Nifti1Image(seg, aff), str(lp))
    return paths, lp
