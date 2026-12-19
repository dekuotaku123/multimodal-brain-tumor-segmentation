import nibabel as nib
import numpy as np
import pytest

from src.data.labels import brats_to_regions, msd_to_brats, regions_to_brats, validate_brats_labels
from src.data.preprocess import (CROP, ValidationError, load_msd_case, load_separate_modalities, preprocess_case,
                                 uncrop, validate_volumes)
from src.data.split import assert_disjoint, patient_split
from src.data.dataset import context_stack


def test_msd_to_brats_mapping():
    msd = np.array([0, 1, 2, 3])
    assert msd_to_brats(msd).tolist() == [0, 2, 1, 4]
    with pytest.raises(ValueError):
        msd_to_brats(np.array([0, 5]))


def test_regions_definition():
    seg = np.array([0, 1, 2, 4])
    wt, tc, et = brats_to_regions(seg)
    assert wt.tolist() == [0, 1, 1, 1]
    assert tc.tolist() == [0, 1, 0, 1]
    assert et.tolist() == [0, 0, 0, 1]


def test_regions_roundtrip(phantom):
    _, seg = phantom
    assert np.array_equal(regions_to_brats(brats_to_regions(seg)), seg)


def test_regions_to_brats_hierarchy():
    # ET predicted without TC/WT -> still labelled 4; TC without WT -> 1
    reg = np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0]], dtype=np.uint8)[..., None]
    assert regions_to_brats(reg)[:, 0].tolist() == [4, 1, 2]


def test_validate_labels():
    validate_brats_labels(np.array([0, 1, 2, 4]))
    with pytest.raises(ValueError):
        validate_brats_labels(np.array([3]))


def test_load_separate_and_validate(phantom_files):
    paths, lp = phantom_files
    vols, aff, zooms, lab = load_separate_modalities(paths, lp)
    assert set(vols) == {"t1", "t1ce", "t2", "flair"}
    assert validate_volumes(vols, lab) == (96, 96, 40)


def test_missing_modality(phantom_files):
    paths, _ = phantom_files
    paths.pop("t1ce")
    with pytest.raises(ValidationError, match="Missing"):
        load_separate_modalities(paths)


def test_misaligned_modality(phantom_files, tmp_path):
    paths, _ = phantom_files
    v = nib.load(str(paths["t2"])).get_fdata().astype(np.float32)
    aff = np.eye(4)
    aff[0, 3] = 10
    bad = tmp_path / "t2_bad.nii.gz"
    nib.save(nib.Nifti1Image(v, aff), str(bad))
    paths["t2"] = bad
    with pytest.raises(ValidationError, match="affine"):
        load_separate_modalities(paths)


def test_shape_mismatch(phantom):
    vols, _ = phantom
    vols["t2"] = vols["t2"][:-1]
    with pytest.raises(ValidationError):
        validate_volumes(vols)


def test_constant_volume_rejected(phantom):
    vols, _ = phantom
    vols["flair"] = np.zeros_like(vols["flair"])
    with pytest.raises(ValidationError, match="constant"):
        validate_volumes(vols)


def test_load_msd_4d(tmp_path, phantom):
    vols, seg = phantom
    order = ["flair", "t1", "t1ce", "t2"]
    data = np.stack([vols[m] for m in order], -1)
    p = tmp_path / "img.nii.gz"
    nib.save(nib.Nifti1Image(data, np.eye(4)), str(p))
    v, _, _, _ = load_msd_case(p)
    for m in order:
        assert np.array_equal(v[m], vols[m])


def test_preprocess_and_uncrop(phantom):
    vols, seg = phantom
    # pad phantom into a larger grid so cropping is exercised
    big = {m: np.pad(v, ((80, 80), (80, 80), (0, 0))) for m, v in vols.items()}
    bseg = np.pad(seg, ((80, 80), (80, 80), (0, 0)))
    img, s, meta = preprocess_case("c", big, np.eye(4), (1, 1, 1), bseg)
    assert img.shape[1:] == (4, CROP, CROP) and s.shape[1:] == (CROP, CROP)
    assert (s > 0).sum() == (bseg > 0).sum()  # no tumour lost by crop
    brain = img[:, 0] != 0
    assert abs(img[:, 0][brain].mean()) < 0.05 and abs(img[:, 0][brain].std() - 1) < 0.05
    back = uncrop(s, meta)
    assert np.array_equal(back, bseg)


def test_resampling_triggered(phantom):
    vols, seg = phantom
    img, s, meta = preprocess_case("c", vols, np.diag([2, 2, 2, 1]), (2, 2, 2), seg)
    assert meta.resampled and meta.orig_shape == (192, 192, 80)


def test_patient_split_disjoint_and_reproducible():
    ids = [f"BRATS_{i:03d}" for i in range(484)]
    a, b = patient_split(ids, seed=42), patient_split(ids, seed=42)
    assert a == b
    assert_disjoint(a)
    assert len(a["train"]) + len(a["val"]) + len(a["test"]) == 484
    assert len(a["train"]) == 339 and len(a["val"]) == 73


def test_context_stack_edges():
    img = np.arange(5)[:, None, None, None] * np.ones((5, 4, 2, 2))
    x = context_stack(img, 0, 1)
    assert x.shape == (12, 2, 2)
    assert x[:4].max() == 0 and x[4:8].max() == 0 and x[8:].max() == 1  # clamped at z=0
