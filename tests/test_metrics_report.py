import numpy as np

from src.evaluation.metrics import HD_MAX, aggregate, case_metrics, hd95, region_metrics
from src.reporting.report import build_report, report_markdown


def cube(shape, lo, hi):
    m = np.zeros(shape, bool)
    m[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = True
    return m


def test_dice_iou_known_values():
    a = cube((20, 20, 20), (0, 0, 0), (10, 10, 10))
    b = cube((20, 20, 20), (5, 0, 0), (15, 10, 10))
    m = region_metrics(a, b)
    assert np.isclose(m["dice"], 0.5) and np.isclose(m["iou"], 1 / 3)
    assert np.isclose(m["precision"], 0.5) and np.isclose(m["recall"], 0.5)
    assert np.isclose(m["specificity"], (8000 - 1500) / (8000 - 1000))


def test_empty_handling():
    e = np.zeros((10, 10, 10), bool)
    f = cube((10, 10, 10), (2, 2, 2), (5, 5, 5))
    both = region_metrics(e, e)
    assert both["dice"] == 1 and both["hd95"] == 0
    one = region_metrics(f, e)
    assert one["dice"] == 0 and one["hd95"] == HD_MAX


def test_hd95_shift():
    a = cube((40, 40, 40), (10, 10, 10), (20, 20, 20))
    b = cube((40, 40, 40), (13, 10, 10), (23, 20, 20))  # shifted 3 voxels on axis 0
    h = hd95(a, b)
    assert 2.9 <= h <= 3.01
    assert np.isclose(hd95(a, b, spacing=(2, 1, 1)), 2 * h, atol=0.05)
    assert hd95(a, a) == 0


def test_aggregate():
    a = cube((10, 10, 10), (0, 0, 0), (5, 5, 5))
    reg = np.stack([a, a, a])
    per = [case_metrics(reg, reg), case_metrics(reg, np.zeros_like(reg))]
    s = aggregate(per)
    assert np.isclose(s["WT"]["dice"]["mean"], 0.5) and s["WT"]["n_empty_gt"] == 1


def test_report_grounded(phantom):
    from src.data.labels import brats_to_regions
    vols, seg = phantom
    reg = brats_to_regions(seg)
    meta = {"spacing": [1.0, 1.0, 1.0], "orig_shape": list(seg.shape), "orientation": "RAS", "brain_voxels": 1}
    brain = vols["t1"] != 0
    rep = build_report("x", reg, reg.astype(float) * 0.9, meta, brain, case_metrics(reg, reg))
    s = rep["region_statistics"]
    assert s["WT"]["voxels"] == int((seg > 0).sum())
    assert np.isclose(s["WT"]["volume_ml"], (seg > 0).sum() / 1000, atol=1e-3)
    assert s["ET"]["voxels"] == int((seg == 4).sum())
    text = " ".join(rep["findings"]).lower()
    for banned in ("glioma", "grade", "diagnos", "prognos", "treatment", "symptom"):
        assert banned not in text
    assert "not a medical diagnosis" in rep["disclaimer"]
    assert rep["ground_truth_comparison"]["WT"]["dice"] == 1.0
    assert "# Segmentation report" in report_markdown(rep)


def test_report_no_tumor():
    reg = np.zeros((3, 10, 10, 10), np.uint8)
    meta = {"spacing": [1.0, 1.0, 1.0], "orig_shape": [10, 10, 10], "orientation": "RAS"}
    rep = build_report("x", reg, None, meta)
    assert "no tumor" in rep["findings"][0].lower()


def test_metrics_json_serialisable():
    import json
    a = cube((10, 10, 10), (0, 0, 0), (5, 5, 5))
    json.dumps(case_metrics(np.stack([a, a, a]), np.stack([a, a, a])))
