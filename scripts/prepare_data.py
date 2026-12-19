"""Extract (if needed), validate, preprocess and cache MSD Task01_BrainTumour.

Usage:
  python scripts/prepare_data.py --raw data_raw/Task01_BrainTumour --cache data_cache --workers 6

Writes per-case cache files, index.json (slice tumour flags), dataset_inventory.json
(per-case validation record), splits/split.json (patient-level, seed 42), and
label_validation.json (region masks re-derived and checked against originals).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.labels import msd_to_brats, brats_to_regions, validate_brats_labels  # noqa: E402
from src.data.preprocess import load_msd_case, preprocess_case  # noqa: E402
from src.data.split import patient_split, save_split  # noqa: E402


def process(case_id, img_path, lab_path, cache):
    out = Path(cache) / case_id
    if (out / "meta.json").exists():
        meta = json.loads((out / "meta.json").read_text())
        return case_id, meta["record"], meta["tumor_slices"]
    vols, affine, zooms, lab_msd = load_msd_case(img_path, lab_path)
    msd_counts = {int(k): int(v) for k, v in zip(*np.unique(lab_msd, return_counts=True))}
    lab = msd_to_brats(lab_msd)
    validate_brats_labels(lab)
    # label-conversion check against original MSD labels
    reg = brats_to_regions(lab)
    assert reg[0].sum() == (lab_msd > 0).sum(), "WT mismatch"
    assert reg[1].sum() == ((lab_msd == 2) | (lab_msd == 3)).sum(), "TC mismatch"
    assert reg[2].sum() == (lab_msd == 3).sum(), "ET mismatch"
    img, seg, meta = preprocess_case(case_id, vols, affine, zooms, lab)
    # tumour voxels lost by cropping (should be 0)
    lost = int((lab > 0).sum() - (seg > 0).sum())
    tumor_slices = [bool(s.any()) for s in seg]
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "image.npy", img.astype(np.float16))
    np.save(out / "seg.npy", seg.astype(np.uint8))
    record = {
        **meta.to_dict(), "msd_label_counts": msd_counts, "tumor_voxels_lost_by_crop": lost,
        "n_slices_cached": int(img.shape[0]), "n_tumor_slices": int(sum(tumor_slices)),
        "wt_voxels": int(reg[0].sum()), "tc_voxels": int(reg[1].sum()), "et_voxels": int(reg[2].sum()),
        "image_md5": hashlib.md5(Path(img_path).read_bytes()).hexdigest(),
    }
    (out / "meta.json").write_text(json.dumps({**meta.to_dict(), "record": record, "tumor_slices": tumor_slices}))
    return case_id, record, tumor_slices


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    raw, cache = Path(a.raw), Path(a.cache)
    ds = json.loads((raw / "dataset.json").read_text())
    print("dataset.json:", {k: ds[k] for k in ("name", "modality", "labels", "numTraining", "numTest", "license") if k in ds})
    pairs = []
    for e in ds["training"]:
        img = raw / e["image"].lstrip("./")
        lab = raw / e["label"].lstrip("./")
        cid = img.name.replace(".nii.gz", "")
        pairs.append((cid, img, lab))
    if a.limit:
        pairs = pairs[:a.limit]
    cache.mkdir(parents=True, exist_ok=True)
    records, index, errors = {}, {}, {}
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(process, cid, str(i), str(l), str(cache)): cid for cid, i, l in pairs}
        for n, f in enumerate(as_completed(futs), 1):
            cid = futs[f]
            try:
                _, rec, flags = f.result()
                records[cid], index[cid] = rec, {"tumor_slices": flags}
            except Exception as e:  # record, keep going
                errors[cid] = repr(e)
            if n % 25 == 0 or n == len(pairs):
                print(f"{n}/{len(pairs)} processed, {len(errors)} errors", flush=True)
    (cache / "index.json").write_text(json.dumps(index))
    shapes = sorted({tuple(r["orig_shape"]) for r in records.values()})
    inv = {
        "n_cases_listed": len(pairs), "n_ok": len(records), "errors": errors,
        "shapes": [list(s) for s in shapes],
        "spacings": sorted({tuple(r["spacing"]) for r in records.values()}),
        "orientations": sorted({r["orientation"] for r in records.values()}),
        "resampled_cases": [c for c, r in records.items() if r["resampled"]],
        "cases_with_crop_loss": {c: r["tumor_voxels_lost_by_crop"] for c, r in records.items() if r["tumor_voxels_lost_by_crop"]},
        "cases_without_ET": [c for c, r in records.items() if r["et_voxels"] == 0],
        "cases_without_TC": [c for c, r in records.items() if r["tc_voxels"] == 0],
        "records": records,
    }
    (cache / "dataset_inventory.json").write_text(json.dumps(inv, indent=1))
    split = patient_split(sorted(records), seed=42)
    save_split(split, Path(__file__).resolve().parents[1] / "configs" / "split.json")
    print(json.dumps({k: v for k, v in inv.items() if k != "records"}, indent=1)[:3000])
    print({k: len(v) for k, v in split.items() if isinstance(v, list)})


if __name__ == "__main__":
    main()
