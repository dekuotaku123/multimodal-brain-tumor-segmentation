"""Copy N held-out TEST-split cases into artifacts/samples/<case>/ for the API demo (local use only;
MSD data are CC-BY-SA 4.0 — keep attribution if you redistribute)."""
import argparse, json, shutil
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=5)
ap.add_argument("--raw", default=str(ROOT / "data_raw" / "Task01_BrainTumour")); a = ap.parse_args()
test = json.loads((ROOT / "configs" / "split.json").read_text())["test"][:a.n]
for cid in test:
    d = ROOT / "artifacts" / "samples" / cid; d.mkdir(parents=True, exist_ok=True)
    shutil.copy(Path(a.raw) / "imagesTr" / f"{cid}.nii.gz", d / "image.nii.gz")
    shutil.copy(Path(a.raw) / "labelsTr" / f"{cid}.nii.gz", d / "label.nii.gz")
    print("sample", cid)
(ROOT / "artifacts" / "samples" / "ATTRIBUTION.txt").write_text(
    "Cases from the Medical Segmentation Decathlon Task01_BrainTumour (BraTS 2016/2017), CC-BY-SA 4.0.\n"
    "http://medicaldecathlon.com/ — held-out test split of this project (never used for training).\n")
