"""Generate notebooks/brain_tumor_segmentation.ipynb (Colab) from cell sources below."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})


md("""
# Multimodal Brain Tumor Segmentation — Swin Transformer + U-Net + Text-Spatial Attention

Colab version of the project pipeline. Every substantial piece of code lives in the repository's `src/` package; this notebook orchestrates it.

**Data:** Medical Segmentation Decathlon Task01_BrainTumour (BraTS 2016/2017-derived, CC-BY-SA 4.0, public download). Official BraTS 2020/2021 need registration — see `DATASET_RESEARCH.md`.

**Research prototype — not for clinical use.**

Runtime: *Runtime → Change runtime type → GPU*. Every training run writes `last.pt` to Google Drive after each epoch. Re-running a training cell resumes from that checkpoint.
""")
md("## 1. Environment inspection")
code("""
!nvidia-smi
import torch, platform, shutil, os
print('Python', platform.python_version(), '| torch', torch.__version__, '| CUDA', torch.version.cuda)
print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')
if torch.cuda.is_available():
    print('VRAM GB:', round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1))
    print('bf16 supported:', torch.cuda.is_bf16_supported())
!nproc; free -g; df -h /content
""")
md("## 2. Google Drive and project directory")
code("""
from google.colab import drive
drive.mount('/content/drive')
DRIVE = '/content/drive/MyDrive/BrainTumorSegmentation'
for d in ['datasets', 'checkpoints', 'experiments', 'logs', 'predictions', 'reports', 'exports', 'backups', 'code']:
    os.makedirs(f'{DRIVE}/{d}', exist_ok=True)
print(os.listdir(DRIVE))
""")
md("""
## 3. Get the code

Option A: upload `brain-tumor-segmentation.zip` (the repo, without `data_*`, `.venv` and `node_modules`) to `MyDrive/BrainTumorSegmentation/code/`.
Option B: `git clone` your fork.
""")
code("""
REPO = '/content/brain-tumor-segmentation'
zip_path = f'{DRIVE}/code/brain-tumor-segmentation.zip'
if not os.path.exists(REPO):
    if os.path.exists(zip_path):
        !unzip -q "{zip_path}" -d /content/
    else:
        raise SystemExit('Upload the repo zip to Drive (see above) or git clone it to ' + REPO)
%cd {REPO}
!pip -q install nibabel scikit-image pyyaml transformers fastapi python-multipart
""")
md("""
## 4–6. Dataset download and integrity check

The archive (7.09 GB) is fetched from the public MSD S3 bucket (AWS Open Data registry) into Drive once, then extracted to local `/content` disk for fast I/O. Integrity checks: the S3 `Content-Length` must match the downloaded size, and the archive must contain 484 image/label pairs as listed in `dataset.json`.
""")
code("""
URL = 'https://msd-for-monai.s3-us-west-2.amazonaws.com/Task01_BrainTumour.tar'
TAR = f'{DRIVE}/datasets/Task01_BrainTumour.tar'
if not os.path.exists(TAR):
    !wget -q --show-progress -c -O "{TAR}" "{URL}"
import subprocess, re
hdr = subprocess.run(['curl', '-sI', URL], capture_output=True, text=True).stdout
expected = int(re.search(r'Content-Length: (\\d+)', hdr, re.I).group(1))
print('size ok:', os.path.getsize(TAR) == expected, os.path.getsize(TAR), expected)
if not os.path.exists('data_raw/Task01_BrainTumour/dataset.json'):
    os.makedirs('data_raw', exist_ok=True)
    !tar -xf "{TAR}" -C data_raw --exclude='._*'
import json, glob
ds = json.load(open('data_raw/Task01_BrainTumour/dataset.json'))
print({k: ds[k] for k in ['name', 'licence', 'modality', 'labels', 'numTraining']})
print('images', len(glob.glob('data_raw/Task01_BrainTumour/imagesTr/BRATS_*.nii.gz')),
      'labels', len(glob.glob('data_raw/Task01_BrainTumour/labelsTr/BRATS_*.nii.gz')))
""")
md("## 7. Data exploration")
code("""
import nibabel as nib, numpy as np, matplotlib.pyplot as plt
img = nib.load('data_raw/Task01_BrainTumour/imagesTr/BRATS_001.nii.gz')
lab = np.asarray(nib.load('data_raw/Task01_BrainTumour/labelsTr/BRATS_001.nii.gz').dataobj)
print(img.shape, img.header.get_zooms(), nib.aff2axcodes(img.affine), np.unique(lab, return_counts=True))
z = int(np.argmax((lab > 0).sum((0, 1))))
fig, ax = plt.subplots(1, 5, figsize=(18, 4))
for i, n in enumerate(['FLAIR', 'T1w', 'T1gd', 'T2w']):
    ax[i].imshow(np.rot90(img.dataobj[:, :, z, i]), cmap='gray'); ax[i].set_title(n); ax[i].axis('off')
ax[4].imshow(np.rot90(lab[:, :, z]), cmap='viridis'); ax[4].set_title('MSD label 1 ED / 2 NET / 3 ET'); ax[4].axis('off')
""")
md("""
## 8–9. Preprocessing, label validation, patient-level split

`scripts/prepare_data.py`:
- validates shape, finiteness and labels;
- maps MSD→BraTS labels {1→2, 2→1, 3→4} and asserts that the WT/TC/ET voxel counts match the original labels;
- applies brain-masked z-score normalisation per modality;
- crops a 192×192 window centred on the brain and verifies that no tumour voxels are lost;
- writes a float16 memory-mapped cache and the seed-42 70/15/15 patient-level split.
""")
code("""
!python scripts/prepare_data.py --raw data_raw/Task01_BrainTumour --cache data_cache --workers 4
!python -c "import json;s=json.load(open('configs/split.json'));print({k:len(v) for k,v in s.items() if isinstance(v,list)})"
""")
md("## 10–13. Models, Text-Spatial Attention, losses — unit tests")
code("""
!python scripts/make_text_embeddings.py   # frozen BiomedBERT embeddings of the fixed region definitions
!python -m pytest -q tests
!python scripts/benchmark_models.py
""")
md("""
## 14. Training (E1–E5)

Each run is resumable: re-running a cell continues from `last.pt` in Drive. bf16 autocast; effective batch 32 (16 × 2 accumulation); warmup + cosine LR; early stopping (patience 8) on validation mean Dice.

| Exp | Model | Loss | Text |
|---|---|---|---|
| E1 | U-Net | Dice+BCE | — |
| E2 | Swin-UNet | Dice+BCE | — |
| E3 | Swin-UNet | Dice+Focal | — |
| E4 | Swin-UNet + TSA | Dice+Focal | fixed region-definition text (frozen BiomedBERT) |
| E5 | Swin-UNet + TSA | Dice+Focal | learned tokens, no text (matched control) |
""")
for cfg, name in [("e1_unet", "E1_unet_dicebce"), ("e2_swin", "E2_swinunet_dicebce"), ("e3_swin_dicefocal", "E3_swinunet_dicefocal"),
                  ("e4_swin_tsa_text", "E4_swinunet_tsa_text"), ("e5_swin_tsa_learned", "E5_swinunet_tsa_learned_notext")]:
    code(f"!python scripts/train.py configs/{cfg}.yaml --out \"{{DRIVE}}/checkpoints/{name}\"")
md("## 15–16. Evaluation (held-out test patients, original 240×240×155 grid) and ablation table")
code("""
import shutil, os
for e in ['E1_unet_dicebce','E2_swinunet_dicebce','E3_swinunet_dicefocal','E4_swinunet_tsa_text','E5_swinunet_tsa_learned_notext']:
    src = f'{DRIVE}/checkpoints/{e}'
    if os.path.exists(f'{src}/best.pt'):
        os.makedirs(f'artifacts/checkpoints/{e}', exist_ok=True)
        for f in ['best.pt', 'train_log.jsonl', 'config.json']:
            shutil.copy(f'{src}/{f}', f'artifacts/checkpoints/{e}/{f}')
        !python scripts/evaluate.py artifacts/checkpoints/{e}/best.pt --split val --no-hd
        !python scripts/evaluate.py artifacts/checkpoints/{e}/best.pt --split test
""")
md("## 17. Visualisation: curves, ablation plot, sample predictions")
code("""
!python scripts/make_figures.py --samples-from E3_swinunet_dicefocal
from IPython.display import Image, display, Markdown
display(Markdown(open('artifacts/results/comparison_test.md').read()))
for f in ['training_curves.png', 'validation_region_dice.png', 'ablation_dice_test.png']:
    display(Image(f'artifacts/figures/{f}'))
""")
md("## 18. Evidence-grounded report for one held-out case")
code("""
import json, sys
sys.path.insert(0, '.')
from src.inference.predictor import Predictor
from src.data.preprocess import load_msd_case
from src.data.labels import msd_to_brats, brats_to_regions
from src.evaluation.metrics import case_metrics
from src.reporting.report import build_report, report_markdown
split = json.load(open('configs/split.json'))
cid = split['test'][0]
p = Predictor('artifacts/checkpoints/E3_swinunet_dicefocal/best.pt')
vols, aff, zooms, lab = load_msd_case(f'data_raw/Task01_BrainTumour/imagesTr/{cid}.nii.gz', f'data_raw/Task01_BrainTumour/labelsTr/{cid}.nii.gz')
r = p.predict(cid, vols, aff, zooms)
gt = brats_to_regions(msd_to_brats(lab))
rep = build_report(cid, r['regions'], r['probs'], r['meta'], vols['t1'] != 0, case_metrics(r['regions'], gt))
display(Markdown(report_markdown(rep)))
""")
md("## 19. Export the deployable model and back up results to Drive")
code("""
!python scripts/export_model.py artifacts/checkpoints/E3_swinunet_dicefocal/best.pt
!cp -r artifacts/results artifacts/figures "{DRIVE}/experiments/"
!cp artifacts/checkpoints/deploy/model.pt "{DRIVE}/exports/"
""")
md("""
## 20. Final verification

Re-run the tests and the API test suite. Then confirm the exported model loads on CPU.
""")
code("""
!python -m pytest -q tests
from src.inference.predictor import Predictor
print(Predictor('artifacts/checkpoints/deploy/model.pt', device='cpu').info)
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                    "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                    "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
out = ROOT / "notebooks" / "brain_tumor_segmentation.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out, len(cells), "cells")
