# Multimodal Brain Tumor Segmentation — Swin Transformer + U-Net + Text-Spatial Attention

A research and educational prototype that segments glioma sub-regions from multimodal brain MRI (T1, T1ce, T2, FLAIR). The repository covers the full path from data to app: data pipeline, a from-scratch Swin-Transformer/U-Net hybrid, a Text-Spatial Attention study, Dice-Focal loss, ablations, evidence-grounded reports, a FastAPI backend, a React + TypeScript viewer (2D and 3D), and Docker deployment.

> **Not a medical device.** The model was trained and evaluated only on public research data. Its outputs are research predictions, not diagnoses.

## Links

| | |
|---|---|
| 🎬 **Demo video** (1920×1080, 2:40) | [Watch on Google Drive](https://drive.google.com/file/d/1bcbxWD_xpdGQr46E1CmHl-7ZYOQrxVjH/view?usp=sharing) |
| 🧠 **Trained model** (weights, model card, test results) | [kaggle.com/models/dekuotaku/brain-tumor-swin-unet](https://www.kaggle.com/models/dekuotaku/brain-tumor-swin-unet) |
| 📦 **Dataset** (MSD Task01_BrainTumour, 7.1 GB `.tar`, public, no login) | [Direct download](https://msd-for-monai.s3-us-west-2.amazonaws.com/Task01_BrainTumour.tar) · [Medical Segmentation Decathlon](http://medicaldecathlon.com/) · setup steps in [Data → training → evaluation](#data--training--evaluation) |
| 💻 **Source code** | [github.com/dekuotaku123/multimodal-brain-tumor-segmentation](https://github.com/dekuotaku123/multimodal-brain-tumor-segmentation) |

The demo is a screen recording of the real app running the deployed E3 model on held-out test patient BRATS_004, with the inference wait shortened. It was recorded with `scripts/demo/record.mjs` and `scripts/demo/build_video.mjs`.

## Why it matters

Gliomas are the most common primary malignant brain tumours. Clinicians track three nested sub-regions on MRI:
- **whole tumour (WT)** — edema plus core;
- **tumour core (TC)**;
- **enhancing tumour (ET)**.

Manual 3D delineation is slow and varies between readers. Automated segmentation is a standard benchmark task (BraTS) and a building block for volumetric tracking.

## What was actually done (honest summary)

| Item | Status |
|---|---|
| Dataset | **MSD Task01_BrainTumour** (BraTS 2016/2017-derived, CC-BY-SA 4.0). All 484 labelled cases downloaded and verified against the S3 multipart ETag. Official BraTS 2020/2021/2023 **not obtained**: they need your Synapse/CBICA registration (`DATASET_RESEARCH.md`). |
| Compute | **Local NVIDIA RTX 4050 Laptop GPU (6 GB)**, PyTorch 2.11 + CUDA 12.8, bf16. **Google Colab was not used**; the Colab notebook is provided but was not executed. |
| Models trained | **All 5 experiments (E1–E5) trained and evaluated** on the RTX 4050, 15–40 epochs each (early stopping). |
| Text-Spatial Attention | Implemented and tested (gradient flow; outputs depend on the text). No paired image–report data exists for these cases, so the text is a **fixed, non-patient-specific description of the three regions**, i.e. a controlled input. It is compared against an equal-capacity learned-token control. **No vision-language learning is claimed.** |
| Backend / frontend | API tested with pytest, and also manually with real held-out cases. Frontend builds, and its API calls were exercised through the dev proxy. The UI was checked end to end in a headless browser (see demo video). |
| Docker | **Built and run.** `docker compose up --build` works end to end with the final E3 model: health, sample prediction, a real NIfTI upload through nginx, slices, mesh and report all return 200, with about 11 s CPU inference per volume. |

## Results (actual — read from `artifacts/results/`)

All numbers come from single training runs (seed 42). Evaluation is per patient in 3D, in the original 240×240×155 grid, macro-averaged, threshold 0.5, with hierarchy enforcement as the only post-processing. The **72 test patients** were never used for training or model selection. They are a held-out split of MSD Task01, so the numbers are **not comparable to the BraTS leaderboard**.

### Held-out test set (72 patients)

| Experiment | Model | Loss | WT Dice | TC Dice | ET Dice | **Mean Dice** | WT HD95 | TC HD95 | ET HD95 |
|---|---|---|---|---|---|---|---|---|---|
| E1 | U-Net (8.1 M) | Dice+BCE | 0.897 | 0.797 | 0.745 | 0.813 | 8.9 | 5.8 | 25.1 |
| E2 | Swin-UNet (7.0 M) | Dice+BCE | 0.902 | 0.797 | 0.746 | 0.815 | 10.1 | 8.4 | 25.9 |
| **E3** | **Swin-UNet (7.0 M)** | **Dice+Focal** | **0.903** | **0.813** | 0.750 | 0.822 | 5.0 | 7.5 | 25.4 |
| E4 | Swin-UNet + TSA, text tokens (8.9 M) | Dice+Focal | 0.898 | 0.778 | 0.747 | 0.807 | 6.7 | 7.4 | 24.7 |
| E5 | Swin-UNet + TSA, learned tokens, no text (9.0 M) | Dice+Focal | 0.897 | 0.798 | **0.773** | **0.823** | **4.3** | 6.5 | **19.3** |

HD95 is in mm (mean over patients). The ET HD95 means are inflated by cases where exactly one of GT and prediction is empty, scored at 373 mm under the BraTS convention. The ET HD95 median is about 2.4 mm.

The full tables are in `artifacts/results/comparison_test.md` and `comparison_val.md`. They include IoU, precision, recall, specificity, median and micro Dice.

| Experiment | Epochs (early stopping, patience 8) | Best val Dice (25-patient monitor) | Full val split (73) mean Dice | GPU training time |
|---|---|---|---|---|
| E1 | 15 | 0.848 | 0.807 | 25 min |
| E2 | 33 | 0.863 | 0.818 | 63 min |
| E3 | 40 | 0.871 | **0.826** | 124 min* |
| E4 | 20 | 0.857 | 0.808 | 28 min |
| E5 | 23 | 0.861 | 0.816 | 43 min |

\*E1 and E3 used the original CPU data pipeline. E4, E5 and E2 used the faster thread-prefetch + GPU-augmentation pipeline, which has the same transforms and parameter ranges (see `PROJECT_PROGRESS.md`, Phase 7).

### Are the differences real? (paired bootstrap, 10,000 resamples of the 72 test patients)

| Comparison | Δ mean Dice | 95% CI | Conclusion |
|---|---|---|---|
| E3 − E1 (Swin+DiceFocal vs U-Net) | +0.009 | [−0.002, +0.019] | likely better, **not significant** |
| E2 − E1 (Swin vs U-Net, same loss) | +0.002 | [−0.008, +0.011] | no difference |
| E3 − E2 (Dice+Focal vs Dice+BCE) | +0.007 | [−0.002, +0.016] | likely better, **not significant** |
| E3 − E5 | −0.001 | [−0.011, +0.007] | tie |
| **E3 − E4** | **+0.015** | [+0.005, +0.023] | **significant: text tokens hurt** |
| **E5 − E4** | **+0.015** | [+0.005, +0.030] | **significant: text tokens hurt** |
| **E2 − E4** | **+0.007** | [+0.002, +0.013] | **significant** |

Per-region comparisons are in `artifacts/results/paired_bootstrap_test.md`.

### Interpretation

1. **Hybrid Swin-UNet vs U-Net.** The hybrid is numerically better and has a clearly lower WT HD95 with Dice-Focal (5.0 vs 8.9 mm). However, with 72 test patients and one seed per model, the Dice gain is **not statistically conclusive**.
2. **Dice-Focal vs Dice-BCE.** On the same architecture (E3 vs E2), Dice-Focal is +0.007 mean Dice and +0.016 TC Dice. The direction is consistent, but the result is not significant.
3. **Text-Spatial Attention was _not_ validated as beneficial.** With text tokens (E4), the model is **significantly worse** than the identical module with learned tokens (E5), and worse than no attention at all (E3).
   - **The trained E4 model effectively ignores the text.** Replacing the text tokens with zeros, a random permutation of the same tokens, or random vectors changes fewer than 0.5% of predicted WT voxels, and changes Dice by at most 0.0002 (`text_sensitivity_test.json`).
   - **This is the expected outcome** when the "text" is the same three region definitions for every patient. It carries no per-case information, so it can at best act as a fixed prior.
   - **E5 ties E3.** So the extra cross-attention capacity alone does not help either, apart from a non-significant ET gain.
   - **A genuine test needs paired, case-specific reports** (e.g. TextBraTS with BraTS 2020).
4. **Deployed model: E3**, chosen by full-validation-split mean Dice (0.826, the best of the five), **not** by test score.

### Figures

| | |
|---|---|
| ![training curves](artifacts/figures/training_curves.png) | ![ablation](artifacts/figures/ablation_dice_test.png) |

Sample E3 predictions on test patients (worst, 1/3, 2/3 and best WT Dice; not cherry-picked) are in `artifacts/figures/sample_E3_*.png`. The worst case, BRATS_380, is a small tumour the model largely misses (WT Dice 0.33).



## Repository layout

```
src/data         NIfTI loading, validation, normalisation, cropping, label mapping, patient split, 2.5D dataset
src/models       unet.py (baseline), swin.py (Swin encoder from scratch), swin_unet.py (hybrid)
src/attention    text_spatial.py (TSA + learned-token control), text_prompts.py
src/losses       dice_focal.py (Dice+Focal, Dice+BCE baseline)
src/training     trainer.py (AMP, accumulation, cosine LR, early stopping, resumable checkpoints), config.py
src/evaluation   metrics.py (Dice, IoU, precision, recall, specificity, HD95; macro & micro)
src/inference    predictor.py (volume inference), visualize.py (marching-cubes meshes, overlays)
src/reporting    report.py (evidence-grounded report)
backend/app      FastAPI service
frontend/        React + TypeScript + Tailwind (Vite) viewer
configs/         base.yaml + e1..e5 experiment configs, split.json
scripts/         prepare_data, train, run_all.sh, evaluate, make_figures, export_model, verify_download, ...
notebooks/       brain_tumor_segmentation.ipynb (Colab version of the pipeline)
tests/           48 pytest tests
docs/            ARCHITECTURE.md, PREPROCESSING_AND_EVALUATION.md
artifacts/       results/, figures/, checkpoints/ (best.pt per experiment, deploy/model.pt), text/
```

## Dataset and licensing

- **MSD Task01_BrainTumour** — Antonelli et al., *Nat. Commun.* 2022; Simpson et al., arXiv:1902.09063. Hosted at <http://medicaldecathlon.com/> and the AWS Open Data registry. Licence **CC-BY-SA 4.0**. Contains 484 labelled multimodal MRI volumes (240×240×155, 1 mm, co-registered, skull-stripped) derived from BraTS 2016/2017.
- Please also cite the BraTS papers: Menze et al., IEEE TMI 2015; Bakas et al., Sci. Data 2017; Bakas et al., arXiv:1811.02629.
- **Label mapping:** MSD {1 edema, 2 non-enhancing, 3 enhancing} → BraTS {2, 1, 4}. Regions: WT = {1,2,4}, TC = {1,4}, ET = {4}. The mapping is validated per case against the original labels.
- Neither processed data nor raw data are redistributed by this repository.

## Method

### Preprocessing (details: `docs/PREPROCESSING_AND_EVALUATION.md`)

1. Validate the inputs (shapes, affines, finiteness, labels).
2. Build the brain mask from non-zero voxels.
3. Z-score each modality inside the brain and clip to [−5, 5].
4. Crop 192×192 around the brain (0 tumour voxels lost on all 484 cases) and keep the brain's axial extent.
5. Use 2.5D input: 3 adjacent slices × 4 modalities = 12 channels.
6. Split by patient, 70/15/15 with seed 42 (339 / 73 / 72).

### Architecture (details and diagram: `docs/ARCHITECTURE.md`)

- **E1 U-Net:** 5 levels, 32→512 channels, residual conv blocks, 8.1 M parameters.
- **Hybrid Swin-UNet**, 7.0 M parameters:
  - Swin encoder written from scratch: patch-4 embedding; 4 stages (C = 48/96/192/384, depths 2-2-2-2, heads 3-6-12-24); 6×6 window MSA with relative position bias; shifted windows with attention masks; patch merging; stochastic depth.
  - Conv stem skips at full and half resolution.
  - U-Net decoder: transposed-conv upsampling, skip concatenation, residual conv refinement.
  - Sigmoid heads for WT/TC/ET.
  - This is a deliberately reduced Swin-T: half the width, 2-2-2-2 depths, no ImageNet pretraining. The reductions are recorded in `docs/ARCHITECTURE.md`.
- **Text-Spatial Attention:**
  - multi-head cross-attention from spatial tokens (encoder stages 3 and 4) to 98 frozen BiomedBERT token embeddings;
  - gated residual and MLP;
  - attention weights can be inspected (`return_attn=True`);
  - **E5** replaces the text tokens with learned tokens of identical shape.

### Losses

- **Dice+Focal** (E3–E5): batch soft Dice + sigmoid focal (γ = 2), computed from logits for stability.
- **Dice+BCE** baseline (E1, E2).
- Formulation and rationale: `docs/ARCHITECTURE.md#losses`.

### Training

- AdamW (lr 3e-4, wd 1e-4), 200-step warmup then cosine decay.
- Batch 16 × 2 gradient accumulation.
- bf16 autocast, gradient clipping at 1.0.
- 40 epochs × 6000 slices per epoch, with 60% of sampled slices containing tumour.
- Augmentation: flips, plus intensity scale/shift.
- Early stopping (patience 8) on validation mean Dice, computed per patient in 3D on 25 fixed validation patients.
- Checkpoints: `last.pt` after every epoch (atomic write; full optimizer, scheduler and RNG state) and `best.pt`. Training resumes by re-running the same command.
- Per-epoch log: losses, validation Dice per region, learning rate, time, peak GPU memory, TSA gate values.

### Evaluation

- Per patient, in 3D, in the original 240×240×155 grid, read from the raw NIfTI files.
- Macro-averaged over patients; micro Dice also reported.
- Threshold 0.5 (not tuned).
- Hierarchy enforcement (ET ⊆ TC ⊆ WT) is the only post-processing.
- BraTS empty-mask convention.
- HD95 in mm.
- Reported on the full validation split (73) and the held-out test split (72).

## Running it

### Environment
```bash
py -3.12 -m venv .venv && .venv/Scripts/activate        # Linux/macOS: python3.12 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128   # or /whl/cpu
pip install -r requirements.txt
```

### Data → training → evaluation
```bash
# 1. download (7.1 GB, public) and verify
mkdir -p data_raw/download
curl -L -C - -o data_raw/download/Task01_BrainTumour.tar https://msd-for-monai.s3-us-west-2.amazonaws.com/Task01_BrainTumour.tar
python scripts/verify_download.py data_raw/download/Task01_BrainTumour.tar dfd1b5a5df62dadb48cad3d347148c70-907 7608266240
tar -xf data_raw/download/Task01_BrainTumour.tar -C data_raw --exclude='._*'
# 2. preprocess + split
python scripts/prepare_data.py --raw data_raw/Task01_BrainTumour --cache data_cache --workers 6
# 3. text embeddings for TSA (already committed in artifacts/text/)
python scripts/make_text_embeddings.py
# 4. train all experiments (resumable)
bash scripts/run_all.sh                 # or: python scripts/train.py configs/e3_swin_dicefocal.yaml
# 5. evaluate + figures
python scripts/evaluate.py artifacts/checkpoints/E3_swinunet_dicefocal/best.pt --split test
python scripts/make_figures.py --samples-from E3_swinunet_dicefocal
python -m pytest -q tests
```

### Inference from Python
```python
from src.inference.predictor import Predictor
from src.data.preprocess import load_separate_modalities
p = Predictor("artifacts/checkpoints/deploy/model.pt", device="cpu")
vols, aff, zooms, _ = load_separate_modalities({"t1": "t1.nii.gz", "t1ce": "t1ce.nii.gz", "t2": "t2.nii.gz", "flair": "flair.nii.gz"})
out = p.predict("case", vols, aff, zooms)    # out["labelmap"] (BraTS labels), out["regions"], out["probs"]
```

Inputs must be co-registered, skull-stripped and BraTS-like (same grid for all modalities). Raw clinical DICOMs need registration and skull stripping first; this project does not perform those steps.

### Backend and frontend (development)
```bash
python scripts/export_model.py artifacts/checkpoints/E3_swinunet_dicefocal/best.pt   # -> artifacts/checkpoints/deploy/model.pt
python scripts/make_samples.py --n 5          # recreate demo cases (5 are already committed)
uvicorn backend.app.main:app --port 8000      # docs at http://localhost:8000/docs
cd frontend && npm install && npm run dev     # http://localhost:5173 (proxies /api -> :8000)
```

API endpoints:

| Endpoint | Purpose |
|---|---|
| `GET /health` | Service and model status |
| `GET /model/info` | Model details |
| `POST /predict` | Multipart upload: `t1`, `t1ce`, `t2`, `flair`, or a single `image4d`; optional `label` + `label_convention` |
| `GET /results/{id}` | Stored prediction |
| `GET /results/{id}/report[?format=md]` | Evidence-grounded report |
| `GET /results/{id}/slice/{layer}/{axis}/{index}.png` | Slice images for the viewer |
| `GET /results/{id}/mesh` | 3D meshes |
| `GET /results/{id}/download/prediction_seg.nii.gz` | Segmentation as NIfTI |
| `GET /samples`, `POST /predict/sample/{name}` | Bundled demo cases |

### Deployment (Docker)
```bash
cp .env.example .env
python scripts/export_model.py <best.pt>      # model.pt is mounted read-only, never baked into the image
docker compose up --build                     # frontend http://localhost:8080 , API http://localhost:8000
# ports taken? set FRONTEND_PORT / BACKEND_PORT in .env (tested here on 8090/8001)
```

- The backend image is CPU-only, which is practical: whole-volume inference takes seconds on a GPU and tens of seconds on CPU.
- For GPU, base the image on `nvidia/cuda`, install the cu128 torch wheel, set `DEVICE=cuda`, and add `gpus: all` to the compose file.
- Hosting: any Docker host with about 2 GB RAM works for CPU inference, because the model is about 35 MB.
- Do not expose a Colab runtime as a production API.
- The MSD data are CC-BY-SA. Keep attribution if you ship demo cases (`artifacts/samples/ATTRIBUTION.txt`).

## Limitations

- **Data**
  - Trained on BraTS 2016/2017-derived MSD data only, so performance on other scanners, protocols or tumour types is unknown.
  - Inputs must already be co-registered and skull-stripped.
- **Model**
  - 2.5D slice-wise model: through-plane context is limited to ±1 slice, and there is no 3D post-processing.
  - Reduced Swin configuration, trained from scratch without pretraining, and a short schedule (≤40 epochs) on a laptop GPU. A single seed per experiment, so small differences between experiments are within run-to-run noise.
- **Results**
  - Not comparable to BraTS leaderboard numbers (different data, split and evaluation server).
  - Probabilities are uncalibrated.
  - The report's "side" statements are image-geometry only, because MSD headers have identity affines.
- **Text-Spatial Attention**
  - The text is constant across patients, so it cannot carry patient-specific information.
  - Any benefit can only come from the text acting as a structured prior or initialisation.
  - Real image–report pairs, such as TextBraTS with official BraTS 2020 data, are needed to test vision-language benefits.

## Future work

- Run TSA with **TextBraTS** paired reports on official BraTS 2020 data, once access is granted.
- Full 3D or larger-context models (e.g. Swin-UNETR 3D) on a larger GPU, with ImageNet- or self-supervised pretraining.
- Multiple seeds and confidence intervals (bootstrap over patients).
- TTA and ensembling.
- Calibration (temperature scaling) before exposing probabilities.
- An external test set (BraTS 2021 or UCSF-PDGM).
