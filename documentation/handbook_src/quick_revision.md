# Quick Revision Guide

A dense summary for the hour before an interview. Every number is from the repository. For explanations, see the full handbook.

## 1. The pitch

**One paragraph.** A research prototype that segments brain tumours on MRI. Input: four co-registered, skull-stripped MRI scans of one patient (T1, T1ce, T2, FLAIR; 240x240x155 at 1 mm). Output: three nested regions — whole tumour (WT), tumour core (TC), enhancing tumour (ET) — plus a measurement report, 2D overlays and a 3D view. The model is a 2.5D Swin-Transformer encoder with a U-Net decoder, written from scratch in PyTorch (7.0 M parameters), trained on 339 patients of the public MSD Task01 dataset (BraTS 2016-17 derived) on a 6 GB laptop GPU. Five experiments were compared with per-patient 3D metrics and paired bootstrap tests; the deployed model (E3) reaches mean Dice 0.822 (WT 0.903 / TC 0.813 / ET 0.750) on 72 held-out patients. It is served through FastAPI, viewed in React/TypeScript and packaged with Docker Compose; 48 automated tests.

**30-second answer.** "I built an end-to-end brain tumour segmentation system. It takes four MRI scans, and a Swin-Transformer U-Net I implemented from scratch outlines three nested tumour regions. On 72 patients it never saw, it gets 0.82 mean Dice. I also ran a controlled experiment with text-guided attention and showed, statistically, that it did not help. The model is served through a FastAPI backend and a React viewer with 2D overlays, 3D meshes and a measurement report, all in Docker."

**2-minute answer** (add to the 30 seconds):

- *Data:* 484 public patients, label mapping MSD -> BraTS checked per case, brain-masked z-score, 192x192 crop with stored offsets (0 tumour voxels lost), patient-level split 339/73/72.
- *Model:* 2.5D input (3 slices x 4 modalities = 12 channels); Swin encoder (windows 6x6, shifted windows with masks, relative position bias, patch merging) plus conv stem skips and a U-Net decoder; three sigmoid outputs because regions overlap.
- *Training:* Dice + Focal loss for imbalance; AdamW, warmup + cosine, bf16, gradient accumulation, early stopping on per-patient validation Dice; resumable checkpoints.
- *Evaluation:* per patient, in the original 240x240x155 grid, threshold 0.5 fixed in advance, hierarchy enforcement only; paired bootstrap — Swin vs U-Net gain not significant; fixed-text attention significantly worse.
- *App:* streamed, validated uploads; thread pool + GPU lock; results saved per prediction id; deterministic report with no clinical claims.

## 2. Key numbers

| What | Value |
|---|---|
| Dataset | MSD Task01_BrainTumour, 484 labelled patients, CC-BY-SA 4.0 |
| Download | 7,608,266,240 bytes, verified by S3 multipart ETag |
| Split (seed 42) | 339 train / 73 val / 72 test patients |
| Input | 12 x 192 x 192 (3 slices x 4 modalities) |
| Swin-UNet params | 7.013 M (encoder 5.130 M) |
| U-Net params | 8.117 M |
| +TSA (text / learned) | 8.938 M / 9.013 M |
| E3 test Dice (mean / WT / TC / ET) | 0.822 / 0.903 / 0.813 / 0.750 |
| E3 WT HD95 | 5.0 mm (U-Net 8.9 mm) |
| E3 full-validation mean Dice | 0.826 (best -> deployed) |
| E3 training | 40 epochs, about 124 min; best checkpoint epoch 32 |
| Peak GPU memory (batch 16) | about 1.1-1.2 GB |
| Deployed model file | 26.8 MB |
| Inference | about 1.7 s model time on GPU; about 11 s per volume on CPU (Docker) |
| Tests | 48 passing |

| Exp | Change | Test mean Dice | WT | TC | ET |
|---|---|---|---|---|---|
| E1 | U-Net, Dice+BCE | 0.813 | 0.897 | 0.797 | 0.745 |
| E2 | Swin-UNet, Dice+BCE | 0.815 | 0.902 | 0.797 | 0.746 |
| E3 | Swin-UNet, Dice+Focal | 0.822 | 0.903 | 0.813 | 0.750 |
| E4 | + TSA with fixed text | 0.807 | 0.898 | 0.778 | 0.747 |
| E5 | + TSA with learned tokens | 0.823 | 0.897 | 0.798 | 0.773 |

**Bootstrap (10,000 resamples, 72 patients):** E3-E1 +0.009 [-0.002, +0.019] n.s.; E3-E2 +0.007 [-0.002, +0.016] n.s.; E3-E5 -0.001 tie; **E3-E4 +0.015 [+0.005, +0.023] significant**; E5-E4 +0.015 significant; E2-E4 +0.007 [+0.002, +0.013] significant. **Text sensitivity (E4):** zero/shuffled/random tokens change <0.5% of WT voxels, Dice change at most 0.0002.

## 3. The pipeline in 10 steps

1. **Download and verify** the public dataset (size + S3 multipart ETag) — `scripts/verify_download.py`.
2. **Load** the 4D MSD file (channel order FLAIR, T1, T1ce, T2) or four separate files; reorder to T1, T1ce, T2, FLAIR — `src/data/preprocess.py`.
3. **Validate** shapes, affines, finiteness, non-constant volumes, label values.
4. **Map labels** MSD {1 edema, 2 non-enhancing, 3 enhancing} -> BraTS {2, 1, 4}; regions WT = {1,2,4}, TC = {1,4}, ET = {4} — `src/data/labels.py`.
5. **Normalise**: brain mask = any non-zero; z-score per modality inside the brain; clip to [-5, 5].
6. **Crop** 192x192 around the brain, keep brain slices, store offsets; cache as float16 (~21 GB) — `scripts/prepare_data.py`.
7. **Split** by patient, 70/15/15 seed 42 — `src/data/split.py`.
8. **Train** with 6000 slices per epoch (60% with tumour), Dice+Focal, early stopping — `src/training/trainer.py`.
9. **Evaluate** per patient in the original grid on validation and test; bootstrap; pick E3 on validation — `scripts/evaluate.py`, `scripts/paired_stats.py`.
10. **Export and serve**: `scripts/export_model.py` -> `deploy/model.pt`; FastAPI + React + Docker.

## 4. Architecture in 8 bullets

![Figure: high-level architecture](ARCHITECTURE_DIAGRAMS/d05_high_level_arch.mmd)

The browser talks only to a proxy (Vite in development, nginx in Docker), which forwards `/api/*` to FastAPI. FastAPI hands work to `InferenceService`, which uses the shared ML package `src/` and writes each result as files in its own folder. Weights are a read-only file.

- **Frontend** (React + TypeScript + Tailwind, Vite): upload panel, canvas slice viewer, Plotly 3D, report panels; all calls via `api.ts`.
- **Proxy**: Vite dev server (`/api` -> `localhost:8000`) or nginx (`/api/` -> `backend:8000`, 400 MB body, 600 s timeout). Same origin, so no CORS issue and canvas pixel access works.
- **API** (`backend/app/main.py`): routes, upload validation, error -> status mapping, async + `run_in_threadpool`.
- **Service** (`backend/app/service.py`): model loaded once at startup; `threading.Lock` around inference; writes `view.npy`, `pred.npy`, `gt.npy`, NIfTI, `report.json`, `result.json`; prunes to 50 results; renders PNG slices and cached meshes.
- **ML package** (`src/`): preprocessing, model, inference, metrics, report — the *same code* used for training and serving.
- **Storage**: files on disk (no database), one folder per 32-hex prediction id; Docker named volume `results`.
- **Configuration**: environment variables (`MODEL_CHECKPOINT`, `RESULTS_DIR`, `SAMPLES_DIR`, `DEVICE`, `MAX_UPLOAD_MB`, `CORS_ORIGINS`, `MAX_RESULTS`); no secrets.
- **Deployment**: Docker Compose, CPU backend image (non-root, health check, model mounted read-only) + nginx frontend.

## 5. Model cheat sheet

![Figure: Swin-UNet architecture](ARCHITECTURE_DIAGRAMS/d10_model_arch.mmd)

Two encoders run on the same 12-channel input: a small conv stem gives full- and half-resolution skips (fine detail), and the Swin encoder gives four deeper scales (context). The decoder upsamples step by step, concatenating the matching skip each time, and a 1x1 conv produces three logits per pixel.

| Item | Value |
|---|---|
| Patch embedding | 4x4 conv, 12 -> 48 channels, 192 -> 48x48 tokens |
| Stages | C = 48 / 96 / 192 / 384 at 48 / 24 / 12 / 6 px |
| Depths / heads | 2-2-2-2 / 3-6-12-24 |
| Window / shift | 6x6 / 3 (no shift at stage 4: one window covers 6x6) |
| Attention | `scaled_dot_product_attention` with relative position bias (+ shift mask) as additive mask |
| Block | pre-LayerNorm; x + DropPath(attn(LN x)); x + DropPath(MLP(LN x)); MLP ratio 4, GELU |
| Stochastic depth | 0 -> 0.1 linearly over 8 blocks |
| Patch merging | concat 2x2 neighbours (4C) -> LayerNorm -> Linear to 2C |
| Decoder block | ConvTranspose 2x up, concat skip, ConvBlock (2x conv3x3 + InstanceNorm + LeakyReLU + residual) |
| Output | 3 sigmoid channels (WT, TC, ET) |
| TSA (E4/E5 only) | cross-attention on f3 and f4 to 98 tokens x 768; gated residuals, gates init 0.1 (tanh) |
| Differences from Swin-T | C 48 not 96; depths 2-2-2-2 not 2-2-6-2; window 6 not 7; no pretraining |

## 6. Loss and metric formulas

| Name | Formula | Note |
|---|---|---|
| Soft Dice loss | 1 - (2 Σ p·g + 1) / (Σ p + Σ g + 1) | Sums over batch and pixels ("batch Dice"), per region, then averaged |
| Focal loss | mean of (1 - p_t)^γ · BCE, γ = 2 | p_t = exp(-BCE), computed from logits (stable) |
| E3 loss | 1·Dice + 1·Focal | E1/E2: 1·Dice + 1·BCE |
| Dice (metric) | 2TP / (2TP + FP + FN) | per patient, 3D |
| IoU | TP / (TP + FP + FN) | Dice = 2·IoU / (1 + IoU) |
| Precision / recall | TP/(TP+FP) / TP/(TP+FN) | recall = sensitivity |
| Specificity | TN / (TN + FP) | near 1 for every model (background dominates) |
| HD95 | 95th percentile of symmetric surface distances, mm | surfaces by 6-connected erosion |
| Empty masks | both empty: Dice 1, HD95 0; one empty: Dice 0, HD95 373.13 mm | BraTS convention; inflates ET mean HD95 |
| Macro vs micro | mean over patients vs pooled voxels | headline numbers are macro |

Post-processing: threshold 0.5 (fixed), then `regions_to_brats` (ET -> 4, TC -> 1, WT -> 2, inner wins) and back, which enforces ET ⊆ TC ⊆ WT.

## 7. API endpoints

| Method + path | Purpose | Typical errors |
|---|---|---|
| `GET /health` | Status, model loaded, error, CUDA | — |
| `GET /model/info` | Experiment, params, input, epoch, disclaimer | 503 model not loaded |
| `POST /predict` | 4 files or `image4d`; optional `label` + `label_convention` | 400, 413, 422, 503 |
| `GET /samples` | Bundled demo case names | — |
| `POST /predict/sample/{name}` | Run a bundled case | 404, 503 |
| `GET /results/{id}` | Stored result JSON | 404 |
| `GET /results/{id}/report[?format=md]` | Report JSON or Markdown | 404 |
| `GET /results/{id}/slice/{layer}/{axis}/{index}.png` | Modality (8-bit) or label PNG (pixel = 0/1/2/4) | 404, 416, 422 |
| `GET /results/{id}/mesh?source=pred\|gt` | Marching-cubes meshes (cached) | 404 |
| `GET /results/{id}/download/prediction_seg.nii.gz` | Segmentation NIfTI | 404 |

## 8. Top 15 decisions, one line each

| # | Decision | Trade-off |
|---|---|---|
| 1 | 2.5D (3 slices) instead of 3D | Fits 6 GB GPU and fast; loses long-range through-plane context |
| 2 | Hybrid Swin encoder + conv stem + U-Net decoder | Global context + fine detail; more complex than a plain U-Net |
| 3 | Swin written from scratch, reduced size, no pretraining | Understanding, size parity with U-Net; likely lower accuracy than pretrained |
| 4 | Sigmoid per region, not softmax | Matches overlapping regions; needs hierarchy enforcement afterwards |
| 5 | Dice + Focal loss | Handles imbalance; gain over Dice+BCE not significant |
| 6 | Batch Dice instead of per-slice Dice | Stable on slices without ET; less per-sample balancing |
| 7 | Tumour oversampling (60%) with 6000 slices/epoch | Faster learning on rare pixels; shifts training distribution |
| 8 | Patient-level split, saved and asserted | No leakage; fixed small test set |
| 9 | Evaluate in original grid from raw NIfTI | Honest numbers; slower evaluation |
| 10 | Model selection on validation (not test) | Clean test estimate; validation is small |
| 11 | Paired bootstrap for comparisons | Honest uncertainty; reveals most gains as not significant |
| 12 | Files on disk instead of a database | Zero setup; no querying, single machine |
| 13 | async + thread pool + GPU lock, 1 worker | Responsive API, safe GPU memory; serial throughput |
| 14 | Same preprocessing code for training and serving | No train/serve skew; ties API to the ML package |
| 15 | Deterministic, measurement-only report | Safe and testable; no rich clinical language |

Also worth remembering: float16 cache + seek+read + thread loader (RAM-safe on Windows); atomic `last.pt` write for resumable training; label PNGs colourised in the browser (toggle regions without new requests).

## 9. 20 most likely questions

1. **What does it do?** Segments WT/TC/ET from four MRI modalities and shows overlays, 3D meshes and a measurement report.
2. **Why Dice, not accuracy?** Tumour is about 1% of voxels; predicting nothing gives high accuracy and zero Dice.
3. **What is 2.5D?** A 2D model whose input is the slice plus its neighbours (12 channels).
4. **Why sigmoid?** Regions overlap (ET ⊆ TC ⊆ WT), so a voxel can be in several regions.
5. **What is a shifted window?** Every second block shifts by half a window so information crosses window borders; a mask blocks wrapped pixels.
6. **Why no shift at stage 4?** The 6x6 map is one window; shifting changes nothing.
7. **Why focal loss?** Down-weights easy background pixels so gradients focus on hard tumour boundaries.
8. **How did you avoid leakage?** Patient-level split, saved and asserted disjoint; per-scan normalisation.
9. **How did you choose the deployed model?** Best full-validation mean Dice (E3, 0.826), not test.
10. **Is Swin better than U-Net?** Numerically slightly, lower WT HD95, but not significant (CI includes 0).
11. **Did text attention help?** No — significantly worse; the model ignored the text (<0.5% voxels change).
12. **Why is ET HD95 high?** One-empty cases get 373 mm; median is about 2.4 mm.
13. **How does an upload flow?** Stream + checks -> load + validate (thread) -> preprocess -> 2.5D inference (lock) -> uncrop, threshold, nest -> metrics, report, files -> JSON.
14. **Why async with a thread pool?** Async for I/O; heavy compute in threads so the event loop is not blocked.
15. **Concurrent requests?** Uploads in parallel; inference serialised by a lock; unique uuid folders.
16. **Where is data stored?** Files per prediction id on disk (Docker volume); no database.
17. **How are invalid files handled?** Extension, size (413), gzip/NIfTI header (400), shape/affine/NaN/constant/brain checks (422).
18. **What do the tests cover?** 48 tests: data, Swin internals, losses, metrics, report safety, API integration with a tiny model.
19. **How would you scale it?** Queue + GPU workers, object storage, DB for metadata, auth, async job API.
20. **What would you do next?** Multiple seeds, 3D/pretrained model, TTA, calibration, paired reports (TextBraTS), CI + E2E tests.

## 10. Weaknesses and how to frame them

| Weakness | Framing |
|---|---|
| Single seed, 72 test patients | "That is why I report CIs and call most gains non-significant." |
| 2.5D, reduced Swin, no pretraining | "Deliberate for a 6 GB GPU; next step is 3D or pretrained." |
| MSD not official BraTS | "Openly licensed; not leaderboard-comparable, and I say so." |
| TSA negative result | "Proved with a matched control and a sensitivity test; needs per-patient text." |
| No auth, one worker, files on disk | "Fine for a local research demo; production needs auth, queue, object storage." |
| Uncalibrated probabilities | "Stated in the report; temperature scaling would fix it." |
| Broad `except Exception` -> 400 | "Would map storage errors to 5xx and log them." |
| No E2E tests or CI | "API integration tests exist; would add Playwright E2E and CI." |
| Needs skull-stripped, co-registered input | "Stated in UI/README; no automatic check yet." |

## 11. Never claim

- State of the art, or comparable to the BraTS leaderboard.
- Clinical use, diagnosis, or clinical validation.
- "Swin significantly outperforms U-Net" or "focal loss significantly improves".
- Vision-language learning, or that the model reads radiology reports.
- 3D modelling, ensembles, TTA or pretraining (none were used).
- Production deployment, real users, or scale.
- "Accuracy" as the headline metric.
- Any number you cannot point to in `artifacts/results/` or the logs.
