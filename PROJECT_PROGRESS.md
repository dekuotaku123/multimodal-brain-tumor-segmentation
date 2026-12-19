# Project Progress Log

## Phase 0 — Environment (2026-12-18, 22:47 IST)

**Compute actually available**
- **Google Colab / Drive: not used.** All training ran locally; nothing on Colab is claimed.
- **Local machine used instead:** Windows 11, Intel i5-13th gen, 16 GB RAM, **NVIDIA RTX 4050 Laptop GPU, 6 GB VRAM** (driver CUDA 13.5), 105 GB free on E:.
- Python 3.12 venv (`.venv`), **PyTorch 2.11.0+cu128**, CUDA available, bf16 supported. Node 24, Docker 29.10.
- `notebooks/brain_tumor_segmentation.ipynb` is the ready-to-run Colab version of the same pipeline. It creates `MyDrive/BrainTumorSegmentation/{datasets,checkpoints,...}` when you run it. It has **not** been executed on Colab.

## Phase 1 — Dataset research and acquisition

- Official BraTS 2020/2021/2023 need registration and data-access approval: **user-only step, not attempted** (details in `DATASET_RESEARCH.md`).
- **Selected: MSD Task01_BrainTumour** (BraTS 2016/17-derived, CC-BY-SA 4.0, public S3).
- Download started 22:47 at about 1 MB/s. To speed it up, the tail of the archive was fetched in 8 parallel HTTP range requests and stitched on. Integrity is verified by total byte count against S3 `Content-Length` and by successful extraction of all listed files.
- TextBraTS (paired reports) was found, but it is keyed to BraTS 2020 IDs, so it cannot be paired with MSD cases. No paired text is used; see the TSA notes.

## Phase 2 — Code (done, tested)

Files created:
- **src/data:** `labels.py`, `preprocess.py`, `split.py`, `dataset.py`
- **src/models:** `unet.py`, `swin.py` (from-scratch Swin), `swin_unet.py`, `blocks.py`
- **src/attention:** `text_spatial.py`, `text_prompts.py`
- **src/losses:** `dice_focal.py`
- **src/training:** `trainer.py`, `config.py`
- **src/evaluation:** `metrics.py`
- **src/inference:** `predictor.py`, `visualize.py`
- **src/reporting:** `report.py`
- **scripts:** `prepare_data.py`, `make_text_embeddings.py`, `train.py`, `evaluate.py`, `make_figures.py`, `benchmark_models.py`, `export_model.py`, `build_notebook.py`
- **backend:** `backend/app/{main,service,config}.py`, Dockerfile
- **frontend:** React + TypeScript + Tailwind (Vite); builds successfully
- **deployment:** `docker-compose.yml`, `.env.example`
- **tests:** 43 tests (data, models, attention, losses, metrics, report, API) — **43/43 pass**

Text embeddings were generated with frozen BiomedBERT: `artifacts/text/region_text_embeddings.pt`, 98 tokens × 768.

Errors fixed so far:
- numpy integer types not JSON-serialisable in the API response → custom encoder.
- Tailwind v4 rejects `@apply` of custom classes → switched to `@utility`.
- Plotly range typing in the frontend.
- Plotly bundle (4.6 MB) moved to a lazily loaded chunk.

## Next

Prepare the cache → E1 smoke run → full E1–E5 training → evaluation → figures → API/frontend end-to-end test with the trained model → Docker build test → README.

## Phase 3 — Data acquired and preprocessed (2026-12-19, ~00:00 IST)

- Archive assembled from one sequential stream, 6 middle range parts and 8 tail range parts. **Verified:** 7,608,266,240 bytes, matching S3 Content-Length, and the recomputed multipart ETag `dfd1b5a5…-907` **matches**.
- Extracted: 484 imagesTr, 484 labelsTr, 266 imagesTs. macOS `._*` entries excluded.
- `prepare_data.py`: **484/484 cases OK**, 0 errors, 0 tumour voxels lost to cropping, label-mapping assertions passed for all cases, 12 cases without ET. Cache is 21 GB.
- Split: 339 / 73 / 72 patients (seed 42).

## Phase 4 — Training (running)

- Queue `scripts/run_all.sh`: E1 → E3 → E4 → E5 → E2, sequential and resumable, on the RTX 4050.
- Speed: about 78 s per epoch (47 s training + 30 s validation), about 50 min per 40-epoch run.
- Training is about 70 slices/s on real data, compared with 125 slices/s in the synthetic benchmark. GPU sits at 99% utilisation.
- Fix: DataLoader workers were re-spawned every epoch on Windows (+7 s per epoch). Moved epoch resampling into a Sampler with persistent workers, and gave each worker its own numpy seed.

## Phase 5 — Integration tests with an interim E1 checkpoint (done)

- **Bug found and fixed:** raw thresholded regions are not nested, and the report showed TC = 117.6% of WT. The predictor now enforces ET ⊆ TC ⊆ WT by union. This is documented as the only post-processing, and a test was added (44/44 pass).
- **FastAPI, local (CPU):** checked health, model/info, samples, predict/sample, results, report (JSON and Markdown), slice PNGs, mesh, and NIfTI download.
- **Docker:** `docker compose build` succeeded for both images, and `docker compose up` ran.
  - Backend health is OK through nginx `/api`.
  - Real MSD 4D upload with label works through nginx: 200 response, about 19 s CPU inference, 516 MB RAM.
  - Frontend returns HTTP 200.
  - `artifacts/checkpoints/deploy/model.pt` is currently an **interim** E1 epoch-2 export, to be replaced by the final selected model.

## Training stopped at user request (2026-12-19, ~00:08 IST)

- The queue was stopped during E1 epoch 6. The last saved state is **E1 epoch 5 (index 4)**, validation mean Dice 0.8448 on 25 validation patients (WT 0.901 / TC 0.804 / ET 0.829). Saved in `artifacts/checkpoints/E1_unet_dicebce/{last,best}.pt`.
- E2–E5 were **not started**. No test-set evaluation has been run.
- To resume exactly where it stopped: `bash scripts/run_all.sh`. E1 continues from `last.pt`.

## Phase 6 — Training resumed (2026-12-19 10:05 IST); E1 complete

- **E1 U-Net (Dice+BCE):** early stopping ended it after 15 epochs. Best validation mean Dice 0.8481 (epoch 7, on 25 validation patients). Total training time about 25 min on the RTX 4050.
- **E1 held-out TEST** (72 patients, 3D, original grid):
  - WT Dice 0.8973, TC 0.7971, ET 0.7452, mean 0.8132.
  - HD95 means: WT 8.93, TC 5.80, ET 25.13 mm. ET median HD95 is 2.45 mm; the mean is inflated by one-empty cases scored at 373 mm.
- **E1 full VAL** (73 patients): mean Dice 0.8068.
- Bug fixed: `region_metrics` returned numpy int64, so the results JSON failed to save. Now cast to Python types, with a test added.
- Note: patience 8 combined with a 40-epoch cosine schedule stops runs while the learning rate is still high. The same rule applies to all experiments, so the comparison is fair, but every model may be under-trained relative to a full schedule.
- Running now: E3 → E4 → E5 → E2, with automatic evaluation as each finishes (`scripts/eval_when_done.sh`).

## Phase 7 — Memory incidents and speed-up (2026-12-19, 11:40–13:20 IST)

- **Two memory kills.** The OS stopped the background training queue twice because Windows ran critically low on memory. Each time, training resumed from `last.pt`, losing at most one epoch.
  - During the first kill (11:42), the queue moved on: E4 crashed at start with a numpy out-of-memory error (no checkpoint written), and E5 trained 5 epochs before being killed. **E5 resumes from those 5 epochs.**
- Closed other memory-heavy applications (Docker Desktop/WSL, a local LLM server) to free about 13 GB.
- **Speed-up** (same method):
  - Measured: CPU data loading plus augmentation took 11 ms per slice, about 66 s per epoch done serially in the main process.
  - E4, E5 and E2 now use `loader: threads` (8 background threads prefetch batches; about 700 slices/s measured) and **GPU augmentation** (`src/training/gpu_aug.py`).
  - The augmentation uses identical transforms and parameter ranges (flips p = 0.5 per axis; per-modality scale U(0.9, 1.1) and shift U(−0.1, 0.1) inside the brain, p = 0.5). Verified by `test_gpu_augment_properties`.
  - E1 and E3 used the CPU augmentation path. The augmentation distribution is the same, but the random streams differ.
- Validation now reads cached volumes memory-mapped instead of fully loading them.
- Tests: 47/47 pass.

## Phase 8 — COMPLETE (2026-12-19, ~16:55 IST)

**All five experiments trained and evaluated.** Test set: 72 held-out patients. Full numbers are in the README Results section and `artifacts/results/`.

| Exp | Epochs | Full val (73) mean Dice | Test mean Dice | Test WT / TC / ET |
|---|---|---|---|---|
| E1 U-Net Dice+BCE | 15 | 0.807 | 0.813 | 0.897 / 0.797 / 0.745 |
| E2 Swin-UNet Dice+BCE | 33 | 0.818 | 0.815 | 0.902 / 0.797 / 0.746 |
| E3 Swin-UNet Dice+Focal | 40 | **0.826** | 0.822 | 0.903 / 0.813 / 0.750 |
| E4 + TSA (text) | 20 | 0.808 | 0.807 | 0.898 / 0.778 / 0.747 |
| E5 + TSA (learned tokens) | 23 | 0.816 | 0.823 | 0.897 / 0.798 / 0.773 |

**Findings**
- Paired bootstrap: the only significant differences are that E4 (text) is worse than E2, E3 and E5. Swin vs U-Net and Dice-Focal vs Dice-BCE point the same way but are not significant.
- Text sensitivity: replacing the text tokens changes fewer than 0.5% of WT voxels, so the model ignores the constant text. **TSA is not validated as beneficial.**

**Deployment**
- Deployed model is **E3**, selected by full-validation Dice (not by test score). `artifacts/checkpoints/deploy/model.pt`, 26.8 MB, sha256 `98e9cf78…`.
- Docker re-test with E3 (ports 8001/8090, because your autoaudit project occupies 8080): health, model/info, sample prediction (about 11 s CPU), real NIfTI upload through nginx, slice, mesh, report and frontend **all returned 200**. Containers were stopped afterwards.

**Additional incidents**
- Memory-reaper kills at 15:35 and 16:12 (Docker Desktop and your other dev servers had restarted). E2 resumed from its checkpoint each time.
- Fixed: memmap working-set growth, by switching to seek+read.

**Not done / limitations**
- No Colab run; no browser-based visual check of the UI.
- Official BraTS not obtained.
- Single seed per experiment.
