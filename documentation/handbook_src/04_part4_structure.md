# Part 4 — Understanding the Project Structure

A software project is a set of folders and files with a job each. Once you know which job lives where, you can answer most questions ("where is the threshold set?", "where do uploads get checked?") in a minute instead of an hour. This part is that map.

For every folder and the important files it answers six questions:
1. **What it contains.**
2. **Why it exists.**
3. **Its responsibility**, meaning the one job it owns.
4. **Who depends on it**, meaning which other files import or call it.
5. **What breaks if you remove it.**
6. **When you would edit it.**

> **Analogy:** Think of the repository as a hospital building. `src/` is the clinical department where the real medical work (the model, preprocessing, metrics) happens. `backend/` is reception: it accepts patients (uploads), checks their paperwork and sends them to the right department. `frontend/` is the waiting room and the screen where results are shown. `scripts/` are the maintenance and research staff who work at night (training, evaluation). `tests/` is the quality-control office. `artifacts/` is the records archive. `configs/` is the rule book.

## 4.1 The top level at a glance

After cloning, the project root (the top folder) contains:

```text
multimodal-brain-tumor-segmentation/
├── artifacts/        trained model, results, figures, logs (outputs)
├── backend/          FastAPI web server (HTTP API)
├── configs/          YAML experiment settings + the patient split
├── docs/             two technical write-ups
├── frontend/         React + TypeScript web app
├── notebooks/        Colab notebook (alternative training route)
├── scripts/          command-line programs: prepare, train, evaluate, export
├── src/              the core Python library (data, model, metrics, report)
├── tests/            48 automated pytest tests
├── .dockerignore  .env.example  .gitattributes  .gitignore
├── DATASET_RESEARCH.md  PROJECT_PROGRESS.md  README.md
├── docker-compose.yml
└── requirements.txt
```

Folders that appear only after you work locally (never in Git): `.venv/` (Python environment), `data_raw/` (downloaded dataset), `data_cache/` (preprocessed dataset), `artifacts/samples/` (demo cases), `artifacts/predictions/` (API outputs), `frontend/node_modules/`, `frontend/dist/`.

> **Key idea:** The project has one Python library (`src/`) used by **three consumers**: the training scripts, the web backend, and the tests. This is the single most important structural fact. The backend does not have its own copy of the preprocessing or model code; it imports the same functions training used. That guarantees the deployed app treats an MRI exactly the way the model saw MRIs during training. `[[IMPLEMENTED]]`

## 4.2 The low-level architecture diagram

![Figure: Low-level architecture: modules and their calls](ARCHITECTURE_DIAGRAMS/d06_low_level_arch.mmd)

**What the diagram shows**, read from top to bottom:

- **The `frontend/src` box** is the browser app. `App.tsx` holds the application state (health, model info, current result, report, selected tab) and renders four kinds of component:
  - `UploadPanel.tsx` for choosing files;
  - `SliceViewer.tsx`, which draws MRI slices on an HTML canvas and colours the label overlay with its `colorize()` function;
  - `Mesh3D.tsx`, which draws the 3D tumour surface with Plotly and is loaded lazily, only when its tab is opened;
  - `ResultPanels.tsx` with the statistics, report, modality preview and model-info panels.

  All four talk to the backend **only through `api.ts`**, a small wrapper around the browser's `fetch` function that also defines the TypeScript types of every response.
- **The `backend/app` box** is the server. `main.py` defines the routes (URLs), checks uploads and turns errors into HTTP status codes. It reads settings from `config.py` (environment variables) and delegates real work to `service.py` (`InferenceService`).
- **The `src` box** is the shared library:
  - `inference/predictor.py` runs the model: it calls `data/preprocess.py` to normalise and crop, `data/dataset.py`'s `context_stack` to build the 2.5D input (3 neighbouring slices x 4 modalities = 12 channels), and `data/labels.py` to convert between label formats.
  - It builds the network through `models/__init__.py` (`build_model`), which constructs either `swin_unet.py` (using `swin.py` for the transformer encoder, `blocks.py` for the convolution decoder blocks and optionally `attention/text_spatial.py`) or `unet.py`.
  - `evaluation/metrics.py`, `reporting/report.py` and `inference/visualize.py` (marching cubes for 3D meshes) are called by the service after prediction.
- **The arrows between boxes**: the only link from frontend to backend is HTTP (JSON and PNG images). The only link from backend into the library is `service.py`, which calls the predictor, metrics, report, visualisation and label helpers.

**How to use this diagram:** when something goes wrong, locate it in a box first. A wrong colour is a `frontend/src` problem. A 422 error message is a `backend/app/main.py` or `src/data/preprocess.py` problem. A wrong Dice is an `src/evaluation/metrics.py` problem. Then follow the arrows.

## 4.3 `src/` — the core library

**What it contains:** eight sub-packages (`attention`, `data`, `evaluation`, `inference`, `losses`, `models`, `reporting`, `training`), each a folder with an empty `__init__.py`. That empty file is what makes Python treat a folder as an importable **package**, so other code can write `from src.data.labels import REGIONS`.

**Why it exists:** to keep all scientific logic in one place, independent of how it is used (command line, web server, notebook, tests).

**Who depends on it:** `scripts/*.py`, `backend/app/*.py`, `tests/*.py`, and the Colab notebook.

**If removed:** everything breaks. Nothing else in the project can run.

**When to edit:** whenever you change *how* the science works: preprocessing, the network, a loss, a metric, the report wording.

### 4.3.1 `src/data/` — reading, checking and preparing MRI data

| File | What it does | Main contents | Used by |
|---|---|---|---|
| `labels.py` | Label conventions | `REGIONS = ("WT","TC","ET")`, `MSD_TO_BRATS`, `msd_to_brats`, `validate_brats_labels`, `brats_to_regions`, `regions_to_brats` | predictor, service, prepare_data, evaluate, tests |
| `preprocess.py` | Load, validate, normalise, crop, uncrop | `MODALITIES`, `CROP = 192`, `CLIP = 5.0`, `CaseMeta`, `ValidationError`, `load_msd_case`, `load_separate_modalities`, `validate_volumes`, `resample_if_needed`, `normalize`, `preprocess_case`, `uncrop` | backend main.py, predictor, prepare_data, tests |
| `dataset.py` | Feed slices to training | `context_stack`, `SliceDataset`, `TumorOversampler`, `ThreadedBatchLoader` | predictor (`context_stack`), trainer, tests |
| `split.py` | Patient-level train/val/test split | `patient_split(seed=42)`, `assert_disjoint`, `save_split`, `load_split` | prepare_data, train.py, tests |

**Responsibility of `labels.py`:** one source of truth for what the numbers in a label file mean. The dataset (MSD) stores 1 = edema, 2 = non-enhancing tumour, 3 = enhancing tumour. The project converts these to the BraTS convention (0, 1, 2, 4) with `MSD_TO_BRATS = {0: 0, 1: 2, 2: 1, 3: 4}`, then to three overlapping binary **regions**: WT (whole tumour), TC (tumour core) and ET (enhancing tumour). Part 2 explains this; diagram d16 shows it. **If removed:** the predictor cannot build the label map, the backend cannot read ground truth, and metrics have nothing to compare. **Edit when:** you support a dataset with a different label numbering.

**Responsibility of `preprocess.py`:** turn raw NIfTI files into exactly the array the model expects, and reject bad input with a clear `ValidationError`. It checks that all four modalities exist, have the same shape and the same **affine** (the matrix that places voxels in real-world millimetres, so a mismatch means the scans are not aligned), contain no NaN values and are not constant. It resamples to 1 mm if needed, z-score normalises each modality inside the brain, clips to ±5, crops a 192 x 192 window centred on the brain, and records everything needed to undo the crop (`CaseMeta`, `uncrop`). **If removed:** neither training data preparation nor the API can read an MRI. **Edit when:** you change normalisation, crop size or validation rules (and then you must retrain, because the model learned on the old preprocessing).

**Responsibility of `dataset.py`:** during training, read slices from the cache quickly and build 12-channel inputs. `context_stack(img, z, context)` stacks slice z with its neighbours (z-1 and z+1, repeating the edge slice at the boundaries); the predictor uses this same function at inference time. `TumorOversampler` and the `tumor_fraction: 0.6` setting make 60% of training slices contain tumour, so the model is not swamped by empty slices.

### 4.3.2 `src/models/` — the neural networks

| File | Contains | Role |
|---|---|---|
| `__init__.py` | `build_model(cfg)`, `load_text_embeddings`, `count_parameters`, `DEFAULT_TEXT_PATH` | Factory: reads `cfg["model"]["name"]` and returns the right network |
| `swin.py` | `DropPath`, `window_partition`, `WindowAttention`, `SwinBlock` (with shifted-window mask), `PatchMerging`, `PatchEmbed`, `SwinEncoder` | The Swin Transformer encoder (5.130 M parameters) |
| `swin_unet.py` | `SwinUNet` | Encoder + convolutional decoder with skip connections; optional text-spatial attention at the bottleneck |
| `blocks.py` | `ConvBlock`, `UpBlock` | Reusable conv blocks for the decoders |
| `unet.py` | `UNet2D` | The baseline U-Net (E1, 8.117 M parameters) |

**Why a factory (`build_model`)?** The trainer, the evaluator and the predictor never write `SwinUNet(...)` themselves. They pass the config dictionary and get a model back. That is why the deployed `model.pt` can be loaded without knowing in advance which architecture it holds: the checkpoint carries its own config, and `load_checkpoint_model` in `predictor.py` calls `build_model(ckpt["config"])`.

**Who depends on it:** trainer, predictor, evaluate.py, benchmark_models.py, tests. **If removed:** no model can be built or loaded. **Edit when:** changing the architecture. Small changes (depth, width, window) should go in a config file instead (Section 4.10).

> **Watch out:** `model.pt` stores weights by parameter name. If you rename a layer in `swin_unet.py`, the existing `model.pt` no longer loads (`Missing key(s) in state_dict`). Architecture code changes mean retraining.

### 4.3.3 `src/attention/` — the text-spatial attention experiment

- `text_prompts.py`: `REGION_PROMPTS` (three fixed English descriptions of WT, TC and ET) and `TEXT_ENCODER` (the BiomedBERT model name). These are used **only** by experiment E4.
- `text_spatial.py`: `TextSpatialAttention` (image features attend to text tokens, with a gate initialised at 0.1), `TextTokens` (fixed embeddings from file) and `LearnedTokens` (E5: tokens learned from scratch, no text).

**Who depends on it:** `swin_unet.py` (when `model.tsa` is set), `scripts/make_text_embeddings.py`, tests. **If removed:** E4/E5 configs fail to build. The deployed E3 model would still load, because E3 does not use TSA, but `swin_unet.py` imports this module, so in practice you cannot delete it without editing `swin_unet.py`. **Edit when:** researching the text-guidance idea further.

> **Key idea:** No language model runs in the app. The text was turned into fixed numbers once, offline, and saved in `artifacts/text/region_text_embeddings.pt`. Part 7 explains why E3, the model without text, was deployed.

### 4.3.4 `src/losses/dice_focal.py`

Contains `soft_dice_loss`, `focal_loss`, `DiceFocalLoss` (E3, E4, E5), `DiceBCELoss` (E1, E2) and `build_loss(cfg)`, a factory selected by `cfg["loss"]["name"]`. **Used by:** the trainer only (inference needs no loss). **If removed:** training fails; the app is unaffected. **Edit when:** adding a loss (Section 4.10).

### 4.3.5 `src/training/`

| File | Contents | Responsibility |
|---|---|---|
| `config.py` | `deep_merge`, `load_config(path, overrides)` | Read `configs/base.yaml`, merge the experiment YAML on top, apply `-o key=value` overrides |
| `trainer.py` | `seed_everything`, `lr_lambda` (warmup + cosine), `validate_cases`, `Trainer` | The training loop: bf16 autocast, gradient accumulation, clipping, per-epoch validation on 25 patients, early stopping, atomic `last.pt` / `best.pt` saving, resume |
| `gpu_aug.py` | `gpu_augment` | Random flips/intensity augmentation done on the GPU for speed |

**Used by:** `scripts/train.py` (and `scripts/evaluate.py` uses `load_config`-style configs from checkpoints). **If removed:** training is impossible; the app still runs. **Edit when:** changing the optimisation process itself (not hyperparameters, which live in `configs/`).

### 4.3.6 `src/evaluation/metrics.py`

Contains `confusion`, `hd95`, `region_metrics` (Dice, IoU, precision, recall, specificity, HD95 for one region), `case_metrics` (all three regions of one patient), `aggregate` (mean, std, median over patients plus global Dice) and `HD_MAX = 373.13` mm (the value used when exactly one of prediction/ground truth is empty). The module docstring documents every convention.

**Used by:** `service.py` (when you upload a label, the app scores itself), `trainer.py` (validation), `evaluate.py`, tests. **If removed:** no Dice anywhere, and the app crashes when a label is supplied. **Edit when:** adding or changing a metric.

### 4.3.7 `src/inference/`

- `predictor.py`: `predict_slices` (runs the model slice by slice in batches of 16, with bf16 on GPU and an optional `tta_flip` that the app does not use), `load_checkpoint_model`, and the `Predictor` class (`threshold=0.5`, `predict()` = preprocess → model → uncrop → threshold → hierarchy enforcement).
- `visualize.py`: `region_mesh` (marching cubes with `step=2`, coarsened until under `max_faces=60000`) and `overlay_figure` (matplotlib figures for `make_figures.py`).

**Used by:** `service.py`, `evaluate.py`, `make_figures.py`. **If removed:** the API cannot predict. **Edit when:** changing post-processing, threshold, batch size, or mesh detail.

### 4.3.8 `src/reporting/report.py`

Contains `DISCLAIMER`, `REGION_NAMES`, `region_stats` (volume in mL, bounding box, centroid, slice range, mean probability), `side_of_midline`, `build_report` and `report_markdown`. The report is **deterministic template code**: the same prediction always produces the same text. It deliberately never uses diagnostic words; `tests/test_metrics_report.py::test_report_grounded` fails if the report contains "glioma", "grade", "diagnos", "prognos", "treatment" or "symptom".

**Used by:** `service.py`. **If removed:** predictions cannot be saved, because `service.run` writes `report.json`. **Edit when:** changing report content or wording.

## 4.4 `backend/` — the web API

```text
backend/
├── Dockerfile          CPU image: python:3.12-slim, non-root user, health check
├── requirements.txt    slim dependency list for the Docker image
└── app/
    ├── __init__.py     (empty; makes app/ a package)
    ├── config.py       Settings from environment variables
    ├── main.py         FastAPI app: routes, upload validation, error mapping
    └── service.py      InferenceService: run model, save results, serve slices/meshes
```

**Why it exists:** to make the model usable over HTTP, by the React app or by any other program (`curl`, Python `requests`).

**`config.py`.** The `Settings` class reads seven environment variables with defaults: `MODEL_CHECKPOINT`, `RESULTS_DIR`, `SAMPLES_DIR`, `DEVICE`, `MAX_UPLOAD_MB` (200), `CORS_ORIGINS`, `MAX_RESULTS` (50). Its paths are computed from `ROOT = Path(__file__).resolve().parents[2]`, which means "two folders above this file", i.e. the project root. That is why the backend finds `model.pt` no matter which folder you start it from, as long as Python can import `backend`. **Edit when:** adding a new setting.

**`main.py`.** Creates the FastAPI `app`, loads the model once at start-up in `lifespan`, adds CORS middleware and defines the routes:

| Route | Purpose |
|---|---|
| `GET /health` | Is the server up, is the model loaded, is CUDA available |
| `GET /model/info` | Experiment, epoch, parameters, device, threshold (503 if not loaded) |
| `POST /predict` | Upload four modalities or one 4D file (+ optional label) |
| `GET /samples` | List demo cases in `SAMPLES_DIR` |
| `POST /predict/sample/{name}` | Run on a demo case |
| `GET /results/{id}` | The stored result JSON |
| `GET /results/{id}/report` | Report as JSON or `?format=md` |
| `GET /results/{id}/slice/{layer}/{axis}/{index}.png` | One slice as a PNG image |
| `GET /results/{id}/mesh` | 3D meshes (`?source=pred` or `gt`) |
| `GET /results/{id}/download/prediction_seg.nii.gz` | The segmentation as NIfTI |

`_save_upload` streams each upload to a temporary folder in 1 MB chunks, enforcing the size limit, checking the `.nii` / `.nii.gz` extension, the gzip "magic bytes" (`\x1f\x8b`) and that nibabel can read the header. Exceptions are mapped to status codes (400, 404, 413, 416, 422, 503; see Section 3.22).

**`service.py`.** `InferenceService` owns the `Predictor`, a lock (so only one prediction uses the model at a time; uvicorn runs one worker), and the results folder. `run()` predicts, computes metrics if a label was given, writes `view.npy`, `pred.npy`, optional `gt.npy`, `prediction_seg.nii.gz`, `report.json` and `result.json` into `RESULTS_DIR/<uuid4 hex>/`, then `_prune()` deletes the oldest folders beyond `MAX_RESULTS`. `valid_id` accepts only 32 lowercase hex characters, so a malicious ID like `../../etc` can never become a file path. `meshes()` builds meshes on first request and caches them as `mesh_pred.json` / `mesh_gt.json`.

**`backend/requirements.txt`** omits matplotlib, transformers and pytest (not needed to serve), and torch (installed separately in the Dockerfile from the CPU index). It keeps the image smaller.

**Who depends on `backend/`:** the frontend (over HTTP), `tests/test_api.py` (via FastAPI's `TestClient`), `docker-compose.yml`. **If removed:** the web app has nothing to talk to; training and evaluation still work. **Edit when:** adding an endpoint, changing validation, limits or storage.

## 4.5 `frontend/` — the web application

```text
frontend/
├── src/
│   ├── main.tsx            entry point: mounts <App/> into index.html
│   ├── App.tsx             page layout, global state, tabs
│   ├── api.ts              API_BASE, types, fetch wrapper, REGION_COLORS
│   ├── index.css           Tailwind import + a few custom styles
│   └── components/
│       ├── UploadPanel.tsx    file pickers, label convention, sample list
│       ├── SliceViewer.tsx    2D viewer (canvas, overlays, zoom/pan, 3 modes)
│       ├── Mesh3D.tsx         3D Plotly view (lazy-loaded)
│       └── ResultPanels.tsx   StatsPanel, ReportPanel, ModalityPreview,
│                              ModelInfoPanel
├── public/favicon.svg      the browser-tab icon
├── index.html              the single HTML page Vite injects the app into
├── package.json            npm scripts and dependency list
├── package-lock.json       exact versions of every installed package
├── vite.config.ts          React + Tailwind plugins, /api dev proxy
├── tsconfig.json           TypeScript project references
├── tsconfig.app.json       compiler settings for src/
├── tsconfig.node.json      compiler settings for vite.config.ts
├── .oxlintrc.json          linter rules (react, typescript, oxc plugins)
├── Dockerfile              node:22-alpine build stage -> nginx serve stage
├── nginx.conf              serve dist/, proxy /api/ to backend:8000
├── .dockerignore, .gitignore
└── README.md               the Vite template's default text (not project docs)
```

**Why it exists:** a non-programmer cannot use `curl`. The frontend turns the API into a clickable tool with a viewer.

**Key files:**
- **`api.ts`** is the **only** file that knows URLs. `API_BASE` is `import.meta.env.VITE_API_BASE ?? '/api'`. The `api` object has one function per endpoint, and the interfaces (`PredictionResult`, `Report`, `Meshes`, ...) mirror the backend's JSON. If the backend changes a field name, this is where TypeScript will tell you what broke. It also holds `REGION_COLORS` (WT yellow, TC red, ET sky blue).
- **`App.tsx`** checks `/health`, `/model/info` and `/samples` on load, holds the current `result` and `report`, and switches between the viewer, 3D and report tabs.
- **`SliceViewer.tsx`** loads slice PNGs and colours label pixels in the browser (`colorize`). The label PNG stores values 0/1/2/4 directly as grey levels; the browser maps them to regions and colours. Default view: FLAIR, axial, middle slice, predicted overlay at 50% opacity; GT-vs-prediction mode if a label was uploaded.
- **`Mesh3D.tsx`** is imported with React `lazy()`, so Plotly (the 4.6 MB chunk seen in the build output) downloads only when you open the 3D tab.

**Config files:** `package.json` defines the commands (`dev`, `build` = `tsc -b && vite build`, `lint` = `oxlint`, `preview`). `package-lock.json` pins exact versions so `npm ci` reproduces the same install; never edit it by hand. The three `tsconfig` files tell the TypeScript compiler how strict to be. `vite.config.ts` contains the dev proxy.

**Who depends on it:** users; `docker-compose.yml` (frontend service); `scripts/demo/record.mjs` (records the demo video by driving the app). **If removed:** the API still works through `/docs` and `curl`. **Edit when:** changing anything the user sees.

## 4.6 `configs/` — experiment settings

| File | Contents |
|---|---|
| `base.yaml` | Shared defaults: data (cache path, split file, `context: 1`, `crop: 192`), train (seed 42, 40 epochs, 6000 slices/epoch, tumour fraction 0.6, batch 16 x grad_accum 2, lr 3e-4, warmup 200, patience 8, 25 val cases, bf16), default loss |
| `e1_unet.yaml` ... `e5_swin_tsa_learned.yaml` | One file per experiment: `name`, `model` block, `loss` block, sometimes train overrides |
| `split.json` | The fixed patient lists: 339 train, 73 val, 72 test |

The E3 file in full:

```yaml
name: E3_swinunet_dicefocal
model: {name: swin_unet, embed_dim: 48, depths: [2, 2, 2, 2],
        heads: [3, 6, 12, 24], window: 6, drop_path: 0.1}
loss: {name: dice_focal, lambda_dice: 1.0, lambda_focal: 1.0, gamma: 2.0}
```

(wrapped here for width). `load_config` **deep-merges** it onto `base.yaml`: nested dictionaries are combined key by key, so E3 changes only the model and loss and inherits everything else.

**Why it exists:** experiments must differ only where intended. Keeping settings in YAML, not code, makes the five experiments directly comparable and every run reproducible. The resolved config is also saved next to each run (`artifacts/checkpoints/E*/config.json`) and inside `model.pt`.

**Who depends on it:** `train.py`, `prepare_data.py` (writes `split.json`), `evaluate.py`, `make_samples.py` (reads the test list), the backend Docker image (copies `configs/`). **If `split.json` is removed:** evaluation can no longer guarantee the same test patients; regenerating it with the same seed reproduces it. **Edit when:** creating a new experiment or changing hyperparameters.

> **Watch out:** never edit `split.json` by hand. Moving a patient from test into train would leak test data into training and invalidate every reported test number.

## 4.7 `scripts/` — command-line programs

Each script is a thin entry point: it parses arguments and calls `src/`. Most start with `ROOT = Path(__file__).resolve().parents[1]` and add it to `sys.path` so `import src...` works.

| Script | Responsibility | Typical use |
|---|---|---|
| `verify_download.py` | Check the dataset tar against its S3 multipart ETag | After downloading |
| `prepare_data.py` | Validate + preprocess 484 cases into `data_cache/`, write `split.json` | Once, before training |
| `train.py` | Train one experiment (resumable) | `python scripts/train.py configs/e3_swin_dicefocal.yaml` |
| `evaluate.py` | Per-patient 3D metrics on val/test; `_TextOverride` runs E4 text ablations | After training |
| `paired_stats.py` | 10,000-sample paired bootstrap between experiments | After evaluation |
| `make_figures.py` | Training curves, ablation bars, sample overlays into `artifacts/figures/` | For the README |
| `benchmark_models.py` | Parameters, memory, speed per architecture | Writes `model_benchmark.json` |
| `make_text_embeddings.py` | Run BiomedBERT once, save region embeddings | Only for E4 |
| `export_model.py` | Strip `best.pt` to weights + config, write `deploy/model.pt` + `model_card.json` (with sha256) | To deploy a model |
| `make_samples.py` | Copy N test cases to `artifacts/samples/` with attribution | For the demo dropdown |
| `build_notebook.py` | Generate `notebooks/brain_tumor_segmentation.ipynb` from cell sources | If the notebook changes |
| `run_all.sh` | Bash: train + evaluate all experiments in order | Full reproduction |
| `eval_when_done.sh` | Bash: wait for training, then evaluate | Unattended runs |
| `status.sh` | Bash: progress per experiment, GPU use, free RAM | Monitoring |
| `demo/` | Node scripts (`record.mjs`, `build_video.mjs`) that drive the web app in a browser and build the demo video | Re-recording the demo |

**Who depends on them:** you, and each other through files (evaluate reads checkpoints written by train). **If removed:** the deployed app still runs; you lose the ability to reproduce results. **Edit when:** changing workflow steps (new outputs, new flags).

## 4.8 `tests/` — automated checks

| File | Tests | What they protect |
|---|---|---|
| `conftest.py` | fixtures `phantom`, `phantom_files` | Builds small synthetic "phantom" volumes (ellipsoids, 96 x 96 x 40) so tests need no real data |
| `test_data.py` | 15 | Label mapping, region hierarchy, validation errors, resampling, preprocess/uncrop round trip, split disjointness |
| `test_models.py` | 17 (incl. 3 parametrised) | Shapes, window partitioning, shift mask, TSA behaviour, gradient flow, losses, augmentation, loaders |
| `test_metrics_report.py` | 7 | Dice/IoU on known values, HD95 shift, empty-mask rules, report never uses diagnostic words |
| `test_api.py` | 9 | Health, full predict flow, nested regions, upload limit, wrong extension, non-NIfTI content, missing/misaligned modality, unknown/malformed IDs |

The conftest comment makes the rule explicit: synthetic arrays "are never used as patient data, for training, or for any reported metric." **Who depends on them:** you, before every change. **If removed:** nothing breaks today, but future changes break silently. **Edit when:** you add behaviour (add a test) or deliberately change behaviour (update the test). Part 10 covers testing in depth.

## 4.9 `artifacts/`, `notebooks/`, `docs/` and the root files

### `artifacts/` — outputs, organised by type

| Subfolder | In Git? | Contents | Read by |
|---|---|---|---|
| `checkpoints/deploy/` | Yes | `model.pt` (E3, epoch 32, 26.8 MB), `model_card.json` | backend (default `MODEL_CHECKPOINT`) |
| `checkpoints/E1..E5/` | Partly | `config.json`, `train_log.jsonl`, `train_summary.json` in Git; `best.pt`, `last.pt` local only | make_figures, evaluate, export |
| `results/` | Yes | `comparison_val.md`, `comparison_test.md`, per-experiment metrics, `paired_bootstrap_test.*`, `model_benchmark.json` | README, paired_stats, you |
| `figures/` | Yes | PNG curves, ablations, sample overlays | README |
| `logs/` | Yes | Raw console logs of training/evaluation | Auditing |
| `text/region_text_embeddings.pt` | Yes | Fixed BiomedBERT embeddings | `build_model` for E4 |
| `samples/` | No | Demo cases (`<case>/image.nii.gz`, `label.nii.gz`) | backend `/samples` |
| `predictions/api/` | No | One folder per API prediction | backend |

**If `deploy/model.pt` is removed:** the backend starts but reports "degraded" (Section 3.20). **If `results/` or `figures/` are removed:** the app works, but the README's evidence disappears.

### `notebooks/brain_tumor_segmentation.ipynb`

A Google Colab route to run data preparation and training on a cloud GPU, saving to Google Drive. It is generated by `scripts/build_notebook.py`, so edit the script, not the notebook, and regenerate. Nothing depends on it.

### `docs/`

`ARCHITECTURE.md` (system design) and `PREPROCESSING_AND_EVALUATION.md` (exact preprocessing and metric conventions). Documentation only; edit when behaviour changes.

### Root files

| File | Responsibility | If removed |
|---|---|---|
| `README.md` | Front page on GitHub: results, setup, usage, links | Visitors cannot understand the project |
| `requirements.txt` | Python dependencies (minimum versions) for local use | `pip install -r` impossible |
| `docker-compose.yml` | Defines the two containers, mounts, volume, ports | No one-command deployment |
| `.env.example` | Documented template for `.env` (states "No secrets are required") | New users do not know the settings |
| `.gitignore` | What Git must never track (Section 3.16) | Risk of committing data, venvs, `.env` |
| `.gitattributes` | `* text=auto eol=lf`; `*.pt`, `*.png`, `*.nii.gz` binary | Line-ending churn on Windows; possible binary corruption |
| `.dockerignore` | Keeps `.venv`, `data_raw`, `data_cache`, `frontend`, `artifacts`, `notebooks`, `tests`, `.git` out of the backend build context | Docker would upload ~30 GB to build the image |
| `DATASET_RESEARCH.md` | Why MSD Task01 was chosen, licence, verification | Loss of provenance record |
| `PROJECT_PROGRESS.md` | Running log of the project's progress | Loss of history |

## 4.10 How to find your way in an unfamiliar codebase

A method that works for this project and for any other.

**Step 1 — Start from what the user does, and find the entry point.** Every action enters the code somewhere:
- a click in the app becomes a request in `frontend/src/api.ts`;
- that request lands on a route in `backend/app/main.py`;
- a training run starts in `scripts/train.py`.

Open the entry point first, not a random file.

**Step 2 — Follow the calls one level at a time.** Example: "what happens when I upload?"
1. `UploadPanel.tsx` calls `api.predict(form)`.
2. `api.ts` sends `POST /predict`.
3. `main.py`'s `predict()` runs `_save_upload`, then `load_separate_modalities` or `load_msd_case`, then `service.run(...)`.
4. `service.py`'s `run()` calls `self.predictor.predict(...)`, `case_metrics`, `build_report` and the `np.save` calls.
5. `predictor.py` calls `preprocess_case`, then `predict_slices`, `uncrop` and `regions_to_brats`.

Write the chain down; it becomes your mental map.

**Step 3 — Search, do not scroll.** In VS Code, press `Ctrl+Shift+F` to search all files, `F12` to go to a definition, and `Shift+F12` to find all references. In a terminal, use `git grep`, which searches only tracked files and so skips `.venv` and `node_modules`:

```powershell
git grep -n "threshold"
git grep -n "def build_model"
git grep -n "MAX_UPLOAD_MB"
```

Search for the **exact text the user sees**. To find where "Unknown sample" comes from, search that string: it leads straight to `main.py`.

**Step 4 — Read the tests as documentation.** A test states what the code must do, with a concrete example. `test_regions_to_brats_hierarchy` explains the region nesting more precisely than prose can. `test_upload_limit` shows exactly how the limit is triggered.

**Step 5 — Read configs and docstrings before code.** `configs/base.yaml` comments, the module docstring of `metrics.py`, and the header of each script (usage line) tell you intent before you read details.

**Step 6 — Run it and watch.** Start the backend, call an endpoint from `/docs`, and watch the uvicorn log. To check a hypothesis, add a temporary `print()` locally (never commit it), or use the VS Code debugger with a breakpoint.

> **Interview tip:** If asked "how would you get productive in a new codebase?", describe this method: entry points, follow calls, search by user-visible strings, tests as documentation, run it. Then show it with this project: "an upload enters at `POST /predict` in `main.py`, which calls `InferenceService.run`, which calls `Predictor.predict`..."

## 4.11 IF YOU WANT TO CHANGE SOMETHING, WHERE SHOULD YOU GO?

For each change: the files involved, what to do, and what else must follow. "Retrain" means the change affects what the model learned, so the existing `model.pt` is no longer valid for it.

**1. Change the probability threshold (default 0.5).**
- **Files:** `src/inference/predictor.py` (`Predictor.__init__(..., threshold=0.5)`), and `backend/app/service.py` (where `Predictor(...)` is created in `load()`, if you want to pass a value).
- **Then:** update the threshold note in the docstring of `src/evaluation/metrics.py`. `/model/info` reports the new value automatically. Re-evaluate on validation (never tune on test).

**2. Turn on test-time augmentation (flip averaging).**
- **Files:** `src/inference/predictor.py`. `predict_slices(..., tta_flip=False)` already supports it, but `Predictor.predict` does not pass it, so add `tta_flip=True` there.
- **Then:** inference roughly doubles in time. Re-run `scripts/evaluate.py` to measure the effect. `[[PROPOSED]]`

**3. Add a new API endpoint.**
- **Files:** `backend/app/main.py` (new `@app.get` / `@app.post` function), `backend/app/service.py` (the logic), `frontend/src/api.ts` (a typed function and interface), and the component that uses it.
- **Then:** add a test in `tests/test_api.py`.

**4. Change the overlay colours.**
- **Files:** `frontend/src/api.ts` (`REGION_COLORS`). `SliceViewer.tsx`, `Mesh3D.tsx` and `ResultPanels.tsx` all import it, so one edit updates the 2D overlay, 3D mesh and legend together.
- **Then:** no backend change needed.

**5. Raise the upload size limit.**
- **Files:** environment variable `MAX_UPLOAD_MB` (`backend/app/config.py` default 200; `.env` for Docker). Beyond 400 MB, also change `client_max_body_size` in `frontend/nginx.conf`.
- **Then:** rebuild the frontend image if nginx changed.

**6. Change ports.**
- **Files:** local backend: the `--port` flag. Vite: `--port` and `VITE_PROXY_TARGET`. Docker: `BACKEND_PORT` / `FRONTEND_PORT` in `.env`.
- **Then:** if you call the API cross-origin, update `CORS_ORIGINS`.

**7. Keep more (or fewer) stored predictions.**
- **Files:** `MAX_RESULTS` env var (`config.py`, `.env`); the logic is `_prune()` in `service.py`.

**8. Create a new experiment.**
- **Files:** a new `configs/e6_....yaml` with `name`, `model`, `loss` (everything else inherits from `base.yaml` via `deep_merge` in `src/training/config.py`).
- **Then:** run `python scripts/train.py configs/e6_....yaml`, then `scripts/evaluate.py`. Add the name to the `EXPS` lists in `scripts/make_figures.py` and `scripts/paired_stats.py` to include it in figures and statistics.

**9. Change model size (width, depth, heads, window, drop path).**
- **Files:** the `model:` block of a config YAML. Constraints come from `src/models/swin.py` / `swin_unet.py`: the 192 crop with patch size 4 gives 48 x 48 tokens, and the feature maps at 48, 24, 12 and 6 must be divisible by the window (6). Each `heads` entry must divide its stage width.
- **Then:** retrain. Run `tests/test_models.py`.

**10. Deploy a different trained model.**
- **Files:** run `scripts/export_model.py <path>/best.pt` (overwrites `artifacts/checkpoints/deploy/model.pt` and `model_card.json`). Or point `MODEL_CHECKPOINT` (local) / `MODEL_DIR` (Docker `.env`) at another file or folder, with no code change.
- **Then:** restart the backend and check `/model/info`.

**11. Add a new metric (for example the Jaccard distance or surface Dice).**
- **Files:** `src/evaluation/metrics.py` (`region_metrics`, and `aggregate` if averaged); `frontend/src/api.ts` (`RegionMetric` interface); `frontend/src/components/ResultPanels.tsx` (`StatsPanel` table); `scripts/make_figures.py` (`table`) if it should appear in comparison tables.
- **Then:** add a known-value test in `tests/test_metrics_report.py`. Keep it JSON-serialisable (`test_metrics_json_serialisable`).

**12. Change report wording or add a report field.**
- **Files:** `src/reporting/report.py` (`build_report`, `report_markdown`, `DISCLAIMER`, `REGION_NAMES`); `frontend/src/api.ts` (`Report` interface) and `ReportPanel` in `ResultPanels.tsx`.
- **Then:** `test_report_grounded` will fail if you introduce a banned word. That is intentional: the report must stay descriptive, not diagnostic.

**13. Change input validation (accept other files, stricter checks).**
- **Files:** upload-level checks (extension, gzip, NIfTI header, size) live in `_save_upload` in `backend/app/main.py`. Content checks (shape, affine, NaN, constant) live in `validate_volumes` and `load_separate_modalities` / `load_msd_case` in `src/data/preprocess.py`. Label checks live in `validate_brats_labels` in `src/data/labels.py`.
- **Then:** update the tests in `test_api.py` / `test_data.py`.

**14. Change preprocessing (normalisation, clip, crop size).**
- **Files:** `src/data/preprocess.py` (`CLIP`, `CROP`, `normalize`, `preprocess_case`) and `configs/base.yaml` (`data.crop`, which overrides the default and is stored in each checkpoint's config).
- **Then:** re-run `prepare_data.py` (the cache stores preprocessed data) and retrain every model. The crop must stay compatible with the window constraint in item 9.

**15. Run the Docker backend on a GPU.**
- **Files:** `backend/Dockerfile` (CUDA base image, `cu128` torch wheel, `DEVICE=cuda`); `docker-compose.yml` (`gpus: all` on the backend service); `.env` (`DEVICE=cuda`). `[[PROPOSED]]` (described in the README, not built).

**16. Add a new loss function.**
- **Files:** `src/losses/dice_focal.py` (new class, plus a branch in `build_loss`); a config with `loss: {name: your_loss, ...}`.
- **Then:** add a value test in `tests/test_models.py` like `test_dice_focal_values`.

**17. Change early stopping, epochs, learning rate or batch size.**
- **Files:** `configs/base.yaml` (`train.patience: 8`, `epochs: 40`, `lr`, `batch_size`, `grad_accum`) for all experiments, or the experiment YAML for one. For a one-off run, use `-o train.patience=12` on `train.py`.

**18. Change the viewer's default modality, axis or opacity.**
- **Files:** `frontend/src/components/SliceViewer.tsx`: `useState<Modality>('flair')`, `useState<Axis>('axial')`, `useState(0.5)` for opacity.

**19. Change 3D mesh detail (smoother or faster).**
- **Files:** `src/inference/visualize.py` (`region_mesh(step=2, max_faces=60000)`).
- **Then:** meshes are cached per prediction (`mesh_pred.json`), so delete old prediction folders or run a new prediction to see the change.

**20. Ship more or different demo cases.**
- **Files:** `scripts/make_samples.py --n 10` (copies the first N test-split cases), or put your own `<name>/image.nii.gz` (+ `label.nii.gz`) folders into `artifacts/samples/` (or `SAMPLES_DIR`). The backend lists any folder containing `image.nii.gz`. Bundled samples use the MSD label convention.

**21. Fix the flaky gradient test.**
- **Files:** `tests/test_models.py` (`test_gradient_flow`). The test builds the model with `drop_path: 0.1`. DropPath randomly skips whole residual branches during training, so with a batch of 2 the last block's parameters occasionally get no gradient. On a fresh install with torch 2.16 this happened when the whole test file ran (1 failed, 47 passed). Building the test model with `drop_path=0` would make it deterministic. `[[PROPOSED]]`

> **Key idea:** Notice the pattern in this list. Behaviour that users or deployers change (ports, limits, model file) is controlled by **environment variables**. Behaviour that researchers change (architecture, loss, hyperparameters) is controlled by **YAML configs**. Only genuinely new behaviour requires **code** changes. This separation is a deliberate design choice `[[INFERRED]]`, and recognising it is how you decide where to go.
