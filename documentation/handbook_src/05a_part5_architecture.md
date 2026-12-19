# Part 5 — Software Architecture Explained from Zero

This part teaches you how the pieces of the project fit together. We start with the small set of ideas you need (what a server is, what HTTP is, what a thread is, and so on), and only then look at the project's own architecture. Every idea is tied back to a real file in the repository.

## 5.1 Concepts you need first

You do not need a system-design course to understand this project. You need about ten ideas. Each one is explained in the order you need it.

### Program versus service

A **program** is a set of instructions that runs, does a job and finishes. `python scripts/train.py configs/e3_swin_dicefocal.yaml` is a program: it trains a model for up to 40 epochs, writes checkpoint files and exits.

A **service** is a program that does not finish on its own. It starts, then waits for requests, answers them, and keeps waiting. The FastAPI backend (`backend/app/main.py`, started with `uvicorn backend.app.main:app`) is a service: it loads the model once and then answers web requests until you stop it.

> **Analogy:** A program is a taxi ride: it goes from A to B and the trip ends. A service is a taxi rank: the drivers wait all day and take whoever arrives.

> **Why it matters:** This project has both kinds. The **research half** is a set of programs you run once (prepare data, train, evaluate). The **serving half** is a long-running service that answers users. Keeping this split in mind makes the whole architecture easier to follow.

### Client and server

A **server** is the program that owns a resource and answers requests about it. A **client** is the program that asks.

In this project the **server** is the FastAPI backend. It owns the trained model, the uploaded scans and the saved results. The **client** is the web page running in your browser (the React app). It never touches the model directly; it only asks the server.

> **Analogy:** A restaurant. You (the client) read the menu and order. The kitchen (the server) has the ingredients and the cook. You never walk into the kitchen; you send orders through the waiter.

### Frontend and backend

These two words describe *where code runs and what it is responsible for*.

- **Frontend**: the code that runs in the user's browser and draws what the user sees. Here it is everything in `frontend/src/` — React components such as `UploadPanel.tsx`, `SliceViewer.tsx`, `Mesh3D.tsx`.
- **Backend**: the code that runs on a server machine, holds the data and does the heavy work. Here it is `backend/app/` plus the machine-learning package `src/`.

The frontend in this project is deliberately "thin": it does not do any segmentation. It uploads files, shows images and draws a 3D mesh. All the maths (preprocessing, the neural network, metrics, the report) runs in the backend, in Python.

### HTTP: request and response

**HTTP** (HyperText Transfer Protocol) is the language browsers and servers use to talk. Every conversation is one **request** followed by one **response**.

A request has:
- a **method** — the kind of action. `GET` means "give me something". `POST` means "here is some data, do something with it".
- a **path** — what you are asking about, for example `/results/3a07.../report`.
- optional **body** — data sent along, such as uploaded files.

A response has:
- a **status code** — a three-digit number saying how it went. `200` means OK. `4xx` means "your request was wrong". `5xx` means "the server has a problem".
- a **body** — the answer, for example JSON text or PNG image bytes.

Example from this project. When the slice viewer needs to draw axial slice 93 of the FLAIR scan, the browser sends:

```text
GET /api/results/3a079212.../slice/flair/axial/93.png
```

and receives `200` with a PNG image in the body.

**JSON** (JavaScript Object Notation) is a text format for structured data, like `{"WT": 117.5, "TC": 73.4}`. Most responses in this project are JSON; slice images are PNG.

**API** (Application Programming Interface) means "the list of requests a program agrees to answer and what it returns". The backend's API is the list of routes in `backend/app/main.py` (`/health`, `/predict`, `/results/{id}/report`, and so on). FastAPI also publishes this list automatically at `http://localhost:8000/docs`.

### Reverse proxy

A **reverse proxy** is a server that sits in front of another server and forwards requests to it. The user only ever talks to the proxy.

This project uses one in both modes:
- **Development**: the Vite dev server (`frontend/vite.config.ts`) serves the React app on port 5173 and forwards any request starting with `/api` to the FastAPI backend on port 8000. It also removes the `/api` prefix (`rewrite: (p) => p.replace(/^\/api/, '')`).
- **Docker**: nginx (`frontend/nginx.conf`) serves the built React files and forwards `/api/` to `http://backend:8000/`.

> **Why it matters:** Because of the proxy, the browser thinks the web page and the API come from the **same origin** (same host and port). That avoids cross-origin restrictions. It also lets `SliceViewer.tsx` read pixel values from the PNG images it downloads, which browsers block for images from a different origin unless extra headers are set. The code comment in `vite.config.ts` says exactly this: "same-origin, so canvas pixel access works".

### Process versus thread

A **process** is a running program with its own memory. When you start uvicorn, the operating system creates one process for it.

A **thread** is a separate line of execution *inside* a process. Threads share the process's memory, so they can all use the same loaded model without copying it.

Where this matters in the project:
- The backend runs **one uvicorn process with one worker** (`--workers 1` in `backend/Dockerfile`). So the model is loaded into memory exactly once.
- Inside that process, slow work (reading NIfTI files, running the model) is sent to a **thread pool** with `run_in_threadpool(...)` in `backend/app/main.py`. A thread pool is a small team of pre-created threads that take jobs from a queue.
- A `threading.Lock` in `backend/app/service.py` makes sure only **one** prediction uses the model at a time.
- During training, `ThreadedBatchLoader` in `src/data/dataset.py` uses threads (not processes) to read training slices in the background.

> **Analogy:** A process is a restaurant building. Threads are the cooks in that building. They share the same kitchen and fridge (memory). A lock is the single expensive oven: only one cook can use it at a time, the others wait.

### The file system as storage

A **database** is a program specialised in storing and querying data (PostgreSQL, MySQL, SQLite, MongoDB). **This project does not use a database.** It stores everything as ordinary **files in folders**:
- training data cache: `data_cache/<case_id>/image.npy`, `seg.npy`, `meta.json`, plus `index.json`;
- model weights: `artifacts/checkpoints/deploy/model.pt`;
- each prediction: one folder `results/<prediction_id>/` containing `result.json`, `report.json`, `view.npy`, `pred.npy`, optionally `gt.npy`, `prediction_seg.nii.gz`, and cached `mesh_pred.json` / `mesh_gt.json`.

Why this is enough here is explained in section 5.8.

### Stateless versus stateful

A component is **stateless** if it does not remember anything between requests: every request carries everything needed. It is **stateful** if it keeps information between requests.

In this project:
- The **frontend** keeps state in memory (the current result, the selected tab, the slice index, zoom and pan) using React `useState`. It also writes the prediction id into the URL (`window.location.hash = result.prediction_id` in `App.tsx`), so reloading the page can restore the result.
- The **backend's request handling** is almost stateless: to answer `GET /results/{id}/report`, it simply reads `report.json` from disk. It does not keep a per-user session.
- The backend does hold two pieces of **in-memory state**: the loaded model (`service.predictor`) and the lock. Everything else lives on disk.

> **Key idea:** Because results live on disk and are looked up by id, any request can be answered without remembering who asked before. That is what makes the API simple, and it is also why the results survive a page reload.

### Model weights

A neural network is a large mathematical function with millions of adjustable numbers called **parameters** or **weights**. Training finds good values for them. The deployed Swin-UNet has 7,012,717 of them (7.013 M).

These numbers are saved in a **checkpoint file**. The deployment checkpoint is `artifacts/checkpoints/deploy/model.pt` (26.8 MB, experiment E3, epoch 32). It contains:
- `model`: the state dict (a dictionary from layer names to weight tensors);
- `config`: the experiment configuration needed to rebuild the network shape;
- `epoch` and `best_metric`.

It was created by `scripts/export_model.py`, which strips the optimizer state out of `best.pt` and writes a `model_card.json` with its SHA-256 hash.

### Inference

**Training** adjusts the weights. **Inference** uses fixed weights to make a prediction on new data. The backend only ever does inference. It never changes the weights.

In this project, inference on one patient means: preprocess the four scans, run the network on every axial slice, combine the slice outputs into a 3D volume, threshold them and build a label map. This is all done by `Predictor.predict` in `src/inference/predictor.py`.

> **Watch out:** "AI" in this project means exactly this inference step with one trained PyTorch network. There is no chatbot, no language model at run time and no prompts. The report text is produced by ordinary Python template code (`src/reporting/report.py`).

## 5.2 What is software architecture?

**Software architecture** is the answer to four questions about a system:
1. What are the big **pieces** (components)?
2. What is each piece **responsible** for?
3. How do the pieces **talk** to each other?
4. Where does the **data live**, and how does it move?

It is the "floor plan" of the software. It is not about individual lines of code; it is about boundaries between parts and the rules for crossing them.

> **Analogy:** The architecture of a hospital decides where radiology is, where the wards are, which corridors connect them and where records are filed. It does not decide how a nurse writes on a chart. In software, architecture decides "the browser never runs the model; it asks the API", not how a for-loop is written.

Good architecture makes three things easy: **understanding** the system, **changing** one part without breaking others, and **finding** where a bug comes from.

## 5.3 Why this project needs its current architecture

Start from the problem. A user has four MRI volumes (T1, T1ce, T2, FLAIR), each roughly 240 x 240 x 155 voxels, saved as NIfTI files. They want to see where the tumour is, in 2D and 3D, with measurements.

Four constraints shape the architecture:

1. **The model needs Python and PyTorch, and ideally a GPU.** A browser cannot run a 7-million-parameter PyTorch model on 155 slices comfortably, and the preprocessing code (`src/data/preprocess.py`) is Python. So the heavy work must live on a server. That gives the **client-server split**.

2. **The research code must be reused exactly.** The network was trained on data preprocessed by `preprocess_case`. If serving used a different preprocessing, predictions would silently get worse. So the backend imports the same `src/` package that training used, instead of re-implementing anything. That gives the **shared ML package** design: `src/` is used by `scripts/` (offline) and by `backend/` (online).

3. **The outputs are large and are viewed piece by piece.** A full prediction is a 240 x 240 x 155 label volume plus four modality volumes. Sending all of that to the browser at once would be slow. Instead, the backend saves the volumes once, and the browser asks for only the slice it is showing (`/slice/{layer}/{axis}/{index}.png`) or for a compact mesh (`/mesh`). That gives the **"compute once, serve views on demand"** design.

4. **It is a single-user research prototype on modest hardware.** It was built and tested on a laptop (RTX 4050, 6 GB). There is no need for user accounts or a database cluster. So the architecture is deliberately small: one backend process, files on disk, an optional Docker setup.

[[INFERRED]] The design intent, visible in the code comments and the README, is "the smallest architecture that is still a real, deployable service": validated inputs, proper HTTP errors, persistent results, Docker, tests — but no infrastructure the project does not need.

### The two halves of the system

It helps to see the project as two systems that share one library.

| | Offline research pipeline | Online serving app |
|---|---|---|
| Purpose | Produce and evaluate a trained model | Let a user segment a scan and explore it |
| Entry points | `scripts/prepare_data.py`, `train.py`, `evaluate.py`, `paired_stats.py`, `export_model.py` | `backend/app/main.py` (FastAPI), `frontend/` (React) |
| Runs | Once, for hours | Continuously, answers requests in seconds |
| Data | 484 patients, 21 GB float16 cache | One uploaded patient at a time |
| Output | Checkpoints, metrics JSON, figures | JSON, PNG slices, mesh JSON, NIfTI download |
| Shared code | `src/` (preprocess, labels, models, metrics, report) | same `src/` |

The bridge between the two halves is a single file: `artifacts/checkpoints/deploy/model.pt`.

![Figure: the offline machine-learning pipeline, from download to deployed model](ARCHITECTURE_DIAGRAMS/d09_ml_pipeline.mmd)

This diagram is the **offline half**. Read it from top to bottom:
- The public dataset is downloaded and checked with `verify_download.py`, which recomputes the S3 multipart ETag so you know the 7.6 GB file is not corrupted.
- `prepare_data.py` validates each patient, converts labels, preprocesses the scans and writes a float16 cache (about 21 GB) plus `index.json`. It also writes the patient split (339 train / 73 validation / 72 test).
- Separately, `make_text_embeddings.py` runs the frozen BiomedBERT language model once to create text embeddings. These are used only by experiment E4 (and their shape by E5).
- `train.py` trains each experiment E1–E5 and writes `best.pt`, `last.pt` and a log.
- `evaluate.py` measures each model on the full validation and test splits in the original image grid. `paired_stats.py` runs the bootstrap significance test. `make_figures.py` draws plots.
- The model is **chosen on the validation split** (E3 had the best full-validation mean Dice, 0.826), then `export_model.py` writes the deployable `model.pt`. That file feeds the online half.

## 5.4 The major components

![Figure: high-level architecture of the serving system](ARCHITECTURE_DIAGRAMS/d05_high_level_arch.mmd)

This diagram shows the **online half** from far away. On the left is the user's machine, running only a web browser. On the right is the server (your laptop in development, or a Docker host). Arrows show who calls whom:
- The browser sends every request to the static web server / reverse proxy (Vite in development, nginx in Docker).
- The proxy forwards `/api/*` requests to the FastAPI application, removing the `/api` prefix.
- FastAPI hands the work to the `InferenceService`, which uses the ML package `src/`.
- `src/` reads the model weights file. The service reads and writes result folders, and reads optional sample cases.
The cylinders are storage. Notice that all three are plain files and folders, not a database.

The major components are:

1. **Web browser + React app** (`frontend/src/`) — the user interface.
2. **Static server / reverse proxy** — Vite dev server (`frontend/vite.config.ts`) or nginx (`frontend/nginx.conf`).
3. **FastAPI application** (`backend/app/main.py`) — the HTTP API: routes, upload checks, error translation.
4. **Settings** (`backend/app/config.py`) — reads configuration from environment variables.
5. **InferenceService** (`backend/app/service.py`) — the application logic: holds the model, runs predictions, saves and serves results.
6. **ML package** (`src/`) — preprocessing, the neural network, post-processing, metrics, report, meshes.
7. **Model weights file** (`model.pt`).
8. **Result store** — one folder per prediction under `RESULTS_DIR`.
9. **Sample store** (optional) — `SAMPLES_DIR` with demo patients.
10. **Docker Compose** (`docker-compose.yml`, two Dockerfiles) — packages and runs components 2–9.

## 5.5 Responsibility of each component

A good rule in architecture is **one clear responsibility per component**. Here is what each one owns, and just as important, what it does *not* do.

### React frontend (`frontend/src/`)

Owns: what the user sees and clicks.
- `App.tsx`: page layout, health check on load, the current result, tabs (2D viewer / 3D tumour / Report & stats), restoring a result from the URL hash.
- `UploadPanel.tsx`: choosing a bundled sample or uploading 4 files / one 4D file plus an optional label; shows busy and error status.
- `SliceViewer.tsx`: draws slices on a `<canvas>`, colours the label overlay, handles modality, plane, opacity, region toggles, zoom and pan.
- `Mesh3D.tsx`: draws 3D tumour surfaces with Plotly (loaded lazily, only when the 3D tab opens).
- `ResultPanels.tsx`: volume statistics, metrics against ground truth, the report text, modality preview, model info.
- `api.ts`: the single place that talks HTTP, plus TypeScript types for every response.

Does **not**: run the model, compute metrics, or read NIfTI files.

### Proxy (Vite / nginx)

Owns: delivering the frontend files and forwarding `/api` traffic. nginx also sets `client_max_body_size 400m` (so large uploads are allowed through) and `proxy_read_timeout 600s` (so a slow CPU inference does not time out).

Does **not**: contain any business logic.

### FastAPI app (`backend/app/main.py`)

Owns: the HTTP contract.
- defines the routes and their parameter types (for example `layer: Literal["t1","t1ce","t2","flair","pred","gt"]`, so an unknown layer is rejected automatically with 422);
- checks uploads in `_save_upload` (extension, 200 MB limit, gzip magic bytes, NIfTI header size 348 or 540);
- decides which loader to use (4 files vs one 4D file);
- moves slow work off the event loop with `run_in_threadpool`;
- translates Python exceptions into HTTP status codes;
- loads the model once at startup through the `lifespan` hook;
- cleans up the temporary upload folder in a `finally` block.

Does **not**: know how the network works or where results are stored.

### Settings (`backend/app/config.py`)

Owns: configuration. Each value comes from an environment variable with a sensible default: `MODEL_CHECKPOINT`, `RESULTS_DIR`, `SAMPLES_DIR`, `DEVICE`, `MAX_UPLOAD_MB` (200), `CORS_ORIGINS`, `MAX_RESULTS` (50). Changing deployment behaviour never needs a code change.

### InferenceService (`backend/app/service.py`)

Owns: the application workflow around one prediction.
- `load()`: builds the `Predictor`; on failure stores `load_error` instead of crashing.
- `run()`: converts and validates the optional label, generates a `uuid4` prediction id, runs the model under the lock, computes metrics, creates display volumes, saves all files, builds the report, prunes old results.
- retrieval: `result()`, `report()`, `slice_png()`, `meshes()` (with a disk cache), `samples()`, and `result_dir()` which validates the id.

Does **not**: know about HTTP. It raises Python exceptions (`RuntimeError`, `ValueError`, `IndexError`) and returns plain Python data; `main.py` turns those into HTTP.

> **Key idea:** This split between `main.py` (HTTP layer) and `service.py` (application layer) is a classic **layered architecture**. You could put the same service behind a command-line tool without changing it.

### ML package (`src/`)

Owns: all the science.
- `src/data/preprocess.py`: loading, validation, resampling, normalisation, cropping, `uncrop`.
- `src/data/labels.py`: label conventions and the nested WT/TC/ET regions.
- `src/models/`: U-Net, Swin encoder, Swin-UNet, `build_model`.
- `src/attention/`: Text-Spatial Attention (used by experiments E4/E5, not by the deployed E3).
- `src/inference/predictor.py`: whole-volume inference.
- `src/evaluation/metrics.py`: Dice, IoU, precision, recall, specificity, HD95.
- `src/reporting/report.py`: the measured-findings report.
- `src/inference/visualize.py`: marching-cubes meshes.

Does **not**: know it is being called from a web server.

### Storage

- `model.pt`: read-only weights. In Docker it is mounted read-only (`:ro`).
- `RESULTS_DIR/<id>/`: written once by `run()`, then only read (plus lazily added mesh caches).
- `SAMPLES_DIR/<name>/image.nii.gz` (+ `label.nii.gz`): read-only demo inputs.

![Figure: low-level architecture — which module calls which](ARCHITECTURE_DIAGRAMS/d06_low_level_arch.mmd)

This diagram zooms in to file level. It has three boxes:
- **frontend/src**: `App.tsx` is the parent. It contains the upload panel, the slice viewer, the 3D viewer and the result panels. Every one of them talks to the server only through `api.ts`.
- **backend/app**: `main.py` uses `config.py` for settings and delegates the work to `service.py`.
- **src**: the service calls `predictor.py`, `metrics.py`, `report.py`, `visualize.py` and `labels.py`. The predictor in turn uses preprocessing, labels, `context_stack` from the dataset module, and `build_model`, which builds the Swin-UNet (made of the Swin encoder, conv blocks and optionally TSA) or the U-Net.
The only arrow that crosses from the browser to the server is the "HTTP JSON / PNG" arrow from `api.ts` to `main.py`. That single, narrow connection is what makes the frontend and backend independent.
