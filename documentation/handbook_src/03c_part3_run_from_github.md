## 3.13 Optional: run everything with Docker

Docker runs the backend and frontend in two **containers** (Part 8 explains containers properly). This is how the project would be deployed on a server. You do **not** need Python or Node.js installed for this path, only Docker Desktop, because the images contain their own Python and Node.

The setup is defined in `docker-compose.yml`:
- the **backend** container is built from `backend/Dockerfile`: `python:3.12-slim`, CPU-only PyTorch, a non-root user, a health check on `/health`, uvicorn with one worker;
- the **frontend** container is built from `frontend/Dockerfile`: Node 22 builds the React app, then nginx serves the built files and forwards `/api/` to the backend container.

![Figure: Docker Compose deployment](ARCHITECTURE_DIAGRAMS/d14_docker.mmd)

**What the diagram shows:** your browser talks only to the frontend container (nginx) on the frontend port (8080 by default). nginx serves the web page and forwards any request starting with `/api/` to the backend container over Docker's internal network, where the backend is reachable under the name `backend` on port 8000. The model file and demo cases are **not copied into the image**: they are mounted from your disk read-only (`MODEL_DIR` → `/models`, `SAMPLES_HOST_DIR` → `/data/samples`). Predictions are written to a named Docker volume called `results`, which survives container restarts. The backend port is also published (8000 by default) so you can reach `/docs` directly.

All commands below run in the **project root** in PowerShell.

### Step 1 — create the `.env` file

```powershell
Copy-Item .env.example .env
```

**What it does:** copies the template to `.env`, which `docker-compose.yml` loads (`env_file: .env`) and also uses for the port and folder variables (`${BACKEND_PORT:-8000}` means "use BACKEND_PORT from `.env`, or 8000 if absent").

**Why it is required:** without `.env`, Compose refuses to start. Verified on the fresh clone:

```text
env file C:\...\multimodal-brain-tumor-segmentation\.env not found:
GetFileAttributesEx ...\.env: The system cannot find the file specified.
```

After copying, `docker compose config` (which prints the fully resolved configuration without starting anything) worked and showed, among other lines:

```text
      DEVICE: cpu
        source: ...\artifacts\checkpoints\deploy
        target: /models
        source: ...\artifacts\samples
        target: /data/samples
        published: "8000"
        published: "8080"
```

`docker compose config` is a safe way to check your `.env` before building.

### Step 2 — make sure the samples folder exists

```powershell
mkdir artifacts\samples
```

A fresh clone already contains `artifacts/samples/` with five demo cases. Compose bind-mounts it read-only into the backend container, so the bundled-sample dropdown works in Docker too. If the folder were missing, Docker would create an empty one and the dropdown would be hidden (Section 3.10.1).

### Step 3 — build and start

```powershell
docker compose up --build
```

**What it does:** builds both images (the first build downloads the base images and CPU PyTorch, so it takes several minutes), then starts both containers and streams their logs into the terminal. `--build` rebuilds images if the code changed.

**Success looks like:** backend log lines `Application startup complete.` and `Uvicorn running on http://0.0.0.0:8000`, and nginx start-up lines. Then:
- app: `http://localhost:8080`;
- API docs: `http://localhost:8000/docs`.

When this was tested during development (on ports 8090/8001, because 8080 was taken), health, sample prediction, a real NIfTI upload through nginx, slices, mesh and report all returned HTTP 200, with about 11 s of CPU inference per volume.

**Stop it:** `Ctrl+C` in that terminal, then

```powershell
docker compose down
```

which removes the containers. Add `-v` (`docker compose down -v`) to also delete the `results` volume with stored predictions.

**Common errors:**
- `Bind for 0.0.0.0:8080 failed: port is already allocated` → another program uses the port. Edit `.env` and set, for example, `FRONTEND_PORT=8090` and `BACKEND_PORT=8001`, then `docker compose up` again. (If you change the frontend port and call the API directly from another origin, also add it to `CORS_ORIGINS`; through nginx the browser never calls the backend directly, so CORS does not apply.)
- `/health` reports `degraded` with `FileNotFoundError ... /models/model.pt` → `MODEL_DIR` in `.env` points to a folder without `model.pt`. The default `./artifacts/checkpoints/deploy` is correct on a fresh clone.
- `error during connect` → Docker Desktop is not running.

> **Key idea:** The model weights are mounted, not baked into the image. The README states this explicitly: "model.pt is mounted read-only, never baked into the image". You can swap models by pointing `MODEL_DIR` at another folder, without rebuilding the image. Part 7 discusses this decision.

## 3.14 Optional: GPU

**Local (non-Docker) GPU run** `[[IMPLEMENTED]]`:
1. Check `nvidia-smi` works.
2. In the venv, install the CUDA build: `pip install torch --index-url https://download.pytorch.org/whl/cu128` (if a CPU build is already installed, first `pip uninstall torch`).
3. Check: `python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"` prints `True` and your GPU name.
4. Start the backend as usual. `DEVICE` defaults to automatic choice, so it picks the GPU; `/health` shows `"cuda_available":true` and the app header says "model on cuda". To force it: `$env:DEVICE = "cuda"` before starting uvicorn.

On the development laptop (RTX 4050), a warm GPU inference for one volume took about 1.7 s of model time.

**GPU in Docker** `[[PROPOSED]]`: the provided backend image is CPU-only. The README describes what you would change: base the image on an `nvidia/cuda` image, install the `cu128` PyTorch wheel, set `DEVICE=cuda`, and give the service GPU access in Compose (`gpus: all`, requires the NVIDIA Container Toolkit / WSL GPU support). This was not built or tested.

## 3.15 Optional: re-train the models (brief)

You do not need this to run or present the project. It is listed so you know the full pipeline exists and how it is invoked. Requirements: the dataset downloaded and verified (Section 3.10.1, steps 1-4), about 21 GB of free disk for the cache, and an NVIDIA GPU (training on CPU would take days).

Run in the project root, venv active:

```powershell
python scripts/prepare_data.py --raw data_raw/Task01_BrainTumour --cache data_cache --workers 6
python scripts/train.py configs/e3_swin_dicefocal.yaml
python scripts/evaluate.py artifacts/checkpoints/E3_swinunet_dicefocal/best.pt --split test
python scripts/export_model.py artifacts/checkpoints/E3_swinunet_dicefocal/best.pt
```

- `prepare_data.py` validates and preprocesses all 484 cases into `data_cache/` and writes `configs/split.json` (339/73/72 patients, seed 42).
- `train.py` trains one experiment and is **resumable**: if it stops, run the same command again and it continues from `last.pt`. `-o train.epochs=2` overrides a config value for a quick trial.
- `evaluate.py` computes per-patient 3D metrics in the original grid.
- `export_model.py` strips the checkpoint to weights + config and writes `artifacts/checkpoints/deploy/model.pt` and `model_card.json` (overwriting the deployed model, so keep a copy).

`scripts/run_all.sh` (train + evaluate all five experiments in sequence) is a **bash** script: run it from Git Bash (installed with Git), not PowerShell: `bash scripts/run_all.sh`. It uses `.venv/Scripts/python` by default.

## 3.16 Files that must never be uploaded to GitHub

Everything you `git add` and `git push` becomes public in this repository. The `.gitignore` file lists patterns Git must ignore. The project's `.gitignore`:

```text
.venv/
data_raw/
data_cache/
__pycache__/
*.pyc
frontend/node_modules/
frontend/dist/
artifacts/checkpoints/**/last.pt
artifacts/predictions/
.env
artifacts/samples/
scripts/demo/node_modules/
artifacts/checkpoints/E*/best.pt
scripts/demo/cards_data.json
*.mp4
```

Why each group is excluded:

| Pattern | What it is | Why it must not be uploaded |
|---|---|---|
| `.venv/`, `frontend/node_modules/`, `scripts/demo/node_modules/` | Installed libraries | Hundreds of MB, specific to one machine and OS, and fully reproducible from `requirements.txt` / `package-lock.json` |
| `data_raw/`, `data_cache/` | 7.6 GB dataset and ~21 GB cache | Far beyond GitHub's limits (100 MB per file); the data has its own licence and official download location; redistribution is not this repo's job |
| `artifacts/samples/` | Copies of patient MRI cases | Medical images. These are public, anonymised research data, but the rule of thumb for any medical data is: never push it to a code repository. Also large |
| `artifacts/predictions/` | Outputs of the running API | Generated at runtime; could contain whatever users uploaded |
| `last.pt`, `E*/best.pt` | Training checkpoints | Large binaries (last.pt includes optimizer state); only the deployed `model.pt` (26.8 MB) is kept |
| `.env` | Local configuration | Holds machine-specific settings; in other projects it holds secrets (next section) |
| `__pycache__/`, `*.pyc`, `frontend/dist/` | Compiled/built output | Regenerated automatically |
| `*.mp4` | Demo video | Large binary; hosted on Google Drive instead |

Separately from `.gitignore`, **never commit credentials**. On this laptop there is a Kaggle API token at `%USERPROFILE%\.kaggle\access_token` (outside the project folder, used to publish the model to Kaggle). It is a password-equivalent: anyone holding it can act as your Kaggle account. Keep it outside the repository, never paste it into code or documents, and revoke it in Kaggle → Settings → API if it ever leaks.

> **Watch out:** `.gitignore` only stops **untracked** files from being added. If a file was committed before being ignored, it stays tracked. And deleting a secret in a later commit does not remove it from history: once pushed, consider it leaked and revoke it.

Before pushing, always run `git status` and read the list of files to be committed.

## 3.17 What a `.env` file does

A `.env` file is a plain text file of `NAME=value` lines that tools load as environment variables, so configuration lives outside the code:

```text
DEVICE=cpu
MAX_UPLOAD_MB=200
BACKEND_PORT=8000
FRONTEND_PORT=8080
```

**Why the pattern exists:** the same code runs on your laptop, on a test server and in production, each with different settings (ports, paths, devices, and in most projects database passwords and API keys). Putting those settings in `.env` means you change a text file, not the code, and you never commit environment-specific or secret values.

**The convention in this repository:** `.env.example` is committed (a documented template with safe values); `.env` is ignored by Git (your local copy). You create it with `Copy-Item .env.example .env` and edit it.

**Who reads it here:** only Docker Compose. The backend's `config.py` reads real environment variables (`os.getenv`), not the file, so for local runs you set variables in PowerShell (`$env:NAME = "value"`) or rely on the defaults. Compose loads `.env` into the backend container's environment (`env_file: .env`) and also substitutes `${BACKEND_PORT}`-style values in `docker-compose.yml`.

## 3.18 Why API keys must be kept secret

An **API key** (or token) is a long random string that proves to a service "this request comes from account X". Services use it instead of a username and password for programs.

> **Analogy:** An API key is like a hotel key card. The door does not check who is holding it; whoever has the card gets in.

If a key leaks (for example, pushed to a public GitHub repository), anyone can use it: spend your cloud credit, read your data, or act under your name. Bots scan GitHub for leaked keys within minutes of a push.

**In this project:** the application itself needs **no keys at all**. It does not call any paid or authenticated service at runtime; the model runs locally. The only credential involved in the project's lifecycle is the Kaggle token used once to publish the model, stored outside the repository. If you later extend the project (for example, adding a database or a cloud storage bucket), put the credentials in `.env`, keep `.env` ignored, and commit only placeholder values in `.env.example`.

## 3.19 Troubleshooting: missing or wrong dependencies

The general method: **read the last line of the error**, identify which name is missing, check you are in the right environment, then reinstall.

| Symptom | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'torch'` (or numpy, fastapi, nibabel, ...) | venv not activated, or packages installed into another Python | Activate (`.\.venv\Scripts\Activate.ps1`); check `python -c "import sys; print(sys.executable)"` points into `.venv`; re-run the installs |
| `No module named 'backend'` or `'src'` | Command run from the wrong folder | `cd` to the project root (the folder with `src/` and `backend/`) |
| `UserWarning: Failed to initialize NumPy` when importing torch | torch installed but NumPy not yet | Run `pip install -r requirements.txt` |
| `torch.cuda.is_available()` is `False` on a GPU laptop | CPU build installed, or driver missing | `pip uninstall torch`, then install from `/whl/cu128`; check `nvidia-smi` works |
| `Could not find a version that satisfies the requirement torch` | Wrong Python version (not 3.12, or 32-bit) | Recreate the venv with `py -3.12 -m venv .venv` |
| `npm` not recognised | Node.js missing or terminal opened before install | Install Node LTS, open a new terminal |
| `'vite' is not recognized` when running `npm run dev` | `npm install` not run in `frontend/` | `cd frontend` then `npm install` |
| `tsc` type errors during `npm run build` | A TypeScript error in edited code | Read the file:line in the message; the dev server (`npm run dev`) is more lenient than the build |

To see what is installed: `pip list` (Python) or `npm ls --depth=0` (in `frontend/`). To start completely fresh, delete `.venv` (or `frontend/node_modules`) and reinstall.

## 3.20 Troubleshooting "database connection errors" (and their equivalent here)

There is no database, so there is no connection string, no database server to start, and no "could not connect to database" error. The equivalent problems in this project are about **files the backend needs**:

**1. The model file cannot be loaded.** At startup, `InferenceService.load()` wraps model loading in `try/except` and stores the error instead of crashing:

```python
def load(self):
    try:
        self.predictor = Predictor(self.s.model_checkpoint, self.s.device)
    except Exception as e:  # keep API up; /health reports the problem
        self.load_error = f"{type(e).__name__}: {e}"
```

Symptoms: `/health` returns `"status":"degraded","model_loaded":false` and a `model_error` such as `FileNotFoundError: ... model.pt`; the app header shows "Model not loaded: ..." with an amber dot and the buttons are disabled; `/model/info` and prediction endpoints return **HTTP 503** ("Model not loaded").

Fixes: check the file exists at `artifacts/checkpoints/deploy/model.pt` (26.8 MB; if it is ~130 bytes, the clone downloaded a Git LFS pointer or was corrupted, so re-clone); if you set `MODEL_CHECKPOINT`, check the path; if you set `DEVICE=cuda` on a machine without a CUDA build, unset it (`Remove-Item Env:DEVICE`).

**2. The results folder cannot be written.** Predictions are saved under `RESULTS_DIR`. If you point it at a read-only or non-existent drive, `mkdir` fails at startup or a prediction fails with a server error. Fix: use a writable folder (the default is inside the project).

**3. The samples folder is missing or empty** (for example, deleted to save space, or `SAMPLES_DIR` points elsewhere). Not an error: `/samples` returns `{"samples":[]}` and the dropdown is hidden. `POST /predict/sample/NAME` returns 404 "Unknown sample". Fix: Section 3.10.1, or upload files instead.

**4. An old prediction ID no longer works** (`404 Prediction not found`). Only the newest `MAX_RESULTS` (50) prediction folders are kept; older ones are deleted by `_prune()`. Re-run the prediction.

## 3.21 Troubleshooting port conflicts

A **port** is a numbered "door" on your computer through which a program receives network connections. Only one program can listen on a given port at a time. The project uses:

| Port | Used by | How to change |
|---|---|---|
| 8000 | Backend (uvicorn), local and Docker | `--port 8001` on the uvicorn command; `BACKEND_PORT` in `.env` for Docker |
| 5173 | Frontend dev server (Vite) | `npx vite --port 5174` (in `frontend/`) |
| 8080 | Frontend in Docker (nginx) | `FRONTEND_PORT` in `.env` |

**Symptoms:** uvicorn prints `[Errno 10048] error while attempting to bind on address ('127.0.0.1', 8000): only one usage of each socket address ... is normally permitted`; Vite silently picks the next free port (5174) unless `--strictPort` is given; Docker says `port is already allocated`.

**Find who uses the port:**

```powershell
netstat -ano | findstr :8000
```

The last column is the process ID (PID). Find the program with:

```powershell
Get-Process -Id 12345
```

(replace 12345 with the PID). Either close that program, or run the project on another port.

**If you move the backend to another port, tell the frontend dev server.** The Vite proxy defaults to `http://localhost:8000`. In the frontend terminal:

```powershell
$env:VITE_PROXY_TARGET = "http://localhost:8001"
npm run dev
```

This is exactly how the verification run worked (backend on 8011, Vite on 5181, `VITE_PROXY_TARGET=http://localhost:8011`).

## 3.22 Troubleshooting frontend/backend communication

The browser never talks to FastAPI directly in the normal setups. The chain is:

```text
Browser --/api/...--> Vite dev server (5173) or nginx (8080) --/...--> FastAPI (8000)
```

The proxy strips the `/api` prefix: `/api/health` becomes `/health`. Problems appear at one of these links.

**1. "Cannot reach the backend at /api. Is the FastAPI server running?"** This exact message comes from `frontend/src/api.ts` when `fetch` itself fails (no HTTP response at all):

```typescript
try {
  r = await fetch(`${API_BASE}${path}`, init)
} catch {
  throw new Error(`Cannot reach the backend at ${API_BASE}. Is the FastAPI server running?`)
}
```

Checks: is the uvicorn terminal still running? Does `http://localhost:8000/health` open? If the backend is on another port, set `VITE_PROXY_TARGET` and restart `npm run dev`. With the Vite proxy, a dead backend often shows up instead as an HTTP **502/500** error from the proxy, and the Vite terminal prints `http proxy error: /health ... ECONNREFUSED`.

**2. The header stays on "Connecting…" or shows a red dot.** The first `/api/health` call failed. Same checks as above.

**3. CORS errors in the browser console** (`blocked by CORS policy: No 'Access-Control-Allow-Origin' header`). **CORS** (Cross-Origin Resource Sharing) is a browser rule: a page loaded from one origin (scheme + host + port, e.g. `http://localhost:5173`) may only call a different origin (e.g. `http://localhost:8000`) if that server explicitly allows it. With the proxy setups, the page and the API share one origin, so CORS never comes into play; that is one reason the proxy exists. CORS errors appear only if you bypass the proxy, for example by building the frontend with `VITE_API_BASE=http://localhost:8000` so the browser calls the backend directly. Then add your page's origin to the backend's `CORS_ORIGINS` (comma-separated), e.g. `$env:CORS_ORIGINS = "http://localhost:5173,http://localhost:4173"`, and restart the backend. (The 2D viewer also reads canvas pixels from the slice images; the comment in `vite.config.ts` notes that same-origin serving keeps that working.)

**4. The request reaches the backend but fails.** The frontend shows the backend's `detail` message in the status box. What the status codes mean in this project:

| Code | Meaning here | Typical cause | Example message |
|---|---|---|---|
| 400 | Bad file content | Wrong extension, not gzip, not a NIfTI header, unreadable file | `t1: file must be .nii or .nii.gz (got 't1.png')`; `t1: not a valid NIfTI file` |
| 404 | Not found | Unknown prediction ID (or pruned), unknown sample name, missing mesh source | `Prediction not found`; `Unknown sample` |
| 413 | Too large | A file exceeds `MAX_UPLOAD_MB` (200 by default) | `t1: exceeds 200 MB upload limit` |
| 416 | Slice index out of range | Viewer asked for a slice beyond the volume | `index out of range 0..154` |
| 422 | Valid files, invalid request or data | Missing modality, both 4D and separate files, shapes/affines differ, NaN values, constant volume, labels outside the convention | `Provide all four modalities (missing: ['t1ce', 't2', 'flair']) or a single 'image4d' file` (verified); `Invalid input: t2: affine differs from other modalities (not co-registered)` |
| 503 | Service unavailable | Model not loaded | `Model not loaded: FileNotFoundError: ...` |

**5. Uploads time out through Docker.** nginx allows bodies up to 400 MB (`client_max_body_size 400m`) and waits up to 600 s (`proxy_read_timeout 600s`), which covers CPU inference comfortably. If you raise `MAX_UPLOAD_MB` beyond 400, raise nginx's limit too.

> **Interview tip:** When asked "how do you debug a frontend that cannot reach the backend?", walk the chain link by link: is the backend process alive (`/health` directly), is the proxy pointing at the right port (`VITE_PROXY_TARGET` / nginx `proxy_pass`), does the browser network tab show the request and its status code, and what does the `detail` field say. That shows systematic thinking, which matters more than any single fix.
