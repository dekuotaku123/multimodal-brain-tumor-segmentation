## 3.4 Create the Python environment

All commands in this section run in a VS Code terminal **in the project root**.

### Step 1 — create the virtual environment

```powershell
py -3.12 -m venv .venv
```

**What it does:** runs Python 3.12's built-in `venv` module (`-m venv` means "run the module called venv") and creates a folder `.venv` holding a private copy of the Python interpreter and an empty library folder.

**Success looks like:** no output at all, then a new prompt. A `.venv` folder appears in the Explorer (it may be greyed out because it is git-ignored).

**Common error:** `No suitable Python runtime found` → Python 3.12 is not installed (Section 3.2).

### Step 2 — activate it

```powershell
.\.venv\Scripts\Activate.ps1
```

**What it does:** runs a small script that changes the current terminal so that `python` and `pip` now mean the venv's copies, not the system ones.

**Success looks like:** the prompt gains a `(.venv)` prefix:

```text
(.venv) PS C:\dev\multimodal-brain-tumor-segmentation>
```

Activation lasts only for that terminal window. **Every new terminal must be activated again** before running Python commands (VS Code often does this automatically once you select the interpreter, see Step 3).

**The most common error on a new Windows laptop:**

```text
.\.venv\Scripts\Activate.ps1 : File ...\Activate.ps1 cannot be loaded because running
scripts is disabled on this system.
```

**Why:** PowerShell's *execution policy* blocks all script files by default on Windows client machines, as a safety measure.

**Fix (run once, no administrator needed):**

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Answer `Y` if asked. **What it does:** allows scripts that were created on your own machine (like `Activate.ps1`, which `venv` just wrote) to run for your user account, while still requiring a signature for scripts downloaded from the internet. Then run the activation command again. This also fixes the identical error for `npm.ps1`.

> **Tip:** if you cannot change the policy (for example on a locked-down company laptop), you can skip activation entirely and call the venv's Python directly: `.\.venv\Scripts\python.exe -m pip ...`, `.\.venv\Scripts\python.exe -m pytest ...`. Everything still works; it is just more typing.

### Step 3 — tell VS Code to use this environment

Press `Ctrl+Shift+P`, type **"Python: Select Interpreter"**, and pick the entry that shows `.venv` (path ending in `.venv\Scripts\python.exe`). VS Code will then auto-activate the venv in new terminals and use it for running and testing.

### Step 4 — upgrade pip

```powershell
python -m pip install --upgrade pip
```

**What it does:** pip is Python's package installer. Newer pip versions resolve dependencies better and understand newer package formats.

**Success looks like (real output):**

```text
Successfully installed pip-26.3.1
```

## 3.5 Install the dependencies

### What "dependencies" means

The project's code imports libraries it did not write: PyTorch for the neural network, nibabel to read MRI files, FastAPI to serve the API, and so on. These are **dependencies**. They are listed in `requirements.txt` so one command installs them all.

### Step 1 — install PyTorch first (CPU or GPU build)

PyTorch is special: it is published in different builds for different hardware, from its own package index. That is why `requirements.txt` says `torch>=2.4` but the README tells you to install torch **first** from the right index. If you skip this, `pip install -r requirements.txt` will pull a default build from the general index, which may not be the one you want.

**CPU-only (works on every laptop, recommended for a first run):**

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

**What it does:** downloads the CPU-only PyTorch wheel (about 100-200 MB) from PyTorch's own server. `--index-url` tells pip to look there instead of the default Python Package Index (PyPI).

**Success looks like:** a progress bar and finally `Successfully installed ... torch-2.x.x+cpu ...`. On the verified run this took about 3.5 minutes and installed `torch 2.16.0+cpu`.

**Check it:**

```powershell
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
```

Real output at this point:

```text
UserWarning: Failed to initialize NumPy: No module named 'numpy' ...
torch 2.16.0+cpu cuda False
```

The NumPy warning is **expected** here, because NumPy is installed in the next step. `cuda False` is correct for the CPU build.

**GPU build (only if you have an NVIDIA GPU and `nvidia-smi` works):**

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

`cu128` means "built for CUDA 12.8", which is what the project was developed with. The check above should then print `cuda True`. If it prints `cuda False`, see Section 3.19 (missing or wrong dependencies).

> **Watch out:** The verified fresh install pulled torch **2.16**, while the project was developed on torch **2.11**. Libraries move on; `requirements.txt` uses minimum versions (`>=`), not exact pins. Everything worked on the newer versions, with one harmless test difference explained in Section 3.9.

### Step 2 — install everything else

```powershell
pip install -r requirements.txt
```

**What it does:** `-r` means "read the list from this file". pip installs every package listed (and their own dependencies): numpy, scipy, nibabel, scikit-image, pyyaml, matplotlib, pillow, transformers, fastapi, uvicorn, python-multipart, pytest, httpx.

**Where:** project root, venv activated.

**Success looks like (real output, trimmed):**

```text
Successfully installed ... fastapi-0.168.3 ... matplotlib-3.11.2 ... nibabel-5.5.0
numpy-2.5.5 ... pytest-9.2.0 ... scikit-image-0.26.0 scipy-1.18.1 ...
transformers-5.27.1 uvicorn-0.58.0 ...
```

On the verified run this took about 7.5 minutes (it installs `transformers`, which is large and only needed to regenerate the E4 text embeddings).

**Common errors:**
- `ERROR: Could not find a version that satisfies the requirement torch>=2.4` → your Python is not 3.12 (or is 32-bit), so no PyTorch wheel exists for it. Recreate the venv with `py -3.12`.
- `error: Microsoft Visual C++ 14.0 or greater is required` → pip is trying to compile a package from source because no pre-built wheel matched your Python version. Again, the fix is almost always "use Python 3.12 64-bit", not installing compilers.
- Network timeouts → retry; add `--timeout 120` if your connection is slow.

## 3.6 Configure environment variables

### What an environment variable is

An **environment variable** is a named text value that the operating system hands to a program when it starts. Programs read them to get settings without hard-coding them in code.

> **Analogy:** It is like a sticky note on the door of a room: whoever enters (the program) reads the note to learn how to behave, and you can change the note without rebuilding the room.

### Which ones this project reads

The backend reads all its settings in one place, `backend/app/config.py`:

```python
class Settings:
    def __init__(self):
        self.model_checkpoint = Path(os.getenv("MODEL_CHECKPOINT",
            ROOT / "artifacts" / "checkpoints" / "deploy" / "model.pt"))
        self.results_dir = Path(os.getenv("RESULTS_DIR",
            ROOT / "artifacts" / "predictions" / "api"))
        self.samples_dir = Path(os.getenv("SAMPLES_DIR", ROOT / "artifacts" / "samples"))
        self.device = os.getenv("DEVICE") or None  # "cuda" | "cpu" | None=auto
        self.max_upload_mb = int(os.getenv("MAX_UPLOAD_MB", "200"))
        self.cors_origins = [o.strip() for o in os.getenv("CORS_ORIGINS",
            "http://localhost:5173,http://localhost:8080").split(",") if o.strip()]
        self.max_results = int(os.getenv("MAX_RESULTS", "50"))
```

`os.getenv("NAME", default)` means "use the environment variable if it is set, otherwise use this default". **Every setting has a sensible default**, so for local development **you do not need to set any environment variable at all.**

| Variable | Default | What it controls |
|---|---|---|
| `MODEL_CHECKPOINT` | `artifacts/checkpoints/deploy/model.pt` | Which trained model file to load at startup |
| `RESULTS_DIR` | `artifacts/predictions/api` | Where each prediction's files are saved |
| `SAMPLES_DIR` | `artifacts/samples` | Where bundled demo cases are looked up |
| `DEVICE` | auto (GPU if available, else CPU) | Force `cpu` or `cuda` |
| `MAX_UPLOAD_MB` | `200` | Per-file upload size limit (larger → HTTP 413) |
| `CORS_ORIGINS` | `http://localhost:5173,http://localhost:8080` | Which web origins may call the API directly |
| `MAX_RESULTS` | `50` | How many past predictions are kept on disk |

The frontend has two of its own, read by Vite:

| Variable | Where | Meaning |
|---|---|---|
| `VITE_PROXY_TARGET` | `frontend/vite.config.ts` (dev server only) | Where the dev server forwards `/api` requests; default `http://localhost:8000` |
| `VITE_API_BASE` | `frontend/src/api.ts` (baked in at build time) | URL prefix the browser uses for the API; default `/api` |

### How to set one in PowerShell

```powershell
$env:DEVICE = "cpu"
```

**What it does:** sets `DEVICE` for **this terminal window only**, for programs started from it afterwards. It disappears when you close the terminal. To check: `echo $env:DEVICE`. To remove: `Remove-Item Env:DEVICE`.

> **Watch out:** The bash syntax `DEVICE=cpu uvicorn ...` (setting a variable in front of a command) does **not** work in PowerShell. Set the variable on its own line first, then run the command in the same terminal.

### The `.env` file

`.env.example` is a template listing the variables used by **Docker Compose**. Docker Compose reads a file called `.env` (see Section 3.17 for what a `.env` file is in general). You only need it for the Docker path (Section 3.13). The local development path does not read `.env` at all: the backend reads real environment variables, and the defaults are fine.

There are **no secrets** in this project: no passwords, no API keys, no tokens. The first line of `.env.example` says so: `# Copy to .env. No secrets are required by this application.`

## 3.7 "Configure the database": there is no database

The brief for a typical web project includes "configure the database". **This project has no database**, and that is a deliberate design choice, not an omission you need to fix.

**Where data lives instead** (all plain files on disk):

| Data | Location | Format |
|---|---|---|
| Trained model weights | `artifacts/checkpoints/deploy/model.pt` | PyTorch checkpoint |
| Each prediction | `artifacts/predictions/api/<prediction_id>/` | `.npy` arrays, JSON, NIfTI |
| Demo cases (optional) | `artifacts/samples/<case>/` | NIfTI |
| Experiment results | `artifacts/results/` | JSON / Markdown |

A prediction folder (verified, created by a real upload on the fresh clone) contains:

```text
gt.npy  mesh_pred.json  pred.npy  prediction_seg.nii.gz  report.json  result.json  view.npy
```

The folder name is the prediction ID (32 hexadecimal characters, generated with `uuid4`). The backend creates `artifacts/predictions/api/` automatically on startup (`InferenceService.__init__` calls `mkdir(parents=True, exist_ok=True)`), so there is nothing to configure. It keeps only the newest 50 predictions (`MAX_RESULTS`) and deletes older folders automatically. Part 5 and Part 7 explain why files were chosen over a database and when a database would become the right choice.

## 3.8 Start the backend

The **backend** is the Python program that loads the model and answers HTTP requests (Part 8 explains HTTP and APIs from zero). It is a FastAPI application served by **uvicorn**, a small web server.

**Where:** a VS Code terminal in the **project root**, venv activated.

```powershell
python -m uvicorn backend.app.main:app --port 8000
```

**What it does, piece by piece:**
- `python -m uvicorn` runs the uvicorn server installed in the venv.
- `backend.app.main:app` means "import the Python module `backend/app/main.py` and use the object named `app` inside it". This is why you must be in the project root: Python finds `backend` relative to the current folder.
- `--port 8000` listens on port 8000 (the frontend dev server expects this by default).

On startup the backend's `lifespan` function calls `service.load()`, which loads `model.pt` once into memory. Every later request reuses it.

**Success looks like (real output):**

```text
INFO:     Started server process [36672]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
```

**Leave this terminal running.** The server runs until you press `Ctrl+C` in it. Open a second terminal for the next steps.

**Check it is healthy** (in a browser, or in a second terminal):

Open `http://localhost:8000/health` in your browser. Real response:

```json
{"status":"ok","model_loaded":true,"model_error":null,"cuda_available":false}
```

- `"status":"ok"` and `"model_loaded":true` mean the model file was found and loaded.
- `"cuda_available":false` just means the CPU build of PyTorch is installed (or no GPU).

Then open `http://localhost:8000/model/info`. Real response (trimmed):

```json
{"experiment":"E3_swinunet_dicefocal", "epoch":32, "best_val_dice":0.8710841036450107,
 "device":"cpu", "parameters":7012717,
 "input":"12x192x192 (2.5D: 3 slices x T1,T1ce,T2,FLAIR)", "threshold":0.5, ...}
```

This proves the deployed model is the E3 Swin-UNet (7,012,717 parameters, checkpoint from epoch 32).

Also open `http://localhost:8000/docs`. FastAPI generates an **interactive API documentation page** automatically from the code. You can try every endpoint from there by clicking "Try it out".

And `http://localhost:8000/samples` returns, on a fresh clone:

```json
{"samples":["BRATS_004","BRATS_013","BRATS_014","BRATS_016","BRATS_017"]}
```

These five held-out test cases are committed in `artifacts/samples/`. If you see `{"samples":[]}`, the folder is missing or empty (Section 3.10.1 shows how to recreate it).

**Common errors:**
- `ModuleNotFoundError: No module named 'backend'` → you are not in the project root. `cd` to the folder containing `backend/` and `src/`.
- `No module named uvicorn` → the venv is not activated (no `(.venv)` prefix) or requirements were not installed.
- `[Errno 10048] error while attempting to bind on address ('127.0.0.1', 8000)` → port 8000 is already used by another program. See Section 3.21 (port conflicts).
- `/health` shows `"status":"degraded","model_loaded":false` with a `model_error` → the model file could not be loaded. The API stays up on purpose so it can tell you this. See Section 3.20.

## 3.9 Run the automated tests (recommended before anything else)

Tests are small programs that check that the code behaves correctly (Part 10 covers them in depth). They need **no dataset**: they use small synthetic "phantom" volumes generated in `tests/conftest.py`, and a tiny untrained model for the API tests.

**Where:** project root, venv activated (a second terminal is fine while the backend runs).

```powershell
python -m pytest -q tests
```

**What it does:** pytest discovers every `test_*.py` file in `tests/`, runs every function whose name starts with `test_`, and prints a summary. `-q` means "quiet" (short output).

**Success looks like:** on the original development machine (torch 2.11):

```text
48 passed, 51 warnings in 12.82s
```

On the verified fresh install with the newest libraries (torch 2.16), the real output was:

```text
FAILED tests/test_models.py::test_gradient_flow[None] - AssertionError: ['enc...
1 failed, 47 passed, 51 warnings in 29.66s
```

**Why that one test can fail, and why it is harmless.** The test builds a small Swin-UNet with stochastic depth (`drop_path=0.1`), runs a batch of only **2** images, and asserts that every parameter received a non-zero gradient. Stochastic depth randomly skips a block's contribution for each sample during training; the last encoder block skips with probability 0.1. With 2 samples, the chance that **both** are skipped is 0.1 × 0.1 = 1%. When that happens, that block's parameters get no gradient in that step, which is correct behaviour, but the test reads it as "gradient flow is broken". The test fixes the random seed, so whether it hits the 1% case depends on the exact random-number sequence of your PyTorch version. Torch 2.11 does not hit it; torch 2.16 does. It was confirmed by experiment: over 200 random trials, the zero-gradient case happened 2 times with `drop_path=0.1` and 0 times with `drop_path=0.0`. Running the test on its own passes:

```powershell
python -m pytest -q "tests/test_models.py::test_gradient_flow"
```

```text
3 passed in 6.49s
```

This is a test-design weakness (the test should set `drop_path=0` or use a larger batch), not a bug in the model. It is a good thing to mention honestly if an interviewer asks about your tests (Part 10).

The `51 warnings` are deprecation and library warnings, not failures.

**Common errors:**
- `ModuleNotFoundError: No module named 'src'` → run from the project root (`tests/conftest.py` adds the root to `sys.path`, but only relative to the file, so this mainly happens if the venv lacks packages).
- `No module named pytest` → requirements not installed in this venv.

## 3.10 Start the frontend and open the app

The **frontend** is the web interface (React + TypeScript), the part you see in the browser. During development it is served by **Vite**, a development server that also **proxies** API calls to the backend (a proxy forwards requests on your behalf; Part 5 explains why this avoids cross-origin problems).

**Where:** a **new** VS Code terminal. The backend must keep running in its own terminal.

### Step 1 — go to the frontend folder

```powershell
cd frontend
```

### Step 2 — install the JavaScript dependencies (first time only)

```powershell
npm install
```

**What it does:** reads `frontend/package.json` (the list of JavaScript libraries) and `package-lock.json` (the exact versions), downloads them into `frontend/node_modules/`.

**Success looks like (real output):**

```text
added 48 packages, and audited 55 packages in 13s

11 packages are looking for funding
  run `npm fund` for details

found 0 vulnerabilities
```

### Step 3 — start the development server

```powershell
npm run dev
```

**What it does:** runs the `dev` script from `package.json`, which is simply `vite`. Vite serves the app on port 5173 and forwards every request whose path starts with `/api` to `http://localhost:8000` (removing the `/api` prefix). That rule is in `frontend/vite.config.ts`:

```typescript
proxy: {
  '/api': { target: process.env.VITE_PROXY_TARGET ?? 'http://localhost:8000',
            rewrite: (p) => p.replace(/^\/api/, '') },
},
```

**Success looks like (real output, with a custom port from the verification run):**

```text
  VITE v8.4.4  ready in 625 ms

  ➜  Local:   http://localhost:5173/
  ➜  Network: use --host to expose
```

**Leave this terminal running too.**

### Step 4 — open the app

Open `http://localhost:5173` in your browser.

**What you should see:**
- A dark page titled **"Multimodal Brain Tumor Segmentation"**.
- At the top right, a green dot with **"API ok · model on cpu"** (or `cuda`). This text comes from the browser calling `/api/health` and `/api/model/info` through the proxy. Green means the whole chain browser → Vite → FastAPI → model works.
- A **"Run segmentation"** panel with upload fields for T1, T1CE, T2, FLAIR and an optional ground truth.
- A **"Model"** panel showing experiment `E3_swinunet_dicefocal`, 7.01 M parameters, epoch 32.

A **"Held-out test case (bundled)"** dropdown lists the five committed demo cases. Pick `BRATS_004` and click Run for the quickest demo. The panel only appears when `/samples` returns a non-empty list.

You can confirm the proxy from a terminal, too. The verified run returned the same JSON through the frontend port as directly from the backend:

```text
GET http://localhost:5173/api/health
{"status":"ok","model_loaded":true,"model_error":null,"cuda_available":false}
```

### Step 5 — run a segmentation

You need MRI files to segment. You have two options:

1. **Upload your own BraTS-style files**: four co-registered, skull-stripped NIfTI volumes (`.nii` or `.nii.gz`), one per modality, all on the same grid. Choose "4 files" and fill T1, T1CE, T2, FLAIR; or choose "One 4D file" for an MSD-style 4D file whose channels are FLAIR, T1, T1ce, T2. Optionally add the ground-truth label and choose its convention (BraTS or MSD) to get Dice/IoU/HD95.
2. **Create the bundled demo cases** from the public dataset (Section 3.10.1), then pick one in the dropdown and click **Run**.

Real result of the verified run: an MSD 4D test case (BRATS_004) plus its label was uploaded through the frontend port. The response was HTTP 200 after **18 s** on a CPU-only machine (preprocessing 1.1 s, model inference 11.4 s). The returned metrics were WT Dice 0.944, TC 0.859, ET 0.832 (HD95 2.8 / 6.0 / 2.2 mm), with volumes WT 117.5 mL, TC 73.3 mL, ET 14.2 mL. The slice PNGs, the 3D mesh (about 0.5 MB of JSON) and the Markdown report were all served afterwards.

> **Why it matters:** On the GPU development machine the same case gives TC Dice 0.860 rather than 0.859. The GPU path runs the model in bfloat16 (a lower-precision number format, see Part 8), the CPU path in full float32. A handful of borderline voxels end up on the other side of the 0.5 threshold. It is a good example of a real, explainable numeric difference.

After a successful run you can:
- use the **2D viewer** (slice slider, modality buttons, planes, overlay opacity, region toggles, zoom/pan, GT vs Prediction, All modalities);
- open the **3D tumor** tab (rotatable marching-cubes surfaces);
- open **Report & stats** (measured findings, volumes, per-region statistics, metrics against ground truth, a Markdown export and a NIfTI download).

The URL now ends with `#<prediction_id>`; reloading the page restores that result (`App.tsx` reads the hash).

### 3.10.1 Optional: recreate the bundled demo cases

The repository already contains the five demo cases in `artifacts/samples/`. You only need the steps below if that folder was deleted, or if you want different cases. They also show how to get the full dataset, which you need for retraining or re-running the evaluation.

This requires downloading the public Medical Segmentation Decathlon Task01 archive: **7.6 GB** (7,608,266,240 bytes) plus about 7 GB more when extracted. Only do this if you have the disk space and time.

All commands run in the **project root**, venv activated.

**1. Create the download folder:**

```powershell
mkdir data_raw\download
```

**2. Download** (note `curl.exe`, not `curl`):

```powershell
curl.exe -L -o data_raw/download/Task01_BrainTumour.tar https://msd-for-monai.s3-us-west-2.amazonaws.com/Task01_BrainTumour.tar
```

**What it does:** downloads the archive from the public AWS bucket. `-L` follows redirects; `-o` sets the output file.

> **Watch out:** In Windows PowerShell 5.1, plain `curl` is an alias for `Invoke-WebRequest`, which has different options and is very slow for large files. Always type `curl.exe` to use the real curl program that ships with Windows 10/11.

**3. Verify** the download is complete and uncorrupted:

```powershell
python scripts/verify_download.py data_raw/download/Task01_BrainTumour.tar dfd1b5a5df62dadb48cad3d347148c70-907 7608266240
```

**What it does:** checks the file size and recomputes Amazon S3's multipart checksum (an MD5 of the MD5s of each 8 MiB part, suffixed with the number of parts, 907) and compares it to the published value. **Success:** a line ending in `MATCH` and exit code 0. If the size says `MISMATCH`, the download was interrupted; delete the file and download again.

**4. Extract:**

```powershell
tar -xf data_raw/download/Task01_BrainTumour.tar -C data_raw --exclude='._*'
```

Windows 10/11 ship a `tar` program. `-C data_raw` extracts into `data_raw/`, producing `data_raw/Task01_BrainTumour/` with `imagesTr/`, `labelsTr/` and `dataset.json`. `--exclude='._*'` skips macOS metadata files contained in the archive.

**5. Copy five held-out test cases into `artifacts/samples/`:**

```powershell
python scripts/make_samples.py --n 5
```

**Success looks like:**

```text
sample BRATS_004
sample BRATS_013
sample BRATS_014
sample BRATS_016
sample BRATS_017
```

These are the first five patients of the **test** split in `configs/split.json`, so they were never used for training. The script also writes `artifacts/samples/ATTRIBUTION.txt` (the data are CC-BY-SA 4.0, which requires attribution).

**6. Restart the backend** (`Ctrl+C`, then the uvicorn command again). `/samples` now lists the five cases and the dropdown appears in the app. A bundled run uses `POST /predict/sample/{name}`. Asking for a name that is not in the folder returns HTTP 404 `{"detail":"Unknown sample"}` (verified).

## 3.11 Optional: build the production frontend

The dev server is for development. To check that the frontend compiles for production (this is what the Docker image does):

```powershell
npm run build
```

**Where:** `frontend` folder.

**What it does:** `tsc -b` type-checks all TypeScript (any type error stops the build), then `vite build` bundles and minifies everything into `frontend/dist/`.

**Success looks like (real output, trimmed):**

```text
vite v8.4.4 building client environment for production...
✓ 23 modules transformed.
dist/index.html                     0.49 kB │ gzip:     0.32 kB
dist/assets/index-CnDoHYiF.css     17.97 kB │ gzip:     4.46 kB
dist/assets/index-D_qxIVmp.js     241.12 kB │ gzip:    75.24 kB
dist/assets/Mesh3D-CgFgIR16.js  4,632.13 kB │ gzip: 1,423.83 kB
(!) Some chunks are larger than 500 kB after minification.
✓ built in 1.84s
```

The **"chunks larger than 500 kB" warning is expected and harmless.** The big chunk is Plotly (the 3D plotting library) inside `Mesh3D`. `App.tsx` loads it lazily (`lazy(() => import('./components/Mesh3D'))`), so it is downloaded only when the user opens the 3D tab; the main page bundle is 241 kB. This is a good example of code-splitting (Part 9).

## 3.12 RUN THIS PROJECT FROM SCRATCH: YOUR FIRST-TIME CHECKLIST

Follow this list top to bottom. Each item names the folder to run it in. Tick each box only when its success sign appears.

**Install the tools (once per laptop)**
- [ ] Install Git; in a new PowerShell, `git --version` prints a version.
- [ ] Install Python 3.12 (64-bit, "Add to PATH"); `py -3.12 --version` prints `Python 3.12.x`.
- [ ] Install Node.js LTS; `node -v` and `npm -v` print versions.
- [ ] Install VS Code with "Add to PATH" and the Microsoft Python extension; `code --version` works.
- [ ] (Optional) Docker Desktop running; `docker --version` works.
- [ ] (Optional, NVIDIA GPU only) `nvidia-smi` shows your GPU.

**Get the code**
- [ ] `mkdir C:\dev` then `cd C:\dev`.
- [ ] `git clone https://github.com/dekuotaku123/multimodal-brain-tumor-segmentation.git`
- [ ] `cd multimodal-brain-tumor-segmentation` then `code .`; trust the folder.
- [ ] In VS Code: **Terminal → New Terminal** (it opens in the project root).

**Python environment (project root)**
- [ ] `py -3.12 -m venv .venv`
- [ ] `.\.venv\Scripts\Activate.ps1` → prompt shows `(.venv)`. If "running scripts is disabled": `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then activate again.
- [ ] `Ctrl+Shift+P` → "Python: Select Interpreter" → choose `.venv`.
- [ ] `python -m pip install --upgrade pip`
- [ ] `pip install torch --index-url https://download.pytorch.org/whl/cpu` (or `/whl/cu128` for an NVIDIA GPU).
- [ ] `pip install -r requirements.txt` → ends with `Successfully installed ...`.
- [ ] `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"` prints a version (and `True` only if you installed the GPU build and have a GPU).

**Prove the code works (project root)**
- [ ] `python -m pytest -q tests` → `48 passed` (or `47 passed, 1 failed` on newer PyTorch, where the failure is `test_gradient_flow[None]`, explained in 3.9).

**Backend (terminal 1, project root, venv active)**
- [ ] `python -m uvicorn backend.app.main:app --port 8000` → `Application startup complete.` Leave it running.
- [ ] Browser: `http://localhost:8000/health` → `"status":"ok"`, `"model_loaded":true`.
- [ ] Browser: `http://localhost:8000/model/info` → `"experiment":"E3_swinunet_dicefocal"`.
- [ ] Browser: `http://localhost:8000/docs` → interactive API page.

**Frontend (terminal 2)**
- [ ] `cd frontend`
- [ ] `npm install` → `found 0 vulnerabilities` (first time only).
- [ ] `npm run dev` → `Local: http://localhost:5173/`. Leave it running.
- [ ] Browser: `http://localhost:5173` → green dot "API ok · model on cpu".

**Use it**
- [ ] Upload four BraTS-style NIfTI files (or one 4D MSD file) and click **Upload & segment**, or create demo cases (Section 3.10.1) and click **Run**.
- [ ] Explore the 2D viewer, the 3D tumor tab and Report & stats; download the segmentation NIfTI.

**Shut down**
- [ ] Press `Ctrl+C` in the frontend terminal and in the backend terminal.
- [ ] Next time: open the folder in VS Code, activate the venv, start the backend, `cd frontend`, `npm run dev`. No reinstall needed.
