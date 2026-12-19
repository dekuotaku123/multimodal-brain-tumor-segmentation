# Part 2 — How the Project Actually Works

Part 1 explained *what* the project does. This part explains *how*: the exact journey of one MRI scan from the moment someone opens the web page to the moment they see a coloured tumour and a report. You will see which file and function does each step, what data goes in, and what comes out.

Before starting, three short definitions you need for this part.

- **Frontend:** the part of the software that runs in the user's web browser — the buttons, the slice viewer, the 3D model. In this project it lives in `frontend/src/` and is written in TypeScript with React.
- **Backend:** the part that runs on a server (or your own computer) and does the heavy work — reading MRI files, running the neural network, writing results. In this project it is a Python program in `backend/app/`, using code from `src/`.
- **API (application programming interface):** the agreed set of requests the frontend may send to the backend, such as "here are four files, segment them" or "give me slice 93 as an image". Each request goes to a **URL path** called an **endpoint**, for example `POST /predict`. The frontend and backend talk over **HTTP**, the same protocol your browser uses for web pages. Part 8 covers these in depth.

> **Analogy:** The frontend is a restaurant's dining room, the backend is the kitchen, and the API is the menu plus the waiter. You can only order what is on the menu, and the waiter carries orders in and dishes out.

## 2.1 The complete workflow at a glance

![Figure: the complete user workflow, from opening the app to exploring results](ARCHITECTURE_DIAGRAMS/d02_user_workflow.mmd)

Read the diagram top to bottom. When the page opens (1), it asks the backend three questions: is the server healthy, which model is loaded, and which demo cases exist (2). The user then chooses an input (3): either a bundled test case (left branch, `POST /predict/sample/{name}`) or their own files (right branch, `POST /predict`). Uploaded files pass extra safety checks (4a); both paths then load the volumes (4). The data is validated and preprocessed (5), the model predicts every slice (6), the predictions are pasted back into the full-size grid, thresholded and made consistent (7), and metrics, a report and result files are produced (8). The backend answers with a JSON summary (9). The browser then asks for the report, slice images and 3D meshes (10), and the user explores them (11).

The rest of this part zooms into each box. First, the simplest possible view of the data.

![Figure: what form the data takes at each step](ARCHITECTURE_DIAGRAMS/d03_simple_dataflow.mmd)

This diagram follows only the **data**, ignoring who does what. NIfTI files (the standard medical-image file format, explained below) are uploaded over HTTP to the FastAPI backend. They become four 3D arrays of numbers, 240 × 240 × 155 each. Preprocessing turns them into a stack of cropped slices with shape (slices, 4, 192, 192). The model turns slices into three probability maps. Post-processing pastes them back, applies a threshold and enforces nesting, producing one label map whose voxels hold 0, 1, 2 or 4. That label map is saved on disk under the prediction's ID, and the viewer reads it back as PNG images, mesh data, a JSON report and a downloadable NIfTI file.

### Two more terms: NIfTI and arrays

- **NIfTI** (`.nii`, or compressed `.nii.gz`) is the standard file format for research brain images. It holds a header (image size, voxel size, and an **affine** — a small 4×4 matrix describing how voxel positions map to positions in the scanner) followed by the voxel values. The project reads NIfTI files with the Python library `nibabel`.
- An **array** (here a NumPy array) is a grid of numbers in memory. Its **shape** lists its size along each dimension. A shape of (240, 240, 155) means 240 × 240 × 155 numbers. When this part says "shape (130, 4, 192, 192)", it means 130 slices, each with 4 modalities, each 192 × 192 pixels.

## 2.2 The detailed technical workflow

![Figure: the detailed technical sequence for one upload](ARCHITECTURE_DIAGRAMS/d04_technical_workflow.mmd)

This is a **sequence diagram**: each vertical line is one component, time flows downward, and each arrow is a message or call. The numbered steps match the stages below. The browser sends the upload through a proxy (Vite in development, nginx in Docker), which removes the `/api` prefix and forwards it to FastAPI (`main.py`). FastAPI checks the files, then hands the slow work to a **thread pool** (explained in Stage 5). `InferenceService` converts the optional label, takes a lock, and asks `Predictor` to run. The predictor preprocesses, then loops over batches of slices, calling the PyTorch model on each batch. Results come back, metrics and the report are computed, and several files are written to `results/<id>/`. Finally the browser receives JSON and later fetches the report, slice PNGs and meshes, which the backend reads from those files.

Now each stage in order. Every stage answers the same seven questions: what happens, why, which component, what goes in, what processing, what comes out, and who receives it next.

## 2.3 Stage-by-stage walkthrough

### Stage 1 — The user opens the web app

- **What happens:** The browser downloads the frontend (HTML, JavaScript and CSS) and starts the React application.
- **Why:** The user interface must exist before anything can be uploaded.
- **Component:** In development, the **Vite dev server** (`npm run dev`, port 5173) serves the files. In Docker, an **nginx** web server serves the pre-built files (`frontend/Dockerfile`, `frontend/nginx.conf`). The entry point is `frontend/src/main.tsx`, which renders the `App` component from `frontend/src/App.tsx`.
- **Input:** The URL, for example `http://localhost:5173`.
- **Processing:** React builds the page: a header, the "Run segmentation" panel, and an empty area saying "No prediction yet".
- **Output:** A rendered page with the upload panel, initially disabled.
- **Next:** `App.tsx` immediately makes its first API calls (Stage 2).

[[IMPLEMENTED]] `App.tsx` also checks the URL fragment (the part after `#`). If it contains a 32-character hexadecimal prediction ID, it reloads that earlier result with `GET /results/{id}`. That is how a result can be bookmarked or the page refreshed without losing it.

### Stage 2 — The app checks the backend: `/health`, `/model/info`, `/samples`

- **What happens:** On page load, a React `useEffect` hook in `App.tsx` calls `api.health()`. If the model is loaded, it calls `api.modelInfo()`. It also calls `api.samples()`.
- **Why:** The page must know whether the backend is reachable and the model loaded before allowing uploads, and which bundled demo cases exist.
- **Component:** Frontend `frontend/src/api.ts` (the `req` helper and the `api` object) sends HTTP `GET` requests. The paths start with `/api`. The proxy strips `/api` and forwards to FastAPI. In `backend/app/main.py`:
  - `health()` returns `status` ("ok" or "degraded"), `model_loaded`, `model_error` and `cuda_available`.
  - `model_info()` returns the experiment name, architecture settings, epoch, best validation Dice, device, parameter count, input description, threshold, training-data licence and disclaimer. It answers 503 if the model is not loaded.
  - `samples()` lists folders under the samples directory that contain `image.nii.gz`.
- **Input:** Nothing but the request.
- **Processing:** The backend reads state already in memory. The model itself was loaded once when the server started (the **lifespan** hook in `main.py` calls `service.load()`).
- **Output:** Small JSON objects.
- **Next:** `App.tsx` stores them in React state. The header shows a green dot and "API ok · model on cuda" (or "cpu"). The `UploadPanel` is enabled only when `model_loaded` is true. The sample drop-down appears only if the sample list is non-empty.

> **Good to know:** The five demo cases in `artifacts/samples/` (held-out test patients, CC-BY-SA 4.0 with `ATTRIBUTION.txt`) are committed to the GitHub repository, so the sample drop-down works straight after cloning. If the folder is missing or empty, the drop-down is hidden; you can still upload your own files, or regenerate the cases with `scripts/make_samples.py` (Part 3).

If the backend is down, `req()` in `api.ts` catches the network error and throws "Cannot reach the backend at /api. Is the FastAPI server running?", which the header shows in red.

### Stage 3 — The user chooses an input

- **What happens:** The user either picks a bundled case and clicks **Run**, or chooses files and clicks **Upload & segment**.
- **Component:** `frontend/src/components/UploadPanel.tsx`.
- **Input:** User choices. For uploads there are two modes:
  - **4 files:** one NIfTI file each for T1, T1CE, T2 and FLAIR (BraTS style);
  - **One 4D file:** a single NIfTI file whose 4th dimension holds FLAIR, T1, T1ce, T2 in that order (MSD style).
  Optionally a ground-truth label file, with a selector for its numbering convention (BraTS 1/2/4 or MSD 1/2/3).
- **Processing:**
  - Sample: `api.predictSample(name)` sends `POST /predict/sample/{name}`.
  - Upload: `submit()` builds a `FormData` object (the browser's way of packaging files for upload, called **multipart/form-data**) with fields `t1`, `t1ce`, `t2`, `flair` or `image4d`, plus `label` and `label_convention` if a label was chosen. It sends `POST /predict`.
  - The `run()` helper sets a "busy" status ("uploading & running inference…") and starts a timer.
- **Output:** One HTTP POST request.
- **Next:** FastAPI receives it (Stage 4).

### Stage 4 — The backend receives and checks the request

There are two routes. Both live in `backend/app/main.py`.

#### 4a. The upload route: `POST /predict`

- **What happens:** The `predict()` function checks which files were sent, saves them safely to a temporary folder, and validates each one before any medical-image parsing happens.
- **Why:** A server that accepts files from the internet must assume they may be wrong, huge or malicious. Checking cheaply and early avoids wasting time and protects the server.
- **Processing, in order:**
  1. **Completeness check.** If there is no `image4d` and not all four modalities are present, it returns **HTTP 422** listing the missing ones. If both `image4d` and separate files are sent, it also returns 422.
  2. **Temporary folder.** `tempfile.mkdtemp(prefix="bts_")` creates a fresh folder. A `finally:` block deletes it whatever happens, so uploads never pile up on disk.
  3. **Each file goes through `_save_upload()`:**
     - The file name must end in `.nii` or `.nii.gz`, otherwise **400**.
     - It is saved under a **server-chosen name** such as `t1.nii.gz`, never the user's file name. This prevents path tricks like a file named `../../etc/passwd`.
     - It is streamed in 1 MiB chunks. The running total is compared with `MAX_UPLOAD_MB` (default 200). Over the limit, **413 Payload Too Large**. Streaming means a 200 MB file never has to sit fully in memory.
     - For `.nii.gz`, the first two bytes must be the gzip "magic number" `1f 8b`, otherwise 400. Then it decompresses only the first 4 bytes. A broken gzip stream gives 400.
     - The first 4 bytes of a NIfTI file hold the header size: 348 for NIfTI-1 or 540 for NIfTI-2, in either byte order. If neither matches, **400 "not a valid NIfTI file"**.
  4. **Choose a loader.** A small function (a `lambda`) is prepared that will call either `load_msd_case` (for `image4d`) or `load_separate_modalities` (for four files) from `src/data/preprocess.py`.
- **Output:** Validated files on disk and a loader ready to run.
- **Next:** Stage 5.

#### 4b. The sample route: `POST /predict/sample/{name}`

- **Processing:** `predict_sample()` checks that `name` is in `service.samples()`, otherwise **404**. This also means arbitrary paths cannot be requested. It then loads `samples/<name>/image.nii.gz` (and `label.nii.gz` if present) with `load_msd_case`, and calls `service.run` with `label_convention="msd"` because the bundled cases come straight from the MSD dataset.
- **Next:** Stage 6 (the loading in Stage 5 happens inside this route too).

[[IMPLEMENTED]] Observation for interviews: the sample route only converts `RuntimeError` (model not loaded) into a clean 503. A corrupt sample file would surface as a generic 500 error. Sample files are server-controlled, so this is low risk, but it is less defensive than the upload route.

### Stage 5 — Loading the volumes in a thread pool

- **What happens:** The NIfTI files are parsed into NumPy arrays.
- **Why the thread pool:** FastAPI runs on an **event loop** — a single coordinator that juggles many requests by switching between them whenever one is waiting (for example, for network data). Endpoints declared `async def` run on that loop. Parsing a 30 MB compressed file and running a neural network are pure CPU/GPU work with no waiting, so running them directly would freeze the loop: no other request (not even `/health`) could be answered until they finished. `run_in_threadpool(...)` from Starlette moves the work to a separate **worker thread**, and the event loop stays free. Part 8 explains async and threads in detail.
- **Component:** `load_separate_modalities()` or `load_msd_case()` in `src/data/preprocess.py`, called via `run_in_threadpool` in `main.py`.
- **Processing:**
  - `load_msd_case` requires a 4D image with exactly 4 channels, reads it as `float32`, and splits it using `MSD_CHANNEL_ORDER = {"flair": 0, "t1": 1, "t1ce": 2, "t2": 3}`.
  - `load_separate_modalities` requires all four modalities, accepts a 3D volume (or a 4D volume with one channel), and checks that each modality's **shape** and **affine** match the first one (affine tolerance 1e-3). A mismatch means the scans are not co-registered, and it raises a `ValidationError`.
  - Both read the voxel spacing ("zooms") from the header, and the label as `uint8` if provided.
- **Output:** `vols` (a dictionary `{"t1": array, "t1ce": array, "t2": array, "flair": array}`, each typically 240 × 240 × 155), `affine` (4×4 matrix), `zooms` (voxel size in mm) and `lab` (label array or `None`).
- **Error handling:** In the upload route, a `ValidationError` or `ValueError` becomes **422 "Invalid input: ..."**, a `RuntimeError` becomes **503**, and any other exception (for example nibabel failing to parse) becomes **400 "Could not read NIfTI input"**.
- **Next:** `service.run(...)`, also called through `run_in_threadpool`.

### Stage 6 — `InferenceService.run`: label handling, ID and the lock

- **Component:** `InferenceService.run()` in `backend/app/service.py`.
- **What happens and why:**
  1. If `self.predictor is None` (the model failed to load at startup), raise `RuntimeError("Model not loaded: ...")`, which the route turns into 503.
  2. **Label conversion** (only if a label was given). If the convention is `msd`, `msd_to_brats()` maps labels {0, 1, 2, 3} to {0, 2, 1, 4}. Otherwise the label is used as-is. `validate_brats_labels()` rejects any value outside {0, 1, 2, 4}. Then `brats_to_regions()` turns the label map into three binary masks (WT, TC, ET), stacked as shape (3, X, Y, Z). This is the ground truth `gt`.
  3. **Prediction ID.** `uuid.uuid4().hex` produces 32 random hexadecimal characters, for example `3a079212...`. It is unguessable (128 random bits) and safe to use as a folder name.
  4. **The lock.** `with self._lock:` wraps the call to `self.predictor.predict(...)`. A `threading.Lock` lets only one thread inside at a time. The GPU has 6 GB of memory; two simultaneous inferences could exhaust it or slow each other down. With the lock, a second request simply waits its turn.
- **Input:** `vols, affine, zooms, label, label_convention, source`.
- **Output:** Calls `Predictor.predict` (Stage 7). Afterwards continues to Stage 11.

### Stage 7 — `Predictor.predict`: the inference pipeline

![Figure: inside Predictor.predict](ARCHITECTURE_DIAGRAMS/d13_inference_pipeline.mmd)

This diagram is the heart of the system. `Predictor.predict` (in `src/inference/predictor.py`) first calls `preprocess_case`, which produces the cropped stack of slices and a `meta` record. `predict_slices` then processes slices in batches of 16: for each slice it stacks the slice above and below, giving 12 channels, and runs the model under bf16 mixed precision on the GPU. A sigmoid turns raw scores into probabilities. `uncrop` pastes them back into the full grid, a fixed threshold of 0.5 makes binary masks, and two label conversions enforce the nesting ET ⊆ TC ⊆ WT. Everything after the model call is ordinary deterministic code.

The predictor object itself was created once at startup: `Predictor.__init__` calls `load_checkpoint_model`, which reads `model.pt` (weights plus the training configuration), rebuilds the right architecture with `build_model(cfg)`, loads the weights, moves the model to the device (GPU if available, else CPU) and switches it to evaluation mode. Stages 8 to 10 go through `predict` step by step.

### Stage 8 — Preprocessing: `preprocess_case`

![Figure: the preprocessing steps](ARCHITECTURE_DIAGRAMS/d12_preprocess.mmd)

The diagram lists the preprocessing steps from top to bottom: load, validate, optionally resample, build the brain mask, normalise each modality, crop around the brain, record the crop offsets, and output a stack of slices. Each step is described below.

- **Component:** `preprocess_case()` in `src/data/preprocess.py`. **This exact function was also used to build the training data** (`scripts/prepare_data.py`), so training and serving see identically prepared data.
- **Input:** `vols`, `affine`, `zooms`, and `crop=192`.
- **Processing:**
  1. **`validate_volumes`:** all modalities have the same shape; the shape is 3D; it is at least 64 × 64 in-plane and 16 slices; every value is finite (no NaN or infinity); no modality is constant (all one value, which would mean an empty or wrong file). Failures raise `ValidationError` → 422.
  2. **`resample_if_needed`:** if the voxel size differs from 1 × 1 × 1 mm by more than 0.05 mm, the volumes are resampled to 1 mm (linear interpolation for images, nearest-neighbour for labels so label values are never blended). BraTS/MSD data are already 1 mm, so this never triggered on the dataset.
  3. **Brain mask:** a voxel is "brain" if it is non-zero in any modality. This works because the data is **skull-stripped** — everything outside the brain is exactly 0. If fewer than 1000 brain voxels are found, it raises "is the input skull-stripped MRI?".
  4. **`normalize`:** for each modality, compute the mean and standard deviation of the brain voxels only, then transform every voxel to `(value − mean) / std`. This is called a **z-score**. Values are clipped to the range −5 to +5, and background is set back to 0. MRI brightness has no fixed units; the same tissue can be 300 on one scanner and 1200 on another. After z-scoring, "1.5" means "1.5 standard deviations brighter than this patient's average brain", which is comparable across scanners. Clipping stops a few extreme voxels from dominating.
  5. **Crop:** find the brain's bounding box, centre a 192 × 192 window on it (`_crop_offset`, clamped so it stays inside the image), and keep only axial slices from the first to the last slice containing brain. If the brain is smaller than the window in some direction, `crop_pad` pads with zeros. 192 is used because it fits the brain (0 tumour voxels lost across all 484 cases) and divides cleanly through the Swin encoder's stages (192 / 4 = 48, then 24, 12, 6, all divisible by the window size 6).
  6. **Reorder:** transpose to shape (Zk, 4, 192, 192): slice first, then modality, then the 2D image. Zk is the number of slices containing brain.
  7. **`CaseMeta`:** a small record of the original shape, spacing, orientation codes, crop offsets (`y0`, `x0`, `z_min`, `z_max`), brain voxel count and whether resampling happened. **The offsets are what allow the prediction to be pasted back exactly.**
- **Output:** `img` (Zk, 4, 192, 192) float32, `meta`.
- **Next:** `predict_slices`.

### Stage 9 — The model runs: `predict_slices`

- **Component:** `predict_slices()` in `src/inference/predictor.py`, using `context_stack()` from `src/data/dataset.py`, and the network `SwinUNet` from `src/models/swin_unet.py`.
- **Input:** `img` (Zk, 4, 192, 192), `context = 1`, the device, `batch_size = 16`.
- **Processing:**
  1. `model.eval()` switches off training-only behaviour (stochastic depth in the Swin blocks).
  2. The function is decorated with `@torch.no_grad()`, so PyTorch does not record operations for back-propagation. That saves memory and time during inference.
  3. Slices are processed in groups of 16 (a **batch**). For each slice index `z` in the batch, `context_stack(img, z, 1)` takes slices `z−1, z, z+1` (clamped at the edges, so the first slice uses itself as its "previous" neighbour) and flattens them to **12 channels × 192 × 192**. This is the **2.5D** input: 2D images, but with a little 3D context.
  4. The batch (16 × 12 × 192 × 192) becomes a PyTorch tensor on the GPU.
  5. Inside `torch.autocast(..., dtype=torch.bfloat16)`, the model runs: `logits = model(x)`. **bf16** (bfloat16) is a 16-bit number format; using it for most operations roughly halves memory traffic and speeds up modern GPUs, with negligible accuracy loss for inference. On a CPU, autocast is disabled and float32 is used.
  6. The model outputs **logits**: one unbounded score per pixel per region, shape (16, 3, 192, 192). `torch.sigmoid` converts each score to a probability between 0 and 1. The three channels are independent (sigmoid, not softmax), because a voxel can be in WT, TC and ET simultaneously.
  7. Probabilities are copied back to the CPU and stored in `out`, shape (3, Zk, 192, 192).
- **Output:** probability volume (3, Zk, 192, 192) float32.
- **Next:** back in `Predictor.predict` for post-processing.

What happens *inside* `model(x)` — the Swin Transformer encoder, the convolutional stem, the U-Net decoder — is covered in Part 8 (concepts) and Part 9 (code). For now, treat it as a function: 12 × 192 × 192 in, 3 × 192 × 192 scores out.

### Stage 10 — Post-processing: un-crop, threshold, enforce nesting

- **Component:** `Predictor.predict` in `src/inference/predictor.py`, using `uncrop` (`preprocess.py`) and `regions_to_brats` / `brats_to_regions` (`src/data/labels.py`).
- **Processing:**
  1. **`uncrop(probs_crop, meta)`** creates a zero-filled array of the original size, (3, 240, 240, 155), and copies the predictions into the box given by `y0`, `x0`, `z_min`. Everything outside the crop (no brain) is probability 0.
  2. **Threshold:** `raw = (probs > 0.5)`. The value 0.5 was fixed in advance and never tuned on validation or test data, which keeps the evaluation honest.
  3. **Hierarchy enforcement:** the three masks are predicted independently, so the model could in principle predict an ET voxel that is not in TC, or a TC voxel outside WT — anatomically impossible. `regions_to_brats(raw)` builds a single label map by painting WT voxels 2, then TC voxels 1 on top, then ET voxels 4 on top (inner regions win). `brats_to_regions(labelmap)` then rebuilds the three masks from that map. The result is guaranteed nested: any voxel predicted ET is also in TC and WT. This is **the only post-processing** — no removal of small blobs, no test-time augmentation.
  4. Timing for preprocessing and model inference is recorded.
- **Output:** a dictionary with `meta`, `probs` (3, X, Y, Z), `regions` (3, X, Y, Z, values 0/1), `labelmap` (X, Y, Z, values 0/1/2/4), `timing`.
- **Next:** back to `InferenceService.run` (Stage 11).

> **Key idea:** "Enforce nesting by union" means a voxel that is ET is *added* to TC and WT if they missed it. It never *removes* voxels. A test (`test_predicted_regions_are_nested` in `tests/test_api.py`) checks that report volumes satisfy ET ≤ TC ≤ WT.
