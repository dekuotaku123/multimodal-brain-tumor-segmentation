## 6.13 FastAPI

1. **What:** A Python web framework for building HTTP APIs. You write normal Python functions with type hints; FastAPI turns them into HTTP endpoints, checks the incoming data against the type hints, and generates interactive documentation.
2. **Problem solved:** Exposing the model to a browser safely, with input validation and clear errors, without a lot of boilerplate.
3. **Why needed:** The frontend needs a stable HTTP contract to upload scans and fetch results.
4. **How used (in `backend/app/main.py`):**
   - Routes with decorators: `@app.get("/health")`, `@app.post("/predict")`, ...
   - **Type-driven validation:** `layer: Literal["t1", "t1ce", "t2", "flair", "pred", "gt"]`, `axis: Literal["axial", "coronal", "sagittal"]`, `index: int`, `format: Literal["json", "md"] = Query("json")`. A request with `layer=banana` is rejected with 422 before your code runs.
   - **File uploads:** `UploadFile = File(None)` parameters for `t1`, `t1ce`, `t2`, `flair`, `image4d`, `label`, plus `label_convention: Literal["brats", "msd"] = Form("brats")`.
   - **Errors:** `raise HTTPException(413, "...")` produces a JSON body `{"detail": "..."}` that `api.ts` shows to the user.
   - **Lifespan hook:** `@asynccontextmanager async def lifespan(app)` calls `service.load()` once at startup.
   - **CORS middleware:** `CORSMiddleware` with origins from `CORS_ORIGINS`, for when the frontend is served from a different origin.
   - **Responses:** JSON by default, `Response(png, media_type="image/png")`, `PlainTextResponse` for Markdown, `FileResponse` for the NIfTI download.
   - **Docs:** automatic at `/docs`.
5. **Where:** `backend/app/main.py`.
6. **If removed:** You would have to hand-write request parsing, validation and docs.
7. **Alternatives and comparison:**

| | FastAPI (chosen) | Flask | Django (+ REST framework) |
|---|---|---|---|
| Style | Small, type-hint driven, ASGI (async-capable) | Small, minimal, WSGI (synchronous) | Large "batteries included" framework |
| Input validation | Automatic from type hints (Pydantic) | Manual or via extensions | Via serializers |
| Auto API docs | Built in (`/docs`) | Extension needed | Extension needed |
| Async + thread pool | Built in (`async def`, `run_in_threadpool`) | Limited | Partial |
| ORM, admin, auth | Not included | Not included | Included |
| Fit for this project | Best: a thin API around a model, no database | Workable, more manual code | Too heavy; its ORM and admin are unused without a database |

8. **Better or worse:** FastAPI is the best fit for "a few typed endpoints in front of a Python model". Django would be better if the project had user accounts, a database and an admin site.

## 6.14 uvicorn and ASGI

1. **What:** **ASGI** (Asynchronous Server Gateway Interface) is the standard way a Python web app talks to a web server that supports async code. **uvicorn** is a fast ASGI server: it listens on a port, receives HTTP, and calls the FastAPI app.
2. **Problem solved:** FastAPI itself does not open network sockets; uvicorn does.
3. **Why needed:** To actually serve the API.
4. **How used:** Development: `uvicorn backend.app.main:app --port 8000`. Docker: `uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --workers 1`. `uvicorn[standard]` installs faster optional components.
5. **Where:** `backend/Dockerfile`, README commands, `backend/requirements.txt`.
6. **If removed:** The API cannot be reached.
7. **Alternatives:**

| Option | How it serves | Fit |
|---|---|---|
| **uvicorn, 1 worker** (chosen) | One process, async event loop, thread pool for blocking work | One model copy in memory; simple; inference serialised by a lock |
| gunicorn + several uvicorn workers | Several processes | Higher throughput, but **each process loads its own model copy** (RAM/GPU memory multiplied) and the in-process lock no longer protects a shared GPU |
| NVIDIA Triton / TorchServe | Dedicated model servers with dynamic batching, multiple model instances, metrics | Best for high-traffic production; much more setup; the custom preprocessing would have to move into the server or a separate service |

8. **Better or worse:** For a demo on one GPU or CPU, one worker is the correct choice. At scale, the right move is a separate model-serving tier (Triton/TorchServe or GPU workers behind a queue), not simply more uvicorn workers.

## 6.15 python-multipart

1. **What:** A parser for `multipart/form-data`, the encoding browsers use to upload files.
2. **Why needed:** FastAPI requires it for any endpoint with `File(...)` or `Form(...)` parameters.
3. **Where:** `backend/requirements.txt`; used implicitly by `/predict`.
4. **If removed:** FastAPI raises an error at startup for the upload endpoint. No real alternative is needed; it is the standard dependency.

## 6.16 Starlette `run_in_threadpool` (asynchronous execution)

This is where the "asynchronous" idea becomes concrete, so it is worth explaining carefully.

1. **What:** FastAPI is built on **Starlette**. An `async def` endpoint runs on an **event loop**: a single thread that juggles many requests by switching between them whenever one is *waiting* (for example for network data). `run_in_threadpool(f, ...)` runs a normal, blocking function `f` in a separate worker thread and lets the event loop keep going.
2. **Problem solved:** Loading a NIfTI file or running the model takes seconds of continuous computation. If that ran directly on the event loop, the whole server would freeze: even `/health` could not answer.
3. **Why needed:** `/predict` is `async def` because it reads uploads with `await upload.read(...)`. But the heavy steps are ordinary blocking Python.
4. **How used:**

```python
vols, aff, zooms, lab = await run_in_threadpool(loader)
return await run_in_threadpool(service.run, vols, aff, zooms, lab,
                               label_convention, "upload")
```

   While the prediction runs in a thread, the event loop can still answer `GET /health`, `GET /results/...` or slice requests for an older result. Inside the thread, `service.run` takes `self._lock`, so a second prediction waits for the first.
   Non-async endpoints (plain `def`, such as `get_slice`) are automatically run in the thread pool by FastAPI.
5. **Where:** `backend/app/main.py` (`/predict`, `/predict/sample/{name}`).
6. **If removed:** One slow prediction would block every other request, including the health check that Docker uses.
7. **Alternatives:** a process pool; a background task queue (Celery, RQ, arq) with a job id; a separate model server.
8. **Better or worse:** The thread pool is the simplest correct solution for one machine. PyTorch releases Python's global interpreter lock during heavy maths, so threads do not block each other unnecessarily. A job queue is better when predictions take long or many users submit at once.

## 6.17 pytest and the FastAPI TestClient

1. **What:** **pytest** finds and runs test functions (files `tests/test_*.py`, functions `test_*`), with **fixtures** for shared setup. FastAPI's `TestClient` (built on the **httpx** HTTP library) calls the app in-process as if it were a real server.
2. **Problem solved:** Proving the code does what it claims, automatically, after every change.
3. **Why needed:** Many parts are easy to get subtly wrong (label mapping, shifted-window masks, Dice on empty masks, HD95, uncrop).
4. **How used:** 48 tests in four files:
   - `test_data.py`: label mapping, region roundtrip, hierarchy, NIfTI loading and validation, crop/uncrop exactness, resampling, patient split reproducibility (339/73), context stacking at edges.
   - `test_models.py`: output shapes, window partition roundtrip, Swin feature pyramid shapes and shift settings, the shift mask, gradient flow into every parameter (for no TSA, text TSA, learned TSA), TSA output depends on text, attention rows sum to 1 and masked tokens get zero weight, loss values and numerical stability at logits of ±1e4, GPU augmentation properties, threaded loader order, seek+read equals full load.
   - `test_metrics_report.py`: Dice/IoU/precision/recall/specificity on known cubes, empty-mask convention, HD95 for a 3-voxel shift and with 2 mm spacing, aggregation, report numbers match the mask and contain no banned clinical words ("glioma", "grade", "diagnos", ...), JSON serialisability.
   - `test_api.py`: health/info, the full predict flow (report, Markdown, slice PNG, 416 out of range, mesh, download), missing modality 422, wrong extension 400, non-NIfTI gzip 400, upload limit 413, misaligned affine 422, malformed ids 404, nested regions.
   - Test data is **synthetic phantoms** (`tests/conftest.py`), clearly marked as never used for training or metrics. The API tests use a tiny, randomly initialised U-Net checkpoint, so they test the mechanics without the real model.
5. **Where:** `tests/`. Run with `python -m pytest -q tests`.
6. **If removed:** Regressions would go unnoticed.
7. **Alternatives:** Python's built-in `unittest`.
8. **Better or worse:** pytest is the standard in Python; fixtures like `phantom_files` and `tmp_path` make the tests short.

## 6.18 React 19

1. **What:** A JavaScript library for building user interfaces from **components**: functions that take inputs ("props") and return what should be on screen. When **state** changes (via `useState`), React re-renders the affected components.
2. **Problem solved:** Keeping a complex, interactive screen consistent with the data without manually updating the page.
3. **Why needed:** The viewer has many interacting controls (modality, plane, slice, opacity, region toggles, zoom, pan, view mode, tabs) that all affect what is drawn.
4. **How used:**
   - State in `App.tsx` (health, info, samples, result, report, status, tab) and `SliceViewer.tsx` (modality, axis, index, overlay, visible, opacity, zoom, pan, mode).
   - Effects (`useEffect`) to fetch data when something changes, for example fetch the report whenever `result` changes, or reload a slice image when `index` changes. A `live` flag ignores late responses after the component has moved on.
   - `useMemo` caches the coloured overlay; `useCallback` keeps handlers stable.
   - `lazy(() => import('./components/Mesh3D'))` plus `Suspense` loads the large Plotly library only when the 3D tab is opened.
   - `key={result.prediction_id}` resets the viewer completely for a new result.
5. **Where:** `frontend/src/`.
6. **If removed:** You would hand-manage the DOM; the code would be longer and more error-prone.
7. **Alternatives:**

| | React (chosen) | Plain JavaScript | Vue / Svelte |
|---|---|---|---|
| Model | Components + state | Manual DOM updates | Components + reactive state |
| Ecosystem | Largest, many examples | None needed | Smaller but good |
| Fit | Many interdependent controls handled cleanly | Becomes messy with this many controls | Equally capable; smaller hiring pool |

8. **Better or worse:** React is a safe, mainstream choice. Svelte would produce a smaller bundle; plain JS would be fine for a single static page but not for this viewer.

## 6.19 TypeScript

1. **What:** JavaScript with **types**: you declare the shape of data and the compiler checks it before the code runs.
2. **Problem solved:** Catching mistakes like reading `result.metric` instead of `result.metrics`.
3. **Why needed:** The frontend consumes many JSON shapes from the API.
4. **How used:** `api.ts` declares interfaces mirroring the backend responses: `Health`, `ModelInfo`, `PredictionResult`, `Report`, `RegionStats`, `Meshes`, plus types `Region`, `Modality`, `Axis`. `npm run build` runs `tsc -b` before `vite build`, so a type error fails the build.
5. **Where:** all `frontend/src/*.ts(x)`.
6. **If removed:** The app would still run as JavaScript, but API-shape mistakes would only show up at run time.
7. **Alternatives:** plain JavaScript; generating types from FastAPI's OpenAPI schema [[PROPOSED]], which would keep frontend and backend types automatically in sync.

## 6.20 Vite

1. **What:** A frontend build tool and development server.
2. **Problem solved:** In development it serves the app with instant reload; for production it bundles and minifies the code into static files in `dist/`.
3. **How used:** `npm run dev` (port 5173) and `npm run build`. `vite.config.ts` adds the React and Tailwind plugins and the `/api` proxy to `VITE_PROXY_TARGET` (default `http://localhost:8000`), stripping the `/api` prefix.
4. **Where:** `frontend/vite.config.ts`, `frontend/package.json`.
5. **If removed:** You would need another bundler (webpack) and a separate way to proxy the API in development.
6. **Alternatives:** webpack, Parcel, Next.js. Vite is faster to start and simpler to configure than webpack; Next.js adds server-side rendering that a single-page viewer does not need.

## 6.21 Tailwind CSS v4

1. **What:** A CSS framework of small utility classes (`rounded-xl`, `border-slate-800`, `text-sm`) that you combine directly in the markup.
2. **Problem solved:** Consistent styling without writing many custom CSS files.
3. **How used:** Classes throughout the TSX files. `src/index.css` defines a few reusable utilities with Tailwind v4's `@utility` syntax: `card`, `btn-base`, `btn-primary`, `btn-ghost`, `label`. (In v4, custom classes must be declared with `@utility` to be reusable with `@apply`.)
4. **If removed:** The app would work but look unstyled.
5. **Alternatives:** plain CSS, CSS modules, component libraries such as MUI. Tailwind keeps the styling next to the markup and the bundle small.

## 6.22 Plotly.js

1. **What:** A JavaScript charting library that includes interactive 3D plots.
2. **How used:** `Mesh3D.tsx` imports `plotly.js-dist-min` and calls `Plotly.react` with one `mesh3d` trace per visible region, coloured with the region colours and with opacities WT 0.18, TC 0.45, ET 0.9 so the inner regions show through. Axes are in millimetres with `aspectmode: 'data'`. `Plotly.purge` frees it when the component unmounts. Plotly is lazy-loaded because it is large.
3. **If removed:** No 3D tab.
4. **Alternatives:**

| | Plotly (chosen) | three.js | VTK.js | NiiVue |
|---|---|---|---|---|
| What | Charting lib with 3D meshes | General 3D engine | Scientific visualisation | Medical image viewer for the web |
| Effort | A few lines (`mesh3d`) | You build camera, lights, controls | Medium | Medium |
| Medical features | None | None | Volume rendering | Slices, overlays, volume rendering, NIfTI loading |
| Fit | Quick, interactive rotate/zoom | Overkill | Good but heavier | Strong alternative for a richer viewer |

5. **Better or worse:** Plotly was the fastest path to a working, rotatable 3D view. NiiVue could replace both the custom 2D canvas viewer and the 3D tab in a future version [[PROPOSED]].

## 6.23 Canvas API and OffscreenCanvas

1. **What:** The browser's `<canvas>` element lets JavaScript draw pixels directly. `OffscreenCanvas` is a canvas that is not on screen, used for pixel processing.
2. **Problem solved:** Drawing a slice with a coloured, adjustable overlay, with zoom and pan, quickly.
3. **How used (in `SliceViewer.tsx`):**
   - `loadBitmap` fetches a PNG and turns it into an `ImageBitmap`.
   - `colorize` draws the label PNG onto an `OffscreenCanvas`, reads the pixels with `getImageData`, and for each pixel checks its value: 1, 2 or 4 is WT; 1 or 4 is TC; 4 is ET. It writes the region colour with the chosen opacity, or makes the pixel transparent. Inner regions are applied last, so they are drawn on top.
   - The panel draws the base image, then the overlay, scaled by zoom and shifted by pan, with `imageSmoothingEnabled = false` so voxels stay sharp.
4. **Why this design:** Changing opacity or toggling a region needs **no new request**: the browser re-colours the label image it already has. Only changing the slice, plane or modality fetches new PNGs.
5. **Alternatives:** the server sends pre-coloured PNGs (a new request for every toggle); WebGL shaders (faster, more complex).

## 6.24 nginx

1. **What:** A fast, widely used web server and reverse proxy.
2. **How used:** In the frontend Docker image. `frontend/nginx.conf` serves the built React app from `/usr/share/nginx/html`, sends unknown paths to `index.html` (`try_files $uri /index.html`, needed for single-page apps), proxies `/api/` to `http://backend:8000/`, allows uploads up to 400 MB and waits up to 600 s for the backend.
3. **Alternatives:**

| | nginx (chosen, Docker) | Vite dev server (development) | FastAPI serving the static files |
|---|---|---|---|
| Purpose | Production static files + proxy | Fast reload while coding | One container only |
| Performance | Very high | Not meant for production | Acceptable for low traffic |
| Separation | Frontend and API scale and deploy separately | n/a | Coupled |

4. **Better or worse:** nginx is the standard production choice. Serving the frontend from FastAPI would save one container but mixes concerns.

## 6.25 Docker and Docker Compose

1. **What:** **Docker** packages an application with its exact dependencies into an **image**; a running image is a **container**. **Docker Compose** starts several containers together from one file.
2. **Problem solved:** "It works on my machine." Anyone with Docker can run the exact same environment.
3. **How used:**
   - `backend/Dockerfile`: `python:3.12-slim`, CPU PyTorch, the backend requirements, only `src/`, `backend/`, `configs/` copied in, a non-root `appuser`, environment defaults (`MODEL_CHECKPOINT=/models/model.pt`, `DEVICE=cpu`, ...), a `HEALTHCHECK` on `/health`, uvicorn with one worker.
   - `frontend/Dockerfile`: multi-stage build (Node builds, nginx serves).
   - `docker-compose.yml`: two services, model and samples mounted read-only, a named `results` volume, ports from `.env` (`BACKEND_PORT`, `FRONTEND_PORT`, defaults 8000/8080).
   - `.dockerignore` keeps `.venv`, data, `artifacts`, `tests` and notebooks out of the build context, so images stay small and private data is never copied in.
4. **If removed:** You can still run everything with a virtual environment and `npm run dev`, but setup depends on each machine.
5. **Comparison:**

| | Docker Compose | Bare-metal venv + npm |
|---|---|---|
| Setup on a new machine | Install Docker, one command | Install Python 3.12, Node, CUDA wheel, packages |
| Reproducibility | Exact | Depends on local versions |
| GPU | Needs a CUDA base image and `gpus: all` (documented, not implemented) | Uses the local GPU directly |
| Development speed | Rebuild needed after changes | Instant reload |

## 6.26 Git, GitHub and Kaggle

- **Git** records the history of the code. **GitHub** hosts the repository publicly: <https://github.com/dekuotaku123/multimodal-brain-tumor-segmentation>. `.gitignore` keeps out the virtual environment, raw data, the 21 GB cache, `.env`, `node_modules`, the large non-deployed checkpoints, demo samples and the video.
- **Kaggle Models** hosts the deployed weights with a model card and test results: <https://www.kaggle.com/models/dekuotaku/brain-tumor-swin-unet>. This separates large binary artifacts from code, and gives the weights a licence (CC BY-SA 4.0, matching the training data's share-alike terms).

## 6.27 Playwright and ffmpeg (demo video only)

- **Playwright** controls a headless Chromium browser from code. `scripts/demo/record.mjs` drives the real app at 1920x1080 (selects a sample, runs it, scrolls slices, rotates the 3D view, opens the report) and captures frames.
- **ffmpeg** encodes those frames into an H.264 MP4 (`scripts/demo/build_video.mjs`).
- Neither is part of the application. They only produced the demo video.

## 6.28 2D vs 2.5D vs 3D models (a technology choice that shapes everything)

| | 2D | 2.5D (chosen) | 3D |
|---|---|---|---|
| Input | One slice x 4 modalities = 4 channels | Slices z-1, z, z+1 x 4 = 12 channels | Whole volume or 3D patches |
| Through-plane context | None | ±1 slice | Full |
| GPU memory | Lowest | Almost the same as 2D | High (3D convolutions/attention) |
| Training samples | One per slice (many) | One per slice | Fewer, larger samples |
| Fit for a 6 GB laptop GPU | Yes | Yes | Hard; small patches only |

The project chose 2.5D: most of the benefit of neighbouring-slice context at essentially 2D cost. The full reasoning is Decision 3 in Part 7.

## 6.29 Summary table

| Technology | One-line reason it is here |
|---|---|
| Python | One language for data, model and API |
| PyTorch | Custom networks (Swin from scratch, TSA) and training |
| CUDA + bf16 | Fast training/inference in 6 GB of GPU memory |
| NumPy | All array maths on volumes |
| SciPy ndimage | Resampling, surfaces, distances (HD95), components, smoothing |
| nibabel | Read/write NIfTI with correct geometry |
| scikit-image | Marching cubes for 3D meshes |
| Pillow | PNG slices with exact label values |
| PyYAML | Experiment configs with inheritance |
| matplotlib | Result figures |
| transformers + BiomedBERT | One-off text embeddings for experiment E4 |
| FastAPI + uvicorn | Typed, validated HTTP API with docs |
| run_in_threadpool + Lock | Keep the server responsive; one model user at a time |
| pytest | 48 tests of maths, data and API |
| React + TypeScript | Typed, interactive viewer |
| Vite | Dev server with API proxy; production build |
| Tailwind | Consistent styling |
| Plotly | Rotatable 3D tumour surfaces |
| Canvas | Client-side overlay colouring, zoom, pan |
| nginx | Production static serving + proxy |
| Docker Compose | Reproducible two-container deployment |
| GitHub / Kaggle | Public code / public weights |
