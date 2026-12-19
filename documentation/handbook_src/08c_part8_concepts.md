## Concept 20: APIs and HTTP

### 1. Simple definition

An **API** (Application Programming Interface) is a set of rules for how one program asks another program to do something. A **web API** uses **HTTP**, the same protocol your browser uses to load websites. The **backend** is the program on the server that does the work (here: runs the model); the **frontend** is the part the user sees in the browser.

### 2. Real-world analogy

A restaurant: you (frontend) do not walk into the kitchen (backend). You give an order to the waiter using the menu (API). The menu says what you can order and how. The kitchen returns your dish (response) or tells you "we're out of that" (error code).

### 3. Why it exists

It separates concerns: the browser does not need PyTorch, and the model code does not need to know about buttons. Any client (the React app, a script, `curl`, the automatic docs page) can use the same API.

### 4. How it works internally

An HTTP **request** has:
- a **method**: `GET` (read something), `POST` (send something / trigger an action);
- a **path**: e.g. `/results/3fa2.../report`;
- optional **query parameters**: `?format=md`;
- **headers** (metadata) and an optional **body** (data).

An HTTP **response** has a **status code**, headers and a body. Status codes used in this project:

| Code | Meaning | Example in this project |
|---|---|---|
| 200 | OK | Successful prediction |
| 400 | Bad request | Not a `.nii`/`.nii.gz` file, corrupt gzip, not NIfTI |
| 404 | Not found | Unknown prediction ID or sample |
| 413 | Payload too large | Upload over `MAX_UPLOAD_MB` |
| 416 | Range not satisfiable | Slice index outside the volume |
| 422 | Unprocessable | Missing modality, misaligned scans, invalid labels |
| 503 | Service unavailable | Model failed to load |

**JSON** (JavaScript Object Notation) is the text format for structured data in responses (`{"status": "ok"}`). File uploads use **multipart/form-data**, a body format that can carry several files plus form fields in one request.

### 5. Why it matters in this project

The FastAPI backend is the only way the frontend reaches the model. Picking the right status codes lets the frontend show useful messages ("t2: affine differs from other modalities") instead of "something broke".

### 6. Where it is used in the codebase

`backend/app/main.py` (all routes), `frontend/src/api.ts` (the client side). Automatic interactive docs at `http://localhost:8000/docs`.

### 7. Example from this project

```python
# backend/app/main.py
@app.post("/predict")
async def predict(
    t1: Optional[UploadFile] = File(None, description="T1 NIfTI"),
    t1ce: Optional[UploadFile] = File(None, description="T1 contrast-enhanced NIfTI"),
    t2: Optional[UploadFile] = File(None, description="T2 NIfTI"),
    flair: Optional[UploadFile] = File(None, description="FLAIR NIfTI"),
    image4d: Optional[UploadFile] = File(None, description="Alternative: ..."),
    label: Optional[UploadFile] = File(None, description="Optional ground-truth ..."),
    label_convention: Literal["brats", "msd"] = Form("brats"),
):
```

FastAPI reads these type hints: `UploadFile` + `File(...)` means "a file part of a multipart body"; `Literal["brats", "msd"]` means any other value is automatically rejected with 422.

### 8. Common interview questions

- **GET vs POST?** GET reads without side effects; POST sends data or triggers work (here: running a prediction that creates a result).
- **422 vs 400 in your API?** 400 = the file itself is unreadable/not NIfTI; 422 = readable but semantically invalid (missing modality, misaligned).
- **How are files sent?** As multipart/form-data parts named `t1`, `t1ce`, `t2`, `flair` (or `image4d`), plus an optional `label`.

---

## Concept 21: REST resource design in this API

### 1. Simple definition

**REST** is a style of API design where the server exposes **resources** (things) at URLs, and standard HTTP methods act on them. Here the main resource is a **prediction result**, identified by an ID.

### 2. Real-world analogy

A dry cleaner gives you a ticket number when you drop off clothes (POST). Later, you use the ticket to fetch the clothes, or to ask about them (GET with the ID). The ticket number is the resource ID.

### 3. Why it exists

Predictable URLs make an API easy to use and to cache. Creating a result once and then reading its parts by ID avoids re-running the model for every view.

### 4. How it works internally

The flow is "create once, read many":

| Method + path | Purpose |
|---|---|
| `POST /predict` | Create a prediction from uploads; returns `prediction_id` |
| `POST /predict/sample/{name}` | Create a prediction from a bundled case |
| `GET /results/{id}` | Summary JSON |
| `GET /results/{id}/report[?format=md]` | Report (JSON or Markdown) |
| `GET /results/{id}/slice/{layer}/{axis}/{index}.png` | One 2D slice image |
| `GET /results/{id}/mesh?source=pred` | 3D surfaces |
| `GET /results/{id}/download/prediction_seg.nii.gz` | Segmentation file |
| `GET /health`, `GET /model/info`, `GET /samples` | Service information |

The ID is `uuid.uuid4().hex`: 32 random hexadecimal characters, practically impossible to guess or collide.

Pragmatic deviations [[INFERRED]]: `/predict` is an action-style name rather than `POST /results`, and `/predict/sample/{name}` is a convenience. These are common and readable; strict REST purists would name them differently.

### 5. Why it matters in this project

The frontend asks for one slice PNG at a time as the user scrolls, instead of downloading the whole 3D volume. That keeps the browser light.

### 6. Where it is used in the codebase

`backend/app/main.py` (route definitions), `backend/app/service.py` (`result`, `report`, `slice_png`, `meshes`, `result_dir`), `frontend/src/api.ts` (`api.result`, `api.report`, `api.sliceUrl`, `api.meshes`, `api.downloadUrl`).

### 7. Example from this project

```python
# backend/app/service.py
def valid_id(pid: str) -> bool:
    return len(pid) == 32 and set(pid) <= ID_CHARS   # only 0-9a-f
```

Before any file access, the ID must be exactly 32 lowercase hex characters. A path like `../../etc` can therefore never reach the filesystem; the test `test_unknown_and_malformed_ids` checks this.

### 8. Common interview questions

- **Why return an ID instead of all the images in one response?** The result is large; clients fetch only what they display, when they display it.
- **Why validate the ID format?** To prevent path traversal: the ID becomes a folder name.
- **Is your API RESTful?** Mostly resource-oriented (`/results/{id}/...`), with action-style `POST /predict` for clarity.

---

## Concept 22: Frontend-backend communication (fetch, proxy, CORS)

### 1. Simple definition

The browser app calls the backend with **fetch** (a built-in JavaScript function for HTTP requests). A **proxy** is a server in the middle that forwards requests. **CORS** (Cross-Origin Resource Sharing) is a browser security rule that controls whether a web page from one address may call an API at another address.

### 2. Real-world analogy

The receptionist (proxy) at a building forwards your request to the right office, so you only ever talk to the front desk. CORS is the building's rule about which visitors' companies are allowed to send requests directly to an office.

### 3. Why it exists

Browsers treat `http://localhost:5173` and `http://localhost:8000` as different **origins** (different port = different origin). By default, they block a page from reading responses from another origin unless that server explicitly allows it (CORS headers). A proxy avoids the problem entirely by making the API appear on the same origin as the page.

### 4. How it works internally

In this project the frontend always calls relative URLs starting with `/api`:

- **Development**: the Vite dev server (port 5173) serves the React app and forwards `/api/...` to FastAPI (port 8000), removing the `/api` prefix (`vite.config.ts`).
- **Docker**: nginx (port 80 in the container, 8080 on the host) serves the built app and forwards `/api/` to `http://backend:8000/` (`frontend/nginx.conf`).

So the browser only ever sees one origin. The comment in `vite.config.ts` gives one more reason: *"same-origin, so canvas pixel access works"*. The slice viewer reads pixel values from label PNGs with `getImageData`; browsers forbid that for images loaded from a different origin without CORS ("tainted canvas").

CORS middleware is still configured in FastAPI (`CORS_ORIGINS`, default `http://localhost:5173,http://localhost:8080`) for direct access.

### 5. Why it matters in this project

"Frontend cannot reach backend" is the most common setup problem. Knowing that requests go browser → `/api` → proxy → FastAPI tells you where to look: is the backend running, and is the proxy target port right (`VITE_PROXY_TARGET`, default `http://localhost:8000`)?

### 6. Where it is used in the codebase

`frontend/src/api.ts` (`API_BASE = import.meta.env.VITE_API_BASE ?? '/api'`, `req`), `frontend/vite.config.ts`, `frontend/nginx.conf`, `backend/app/main.py` (`CORSMiddleware`), `backend/app/config.py` (`cors_origins`).

### 7. Example from this project

```typescript
// frontend/src/api.ts
async function req<T>(path: string, init?: RequestInit): Promise<T> {
  let r: Response
  try {
    r = await fetch(`${API_BASE}${path}`, init)
  } catch {
    throw new Error(`Cannot reach the backend at ${API_BASE}. ` +
      'Is the FastAPI server running?')
  }
  if (!r.ok) {
    let msg = `${r.status} ${r.statusText}`
    try {
      const body = await r.json()
      if (body?.detail) msg = typeof body.detail === 'string'
        ? body.detail : JSON.stringify(body.detail)
    } catch { /* non-JSON error */ }
    throw new Error(msg)
  }
  return r.json() as Promise<T>
}
```

(Line breaks added for width.) Network failures and HTTP errors both become readable `Error` messages, using FastAPI's `detail` field when present.

### 8. Common interview questions

- **Why a proxy instead of calling port 8000 directly?** Same origin: no CORS issues and canvas pixel reads are allowed.
- **What is an origin?** Scheme + host + port.
- **Where do you change the backend address in development?** `VITE_PROXY_TARGET` for the Vite proxy.

---

## Concept 23: Asynchronous execution in FastAPI

### 1. Simple definition

**Asynchronous** code can pause while waiting (for example for network data) and let the same thread do other work meanwhile. In Python this uses `async def` and `await`. The **event loop** is the scheduler that switches between waiting tasks.

### 2. Real-world analogy

A single waiter (event loop) takes an order, hands it to the kitchen, and serves other tables while the food cooks, instead of standing at the kitchen door. But if the waiter personally starts cooking a 10-minute dish (blocking work), no other table gets served. So heavy cooking must be handed to the kitchen staff (a thread pool).

### 3. Why it exists

Web servers spend much time waiting for slow clients to send data. Async lets one process serve many connections efficiently.

### 4. How it works internally

- In an `async def` endpoint, `await upload.read(2**20)` gives control back to the event loop while the next 1 MB chunk of the upload arrives.
- **CPU-heavy** work (parsing NIfTI, preprocessing, running the model) does not "wait"; it computes. If it ran directly inside the async function, the event loop would freeze: `/health` checks, slice requests from other tabs, everything would stall until the prediction finished.
- `run_in_threadpool(fn, ...)` (from Starlette, FastAPI's foundation) runs `fn` in a worker thread and `await`s the result, so the event loop stays free.
- Endpoints declared with plain `def` (like `/health`, `/results/{id}`) are automatically run in the thread pool by FastAPI.

### 5. Why it matters in this project

A prediction takes seconds (GPU) to tens of seconds (CPU). Without the thread pool, the whole API would be unresponsive during that time. With it, the server keeps answering lighter requests.

### 6. Where it is used in the codebase

`backend/app/main.py`: `_save_upload` (`await upload.read`), `predict` and `predict_sample` (`await run_in_threadpool(loader)`, `await run_in_threadpool(service.run, ...)`), `lifespan` (async startup).

### 7. Example from this project

```python
# backend/app/main.py, predict
try:
    vols, aff, zooms, lab = await run_in_threadpool(loader)
    return await run_in_threadpool(service.run, vols, aff, zooms, lab,
                                   label_convention, "upload")
except (ValidationError, ValueError) as e:
    raise HTTPException(422, f"Invalid input: {e}")
```

What if we did not use it? Calling `service.run(...)` directly in the `async def` would block the event loop for the whole inference, so concurrent requests would queue behind it with no response at all.

### 8. Common interview questions

- **Why `async def` for `/predict`?** To stream uploads with `await upload.read` without blocking.
- **Then why `run_in_threadpool`?** Model inference is CPU/GPU-bound; it must leave the event loop.
- **Does async make inference faster?** No; it keeps the server responsive while inference runs.

---

## Concept 24: Concurrency and locks

### 1. Simple definition

**Concurrency** means several tasks are in progress at the same time. A **lock** makes sure only one of them enters a particular section of code at a time. A **thread pool** is a fixed group of threads that run submitted tasks.

### 2. Real-world analogy

A single-occupancy bathroom with a lock: many people can be in the building at once, but only one can be inside. The others wait their turn.

### 3. Why it exists

Some resources cannot be shared safely, or sharing them is wasteful. Two predictions on one 6 GB GPU at the same time could run out of memory or simply slow each other down.

### 4. How it works internally

**Backend** [[IMPLEMENTED]]:
- `InferenceService` creates `self._lock = threading.Lock()`. Only `self.predictor.predict(...)` runs inside `with self._lock:`; other requests' preprocessing of labels, saving files and report building happen outside it.
- Uvicorn runs with `--workers 1` in Docker, so there is one model in memory.

**Training data loading** [[IMPLEMENTED]]:
- `ThreadedBatchLoader` uses a `ThreadPoolExecutor` with 8 threads (`loader_threads: 8`) to read and assemble batches while the GPU trains on the current one, keeping up to 8 batches prefetched.

**The GIL**: CPython's Global Interpreter Lock lets only one thread run Python bytecode at a time. Threads still help here because the slow parts release the GIL: file reads, NumPy copies and GPU work. The earlier alternative, separate worker processes, cost ~1.7 GB RAM each on Windows (each re-imports PyTorch), which caused out-of-memory kills; threads share memory.

### 5. Why it matters in this project

Two simultaneous `/predict` requests are both accepted, but their model runs are serialised by the lock. Each gets its own `uuid4` ID and its own folder, so their results never mix.

### 6. Where it is used in the codebase

`backend/app/service.py` (`_lock`, `run`), `backend/Dockerfile` (`--workers 1`), `src/data/dataset.py` (`ThreadedBatchLoader`), `configs/base.yaml` (`loader: threads`, `loader_threads: 8`).

### 7. Example from this project

```python
# src/data/dataset.py, ThreadedBatchLoader.__iter__
with ThreadPoolExecutor(self.threads) as ex:
    q = deque()
    for b in batches:
        q.append(ex.submit(self._batch, b))
        if len(q) >= self.prefetch:
            yield q.popleft().result()
    while q:
        yield q.popleft().result()
```

Batches are yielded in order (first in, first out), so training sees the same order as `epoch_indices`; the test `test_threaded_loader_matches_order` checks this.

### 8. Common interview questions

- **What happens if two predictions arrive at once?** Both are accepted; inference runs one at a time behind a lock; results go to separate ID folders.
- **Why threads despite the GIL?** I/O and NumPy/GPU work release the GIL; processes cost too much RAM on Windows.
- **What does the lock not protect?** Pruning old results (`_prune`) runs outside the lock; a very unlucky timing could delete an old result while it is being read [[INFERRED]] — acceptable for a demo.

---

## Concept 25: Caching

### 1. Simple definition

A **cache** keeps the result of an expensive computation so the next request for the same thing is fast.

### 2. Real-world analogy

Writing a phone number on a sticky note after looking it up once, instead of searching the phone book every time.

### 3. Why it exists

Some results are requested many times but rarely change.

### 4. How it works internally

The project uses four small caches, all [[IMPLEMENTED]]:

| Cache | What is cached | Where |
|---|---|---|
| Mesh JSON | Marching-cubes 3D surfaces per prediction and source | `service.meshes` writes `mesh_pred.json` / `mesh_gt.json` |
| HTTP cache header | Slice PNGs can be reused by the browser for 1 hour | `Cache-Control: max-age=3600` in `get_slice` |
| `.npy` header cache | Shape, dtype and data offset of each cache file | `SliceDataset._header` (`self._mm` dict) |
| Shift mask | The Swin attention mask per (H, W, device) | `SwinBlock._mask_cache` |

Plus the biggest one: the **model itself** is loaded once at startup (`lifespan` → `service.load()`) and kept in memory, instead of loading 26.8 MB of weights per request.

There is no shared cache server (like Redis). It is not needed for a single-process demo.

### 5. Why it matters in this project

Marching cubes on a 240×240×155 mask takes noticeable time; caching makes the second visit to the 3D tab instant. Slice PNGs are immutable once a result exists, so browser caching is safe.

### 6. Where it is used in the codebase

`backend/app/service.py` (`meshes`), `backend/app/main.py` (`get_slice` header, `lifespan`), `src/data/dataset.py` (`_header`), `src/models/swin.py` (`_shift_mask`).

### 7. Example from this project

```python
# backend/app/service.py, meshes
cache = d / f"mesh_{source}.json"
if cache.exists():
    return json.loads(cache.read_text())
# ... compute with region_mesh(...) ...
cache.write_text(json.dumps(out))
```

### 8. Common interview questions

- **When is a cache invalid here?** Never during a result's life: results are immutable; the folder is deleted as a whole by pruning.
- **Why `max-age=3600` on slices?** The same slice of the same result never changes.
- **Would you add Redis?** Only with multiple server processes that need to share results [[PROPOSED]].

---

## Concept 26: Input validation and error handling

### 1. Simple definition

**Validation** checks that input is acceptable before using it. **Error handling** decides what happens when something goes wrong: which message, which status code, and how to stay running.

### 2. Real-world analogy

Airport security checks happen in layers: ticket at the door, passport at the counter, bag scan at security. Each layer catches different problems, and a rejected passenger gets a specific reason.

### 3. Why it exists

Medical image files are large and easy to mix up (wrong modality, wrong patient, not registered). Garbage input produces confident-looking garbage output, which is dangerous. Failing early with a clear message is far better.

### 4. How it works internally

Validation happens in layers, from cheapest to most expensive:

1. **Request shape** (`main.py`): all four modalities or one `image4d`, not both, else 422. `label_convention` must be `brats` or `msd` (FastAPI `Literal`).
2. **File-level** (`_save_upload`): extension `.nii`/`.nii.gz` (400); streamed with a size limit (413); gzip magic bytes (400); NIfTI header size 348/540 (400). Files are saved under server-chosen names (`t1.nii.gz`), never the user's file name.
3. **Volume-level** (`load_separate_modalities`, `validate_volumes`): 3D shape, equal shapes, equal affines, minimum size, finite values, non-constant, label shape (422 via `ValidationError`).
4. **Content-level** (`preprocess_case`): brain mask must have at least 1000 voxels ("is the input skull-stripped MRI?").
5. **Labels** (`service.run`): `msd_to_brats` / `validate_brats_labels` reject unexpected label values.

Error mapping in `/predict`: `ValidationError`/`ValueError` → 422, `RuntimeError` (model not loaded) → 503, any other exception while reading files → 400 with the exception type. Temporary upload files are always removed in `finally`.

**Graceful degradation**: if the model file is missing or broken at startup, `service.load` catches the exception and stores it in `load_error`; the API still starts, `/health` reports `"status": "degraded"` with the error, and predictions return 503. The frontend shows "Model not loaded: ...".

### 5. Why it matters in this project

It protects against the two most likely real-world mistakes: non-registered modalities and files that are not MRI at all. It also gives the user a precise reason.

### 6. Where it is used in the codebase

`backend/app/main.py` (`_save_upload`, `predict`, `get_slice` 416), `src/data/preprocess.py` (`ValidationError` and checks), `src/data/labels.py`, `backend/app/service.py` (`load`, `run`), `frontend/src/api.ts` (`req` error messages). Tests: `test_missing_modality_rejected`, `test_wrong_extension_rejected`, `test_non_nifti_content_rejected`, `test_upload_limit`, `test_misaligned_rejected`, plus data tests.

### 7. Example from this project

```python
# src/data/preprocess.py, validate_volumes (part)
for m, v in vols.items():
    if not np.isfinite(v).all():
        raise ValidationError(f"{m}: contains NaN/Inf")
    if v.max() == v.min():
        raise ValidationError(f"{m}: constant volume (empty or wrong file?)")
```

`ValidationError` subclasses `ValueError`, so callers can catch it specifically or generally.

### 8. Common interview questions

- **What stops a user uploading a 5 GB file?** Streaming with a running byte count; above `MAX_UPLOAD_MB` (200 by default) the request is rejected with 413.
- **What if the model fails to load?** The API stays up in a degraded state; `/health` reports why; predictions return 503.
- **What validation is missing?** No check that the image is actually a brain MRI of the right modality (a T2 uploaded as FLAIR passes) [[PROPOSED]]: e.g. intensity-profile sanity checks.

---

## Concept 27: Object-oriented design and composition in this code

### 1. Simple definition

**Object-oriented programming (OOP)** groups data and the functions that work on it into **classes**. An **object** is one instance of a class. **Inheritance** means a class extends another. **Composition** means a class is built from other objects it holds.

### 2. Real-world analogy

A car (object) is composed of an engine, wheels and seats (other objects). A "sports car" class inherits everything from "car" and changes a few details.

### 3. Why it exists

It keeps related state and behaviour together and lets complex things be assembled from simple, testable parts.

### 4. How it works internally

The project mixes plain functions (most of `src/data`, `metrics`, `report`) with classes where state is needed:

| Class | Kind | Holds |
|---|---|---|
| `nn.Module` subclasses (`ConvBlock`, `SwinBlock`, `SwinEncoder`, `SwinUNet`, `TextSpatialAttention`, ...) | Inheritance from PyTorch | Weights; a `forward` method |
| `SwinUNet` | Composition | stem, `SwinEncoder`, optional `TextSpatialAttention`, `UpBlock`s |
| `Predictor` | Composition | loaded model, config, device, threshold |
| `InferenceService` | Composition | settings, `Predictor`, lock, load error |
| `Settings` | Plain class | values read from environment variables |
| `CaseMeta` | `@dataclass` | crop offsets, shape, spacing (with `to_dict`) |
| `Trainer` | Composition | model, optimiser, scheduler, datasets, state |
| `ValidationError(ValueError)` | Exception subclass | error type for invalid input |

PyTorch's `nn.Module` uses inheritance in a useful way: any module assigned as an attribute is automatically registered, so `model.parameters()`, `.to(device)`, `.state_dict()` and `.eval()` work recursively through the whole composed tree.

### 5. Why it matters in this project

The same `SwinUNet` class implements E2–E5 by composition switches (`tsa=None/'text'/'learned'`), and `build_model` is a small **factory function** that picks the class from the config. The backend wraps the ML code (`Predictor`) instead of mixing PyTorch into route handlers.

### 6. Where it is used in the codebase

`src/models/*.py`, `src/attention/text_spatial.py`, `src/inference/predictor.py`, `backend/app/service.py`, `backend/app/config.py`, `src/data/preprocess.py` (`CaseMeta`, `ValidationError`), `src/training/trainer.py`.

### 7. Example from this project

```python
# src/data/preprocess.py
@dataclass
class CaseMeta:
    case_id: str
    orig_shape: tuple  # (X, Y, Z)
    spacing: tuple
    orientation: str
    y0: int  # crop offsets in original grid
    x0: int
    z_min: int  # first kept axial slice (inclusive)
    z_max: int  # last kept axial slice (exclusive)
    brain_voxels: int
    resampled: bool
```

A `@dataclass` auto-generates the constructor and readable printing; `asdict` turns it into JSON-ready data. It carries everything `uncrop` needs to paste a prediction back.

### 8. Common interview questions

- **Where do you use inheritance?** PyTorch modules and the custom exception; elsewhere composition.
- **What is `build_model`?** A factory that turns a config dict into the right model object.
- **Why a dataclass for `CaseMeta`?** A typed, self-documenting record with free serialisation.

---

## Concept 28: Dependency injection (and what this project does instead)

### 1. Simple definition

**Dependency injection (DI)** means a component receives the things it depends on (database, model, settings) from the outside, instead of creating or importing them itself. This makes it easy to swap them, for example with fakes in tests.

### 2. Real-world analogy

A coffee machine that accepts any capsule you insert (injected) versus one with a built-in, welded-shut coffee tank (hard-wired).

### 3. Why it exists

To decouple code from specific implementations and make testing and reconfiguration easy.

### 4. How it works internally

FastAPI has a built-in DI system (`Depends(...)`): an endpoint declares a parameter like `service: InferenceService = Depends(get_service)`, and tests can override `get_service`.

**This project does not use `Depends`** [[IMPLEMENTED]]. Instead:
- `backend/app/config.py` creates a module-level `settings = Settings()` from environment variables;
- `backend/app/main.py` creates a module-level `service = InferenceService(settings)` and endpoints use it directly.

It is still configurable: everything comes from environment variables (`MODEL_CHECKPOINT`, `RESULTS_DIR`, `DEVICE`, ...). The API tests set those variables and then `importlib.reload` the three modules so that new singletons are built with the test configuration (a tiny random model, temporary folders).

There is a small form of constructor injection: `InferenceService(settings)` receives its settings object, and `Predictor(ckpt_path, device)` receives its checkpoint path.

### 5. Why it matters in this project

An interviewer may ask "how do you test your API without the real model?" The honest answer is: environment variables + module reload, not DI.

### 6. Where it is used in the codebase

`backend/app/config.py`, `backend/app/main.py` (top-level `service`), `tests/test_api.py` (`client` fixture).

### 7. Example from this project

```python
# tests/test_api.py, client fixture (part)
os.environ.update(MODEL_CHECKPOINT=str(tmp / "m.pt"), RESULTS_DIR=str(tmp / "res"),
                  DEVICE="cpu", MAX_UPLOAD_MB="5", SAMPLES_DIR=str(tmp / "samples"))
import backend.app.config as c
importlib.reload(c)
import backend.app.service as s
importlib.reload(s)
import backend.app.main as m
importlib.reload(m)
```

Refactor [[PROPOSED]]: add `def get_service(): return service`, use `service: InferenceService = Depends(get_service)` in endpoints, and in tests use `app.dependency_overrides[get_service] = lambda: FakeService()`. Benefits: no module reloading, easy fakes, cleaner multi-model setups.

### 8. Common interview questions

- **Do you use DI?** Not FastAPI's `Depends`; configuration is injected via environment variables into module-level singletons.
- **How would you add it?** A provider function plus `Depends`, overridden in tests.
- **Downside of the singleton approach?** Tests must reload modules; harder to run two configurations in one process.

---

## Concept 29: Configuration management (YAML deep-merge and environment variables)

### 1. Simple definition

**Configuration** is the set of values that control a program's behaviour without changing its code (learning rate, model size, file paths, ports).

### 2. Real-world analogy

A recipe card with a base recipe and small "variation" cards that change only a few ingredients ("use dark chocolate instead").

### 3. Why it exists

Experiments differ in a few settings; copying the whole configuration for each one invites mistakes. Deployment environments differ in paths and ports.

### 4. How it works internally

**Training configs** [[IMPLEMENTED]]:
- `configs/base.yaml` holds shared defaults.
- Each experiment file (`e1_unet.yaml`, ..., `e5_swin_tsa_learned.yaml`) holds only differences: `name`, `model`, `loss`.
- `load_config` **deep-merges** them: nested dictionaries are merged key by key, not replaced.
- Command-line overrides like `-o train.epochs=2` set any nested key; values are parsed by YAML (so `2` becomes an int).
- The final config is saved as `config.json` in the experiment folder and inside every checkpoint, so a checkpoint is self-describing.

**Service configuration** [[IMPLEMENTED]]: environment variables read by `Settings` (`MODEL_CHECKPOINT`, `RESULTS_DIR`, `SAMPLES_DIR`, `DEVICE`, `MAX_UPLOAD_MB`, `CORS_ORIGINS`, `MAX_RESULTS`) with defaults. Docker Compose reads them from `.env` (`env_file: .env`); `.env.example` documents them. No secrets are needed.

### 5. Why it matters in this project

It guarantees all experiments share identical training settings, and that the same backend code runs locally, in tests and in Docker.

### 6. Where it is used in the codebase

`src/training/config.py` (`deep_merge`, `load_config`), `configs/`, `scripts/train.py` (`-o`), `backend/app/config.py`, `.env.example`, `docker-compose.yml`.

### 7. Example from this project

```python
# src/training/config.py
def deep_merge(a, b):
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = deep_merge(out[k], v) \
            if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out
```

E3's config is just three lines on top of `base.yaml`: its name, the Swin-UNet model settings and `loss: {name: dice_focal, ...}`.

### 8. Common interview questions

- **How do two experiments differ in your configs?** Only `model` and/or `loss`; all training settings come from `base.yaml`.
- **How do you change one setting for a quick test?** `python scripts/train.py configs/e3_swin_dicefocal.yaml -o train.epochs=2`.
- **Where is the backend configured?** Environment variables, `.env` for Docker.

---

## Concept 30: Testing (unit, integration, synthetic phantoms)

### 1. Simple definition

**Automated tests** are small programs that run your code with known inputs and check the outputs. **Unit tests** check one function. **Integration tests** check several parts working together (here: the real FastAPI app with real files).

### 2. Real-world analogy

A car factory tests each part (unit tests: does the brake pad have the right thickness?) and then the assembled car on a test track (integration test).

### 3. Why it exists

To catch mistakes early and to change code without fear of silently breaking something.

### 4. How it works internally

The project uses **pytest**: 48 tests in 4 files, all passing (`python -m pytest -q tests`).

- **`conftest.py`** builds a synthetic **phantom**: an ellipsoid "brain" with noise and three nested spheres as "tumour" labels 2, 1, 4. A comment states it is used only to test code mechanics, never as patient data or for any metric. This means tests run in seconds **without downloading the dataset**.
- **`test_data.py`**: label mapping, region round-trip, hierarchy, validation errors (missing modality, misaligned affine, shape mismatch, constant volume), 4D loading order, preprocess + uncrop round-trip with zero tumour loss, resampling, split reproducibility (339/73), context-stack edges.
- **`test_models.py`**: output shapes, window round-trip, Swin feature pyramid and shift settings, shift mask, **gradient reaches every parameter** (for no-TSA, text and learned), TSA output depends on text, attention rows sum to 1 and masked tokens get 0, SDPA equals explicit attention, loss values and stability, GPU augmentation correctness, threaded loader order, seek+read equals full load.
- **`test_metrics_report.py`**: Dice/IoU/precision/recall/specificity on cubes with known answers, empty handling, HD95 on shifted cubes, aggregation, report grounding (voxel counts, banned clinical words like "diagnos", "grade"), JSON serialisability.
- **`test_api.py`** (integration): uses FastAPI's `TestClient` with a tiny random U-Net checkpoint; full flow (predict → result → report JSON and Markdown → slice PNG → 416 for bad index → mesh → download), and rejection cases (missing modality, wrong extension, non-NIfTI content, size limit, misaligned, malformed IDs), and nested regions.

There are no browser end-to-end tests in the suite; the UI was checked by driving the real app in a headless browser for the demo recording.

### 5. Why it matters in this project

Several real bugs were caught by tests (for example numpy integers that JSON could not serialise; a report where TC came out larger than WT before hierarchy enforcement existed — now locked in by `test_predicted_regions_are_nested`).

### 6. Where it is used in the codebase

`tests/conftest.py`, `tests/test_data.py`, `tests/test_models.py`, `tests/test_metrics_report.py`, `tests/test_api.py`.

### 7. Example from this project

```python
# tests/test_models.py
@pytest.mark.parametrize("tsa", [None, "text", "learned"])
def test_gradient_flow(tsa):
    m = small_swin(tsa=tsa, text_embeddings=TXT if tsa == "text" else None,
                   n_learned_tokens=40)
    x = torch.randn(2, 12, 96, 96)
    y = (torch.rand(2, 3, 96, 96) > 0.7).float()
    loss, _ = DiceFocalLoss()(m(x), y)
    loss.backward()
    no_grad = [n for n, p in m.named_parameters()
               if p.requires_grad and (p.grad is None or p.grad.abs().sum() == 0)]
    assert not no_grad, no_grad
```

This catches "dead" layers: a module that is defined but accidentally not connected in `forward` would have no gradient.

### 8. Common interview questions

- **How do you test without patient data?** Synthetic phantoms with known geometry; they test mechanics, not accuracy.
- **What is an integration test in your project?** `TestClient` against the real FastAPI app with real NIfTI files and a tiny model.
- **How do you test a model?** Shapes, gradient flow, invariants (attention sums to 1, masking), equivalence of two code paths.

---

## Concept 31: Docker and deployment

### 1. Simple definition

**Docker** packages a program with everything it needs (operating-system libraries, Python, packages) into an **image**. A running image is a **container**. **Docker Compose** starts several containers together from one file. A **volume** is storage that lives outside a container. A **reverse proxy** receives requests and forwards them to the right internal service.

### 2. Real-world analogy

A shipping container: whatever is inside, every ship and crane handles it the same way. You do not care what kind of ship carries it; it arrives intact.

### 3. Why it exists

"It works on my machine" is a real problem: different Python versions, missing libraries, different OS. A container runs the same everywhere Docker runs.

### 4. How it works internally

`docker-compose.yml` defines two services:

- **backend**: built from `backend/Dockerfile`:
  - base `python:3.12-slim`; installs **CPU-only** PyTorch, then `backend/requirements.txt`;
  - copies only `src/`, `backend/`, `configs/` (the `.dockerignore` excludes data, frontend, tests, artifacts);
  - creates and switches to a **non-root user** `appuser` (security: a compromised process cannot modify the system);
  - `HEALTHCHECK` calls `/health` every 30 s;
  - runs `uvicorn ... --workers 1`.
  - Volumes: the model directory is mounted **read-only** at `/models` (so weights are never baked into the image), samples read-only at `/data/samples`, and a named volume `results` at `/data/results` (results survive container restarts).
- **frontend**: a **multi-stage build**: stage 1 (`node:22-alpine`) runs `npm ci` and `npm run build`; stage 2 (`nginx:1.27-alpine`) only contains the built static files and `nginx.conf`. The final image does not contain Node or source code.
  - nginx serves the app and proxies `/api/` to `http://backend:8000/` (Compose provides internal DNS: the service name `backend` resolves to the backend container). `client_max_body_size 400m` allows large uploads; timeouts of 600 s allow slow CPU inference.

Ports come from `.env` (`BACKEND_PORT`, default 8000; `FRONTEND_PORT`, default 8080).

![Figure: Docker Compose deployment](ARCHITECTURE_DIAGRAMS/d14_docker.mmd)

The diagram shows the browser reaching the nginx container on the frontend port; nginx forwards API calls over Compose's internal network to the backend container. The backend reads the model and samples from read-only host folders and writes results to a named Docker volume. Optionally, the API's own port is published too, for direct access to `/docs`.

### 5. Why it matters in this project

The whole app starts with `docker compose up --build`; it was built and tested end to end (health, sample prediction, real NIfTI upload through nginx, slices, mesh, report all returned 200; about 11 s CPU inference per volume).

### 6. Where it is used in the codebase

`docker-compose.yml`, `backend/Dockerfile`, `frontend/Dockerfile`, `frontend/nginx.conf`, `.dockerignore`, `.env.example`.

### 7. Example from this project

```text
# backend/Dockerfile (part)
RUN useradd -m appuser && mkdir -p /data/results /models && chown -R appuser /data
USER appuser
ENV MODEL_CHECKPOINT=/models/model.pt RESULTS_DIR=/data/results \
    SAMPLES_DIR=/data/samples DEVICE=cpu
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s CMD python -c \
  "import urllib.request;urllib.request.urlopen('http://localhost:8000/health')"
```

(Line continuations added for width.)

### 8. Common interview questions

- **Why mount the model instead of copying it into the image?** Swap models without rebuilding; keeps weights out of the image.
- **Why a multi-stage frontend build?** The final image only has nginx and static files: small and no build tools.
- **Why CPU in Docker?** Portable to any host; a GPU image is documented (CUDA base, cu128 wheel, `gpus: all`).
- **Why one worker?** One model copy in memory and inference serialised anyway.

---

## Concepts this project does NOT use (and what to say if asked)

Interviewers often ask generic backend questions. Answer honestly: say what the project does instead, and how you would add the missing piece if requirements demanded it.

**Databases and transactions.** A database stores structured data and guarantees, through **transactions**, that a group of changes either fully happens or not at all. This project has **no database** [[IMPLEMENTED]] (files only). Each prediction is a folder named by its ID under `RESULTS_DIR`, containing `.npy`, `.json` and NIfTI files. Results are written once and never updated, there is no multi-user data and no querying, so a database would add complexity without benefit. The closest thing to a transaction is the training checkpoint write: `last.pt.tmp` is written first and then atomically renamed to `last.pt`, so a crash never leaves a half-written checkpoint. To add a database [[PROPOSED]]: PostgreSQL with a `predictions` table (id, created_at, user_id, status, metrics JSON, file locations), with the large arrays kept in object storage (e.g. S3), once you need history, search or users.

**Authentication and authorization.** Authentication answers "who are you?" (login), authorization answers "what may you do?". The project has **neither** [[IMPLEMENTED]] (none); anyone who can reach the API can upload and view results. That is acceptable only for a local research demo; the random 32-hex IDs make results hard to guess but are not access control. To add it [[PROPOSED]]: an identity provider with OAuth2/OIDC tokens checked by a FastAPI dependency, results linked to a user, HTTPS everywhere, audit logs, and — because these are medical images — de-identification and compliance requirements (e.g. HIPAA/GDPR).

**Background job queues.** In many systems, a long task is put on a queue (Celery, RQ, a cloud queue) and processed by separate workers, while the API immediately returns a job ID. Here, inference runs **inside the request** (in a thread, behind a lock) and the client waits for the result [[IMPLEMENTED]]. That is fine at seconds-to-tens-of-seconds latency and one user. With many users [[PROPOSED]]: `POST /predict` would store the inputs, enqueue a job and return `202 Accepted` with an ID; GPU workers would process the queue; the client would poll `GET /results/{id}` or receive a WebSocket/server-sent event when done.

**LLM agents and prompt engineering.** Many current "AI" projects call a large language model with carefully written prompts, sometimes in multi-step agent workflows. This project uses **no LLM at inference time and no agents** [[IMPLEMENTED]]. Its AI is a segmentation network that receives image tensors, not text prompts. The only text involved is three fixed region definitions encoded once, offline, by BiomedBERT for experiment E4 — and that experiment showed the text did not help. The report is produced by deterministic template code from measured numbers, deliberately so that it can never "hallucinate" a finding. If asked how you would add an LLM [[PROPOSED]]: only to rephrase the already-measured findings into prose, with the numbers passed in as structured data, output checked against those numbers, banned clinical claims filtered (as `test_report_grounded` already does for the template), and the deterministic report kept as the source of truth.
