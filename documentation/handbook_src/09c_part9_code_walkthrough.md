## File 12: `src/inference/predictor.py` — from a volume to a label map

### Responsibility

[[IMPLEMENTED]] Load a trained checkpoint once, then turn four raw MRI volumes into probability maps, binary region masks and a BraTS label map in the **original** 240×240×155 grid. The backend, `scripts/evaluate.py`, the demo-sample script and training-time validation (`predict_slices`) all share this code, so "how the model is used" is defined in exactly one place.

![Figure: Inference pipeline inside Predictor.predict](ARCHITECTURE_DIAGRAMS/d13_inference_pipeline.mmd)

The diagram follows one volume top to bottom: preprocessing crops and normalises it to (Zk, 4, 192, 192); slices are processed in batches of 16, each with its neighbours stacked to 12 channels; the model runs under bf16 on a GPU (plain float32 on CPU); sigmoid gives probabilities; `uncrop` puts them back into the full grid; a fixed 0.5 threshold and the label-hierarchy conversion produce consistent masks. The last box stresses that everything after the model (metrics, report text, images, meshes) is ordinary deterministic code.

### Key functions

| Name | Input → output |
|---|---|
| `predict_slices(model, img, context, device, ...)` | (Zk, 4, H, W) float → (3, Zk, H, W) float32 probabilities |
| `load_checkpoint_model(ckpt_path, device)` | checkpoint file → (model, cfg, device, ckpt) |
| `Predictor.__init__` | loads model, builds an `info` dict |
| `Predictor.predict(case_id, vols, affine, zooms)` | dict of 4 volumes → probs, regions, labelmap, meta, timing |

### The logic

```python
@torch.no_grad()
def predict_slices(model, img, context, device, batch_size=16,
                   amp=True, tta_flip=False):
    """img (Zk,4,H,W) float -> probabilities (3,Zk,H,W) float32."""
    model.eval()
    zk = img.shape[0]
    out = np.zeros((3, zk) + img.shape[-2:], dtype=np.float32)
    use_amp = amp and device.type == "cuda"
    for s in range(0, zk, batch_size):
        zs = range(s, min(s + batch_size, zk))
        x = torch.from_numpy(np.stack(
            [context_stack(img, z, context) for z in zs]
        ).astype(np.float32)).to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16,
                            enabled=use_amp):
            logits = model(x)
            if tta_flip:
                logits = (logits + model(x.flip(-1)).flip(-1)) / 2
        out[:, s:s + len(zs)] = torch.sigmoid(
            logits.float()).cpu().numpy().transpose(1, 0, 2, 3)
    return out
```

- `@torch.no_grad()` turns off gradient tracking: less memory, faster.
- `model.eval()` switches DropPath off (and would switch dropout and BatchNorm to inference mode if present).
- `context_stack` (from `src/data/dataset.py`, File 3) builds the 12-channel input for slice z from z−1, z, z+1, clamping at the volume edges. The same function is used in training, so the model sees identical input at train and test time.
- Batches of 16 slices bound GPU memory; the output array is filled batch by batch. Converting to float32 per batch (not the whole float16 volume at once) keeps CPU memory low.
- The model output is (batch, 3, H, W); `transpose(1, 0, 2, 3)` reorders to (3, batch, H, W) to match the (region, slice, H, W) output layout.
- `tta_flip` (test-time augmentation: average with the prediction on a mirrored input) is implemented but **off by default**, and no reported result uses it. Using it would double inference time.

```python
def load_checkpoint_model(ckpt_path, device=None):
    device = torch.device(device or ("cuda" if torch.cuda.is_available()
                                     else "cpu"))
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    sd = ckpt["model"]
    text = ((sd["tokens.emb"], sd["tokens.mask"])
            if "tokens.emb" in sd and "tokens.mask" in sd else None)
    if cfg["model"].get("tsa") == "learned":
        cfg["model"]["n_learned_tokens"] = sd["tokens.emb"].shape[0]
    model = build_model(cfg, text=text)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return model, cfg, device, ckpt
```

The checkpoint is **self-describing**: it carries its own config, so the loader rebuilds exactly the architecture that was trained without being told which experiment it is. For TSA models the text embeddings are stored in the weights (they were buffers), so they are passed to `build_model` and the embeddings file is not needed at inference. `map_location="cpu"` lets a GPU-trained checkpoint load on a CPU-only machine (the Docker image). `weights_only=False` is needed because the file contains a config dict, not just tensors. This means the file is trusted code-equivalent; never load checkpoints from unknown sources this way.

```python
    def predict(self, case_id, vols, affine, zooms, label=None):
        t0 = time.time()
        img, seg, meta = preprocess_case(case_id, vols, affine, zooms,
                                         label, crop=self.cfg["data"]["crop"])
        t1 = time.time()
        probs_crop = predict_slices(self.model, img, self.context,
                                    self.device)
        t2 = time.time()
        probs = uncrop(probs_crop, meta)  # (3,X,Y,Z)
        raw = (probs > self.threshold).astype(np.uint8)
        labelmap = regions_to_brats(raw)
        regions = brats_to_regions(labelmap)
        return {"meta": meta.to_dict(), "probs": probs, "regions": regions,
                "labelmap": labelmap,
                "timing": {"preprocess_s": t1 - t0, "inference_s": t2 - t1}}
```

The round trip `regions_to_brats` → `brats_to_regions` is the **only post-processing**, and the code comment says why: the three sigmoid outputs are independent, so the raw masks could violate ET ⊆ TC ⊆ WT. Converting to a single label map and back enforces the nesting by union, so the volumes in the report, the metrics and the downloadable file all agree. No connected-component filtering or threshold tuning is applied, and the evaluation protocol string in `evaluate.py` states "no post-processing".

`timing` separates preprocessing from model time. That is where the verified "about 1.7 s warm GPU model time" and "about 11 s per volume in the CPU Docker image" figures come from.

### How execution reaches it

- Web: `lifespan` → `InferenceService.load` → `Predictor(settings.model_checkpoint, settings.device)`; each request → `InferenceService.run` → `Predictor.predict`.
- Evaluation: `scripts/evaluate.py` → `Predictor(a.ckpt)` → `predict` per test patient.
- Training: `validate_cases` → `predict_slices` directly on cached volumes.

### Why written this way, and alternatives

A class that holds the model (load once, predict many times) is the natural design for a server. Alternatives: export to ONNX or TorchScript and run with ONNX Runtime for faster CPU inference [[PROPOSED]]; sliding-window 3D inference (MONAI `sliding_window_inference`) if the model were 3D; or TTA and connected-component cleanup, which often add a little Dice but were deliberately left out to keep the reported protocol simple.

---

## File 13: `src/reporting/report.py` — the evidence-grounded report

### Responsibility

[[IMPLEMENTED]] Produce a structured JSON report (and a Markdown version) about one prediction. Every sentence is computed from the masks, probabilities and image geometry. No language model is involved: it is template code with numbers inserted. The docstring states the rule: "No clinical content (symptoms, history, grade, diagnosis, prognosis, treatment) is generated."

### Key functions

| Name | Role |
|---|---|
| `DISCLAIMER` | Fixed research-prototype warning included in every report |
| `region_stats(mask, probs, spacing, axcodes)` | Volume, components, extents, centroid, confidence for one region |
| `side_of_midline(centroid_x, brain_mask, axcode0)` | Image-geometry left/right statement |
| `build_report(...)` | Assembles statistics, proportions, findings, confidence note, optional GT comparison |
| `report_markdown(rep)` | Renders the JSON as a Markdown document |

### The logic

```python
def region_stats(mask, probs, spacing, axcodes):
    vox_ml = float(np.prod(spacing)) / 1000.0
    n = int(mask.sum())
    s = {"voxels": n, "volume_ml": round(n * vox_ml, 3)}
    if n == 0:
        return s
    lab, ncomp = ndimage.label(mask)
    sizes = np.bincount(lab.ravel())[1:]
    areas = mask.sum(axis=(0, 1))  # per axial slice (Z)
    zs = np.nonzero(areas)[0]
    # ... bounding box, centroid
    s.update({
        "connected_components": int(ncomp),
        "largest_component_fraction": round(float(sizes.max() / n), 4),
        "axial_slice_range": [int(zs.min()), int(zs.max())],
        "max_area_axial_slice": int(np.argmax(areas)),
        # ... area in mm^2, bounding box extent in mm, centroid voxel
    })
```

- **Volume**: voxel count × voxel volume. At 1×1×1 mm one voxel is 1 mm³ = 0.001 mL, so the demo case's WT of 117.5 mL is 117 500 voxels.
- **Connected components** (`ndimage.label`) counts separate blobs. "1 component holding 100%" means a single lesion; many small components can indicate scattered false positives.
- **Max-area axial slice** is the slice with the largest tumour cross-section. The frontend uses it to open the viewer at the most informative slice (File 16).
- Empty regions return early with only zero counts, so the report never divides by zero or calls `min` on an empty array.

```python
    if probs is not None:
        p = probs[mask.astype(bool)]
        s["mean_probability_inside"] = round(float(p.mean()), 4)
        s["fraction_voxels_prob_gt_0.9"] = round(float((p > 0.9).mean()), 4)
```

These are confidence indicators, and the report's `confidence_note` is honest about them: "The model was not calibrated, so these values indicate relative model certainty only, not a probability of correctness."

```python
def side_of_midline(centroid_x, brain_mask, axcode0):
    xs = np.nonzero(brain_mask.any(axis=(1, 2)))[0]
    mid = (xs.min() + xs.max()) / 2
    offset = centroid_x - mid
    if abs(offset) < 5:
        return ("near the brain-mask midline "
                "(|offset| < 5 voxels along axis 0)", float(offset))
    opposite = {"L": "R", "R": "L", "A": "P", "P": "A", "S": "I", "I": "S"}
    toward = axcode0 if offset > 0 else opposite.get(axcode0, "?")
    # ... returns "offset N voxels ... towards the 'L' direction of axis 0"
```

The function deliberately does **not** say "left hemisphere". It reports the offset relative to the brain-mask centre in the direction given by the NIfTI orientation code (`axcodes`, e.g. "LPS"), and `build_report` appends "(image-geometry statement, not anatomical localisation)". Orientation metadata in NIfTI files is sometimes wrong, so a confident anatomical claim could be wrong in a way that matters clinically.

`build_report` then computes proportions (TC/WT, ET/WT, ET/TC, oedema-only volume = WT − TC), writes findings as formatted strings (e.g. "Predicted whole tumor (edema + tumor core) volume: 117.5 mL (...)"), and, only if a ground-truth file was uploaded, adds `ground_truth_comparison` with Dice, IoU, precision, recall, specificity and HD95 per region.

### How execution reaches it

`InferenceService.run` → `build_report(pid, regions, probs, meta, brain, metrics, figures=...)` → saved as `report.json`. `GET /results/{id}/report?format=md` → `InferenceService.report` → `report_markdown`. Tests: `test_report_grounded` and `test_report_no_tumor` in `tests/test_metrics_report.py` check the report against a synthetic phantom with known volumes and the no-tumour case.

### Why written this way, and alternatives

Generating report text with a language model would read more naturally but could state things not supported by the image (hallucination), which is unacceptable for medical-style output. A template guarantees every number is traceable. [[PROPOSED]] If natural language were wanted, an LLM could be allowed only to rephrase the computed JSON, with a check that every number in its output appears in the JSON.

---

## File 14: `backend/app/main.py` — the HTTP layer

### Responsibility

[[IMPLEMENTED]] Define the FastAPI application: routes, upload handling and validation, mapping internal errors to HTTP status codes, CORS, and loading the model at start-up. It contains no ML logic; it translates between HTTP and `InferenceService`.

![Figure: Technical request workflow](ARCHITECTURE_DIAGRAMS/d04_technical_workflow.mmd)

The diagram traces one prediction request through the system: the browser sends a multipart upload through the proxy to FastAPI; uploads are streamed to a temporary folder and checked; loading and inference run in a worker thread; results are written to a per-prediction folder; the JSON summary returns to the browser, which then fetches slices, report and meshes with separate GET requests.

### Routes

| Method and path | Purpose | Main errors |
|---|---|---|
| GET `/health` | Liveness and model status | never fails; "degraded" if no model |
| GET `/model/info` | Experiment, epoch, parameters, input description | 503 if model not loaded |
| POST `/predict` | Upload 4 modalities (or one 4D file), optional label | 400, 413, 422, 503 |
| GET `/samples`, POST `/predict/sample/{name}` | Bundled demo cases | 404 unknown sample |
| GET `/results/{id}`, `/report`, `/slice/...png`, `/mesh`, `/download/...` | Read stored results | 404, 416 |

### The logic

Start-up:

```python
service = InferenceService(settings)

@asynccontextmanager
async def lifespan(app: FastAPI):
    service.load()  # model weights loaded once and cached for all requests
    yield

app = FastAPI(title="Brain Tumor Segmentation API", version="1.0.0",
              lifespan=lifespan, description="...")
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins,
                   allow_methods=["*"], allow_headers=["*"])
```

`lifespan` is FastAPI's modern start-up/shut-down hook: code before `yield` runs once when the server starts. Loading the 26.8 MB checkpoint once avoids paying that cost on every request. CORS is restricted to configured origins (default `http://localhost:5173,http://localhost:8080`), although in normal use the proxy makes requests same-origin anyway.

Upload streaming and validation:

```python
async def _save_upload(upload: UploadFile, dst_dir: Path, name: str):
    fname = (upload.filename or "").lower()
    if not (fname.endswith(".nii.gz") or fname.endswith(".nii")):
        raise HTTPException(400, f"{name}: file must be .nii or .nii.gz ...")
    ext = ".nii.gz" if fname.endswith(".gz") else ".nii"
    dst = dst_dir / f"{name}{ext}"  # server-chosen name
    limit = settings.max_upload_mb * 2 ** 20
    size = 0
    with open(dst, "wb") as f:
        while chunk := await upload.read(2 ** 20):
            size += len(chunk)
            if size > limit:
                raise HTTPException(413, f"{name}: exceeds ... limit")
            f.write(chunk)
    # ... read the first bytes: gzip magic 1f 8b, then NIfTI header size
    if len(head) < 4 or {int.from_bytes(head, "little"),
                         int.from_bytes(head, "big")}.isdisjoint({348, 540}):
        raise HTTPException(400, f"{name}: not a valid NIfTI file")
    return dst
```

Four layers of defence, cheapest first:

1. **Extension check** (400).
2. **Streaming with a size cap**: the file is read 1 MiB at a time and the request is aborted with 413 ("Payload Too Large") as soon as it passes `MAX_UPLOAD_MB` (default 200). A huge upload never sits in memory.
3. **Server-chosen file name**: the stored name is `t1.nii.gz` etc. inside a fresh temp folder, so a malicious filename like `../../etc/passwd` can never influence the path (path traversal).
4. **Magic numbers**: a `.gz` must start with bytes `1f 8b`; the first 4 bytes of a NIfTI header store the header size, 348 for NIfTI-1 or 540 for NIfTI-2, in either byte order. This rejects renamed non-NIfTI files before the heavier `nibabel` parser runs.

The predict route:

```python
    tmp = Path(tempfile.mkdtemp(prefix="bts_"))
    try:
        # ... save uploads, choose loader (4 files or one 4D file)
        try:
            vols, aff, zooms, lab = await run_in_threadpool(loader)
            return await run_in_threadpool(service.run, vols, aff, zooms,
                                           lab, label_convention, "upload")
        except (ValidationError, ValueError) as e:
            raise HTTPException(422, f"Invalid input: {e}")
        except RuntimeError as e:
            raise HTTPException(503, str(e))
        except Exception as e:  # nibabel parse errors etc.
            raise HTTPException(400, f"Could not read NIfTI input: ...")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
```

- Argument checks before any work: exactly four modalities **or** one `image4d`, not both, else 422.
- `run_in_threadpool`: the route is `async` (so uploads can be streamed without blocking), but loading NIfTI and running the model are slow, CPU/GPU-bound and synchronous. Running them in a worker thread keeps the event loop free to answer `/health` and slice requests meanwhile.
- **Error mapping**: `ValidationError` (from `src/data/preprocess.py`, e.g. mismatched shapes or labels) and `ValueError` → 422 "your input is wrong"; `RuntimeError` (model not loaded) → 503 "service unavailable"; anything else (corrupt files) → 400. The client gets a meaningful message instead of a generic 500.
- `finally` deletes the uploaded raw files whatever happens. Only derived results are kept.

The slice route shows two more HTTP details:

```python
@app.get("/results/{prediction_id}/slice/{layer}/{axis}/{index}.png")
def get_slice(prediction_id: str,
              layer: Literal["t1", "t1ce", "t2", "flair", "pred", "gt"],
              axis: Literal["axial", "coronal", "sagittal"], index: int):
    try:
        png = service.slice_png(prediction_id, layer, axis, index)
    except IndexError as e:
        raise HTTPException(416, str(e))
    if png is None:
        raise HTTPException(404, "Not found")
    return Response(png, media_type="image/png",
                    headers={"Cache-Control": "max-age=3600"})
```

`Literal[...]` types make FastAPI validate path parameters automatically (an unknown layer gets 422 without any code). 416 ("Range Not Satisfiable") is used for an out-of-range slice index. `Cache-Control: max-age=3600` lets the browser reuse a slice image for an hour: results never change once written, so this is safe and makes scrolling back and forth instant.

### How execution reaches it

`uvicorn backend.app.main:app --port 8000` (or the backend Docker image's command) imports the module, which builds `settings`, `service` and `app`; uvicorn then calls `lifespan` and starts serving. `tests/test_api.py` exercises the routes with FastAPI's `TestClient`.

### Why written this way, and alternatives

Module-level singletons (`settings`, `service`) are simple and fine for one process. FastAPI's `Depends` (dependency injection) would make swapping the service in tests cleaner [[PROPOSED]], as discussed in Part 8. A production system would add authentication, rate limiting and a job queue so long inferences do not hold an HTTP request open; none of these exist here.

---

## File 15: `backend/app/service.py` — inference service and result storage

### Responsibility

[[IMPLEMENTED]] Everything the routes need that is not HTTP: hold the `Predictor`, serialise inference with a lock, convert ground-truth labels, compute metrics, write all result files, prune old results, and serve slices, reports and meshes from disk.

![Figure: Result storage layout on disk](ARCHITECTURE_DIAGRAMS/d08_storage.mmd)

This diagram is a storage map, not a database schema: the results directory holds one folder per prediction (named by its 32-character id, at most `MAX_RESULTS` = 50 kept), and each folder holds plain files: two JSON documents, three NumPy arrays, the downloadable NIfTI segmentation, and mesh JSON files created lazily on first request. Optional demo samples live in a separate folder.

### The logic

```python
class InferenceService:
    def __init__(self, settings):
        self.s = settings
        self.s.results_dir.mkdir(parents=True, exist_ok=True)
        self.predictor = None
        self.load_error = None
        self._lock = threading.Lock()  # one GPU inference at a time

    def load(self):
        try:
            self.predictor = Predictor(self.s.model_checkpoint, self.s.device)
        except Exception as e:  # keep API up; /health reports the problem
            self.load_error = f"{type(e).__name__}: {e}"
```

**Graceful degradation**: if the checkpoint is missing or broken, the server still starts; `/health` reports `"degraded"` with the error, and prediction routes return 503. This makes misconfiguration (for example a wrong `MODEL_CHECKPOINT` path in Docker) easy to diagnose from the browser.

```python
    def run(self, vols, affine, zooms, label=None,
            label_convention="brats", source="upload"):
        if self.predictor is None:
            raise RuntimeError(f"Model not loaded: {self.load_error}")
        gt = None
        if label is not None:
            lab = (msd_to_brats(label) if label_convention == "msd"
                   else label.astype(np.uint8))
            validate_brats_labels(lab)
            gt = brats_to_regions(lab)
        pid = uuid.uuid4().hex
        with self._lock:
            r = self.predictor.predict(pid, vols, affine, zooms)
```

- The label is validated **before** the expensive inference, so a bad label file fails fast.
- `uuid.uuid4().hex` gives a random 32-hex-character id. It is unguessable in practice, which matters because there is no authentication: knowing the id is the only way to fetch a result.
- **The lock**: FastAPI's thread pool can run several requests at once. Two simultaneous inferences on a 6 GB GPU could run out of memory, and on CPU they would just compete. `threading.Lock` makes predictions queue up one at a time. Only the `predict` call is inside the lock; metrics and file writing happen outside it, so the next request can start using the model sooner.

```python
        view = np.zeros((4,) + tuple(meta["orig_shape"]), dtype=np.uint8)
        for i, m in enumerate(MODALITIES):
            v = vols[m]
            lo, hi = (np.percentile(v[brain], [0.5, 99.5]) if brain.any()
                      else (v.min(), v.max()))
            view[i] = (np.clip((v - lo) / max(hi - lo, 1e-6), 0, 1)
                       * 255).astype(np.uint8)
        np.save(d / "view.npy", view)
        np.save(d / "pred.npy", r["labelmap"])
```

The viewer needs displayable images, not model inputs. Each modality is **windowed** to its 0.5–99.5 percentile range inside the brain and stored as 8-bit (0–255). This makes the 4 × 240 × 240 × 155 viewer volume about 36 MB instead of about 143 MB as float32, and clipping the extreme 0.5% stops a few very bright voxels from making the whole image dark. `max(hi - lo, 1e-6)` prevents division by zero on a constant image.

Then `prediction_seg.nii.gz` is written with the **original affine**, so the downloaded segmentation overlays correctly on the patient's scan in any medical viewer (ITK-SNAP, 3D Slicer). `report.json` and `result.json` follow, using `_np_default` to convert NumPy numbers to plain JSON. Finally `_prune()` deletes the oldest folders beyond `MAX_RESULTS`.

Retrieval and path safety:

```python
def valid_id(pid: str) -> bool:
    return len(pid) == 32 and set(pid) <= ID_CHARS

    def result_dir(self, pid):
        if not valid_id(pid):
            return None
        d = self.s.results_dir / pid
        return d if (d / "result.json").exists() else None
```

Every read goes through `result_dir`, which only accepts exactly 32 lowercase hex characters. An id like `../../secrets` is rejected before it touches the filesystem: path-traversal protection by whitelisting.

```python
    @staticmethod
    def _slice(vol, axis, index):
        ax = {"sagittal": 0, "coronal": 1, "axial": 2}[axis]
        if not 0 <= index < vol.shape[ax]:
            raise IndexError(f"index out of range 0..{vol.shape[ax] - 1}")
        s = np.take(vol, index, axis=ax)
        return np.ascontiguousarray(np.rot90(s))

    def slice_png(self, pid, layer, axis, index):
        # ...
            vol = np.load(d / "view.npy",
                          mmap_mode="r")[MODALITIES.index(layer)]
        # ... or pred.npy / gt.npy (label values 0,1,2,4 as grey levels)
        buf = io.BytesIO()
        Image.fromarray(self._slice(vol, axis, index).astype(np.uint8),
                        mode="L").save(buf, format="PNG")
        return buf.getvalue()
```

- `mmap_mode="r"` memory-maps the array: only the bytes of the requested slice are read from disk, not the whole 36 MB file, so slice requests are fast and use little memory.
- `rot90` turns the array's (x, y) layout into the conventional display orientation (the comment says "superior/anterior up").
- Label PNGs store the raw BraTS values 0, 1, 2, 4 as grey levels. They look black to a human but the frontend reads the exact pixel values and colours them (File 17). This keeps the server simple and lets the browser toggle regions without new requests.

`meshes` builds 3D surface meshes (via `region_mesh` in `src/inference/visualize.py`) on first request and caches them as `mesh_pred.json` / `mesh_gt.json`, since computing them takes noticeably longer than reading a JSON file.

### How execution reaches it

All `main.py` routes call methods on the single `service` object. `run` is called from `predict` and `predict_sample` (through `run_in_threadpool`).

### Why written this way, and alternatives

Files instead of a database: each result is written once and read many times, never updated or queried by content, so a folder per id is enough and is trivially inspectable. A database (PostgreSQL, SQLite) would be justified for user accounts, search, or several server instances sharing results [[PROPOSED]]. The noted `_prune` race (it runs outside the lock, so two requests could prune at once; `ignore_errors=True` makes that harmless) is [[INFERRED]] from the code.

---

## File 16: `frontend/src/api.ts` and `frontend/src/App.tsx` — the client side

### Responsibility

[[IMPLEMENTED]] `api.ts` is the single place where the frontend talks to the backend: TypeScript types that mirror the JSON responses, one generic request helper, one method per endpoint, and the region colours. `App.tsx` is the root React component: it fetches health, model info and samples on load, holds the current result and report, and switches between three tabs.

### The logic: `api.ts`

```typescript
export const API_BASE: string = import.meta.env.VITE_API_BASE ?? '/api'

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  let r: Response
  try {
    r = await fetch(`${API_BASE}${path}`, init)
  } catch {
    throw new Error(`Cannot reach the backend at ${API_BASE}. ...`)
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

- `API_BASE` defaults to the relative path `/api`. In development the Vite dev server proxies `/api` to FastAPI on port 8000 (`frontend/vite.config.ts`), and in Docker nginx does the same (`frontend/nginx.conf`, `location /api/`). The browser therefore sees one origin, which is required for reading canvas pixels (next file) and avoids CORS entirely.
- `fetch` only throws on network failure, not on HTTP errors, so the helper distinguishes the two: "cannot reach the backend" vs the server's own `detail` message (FastAPI puts `HTTPException` text there). The user sees "t1: exceeds 200 MB upload limit", not "Error 413".
- `req<T>` is **generic**: each caller states the expected type, e.g. `req<Health>('/health')`, and gets type-checked fields. The cast is a promise to the compiler, not a runtime check; if the backend changed its JSON, TypeScript would not notice.

```typescript
export const api = {
  health: () => req<Health>('/health'),
  predict: (form: FormData) =>
    req<PredictionResult>('/predict', { method: 'POST', body: form }),
  sliceUrl: (id: string, layer: Modality | 'pred' | 'gt', axis: Axis,
             index: number) =>
    `${API_BASE}/results/${id}/slice/${layer}/${axis}/${index}.png`,
  // ... modelInfo, samples, predictSample, result, report, meshes
}
```

Uploads use `FormData`, so the browser builds the multipart body and sets its boundary header automatically. `sliceUrl` returns a URL instead of data because images are fetched by the viewer itself.

### The logic: `App.tsx`

```typescript
const Mesh3D = lazy(() => import('./components/Mesh3D'))

  useEffect(() => {
    api.health().then((h) => { setHealth(h)
      if (h.model_loaded) api.modelInfo().then(setInfo).catch(() => {}) })
      .catch((e) => setHealthErr(e.message))
    api.samples().then((s) => setSamples(s.samples)).catch(() => {})
  }, [])

  // restore a result from the URL hash (#<prediction_id>)
  useEffect(() => {
    const id = window.location.hash.slice(1)
    if (/^[0-9a-f]{32}$/.test(id)) api.result(id).then(setResult)
      .catch(() => {})
  }, [])

  useEffect(() => {
    if (!result) return
    window.location.hash = result.prediction_id
    setReport(null)
    api.report(result.prediction_id).then((r) => { setReport(r)
      setJump(r.region_statistics.WT.max_area_axial_slice) })
      .catch((e) => setStatus({ busy: false,
        message: `Report: ${e.message}`, error: true }))
  }, [result])
```

(Reformatted for line width.)

- **Effects with `[]`** run once after the first render: check health (the header dot is green, amber or red), then fetch model info only if a model is loaded, and fetch samples (the five committed demo cases; an empty list if `artifacts/samples/` is missing).
- **URL hash as state**: after a prediction the id is written to `#<id>`; reloading the page or sharing the link restores the result. The regex mirrors the backend's `valid_id`.
- **Report → jump**: when the report arrives, the viewer jumps to the axial slice with the largest whole-tumour area, so the user immediately sees the tumour instead of a random middle slice.
- **Lazy loading**: `Mesh3D` pulls in the Plotly 3D library, which is large. `lazy(() => import(...))` puts it in a separate bundle that downloads only when the "3D tumor" tab is opened; `<Suspense>` shows "Loading 3D viewer…" meanwhile.
- `<SliceViewer key={result.prediction_id} .../>`: changing the `key` makes React create a fresh viewer for each new result, resetting zoom, pan and slice.

### How execution reaches it

`frontend/src/main.tsx` renders `<App />` into `index.html`. `UploadPanel` calls `api.predict` or `api.predictSample` and passes the result up via `onResult`.

### Why written this way, and alternatives

No state library (Redux, Zustand) or data-fetching library (React Query) is used: the app has one result at a time and a handful of requests, so `useState` and `useEffect` are enough. React Query would add caching, retries and loading states for free if the app grew [[PROPOSED]]. Generating `api.ts` types from FastAPI's OpenAPI schema (e.g. `openapi-typescript`) would keep frontend and backend types in sync automatically [[PROPOSED]].

---

## File 17: `frontend/src/components/SliceViewer.tsx` — drawing MRI slices with overlays

### Responsibility

[[IMPLEMENTED]] Show 2D slices of any modality in any plane, with the predicted or ground-truth segmentation overlaid in colour, region toggles, opacity, zoom, pan, mouse-wheel slice scrolling, and three layouts (single, ground truth vs prediction side by side, all four modalities).

### The logic

```typescript
async function loadBitmap(url: string): Promise<ImageBitmap> {
  const r = await fetch(url)
  if (!r.ok) throw new Error(`slice ${r.status}`)
  return createImageBitmap(await r.blob())
}

/** Label PNG (pixel = BraTS label 0/1/2/4) -> RGBA overlay. */
function colorize(bmp: ImageBitmap, visible: Record<Region, boolean>,
                  opacity: number): ImageData {
  const c = new OffscreenCanvas(bmp.width, bmp.height)
  const ctx = c.getContext('2d')!
  ctx.drawImage(bmp, 0, 0)
  const img = ctx.getImageData(0, 0, bmp.width, bmp.height)
  const d = img.data
  const a = Math.round(opacity * 255)
  for (let p = 0; p < d.length; p += 4) {
    const v = d[p]
    let col: [number, number, number] | null = null
    if (visible.WT && (v === 1 || v === 2 || v === 4)) col = REGION_COLORS.WT
    if (visible.TC && (v === 1 || v === 4)) col = REGION_COLORS.TC
    if (visible.ET && v === 4) col = REGION_COLORS.ET
    if (col) { d[p] = col[0]; d[p + 1] = col[1]; d[p + 2] = col[2]
               d[p + 3] = a } else d[p + 3] = 0
  }
  return img
}
```

`colorize` is the heart of the viewer:

1. Draw the label PNG on an off-screen canvas and read its raw pixels with `getImageData`: a flat array [R, G, B, A, R, G, B, A, ...]. For a greyscale PNG, R holds the label value 0, 1, 2 or 4.
2. For each pixel decide a colour. The checks run from outermost to innermost region and later checks overwrite earlier ones, so a label-4 pixel becomes ET blue if ET is visible, otherwise TC red, otherwise WT yellow. Inner regions are drawn on top, exactly as the hint text under the viewer says.
3. Set alpha to the chosen opacity for coloured pixels and 0 (transparent) elsewhere.

This is why same-origin matters: a browser marks a canvas as "tainted" if it draws an image from another origin without CORS permission, and `getImageData` then throws a security error. The `/api` proxy avoids that.

Because label values travel as real pixel values, toggling WT/TC/ET or moving the opacity slider recomputes the overlay locally with no network request. `useMemo` caches the result until the label image, toggles or opacity change.

```typescript
  useEffect(() => {
    const cv = ref.current
    if (!cv || !base) return
    const ctx = cv.getContext('2d')!
    const S = cv.width
    ctx.fillStyle = '#000'; ctx.fillRect(0, 0, S, S)
    ctx.imageSmoothingEnabled = false
    const scale = (S / Math.max(base.width, base.height)) * zoom
    const w = base.width * scale, h = base.height * scale
    const x = (S - w) / 2 + pan[0], y = (S - h) / 2 + pan[1]
    ctx.drawImage(base, x, y, w, h)
    if (overlayImg) {
      const tmp = new OffscreenCanvas(overlayImg.width, overlayImg.height)
      tmp.getContext('2d')!.putImageData(overlayImg, 0, 0)
      ctx.drawImage(tmp, x, y, w, h)
    }
  }, [base, overlayImg, zoom, pan])
```

- The canvas is 384×384 pixels. The slice is scaled to fit (×`zoom`), centred, and shifted by `pan`.
- `imageSmoothingEnabled = false` shows enlarged voxels as crisp squares instead of blurring them. Blurring would invent intermediate values and make mask borders look softer than they are.
- `putImageData` ignores scaling and transforms, so the overlay is first put on a temporary canvas and then drawn with `drawImage`, which does scale. Base and overlay therefore line up exactly at every zoom level.

Fetching with cancellation:

```typescript
  useEffect(() => {
    let live = true
    loadBitmap(api.sliceUrl(id, modality, axis, index))
      .then((b) => live && setBase(b))
      .catch((e) => live && setErr(String(e)))
    return () => { live = false }
  }, [id, modality, axis, index])
```

Scrolling quickly fires many requests. Responses can arrive out of order, and without the `live` flag a slow old response could overwrite a newer slice. The cleanup function marks earlier requests as stale. (An `AbortController` would also cancel the network request itself [[PROPOSED]].)

Interaction:

```typescript
  const onWheel = useCallback((e: React.WheelEvent) => {
    if (e.ctrlKey || e.shiftKey) setZoom((z) => Math.min(8,
      Math.max(1, z * (e.deltaY < 0 ? 1.15 : 1 / 1.15))))
    else setIndex((i) => Math.min(maxIdx,
      Math.max(0, i + (e.deltaY < 0 ? 1 : -1))))
  }, [maxIdx])
```

The wheel scrolls slices (the usual behaviour in radiology viewers); Ctrl or Shift + wheel zooms between 1× and 8×. Functional updates (`setIndex((i) => ...)`) always use the latest value, even when events arrive faster than React re-renders. `maxIdx` depends on the plane (155 − 1 axial, 240 − 1 otherwise), and an effect clamps the index when the plane changes.

The layouts reuse one `Panel` component with shared props (`common`), so in "GT vs Prediction" mode both panels share slice, zoom and pan and stay in sync automatically.

### How execution reaches it

`App` renders `<SliceViewer result={result} initialSlice={jump} />` on the "2D viewer" tab; each `Panel` requests `GET /api/results/{id}/slice/{layer}/{axis}/{index}.png`, which `service.slice_png` serves.

### Why written this way, and alternatives

Server-rendered PNG slices keep the browser light: it never downloads the full volume. The alternative is a full web medical viewer (Cornerstone.js, NiiVue) that loads the NIfTI into the browser and renders on the GPU with WebGL. That gives smoother scrolling and true 3D reslicing but is a much heavier dependency [[PROPOSED]].

---

## File 18: `scripts/evaluate.py` — the official numbers and the text test

### Responsibility

[[IMPLEMENTED]] Produce the reported test-set results. For each patient in a split it loads the **raw** NIfTI files (not the training cache), runs the full `Predictor` pipeline, and computes metrics in the original 240×240×155 grid. For TSA models it also runs the text-sensitivity experiment. Outputs go to `artifacts/results/<experiment>/`.

### The logic

```python
    for n, cid in enumerate(ids, 1):
        vols, aff, zooms, lab = load_msd_case(
            raw / "imagesTr" / f"{cid}.nii.gz",
            raw / "labelsTr" / f"{cid}.nii.gz")
        gt = brats_to_regions(msd_to_brats(lab))
        r = pred.predict(cid, vols, aff, zooms)
        m = case_metrics(r["regions"], gt,
                         spacing=tuple(r["meta"]["spacing"]),
                         compute_hd=not a.no_hd)
        m["case_id"] = cid
        per.append(m)
```

Evaluating from raw files through the same `Predictor` the web app uses means the numbers describe the deployed pipeline end to end, including cropping and uncropping. If `uncrop` had a bug, the test numbers would show it.

The text-sensitivity experiment:

```python
class _TextOverride(torch.nn.Module):
    """Wraps a TSA model so forward() uses replacement text tokens."""
    def __init__(self, model, emb, mask):
        super().__init__()
        self.m, self.emb, self.mask = model, emb, mask
    def forward(self, x):
        return self.m(x, text_override=(self.emb, self.mask))

        if is_tsa:
            img, _, meta = preprocess_case(cid, vols, aff, zooms)
            emb, mask = pred.model.tokens()
            g = torch.Generator().manual_seed(n)
            variants = {
                "zero_tokens": torch.zeros_like(emb),
                "shuffled_tokens": emb[torch.randperm(
                    emb.shape[0], generator=g).to(emb.device)],
                "random_tokens": torch.randn(emb.shape, generator=g)
                    .to(emb.device) * emb.std(),
            }
```

The question: "if the text is destroyed, does the segmentation change?" Three destructions:

- **zero**: no text information at all;
- **shuffled**: the same token vectors in a random order (destroys word order and which region each token belonged to, keeps the statistics);
- **random**: Gaussian noise scaled to the real embeddings' standard deviation, so the magnitude matches.

`_TextOverride` is a small **adapter**: `predict_slices` calls `model(x)` with one argument, so the wrapper injects the replacement tokens without changing `predict_slices`. A per-case seeded generator makes the random variants reproducible.

For each variant it records `voxels_changed_frac_of_WT` (how many voxels flipped, relative to the WT size), `mean_abs_prob_diff` (average probability change) and the Dice per region. The verified result for E4: every variant changed less than 0.5% of WT voxels and Dice by at most 0.0002. Together with E5 (learned tokens) matching or beating E4, this is the evidence for the project's honest conclusion that the model barely uses the text content.

```python
    summ.update({"experiment": name, "split": a.split, ...,
                 "protocol": "per-patient 3D metrics in original "
                             "240x240x155 grid, macro-averaged; threshold "
                             "0.5; no post-processing; empty-empty=1/0mm, "
                             "one-empty=0/373.13mm"})
```

The **protocol string** is saved inside every summary file, so anyone reading the JSON later knows exactly how the numbers were produced.

### How execution reaches it

Run manually per experiment: `python scripts/evaluate.py artifacts/checkpoints/<exp>/best.pt --split test` (options `--limit` for a quick check, `--no-hd` to skip HD95). The resulting `per_case_test.json` files feed `scripts/paired_stats.py`.

### Why written this way, and alternatives

Evaluating on the cropped cache (like `validate_cases`) would be faster but would skip `uncrop` and the raw-loading path. A more thorough text ablation could also retrain with mismatched text (for example swapping the WT and ET descriptions) [[PROPOSED]]; the inference-time perturbation used here is cheap and already conclusive for E4.

---

## File 19: `scripts/paired_stats.py` — are the differences real?

### Responsibility

[[IMPLEMENTED]] Decide whether the differences between experiments are larger than chance, using a paired bootstrap over the 72 test patients. Writes `artifacts/results/paired_bootstrap_test.json` and a Markdown table.

### The logic

```python
def load(e, split):
    p = RES / e / f"per_case_{split}.json"
    # ...
    ids = [c["case_id"] for c in per]
    d = {r: np.array([c[r]["dice"] for c in per]) for r in ("WT", "TC", "ET")}
    d["mean"] = (d["WT"] + d["TC"] + d["ET"]) / 3
    return ids, d

def main(split="test", n_boot=10000, seed=0):
    # ... load all experiments; assert identical case order
    rng = np.random.default_rng(seed)
    n = len(ref_ids)
    idx = rng.integers(0, n, (n_boot, n))
    for a, b in combinations(data, 2):
        for r in ("mean", "WT", "TC", "ET"):
            diff = data[a][1][r] - data[b][1][r]
            boots = diff[idx].mean(1)
            lo, hi = np.percentile(boots, [2.5, 97.5])
            rec = dict(a=a, b=b, region=r, diff=float(diff.mean()),
                       ci95=[float(lo), float(hi)],
                       p_a_not_better=float((boots <= 0).mean()),
                       significant=bool(lo > 0 or hi < 0))
```

Step by step:

1. **Pairing**: for each patient, compute Dice(A) − Dice(B). Some patients are hard for every model; subtracting per patient removes that shared difficulty, which makes the comparison far more sensitive than comparing two independent averages. The `assert ids == ref_ids` guarantees the patients line up.
2. **Resampling**: `idx` is a 10 000 × 72 matrix of random patient indices drawn with replacement. Each row is a "plausible alternative test set". `diff[idx].mean(1)` computes the mean difference on all 10 000 alternative test sets in one vectorised operation.
3. **Confidence interval**: the 2.5th and 97.5th percentiles of those 10 000 means give a 95% interval. If it excludes 0, the difference is called significant.
4. The **same `idx`** is used for every pair and region, and the seed is fixed (0), so the whole table is reproducible.

Example from the verified results: E3 − E1 = +0.009 with interval [−0.002, +0.019]. The interval includes 0, so although E3 scored higher, this test set cannot rule out that the difference is chance. E3 − E4 = +0.015 with [+0.005, +0.023] excludes 0: adding frozen text attention was measurably worse than the plain Swin-UNet.

> **Interview tip:** Say "the confidence interval excludes zero" rather than "p < 0.05", and mention that resampling patients (not voxels) is what makes it valid, because voxels within one patient are strongly correlated.

### How execution reaches it

`python scripts/paired_stats.py` (optional argument: split name) after `evaluate.py` has run for the experiments.

### Why written this way, and alternatives

A Wilcoxon signed-rank test (`scipy.stats.wilcoxon`) is a common alternative for paired per-patient scores and gives a p-value directly. The bootstrap was chosen because it gives an interval on the quantity readers care about (the mean Dice difference) and makes no distribution assumption. With 10 pairwise comparisons × 4 regions, a multiple-comparison correction (Holm or Bonferroni) would be stricter [[PROPOSED]]; the key conclusions (E3 ≈ E5, text attention not helping) do not depend on borderline intervals.
