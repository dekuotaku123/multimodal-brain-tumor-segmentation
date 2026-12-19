## Level 2: Technical Fundamentals

### Q23. What is PyTorch, and what did you use it for?

**Answer:** PyTorch is a Python library for building and training neural networks. It provides:
- **tensors**: multi-dimensional arrays that can live on a GPU;
- **autograd**: automatic computation of gradients;
- **building blocks**: layers, optimisers and mixed-precision tools.

I used it to build the models (U-Net, Swin-UNet, TSA), the losses, the training loop and inference. The deployed backend also runs PyTorch, the CPU build in Docker.

**Reasoning:** Name what the library gives you, then point to where you used each part.

**Concept:** *Autograd* records every operation in the forward pass. Calling `loss.backward()` then computes the gradient of the loss with respect to every trainable parameter. The optimiser uses those gradients to update the weights.

**Project example:**
- `nn.Module` subclasses in `src/models/`;
- `loss.backward()` and `self.opt.step()` in `src/training/trainer.py`;
- `torch.autocast(..., dtype=torch.bfloat16)`.

**Likely follow-ups:**
- *Why not TensorFlow/Keras?* PyTorch is the default in medical-imaging research, and writing custom modules like window attention is straightforward.
- *Did you use MONAI?* No. Preprocessing, losses and metrics were written directly.

**Say it like this:** "PyTorch is my modelling and training framework: tensors on the GPU, automatic gradients, and the layers and optimisers. I wrote the Swin encoder, the attention module, the losses and the training loop on top of it, and the backend uses it for inference."

### Q24. What is FastAPI, and why did you pick it over Flask or Django?

**Answer:** FastAPI is a Python web framework for building APIs. You declare endpoints as functions with typed parameters. FastAPI then:
- validates the incoming request against those types;
- converts the result to JSON;
- generates interactive documentation at `/docs`;
- supports async code.

I picked it because:
- **Flask** would need extra libraries for request validation and docs.
- **Django** is built around a database and server-rendered pages, which this project doesn't need.
- FastAPI's `Literal[...]` types and `UploadFile` made it easy to restrict parameters and stream uploads.

**Reasoning:** Compare on the features you actually use: validation, docs, async file uploads.

**Concept:** An *API* (Application Programming Interface) is a defined way for programs to talk to each other. A web API does this over HTTP.

**Project example:**
- `layer: Literal["t1","t1ce","t2","flair","pred","gt"]` in `get_slice`. FastAPI automatically rejects any other value with 422.
- `UploadFile` with chunked `await upload.read(2**20)`.

**Likely follow-ups:**
- *What serves FastAPI?* uvicorn, an ASGI server.
- *Where are the docs?* `http://localhost:8000/docs`.

**Say it like this:** "FastAPI gives me request validation from type hints, automatic OpenAPI docs, and async file uploads with very little code. Flask would need add-ons for that, and Django is built around a database and HTML pages I don't need."

### Q25. What is uvicorn?

**Answer:** uvicorn is the server program that actually listens on a network port, accepts HTTP connections, and passes each request to the FastAPI application through a standard Python interface called ASGI. FastAPI defines *what* to do with a request; uvicorn handles *receiving and sending* it.

**Reasoning:** Separate the framework from the server.

**Concept:** *ASGI* (Asynchronous Server Gateway Interface) is the contract between Python web servers and async web apps.

**Project example:**
- Docker: `CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]`.
- Development: `uvicorn backend.app.main:app --port 8000`.

**Likely follow-ups:**
- *Why one worker?* Each worker would load its own copy of the model, and the GPU lock only works within one process.
- *What does `0.0.0.0` mean?* Listen on all network interfaces, which is required inside a container.

**Say it like this:** "uvicorn is the ASGI server: it owns the socket and the HTTP protocol and hands requests to my FastAPI app. I run one worker so there's exactly one copy of the model in memory."

### Q26. Explain `async`/`await`, and how your backend uses them.

**Answer:** *Asynchronous* code can pause while it waits for something, such as a file upload arriving, and let the server handle other requests in the meantime. In FastAPI, an `async def` endpoint runs on the event loop.

Heavy CPU/GPU work must **not** run directly on the event loop, because it would freeze every other request. So the code moves it into a thread pool with `run_in_threadpool`:
- loading the NIfTI files;
- running the model.

Upload reading (`await upload.read(...)`) stays async.

**Reasoning:** The key insight is the difference between I/O-bound work (async helps) and CPU-bound work (async alone does not help).

**Concept:**
- The *event loop* is a single thread that switches between tasks whenever one is waiting.
- *Blocking* means a task holds the thread without giving it up.
- A *thread pool* runs blocking functions on separate threads so the loop stays free.

**Project example:** In `main.py`, `vols, aff, zooms, lab = await run_in_threadpool(loader)` and `await run_in_threadpool(service.run, ...)`.

**Likely follow-ups:**
- *What if you called `service.run` directly in the async function?* `/health` and all other requests would hang until inference finished.
- *Are the GET endpoints async?* Most are plain `def`. FastAPI automatically runs those in its thread pool.

**Say it like this:** "Async lets the server wait on I/O, like a big upload, without blocking anything else. Model inference is CPU/GPU-bound, though, so I push it to a thread pool with `run_in_threadpool`; otherwise one prediction would freeze the health check and every other request."

### Q27. Does your project use a database? Why or why not?

**Answer:** No. Each prediction is written as a folder of files, `results/<prediction_id>/`:
- `result.json`, `report.json`;
- NumPy arrays for viewing;
- the NIfTI segmentation;
- cached meshes.

Results are only ever looked up by their ID, and there are no relationships between them and no queries such as "all predictions from last week". A folder per ID is effectively a key-value store with zero setup. Old folders are pruned to the newest 50.

**Reasoning:** Explain why a database wasn't needed, and when you would add one.

**Concept:** Databases give you:
- queries;
- relationships;
- transactions (all-or-nothing writes);
- concurrent access.

Large binary arrays are usually stored as files or objects anyway, with a database holding only their metadata.

**Project example:**
- `InferenceService.run` writes the files;
- `result_dir()` looks up a folder by ID;
- `_prune()` deletes the oldest folders beyond `MAX_RESULTS`.

**Likely follow-ups:**
- *When would you add one?* With user accounts, audit history or search: PostgreSQL for metadata, object storage (S3) for arrays. [[PROPOSED]]
- *What happens on a crash mid-write?* A folder might be partial. `result_dir()` only accepts folders containing `result.json`, which is written near the end.

**Say it like this:** "There's no database, deliberately. Results are only fetched by ID, so a folder per prediction on disk is enough, and the big arrays would live in files anyway. If I added users or history, I'd put metadata in Postgres and arrays in object storage."

### Q28. What is a NIfTI file?

**Answer:** NIfTI (`.nii` or `.nii.gz`) is the standard file format for 3D and 4D medical images in research. It contains:
- a header (348 bytes for NIfTI-1, 540 for NIfTI-2) describing the shape, data type, voxel size ("zooms") and the **affine**, a matrix that maps voxel indices to real-world millimetre coordinates;
- the voxel data, often gzip-compressed.

**Reasoning:** Know the parts and why each one matters to the code.

**Concept:** The *affine* tells you where each voxel lies in space. If two modalities have different affines, they are not aligned.

**Project example:**
- nibabel reads the files in `src/data/preprocess.py`.
- The upload check in `_save_upload` reads the first 4 bytes and accepts only a header-size field of 348 or 540, in either byte order.
- `load_separate_modalities` rejects affines that differ by more than 1e-3.

**Likely follow-ups:**
- *What about DICOM?* DICOM is the hospital format: one file per slice, with lots of metadata. This project does not accept it; you would convert to NIfTI first (e.g. with dcm2niix).
- *What does the API return?* A NIfTI label map saved with the input's affine.

**Say it like this:** "NIfTI is the research format for 3D medical images: a header with shape, voxel size and an affine that maps voxels to millimetres, followed by the voxel data. I use the affine to check that the four modalities are aligned, and I validate the header bytes on upload."

### Q29. What is a voxel?

**Answer:** A voxel is a 3D pixel: one small box of the volume with one intensity value. In this dataset each voxel is 1 × 1 × 1 mm, so one voxel is 1 mm³ = 0.001 mL. A volume is 240 × 240 × 155, which is about 8.9 million voxels.

**Reasoning:** Simple definition, then connect it to the volume calculation used in the report.

**Concept:** Physical volume = number of voxels × the volume of one voxel. This only works if the spacing is known, so the code always uses `spacing`.

**Project example:** In `region_stats`, `vox_ml = float(np.prod(spacing)) / 1000.0`. The BRATS_004 demo had WT = 117,480 voxels, i.e. 117.5 mL.

**Likely follow-ups:**
- *What if spacing isn't 1 mm?* Preprocessing resamples to 1 mm if any spacing differs by more than 0.05 mm.
- *Why does HD95 use spacing?* So that distances come out in millimetres, not voxels.

**Say it like this:** "A voxel is a 3D pixel. Here each one is a 1 mm cube, so the report can turn voxel counts straight into millilitres; 117,480 tumour voxels is 117.5 mL."

### Q30. Explain the Dice coefficient.

**Answer:** Dice = 2|P ∩ G| / (|P| + |G|), where P is the predicted mask and G the ground truth. It ranges from 0 (no overlap) to 1 (perfect). Equivalently, Dice = 2TP / (2TP + FP + FN). It ignores true negatives, which is good here: background is about 99% of the volume and would otherwise dominate.

**Reasoning:** Give the formula, the range, and why it suits imbalanced data.

**Concept:**
- *TP* (true positive): predicted tumour, really tumour.
- *FP* (false positive): predicted tumour, really background.
- *FN* (false negative): missed tumour.
- *TN* (true negative): correctly predicted background.

Accuracy would be about 99% even for a model that predicts no tumour at all.

**Project example:** `region_metrics` in `src/evaluation/metrics.py`: `dice = 2*tp/(2*tp+fp+fn)`. The test `test_dice_iou_known_values` checks that two half-overlapping cubes give Dice 0.5.

**Likely follow-ups:**
- *Dice vs IoU?* IoU = TP/(TP+FP+FN). The two are monotonically related: IoU = D/(2−D).
- *What if both masks are empty?* Dice = 1 by the BraTS convention.

**Say it like this:** "Dice is twice the overlap divided by the total size of both masks, so it goes from 0 to 1. It ignores true negatives, which matters because almost every voxel is background; plain accuracy would be meaningless here."

### Q31. What is HD95, and why report it alongside Dice?

**Answer:** HD95 (the 95th-percentile Hausdorff distance) measures how far apart the two boundaries are, in millimetres. For every surface voxel of the prediction, it finds the distance to the nearest ground-truth surface voxel, and vice versa. It pools all those distances and takes the 95th percentile.

Dice measures volume overlap. HD95 catches boundary errors and stray false-positive blobs far from the tumour, which barely change Dice.

**Reasoning:** Two metrics, two failure modes: overlap vs boundary/outliers.

**Concept:** The plain *Hausdorff distance* is the worst-case boundary distance, which a single outlier voxel can ruin. Taking the 95th percentile makes it robust.

**Project example:**
- `hd95()` builds surfaces with `mask ^ binary_erosion(mask)` and computes distance transforms with `sampling=spacing`.
- If exactly one of the two masks is empty, HD95 = 373.13 mm (the volume diagonal).
- E3 WT HD95 = 5.0 mm.

**Likely follow-ups:**
- *Why is the ET HD95 mean about 25 mm when its median is about 2.4 mm?* A few cases with an empty prediction or empty ground truth get 373 mm each, which inflates the mean.
- *Is your implementation standard?* It follows the medpy-style definition, and the test `test_hd95_shift` checks a known 3-voxel shift.

**Say it like this:** "HD95 is a boundary distance in millimetres: the 95th percentile of surface-to-surface distances. Dice tells you how much overlaps; HD95 tells you whether there are stray blobs or bad edges. I use both because each misses errors the other catches."

### Q32. What are precision, recall and specificity in segmentation?

**Answer:**
- **Precision** = TP/(TP+FP): of what I called tumour, how much really was.
- **Recall** (also called sensitivity) = TP/(TP+FN): of the real tumour, how much I found.
- **Specificity** = TN/(TN+FP): of the background, how much I correctly left alone.

Specificity is about 0.999 for every model, because background voxels vastly outnumber tumour. So it doesn't tell the models apart.

**Reasoning:** Define each metric, then explain why specificity is uninformative here. That shows real understanding.

**Concept:** The *precision–recall trade-off*: a higher threshold usually raises precision and lowers recall.

**Project example:** E3 test WT precision 0.909 / recall 0.907; E5 WT precision 0.924 / recall 0.884, so E5 is more conservative. All are computed in `region_metrics`.

**Likely follow-ups:**
- *Which matters more clinically?* It depends on the use. Missing tumour (low recall) is usually worse for treatment planning.
- *Did you tune the threshold for a trade-off?* No. It is fixed at 0.5.

**Say it like this:** "Precision asks how much of my predicted tumour is real; recall asks how much of the real tumour I found. Specificity is close to one for everything, because background dominates, so I mostly read Dice, precision, recall and HD95."

### Q33. Why sigmoid outputs instead of softmax?

**Answer:** The three regions overlap: an ET voxel is also TC and WT. Softmax forces the class probabilities to sum to 1, i.e. exactly one class per voxel. Sigmoid gives each region an independent probability between 0 and 1. So the model has three output channels, each with its own sigmoid and binary loss.

**Reasoning:** Tie the choice of activation function to the structure of the labels.

**Concept:**
- *Softmax* is for mutually exclusive classes.
- *Sigmoid* is for independent yes/no (multi-label) outputs.

**Project example:**
- The head is `nn.Conv2d(24, 3, 1)`.
- Training uses `torch.sigmoid(logits)` in `soft_dice_loss` and BCE-with-logits.
- Inference uses `torch.sigmoid(logits.float())` in `predict_slices`.

**Likely follow-ups:**
- *Can sigmoid outputs break the nesting?* Yes, ET could exceed TC. That's why the predictor enforces the hierarchy afterwards.
- *Alternative?* Predict the 4 BraTS labels with softmax and derive the regions, which gives nesting for free. But then the loss is not aligned with the region-based metric.

**Say it like this:** "Because the regions are nested, a voxel can be in all three at once, so I need independent probabilities rather than probabilities that sum to one. That's sigmoid per region. The catch is that sigmoid can violate the nesting, so I enforce it after thresholding."

### Q34. What is mixed precision / bf16, and why use it?

**Answer:** Normally numbers are stored as 32-bit floats. **bfloat16** uses 16 bits: it keeps float32's range but has fewer digits of precision. Running most of the forward pass in bf16 (via `torch.autocast`) roughly halves memory traffic and uses the GPU's tensor cores, so training is faster and uses less memory.

Losses are computed in float32 (`logits.float()`) for numerical safety. bf16 doesn't need the "loss scaling" that float16 training requires, because its range matches float32.

**Reasoning:** Explain the speed/memory benefit and how the code protects numerical stability.

**Concept:** *Autocast* automatically runs suitable operations in low precision and keeps sensitive ones in float32.

**Project example:**
- `with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=use_amp)` in the trainer and in `predict_slices`.
- The loss functions start with `logits.float()`.
- The training cache stores images as float16 on disk, which is a separate decision.

**Likely follow-ups:**
- *Why not float16 autocast?* It needs a GradScaler to avoid underflow; bf16 avoids that.
- *Is it used on CPU?* No. `use_amp` is only true on CUDA.

**Say it like this:** "bf16 halves the memory per number and runs on tensor cores, while keeping float32's range, so I don't need loss scaling. I autocast the forward pass and compute the losses in float32 to stay numerically safe."

### Q35. What is AdamW, and what learning-rate schedule did you use?

**Answer:** AdamW is the Adam optimiser with *decoupled* weight decay. Adam adapts the step size for each parameter using running averages of the gradient and its square. AdamW applies the weight decay directly to the weights instead of mixing it into the gradient. Settings: lr 3e-4, weight decay 1e-4.

The schedule:
- **warmup:** linear over the first 200 optimiser steps;
- **then cosine decay** towards 0 by the end of the planned 40 epochs.

**Reasoning:** Explain why each piece exists:
- Warmup avoids large unstable updates early, which matters especially for transformers.
- Cosine decay gives smaller, finer steps towards the end.

**Concept:** *Weight decay* shrinks the weights slightly every step, which regularises the model.

**Project example:** `lr_lambda(warmup, total)` in `trainer.py` returns `(step+1)/warmup` during warmup, then `0.5*(1+cos(pi*progress))`. `LambdaLR` multiplies the base lr by this factor.

**Likely follow-ups:**
- *How many steps per epoch?* `ceil(6000/(16*2)) = 188` optimiser steps.
- *Does early stopping interrupt the cosine?* Yes. Runs that stop early never reach the tail of the schedule.

**Say it like this:** "AdamW with lr 3e-4 and decoupled weight decay. The learning rate warms up linearly for 200 steps, because transformers are unstable early on, then decays along a cosine curve, so late training takes small careful steps."

### Q36. What are gradient accumulation and gradient clipping?

**Answer:**
- **Gradient accumulation:** run several small batches, add their gradients together, then do one optimiser step. Here the batch is 16 and the accumulation is 2, so each update behaves like a batch of 32 without needing the memory for 32 at once.
- **Gradient clipping:** if the overall size (norm) of the gradient exceeds 1.0, scale it down. This prevents rare huge updates from destabilising training.

**Reasoning:** Both are about stable training within a memory budget.

**Concept:** The loss is divided by the number of accumulation steps, so the summed gradient equals the average over the larger effective batch.

**Project example:** `(loss / t["grad_accum"]).backward()`; then every 2 batches `clip_grad_norm_(..., t["grad_clip"])`, `opt.step()`, `sched.step()`, `zero_grad`.

**Likely follow-ups:**
- *Does InstanceNorm care about the batch size?* No. InstanceNorm normalises each sample separately, unlike BatchNorm, so small batches are fine.
- *Why clip at 1.0?* It's a common default; it wasn't tuned.

**Say it like this:** "I accumulate gradients over two batches of 16, so updates behave like batch 32 without the memory, and I clip the gradient norm at 1.0 so an occasional bad batch can't blow up the weights."

### Q37. What is early stopping in your training?

**Answer:** After every epoch, the trainer computes the mean Dice on 25 fixed validation patients. If that hasn't improved for 8 consecutive epochs (`patience: 8`), training stops. The best-scoring weights are saved separately as `best.pt`, so stopping late does no harm. E1 stopped after 15 epochs, E4 after 20; E3 ran all 40.

**Reasoning:** Explain both the rule and how it interacts with saving the best checkpoint.

**Concept:** Early stopping limits overfitting and saves compute. It is a form of regularisation.

**Project example:** `bad_epochs` counter in `Trainer.train`; `is_best = metric > self.best`; `_save(epoch, is_best)`.

**Likely follow-ups:**
- *Why 25 patients, not all 73?* To keep each epoch's validation fast. The full 73 were used once for the final model selection.
- *Is validation per slice?* No. It is per patient in 3D, on the cropped volumes.

**Say it like this:** "Every epoch I measure per-patient Dice on 25 fixed validation patients; if it doesn't improve for eight epochs, I stop, and I always keep the best-scoring weights in a separate file."

### Q38. What is HTTP, and which methods and status codes does your API use?

**Answer:** HTTP is the request/response protocol of the web. The API uses:
- **GET** to read: health, results, report, slices, mesh, samples;
- **POST** to create a new prediction: `/predict`, `/predict/sample/{name}`.

Status codes used:

| Code | Meaning in this API |
|---|---|
| 200 | Success |
| 400 | Bad file: wrong extension, not NIfTI, corrupt gzip |
| 404 | Unknown ID or sample |
| 413 | Upload too large |
| 416 | Slice index out of range |
| 422 | Invalid input: missing modality, misaligned volumes, bad labels |
| 503 | Model not loaded |

**Reasoning:** Show that the status codes are chosen deliberately, so the client can react correctly.

**Concept:** Status codes in the 4xx range mean the client made an error; 5xx means the server failed.

**Project example:** The `HTTPException(...)` calls in `backend/app/main.py`. The frontend's `req()` in `api.ts` shows the `detail` message from error responses to the user.

**Likely follow-ups:**
- *Why is POST predict not idempotent?* Each call creates a new prediction with a new UUID.
- *Why 503 for model not loaded?* The service is temporarily unavailable, not the client's fault.

**Say it like this:** "GET for reading results, POST for creating a prediction, and status codes that tell the client what went wrong: 413 for too big, 422 for invalid scans, 404 for unknown IDs, 503 if the model didn't load. The frontend shows the server's error message directly."

### Q39. Is your API RESTful?

**Answer:** Mostly, in a practical sense:
- Resources are identified by URL: `/results/{id}`, `/results/{id}/report`, `/results/{id}/slice/{layer}/{axis}/{index}.png`.
- GETs are safe and idempotent; creating a prediction uses POST.
- It is stateless: each request carries everything needed, and there are no sessions.

It isn't strict REST: for example, `POST /predict` returns the result directly rather than `201 Created` with a `Location` header.

**Reasoning:** A balanced answer beats claiming purity.

**Concept:** *REST* models an API as resources accessed through URLs, with HTTP methods expressing intent. *Statelessness* makes servers easier to scale.

**Project example:** The routes in `main.py`; PNG slices carry `Cache-Control: max-age=3600` because a given slice of a result never changes.

**Likely follow-ups:**
- *What would strict REST look like?* POST /predictions → 201 with a Location, or 202 plus a job URL for async work.
- *Is the server stateless?* Yes, apart from the files on disk and the loaded model.

**Say it like this:** "It's resource-oriented and stateless: results, reports, slices and meshes are addressed by prediction ID with GETs, and creating a prediction is a POST. It's pragmatic rather than textbook REST; for example, I return the result synchronously instead of a 201 or a job URL."

### Q40. What is CORS, and how is it configured?

**Answer:** CORS (Cross-Origin Resource Sharing) is a browser security rule. JavaScript on one origin (scheme + host + port) can only read responses from another origin if that server allows it with special response headers. The backend uses FastAPI's `CORSMiddleware`, with allowed origins taken from the `CORS_ORIGINS` environment variable. The default is `http://localhost:5173,http://localhost:8080`.

In normal use, the frontend calls `/api/...` on its **own** origin, and the proxy forwards those calls to the backend. So CORS rarely comes into play.

**Reasoning:** Explain the rule, then the architecture choice (same-origin proxy) that sidesteps it.

**Concept:** The *same-origin policy* is the default protection that prevents one site's script from reading another site's data.

**Project example:**
- `app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, ...)`;
- the Vite proxy in `vite.config.ts`;
- `location /api/` in `nginx.conf`.

**Likely follow-ups:**
- *Why a proxy?* Same origin, so no CORS headaches, and canvas pixel access (`getImageData`) works.
- *Is `allow_methods=["*"]` risky?* There's no authentication, so there are no credentials to steal. With auth, origins would need to be tightened.

**Say it like this:** "CORS is the browser rule about cross-origin requests. I allow specific origins via an environment variable, but in practice the frontend calls the API through a same-origin proxy, Vite in dev and nginx in Docker, so CORS barely matters."

### Q41. What is React, and how is state managed in your frontend?

**Answer:** React is a JavaScript library for building UIs from **components**, functions that return markup. When a component's state changes, React re-renders it. This project uses plain React hooks, no Redux:
- `useState` holds the health status, the current result, the report, the active tab, and viewer settings (modality, axis, slice index, opacity, zoom).
- `useEffect` triggers data loading when something changes.
- `useMemo` caches the coloured overlay.

**Reasoning:** Name the actual state mechanism and justify why it's enough.

**Concept:** *Unidirectional data flow*: state lives in a parent (`App.tsx`) and is passed down to children as props; children report changes back through callbacks such as `onResult`.

**Project example:**
- In `App.tsx`, `const [result, setResult] = useState<PredictionResult | null>(null)`.
- In `SliceViewer.tsx`, `overlayImg = useMemo(() => colorize(...), [label, visible, opacity])`.

**Likely follow-ups:**
- *Why no Redux?* The state is small and local; a global store would add ceremony without benefit.
- *What does `StrictMode` do?* In development it double-invokes effects to expose bugs.

**Say it like this:** "React with hooks: `App.tsx` owns the shared state, such as the current result and report, and passes it down. Each viewer keeps its own UI state. It's small enough that a global store like Redux would be overkill."

### Q42. Why TypeScript instead of plain JavaScript?

**Answer:** TypeScript adds static types to JavaScript, which catches mistakes at build time. The frontend defines interfaces that mirror the backend's JSON, such as `PredictionResult`, `Report` and `Meshes`. Misspelling a field or using it wrongly then fails the build (`tsc -b`) instead of failing in front of the user.

**Reasoning:** Describe the benefit in terms of this project's API contract.

**Concept:** *Static typing* checks types before the code runs. TypeScript compiles away to plain JavaScript.

**Project example:**
- `frontend/src/api.ts`: interfaces and `req<T>()`.
- The build script runs `tsc -b && vite build`.
- Earlier, a Plotly axis-range type error was caught this way and fixed with `as [number, number]`.

**Likely follow-ups:**
- *Are the types generated from OpenAPI?* No, they are hand-written. Generating them from FastAPI's schema would remove drift. [[PROPOSED]]
- *Does TypeScript validate data at runtime?* No. Types are compile-time only.

**Say it like this:** "TypeScript gives me compile-time checks on the API contract. I mirrored the backend's JSON in interfaces, so a wrong field name fails the build. They're hand-written; generating them from the OpenAPI schema would be the next step."

### Q43. What are Vite and Tailwind?

**Answer:**
- **Vite** is the frontend build tool and dev server. In development it serves the source with instant reload and proxies `/api` to the backend. For production, `vite build` bundles the app into static files in `dist/`.
- **Tailwind CSS** is a utility-first CSS framework: you style elements with small classes like `rounded-lg bg-slate-900`. The project defines a few reusable utilities (`card`, `btn-primary`) with Tailwind v4's `@utility`.

**Reasoning:** One sentence each on what it is, then how it's used here.

**Concept:**
- A *bundler* combines many source files into optimised files for the browser.
- *Utility-first CSS* avoids writing custom stylesheets.

**Project example:**
- `vite.config.ts`: the proxy rewrite `p.replace(/^\/api/, '')`.
- `frontend/src/index.css`: `@utility card {...}`.
- Plotly is code-split with `lazy(() => import('./components/Mesh3D'))`.

**Likely follow-ups:**
- *Why lazy-load Plotly?* It is a large library, and most users open the 2D view first.
- *What serves the built app in Docker?* nginx.

**Say it like this:** "Vite is the dev server and bundler; in development it also proxies the API. Tailwind gives me utility classes for styling. I lazy-load the 3D component, because Plotly is heavy and not needed until you open that tab."

### Q44. What is Docker, and what does Docker Compose add?

**Answer:** Docker packages an application with everything it needs (OS libraries, Python, packages) into an **image**. A running image is a **container**, and it behaves the same on any machine. Docker Compose describes several containers and how they connect, in one YAML file.

This project has two containers:
- **backend:** FastAPI with CPU PyTorch;
- **frontend:** nginx serving the built React app and proxying `/api/` to `backend:8000`.

The model folder and samples folder are mounted read-only, and results are kept in a named volume.

**Reasoning:** Explain both the "why" (reproducibility) and the specific setup.

**Concept:**
- *Image vs container:* a template vs a running instance.
- *Volume:* storage that outlives the container.
- *Bind mount:* a host folder mapped into the container.

**Project example:** `docker-compose.yml`, `backend/Dockerfile` (non-root `appuser`, `HEALTHCHECK`), `frontend/Dockerfile` (a multi-stage build: Node builds the app, nginx serves it).

**Likely follow-ups:**
- *Why mount the model instead of baking it into the image?* The model can be swapped without rebuilding, and the image contains no weights.
- *Why a multi-stage frontend build?* The final image has only nginx and static files, not Node.

**Say it like this:** "Docker packages each service with its dependencies, and Compose wires them together. The backend container runs FastAPI with CPU PyTorch as a non-root user; the frontend container is nginx serving the built app and proxying the API. The model is mounted read-only, so you can swap it without rebuilding."

### Q45. What are environment variables, and which ones does the backend read?

**Answer:** Environment variables are key=value settings passed to a process from outside its code. They let the same code run with different configuration. The backend reads:
- `MODEL_CHECKPOINT`, `RESULTS_DIR`, `SAMPLES_DIR`;
- `DEVICE` (cuda, cpu, or auto when unset);
- `MAX_UPLOAD_MB` (default 200);
- `CORS_ORIGINS`;
- `MAX_RESULTS` (default 50).

Docker Compose also uses `MODEL_DIR`, `SAMPLES_HOST_DIR`, `BACKEND_PORT` and `FRONTEND_PORT` from `.env`. None of them are secrets.

**Reasoning:** Explain the purpose, list the real variables, and note that no secrets exist.

**Concept:** The *12-factor app* principle: keep configuration in the environment, not in the code.

**Project example:** `backend/app/config.py` (the `Settings` class); `.env.example` begins "No secrets are required by this application."

**Likely follow-ups:**
- *Why is `.env` gitignored if it has no secrets?* It's machine-specific (ports, paths), and it's a good habit for when secrets do appear.
- *When are they read?* Once, at import time; `settings = Settings()` is a module-level singleton.

**Say it like this:** "All runtime settings come from environment variables: model path, results folder, device, upload limit, CORS origins, how many results to keep. Docker reads ports and mount paths from `.env`. There are no secrets; there's no auth and no external service."

### Q46. What is pytest, and how many tests do you have?

**Answer:** pytest is Python's most popular testing framework. Test functions use plain `assert`, and *fixtures* provide reusable setup. There are **48 tests**, all passing, covering:
- data and label logic;
- preprocessing round-trips;
- model shapes and gradient flow;
- Swin internals;
- the TSA attention properties;
- loss values;
- metrics;
- report grounding;
- GPU augmentation;
- the loader;
- the full API flow.

They run without any real dataset: they use synthetic phantoms, and a tiny untrained model for the API.

**Reasoning:** Give the number, the scope, and how the tests run without data.

**Concept:** *Fixtures* are reusable setup, e.g. the `phantom` fixture in `conftest.py` builds a fake brain with nested tumour spheres.

**Project example:**
- `tests/conftest.py` (`make_phantom`);
- `tests/test_api.py` (saves a tiny UNet checkpoint, points `MODEL_CHECKPOINT` at it, uses `TestClient`);
- `python -m pytest -q tests` reports 48 passed.

**Likely follow-ups:**
- *Do the tests use real MRI?* No. Synthetic arrays only, and that is stated in the code comments.
- *Do they test accuracy?* No. Accuracy is measured by `evaluate.py` on real held-out patients.

**Say it like this:** "48 pytest tests, from label mapping and preprocessing through Swin internals and losses to the full API flow. They use synthetic phantoms and a tiny untrained model, so they test mechanics, not accuracy; accuracy is measured separately on real held-out patients."

### Q47. What is a Transformer and "self-attention", in simple terms?

**Answer:** Self-attention lets each token (here, a small image patch) look at every other token and take a weighted average of their information. The weights come from comparing a *query* vector with every *key* vector: softmax(QKᵀ/√d)V. A Transformer stacks layers of attention and small MLPs. Compared with convolutions, it captures long-range relationships directly.

**Reasoning:** Explain Q, K and V with an intuition, then why it's relevant for images.

**Concept:**
- **Query:** "what I'm looking for".
- **Key:** "what I contain".
- **Value:** "what I'll pass on".
- Dividing by √d keeps the softmax from becoming too peaked.

**Project example:** `WindowAttention.forward` computes q, k, v with `nn.Linear(dim, dim*3)` and calls `F.scaled_dot_product_attention`.

**Likely follow-ups:**
- *Why not attention over the whole image?* The cost grows with the square of the token count. Swin restricts attention to windows.
- *What is multi-head attention?* Several attentions in parallel, on different slices of the channel dimension.

**Say it like this:** "Attention lets each patch gather information from other patches, weighted by how relevant they are, using queries, keys and values. Transformers stack this with MLPs. It's good at long-range context, but it's quadratic in the number of tokens, which is why I used Swin's windowed version."

### Q48. What is data augmentation, and which augmentations do you use?

**Answer:** Augmentation creates random variations of the training samples, so the model sees more diversity and overfits less. This project uses:
- random left-right and front-back flips, each with probability 0.5, applied identically to the image and its label;
- with probability 0.5, a per-modality intensity scale of 0.9–1.1 and shift of −0.1 to +0.1, applied only inside the brain.

The same intensity change is applied to all three context slices of a modality, so the 2.5D stack stays consistent.

**Reasoning:** List the actual transforms and the subtle consistency rule.

**Concept:** Augmentations must be *label-preserving*: they shouldn't change what the correct answer is.

**Project example:** `gpu_augment` in `src/training/gpu_aug.py` (used by E2, E4, E5) and `SliceDataset._augment` (CPU, used by E1 and E3). The test `test_gpu_augment_properties` verifies consistent flips and parameter ranges.

**Likely follow-ups:**
- *Why no rotations or elastic deformations?* To keep it cheap and simple. Richer augmentation could help. [[PROPOSED]]
- *Why only inside the brain?* So the background stays exactly 0, which the brain mask logic relies on.

**Say it like this:** "Random flips, plus a small per-modality brightness and contrast change inside the brain. It's applied the same way across the three context slices so the 2.5D input stays coherent. It runs on the GPU for speed, and a test checks it's applied consistently to image and label."

### Q49. What are epochs, batches and iterations in your training?

**Answer:**
- A **batch** is the group of samples processed together: 16 slices here.
- An **iteration** (step) is one forward and backward pass on a batch. An optimiser update happens every 2 iterations because of accumulation.
- An **epoch** is usually one pass over the dataset. Here it is redefined as **6000 randomly drawn slices**, 60% of them containing tumour, re-drawn every epoch.

So an epoch is 375 batches, or about 188 optimiser updates.

**Reasoning:** Point out the non-standard epoch definition and why it exists: class balance and a fixed time per epoch.

**Concept:** *Oversampling* draws rare positive examples more often to counter class imbalance. Many slices contain no tumour at all.

**Project example:** `samples_per_epoch: 6000`, `tumor_fraction: 0.6` in `configs/base.yaml`; `SliceDataset.resample()`.

**Likely follow-ups:**
- *Does oversampling bias the predictions?* It can increase false positives on non-tumour slices. Validation is measured on full volumes, so that cost is visible in the scores.
- *How many training slices exist in total?* All the brain-containing slices of 339 patients. Each epoch samples a subset of them.

**Say it like this:** "A batch is 16 slices, and I update the weights every two batches. An epoch isn't a full pass; it's 6000 randomly drawn slices, 60% with tumour, re-sampled each epoch, which balances the classes and keeps epoch time fixed."
