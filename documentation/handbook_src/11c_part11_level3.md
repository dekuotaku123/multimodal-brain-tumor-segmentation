## Level 3: Architecture and Design

### Q50. Describe the overall architecture of the system.

**Answer:** Three layers.
1. **Browser client:** React + TypeScript. Owns the user interface and rendering.
2. **API server:** FastAPI routes in `main.py` handle HTTP, upload checks and status codes. A service layer, `InferenceService`, handles the model cache, persistence, slice rendering and meshes.
3. **ML package `src/`:** preprocessing, model, metrics and report. The same package is used by the training scripts.

A proxy sits in front of the API: Vite in development, nginx in Docker. Results are stored as files under `results/<id>/`. The model weights are a read-only file.

**Reasoning:** Start high-level and name the boundaries. Mention the shared ML package; it is the key design point.

**Concept:** *Layered architecture.* Each layer has one responsibility and talks only to its neighbours.

**Project example:** Diagrams d05 (high level) and d06 (modules). `backend/app/service.py` imports from `src.inference`, `src.evaluation`, `src.reporting`.

**Likely follow-ups:**
- *Why is the ML code outside the backend?* Training, evaluation and serving all use exactly the same preprocessing.
- *Where is state kept?* In the loaded model in memory and the result files on disk.

**Say it like this:** "It's three layers. A React client; a FastAPI app split into thin HTTP routes and a service class; and an ML package that both the training scripts and the API import. A proxy puts the frontend and API on one origin, and results are just files on disk keyed by a prediction ID."

### Q51. Why is the preprocessing code shared between training and the API?

**Answer:** To avoid **training/serving skew**. If the API normalised or cropped slightly differently from training, the model would get inputs it never saw and quietly perform worse. `preprocess_case` is the single implementation. `prepare_data.py` calls it to build the training cache, and `Predictor.predict` calls it at inference time.

**Reasoning:** Name the failure mode it prevents. That's what makes the design decision credible.

**Concept:** *Training/serving skew* is a mismatch between training-time and serving-time data processing. It is one of the most common production ML bugs.

**Project example:** The `src/data/preprocess.py` docstring: "shared by offline caching (training) and online inference (API), so training and serving preprocessing are identical by construction."

**Likely follow-ups:**
- *Is the evaluation also identical?* Yes. `evaluate.py` uses `Predictor.predict` on the raw NIfTI files, the same path as the API.
- *Any difference at all?* Training reads the cached float16 copy. Inference uses float32 computed on the fly. The difference is negligible.

**Say it like this:** "One preprocessing function, used for building the training cache, for evaluation and for the API. That rules out training/serving skew by construction, which is a classic source of silent accuracy loss in production."

### Q52. What is the role of `InferenceService`, and why separate it from the routes?

**Answer:** `InferenceService` holds everything that isn't HTTP:
- loading and caching the model (`load`);
- the GPU lock;
- running a prediction and writing its files (`run`);
- pruning old results;
- reading results back;
- rendering slice PNGs;
- computing and caching meshes.

The routes in `main.py` only parse requests, validate uploads and map exceptions to status codes. That separation keeps each piece testable and replaceable. A CLI or a job worker could call the service directly.

**Reasoning:** Identify the *service layer* pattern and its benefit.

**Concept:** *Separation of concerns*, via a service layer: transport (HTTP) is kept apart from business logic.

**Project example:** `service = InferenceService(settings)` in `main.py`. The routes call `service.run`, `service.report`, `service.slice_png` and `service.meshes`.

**Likely follow-ups:**
- *Is it a singleton?* Effectively yes: one module-level instance per process.
- *How is it tested?* Through the API tests, with a tiny model checkpoint.

**Say it like this:** "The routes just deal with HTTP: parsing, upload checks and turning exceptions into status codes. `InferenceService` does the real work: model caching, locking, prediction, persistence and rendering. That way the logic doesn't depend on FastAPI, and I could drive it from a worker queue later."

### Q53. Which design patterns can you point to in the code?

**Answer:**
- **Factory:** `build_model(cfg)` and `build_loss(cfg)` build the right class from a config string.
- **Strategy:** the loss is interchangeable (Dice+BCE or Dice+Focal) behind the same call signature, `loss(logits, target) -> (value, parts)`.
- **Service layer:** `InferenceService`.
- **Module-level singleton:** `settings = Settings()`, and one service instance.
- **Adapter:** `msd_to_brats` converts MSD labels into the internal BraTS convention, and both upload formats end up as the same dict of modality volumes.
- **Cache-aside:** meshes are computed on first request and saved as `mesh_<source>.json`.
- **Template method–like loop:** `Trainer.train`, with pluggable model, loss and loader.

**Reasoning:** Only claim patterns you can point to in the code.

**Concept:** Patterns are named, reusable solutions to common design problems.

**Project example:** `src/models/__init__.py`, `src/losses/dice_focal.py`, `backend/app/service.py` (`meshes`), `src/data/labels.py`.

**Likely follow-ups:**
- *Why a factory?* So each experiment is a YAML file, with no code change.
- *Dependency injection?* Light: the service receives `settings` in its constructor, and the tests swap settings through environment variables.

**Say it like this:** "A factory builds the model and loss from config, so each experiment is just a YAML file. Losses are interchangeable strategies, label conventions go through an adapter, meshes use cache-aside, and the API uses a service layer with a settings singleton."

### Q54. How do the frontend and backend communicate?

**Answer:** Over HTTP with JSON, plus PNG for slices. The frontend calls relative URLs under `/api` through a small `fetch` wrapper, `req<T>()`. That wrapper turns network failures and non-2xx responses into readable errors. The proxy (Vite or nginx) strips `/api` and forwards to FastAPI.

The main flow is:
1. A POST creates a prediction and returns its `prediction_id`.
2. Everything else is fetched by ID: the report, slices, mesh and download.

**Reasoning:** Describe the protocol, the routing and the error handling together.

**Concept:** *Client–server* with a *reverse proxy*: the client talks to one address, and the proxy forwards to internal services.

**Project example:** The `api` object in `frontend/src/api.ts`; `rewrite: (p) => p.replace(/^\/api/, '')` in `vite.config.ts`; `proxy_pass http://backend:8000/;` in `nginx.conf`.

**Likely follow-ups:**
- *Why PNG for slices instead of a big array?* Small, cacheable, and drawn directly into a canvas.
- *Are there WebSockets or streaming?* No. It is all plain request/response.

**Say it like this:** "Plain HTTP. The browser calls `/api/...` on its own origin, and the proxy strips the prefix and forwards to FastAPI. One POST creates the prediction; everything after that, the report, slices, mesh and download, is a GET by prediction ID."

### Q55. Why does the backend return label PNGs instead of coloured overlay images?

**Answer:** The label PNG stores the raw BraTS label value (0/1/2/4) as the pixel brightness. The browser colours it locally in `colorize()`. So toggling WT/TC/ET or changing the opacity needs **no new request**: it just recomputes a small array in the browser. Colours and region logic stay in one place on the client, and the server stays simple and cacheable.

**Reasoning:** Explain the interaction benefit and the caching benefit.

**Concept:** *Push presentation to the client* when it depends on UI state. Keep server responses stable and cacheable.

**Project example:**
- `slice_png` saves `mode="L"` (8-bit grayscale) with label values.
- `colorize()` in `SliceViewer.tsx` checks `v === 1 || v === 2 || v === 4`.
- The response carries `Cache-Control: max-age=3600`.

**Likely follow-ups:**
- *Why is a same-origin proxy needed for this?* Reading canvas pixels (`getImageData`) from a cross-origin image would be blocked unless CORS image headers were set.
- *Could you send all slices at once?* Yes, as a volume array. That is a larger first load; per-slice requests are lazy.

**Say it like this:** "The server sends the raw label values as a grayscale PNG, and the browser colours them. Toggling a region or changing opacity is then instant, with no round trip, and the server's images never change, so they cache well."

### Q56. How is data stored, and what does a result folder contain?

**Answer:** One folder per prediction ID inside `RESULTS_DIR`. It contains:
- `result.json`: the summary returned to the client;
- `report.json`: the report;
- `view.npy`: uint8 windowed modalities, shape (4, X, Y, Z), for the viewer;
- `pred.npy`: the label map;
- `gt.npy`: the ground truth, only if one was supplied;
- `prediction_seg.nii.gz`: the downloadable segmentation;
- `mesh_pred.json` and `mesh_gt.json`: created on first request.

Only the newest `MAX_RESULTS` = 50 folders are kept.

**Reasoning:** Be concrete. It's effectively the "database schema" of this project.

**Concept:** *File-based key-value storage*: the folder name is the key, and the files are the value.

**Project example:** `InferenceService.run` and `meshes`; diagram d08.

**Likely follow-ups:**
- *Why uint8 view volumes?* Displaying needs only 8 bits after windowing. It saves 4× the space and the slices are fast to read.
- *What is windowing?* Clipping intensities to the 0.5–99.5 percentile range inside the brain, then scaling to 0–255.

**Say it like this:** "Each prediction gets a folder named by its ID with JSON for the summary and report, compact uint8 arrays for the viewer, the label map, the NIfTI download, and lazily cached meshes. I keep the 50 newest, so it can't fill the disk."

### Q57. How does the system ensure the output regions are consistent?

**Answer:** Sigmoid outputs could predict ET without TC, or TC outside WT. After thresholding, the predictor converts the regions to a single BraTS label map, giving inner regions priority (ET→4, then TC→1, then WT→2). It then rebuilds the regions from that map. This enforces ET ⊆ TC ⊆ WT by union.

Because everything downstream (metrics, report volumes, PNGs, NIfTI, meshes) uses that same nested output, every number agrees with every other.

**Reasoning:** Explain both the mechanism and the consistency guarantee.

**Concept:** An *invariant* is a property that must always hold. Enforce it in one place, early.

**Project example:** `regions_to_brats` then `brats_to_regions` in `Predictor.predict`. Tests: `test_regions_to_brats_hierarchy` and the API test `test_predicted_regions_are_nested`.

**Likely follow-ups:**
- *Does this change the scores?* Slightly. It is the only post-processing, and it is documented.
- *Is it applied during training validation?* No. Per-epoch validation uses the raw thresholded regions.

**Say it like this:** "After thresholding, I turn the three masks into one label map where the inner regions win, then derive the regions back. That guarantees the nesting, and since the metrics, report, images and download all use that one result, they're consistent with each other."

### Q58. How are errors handled across layers?

**Answer:**
- **Validation errors** (`ValidationError`, `ValueError`, e.g. misaligned affines, missing modalities, bad labels) become **422**.
- **Upload problems** (extension, size, gzip, header) become **400 or 413**.
- **Model not loaded** (`RuntimeError`) becomes **503**.
- **Unknown IDs** become **404**; an **out-of-range slice** becomes **416**.
- **Other unexpected exceptions while reading NIfTI** become **400** with the exception type and message.
- **If the model fails to load at startup**, the service stores the error instead of crashing; `/health` reports `degraded` with the reason.
- **In the frontend**, `req()` extracts `detail` and shows it in a red status panel.

**Reasoning:** Trace an error from where it's raised to what the user sees.

**Concept:** *Fail fast, fail loudly*: invalid input raises an error instead of being silently "fixed". Plus *graceful degradation*: the API stays up even without a model.

**Project example:**
- the `try/except` chain in `predict()` in `main.py`;
- `InferenceService.load` catches exceptions into `load_error`;
- the `finally: shutil.rmtree(tmp)` cleanup.

**Likely follow-ups:**
- *Is there logging?* Only uvicorn's access logs and printed training logs. No structured logging. [[PROPOSED]]
- *A gap?* `predict_sample` doesn't catch `ValidationError` from `load_msd_case`, so a corrupt sample file would give a 500.

**Say it like this:** "Errors are typed and mapped: validation problems become 422, bad files 400 or 413, a missing model 503, unknown IDs 404. If the model fails to load, the API still starts and `/health` explains why, and the frontend shows the server's message rather than a generic failure."

### Q59. How does the system scale today, and where are the bottlenecks?

**Answer:** Today it handles **one inference at a time per process**: there is a `threading.Lock` around `predict`, and uvicorn runs one worker. Other requests (health, slices, reports) are still served, because inference runs in a thread pool. The bottlenecks are:
- **model inference**, especially on CPU (about 11 s per volume in Docker);
- **NIfTI decompression and preprocessing**, which is CPU-bound;
- **memory**: each request holds several full volumes in RAM;
- **the local disk** for results.

**Reasoning:** Identify the serialisation point and the resource limits honestly.

**Concept:** *Throughput vs latency.* The lock caps throughput at about 1/inference_time requests per second.

**Project example:** `self._lock = threading.Lock()  # one GPU inference at a time`; `--workers 1` in the Dockerfile.

**Likely follow-ups:**
- *How would you scale?* A job queue with N GPU workers, object storage for results, and a stateless API behind a load balancer. [[PROPOSED]]
- *Why the lock?* To avoid GPU out-of-memory and contention from concurrent forward passes.

**Say it like this:** "It's deliberately single-inference: one worker process and a lock around the model call. Other endpoints keep responding, but throughput is one volume at a time. The bottlenecks are inference itself, especially on CPU, plus memory per request. To scale, I'd move to a queue with GPU workers and shared storage."

### Q60. Why a 2.5D model instead of a full 3D network?

**Answer:** The constraints were memory and the training budget: a 6 GB laptop GPU and roughly an hour per experiment. 3D networks on 240×240×155 volumes need patch-based training and much more memory. 2.5D gives some through-plane context (±1 slice) at 2D cost: peak training memory was about 1.1 GB at batch 16. The trade-off is weaker long-range context along the vertical axis.

**Reasoning:** Constraint → choice → cost.

**Concept:**
- *Receptive field* is how much of the input one output pixel can "see".
- *Through-plane* means along the slice axis.

**Project example:** `model_benchmark.json` (Swin-UNet: 1.12 GB peak, 122 training slices/s); `context: 1`.

**Likely follow-ups:**
- *Would 3D be better?* Usually yes on BraTS, given enough compute. [[PROPOSED]]: Swin-UNETR 3D on a larger GPU.
- *Could you widen the context?* Yes: `context: 2` gives 20 channels. That is a config change.

**Say it like this:** "On a 6 GB GPU, a 3D model would have needed small patches and long training. 2.5D gives the network the neighbouring slices for some 3D context at 2D cost, about a gigabyte of memory. I'd go 3D with more compute."

### Q61. Why a hybrid Swin encoder + CNN decoder rather than a pure Transformer or pure CNN?

**Answer:**
- **The Swin encoder** gives attention-based context within windows, plus cross-window mixing through the shifted windows.
- **The CNN decoder with skip connections** recovers precise boundaries at full resolution.
- **The conv stem** adds full- and half-resolution skips (s0, s1), which the Swin can't give: its patch embedding starts at 1/4 resolution.

A pure Transformer decoder is heavier and weaker at fine detail. A pure CNN is the baseline (E1).

**Reasoning:** Explain what each half contributes. The conv stem is the subtle but important part.

**Concept:** *Skip connections* pass high-resolution encoder features to the decoder, so fine detail lost in downsampling is restored.

**Project example:** `SwinUNet.__init__`: `stem0` (24 channels @192), `stem1` (32 @96), the encoder dims [48, 96, 192, 384], and `up4`…`up0`.

**Likely follow-ups:**
- *Did the hybrid beat the CNN?* Numerically yes (0.815 or 0.822 vs 0.813), but not significantly.
- *Where does the Swin stop?* At 6×6 resolution, the bottleneck.

**Say it like this:** "The Swin encoder brings attention-based context; the CNN decoder with skip connections brings back sharp boundaries. Because Swin starts at quarter resolution, I added a small conv stem to provide full- and half-resolution skips. The pure-CNN U-Net is my baseline."

### Q62. Why did you shrink Swin-T (embed 48, depths 2-2-2-2, window 6)?

**Answer:**
- **Embed 48, depths 2-2-2-2:** to match the baseline's capacity (about 7–8 M parameters) and fit the laptop GPU and time budget. The Swin encoder is 5.13 M parameters, versus about 28 M for Swin-T.
- **Window 6 instead of 7:** the feature maps are 48, 24, 12 and 6 pixels wide (192/4 = 48, then halved each stage), and every one must be divisible by the window size. 7 doesn't divide 48.
- **No ImageNet pretraining:** the input has 12 MRI channels, not 3 RGB channels.

**Reasoning:** Each change has a concrete reason. This shows the parameters weren't arbitrary.

**Concept:** *Window divisibility:* window attention partitions the map into non-overlapping w×w tiles, so the map size must be a multiple of w.

**Project example:** `SwinEncoder.__init__` raises `ValueError("Stage i resolution ... not divisible by window ...")`; the comparison table in `docs/ARCHITECTURE.md`.

**Likely follow-ups:**
- *Doesn't a smaller model hurt?* Possibly. But fair comparison with the baseline mattered more.
- *Pretraining options?* Self-supervised pretraining on MRI, or adapting the first layer of ImageNet weights. [[PROPOSED]]

**Say it like this:** "I halved the width and used two blocks per stage to keep it comparable to the 8-million-parameter U-Net and within my GPU budget. The window is 6 because 192/4 gives 48, 24, 12, 6, all divisible by 6 but not by 7. With 12 MRI channels, ImageNet weights don't transfer directly, so it trains from scratch."

### Q63. How do configs work, and why YAML plus deep merge?

**Answer:** `configs/base.yaml` holds the shared defaults: data, training hyperparameters, loader settings. Each experiment file overrides only what differs, e.g. `e3_swin_dicefocal.yaml` sets the model and loss. `load_config` deep-merges the two, then applies command-line overrides like `-o train.epochs=2`. The final config is saved into the checkpoint and into `config.json`, so every result records exactly how it was produced.

**Reasoning:** The value is reproducibility, plus minimal duplication.

**Concept:** *Configuration as data:* experiments differ in config, not in code. A *deep merge* combines nested dictionaries key by key.

**Project example:** `deep_merge` and `load_config` in `src/training/config.py`; `"config": self.cfg` in the checkpoint; `artifacts/checkpoints/E*/config.json`.

**Likely follow-ups:**
- *How does the backend know the architecture?* It reads the config stored inside `model.pt` and calls `build_model(cfg)`.
- *Why not Hydra?* A 27-line merge was enough.

**Say it like this:** "A base YAML holds the defaults, each experiment overrides a few keys, and I can override from the command line. The merged config is saved inside every checkpoint, so the backend can rebuild the exact architecture and every result is traceable."

### Q64. How does the backend know which architecture to build when it loads `model.pt`?

**Answer:** The checkpoint stores both `model` (the state dict) and `config`. `load_checkpoint_model` reads the config and calls `build_model(cfg)`. For TSA models, it also restores the text tokens from the state dict (`tokens.emb`, `tokens.mask`), or sets the number of learned tokens from the stored tensor's shape. Then it loads the weights.

**Reasoning:** Self-describing artefacts avoid mismatches between code and weights.

**Concept:** A *self-describing artefact* carries the metadata needed to use it.

**Project example:** `load_checkpoint_model` in `src/inference/predictor.py`; `export_model.py` keeps `config`, `epoch` and `best_metric`.

**Likely follow-ups:**
- *What if the code changes the architecture later?* `load_state_dict` (strict by default) would fail loudly. Versioning the model format would help. [[PROPOSED]]
- *Security of `torch.load`?* `weights_only=False` unpickles arbitrary objects, so only load trusted checkpoints.

**Say it like this:** "The checkpoint carries its own config, so loading means: read the config, build that model with the same factory used in training, then load the weights, including the text tokens for attention models. Since it uses pickle, I only load checkpoints I trust."

### Q65. Why sample slices with 60% tumour instead of using all slices?

**Answer:** Most axial slices contain no tumour, and ET is tiny even where tumour exists. Sampling uniformly would make the model see mostly empty slices, and learning would be slow. Drawing 60% of each epoch's 6000 slices from tumour slices concentrates learning where it matters. The empty slices are still 40%, so the model also learns not to hallucinate tumour.

**Reasoning:** Class imbalance → a sampling strategy, while keeping negatives.

**Concept:** *Class-balanced sampling* addresses imbalance at the sampling level. The loss (Dice, Focal) addresses it at the objective level.

**Project example:** `SliceDataset.resample()` draws with replacement from `tumor_idx` and `empty_idx`; `index.json` stores per-slice tumour flags computed in `prepare_data.py`.

**Likely follow-ups:**
- *Why with replacement?* It's simple and gives a fixed epoch size. Some slices repeat within an epoch.
- *Is evaluation biased?* No. Evaluation uses every slice of each volume.

**Say it like this:** "Most slices have no tumour, so uniform sampling would waste most of the training on background. I draw 60% tumour slices and 40% empty ones each epoch, so it learns the tumour and still learns to say 'nothing here'. Evaluation always uses full volumes, so any bias shows up in the scores."

### Q66. Why combine Dice with Focal or BCE instead of using one loss?

**Answer:**
- **Dice** directly optimises the overlap metric and is insensitive to the huge background. But its gradients can be noisy, and on its own it gives no per-pixel calibration.
- **BCE** gives a stable per-pixel gradient, but it is dominated by easy background pixels.
- **Focal** reweights BCE by (1−p_t)^γ, so easy pixels count little and the hard, uncertain tumour boundary dominates.

Combining a global overlap loss with a per-pixel loss is standard and stable.

**Reasoning:** Explain what each term fixes in the other.

**Concept:** *Hard example mining:* focal loss down-weights well-classified examples automatically.

**Project example:** `DiceFocalLoss` and `DiceBCELoss` in `src/losses/dice_focal.py`. E3 vs E2: +0.007 mean Dice and +0.016 TC, not significant overall. The TC-only difference (E2−E3 TC CI excludes 0) is significant.

**Likely follow-ups:**
- *Why γ = 2?* It's the standard value from the focal loss paper; it wasn't tuned.
- *Why no α?* Dice already handles the class balance. α is supported but unused.

**Say it like this:** "Dice targets the overlap metric and ignores the background, and the pixel-wise term gives stable gradients. Focal goes further by down-weighting the millions of easy background pixels, so the gradient focuses on the boundary. Swapping BCE for Focal gave a consistent but non-significant gain overall, and a significant gain on tumour core."

### Q67. Why per-patient 3D evaluation in the original grid?

**Answer:**
- **Per patient:** clinically, the patient is the unit, so each patient should count equally. Pooling all voxels would let large tumours dominate.
- **Original 240×240×155 grid:** this checks the whole pipeline, including cropping and un-cropping. It is comparable with the original labels read from the raw NIfTI, not the cached copy.

Macro (mean over patients) is the headline number. Micro (pooled voxels) is reported too.

**Reasoning:** Evaluation design determines what the number means.

**Concept:**
- *Macro averaging* averages per-unit scores.
- *Micro averaging* pools everything first.

**Project example:** `scripts/evaluate.py` loads `labelsTr/<case>.nii.gz` and calls `Predictor.predict`; `aggregate()` returns both mean and `micro_dice`.

**Likely follow-ups:**
- *Why is micro Dice higher?* Large tumours are easier and dominate the pooled sum.
- *Is there a difference during training?* Per-epoch validation runs on the cropped cache, without hierarchy enforcement, to be fast.

**Say it like this:** "Each patient counts once, because that's how it'd be used, and I evaluate in the original 240-cubed-ish grid from the raw files. That tests the crop and paste-back as well as the model. I report pooled Dice too, but the headline is the per-patient average."

### Q68. How did you choose which model to deploy, and why not choose by test score?

**Answer:** By **full-validation mean Dice** on 73 patients. E3 had 0.826, the best of the five. The test split is used once, only to report. If I had picked by test score, I'd have chosen E5 (0.823 vs 0.822), and the reported test number would then be optimistically biased: selection itself overfits to the test set.

**Reasoning:** This is a classic methodology check. Answer it crisply.

**Concept:** *Test-set contamination through model selection.* Any decision made using the test set makes its score optimistic.

**Project example:** The README table (full val: E3 0.826, E5 0.816); `artifacts/checkpoints/deploy/model_card.json` points to E3 epoch 32.

**Likely follow-ups:**
- *E5 has better ET; isn't it better?* The bootstrap shows E3 and E5 tie on the mean; E5 is better on ET and E3 on TC/WT.
- *Was the threshold tuned?* No.

**Say it like this:** "I chose E3 by the full validation split, where it was best at 0.826. On test, E5 is a hair higher, but picking by test would make my reported number biased, and the bootstrap says they're tied anyway."

### Q69. Why save `last.pt` and `best.pt` separately, and what is in each?

**Answer:**
- **`last.pt`** is the full training state, written every epoch: model, optimiser, scheduler, epoch, best metric, early-stopping counter, history, config, and all RNG states. Its only purpose is resuming exactly where training stopped.
- **`best.pt`** has only the weights, config, epoch and metric of the best epoch so far. It is the candidate for evaluation and export.

**Reasoning:** Two needs: crash recovery vs model selection.

**Concept:** *Checkpointing for resumability:* saving all state, including RNG, means a resumed run continues as if uninterrupted.

**Project example:** `Trainer._state` and `_save`; `_maybe_resume`. This mattered in practice: training processes were killed by memory pressure several times and resumed from `last.pt`.

**Likely follow-ups:**
- *How is `last.pt` written safely?* Write `last.pt.tmp`, then atomically `replace()` it.
- *Why are the `last.pt` files not on GitHub?* They're large and only needed to resume.

**Say it like this:** "`last.pt` is the full resumable state, including optimiser, scheduler and RNG, written atomically every epoch. `best.pt` is just the best weights and config. That paid off: training got killed by low memory several times and simply resumed."

### Q70. How would the architecture change for many concurrent users? [[PROPOSED]]

**Answer:**
1. Make `POST /predict` asynchronous: store the uploads in object storage and put a job on a queue (e.g. Redis or SQS). Return `202 Accepted` with a job ID; the client polls or uses a WebSocket.
2. Run GPU worker processes that each load the model once and pull jobs. Scale the number of workers with queue length.
3. Store results in object storage (S3) and metadata in PostgreSQL.
4. Run stateless API replicas behind a load balancer.
5. Put a CDN or cache in front of the slice PNGs.
6. Add authentication, rate limiting, and metrics and tracing.

**Reasoning:** Separate the request path from the heavy compute. Make state shared, not local.

**Concept:** The *asynchronous job queue* pattern decouples accepting work from doing it, so slow jobs don't tie up HTTP connections.

**Project example:** Today `InferenceService` already separates the work from HTTP, so it could become the worker's core almost unchanged. `result_dir`-style ID lookups map directly onto object-storage keys.

**Likely follow-ups:**
- *GPU utilisation?* Batch slices across jobs, and use TensorRT/ONNX with fp16. [[PROPOSED]]
- *Why not just more uvicorn workers?* Each would load the model and contend for one GPU, and the local results folder isn't shared.

**Say it like this:** "I'd split accepting a job from running it: the API stores uploads in object storage, enqueues a job and returns an ID, and GPU workers pull jobs with the model preloaded. Results go to S3 with metadata in Postgres, and the API becomes stateless behind a load balancer. The service class is already separated from HTTP, so it moves into the worker cleanly."

### Q71. Why does the frontend restore results from the URL hash?

**Answer:** After a prediction, `App.tsx` sets `window.location.hash = prediction_id`. When the page loads, if the hash is a 32-character hex ID, it fetches `/results/{id}`. So reloading the page doesn't lose the result, and a link can be shared, as long as the result hasn't been pruned.

**Reasoning:** A tiny feature that shows thought about the user experience and about statelessness.

**Concept:** *URL as state:* putting identifying state in the URL makes views bookmarkable. A hash avoids needing server routes.

**Project example:** `if (/^[0-9a-f]{32}$/.test(id)) api.result(id)...` in `App.tsx`.

**Likely follow-ups:**
- *Security?* IDs are random UUID4s (122 bits), so they can't be guessed. But anyone with the link can see the result; there is no auth.
- *Why hash instead of path routing?* No router library, and nginx's `try_files` already serves `index.html` for any path.

**Say it like this:** "The prediction ID goes into the URL hash, so a reload or a shared link reopens the same result. IDs are random UUIDs, so they're not guessable, though without auth anyone with the link can view it."

### Q72. Why mount the model read-only into the container rather than baking it into the image?

**Answer:**
- The image stays generic: you can swap models without rebuilding.
- The image doesn't carry the weights, which is good for licensing and size.
- Read-only means the container can't modify or corrupt the model.

`docker-compose.yml` maps `${MODEL_DIR}:/models:ro`, and `MODEL_CHECKPOINT=/models/model.pt`.

**Reasoning:** Treat the code artefact and the model artefact separately, each with its own lifecycle.

**Concept:** *Immutable infrastructure:* images are built once and configured at runtime. The model is a deployable artefact with its own version.

**Project example:** `.dockerignore` excludes `artifacts`, so the image never contains checkpoints. `backend/Dockerfile` sets `ENV MODEL_CHECKPOINT=/models/model.pt`.

**Likely follow-ups:**
- *How would you roll out a new model?* Export it, place it with a new name/hash, point `MODEL_CHECKPOINT` at it, and restart. [[PROPOSED]]: blue-green or canary deployment.
- *Is the hash verified on load?* No. Verifying against `model_card.json` would be easy. [[PROPOSED]]

**Say it like this:** "The image is just code; the model is mounted read-only at runtime. Swapping models is a config change rather than a rebuild, the image never ships weights, and the container can't corrupt the model file."

### Q73. What trade-offs did you make in the data pipeline for training?

**Answer:**
- **Preprocess once and cache as float16 `.npy`** (about 21 GB). Costs disk space, saves recomputing NIfTI decompression and normalisation every epoch.
- **float16 storage:** halves disk use and I/O. The precision loss is irrelevant for z-scored intensities clipped to ±5.
- **seek+read of just the needed slices**, instead of memmap. Avoids a Windows working-set growth that triggered out-of-memory kills.
- **Thread-based prefetch with GPU augmentation**, instead of multi-process DataLoader workers. On Windows each worker process re-imports torch (about 1.7 GB each). This was about 2.5× faster than the original pipeline.

**Reasoning:** Each choice came from a measured problem.

**Concept:** *I/O-bound pipelines:* keep the GPU fed by overlapping loading with compute.

**Project example:** `prepare_data.py` (`img.astype(np.float16)`); `SliceDataset._read_slices`; `ThreadedBatchLoader`; `gpu_augment`; the tests `test_seek_read_matches_full_load` and `test_threaded_loader_matches_order`.

**Likely follow-ups:**
- *Why does threading work despite Python's GIL?* File reads and NumPy operations release the GIL, and augmentation runs on the GPU.
- *Does the order stay deterministic?* Yes. Batches follow `epoch_indices`, and a test checks it.

**Say it like this:** "I preprocess once into a float16 cache, read only the slices I need with seek and read, assemble batches in background threads and augment on the GPU. Each of those came from a real problem on Windows, memory growth or worker processes eating RAM, and together they made training about two and a half times faster."

### Q74. What is the contract between the training cache and the dataset class?

**Answer:** For each case, `prepare_data.py` writes:
- `image.npy`: float16, shape (Zk, 4, 192, 192), in modality order t1, t1ce, t2, flair;
- `seg.npy`: uint8, shape (Zk, 192, 192), BraTS labels;
- `meta.json`;
- and globally, `index.json` with per-slice tumour flags.

`SliceDataset` relies on exactly this layout. It parses the `.npy` header for the shape and data offset, reads the needed rows, builds the 12-channel context stack and converts the labels to regions.

**Reasoning:** Interfaces between pipeline stages are a design concern too.

**Concept:** A *data contract* is an agreed format between producer and consumer. Breaking it silently corrupts training.

**Project example:** The docstring at the top of `src/data/dataset.py`; `process()` in `prepare_data.py`.

**Likely follow-ups:**
- *What if the cache is stale?* `process()` skips cases whose `meta.json` exists. Delete the cache to rebuild.
- *Is the cache validated?* `prepare_data` asserts label conversions and counts the tumour voxels lost by cropping (0 on all cases).

**Say it like this:** "The prep script writes a fixed layout per case: a float16 image array, a uint8 label array and metadata, plus a global index of tumour slices. The dataset class reads that layout directly, so it's a small explicit contract between the two stages."

### Q75. What did you deliberately leave out, and why?

**Answer:**
- **No authentication or user accounts:** a single-user research demo.
- **No database:** ID lookups only.
- **No async job queue:** one user, a few seconds per job.
- **No test-time augmentation or ensembling:** it is implemented (`tta_flip` exists in `predict_slices`) but off, to keep evaluation simple.
- **No connected-component post-processing:** to report the raw model honestly.
- **No 3D model.**
- **No calibration.**
- **No DICOM support:** preprocessing assumes BraTS-style inputs.

**Reasoning:** Interviewers value knowing what you *didn't* do and why.

**Concept:** *YAGNI* ("you aren't gonna need it"): don't build infrastructure before you need it, but know what you'd add.

**Project example:** `tta_flip=False` default in `predict_slices`; the README "Limitations" and "Future work" sections.

**Likely follow-ups:**
- *Which omission is riskiest?* No auth, if this were ever exposed publicly.
- *Which would most improve accuracy?* A 3D context or ensembling, plus pretraining.

**Say it like this:** "I left out auth, a database and a job queue because it's a single-user research tool, and I left out post-processing and TTA so the reported numbers are the plain model. I know exactly what I'd add for production or for more accuracy."

### Q76. How would you add a new model architecture to this codebase?

**Answer:**
1. Write the module in `src/models/new.py` with the signature `forward(x) -> (B, 3, H, W)` logits.
2. Add a branch to `build_model` in `src/models/__init__.py` for `m["name"] == "new"`.
3. Create `configs/e6_new.yaml` with `model: {name: new, ...}`.
4. Run `python scripts/train.py configs/e6_new.yaml`, then `scripts/evaluate.py` on its `best.pt`.
5. Add its name to `EXPS` in `paired_stats.py` and `make_figures.py`.

The backend needs no changes: it builds whatever the checkpoint's config says.

**Reasoning:** Shows the factory and config design pays off.

**Concept:** The *open/closed principle* (in spirit): extend by adding new code, not by modifying existing callers.

**Project example:** `build_model` currently handles `unet` and `swin_unet`; the API path through `load_checkpoint_model` is generic.

**Likely follow-ups:**
- *Any input constraints?* 12 channels in, 192×192, and 3 outputs.
- *Would the tests need updating?* Add shape and gradient-flow tests like `test_unet_shapes`.

**Say it like this:** "Write the module, register it in the model factory, add a YAML config, then train and evaluate with the existing scripts. The backend doesn't change at all, because it builds whatever architecture the checkpoint's config describes."
