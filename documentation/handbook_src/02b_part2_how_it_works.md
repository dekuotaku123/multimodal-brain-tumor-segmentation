### Stage 11 — Metrics, viewer volumes, saved files and the report

- **Component:** `InferenceService.run()` in `backend/app/service.py`, using `case_metrics` (`src/evaluation/metrics.py`) and `build_report` (`src/reporting/report.py`).
- **Processing, in order:**
  1. **Shape check:** if a ground truth was supplied, its shape must equal the prediction's shape, otherwise `ValueError` → 422.
  2. **Metrics (only with ground truth):** `case_metrics(regions, gt, spacing)` computes, for each of WT, TC and ET: Dice, IoU, precision, recall (= sensitivity), specificity, the raw counts (true/false positives and negatives) and **HD95** — the 95th-percentile distance in millimetres between the predicted and true surfaces (Part 8 explains it). Without ground truth, metrics are `None`; the system cannot know how accurate a prediction is.
  3. **Brain mask again**, from the original (uncropped) volumes.
  4. **Viewer volumes:** for each modality, the 0.5th and 99.5th percentiles of brain intensities define a display window; values are stretched to 0–255 and stored as 8-bit integers (`uint8`). This is a display-only copy, four times smaller than float32, and it makes slice images look good regardless of scanner brightness.
  5. **Files written** into `RESULTS_DIR/<prediction_id>/`:

| File | Contents | Used by |
|---|---|---|
| `view.npy` | (4, X, Y, Z) uint8 display copies of the modalities | Slice PNG endpoint |
| `pred.npy` | (X, Y, Z) uint8 label map, values 0/1/2/4 | Slice PNGs, 3D meshes |
| `gt.npy` | Ground-truth label map (only if supplied) | GT overlays and meshes |
| `prediction_seg.nii.gz` | The label map as NIfTI, with the input's affine | Download link |
| `report.json` | The evidence-grounded report | Report endpoint |
| `result.json` | Summary returned to the client | Results endpoint |
| `mesh_pred.json`, `mesh_gt.json` | Created later, on the first 3D request | 3D view (cache) |

  6. **Report:** `build_report(...)` computes, per region, voxel count, volume in mL, number of connected components (separate blobs), the fraction in the largest blob, axial slice range, the slice with the largest cross-section and its area in mm², bounding-box extent in mm, centroid, and the mean predicted probability inside the region. It also computes proportions (TC/WT, ET/WT, ET/TC, edema-only volume). It then writes **findings** — sentences built from templates filled with these numbers, such as "Predicted whole tumor ... volume: 117.5 mL". It adds a fixed **disclaimer** and a note that probabilities are uncalibrated. If ground truth was supplied, it adds a `ground_truth_comparison` table. No sentence mentions diagnosis, grade, prognosis or treatment; `tests/test_metrics_report.py::test_report_grounded` checks for those words.
  7. **`result.json`:** prediction ID, source ("upload" or "sample:NAME"), `meta`, timing, `has_ground_truth`, metrics, model info (experiment, epoch, device) and region volumes. It is serialised with a custom converter, `_np_default`, because Python's JSON library cannot serialise NumPy number types.
  8. **`_prune()`:** lists all result folders sorted by modification time and deletes all but the newest `MAX_RESULTS` (default 50). Without this, the disk would fill up over time.
- **Output:** the `result.json` content as a Python dictionary.
- **Next:** FastAPI returns it as the HTTP response.

### Stage 12 — The response reaches the browser

- **What happens:** FastAPI sends **HTTP 200** with the JSON body. In `UploadPanel.run()`, the status changes to "Done in X s (model inference Y s on cuda)" and `onResult(r)` passes the result up to `App.tsx`.
- **Processing in `App.tsx`:**
  1. `setResult(r)` stores it and switches to the **2D viewer** tab.
  2. A `useEffect` sets `window.location.hash` to the prediction ID (bookmarkable).
  3. It fetches the report: `GET /results/{id}/report`. The backend's `service.report()` validates the ID and reads `report.json`.
  4. When the report arrives, `setJump(report.region_statistics.WT.max_area_axial_slice)` tells the viewer to open at the slice where the whole tumour is largest — the most informative slice to show first.
- **Next:** the viewer components request images.

### Stage 13 — The 2D viewer: slice PNGs and colouring in the browser

![Figure: how frontend components call the API after a prediction](ARCHITECTURE_DIAGRAMS/d07_component_interaction.mmd)

This sequence diagram shows the conversation after the prediction. The app fetches the report; the slice viewer requests two PNG images per panel (one MRI slice and one label slice); the backend cuts the slice from the saved arrays and encodes a PNG; the browser colours the label image and draws both on a canvas. The 3D component requests meshes, which the backend computes once and then serves from a cache file.

- **Component:** `frontend/src/components/SliceViewer.tsx` (`SliceViewer`, `Panel`, `colorize`) and `service.slice_png()` behind `GET /results/{id}/slice/{layer}/{axis}/{index}.png` in `main.py`.
- **Defaults:** FLAIR modality, axial plane, overlay "prediction", opacity 0.5, all three regions visible. If ground truth exists, the view starts in **GT vs Prediction** mode (two panels side by side).
- **Backend processing for one PNG:**
  - `layer` must be one of `t1, t1ce, t2, flair, pred, gt`; `axis` one of `axial, coronal, sagittal`. FastAPI rejects anything else with 422 automatically, because the parameters are typed with `Literal[...]`.
  - The array is opened with `np.load(..., mmap_mode="r")`. **Memory-mapping** reads only the bytes needed for one slice instead of the whole file.
  - `np.take` cuts out the slice along the chosen axis. An out-of-range index gives **416**.
  - `np.rot90` rotates it into the usual display orientation.
  - Pillow encodes it as an 8-bit grayscale PNG. For `pred`/`gt` the pixel values are the raw labels 0, 1, 2, 4 — almost black to the eye, but exact data for the browser.
  - The response carries `Cache-Control: max-age=3600`, so the browser reuses images it has already fetched for an hour.
- **Frontend processing:**
  - `loadBitmap()` fetches each PNG and decodes it into an `ImageBitmap`.
  - `colorize()` walks over every pixel of the label image. Value 1, 2 or 4 → yellow (WT); 1 or 4 → red (TC); 4 → blue (ET), each only if that region's checkbox is on. Later rules overwrite earlier ones, so inner regions are drawn on top. Alpha (transparency) comes from the opacity slider. Unlabelled pixels become fully transparent.
  - The `Panel` draws the MRI slice, then the coloured overlay, onto a 384 × 384 `<canvas>`, applying zoom and pan, with image smoothing off so individual voxels stay sharp.
- **Why colour in the browser instead of on the server?** Toggling a region, changing opacity, zooming and panning need **no new request** — only `colorize` and the canvas redraw run again. Only changing slice, modality or plane fetches new PNGs.
- **Interactions:** slice slider and mouse wheel (change slice), Ctrl/Shift + wheel or +/− buttons (zoom 1× to 8×), drag (pan), modality buttons, plane buttons, view modes (Single, GT vs Prediction, All modalities). Below the viewer, `ModalityPreview` shows all four modalities at the middle axial slice.

### Stage 14 — The 3D view: meshes

- **Component:** `frontend/src/components/Mesh3D.tsx` (loaded lazily with `React.lazy`, so the large Plotly library is downloaded only when the 3D tab is opened), and `service.meshes()` behind `GET /results/{id}/mesh?source=pred|gt`.
- **Backend processing:**
  1. If `mesh_<source>.json` exists, return it (cache hit).
  2. Otherwise load `pred.npy` (or `gt.npy`), rebuild the three region masks, and call `region_mesh()` from `src/inference/visualize.py` for each.
  3. `region_mesh` skips regions with fewer than 10 voxels, lightly smooths the mask (Gaussian filter, sigma 0.8), pads it, and runs **marching cubes** (from scikit-image), an algorithm that turns a 3D mask into a surface made of triangles. It starts with a step of 2 voxels and increases the step until the mesh has at most 60,000 triangles, to keep the browser responsive.
  4. Vertex coordinates (x, y, z in mm) and triangle indices (i, j, k) are written to the cache file and returned.
- **Frontend:** Plotly draws a `mesh3d` trace per region, coloured like the 2D overlays, with WT very transparent (opacity 0.18), TC semi-transparent (0.45) and ET nearly opaque (0.9), so the nested structure is visible. The axes span the whole scan volume in millimetres, so the tumour is shown in its true position and size. The user can rotate, zoom, hide regions and switch between prediction and ground truth.

### Stage 15 — The report tab and the download

- **`ReportPanel`** (`ResultPanels.tsx`) shows the disclaimer, the findings list, a button "Show largest WT cross-section (axial N)" that jumps the 2D viewer to that slice, the proportions, the confidence note and a link to the Markdown version (`/results/{id}/report?format=md`, produced by `report_markdown`).
- **`StatsPanel`** shows the three volumes, a per-region table (voxels, axial range, connected components, mean probability), the ground-truth metrics if available, timings, the grid size and the **Download segmentation (NIfTI)** link.
- **Download:** `GET /results/{id}/download/prediction_seg.nii.gz` returns the file with `FileResponse`. It can be opened in standard tools such as ITK-SNAP or 3D Slicer, or loaded in Python with nibabel.

### Every retrieval endpoint validates the ID

All `/results/{id}/...` endpoints go through `service.result_dir(pid)`, which calls `valid_id()`: the ID must be exactly 32 characters from `0-9a-f`. Anything else (for example `..%2f..%2fetc`) returns `None` → **404**, before any file path is built. This blocks **path traversal**, an attack where a crafted ID tries to read files outside the results folder. `tests/test_api.py::test_unknown_and_malformed_ids` covers it.

## 2.4 One real example traced end to end: BRATS_004

BRATS_004 is a patient from the held-out **test** split — never used for training or model selection. These numbers come from running the deployed E3 model on this case through the app. Follow the shapes; they are the best way to understand the pipeline.

| Step | Component | What the data looks like |
|---|---|---|
| 1. Input file | `samples/BRATS_004/image.nii.gz` | One 4D NIfTI, shape (240, 240, 155, 4), channels FLAIR, T1, T1ce, T2; label file with MSD values {0, 1, 2, 3} |
| 2. Load | `load_msd_case` | Four arrays of shape (240, 240, 155), float32; spacing 1 × 1 × 1 mm; orientation codes "RAS" |
| 3. Label | `msd_to_brats` → `brats_to_regions` | Label values become {0, 1, 2, 4}; ground truth `gt` shape (3, 240, 240, 155) |
| 4. Brain mask | `preprocess_case` | 1,250,108 brain voxels (about 1.25 litres); no resampling needed |
| 5. Normalise | `normalize` | Each modality z-scored inside the brain, clipped to ±5 |
| 6. Crop | `_crop_offset`, `crop_pad` | Window rows 23–214, columns 12–203; brain occupies axial slices 10 to 139, so Zk = 130 |
| 7. Model input stack | output of `preprocess_case` | `img` shape (130, 4, 192, 192) |
| 8. Batching | `predict_slices` | 130 slices → 9 batches (8 of 16, 1 of 2) |
| 9. Per-slice input | `context_stack` | For slice z: slices z−1, z, z+1 × 4 modalities → (12, 192, 192); a full batch is (16, 12, 192, 192) |
| 10. Model output | `SwinUNet.forward` | Logits (16, 3, 192, 192) per batch → sigmoid → probabilities (3, 130, 192, 192) |
| 11. Un-crop | `uncrop` | (3, 240, 240, 155); zero outside the crop |
| 12. Threshold + nesting | `regions_to_brats`, `brats_to_regions` | Label map (240, 240, 155) with values 0/1/2/4; nested masks (3, 240, 240, 155) |
| 13. Volumes | `region_stats` | WT 117,480 voxels = **117.5 mL**; TC 73,392 = **73.4 mL** (62.5% of WT); ET 14,219 = **14.2 mL** (12.1% of WT) |
| 14. Shape facts | `region_stats` | WT spans axial slices 62–132; largest cross-section on slice 93 (2717 mm²); bounding box 60 × 68 × 71 mm; WT is 1 connected blob, TC 3, ET 14 |
| 15. Confidence | `region_stats` | Mean probability inside WT 0.987, TC 0.976, ET 0.976 (uncalibrated) |
| 16. Metrics vs ground truth | `case_metrics` | Dice **WT 0.944, TC 0.860, ET 0.832**; IoU 0.894 / 0.754 / 0.712; HD95 2.8 / 6.0 / 2.2 mm |
| 17. Files | `InferenceService.run` | `results/<id>/` with view.npy, pred.npy, gt.npy, prediction_seg.nii.gz, report.json, result.json |
| 18. Viewer | `App.tsx`, `SliceViewer` | Opens at axial slice 93 in GT vs Prediction mode, FLAIR, 50% opacity |

**Timing.** On the laptop GPU with the model already warm, a run reported about 2.3 s of preprocessing and 1.7 s of model inference; the browser measured about 11 s end to end, which also includes reading the compressed file, computing HD95, writing files and the HTTP round trip. In the CPU-only Docker container, inference takes about 11 s per volume. The very first request after starting a GPU process is slower, because CUDA initialises its kernels on first use.

**How to read the metrics.** WT Dice 0.944 is excellent agreement. ET Dice 0.832 is good; enhancing tumour is a thin rim, so a one-voxel shift at its border costs relatively more. The 14 separate ET blobs reflect a fragmented rim, not 14 tumours. HD95 of 2.2–6.0 mm means 95% of surface points are within a few millimetres of the expert's surface. BRATS_004 is a good case; the test-set averages are lower (WT 0.903, TC 0.813, ET 0.750), and the worst case, BRATS_380, has WT Dice 0.33.

## 2.5 Where AI is involved (and where it is not)

This section answers precisely where "AI" is in the system. The word is often used loosely, so it is defined first.

- **AI** here means a **machine-learning model**: a function whose behaviour was learned from data rather than written by hand.
- **Deterministic code** means ordinary programmed logic: the same input always gives the same output by explicit rules.

### Where AI is involved

[[IMPLEMENTED]] **Exactly one place at runtime:** the call `logits = model(x)` inside `predict_slices()` in `src/inference/predictor.py`. The model is the trained **SwinUNet** (experiment E3), loaded from `artifacts/checkpoints/deploy/model.pt`. Everything before that call prepares its input; everything after it is deterministic.

### Why AI is needed here

Deciding which voxels are tumour requires recognising complex visual patterns across four modalities: textures, shapes, the relationship between a bright T1ce rim and a dark centre, the fuzzy edge of edema on FLAIR. Part 1.6 showed why fixed rules (thresholds, region growing) fail. A learned model captures these patterns from 339 annotated patients.

### What the model receives

A batch of tensors of shape (B, 12, 192, 192), float32 (computed in bf16 on GPU): for each of B slices, three neighbouring axial slices × four z-score-normalised modalities (T1, T1ce, T2, FLAIR), cropped around the brain. It receives **no text, no patient metadata, no file names** — just numbers.

### What the model produces

Logits of shape (B, 3, 192, 192): one unbounded score per pixel for each of WT, TC and ET. Sigmoid turns them into probabilities between 0 and 1. These are not yet decisions; the threshold makes them decisions.

### How prompts are constructed

**There are no prompts at runtime.** The deployed E3 model is an image-only network. It does not use a language model, does not accept text and is not "prompted".

The only text in the project belongs to the **E4 research experiment** ([[IMPLEMENTED]] in code, **not deployed**):

- `src/attention/text_prompts.py` contains three fixed sentences that define WT, TC and ET in general medical terms (for example, "enhancing tumor: regions of contrast enhancement that are hyperintense on post-contrast T1-weighted MRI...").
- `scripts/make_text_embeddings.py` ran **once, offline**. It fed those three sentences to a frozen biomedical language model (BiomedBERT) and saved its internal token representations: 98 vectors of 768 numbers each, stored in `artifacts/text/region_text_embeddings.pt`.
- In E4, the image model attended to those fixed vectors through the Text-Spatial Attention module. The text was **identical for every patient**, so it could not carry patient information. Evaluation showed the trained E4 model effectively ignored it (fewer than 0.5% of whole-tumour voxels changed when the text was zeroed, shuffled or randomised), and E4 scored significantly worse than E3 and E5. So E4 was not deployed.

> **Interview tip:** If asked "how did you do prompt engineering?", the honest answer is: "There is no prompt engineering. The deployed model is a pure image segmentation network. One research variant used fixed text embeddings from BiomedBERT as cross-attention keys, and I showed it did not help."

### How the model is called

1. Startup: `Predictor.__init__` → `load_checkpoint_model` → `build_model(cfg)` rebuilds the architecture from the configuration saved inside the checkpoint → `load_state_dict` loads weights → `.to(device).eval()`.
2. Per request: `predict_slices` loops over batches, building inputs with `context_stack`, and calls `model(x)` inside `torch.no_grad()` and (on GPU) `torch.autocast(dtype=torch.bfloat16)`.

It is an in-process function call in the same Python program — no network call to an external AI service, no API key, no per-request cost.

### How outputs are validated

Be precise about what "validated" means here.

| Check | Status | What it guarantees |
|---|---|---|
| Fixed threshold 0.5 | [[IMPLEMENTED]] | Probabilities become binary masks by a rule chosen before evaluation |
| Hierarchy enforcement ET ⊆ TC ⊆ WT | [[IMPLEMENTED]] | Output is always anatomically consistent; report volumes always satisfy ET ≤ TC ≤ WT |
| Shape consistency (uncrop to original grid; GT shape check) | [[IMPLEMENTED]] | Output aligns voxel-for-voxel with the input and its affine |
| Comparison with ground truth | [[IMPLEMENTED]], only if a label is uploaded | Real accuracy numbers for that case |
| Detecting that a prediction is *wrong* without ground truth | **Not implemented** | Nothing checks whether the tumour outline is medically correct |
| Calibrated confidence | **Not implemented** | "Mean probability inside" is a relative signal only; the report says so |
| Out-of-distribution detection (input unlike training data) | **Not implemented**, [[PROPOSED]] | — |

### What happens if the model produces an incorrect result

Nothing automatic catches it. A wrong segmentation looks just as confident and well-formed as a correct one. The protections are:

- [[IMPLEMENTED]] The report's disclaimer and the app's header state the output is not a diagnosis and not clinically validated.
- [[IMPLEMENTED]] When a ground-truth label is uploaded, metrics show the error clearly, and the GT vs Prediction view shows where it is.
- [[IMPLEMENTED]] The report describes only measurements, so a wrong mask produces wrong *numbers*, never a wrong *diagnosis*.
- [[IMPLEMENTED]] The confidence note warns that probabilities are uncalibrated.
- [[PROPOSED]] Possible additions: uncertainty estimation (test-time augmentation or ensembles, then flag high-disagreement cases), out-of-distribution checks on input intensity statistics, a "needs expert review" flag for tiny or fragmented predictions, and calibration (temperature scaling).

### What happens if the model fails

| Failure | What the code does |
|---|---|
| `model.pt` missing or corrupt at startup | `InferenceService.load()` catches the exception and stores it in `load_error`. The server **still starts**. `/health` returns `status: "degraded"`, `model_loaded: false` and the error text; the frontend shows "Model not loaded: ..." and disables the upload panel. `/model/info` returns 503 |
| A prediction is requested while the model is not loaded | `service.run` raises `RuntimeError` → **503** "Model not loaded" |
| Bad input (misaligned, NaN, constant, too small, not skull-stripped) | `ValidationError` before the model runs → **422** with the reason |
| Unreadable file | **400** "Could not read NIfTI input" |
| GPU runs out of memory or another crash during inference | Not specifically handled. In the upload route, PyTorch's CUDA out-of-memory error is a subclass of `RuntimeError`, so it becomes **503** with the error text. Any other unexpected exception falls into the generic `except Exception` and becomes a **400**, which is misleading (a server problem reported as the user's fault). In the sample route, anything other than `RuntimeError` becomes a generic 500. In all cases the temporary folder is cleaned up and the lock is released by the `with` statement. [[PROPOSED]] distinguish server errors (500) from input errors (4xx) explicitly, and log them |

### Which tasks are deterministic code, not AI

| Task | Where | AI? |
|---|---|---|
| Upload checks (extension, size, gzip, NIfTI header) | `backend/app/main.py::_save_upload` | No |
| Loading and validating volumes | `src/data/preprocess.py` | No |
| Label conversion MSD → BraTS → regions | `src/data/labels.py` | No |
| Brain mask, z-score, crop | `src/data/preprocess.py` | No |
| 2.5D slice stacking | `src/data/dataset.py::context_stack` | No |
| **Per-pixel tumour scores** | `model(x)` in `src/inference/predictor.py` | **Yes — the only AI step** |
| Sigmoid, un-crop, threshold, hierarchy | `predictor.py`, `preprocess.py`, `labels.py` | No |
| Metrics (Dice, IoU, HD95, ...) | `src/evaluation/metrics.py` | No |
| Report sentences | `src/reporting/report.py` (templates filled with numbers) | No |
| Slice PNGs and colouring | `service.slice_png`, `SliceViewer.tsx::colorize` | No |
| 3D meshes | `src/inference/visualize.py` (marching cubes) | No |
| Storage and pruning | `service.py` | No |

> **Key idea:** One line of the runtime code is AI. Everything around it — validation, preprocessing, post-processing, measurement, reporting, display — is conventional engineering. That split is typical of real ML products, and being able to say it clearly shows you understand the system.

### Implemented vs theoretical: a final summary

- **Implemented and deployed:** image-only segmentation with the E3 SwinUNet, deterministic pre/post-processing, measurement report, viewer.
- **Implemented but not deployed:** E1 (U-Net), E2 and the text-attention variants E4/E5 — trained, evaluated and compared, with code still in the repository, but not served.
- **Not implemented (theoretical):** patient-specific text reports, language-model-generated reports, automatic error detection, uncertainty estimation, calibration, and any clinical use.

## 2.6 Check yourself before moving on

1. Which endpoint does the page call first, and what does the UI do if the model is not loaded?
2. Name the four upload checks in `_save_upload` and the HTTP code for each failure.
3. Why is `run_in_threadpool` used, and why is there a lock in `InferenceService`?
4. Write the shape of the data after loading, after preprocessing, for one model input, and after un-cropping.
5. What exactly does "enforce the hierarchy" do, and why is it needed?
6. Which files are written for a prediction, and which endpoint uses each?
7. Why are label PNGs coloured in the browser rather than on the server?
8. Where is the only AI step at runtime? Are there prompts?
9. What happens if `model.pt` is missing when the server starts?
