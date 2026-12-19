# Part 6 — Technology Stack: Understand Every Choice

This part goes through every major technology the project actually uses. For each one you get the same eight answers: what it is, what problem it solves, why this project needs it, how it is used, where it is in the code, what would happen without it, what the alternatives are, and whether they would be better or worse.

## 6.1 The stack at a glance

| Layer | Technologies |
|---|---|
| Language (backend + ML) | Python 3.12 |
| Deep learning | PyTorch 2.11, CUDA 12.8, bf16 autocast |
| Scientific computing | NumPy, SciPy (`ndimage`), scikit-image |
| Medical file format | nibabel (NIfTI) |
| Images and plots | Pillow (PNG slices), matplotlib (figures) |
| Configuration | PyYAML |
| Text embeddings (offline, E4 only) | Hugging Face `transformers` + BiomedBERT |
| Web API | FastAPI, uvicorn (ASGI), python-multipart, Starlette `run_in_threadpool` |
| Testing | pytest, FastAPI `TestClient` (built on httpx) |
| Frontend | React 19, TypeScript, Vite, Tailwind CSS v4, Plotly.js, Canvas API |
| Serving and packaging | nginx, Docker, Docker Compose |
| Publishing | Git + GitHub, Kaggle Models |
| Demo video only | Playwright (headless Chromium), ffmpeg |

### What is deliberately *not* in the stack

- **No database** (no PostgreSQL, MySQL, MongoDB, SQLite, no ORM). Results are files on disk; see Part 5, section 5.8.
- **No LLM, no LLM orchestration** (no LangChain, LangGraph, agents, prompt templates at run time). The only run-time "AI" is one trained segmentation network. The report is written by deterministic template code. There is nothing to orchestrate: the inference "workflow" is a fixed, linear sequence of Python function calls in `Predictor.predict`, and a framework for multi-step LLM workflows would add complexity without solving any problem the project has.
- **No authentication, no message queue, no cache server, no Kubernetes, no CI pipeline.** These would be added for a multi-user production system (see Part 7), not for a single-user research prototype.

Knowing what is absent, and why, is as important in an interview as knowing what is present.

## 6.2 Python

1. **What:** A general-purpose programming language that is easy to read and has a huge scientific ecosystem.
2. **Problem solved:** Lets you write data processing, model training and a web server in one language.
3. **Why needed here:** All deep-learning and medical-imaging libraries the project needs (PyTorch, nibabel, SciPy) are Python-first. Using Python for the backend too means the server can import the training code directly.
4. **How used:** Every file in `src/`, `scripts/`, `backend/` and `tests/`. Version 3.12 (`py -3.12 -m venv .venv` in the README; `python:3.12-slim` in `backend/Dockerfile`). Modern features are used, such as the walrus operator `while chunk := await upload.read(2 ** 20)` and `from __future__ import annotations`.
5. **Where:** Everywhere except `frontend/`.
6. **If removed:** You would need to rewrite everything; there is no equal ecosystem for this kind of work.
7. **Alternatives:** Julia (fast, smaller ecosystem), C++ (fast, much slower to write; used inside PyTorch itself), R (statistics, weak for deep learning and web services).
8. **Better or worse:** For a research-to-demo project Python is clearly the best fit. Its weak spot is raw speed of pure-Python loops, which is why all heavy work is pushed into NumPy and PyTorch, which run compiled code.

## 6.3 PyTorch

1. **What:** A deep-learning library. You describe a network as Python classes; PyTorch computes outputs, and automatically computes gradients (how to change each weight to reduce the error) through a feature called **autograd**.
2. **Problem solved:** Building, training and running neural networks on GPUs without writing GPU code yourself.
3. **Why needed:** The whole model — U-Net, Swin encoder, Text-Spatial Attention, the losses — is written as PyTorch modules.
4. **How used:**
   - Modules: `nn.Module` subclasses such as `SwinUNet`, `SwinEncoder`, `WindowAttention`, `ConvBlock`, `TextSpatialAttention`.
   - Attention kernel: `F.scaled_dot_product_attention` (SDPA) in `src/models/swin.py` and `src/attention/text_spatial.py`, which lets PyTorch pick a fast, memory-efficient implementation.
   - Training: `torch.optim.AdamW`, `LambdaLR` scheduler, `clip_grad_norm_`, `torch.autocast(..., dtype=torch.bfloat16)`.
   - Checkpoints: `torch.save` / `torch.load`.
   - Optional gradient checkpointing (`torch.utils.checkpoint`) in `SwinEncoder.forward`, implemented but not enabled.
5. **Where:** `src/models/`, `src/attention/`, `src/losses/`, `src/training/`, `src/inference/predictor.py`, `scripts/train.py`, `scripts/export_model.py`, `scripts/benchmark_models.py`.
6. **If removed:** No model at all.
7. **Alternatives:** see the table.
8. **Better or worse:** see the table.

| Option | What it is | Strengths | Weaknesses for this project |
|---|---|---|---|
| **PyTorch** (chosen) | Python-first deep learning | Easy to write custom modules (Swin from scratch, TSA), huge research community, SDPA kernels, bf16 autocast | None significant |
| TensorFlow / Keras | Google's framework | Strong deployment tools (TF Serving, TFLite) | Custom layers like shifted-window attention are more awkward; most current medical-imaging research code is PyTorch |
| JAX | Functional, compiler-based (XLA) | Very fast on TPUs, elegant maths | Steeper learning curve, weaker Windows/GPU support, fewer medical tools |
| MONAI | A medical-imaging library *built on* PyTorch | Ready-made Swin-UNETR, losses, transforms, sliding-window inference | Would hide the learning; the project's goal was to implement and understand the Swin encoder, losses and pipeline itself. MONAI would be a sensible choice in production |

> **Interview tip:** MONAI is not a competitor to PyTorch; it is a toolkit on top of it. A strong answer: "I used plain PyTorch because I wanted to implement the Swin encoder, the loss and the evaluation myself and test them. In a team setting I would compare against MONAI's Swin-UNETR as a baseline."

## 6.4 CUDA and bf16 autocast

1. **What:** **CUDA** is NVIDIA's platform for running general computations on its graphics cards. **bf16** (bfloat16) is a 16-bit number format with the same range as normal 32-bit floats but less precision. **Autocast** is a PyTorch feature that automatically runs suitable operations in bf16 and keeps sensitive ones in float32.
2. **Problem solved:** GPUs do the millions of multiply-adds in a neural network in parallel. 16-bit maths uses half the memory bandwidth and runs on the GPU's tensor cores, so it is faster.
3. **Why needed:** Training five models on a 6 GB laptop GPU in a few hours each.
4. **How used:**
   - `torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=use_amp)` around the forward pass in `Trainer.train` and in `predict_slices`.
   - The loss functions convert logits back to float32 (`logits.float()`) before computing Dice and focal loss, so the loss itself is numerically safe.
   - `amp: true` in `configs/base.yaml`.
   - On CPU, autocast is disabled (`use_amp = amp and device.type == "cuda"`).
5. **Where:** `src/training/trainer.py`, `src/inference/predictor.py`, `scripts/benchmark_models.py`.
6. **If removed:** Everything still works in float32, but slower and with more memory.
7. **Alternatives:** float16 (fp16) autocast with a gradient scaler; pure float32.
8. **Better or worse:** bf16 is better than fp16 here because it has float32's exponent range, so gradients do not underflow and no loss scaler is needed. Measured peak memory at batch 16 was only about 1.1–1.2 GB, so there was headroom.

## 6.5 NumPy

1. **What:** The standard Python library for n-dimensional arrays and fast vectorised maths.
2. **Problem solved:** Pure Python loops over 9 million voxels would take minutes; NumPy does the same in milliseconds with compiled loops.
3. **Why needed:** MRI volumes are 3D arrays. Every preprocessing, label and metric step is array maths.
4. **How used:**
   - Label conversion by lookup table: `lut[seg.astype(np.int64)]` in `msd_to_brats`.
   - Boolean masks: `brain |= v != 0`, `wt = (seg == 1) | (seg == 2) | (seg == 4)`.
   - Z-score: `np.clip((v - mu) / sd, -CLIP, CLIP)`.
   - Cache files: `.npy` format written with `np.save`, read with a custom seek+read using `np.lib.format.read_array_header_1_0/2_0` in `SliceDataset._header`.
   - Statistics: `np.percentile` (HD95, display windowing, bootstrap CIs).
   - Bootstrap: `rng.integers(0, n, (n_boot, n))` creates 10,000 resamples at once in `scripts/paired_stats.py`.
5. **Where:** Almost every Python file.
6. **If removed:** You would have to re-implement arrays; not realistic.
7. **Alternatives:** PyTorch tensors for everything; CuPy (NumPy on GPU).
8. **Better or worse:** NumPy is the right choice for CPU-side pre/post-processing and is what nibabel and SciPy expect. Moving preprocessing to GPU tensors would be faster but would tie preprocessing to PyTorch and the GPU.

## 6.6 SciPy (`scipy.ndimage`)

1. **What:** A scientific library. Its `ndimage` module provides image operations on n-dimensional arrays.
2. **Problem solved:** Standard image-processing algorithms (resampling, morphology, distance transforms, connected components) implemented correctly and fast in C.
3. **Why needed:** Several steps need exactly these algorithms.
4. **How used (each function, plain words):**

| Function | Plain meaning | Where |
|---|---|---|
| `ndimage.zoom(v, factors, order=1)` | Resample a volume to a new voxel size; order 1 = linear interpolation for images, order 0 = nearest neighbour for labels (so labels stay integers) | `resample_if_needed` in `preprocess.py` |
| `ndimage.binary_erosion` | Shrink a mask by one voxel; mask XOR eroded mask = its surface | `_surface` in `metrics.py` |
| `ndimage.distance_transform_edt(..., sampling=spacing)` | For every voxel, the distance in mm to the nearest surface voxel | `hd95` in `metrics.py` |
| `ndimage.label` | Find connected components (separate blobs) | `region_stats` in `report.py` |
| `ndimage.gaussian_filter(mask, 0.8)` | Slightly blur a mask so the 3D surface looks smooth | `region_mesh` in `visualize.py` |
| `ndimage.generate_binary_structure(ndim, 1)` | The 6-neighbour connectivity used for erosion | `metrics.py` |

5. **Where:** `src/data/preprocess.py`, `src/evaluation/metrics.py`, `src/reporting/report.py`, `src/inference/visualize.py`.
6. **If removed:** No HD95 metric, no component counts in the report, no smooth meshes, no resampling.
7. **Alternatives:** SimpleITK (full medical toolkit), medpy (has `hd95`), OpenCV (2D-focused).
8. **Better or worse:** SciPy is a small, dependable dependency. The HD95 is implemented to match `medpy.hd95` without needing medpy (which is old and poorly maintained). SimpleITK would be better if registration or reorientation were needed, which the project does not do.

## 6.7 nibabel and the NIfTI format

1. **What:** **NIfTI** (`.nii` or gzip-compressed `.nii.gz`) is the standard file format for 3D/4D brain images. It stores the voxel array plus a header: the voxel size ("zooms") and an **affine** matrix that maps voxel indices to real-world millimetre coordinates. **nibabel** is the Python library that reads and writes it.
2. **Problem solved:** Reading the dataset and user uploads, and writing a segmentation that opens correctly in medical viewers.
3. **Why needed:** BraTS and MSD distribute data as NIfTI; clinicians' research tools (ITK-SNAP, 3D Slicer) read NIfTI.
4. **How used:**
   - `nib.load(...)` then `np.asarray(img.dataobj, dtype=np.float32)` to read voxels.
   - `img.affine` and `img.header.get_zooms()` for geometry; `np.allclose(im.affine, affine, atol=1e-3)` to check the modalities are co-registered.
   - `nib.aff2axcodes(affine)` to record orientation (for example "RAS").
   - `nib.save(nib.Nifti1Image(labelmap, affine), ...)` writes `prediction_seg.nii.gz` with the **same affine as the input**, so it overlays perfectly in any viewer.
   - The upload check in `main.py` reads the first 4 bytes of the (decompressed) file: NIfTI-1 headers start with the number 348, NIfTI-2 with 540.
5. **Where:** `src/data/preprocess.py`, `backend/app/service.py`, `backend/app/main.py`, `tests/conftest.py`.
6. **If removed:** No way to read inputs or write outputs.
7. **Alternatives:** SimpleITK (also reads DICOM and NRRD), pydicom (DICOM only).
8. **Better or worse:** nibabel is lightweight and exactly fits NIfTI. Raw hospital **DICOM** data would need conversion, registration and skull stripping first; the project states clearly that it does not do those steps.

## 6.8 scikit-image (marching cubes)

1. **What:** An image-processing library. The project uses one function: `skimage.measure.marching_cubes`.
2. **Problem solved:** **Marching cubes** turns a 3D mask into a surface made of triangles, which a 3D viewer can draw.
3. **Why needed:** The "3D tumor" tab needs triangle meshes for WT, TC and ET.
4. **How used:** `region_mesh` in `src/inference/visualize.py` blurs the mask, pads it, runs marching cubes at level 0.5 with the voxel spacing, and increases `step_size` from 2 up to 6 until there are at most 60,000 faces. It returns vertex coordinates `x, y, z` and triangle indices `i, j, k` — exactly the format Plotly's `mesh3d` expects.
5. **Where:** `src/inference/visualize.py`, called by `InferenceService.meshes`.
6. **If removed:** No 3D view.
7. **Alternatives:** VTK (heavier), computing a volume rendering in the browser instead of a mesh.
8. **Better or worse:** Server-side meshes keep the browser light (it receives only a few thousand triangles, not 9 million voxels). The downside is a one-off compute cost on the first request, which is cached.

## 6.9 Pillow

1. **What:** The standard Python imaging library.
2. **Problem solved:** Encoding arrays as image files.
3. **Why needed:** The 2D viewer displays slices as PNG images.
4. **How used:** `Image.fromarray(slice.astype(np.uint8), mode="L").save(buf, format="PNG")` in `InferenceService.slice_png`. For modality slices the pixel value is the display brightness. For `pred`/`gt` slices **the pixel value is the BraTS label itself (0, 1, 2 or 4)**, so the image looks almost black to a human, but the frontend reads these values and colours them.
5. **Where:** `backend/app/service.py`.
6. **If removed:** You would need another PNG encoder or send raw arrays.
7. **Alternatives:** OpenCV `imencode`, sending raw bytes or JSON arrays.
8. **Better or worse:** PNG is lossless (label values survive exactly), compressed, cacheable (`Cache-Control: max-age=3600`) and natively decoded by browsers. That makes it a better transport than JSON arrays.

## 6.10 PyYAML and the configuration system

1. **What:** YAML is a human-friendly configuration format; PyYAML reads it in Python.
2. **Problem solved:** Keeping experiment settings out of code.
3. **Why needed:** Five experiments share most settings and differ in a few lines.
4. **How used:** `src/training/config.py` loads `configs/base.yaml`, **deep-merges** the experiment file on top (nested dictionaries merged key by key), then applies command-line overrides like `-o train.epochs=2`. `configs/e3_swin_dicefocal.yaml` is only three lines: name, model and loss.
5. **Where:** `src/training/config.py`, `configs/*.yaml`, `scripts/train.py`.
6. **If removed:** Settings would be hard-coded or duplicated.
7. **Alternatives:** Hydra, plain JSON, Python dataclasses, argparse only.
8. **Better or worse:** The 27-line custom loader is enough. Hydra is more powerful (sweeps, config groups) but adds a dependency and concepts the project does not need. The resolved config is saved with every checkpoint (`config.json` and inside `best.pt`), so a model can always be rebuilt exactly.

## 6.11 matplotlib

1. **What:** The standard Python plotting library.
2. **Used for:** Training curves, validation Dice per region, ablation bar charts and sample prediction overlays (`scripts/make_figures.py`, `overlay_figure` in `src/inference/visualize.py`), saved in `artifacts/figures/`. It uses the non-interactive `Agg` backend so it works without a screen.
3. **If removed:** No figures; the app is unaffected. matplotlib is not in `backend/requirements.txt`, so the Docker image does not include it.
4. **Alternatives:** seaborn (built on matplotlib), Plotly (interactive). For static report figures matplotlib is the simplest choice.

## 6.12 Hugging Face `transformers` and BiomedBERT (offline, E4 only)

1. **What:** `transformers` is a library to download and run pretrained language models. **BiomedBERT** (`microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext`) is a BERT model trained on biomedical papers. It turns text into vectors (embeddings) of 768 numbers per token.
2. **Problem solved:** Turning the three fixed region descriptions (WT, TC, ET) into numbers the Text-Spatial Attention module can attend to.
3. **Why needed:** Only for experiment E4 (and to fix the token count, 98, used by the E5 control).
4. **How used:** `scripts/make_text_embeddings.py` runs **once, offline**. It tokenises each prompt from `src/attention/text_prompts.py`, runs the frozen encoder with `torch.no_grad()`, concatenates the last-layer token vectors into a 98 x 768 tensor and saves `artifacts/text/region_text_embeddings.pt`. That file is committed to Git, so nobody needs to run BERT again.
5. **Where:** `scripts/make_text_embeddings.py`; the result is loaded by `src/models/__init__.py`.
6. **If removed:** Nothing in the app changes. The deployed E3 model has no text input. Only regenerating the E4 embeddings would be impossible.
7. **Alternatives:** CLIP-style or general BERT encoders; no text at all.
8. **Better or worse:** A domain-specific encoder is the right choice for medical text. The experiment showed, however, that fixed non-patient-specific text gave **no benefit** (E4 was significantly worse than E3 and E5), which is an honest negative result.

> **Watch out:** `transformers` is in the root `requirements.txt` but **not** in `backend/requirements.txt`. The serving app never loads a language model.
