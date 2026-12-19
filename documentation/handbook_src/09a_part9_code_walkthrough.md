# Part 9 — Code Walkthrough

This part walks through the files that contain the real engineering, in the order data flows through them: **data → model → training → evaluation → inference → backend → frontend → analysis scripts**. Trivial files (most YAML configs, `__init__` boilerplate, Tailwind CSS) are skipped.

For each file you get the same structure:

- **Responsibility**: what the file is for, in one or two sentences.
- **Key functions and classes**, with inputs and outputs (including array shapes).
- **The logic**, in meaningful code blocks quoted from the repository (sometimes shortened with `# ...` or re-wrapped to fit the page).
- **How execution reaches it**: the call chain that leads into this code.
- **Interactions** with other modules.
- **Why it is written this way**, and **alternative implementations**.

> **Key idea:** When you read code you did not write, always track three things: the *shape* of the data, *who calls* the function, and *what invariant* the function protects. Every section below names all three.

![Figure: module-level map of the code](ARCHITECTURE_DIAGRAMS/d06_low_level_arch.mmd)

The diagram is a map of the modules covered in this part. The top box is the React frontend: `App.tsx` holds the state and uses the upload panel, slice viewer, 3D view and result panels, all of which talk to the backend only through `api.ts`. The middle box is the FastAPI backend: `main.py` defines the routes and calls `service.py`; `config.py` supplies settings. The bottom box is the shared `src/` package. The predictor uses the preprocessing, label and dataset helpers and builds the model through `build_model`. The service additionally uses the metrics, report and mesh (visualize) modules. Arrows point from the caller to the code it calls.

---

## File 1: `src/data/labels.py` — label conventions and regions

### Responsibility

Translate between the two label numbering schemes (MSD and BraTS) and between a single label map and the three nested binary regions. This tiny file defines what "tumour" means everywhere else.

### Key functions

| Function | Input | Output |
|---|---|---|
| `msd_to_brats(seg)` | MSD labels {0,1,2,3}, any shape | BraTS labels {0,2,1,4}, same shape |
| `validate_brats_labels(seg)` | label array | nothing, or `ValueError` |
| `brats_to_regions(seg)` | BraTS label map `(...)` | `(3, ...)` uint8: WT, TC, ET |
| `regions_to_brats(regions)` | `(3, ...)` binary | BraTS label map, nested by construction |

### The logic

```python
MSD_TO_BRATS = {0: 0, 1: 2, 2: 1, 3: 4}

def msd_to_brats(seg):
    seg = np.asarray(seg)
    uniq = set(np.unique(seg).tolist())
    if not uniq.issubset(MSD_TO_BRATS):
        raise ValueError(f"Unexpected MSD labels {sorted(uniq)}")
    lut = np.zeros(4, dtype=np.uint8)
    for k, v in MSD_TO_BRATS.items():
        lut[k] = v
    return lut[seg.astype(np.int64)]
```

This uses a **lookup table** (LUT): `lut = [0, 2, 1, 4]`, and `lut[seg]` uses NumPy's fancy indexing to replace every voxel value at once, in a single vectorised operation. A Python loop over 9 million voxels would take seconds; this takes milliseconds. The check before it refuses unknown labels instead of silently mapping them to 0.

```python
def regions_to_brats(regions):
    wt, tc, et = (np.asarray(r).astype(bool) for r in regions)
    out = np.zeros(wt.shape, dtype=np.uint8)
    out[wt] = 2
    out[tc] = 1
    out[et] = 4
    return out
```

The **order of assignment** is the trick. Writing 2 for WT first, then 1 for TC, then 4 for ET means inner regions overwrite outer ones. A voxel the model marked ET (but not TC or WT) still becomes 4. When this map is converted back with `brats_to_regions`, that voxel is in WT, TC and ET: the hierarchy ET ⊆ TC ⊆ WT is enforced by union. The test `test_regions_to_brats_hierarchy` checks exactly this case.

### How execution reaches it

- Data preparation: `scripts/prepare_data.py` → `msd_to_brats`, `brats_to_regions` (and asserts region voxel counts match the original MSD labels).
- Training: `SliceDataset.__getitem__` → `brats_to_regions` on each target slice.
- Inference: `Predictor.predict` → `regions_to_brats` then `brats_to_regions`.
- Backend: `InferenceService.run` → `msd_to_brats` (if `label_convention == "msd"`), `validate_brats_labels`, `brats_to_regions`.

### Why written this way, and alternatives

Internally, everything uses the **BraTS convention** so that official BraTS data can be dropped in later with no changes. An alternative would be training directly on the 4 exclusive classes with softmax and deriving regions afterwards; that is common, but the BraTS metrics are defined on the overlapping regions, and optimising those regions directly (three sigmoids) aligns training with evaluation.

---

## File 2: `src/data/preprocess.py` — loading, validation, normalisation, cropping

### Responsibility

Turn raw NIfTI volumes into exactly the tensor the model expects, and record how to undo the crop. The same functions are used both offline (training cache) and online (API), so training and serving preprocessing cannot drift apart.

![Figure: the preprocessing pipeline](ARCHITECTURE_DIAGRAMS/d12_preprocess.mmd)

The diagram reads top to bottom. A case is loaded either from one 4D MSD file or four separate files. It is validated, then resampled only if the voxel spacing is not already about 1 mm. A brain mask is built from non-zero voxels, each modality is z-scored inside that mask, and the volume is cropped to 192×192 around the brain. The crop offsets are stored in `CaseMeta`, and the final output is a slice-first array `(Zk, 4, 192, 192)`.

### Key functions

| Function | Input | Output |
|---|---|---|
| `load_msd_case(image, label)` | 4D NIfTI path | `vols` dict of 4 arrays `(X,Y,Z)`, affine, zooms, label |
| `load_separate_modalities(paths, label)` | dict modality → path | same, after shape/affine checks |
| `validate_volumes(vols, label)` | dict of arrays | shape, or `ValidationError` |
| `resample_if_needed(vols, label, zooms)` | arrays + spacing | arrays at 1 mm, flag |
| `normalize(vols, brain)` | arrays + mask | `(4, X, Y, Z)` float32 |
| `preprocess_case(...)` | everything above | `img (Zk,4,192,192)`, `seg (Zk,192,192)`, `CaseMeta` |
| `uncrop(pred, meta)` | `(C, Zk, 192, 192)` | `(C, X, Y, Z)` original grid |

### The logic

**Loading the 4D file in the right order.** MSD stores channels as FLAIR, T1, T1ce, T2. The project's internal order is T1, T1ce, T2, FLAIR:

```python
MODALITIES = ("t1", "t1ce", "t2", "flair")
MSD_CHANNEL_ORDER = {"flair": 0, "t1": 1, "t1ce": 2, "t2": 3}
# ...
data = np.asarray(img.dataobj, dtype=np.float32)
vols = {m: data[..., c] for m, c in MSD_CHANNEL_ORDER.items()}
```

Using a **dict keyed by modality name** rather than a channel index makes mix-ups impossible downstream: code asks for `vols["flair"]`, never "channel 0". The test `test_load_msd_4d` writes a phantom in MSD order and checks each modality comes back correctly.

**Resampling only when needed:**

```python
def resample_if_needed(vols, label, zooms, target=(1.0, 1.0, 1.0)):
    zooms = tuple(float(z) for z in zooms)
    if np.allclose(zooms, target, atol=0.05):
        return vols, label, False
    factors = [z / t for z, t in zip(zooms, target)]
    vols = {m: ndimage.zoom(v, factors, order=1) for m, v in vols.items()}
    if label is not None:
        label = ndimage.zoom(label, factors, order=0)
    return vols, label, True
```

`order=1` is linear interpolation for images (smooth); `order=0` is nearest-neighbour for labels, because interpolating between label 1 and label 4 would invent a meaningless label 2.5. On MSD data this never triggers (all 1 mm), but it protects uploads with other spacings (tested by `test_resampling_triggered`).

**Brain mask, normalisation, crop:**

```python
brain = np.zeros(shape, dtype=bool)
for v in vols.values():
    brain |= v != 0
if brain.sum() < 1000:
    raise ValidationError("Brain mask has <1000 voxels; "
                          "is the input skull-stripped MRI?")
norm = normalize(vols, brain)

xs, ys, zs = np.where(brain)
y0 = _crop_offset(xs.min(), xs.max() + 1, shape[0], crop)
x0 = _crop_offset(ys.min(), ys.max() + 1, shape[1], crop)
z_min, z_max = int(zs.min()), int(zs.max()) + 1
```

The data is skull-stripped with an exact zero background, so "any modality non-zero" is a reliable brain mask. `_crop_offset` centres a 192-wide window on the brain's bounding box and clips it to stay inside the volume:

```python
def _crop_offset(lo, hi, size, crop):
    centre = (lo + hi) // 2
    start = centre - crop // 2
    return int(np.clip(start, 0, max(size - crop, 0)))
```

Note the naming: `y0` is the offset along array axis 0 and `x0` along axis 1. The comments in `CaseMeta` say so. Only slices `z_min..z_max-1` (those containing brain) are kept, which removes empty top/bottom slices.

```python
def crop_pad(a):  # a: (..., X, Y, Z) -> (..., crop, crop, Zk)
    sub = a[..., y0:y0 + crop, x0:x0 + crop, z_min:z_max]
    pad = [(0, 0)] * (sub.ndim - 3) + [(0, crop - sub.shape[-3]),
                                       (0, crop - sub.shape[-2]), (0, 0)]
    return np.pad(sub, pad) if any(p[1] for p in pad) else sub
```

If a volume is smaller than 192 in-plane, it is zero-padded so the shape is always 192×192. `...` (Ellipsis) lets the same function crop the 4-channel image and the 1-channel label.

**Undoing the crop:**

```python
def uncrop(pred_crop, meta, fill=0):
    m = meta if isinstance(meta, dict) else meta.to_dict()
    X, Y, Z = m["orig_shape"]
    lead = pred_crop.shape[:-3]
    out = np.full(lead + (X, Y, Z), fill, dtype=pred_crop.dtype)
    zk, cy, cx = pred_crop.shape[-3:]
    y0, x0, z0 = m["y0"], m["x0"], m["z_min"]
    hy, hx = min(cy, X - y0), min(cx, Y - x0)
    p = np.moveaxis(pred_crop, -3, -1)  # (..., crop, crop, Zk)
    out[..., y0:y0 + hy, x0:x0 + hx, z0:z0 + zk] = p[..., :hy, :hx, :]
    return out
```

Everything outside the crop is filled with 0 (no tumour), and any padding is cut off with `:hy, :hx`. The test `test_preprocess_and_uncrop` pads a phantom into a bigger grid, crops, uncrops and checks the label comes back **exactly**. Across all 484 real cases, `prepare_data.py` counted **0 tumour voxels lost** by the crop.

### How execution reaches it

- Training cache: `scripts/prepare_data.py` → `process` → `load_msd_case`, `preprocess_case`.
- Inference: `Predictor.predict` → `preprocess_case` → … → `uncrop`.
- API: `main.predict` → `load_separate_modalities` or `load_msd_case` (in a thread).
- Evaluation: `scripts/evaluate.py` → `load_msd_case` (original grid ground truth) and `preprocess_case`/`uncrop` for the text-sensitivity variants.

### Why written this way, and alternatives

- **One shared pipeline** prevents the classic "training/serving skew" bug, where production preprocessing subtly differs from training.
- **Validation raises instead of fixing**: silently reorienting or resampling a misaligned upload could produce a plausible but wrong segmentation.
- Alternatives: libraries like MONAI or TorchIO provide transform pipelines (orientation, spacing, normalisation, cropping). They are robust and feature-rich, but here the needs were few and explicit code keeps every step visible and tested. A full clinical pipeline would also need registration and skull stripping, which this project deliberately does not do (inputs must already be BraTS-like).

---

## File 3: `src/data/dataset.py` — 2.5D training samples, oversampling, fast loading

### Responsibility

Serve training samples (12-channel input, 3-region target) from the preprocessed cache quickly and with bounded memory, oversample tumour slices, and assemble batches in background threads.

### Key classes and functions

| Name | Role |
|---|---|
| `context_stack(img, z, context)` | Build the 12-channel 2.5D input for slice z from a full case array |
| `SliceDataset` | Indexes every (case, slice); `resample()` draws an epoch; `__getitem__` reads one sample |
| `SliceDataset._header`, `_read_slices` | Read only the needed rows of a `.npy` file with seek + read |
| `TumorOversampler` | PyTorch `Sampler` that yields the current epoch's indices |
| `ThreadedBatchLoader` | Thread-pool batch prefetcher (used for E2, E4, E5) |

### The logic

**Indexing.** The constructor reads `index.json` (written by `prepare_data.py`), which stores for every case a list of booleans: does slice z contain tumour? It builds one flat list of `(case_id, z)` items and two index arrays: tumour slices and empty slices.

**Drawing an epoch with oversampling:**

```python
def resample(self):
    if not self.samples_per_epoch:
        self.epoch_indices = np.arange(len(self.items))
        return
    n_t = int(self.samples_per_epoch * self.tumor_fraction)   # 3600
    n_e = self.samples_per_epoch - n_t                         # 2400
    t = self.tumor_idx[self.rng.integers(0, len(self.tumor_idx), n_t)]
    e = self.empty_idx[self.rng.integers(0, len(self.empty_idx), n_e)] \
        if len(self.empty_idx) else np.array([], int)
    self.epoch_indices = np.concatenate([t, e])
    self.rng.shuffle(self.epoch_indices)
```

Each epoch draws 6000 slices **with replacement**: 60% from tumour slices, 40% from the rest. It uses the dataset's own random generator (`self.rng`), whose state is saved in checkpoints so a resumed run draws the same sequence.

**Reading only what is needed: seek + read.** A cached case `image.npy` is a float16 array `(Zk, 4, 192, 192)`. A sample needs only 3 slices of it. The `.npy` format is a small header followed by raw C-ordered bytes, so the byte position of slice z is `data_offset + z × bytes_per_slice`:

```python
def _header(self, path):
    """(shape, dtype, data offset) of a .npy file, cached per file."""
    if path not in self._mm:
        with open(path, "rb") as f:
            ver = np.lib.format.read_magic(f)
            reader = (np.lib.format.read_array_header_1_0 if ver == (1, 0)
                      else np.lib.format.read_array_header_2_0)
            shape, fortran, dtype = reader(f)
            assert not fortran
            self._mm[path] = (shape, dtype, f.tell())
    return self._mm[path]

def _read_slices(self, path, z0, z1):
    shape, dtype, off = self._header(path)
    row = int(np.prod(shape[1:])) * dtype.itemsize
    with open(path, "rb") as f:
        f.seek(off + z0 * row)
        buf = f.read((z1 - z0) * row)
    return np.frombuffer(buf, dtype=dtype).reshape((z1 - z0,) + tuple(shape[1:]))
```

(The `reader = ...` line is re-wrapped for width.) Why not `np.load(..., mmap_mode="r")`? Memory mapping was the first version. On Windows, pages touched through a memory map are counted in the process's working set; over a long run that grew by about 10 GB and caused the process to be killed for low memory. Reading with `seek`/`read` puts the data in the OS file cache instead, and RAM stays flat. The test `test_seek_read_matches_full_load` proves the result is byte-identical to `context_stack` on a fully loaded array.

**Building one sample:**

```python
def _sample(self, cid, z):
    d = self.cache / cid
    n = self._header(d / "image.npy")[0][0]
    zs = np.clip(np.arange(z - self.context, z + self.context + 1), 0, n - 1)
    block = self._read_slices(d / "image.npy", int(zs.min()), int(zs.max()) + 1)
    x = block[zs - zs.min()]
    x = x.reshape(-1, *x.shape[-2:])
    seg = self._read_slices(d / "seg.npy", z, z + 1)[0]
    return x, seg
```

One contiguous read of up to 3 slices, then re-indexing handles the clamped edge case (z = 0 uses slices 0, 0, 1).

**Two modes.** With `raw=True` (the threaded loader), `__getitem__` returns the float16 input and uint8 target without augmentation; the GPU converts and augments the whole batch (`gpu_augment`). With `raw=False` it returns float32 and applies `_augment` on the CPU (used for E1 and E3, which were trained before the faster pipeline existed; same transforms and ranges).

**Threaded batching:**

```python
def __iter__(self):
    idx = self.ds.epoch_indices
    batches = [idx[i:i + self.bs] for i in range(0, len(idx) - self.bs + 1, self.bs)]
    with ThreadPoolExecutor(self.threads) as ex:
        q = deque()
        for b in batches:
            q.append(ex.submit(self._batch, b))
            if len(q) >= self.prefetch:
                yield q.popleft().result()
        while q:
            yield q.popleft().result()
```

Up to `prefetch` (8) batches are being prepared at once; the training loop consumes them in order. The last incomplete batch is dropped (6000 / 16 = 375 exactly, so nothing is lost with the default settings).

### How execution reaches it

`Trainer.__init__` creates `SliceDataset`; each epoch `Trainer.train` calls `train_ds.resample()` and iterates either the `ThreadedBatchLoader` or a PyTorch `DataLoader` with `TumorOversampler`. `context_stack` is called by `predict_slices` at inference.

### Why written this way, and alternatives

- Windows constraints shaped this file: multi-process `DataLoader` workers each re-import PyTorch (~1.7 GB RAM each). Threads + GPU augmentation were about 2.5× faster than the CPU path and used far less RAM.
- Alternatives: keep everything in RAM (21 GB cache does not fit in 16 GB), store data in a chunked format like HDF5/Zarr (good, but another dependency), or use NVIDIA DALI for GPU loading (heavier). On Linux, `DataLoader` workers with memory maps would be the default choice.

---

## File 4: `scripts/prepare_data.py` — building the cache and the split

### Responsibility

Read every MSD case once, validate and preprocess it, write the float16 cache, record a per-case inventory, and create the patient-level split.

### The logic

```python
def process(case_id, img_path, lab_path, cache):
    out = Path(cache) / case_id
    if (out / "meta.json").exists():                 # resumable: skip done cases
        meta = json.loads((out / "meta.json").read_text())
        return case_id, meta["record"], meta["tumor_slices"]
    vols, affine, zooms, lab_msd = load_msd_case(img_path, lab_path)
    msd_counts = {int(k): int(v) for k, v in zip(*np.unique(lab_msd,
                                                           return_counts=True))}
    lab = msd_to_brats(lab_msd)
    validate_brats_labels(lab)
    reg = brats_to_regions(lab)
    assert reg[0].sum() == (lab_msd > 0).sum(), "WT mismatch"
    assert reg[1].sum() == ((lab_msd == 2) | (lab_msd == 3)).sum(), "TC mismatch"
    assert reg[2].sum() == (lab_msd == 3).sum(), "ET mismatch"
    img, seg, meta = preprocess_case(case_id, vols, affine, zooms, lab)
    lost = int((lab > 0).sum() - (seg > 0).sum())   # tumour voxels lost by crop
    tumor_slices = [bool(s.any()) for s in seg]
    # ... save image.npy (float16), seg.npy (uint8), meta.json
```

Key ideas:

- **Independent verification of the label mapping.** The region counts derived through the BraTS mapping are compared with counts computed directly from the MSD labels. If the mapping were wrong (say ET and NET swapped), the asserts would fail.
- **Crop-loss accounting**: `lost` must be 0; the inventory lists any case where it is not (none were).
- **float16 cache**: halves the disk size (about 21 GB total) and read time; values are z-scores in [−5, 5], where float16 precision is more than enough.
- **Parallel and fault-tolerant**: a `ProcessPoolExecutor` processes cases in parallel; an exception in one case is recorded in `errors` and the rest continue.
- **Split**: `patient_split(sorted(records), seed=42)` writes `configs/split.json` (339/73/72).

### How execution reaches it

Manually, once: `python scripts/prepare_data.py --raw data_raw/Task01_BrainTumour --cache data_cache --workers 6`.

### Alternatives

Preprocess on the fly during training (no 21 GB cache, but every epoch would re-read and re-normalise full NIfTI volumes, which is much slower).

---

## File 5: `src/data/split.py` — leakage-proof split

```python
def patient_split(case_ids, ratios=(0.7, 0.15, 0.15), seed=42):
    ids = sorted(set(case_ids))
    if len(ids) != len(list(case_ids)):
        raise ValueError("Duplicate case ids")
    rng = random.Random(seed)
    rng.shuffle(ids)
    n = len(ids)
    n_tr = int(round(ratios[0] * n))
    n_va = int(round(ratios[1] * n))
    # train = ids[:n_tr], val = ids[n_tr:n_tr+n_va], test = the rest
```

**Sorting before shuffling** makes the result independent of the order in which files were listed. A private `random.Random(seed)` does not disturb (and is not disturbed by) other random state. `load_split` calls `assert_disjoint` every time, so even a hand-edited `split.json` with overlapping patients would be rejected. 0.7 × 484 = 338.8 → 339; 0.15 × 484 = 72.6 → 73; the remaining 72 form the test set.
