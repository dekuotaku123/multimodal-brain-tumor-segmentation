# Part 10 — Testing, Debugging and Failure Scenarios

This part answers three questions an interviewer loves to ask about any project:

1. **How do you know it works?** (testing)
2. **How do you find out why it does not work?** (debugging and logging)
3. **What happens when things go wrong?** (failure scenarios)

Every answer here is based on the code that actually exists in the repository. Where a protection is missing, it is marked `[[PROPOSED]]`, so you never claim something the project does not do.

## 10.1 What testing is, from zero

### What is a test?

A **test** is a small piece of code that runs a part of your program with a known input and checks that the output is what you expect. If the output is wrong, the test **fails** and tells you which check broke.

> **Analogy:** A test is like a smoke detector. You install it once. It stays quiet while everything is fine and makes noise the moment something burns. You do not have to watch the kitchen all day.

In Python the most common testing tool is **pytest**. You write ordinary functions whose names start with `test_`, and inside them you use `assert` statements. `assert x == 3` means "stop and report a failure if `x` is not 3". pytest finds all such functions, runs them and prints a summary.

### Why tests matter in this project specifically

This project has many places where a silent mistake would not crash anything but would quietly produce wrong science:

- If the label mapping from MSD to BraTS were wrong (for example edema and non-enhancing tumour swapped), training would still run, the loss would still go down, and the Dice numbers would look plausible — but the "tumour core" would be the wrong tissue.
- If the crop offsets were stored wrongly, predictions would be pasted back one centimetre to the side. The app would show a tumour overlay in the wrong place.
- If the shifted-window attention mask were wrong, the Swin encoder would let pixels from opposite edges of the image "talk" to each other. Again: no crash, just a worse model.

Tests exist to catch exactly these silent errors.

### The test pyramid

Engineers usually describe tests in three layers, called the **test pyramid**:

| Layer | What it checks | Speed | How many you usually have |
|---|---|---|---|
| Unit tests | One function or class in isolation | Milliseconds | Many |
| Integration tests | Several parts working together (e.g. API + service + model) | Seconds | Fewer |
| End-to-end (E2E) tests | The whole system as a user sees it (browser clicking buttons) | Slow | Very few |

The shape is a pyramid because you want a wide base of cheap, fast unit tests, and only a thin top of expensive E2E tests.

In this project:

- **Unit tests** `[[IMPLEMENTED]]`: most of the 48 tests (label logic, preprocessing, Swin internals, losses, metrics, report).
- **Integration tests** `[[IMPLEMENTED]]`: `tests/test_api.py` starts the real FastAPI app with a tiny model and sends real HTTP requests with real NIfTI files.
- **Automated E2E browser tests**: none exist. The UI was checked by recording a headless-browser demo (`scripts/demo/record.mjs`) and by manual Docker runs, but there is no test that fails automatically when the UI breaks. A Playwright E2E test is `[[PROPOSED]]` (see 10.4).

## 10.2 How to run the tests

From the repository root, with the virtual environment activated:

```powershell
python -m pytest -q tests
```

- `python -m pytest` runs pytest using the Python of your active environment (safer than typing `pytest` alone, which might pick up a different Python).
- `-q` means "quiet": one dot per passing test and a short summary.
- `tests` is the folder to search.

Expected output on a working machine (warnings are harmless deprecation notices from libraries):

```text
................................................                  [100%]
48 passed, 51 warnings in 12.82s
```

Useful variations:

```powershell
python -m pytest -q tests/test_api.py          # only the API tests
python -m pytest -q -k hd95                     # only tests whose name contains "hd95"
python -m pytest -x -q tests                    # stop at the first failure
python -m pytest -q tests -vv                   # verbose: one line per test name
```

> **Key idea:** The tests need **no dataset and no GPU**. They build small synthetic volumes in memory and run on CPU. That is why a fresh clone can run them in about 15 seconds.

## 10.3 Walking through all 48 tests

The tests are grouped into four files plus one shared helper file. Below, each test is explained in plain English: what it checks and why that check matters.

### The shared helper: `tests/conftest.py` and synthetic phantoms

`conftest.py` is a special pytest file. Anything defined there (called a **fixture**) is automatically available to every test that asks for it by name.

It defines `make_phantom()`, which builds a fake brain:

```python
def make_phantom(shape=(96, 96, 40), seed=0):
    rng = np.random.default_rng(seed)
    X, Y, Z = np.meshgrid(*[np.arange(s) for s in shape], indexing="ij")
    c = np.array(shape) / 2
    brain = ((X - c[0]) / 40) ** 2 + ((Y - c[1]) / 44) ** 2 \
            + ((Z - c[2]) / 18) ** 2 < 1
    ...
    seg[(r < 12) & brain] = 2   # edema shell
    seg[(r < 7) & brain] = 1    # core
    seg[(r < 4) & brain] = 4    # enhancing centre
    return vols, seg
```

- The "brain" is an ellipsoid. Inside it, each of the four modalities is random noise around a different mean. Outside it, values are exactly 0 (like a skull-stripped scan).
- The "tumour" is three nested spheres: an outer shell labelled 2 (edema), a middle sphere labelled 1 (core), and an inner sphere labelled 4 (enhancing). This mimics the real nesting WT ⊇ TC ⊇ ET.
- Fixtures: `phantom` returns the arrays; `phantom_files` writes them to temporary `.nii.gz` files with an identity affine, so loader functions can be tested on real files.

**Why synthetic phantoms are acceptable here, and why they are never used as data.** A test checks *mechanics*: "does the loader reject mismatched affines?", "does uncrop put voxels back in the same place?". For that, you need data whose correct answer you know exactly, and a phantom gives you that. A phantom says nothing about whether the *model* is good at finding tumours, so phantoms are never used for training or for any reported metric. The file states this explicitly in a comment. All reported numbers come from real MSD patients.

> **Interview tip:** If asked "isn't synthetic data cheating?", the answer is: "Synthetic data is only used to unit-test code paths with known answers — shapes, label logic, validation errors. Every reported metric comes from 72 real held-out patients."

### File 1: `tests/test_data.py` — 15 tests on data handling

| # | Test | What it checks | Why it matters |
|---|---|---|---|
| 1 | `test_msd_to_brats_mapping` | MSD labels `[0,1,2,3]` become BraTS `[0,2,1,4]`; an unknown label 5 raises `ValueError` | The single most dangerous silent bug would be a wrong mapping |
| 2 | `test_regions_definition` | For labels `[0,1,2,4]`: WT = `[0,1,1,1]`, TC = `[0,1,0,1]`, ET = `[0,0,0,1]` | Confirms the BraTS region definitions exactly |
| 3 | `test_regions_roundtrip` | `regions_to_brats(brats_to_regions(seg)) == seg` on the phantom | Converting back and forth loses nothing |
| 4 | `test_regions_to_brats_hierarchy` | A voxel predicted ET only still becomes label 4; TC only becomes 1; WT only becomes 2 | Proves the "inner region wins" rule that enforces ET ⊆ TC ⊆ WT |
| 5 | `test_validate_labels` | Labels `{0,1,2,4}` pass; label 3 fails | Catches an MSD file sent with the "BraTS" convention selected |
| 6 | `test_load_separate_and_validate` | Four separate files load into a dict with all modalities; shape `(96,96,40)` validated | The upload path for BraTS-style files works |
| 7 | `test_missing_modality` | Dropping `t1ce` raises `ValidationError` with "Missing" | Clear error instead of a crash later |
| 8 | `test_misaligned_modality` | A T2 file whose affine is shifted by 10 mm is rejected with "affine" | Detects scans that are not co-registered |
| 9 | `test_shape_mismatch` | One modality one slice shorter -> `ValidationError` | Different grids cannot be stacked |
| 10 | `test_constant_volume_rejected` | An all-zero FLAIR -> "constant" error | Catches an empty or wrong file |
| 11 | `test_load_msd_4d` | A 4D file in MSD order FLAIR,T1,T1ce,T2 is split into the right named modalities | Prevents channel-order mix-ups |
| 12 | `test_preprocess_and_uncrop` | Phantom padded to 256x256; after preprocessing: shapes `(Zk,4,192,192)`, no tumour voxel lost, brain z-scores have mean ≈ 0 and std ≈ 1, and `uncrop` restores the label volume exactly | Core round trip of the whole preprocessing |
| 13 | `test_resampling_triggered` | A 2 mm volume is resampled to 1 mm: shape `(96,96,40)` -> `(192,192,80)` | The resampling branch really runs when spacing differs |
| 14 | `test_patient_split_disjoint_and_reproducible` | 484 IDs split twice with seed 42 give identical results; no ID in two splits; sizes 339 / 73 / rest | Guards against data leakage and irreproducible splits |
| 15 | `test_context_stack_edges` | At slice 0 the "previous" slice is clamped to slice 0 itself | Edge slices do not index out of range |

Test 12 is worth understanding in detail because it tests three promises at once:

```python
big = {m: np.pad(v, ((80, 80), (80, 80), (0, 0))) for m, v in vols.items()}
img, s, meta = preprocess_case("c", big, np.eye(4), (1, 1, 1), bseg)
assert (s > 0).sum() == (bseg > 0).sum()   # no tumour lost by crop
brain = img[:, 0] != 0
assert abs(img[:, 0][brain].mean()) < 0.05  # z-score mean ~ 0
back = uncrop(s, meta)
assert np.array_equal(back, bseg)           # exact paste-back
```

The phantom is padded so the crop actually has to choose a window (otherwise the 96x96 phantom would be smaller than the 192 crop and nothing interesting would happen).

### File 2: `tests/test_models.py` — 17 tests on models, attention, losses and the data loader

Three of these are one parametrised test that runs three times (`None`, `"text"`, `"learned"`), so the file contains 15 test functions but 17 test runs.

| # | Test | What it checks |
|---|---|---|
| 16 | `test_unet_shapes` | U-Net maps `(2,12,192,192)` to `(2,3,192,192)` |
| 17 | `test_window_partition_roundtrip` | Cutting a feature map into 6x6 windows and stitching it back gives the identical tensor |
| 18 | `test_swin_feature_pyramid` | The encoder outputs `48x48x48`, `96x24x24`, `192x12x12`, `384x6x6`; stage 1 uses shift `[0,3]` (normal then shifted); stage 4 uses `[0,0]` (no shift because one window covers the 6x6 map) |
| 19 | `test_shift_mask_blocks_cross_region_attention` | The shifted-window mask is all zeros for the top-left window (nothing wrapped there) and contains negative values in the bottom-right window (wrapped pixels are blocked) |
| 20 | `test_swin_unet_full_config_shapes` | The real deployed configuration produces `(1,3,192,192)` |
| 21-23 | `test_gradient_flow[None/text/learned]` | After one backward pass, **every** trainable parameter received a non-zero gradient; for `"text"`, the text embeddings are frozen (`requires_grad` is False) |
| 24 | `test_tsa_output_depends_on_text` | Replacing the text tokens with zeros changes the output by more than 1e-4 (an untrained model) |
| 25 | `test_tsa_attention_properties` | Attention weights sum to 1 per row; masked tokens get exactly 0 attention; the fast SDPA path equals the explicit softmax path |
| 26 | `test_dice_focal_values` | Perfect logits give loss < 0.001; inverted logits give loss > 1; empty target + empty prediction gives finite, near-zero Dice loss |
| 27 | `test_focal_matches_reference` | The stable implementation equals the textbook formula `-(1-p_t)^2 log p_t` |
| 28 | `test_focal_stable_extreme_logits` | Logits of ±10,000 give a finite loss and finite gradients (no NaN) |
| 29 | `test_dice_bce_baseline` | The baseline loss returns a `bce_loss` component and back-propagates |
| 30 | `test_gpu_augment_properties` | GPU augmentation: each sample follows exactly one flip variant; the target is flipped the same way; intensity changes are a linear scale+shift per modality, identical across the 3 context slices, scale in [0.9,1.1] and shift in [-0.1,0.1]; about half the samples get intensity changes |
| 31 | `test_threaded_loader_matches_order` | The threaded batch loader yields 5 batches of 4 from 20 samples, with the right dtypes, in the same order as the dataset |
| 32 | `test_seek_read_matches_full_load` | Reading slices with `seek+read` gives exactly the same arrays as loading the whole `.npy` and stacking |

Two of these deserve a deeper explanation.

**Test 21-23, gradient flow.** A common bug in custom neural networks is a layer that is created but never used in `forward()`, or used in a way that blocks gradients (for example a gate multiplied by zero). Such a layer silently never learns. The test checks that every parameter has `p.grad` non-zero after `loss.backward()`. This is why the TSA gates are initialised at 0.1, not 0: with `tanh(0) = 0`, the attention branch would be multiplied by zero, and its own weights would receive zero gradient at the first step.

**Test 30, GPU augmentation.** This test is unusually careful. Because the augmentation is random, you cannot compare against a fixed expected output. Instead the test works out *which* transformation was applied to each sample (by checking which flip of the original background pattern matches) and then fits a straight line (`w = a·u + b`) to recover the scale and shift for each channel. It then checks that the same `(a, b)` was used for all three context slices of the same modality. That is a property-based test: it checks rules that must hold for any random draw.

### File 3: `tests/test_metrics_report.py` — 7 tests on metrics and the report

| # | Test | What it checks |
|---|---|---|
| 33 | `test_dice_iou_known_values` | Two 10x10x10 cubes overlapping by half: Dice 0.5, IoU 1/3, precision 0.5, recall 0.5, specificity computed by hand |
| 34 | `test_empty_handling` | Both empty: Dice 1, HD95 0. One empty: Dice 0, HD95 = 373.13 mm |
| 35 | `test_hd95_shift` | A cube shifted 3 voxels has HD95 ≈ 3; doubling spacing on that axis doubles it; a mask against itself is 0 |
| 36 | `test_aggregate` | One perfect case and one empty-GT miss average to Dice 0.5, and the empty-GT count is 1 |
| 37 | `test_report_grounded` | Report voxel counts and volumes equal those computed directly from the labels; findings contain none of the words "glioma", "grade", "diagnos", "prognos", "treatment", "symptom"; disclaimer present; markdown starts with "# Segmentation report" |
| 38 | `test_report_no_tumor` | An empty prediction gives a "no tumor" finding instead of crashing on empty arrays |
| 39 | `test_metrics_json_serialisable` | Metrics can be turned into JSON (a bug once existed where NumPy integers broke `json.dumps`) |

Test 37 is a good example of testing a **safety property**, not just arithmetic. The project promises that the report contains only measurements and never clinical claims. The test enforces this promise with a list of banned words.

### File 4: `tests/test_api.py` — 9 integration tests on the web API

The `client` fixture does something clever:

```python
cfg = {"name": "test_tiny", "data": {"context": 1, "crop": 192},
       "model": {"name": "unet", "base": 4, "levels": 3}}
torch.save({"model": build_model(cfg).state_dict(), "config": cfg,
            "epoch": 0, "best_metric": 0.0}, tmp / "m.pt")
os.environ.update(MODEL_CHECKPOINT=str(tmp / "m.pt"), RESULTS_DIR=...,
                  DEVICE="cpu", MAX_UPLOAD_MB="5", SAMPLES_DIR=...)
importlib.reload(c); importlib.reload(s); importlib.reload(m)
with TestClient(m.app) as cl:
    yield cl
```

- It builds a **tiny, untrained U-Net** (base 4 channels, 3 levels) and saves it as a checkpoint in a temporary folder. Untrained means its predictions are random, but the *mechanics* (loading, preprocessing, saving files, endpoints) are all real.
- It points the app at that checkpoint through environment variables, sets a 5 MB upload limit so the size test is fast, then **reloads** the config, service and main modules so they read the new environment.
- `TestClient` (from FastAPI/Starlette) sends HTTP requests directly to the app in-process, without opening a network port. Using it inside `with` also runs the app's startup code (`lifespan`), which loads the model.

| # | Test | What it checks | Status code expected |
|---|---|---|---|
| 40 | `test_health_and_info` | `/health` says the model is loaded; `/model/info` reports experiment name and parameter count | 200 |
| 41 | `test_predict_full_flow` | Upload 4 modalities + label; result has metrics for WT/TC/ET; `/results/{id}`, report JSON, report markdown, a FLAIR PNG (checks PNG magic bytes), a GT PNG, out-of-range slice (416), GT mesh with faces, NIfTI download | 200 / 416 |
| 42 | `test_missing_modality_rejected` | Only 3 files -> error mentions `t2` | 422 |
| 43 | `test_wrong_extension_rejected` | A `.png` sent as T1 | 400 |
| 44 | `test_non_nifti_content_rejected` | A valid gzip file containing "hello world" named `.nii.gz` -> error mentions NIfTI | 400 |
| 45 | `test_upload_limit` | A 6 MB file with a 5 MB limit | 413 |
| 46 | `test_misaligned_rejected` | T2 with a shifted affine -> error mentions affine | 422 |
| 47 | `test_unknown_and_malformed_ids` | Unknown 32-hex id, a path-traversal attempt `..%2f..%2fetc`, and a short id | 404 |
| 48 | `test_predicted_regions_are_nested` | In the report, ET voxels ≤ TC voxels ≤ WT voxels | 200 |

Test 48 exists because of a real bug found during development: a report once showed TC larger than WT, which is anatomically impossible because TC is inside WT. The fix (hierarchy enforcement in `Predictor.predict`) is now guarded by this test.

> **Key idea:** A good habit visible in this project: **when you find a bug, add a test that would have caught it.** Tests 39 (JSON serialisation) and 48 (nested regions) both came from real bugs.

## 10.4 Unit vs integration vs end-to-end in this project

| Kind | Exists? | Where | What it would catch |
|---|---|---|---|
| Unit | `[[IMPLEMENTED]]` | test_data, test_models, test_metrics_report | Wrong maths, wrong shapes, wrong label logic |
| Integration | `[[IMPLEMENTED]]` | test_api (TestClient + tiny checkpoint + real NIfTI files) | Wrong status codes, broken file saving, endpoints not wired to the service |
| Model-quality evaluation | `[[IMPLEMENTED]]` | scripts/evaluate.py on 72 test patients | A model that runs but segments badly |
| Manual system checks | `[[IMPLEMENTED]]` (manual) | Docker compose run; headless demo recording | Broken nginx proxy, broken UI flows |
| Automated E2E browser tests | Not present | — | UI regressions (a button that no longer triggers prediction) |
| CI (tests run on every push) | Not present | — | Someone pushing code that breaks tests |

**What an E2E test would look like** `[[PROPOSED]]`. The project already has Playwright installed for the demo recorder (`scripts/demo/`). A real E2E test would:

1. Start the backend with a small checkpoint and one sample case.
2. Open the app in a headless browser.
3. Select the sample, click **Run**, wait for the "2D viewer" tab.
4. Assert that the slice canvas has non-black pixels, that the "Report & stats" tab shows the heading "Evidence-grounded report", and that the mesh request returns 200.

Running it on every push through a CI service (for example GitHub Actions) is also `[[PROPOSED]]`.

## 10.5 Machine-learning validation is also testing

Software tests check that code does what you intended. In ML you also need to check that the *data and the results* are trustworthy. The project has several such checks built into its scripts:

| Check | Where | What it guards against |
|---|---|---|
| Download integrity: size + S3 multipart ETag | `scripts/verify_download.py` | A truncated or corrupted 7.6 GB download |
| Per-case label conversion asserts (WT/TC/ET voxel counts recomputed from the original MSD labels) | `scripts/prepare_data.py` (`process`) | Any mistake in `msd_to_brats` on real data |
| `validate_brats_labels` on every case | `prepare_data.py` | Unexpected label values |
| Tumour voxels lost by cropping, counted per case | `prepare_data.py` (`tumor_voxels_lost_by_crop`) | A crop window too small for some brains (result: 0 lost on all 484) |
| Patient-level split with `assert_disjoint` on save and on every load | `src/data/split.py` | Data leakage between train/val/test |
| Validation Dice every epoch on 25 fixed patients | `src/training/trainer.py` | Overfitting; also drives early stopping |
| Final evaluation in the original grid from raw NIfTI | `scripts/evaluate.py` | Bugs hidden by evaluating on the cropped cache |
| Text-sensitivity: zero / shuffle / random text tokens | `scripts/evaluate.py` (TSA models) | Claiming the model "uses text" when it does not |
| Paired bootstrap with 95% CI | `scripts/paired_stats.py` | Claiming a difference that is just noise |

The text-sensitivity check is a good story for interviews. It is a test of a *claim*: "TSA makes the model use text". The result showed that replacing the text changes fewer than 0.5% of whole-tumour voxels and Dice by at most 0.0002, so the claim is false for this data. The project reports that honestly.

## 10.6 Input validation: layers of defence

**Validation** means checking that input is acceptable *before* doing expensive or dangerous work with it. This project validates in layers, from the cheapest check to the most expensive.

| Layer | Check | Code | Result if it fails |
|---|---|---|---|
| 1. FastAPI parameter typing | `label_convention` must be `"brats"` or `"msd"`; `layer`, `axis`, `format`, `source` are `Literal` types; `index` must be an int | `backend/app/main.py` signatures | 422 (automatic) |
| 2. Which files were sent | All four modalities, or exactly one `image4d`; not both | `predict()` | 422 |
| 3. File name | Must end with `.nii` or `.nii.gz` | `_save_upload` | 400 |
| 4. Size | Streamed in 1 MB chunks; stops when the total exceeds `MAX_UPLOAD_MB` (default 200) | `_save_upload` | 413 |
| 5. Content: gzip | `.nii.gz` must start with bytes `1f 8b` | `_save_upload` | 400 "not a gzip file" |
| 6. Content: NIfTI header | First 4 bytes (after unzipping) must be 348 or 540 in either byte order (NIfTI-1 / NIfTI-2 header size) | `_save_upload` | 400 "not a valid NIfTI file" |
| 7. Loading | nibabel can parse the file; 3D shape (or 4D with 1 channel); equal shapes; equal affines (tolerance 1e-3) | `load_separate_modalities`, `load_msd_case` | 422 (ValidationError) or 400 (parse error) |
| 8. Volume sanity | Shapes equal; 3D; at least 64x64 in-plane and 16 slices; no NaN/Inf; not constant; label shape equals image shape | `validate_volumes` | 422 |
| 9. Brain mask | At least 1000 non-zero voxels | `preprocess_case` | 422 |
| 10. Label values | MSD labels within {0,1,2,3}; BraTS labels within {0,1,2,4} | `msd_to_brats`, `validate_brats_labels` | 422 |
| 11. Result ids | Exactly 32 lowercase hex characters | `valid_id` in `service.py` | 404 |
| 12. Slice index | Within `0..size-1` for the chosen axis | `InferenceService._slice` | 416 |

Two of these protect **security**, not just correctness:

- **Server-chosen file names (layer 3).** The upload is saved as `t1.nii.gz` (or similar) inside a fresh temporary folder. The user's file name is only used to check the extension. So a malicious name like `../../app/main.py` can never decide where a file is written.
- **Strict id format (layer 11).** Because every result folder path is built from the id, an id like `../../etc` could otherwise escape the results folder (a **path traversal** attack). `valid_id` only allows 32 hex characters, so this is impossible. Test 47 checks it.

> **Watch out:** Validation cannot check *medical* correctness. A brain scan that is not skull-stripped, or a scan from a very different scanner, passes every check above but may give poor predictions. See scenario 10.9.4.

## 10.7 Error handling map: which problem becomes which HTTP status

An **HTTP status code** is a three-digit number the server returns with every response, telling the client what kind of result it is. 2xx means success, 4xx means "the client sent something wrong", 5xx means "the server has a problem".

In `predict()` the core work is wrapped like this:

```python
try:
    vols, aff, zooms, lab = await run_in_threadpool(loader)
    return await run_in_threadpool(service.run, vols, aff, zooms, lab,
                                   label_convention, "upload")
except (ValidationError, ValueError) as e:
    raise HTTPException(422, f"Invalid input: {e}")
except RuntimeError as e:
    raise HTTPException(503, str(e))
except Exception as e:  # nibabel parse errors etc.
    raise HTTPException(400, f"Could not read NIfTI input: "
                             f"{type(e).__name__}: {e}")
finally:
    shutil.rmtree(tmp, ignore_errors=True)
```

The order of the `except` clauses matters: Python uses the first one that matches.

| Situation | Exception raised | Status | Message the user sees |
|---|---|---|---|
| Missing modality / both 4D and separate | `HTTPException` | 422 | "Provide all four modalities (missing: [...])" |
| Wrong extension, not gzip, bad header | `HTTPException` | 400 | e.g. "t1: not a valid NIfTI file" |
| Too large | `HTTPException` | 413 | "t1: exceeds 200 MB upload limit" |
| Different shapes / affines, NaN, constant, too small, empty brain | `ValidationError` (subclass of `ValueError`) | 422 | "Invalid input: t2: affine differs ..." |
| Unexpected label values, GT shape mismatch | `ValueError` | 422 | "Invalid input: Unexpected MSD labels [...]" |
| Model not loaded | `RuntimeError` from `service.run` | 503 | "Model not loaded: FileNotFoundError: ..." |
| GPU out of memory | `torch.cuda.OutOfMemoryError` (a `RuntimeError` subclass) | 503 | the CUDA error text |
| File nibabel cannot parse | any other `Exception` | 400 | "Could not read NIfTI input: ..." |
| Unknown result id / pruned result | `None` from the service | 404 | "Prediction not found" |
| Slice index out of range | `IndexError` -> `HTTPException` | 416 | "index out of range 0..154" |
| Unknown sample name | `HTTPException` | 404 | "Unknown sample" |

The `finally` block always deletes the temporary upload folder, whether the request succeeded or failed, so failed uploads do not fill the disk.

Two honest weaknesses in this mapping `[[INFERRED]]` from the code:

- The final `except Exception` is broad. If writing the results fails because the **disk is full** (`OSError` inside `service.run`), the user gets 400 "Could not read NIfTI input: OSError ..." — a misleading message and the wrong category (it is a server problem, it should be 5xx). A narrower mapping is `[[PROPOSED]]`.
- `predict_sample` only catches `RuntimeError`. Any other unexpected error there becomes FastAPI's default 500 "Internal Server Error". That is acceptable for bundled, known-good samples, but inconsistent with `/predict`.

### How the frontend shows errors

`frontend/src/api.ts` wraps every call in `req()`:

```typescript
try {
  r = await fetch(`${API_BASE}${path}`, init)
} catch {
  throw new Error(`Cannot reach the backend at ${API_BASE}. ` +
                  `Is the FastAPI server running?`)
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
```

- If the network request itself fails (server down, wrong port), the user sees "Cannot reach the backend...".
- If the server answers with an error status, FastAPI puts the message in a `detail` field. `req()` extracts it, so the user sees the real reason (for example "t2: affine differs from other modalities").
- `UploadPanel` catches the error and shows it in a red status card. The header dot turns red if `/health` fails, and amber with "Model not loaded: ..." if the backend is up but the model failed to load. The Run and Upload buttons are disabled while the model is not loaded.

## 10.8 Logging: what exists and what is missing

**Logging** means writing a record of what the program did, so that you can reconstruct events later.

### What exists `[[IMPLEMENTED]]`

| Log | Where | What it contains |
|---|---|---|
| uvicorn access log | Console of the backend (or `docker compose logs backend`) | One line per HTTP request: client, method, path, status code |
| Startup errors | `/health` `model_error` field | The exact exception if the model failed to load |
| Per-request timing | `timing` in each result JSON | `preprocess_s`, `inference_s` |
| Training console | stdout, captured to `artifacts/logs/<exp>.log` by `scripts/run_all.sh` | Per-epoch loss, validation Dice, time, peak memory, early stopping |
| Training structured log | `artifacts/checkpoints/<exp>/train_log.jsonl` | One JSON object per epoch: losses, val Dice per region, learning rate, times, peak GPU memory, TSA gate values |
| Training summary | `train_summary.json` | Best val Dice, params, epochs, total time |
| Evaluation logs | `artifacts/logs/eval_<exp>_{test,val}.log` | Running mean Dice and final summary |
| Dataset audit | `data_cache/dataset_inventory.json` | Per-case validation record, shapes, spacings, crop loss, cases without ET |

The JSONL format (one JSON object per line) is a good choice: you can append safely, and any tool can read it line by line. `scripts/make_figures.py` builds the training-curve figure from it.

### What is missing `[[PROPOSED]]`

- **Structured application logs.** The backend does not log "prediction X took 11 s for case Y" through Python's `logging` module. Adding it would let you search logs and build dashboards.
- **Request ids.** There is no id that follows a request through every log line. The `prediction_id` partly plays this role for successful predictions, but failed requests have no id.
- **Metrics and monitoring.** There are no counters (requests per minute, error rate, latency percentiles) and no tool such as Prometheus to collect them.
- **Error tracking.** Unexpected exceptions are not sent to a service such as Sentry.
- **Audit trail for medical use.** A clinical system would need to log who ran what on which scan, which this research prototype intentionally does not do.

## 10.9 Debugging techniques for this project

Debugging is the process of finding *where* and *why* something goes wrong. These techniques are specific to this codebase.

### 1. Ask the backend how it feels: `/health`

```powershell
curl.exe http://localhost:8000/health
```

```text
{"status":"ok","model_loaded":true,"model_error":null,"cuda_available":true}
```

If `model_loaded` is false, `model_error` contains the exact reason (wrong path, corrupt file, version mismatch). In PowerShell, use `curl.exe`, because plain `curl` is an alias for a different command.

### 2. Use the interactive docs: `/docs`

FastAPI automatically generates an interactive page at `http://localhost:8000/docs` (Swagger UI). You can choose files, press "Try it out" and see the exact response and status code — no frontend involved. This quickly tells you whether a problem is in the backend or the frontend.

### 3. Call the API directly with curl

```powershell
curl.exe -F t1=@t1.nii.gz -F t1ce=@t1ce.nii.gz -F t2=@t2.nii.gz `
         -F flair=@flair.nii.gz http://localhost:8000/predict
```

`-F name=@file` sends a file as a multipart form field with that name. This is exactly what the browser sends.

### 4. Inspect the saved files for a result

Every prediction is a folder under `RESULTS_DIR` (default `artifacts/predictions/api/<id>/`). You can open `result.json` and `report.json` in any editor, load `pred.npy` in Python, or open `prediction_seg.nii.gz` in a medical viewer such as ITK-SNAP or 3D Slicer, and compare it with the input scan.

### 5. Reproduce in a Python shell without the web layer

```python
from src.inference.predictor import Predictor
from src.data.preprocess import load_separate_modalities
p = Predictor("artifacts/checkpoints/deploy/model.pt", device="cpu")
vols, aff, zooms, _ = load_separate_modalities(
    {"t1": "t1.nii.gz", "t1ce": "t1ce.nii.gz",
     "t2": "t2.nii.gz", "flair": "flair.nii.gz"})
out = p.predict("case", vols, aff, zooms)
print(out["meta"], out["timing"], out["regions"].sum(axis=(1, 2, 3)))
```

If this works but the web request does not, the bug is in the API layer. If this fails, the bug is in preprocessing or the model.

### 6. Compare with ground truth

If you have a label file, upload it (or use a bundled sample). The response contains Dice, IoU, precision, recall and HD95 per region. Low precision means the model paints too much (false positives); low recall means it misses tumour (false negatives). The "GT vs Prediction" view shows *where* they differ.

### 7. Read the training log

`train_log.jsonl` shows whether training diverged (loss rising), overfitted (train loss falling while val Dice stops improving) or stopped early. For TSA models, `tsa_gates` shows the four `tanh(gate)` values per epoch: if the gates move towards 0, the network is switching the attention branch off.

### 8. Watch the GPU

```powershell
nvidia-smi
```

This shows GPU memory use and utilisation. During training the project used about 1.1-1.2 GB peak for batch 16, so a 6 GB GPU had plenty of headroom. If another program occupies the GPU, inference can fail with an out-of-memory error.

### 9. Browser developer tools

Press F12 in the browser, open the **Network** tab and repeat the action. You see every request (`/api/predict`, slice PNGs, `/mesh`), its status code and its response. A red 422 with a `detail` message points to input problems; "failed" with no status means the backend is unreachable (proxy target wrong or server down).

### 10. Memory problems on Windows

During training on a 16 GB Windows laptop, the process was killed several times when the system ran low on RAM. The investigation found two causes, both now fixed in the code:

- **DataLoader worker processes**: on Windows each worker is a new process that re-imports PyTorch (about 1.7 GB each). The fix was `num_workers: 0` plus a thread-based loader (`ThreadedBatchLoader`) that shares memory.
- **Memory-mapped files counted against the process**: reading the 21 GB cache through `np.memmap` made the process's working set grow steadily. The fix was `seek+read` of only the needed slices (`SliceDataset._read_slices`), which keeps RAM flat.

The general lesson: when a long job dies without a Python error, check system memory (Task Manager) and the OS event log, not only your code.
