# Preprocessing and Evaluation Protocol

## Preprocessing (`src/data/preprocess.py`, `scripts/prepare_data.py`)

The same functions are used for offline caching (training) and online inference (API).

| Step | Decision | Why |
|---|---|---|
| Loading | MSD 4D NIfTI (channels FLAIR, T1w, T1gd, T2w) or 4 separate 3D files (BraTS style). Internal modality order is T1, T1ce, T2, FLAIR. | Supports both MSD and official BraTS layouts. |
| Validation | Equal 3D shapes; finite values; non-constant volumes; identical affines across modalities (tol 1e-3); label shape equals image shape; labels within the expected set. | Catches unregistered or misordered uploads. Errors are raised, never silently fixed. |
| Orientation | Axis codes are recorded but no reorientation is applied. MSD headers carry an **identity affine** (codes read "RAS" nominally). | All modalities share one grid, so reorientation is unnecessary for segmentation. Any statement in the reports about image sides is therefore labelled image-geometry, not anatomical. |
| Resampling | Only if spacing differs from 1 mm by more than 0.05 (linear for images, nearest for labels). On MSD: never triggered. | MSD/BraTS are already 1 mm isotropic. |
| Background / brain mask | Brain = union of non-zero voxels over modalities. | Data are skull-stripped with exact-zero background. |
| Intensity normalisation | Per modality, z-score using brain voxels only; clip to [−5, 5]; background set to 0. | MRI intensities are arbitrary units and differ per scanner. |
| Label conversion | MSD {0,1,2,3} → BraTS {0,2,1,4}; WT/TC/ET built from BraTS labels. Per case, the region voxel counts are asserted equal to those computed directly from the MSD labels. | Uses the standard BraTS evaluation regions. |
| Cropping | 192×192 in-plane window centred on the brain bounding box. Axial range limited to slices that contain brain. Offsets are saved and predictions pasted back with `uncrop`. Tumour voxels lost by cropping are counted per case (expected 0). | Shrinks inputs by 36% with no loss. 192 is compatible with patch 4 and window 6. |
| Slices | 2.5D: centre slice ± 1 neighbour × 4 modalities = 12 channels. | Some through-plane context at 2D cost. |
| Cache | float16 `.npy` per case, memory-mapped by the DataLoader; `index.json` stores per-slice tumour flags. | Fast random access, no full-dataset RAM load. |
| Split | Patient-level 70/15/15, seed 42, from sorted case IDs (`configs/split.json`). Disjointness is asserted at load time. | Prevents slice-level leakage between splits. |
| Sampling | Each epoch draws `samples_per_epoch` = 6000 training slices, 60% containing tumour, re-drawn every epoch. | Counteracts the slice-level class imbalance. |
| Augmentation | Random left-right and anterior-posterior flips; per-modality intensity scale ±10% and shift ±0.1 inside the brain. | Cheap, label-preserving. |

## Evaluation (`src/evaluation/metrics.py`, `scripts/evaluate.py`)

| Aspect | Choice |
|---|---|
| Unit | **Per patient, 3D.** Slice predictions are stacked, pasted back into the original 240×240×155 grid and compared with the original label volume read from the raw NIfTI. |
| Averaging | **Macro**: mean (and sd, median) over patients, each patient weighted equally. **Micro** (pooled-voxel) Dice is also reported. |
| Regions | WT = {1,2,4}, TC = {1,4}, ET = {4} (BraTS labels). |
| Threshold | Sigmoid > 0.5 per region. Fixed in advance, **not tuned** on validation or test. |
| Post-processing | Only **hierarchy enforcement by union**: TC ← TC ∪ ET, WT ← WT ∪ TC ∪ ET (equivalently, the thresholded regions are converted to a BraTS label map and back). No connected-component filtering, no ET-volume thresholding, no TTA. Reported metrics, report volumes and the exported NIfTI all use these nested masks. The per-epoch validation used for model selection uses the raw thresholded regions. |
| Empty masks | GT and prediction both empty: Dice = IoU = 1, HD95 = 0. Exactly one empty: Dice = IoU = 0, HD95 = 373.13 mm (volume diagonal, BraTS convention). |
| HD95 | 95th percentile of pooled symmetric surface distances (surfaces from 6-connected erosion; EDT in mm), as in `medpy.hd95`. |
| Precision / Recall / Specificity | Per patient, voxel-wise, then macro-averaged. Specificity is computed over the full 240×240×155 grid, so it is dominated by background and is close to 1 for every model. |
| Splits | **Model selection:** validation mean Dice on a fixed random subset of 25 validation patients, using the cropped cache volumes, every epoch. **Reported:** full validation split (73) and **held-out test split (72)**, each evaluated once per final checkpoint. |
| Comparability | Our own split of MSD Task01. **Not comparable** to BraTS challenge leaderboard numbers. |
