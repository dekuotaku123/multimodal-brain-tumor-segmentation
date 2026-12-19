# Dataset Research

_Last updated: 2026-12-18. Facts marked **[verified locally]** were checked against files actually downloaded in this project; others come from the cited official / primary pages._

## Summary of the decision

| | BraTS 2020 / 2021 / 2023 (official) | **MSD Task01_BrainTumour (selected)** |
|---|---|---|
| Access | Registration + data-access request (CBICA IPP for 2020; Synapse for 2021/2023) | **Public HTTP download, no login** |
| License | BraTS data-usage terms (cite challenge papers); TCIA mirror of 2021 under CC BY 4.0 | **CC-BY-SA 4.0** |
| Modalities | T1, T1ce, T2, FLAIR | T1, T1gd (=T1ce), T2, FLAIR |
| Labels | 0, 1 NCR/NET, 2 ED, 4 ET (2023: ET = 3) | 0, 1 edema, 2 non-enhancing tumour, 3 enhancing tumour |
| Cases with labels | 369 (2020), 1251 (2021) | **484** |
| Openly downloadable? | **No — needs registration** (account, DUA acceptance) | **Yes (downloaded)** |

**Selected:** Medical Segmentation Decathlon (MSD) Task01_BrainTumour. It is a legitimate, openly licensed redistribution of BraTS 2016 + 2017 data, has exactly the four modalities and the tumour sub-region labels this project needs, and can be downloaded without bypassing any access control. Its labels map one-to-one onto the BraTS evaluation regions (see "Label mapping"). The pipeline is written so that BraTS 2020/2021 can be dropped in once you obtain access (separate-modality loader, BraTS label convention used internally).

## 1. Medical Segmentation Decathlon — Task01_BrainTumour (selected)

- **Official source:** Medical Segmentation Decathlon, <http://medicaldecathlon.com/>; paper: Antonelli et al., *The Medical Segmentation Decathlon*, Nature Communications 13, 4128 (2022); Simpson et al., arXiv:1902.09063 (2019).
- **Hosting / download URL used:** AWS Open Data registry entry <https://registry.opendata.aws/msd/>, file `https://msd-for-monai.s3-us-west-2.amazonaws.com/Task01_BrainTumour.tar` (public S3 bucket used by MONAI's `DecathlonDataset`). An Academic Torrents copy is also listed (<https://academictorrents.com/details/274be65156ed14828fb7b30b82407a2417e1924a>).
- **License:** CC-BY-SA 4.0 (AWS registry, Academic Torrents metadata, and the `dataset.json` inside the archive — see inventory). Attribution required; derivatives (including redistributed processed data) must use the same license. Trained model weights are not dataset redistribution, but we still credit the source and do not publish processed data.
- **Registration:** none.
- **Origin:** BraTS 2016 and 2017 challenge data (multi-institutional glioblastoma and lower-grade glioma scans), relabelled for the Decathlon.
- **Modalities:** 4D NIfTI per case, channels `0 FLAIR, 1 T1w, 2 t1gd, 3 T2w`.
- **Annotations:** voxel-wise `0 background, 1 edema, 2 non-enhancing tumor, 3 enhancing tumour`.
- **Cases:** 484 labelled training + 266 unlabelled test (published counts). _Verified counts in "Local inventory" below._
- **Format / size:** `.nii.gz`, 240×240×155 at 1 mm isotropic, co-registered, skull-stripped. Archive `Task01_BrainTumour.tar`, 7.09 GB.
- **Compatibility:** full. Same modalities and same sub-region semantics as BraTS 2017–2021.
- **Limitations:**
  - It is older BraTS data (2016/2017). Some of these cases are also in later BraTS releases. Results are **not directly comparable** to BraTS 2020/2021 leaderboard numbers: the data, the splits and the evaluation (our own held-out split, not the official validation server) all differ.
  - Some BraTS 2016/2017 annotations were later revised.
  - The 266 test cases have no labels, so all evaluation uses a held-out patient split of the 484 labelled cases.

### Label mapping (documented)

| MSD label | Meaning | → BraTS label |
|---|---|---|
| 0 | background | 0 |
| 1 | edema | 2 (ED) |
| 2 | non-enhancing tumour | 1 (NCR/NET) |
| 3 | enhancing tumour | 4 (ET) |

Regions: **WT** = {1,2,4} ≡ MSD {1,2,3}; **TC** = {1,4} ≡ MSD {2,3}; **ET** = {4} ≡ MSD {3}. `scripts/prepare_data.py` asserts, for every case, that the voxel counts of WT/TC/ET built from the mapped labels equal those built directly from the original MSD labels.

## 2. BraTS 2020

- **Official source:** <https://www.med.upenn.edu/cbica/brats2020/data.html> (CBICA, University of Pennsylvania).
- **Access:** registration on the CBICA Image Processing Portal and a data request. The 2020 challenge is closed, and whether new registrations are still served there is uncertain.
- **License / conditions:** BraTS data-usage terms. Users must cite Menze et al. 2015 (IEEE TMI), Bakas et al. 2017 (Sci Data) and Bakas et al. 2018 (arXiv:1811.02629).
- **Content:** 369 training cases (T1, T1ce, T2, FLAIR + seg), 125 validation (no public labels).
- **Status here:** **not obtained** — requires a user account and acceptance of terms.
- **Note:** copies on Kaggle and other mirrors are not official distribution channels. Per the project rules they were **not** used.

## 3. BraTS 2021 (RSNA-ASNR-MICCAI)

- **Official source:** <https://www.med.upenn.edu/cbica/brats2021/>; originally Synapse project `syn25829067`. Paper: Baid et al., arXiv:2107.02314.
- **Current access:** community answers on the Synapse forum say BraTS 2021 training data is now distributed as the `BraTS-GLI` folder of the BraTS 2023 challenge (Synapse `syn51156910`). The data are the same except that ET is labelled **3** instead of 4. Access requires a Synapse account, challenge registration, and joining the data-access team after the request is approved. (Sources: <https://synapse.org/Synapse:syn27046444/discussion/threadId=10197>, <https://synapse.org/Synapse:syn51156910/discussion/threadId=10179>.)
- **Content:** 1251 labelled training cases, 4 modalities, NIfTI.
- **Status here:** **not obtained** — user-only step (see below).

## 4. BraTS 2023 (GLI and other sub-challenges)

- **Source:** Synapse `syn51156910`. Same access route as above.
- **Labels:** 1 NCR, 2 ED, **3 ET**. The loader would need `label_convention` mapping 3→4 (supported via the API's convention switch / a one-line mapping).
- **Status here:** not obtained.

## 5. Image–text datasets investigated (for Text-Spatial Attention)

| Dataset | What it is | Usable here? |
|---|---|---|
| **TextBraTS** (Shi et al., MICCAI 2025; arXiv:2506.16784; HF `Jupitern52/TextBraTS`) | Volume-level text reports for the 369 BraTS 2020 training cases. GPT-4o drafted them and radiologists refined them. | **No, for this data.** Reports are keyed to BraTS 2020 case IDs. MSD case IDs are not mapped to BraTS 2020 IDs, so pairing them would require guessing, which would create fabricated pairs. The MRI images must also come from the official BraTS 2020 site. **Recommended next step if you obtain BraTS 2020 access.** |
| MIMIC-CXR, ROCO, PMC-OA, etc. | Chest X-ray / figure-caption corpora | No — wrong anatomy/modality; no pairing with brain MRI. |
| BraTS itself | Segmentation labels only | No paired text. |

**Consequence:** no paired per-patient image–report supervision was available for the data we could legitimately obtain. The Text-Spatial Attention module was therefore evaluated as a **controlled experimental input**. Its text consists of fixed, non-patient-specific definitions of the WT/TC/ET regions, encoded by a frozen biomedical BERT. It was compared against an equal-capacity learned-token control (E5). No reports were fabricated and no vision-language learning is claimed.

## 6. Other brain MRI datasets considered (not used)

- **UCSF-PDGM**, **UPENN-GBM** (TCIA): multimodal glioma MRI with segmentations, but they need TCIA download tooling and have their own data-use terms. Not needed given MSD.
- **BraTS-Africa / BraTS-PED / BraTS-MEN** (2023+): Synapse access, same user-only step.

## User-only steps (if you want official BraTS)

1. Create a Synapse account at <https://www.synapse.org/>. Validation may be needed for some datasets.
2. Open the BraTS 2023 challenge page (`syn51156910`), register for the challenge, and submit the data-access form with your Synapse username.
3. After you are added to the data-access team, download `BraTS-GLI` training data (this contains BraTS 2021) and place it under `data_raw/BraTS2021/`.
4. Optionally, for TextBraTS, obtain BraTS 2020 through the official CBICA route.

These steps need personal registration and acceptance of the data-use terms, so they were not part of this project.

## Local inventory

| Item | Value |
|---|---|
| Archive | `Task01_BrainTumour.tar`, 7,608,266,240 bytes. **Verified**: size equals S3 Content-Length, and the recomputed S3 multipart ETag matches (`dfd1b5a5df62dadb48cad3d347148c70-907`, 907 × 8 MiB parts; `scripts/verify_download.py`). |
| dataset.json | name "BRATS", licence "CC-BY-SA 4.0", release "2.0 04/05/2018", reference BraTS 2017; modality 0 FLAIR, 1 T1w, 2 t1gd, 3 T2w; labels 0 bg, 1 edema, 2 non-enhancing tumor, 3 enhancing tumour |
| Files | imagesTr 484, labelsTr 484, imagesTs 266 (unlabelled, unused). macOS `._*` resource-fork entries in the tar were excluded. |
| Processed OK | **484 / 484**, 0 validation errors |
| Shape / spacing | all 240×240×155, all 1.0 mm isotropic; header affine is identity in every case (orientation codes read "RAS" nominally); no resampling needed |
| Crop check | 0 cases lost any tumour voxel to the 192×192 brain-centred crop |
| Label check | For all 484 cases, WT/TC/ET voxel counts after the MSD→BraTS mapping equal those computed from the original MSD labels |
| Cases without ET | 12 (BRATS_023, BRATS_024, BRATS_025, BRATS_026, BRATS_027, BRATS_029, BRATS_030, BRATS_175, BRATS_176, BRATS_177, BRATS_178, BRATS_226); cases without TC: 0 |
| Tumour volume, mL, median [min–max] | WT 94.2 [7.3–318.3], TC 32.0 [0.1–133.8], ET 14.9 [0.0–116.7] |
| Cached axial slices per case | median 138 (brain extent); with tumour: median 72 |
| Patient split (seed 42) | train **339**, val **73**, test **72** (`configs/split.json`, disjoint by construction and asserted) |
| Training slices | 46,598 in total, 23,789 (51.1%) containing tumour |
| Cache | `data_cache/`, 21 GB (float16), not redistributed |
