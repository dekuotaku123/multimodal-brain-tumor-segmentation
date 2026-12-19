# Part 11 — Complete Interview Preparation

This part is a question bank. It is organised by difficulty, from "what does it do?" up to production incidents. Every answer is grounded in the code in this repository.

Do not try to memorise the answers word for word. Interviewers notice memorised answers quickly, and a small follow-up question breaks them. Instead, learn **how each answer is reasoned out**. Each question gives you six things:

- **Answer** — the correct content.
- **Reasoning** — how to think your way to that answer.
- **Concept** — the underlying idea, taught briefly.
- **Project example** — a concrete file, function or number from this repository.
- **Likely follow-ups** — what the interviewer will probably ask next.
- **Say it like this** — a natural spoken version.

## How to reason through any question: a 5-step method

Use these five steps for any question, including ones that are not in this bank.

1. **Restate what is really being asked.** Many questions sound vague. "Is it scalable?" usually means "where does it break first, and what would you do about it?" Name the real question before you answer.
2. **Locate it in the system.** Decide which component the question touches:
   - browser (React);
   - proxy (Vite in development, nginx in Docker);
   - FastAPI routes (`backend/app/main.py`);
   - the service layer (`backend/app/service.py`);
   - the ML package (`src/`);
   - files on disk (`results/<id>/`).

   Saying "that happens in `InferenceService.run`" instantly shows you know the code.
3. **State what exists, honestly.** Separate what is implemented from what you would add. "Today there is no authentication; for a real deployment I would add..." is a strong answer. Pretending a feature exists is a weak one.
4. **Give the trade-off.** Every engineering choice costs something. Name the cost: memory, latency, complexity, accuracy or development time. Then say why it was acceptable here (a laptop GPU, a research prototype, a single user).
5. **Back it with evidence.** Quote a number or a test: 48 tests, 72 test patients, mean Dice 0.822, a bootstrap confidence interval, 26.8 MB model, about 11 s CPU inference. Evidence turns an opinion into an engineering argument.

> **Interview tip:** If you do not know something, say what you would check and where. "I haven't measured that; I'd time `predict_slices` separately from `uncrop` with the timing fields the predictor already returns" is better than a guess.

---

## Level 1: Basic Understanding

### Q1. What does your project do, in one or two sentences?

**Answer:** It is a full-stack research prototype that takes the four standard brain MRI scans of a patient (T1, T1ce, T2, FLAIR) and automatically outlines three nested tumour regions: whole tumour, tumour core and enhancing tumour. The result is shown in a web app with a 2D slice viewer, a 3D tumour model and a measurement report.

**Reasoning:** An opening question tests whether you can summarise without jargon. Mention the input, the output and how a user sees it. Leave out architecture details unless asked.

**Concept:** *Segmentation* means labelling every pixel (in 3D, every *voxel*) of an image with a class. Classification only says "tumour or no tumour" for the whole image. Segmentation says exactly *where* the tumour is.

**Project example:** The deployed model (`artifacts/checkpoints/deploy/model.pt`, experiment E3) outputs a label map with BraTS labels 0/1/2/4. From those labels, the WT/TC/ET regions are built (`src/data/labels.py`).

**Likely follow-ups:**
- *Who would use it?* Researchers and students. It is not a clinical tool.
- *What data was it trained on?* 484 labelled patients from the public MSD Task01_BrainTumour dataset.

**Say it like this:** "It's a brain tumour segmentation system. You give it the four standard MRI sequences for a patient, and it outlines the whole tumour, the tumour core and the actively enhancing part, voxel by voxel. Then a web app lets you scroll through the slices, rotate a 3D model of the tumour and read a report of measured volumes. It's a research prototype, not a medical device."

### Q2. Why did you build it? What problem does it address?

**Answer:** Outlining a brain tumour by hand on a 3D MRI takes a long time: an expert works slice by slice through about 155 slices per sequence. Different experts also draw slightly different outlines. Automatic segmentation is a well-studied research problem (the BraTS benchmark), and it is the building block for measuring tumour volume over time. I wanted to build the whole pipeline end to end: data verification, a model written from scratch, honest evaluation, and an app someone can actually use.

**Reasoning:** Interviewers want to see that you understand the motivation, not just the code. Give the domain reason (manual delineation is slow and variable) and the engineering reason (to practise the whole lifecycle).

**Concept:** *Inter-rater variability* is when two experts disagree on the same image. Automated tools give a repeatable output: the same input always gives the same result.

**Project example:** The README "Why it matters" section; the evaluation in `scripts/evaluate.py` measures how closely the model matches the expert labels.

**Likely follow-ups:**
- *Is it faster than a human?* Model inference on a GPU took about 1.7 s per volume in the demo, and about 11 s on CPU in Docker. Manual outlining takes far longer, but I didn't time a radiologist, so I wouldn't quote a speed-up factor.
- *Would doctors trust it?* Not as it stands: it isn't clinically validated.

**Say it like this:** "Manual tumour outlining in 3D is slow and varies between experts, and automatic segmentation is a standard research problem. I also wanted to own the whole lifecycle, from verifying the dataset to evaluating honestly to shipping a usable app, rather than just training a model in a notebook."

### Q3. What are the four MRI inputs, and why does the model need all four?

**Answer:** The four inputs are T1, T1ce (T1 after a contrast agent), T2 and FLAIR. Each MRI sequence shows different tissue properties:
- **FLAIR and T2** make edema (swelling) look bright. They are best for the whole tumour.
- **T1ce** shows where contrast leaks into the tumour. That is the enhancing tumour.
- **T1** gives the anatomical baseline.

No single sequence shows all three regions well, so the model stacks all four as input channels.

**Reasoning:** This tests whether you understand the domain behind the "multimodal" part of the title.

**Concept:** *Multimodal input* means combining different views of the same object. Here they are stacked as channels, the same way a colour image stacks red, green and blue.

**Project example:** `src/data/preprocess.py` defines `MODALITIES = ("t1", "t1ce", "t2", "flair")`, and the 2.5D input stacks 3 slices × 4 modalities = 12 channels.

**Likely follow-ups:**
- *What if one modality is missing?* The API rejects the request with HTTP 422 ("Missing modalities"). There is no missing-modality model.
- *What order is the MSD 4D file in?* FLAIR, T1, T1ce, T2 (`MSD_CHANNEL_ORDER`).

**Say it like this:** "Each MRI sequence highlights something different. FLAIR and T2 show the edema, contrast-enhanced T1 shows the enhancing tumour, and plain T1 is the anatomical reference. So I feed all four as channels and let the network combine them."

### Q4. What are WT, TC and ET?

**Answer:**
- **WT (whole tumour):** everything abnormal, including edema. In BraTS labels that is 1 + 2 + 4.
- **TC (tumour core):** the tumour without the edema. In BraTS labels that is 1 + 4.
- **ET (enhancing tumour):** only the enhancing part. In BraTS labels that is 4.

The three regions are nested: ET sits inside TC, which sits inside WT.

**Reasoning:** Know the definitions and the nesting. The nesting explains several design decisions later on, such as sigmoid outputs and hierarchy enforcement.

**Concept:** *Overlapping (nested) regions* versus mutually exclusive classes. Because a voxel can be in WT and TC and ET at the same time, the model predicts three independent yes/no maps instead of one choice among classes.

**Project example:** `brats_to_regions` in `src/data/labels.py`: `wt = (seg==1)|(seg==2)|(seg==4)`, `tc = (seg==1)|(seg==4)`, `et = seg==4`.

**Likely follow-ups:**
- *Why not predict the labels 1/2/4 directly?* The evaluation is defined on the regions, and predicting the regions directly matches the metric.
- *What guarantees the nesting in the output?* `regions_to_brats` followed by `brats_to_regions` in the predictor.

**Say it like this:** "Whole tumour is everything abnormal including the swelling, tumour core is the solid tumour without the swelling, and enhancing tumour is the part that lights up with contrast. They're nested like Russian dolls, which is why I predict three separate yes/no maps rather than one class per voxel."

### Q5. Who are the intended users?

**Answer:**
- Researchers, students and engineers who want to run or study brain tumour segmentation.
- Anyone wanting to see an end-to-end medical-imaging ML system, from data to deployment.

It is explicitly **not** for patient care. Every report carries a disclaimer, and the training data covers only one public dataset.

**Reasoning:** Be clear about scope. Overclaiming clinical use is a red flag in medical ML interviews.

**Concept:** *Intended use* is a formal idea in medical-device regulation. A tool used for diagnosis must be validated and approved by regulators. This project is not.

**Project example:** `DISCLAIMER` in `src/reporting/report.py`, the `"disclaimer"` field in `/model/info`, and the README banner "Not a medical device".

**Likely follow-ups:**
- *What would it take to be clinical?* External validation on data from other hospitals, regulatory approval, DICOM integration and security.
- *Could a radiologist use it as a second opinion?* Only in a research setting.

**Say it like this:** "It's aimed at research and education: people who want to run, study or extend a tumour segmentation pipeline. I was careful to mark it as not a medical device; it's trained on one public dataset and has no clinical validation."

### Q6. What are the main features?

**Answer:**
- **Two ways to run a case:** a bundled held-out test case (if sample cases are present), or uploading your own NIfTI files (four separate files or one 4D file), optionally with a ground-truth label.
- **Automatic segmentation** of WT/TC/ET.
- **Metrics** (Dice, IoU, precision, recall, HD95) when a label is supplied.
- **2D viewer:** any plane, modality switch, overlay opacity, region toggles, zoom and pan, ground truth next to the prediction, all modalities side by side.
- **3D view:** marching-cubes surfaces of each region.
- **Report:** volumes, slice ranges, connected components; also downloadable as Markdown.
- **Download** of the segmentation as NIfTI.
- **Results are shareable** through the URL hash.

**Reasoning:** List the features the user experiences, then mention one or two engineering features (validation, nesting, caching) to show depth.

**Concept:** A *feature* is user-visible behaviour, as opposed to internal mechanisms.

**Project example:**
- `frontend/src/components/SliceViewer.tsx` (modes `single`, `gt-vs-pred`, `modalities`);
- `Mesh3D.tsx`;
- `ResultPanels.tsx`;
- the endpoints in `backend/app/main.py`.

**Likely follow-ups:**
- *How does sharing work?* `App.tsx` writes the prediction ID into `window.location.hash`, and on load fetches `/results/{id}`.
- *How long are results kept?* The newest 50 (`MAX_RESULTS`).

**Say it like this:** "You can run a held-out test case or upload your own scans. You get the segmentation, metrics if you supplied a ground truth, a 2D viewer with overlays and side-by-side ground truth, a rotatable 3D model, a measurement report, and a NIfTI download. The URL carries the prediction ID, so a result can be reopened or shared."

### Q7. Walk me through what happens when a user clicks "Run".

**Answer:**
1. The browser sends `POST /api/predict/sample/{name}` (or `/api/predict` with uploaded files).
2. The dev server or nginx proxies the request to FastAPI.
3. The backend loads the NIfTI volumes in a worker thread and validates them.
4. It preprocesses them: brain mask, z-score normalisation, crop to 192×192.
5. The model predicts each axial slice using 3-slice context.
6. The probabilities are pasted back into the original 240×240×155 grid, thresholded at 0.5 and made nested.
7. If a label exists, the backend computes metrics. It builds the report and saves the files under `results/<id>/`.
8. It returns a JSON summary.
9. The browser then fetches the report, the slice PNGs and later the mesh.

**Reasoning:** Show the flow across component boundaries, and say what data moves at each step.

**Concept:** The *request/response lifecycle*: a client request passes through layers until a response comes back.

**Project example:** `predict_sample` in `main.py` → `InferenceService.run` → `Predictor.predict` → `preprocess_case` / `predict_slices` / `uncrop` / `regions_to_brats`. The full sequence is in diagram d04.

**Likely follow-ups:**
- *Where does the time go?* Model inference itself is small on a GPU. Loading the NIfTI files, preprocessing, and saving the outputs and report also take time; on CPU, inference dominates.
- *Is the browser blocked?* No. The `fetch` is asynchronous, and the UI shows a spinner.

**Say it like this:** "Clicking Run posts to the backend through the proxy. FastAPI loads and validates the volumes in a worker thread, preprocesses them, runs the model slice by slice, pastes the result back into the original grid and enforces the region nesting. Then it computes metrics if there's a label, writes the report and files to a results folder, and returns a JSON summary. The browser then pulls the report, slice images and 3D mesh by prediction ID."

### Q8. What is your technology stack?

**Answer:**
- **ML:** Python 3.12, PyTorch (model and training), NumPy/SciPy (array maths, distance transforms), nibabel (reading NIfTI), scikit-image (marching cubes), matplotlib (figures).
- **Backend:** FastAPI served by uvicorn.
- **Frontend:** React 19 + TypeScript, built with Vite, styled with Tailwind CSS v4; Plotly.js for 3D.
- **Deployment:** Docker Compose with two containers. The backend uses CPU PyTorch on `python:3.12-slim`; the frontend is nginx serving the built app and proxying `/api`.
- **Testing:** pytest (48 tests).

**Reasoning:** Group by layer. It sounds organised and shows you know where each piece lives.

**Concept:** A *stack* is the set of technologies layered to build an application.

**Project example:** `requirements.txt`, `backend/requirements.txt`, `frontend/package.json`, `backend/Dockerfile`, `frontend/Dockerfile`, `docker-compose.yml`.

**Likely follow-ups:**
- *Why FastAPI?* Typed request validation, automatic OpenAPI docs and async support, which matter for file uploads.
- *Why no database?* Each result is a set of files read back by ID. No queries or relations are needed.

**Say it like this:** "PyTorch for the model, with NumPy, SciPy and nibabel for medical image handling. FastAPI behind uvicorn for the API. React, TypeScript and Tailwind with Plotly for the viewer. Docker Compose with nginx for deployment, and pytest for 48 tests."

### Q9. What dataset did you use, and why that one?

**Answer:** The Medical Segmentation Decathlon **Task01_BrainTumour**. It has 484 labelled patients derived from BraTS 2016/2017; each volume is 240×240×155 at 1 mm, co-registered and skull-stripped. Its licence is CC-BY-SA 4.0. I chose it because:
- it is openly downloadable without registration;
- it has exactly the four modalities and the tumour labels I needed;
- the official BraTS 2020/2021 releases require personal registration and agreement to a data-use agreement (DUA).

**Reasoning:** Data choice matters ethically and legally. Show that you respected licensing.

**Concept:** *Dataset licensing.* CC-BY-SA means you must credit the source, and anything derived from it must be shared under the same licence.

**Project example:**
- `DATASET_RESEARCH.md`;
- the download was verified with `scripts/verify_download.py` against the S3 multipart ETag `dfd1b5a5...-907` and the size 7,608,266,240 bytes.

**Likely follow-ups:**
- *Are your numbers comparable to the BraTS leaderboard?* No. The data, the split and the evaluation server are all different.
- *Did you redistribute the data?* No. The GitHub repo contains no MRI data; the sample cases are gitignored.

**Say it like this:** "I used MSD Task01, which is 484 BraTS-derived cases under a CC-BY-SA licence, downloadable without registration. The newer official BraTS releases need personal registration, so I didn't use them. I verified the 7.6 GB download against its S3 ETag before using it."

### Q10. How did you split the data, and why does that matter?

**Answer:** I split by **patient**, 70/15/15 with seed 42: 339 train, 73 validation, 72 test. No slices from one patient appear in two splits, and the code asserts this when the split is loaded. Splitting by slice would leak information: neighbouring slices of the same tumour are almost identical, so the test score would be inflated.

**Reasoning:** Data leakage is one of the most common ML interview topics. Explain why slice-level splitting is wrong for 3D medical data.

**Concept:** *Data leakage* is when information from the test data influences training, so scores look better than true generalisation.

**Project example:** `patient_split` and `assert_disjoint` in `src/data/split.py`; the saved split is `configs/split.json`; the test `test_patient_split_disjoint_and_reproducible` checks it.

**Likely follow-ups:**
- *How was the model chosen without touching test?* On full-validation mean Dice (E3: 0.826).
- *Why seed 42?* Any fixed seed works. What matters is that the split is reproducible.

**Say it like this:** "I split by patient, not by slice: 339, 73 and 72 patients, with a fixed seed, and the code asserts there's no overlap. Adjacent slices of one patient are nearly identical, so a slice-level split would leak and inflate the test score."

### Q11. What results did you get?

**Answer:** On 72 held-out test patients, the deployed model E3 (Swin-UNet, Dice+Focal loss) got mean Dice **0.822**: WT 0.903, TC 0.813, ET 0.750. WT HD95 was 5.0 mm.

The U-Net baseline (E1) got 0.813. The paired bootstrap says the E3 gain is **not statistically significant**: the 95% CI is [−0.002, +0.019].

The text-attention variant (E4) was significantly *worse*, 0.807.

**Reasoning:** Give the headline number with context: the split, the baseline and the significance. Don't round up and don't hide the negative result.

**Concept:** The *Dice coefficient* is 2×overlap / (size of prediction + size of truth). 1 is perfect, 0 is no overlap.

**Project example:** `artifacts/results/comparison_test.md`, `artifacts/results/paired_bootstrap_test.md`, `artifacts/results/E3_swinunet_dicefocal/summary_test.json`.

**Likely follow-ups:**
- *Why is ET the lowest?* ET is small and thin, so a few voxels of error cost a lot of Dice. Three test patients have no ET at all.
- *Why deploy E3 when E5's test mean is 0.823?* I selected on the validation split (E3 0.826 vs E5 0.816), not on test.

**Say it like this:** "The deployed model gets a mean Dice of 0.822 on 72 held-out patients: 0.90 whole tumour, 0.81 core, 0.75 enhancing. It's 0.009 above my U-Net baseline, but a paired bootstrap says that's not significant. I report that honestly rather than claim the transformer wins."

### Q12. What is the deployed model, and where does it come from?

**Answer:** It is experiment **E3**: a hybrid Swin-Transformer encoder with a U-Net decoder, 7.0 M parameters, trained with the Dice+Focal loss. The checkpoint is from epoch 32. `scripts/export_model.py` strips the training checkpoint down to the weights plus the config, which gives `artifacts/checkpoints/deploy/model.pt` (26.8 MB, SHA-256 recorded in `model_card.json`).

**Reasoning:** Show you know the artefact's provenance (where it came from and how it was produced).

**Concept:** *Model export* separates what inference needs (weights and config) from what only training needs (optimiser state, RNG state, history).

**Project example:** `scripts/export_model.py` converts weights to float32 and writes the SHA-256 and size; the backend loads the file through `MODEL_CHECKPOINT`.

**Likely follow-ups:**
- *Why was it chosen?* Best full-validation mean Dice (0.826).
- *Is it also on Kaggle?* Yes, the same weights, with a model card and the test results.

**Say it like this:** "The deployed model is E3, a Swin-UNet trained with Dice plus Focal loss, from epoch 32. An export script strips the optimiser and training state, leaving a 26.8 MB file with just weights and config, plus a model card with its hash. I picked E3 because it had the best validation score."

### Q13. How does a user see the results?

**Answer:** In three tabs:
- **2D viewer:** a canvas showing the selected modality slice with a coloured overlay. WT is yellow, TC red, ET blue.
- **3D tumour:** Plotly meshes of each region; drag to rotate.
- **Report & stats:** the findings text, volumes, and a ground-truth metrics table if a label was given.

There is also a download link for the segmentation NIfTI.

**Reasoning:** Connect the UI to the API calls behind it.

**Concept:** *Overlay rendering.* The label PNG is turned into a coloured, semi-transparent image and drawn on top of the grayscale MRI.

**Project example:** `colorize()` in `SliceViewer.tsx` maps pixel values 1/2/4 to region colours; `REGION_COLORS` is in `api.ts`.

**Likely follow-ups:**
- *Why does the backend send label PNGs rather than coloured images?* So the browser can toggle regions and change opacity without new requests.
- *How is the 3D mesh made?* With marching cubes on the server.

**Say it like this:** "There are three tabs: a 2D viewer with coloured overlays and side-by-side ground truth, a rotatable 3D model of each region, and a report with volumes and metrics. You can also download the segmentation as a NIfTI file to open in any medical viewer."

### Q14. What is the report, and is it AI-generated text?

**Answer:** No. The report is **deterministic template code**. Every sentence is filled in from numbers measured on the predicted masks:
- volumes in mL;
- the axial slice range and the largest cross-section;
- the bounding box;
- the number of connected components;
- whether the centroid lies left or right of the brain-mask centre, explicitly labelled as an image-geometry statement.

It never states a diagnosis, grade or prognosis. A test checks that banned words such as "glioma", "grade" and "diagnosis" never appear in the findings.

**Reasoning:** Interviewers often assume "report" means an LLM. Be precise.

**Concept:** *Evidence-grounded output* means every statement can be traced to a measurement, so it cannot hallucinate.

**Project example:** `build_report` in `src/reporting/report.py`; `test_report_grounded` in `tests/test_metrics_report.py`.

**Likely follow-ups:**
- *Why not use an LLM?* It could invent clinical claims. A template is safer, testable and has zero cost.
- *What is "mean probability inside"?* The average sigmoid output inside each region. It is uncalibrated and labelled as such.

**Say it like this:** "The report isn't generated by a language model. It's a template filled with measurements from the masks: volumes, slice ranges, components, extent. Because every sentence comes from a number, it can't hallucinate, and a unit test makes sure it never uses diagnostic words."

### Q15. What experiments did you run?

**Answer:** Five, all on the same split and with the same training recipe:

| Experiment | Model | Loss |
|---|---|---|
| E1 | 2.5D U-Net baseline | Dice+BCE |
| E2 | Swin-UNet | Dice+BCE |
| E3 | Swin-UNet | Dice+Focal |
| E4 | E3 + Text-Spatial Attention with fixed BiomedBERT text tokens | Dice+Focal |
| E5 | Same as E4, but the tokens are learned parameters with no text (the control) | Dice+Focal |

**Reasoning:** Show that each experiment changes one thing, so the comparisons are meaningful (an *ablation*).

**Concept:** An *ablation study* changes one component at a time to measure its effect.

**Project example:** `configs/e1_unet.yaml` … `configs/e5_swin_tsa_learned.yaml`, all deep-merged with `configs/base.yaml`.

**Likely follow-ups:**
- *Which comparison isolates the loss?* E2 vs E3.
- *Which isolates the text content?* E4 vs E5.

**Say it like this:** "Five experiments, each changing one thing. U-Net vs Swin with the same loss. Dice-BCE vs Dice-Focal with the same model. Then text attention, plus a matched control with learned tokens, so I could separate the effect of the text from the effect of extra capacity."

### Q16. What is the "text" part of the project?

**Answer:** **Text-Spatial Attention (TSA)** is a cross-attention module. It lets image features at the two deepest encoder stages "look at" 98 token embeddings. Those embeddings come from a frozen biomedical BERT reading three fixed sentences that define WT, TC and ET. It was an experiment (E4).

The text is the same for every patient, so it carries no patient-specific information. The trained model ignored it: zeroing or shuffling the tokens changed fewer than 0.5% of the predicted voxels. The deployed model (E3) does not use text.

**Reasoning:** Be honest that this was a negative result, and explain why it was expected.

**Concept:** *Cross-attention* means one set of tokens (queries, here the image) gathers information from another set (keys/values, here the text).

**Project example:** `src/attention/text_spatial.py`, `src/attention/text_prompts.py`, `scripts/make_text_embeddings.py`, `text_sensitivity_test.json`.

**Likely follow-ups:**
- *Why include a failed idea?* The question was legitimate, I tested it properly with a control, and a negative result is a finding too.
- *What would make it work?* Paired, patient-specific reports, e.g. TextBraTS with BraTS 2020.

**Say it like this:** "I tested whether attaching text embeddings of the three region definitions would help, using a cross-attention module. With a matched learned-token control, it turned out the text made things slightly worse and the model basically ignored it. That makes sense because the text is identical for every patient. Real benefit would need patient-specific reports."

### Q17. Is this project production-ready?

**Answer:** No. It is a well-engineered prototype. On the production side it has:
- input validation;
- upload limits;
- error codes;
- a health check;
- Docker deployment with a non-root user;
- tests.

It lacks:
- authentication;
- persistent storage beyond a capped results folder;
- horizontal scaling (one worker, and one inference at a time because of a lock);
- monitoring and alerting;
- clinical validation and regulatory approval.

**Reasoning:** Interviewers test self-awareness. Separate engineering readiness from medical readiness.

**Concept:** *Production readiness* covers security, reliability, observability, scalability and compliance, not just "it works".

**Project example:** `uvicorn ... --workers 1` in `backend/Dockerfile`; `threading.Lock` in `InferenceService`; there is no auth middleware anywhere in `main.py`.

**Likely follow-ups:**
- *First three things you'd add?* Auth, a job queue with object storage, and monitoring.
- *Medical side?* External validation and regulatory work.

**Say it like this:** "It's a solid prototype, not a production system. It validates inputs, limits uploads, has health checks, tests and a Docker deployment, but there's no authentication, no scaling beyond one inference at a time, and no monitoring. And medically it's unvalidated, so even perfect engineering wouldn't make it clinical."

### Q18. What hardware did you train on, and how long did it take?

**Answer:** A Windows 11 laptop with an RTX 4050 Laptop GPU (6 GB VRAM) and 16 GB RAM, using PyTorch 2.11 with CUDA 12.8 and bf16 mixed precision. Training times per experiment were roughly:

| Experiment | Training time |
|---|---|
| E1 | 25 min |
| E2 | 63 min |
| E3 | 124 min (it ran all 40 epochs) |
| E4 | 28 min |
| E5 | 43 min |

Early stopping ended most runs before 40 epochs.

**Reasoning:** Show the constraint drove design choices: a 2.5D model, a reduced Swin, a float16 cache and memory-friendly loading.

**Concept:** *Compute budget.* Model size and data pipeline are chosen to fit the available hardware.

**Project example:** `train_summary.json` per experiment; `model_benchmark.json` (peak training memory about 1.1–1.2 GB at batch 16).

**Likely follow-ups:**
- *Why not use cloud GPUs?* Not needed: the models fit in memory comfortably on the laptop.
- *Why do E1 and E3 take longer per epoch?* They used the older CPU augmentation pipeline.

**Say it like this:** "Everything was trained on a laptop RTX 4050 with 6 GB, using bf16. Runs took between about 25 minutes and two hours, with early stopping. That constraint is why I went 2.5D with a slimmed-down Swin."

### Q19. What does "2.5D" mean in your project?

**Answer:** The model is a 2D network, but each input includes the slice to predict plus one neighbouring slice above and below, for every modality. That gives 3 × 4 = 12 input channels. The output is the segmentation of the centre slice only. It is a middle ground: some 3D context at 2D memory cost.

**Reasoning:** Explain both what it is and why it was chosen.

**Concept:**
- *2D* models treat slices independently.
- *3D* models process whole volumes, which needs much more memory.
- *2.5D* adds neighbouring slices as extra channels.

**Project example:** `context_stack` in `src/data/dataset.py`; `context: 1` in `configs/base.yaml`; at the volume edges, the edge slice is repeated (`np.clip`).

**Likely follow-ups:**
- *What do you lose vs 3D?* Long-range context along the vertical (z) axis.
- *How is the 3D result assembled?* Every slice is predicted, then the predictions are stacked.

**Say it like this:** "It's a 2D network that sees three adjacent slices of all four modalities, so twelve channels, and predicts the middle slice. You get some through-plane context without the memory cost of a full 3D model."

### Q20. How do you know the model isn't just memorising?

**Answer:**
- The test set is 72 patients the model never saw, and the split is checked for overlap.
- Model selection used validation data, not test data.
- Training used augmentation and early stopping on validation Dice.
- The validation scores on 73 patients (0.826 for E3) are close to the test scores (0.822), which suggests the model generalises within this dataset.

**Reasoning:** Separate *within-dataset* generalisation (shown) from *cross-dataset* generalisation (not shown).

**Concept:** *Overfitting* means fitting the training data at the expense of new data. Held-out evaluation and early stopping detect and limit it.

**Project example:** `patience: 8` in `configs/base.yaml`; `scripts/evaluate.py` evaluates on the test split; `split.json`.

**Likely follow-ups:**
- *Will it work on other hospitals' scans?* Unknown. That needs an external test set.
- *Did you tune the threshold on test?* No. 0.5 was fixed in advance.

**Say it like this:** "The 72 test patients were never used for training or for choosing the model, and validation and test scores agree closely. That shows generalisation within this dataset. Across scanners or hospitals is untested, so I don't claim that."

### Q21. What is in the GitHub repository, and what is not?

**Answer:**
- **In the repo:** code, configs, the split file, tests, docs, the notebook, evaluation results and figures, the deployed model (`deploy/model.pt`), and the text embeddings.
- **Not in the repo:**
  - the full MRI dataset (raw and cached);
  - the other experiments' checkpoints;
  - `.env` and `node_modules`;
  - the demo video (it is linked on Google Drive).
- **Demo cases:** five held-out test patients are included in `artifacts/samples/` (about 47 MB), with an attribution file, because the MSD licence (CC-BY-SA 4.0) allows redistribution with attribution.

So after a fresh clone, the app runs and the sample dropdown works immediately. Retraining needs the full dataset, downloaded with the documented scripts.

**Reasoning:** Shows you understand what is safe and sensible to put in version control.

**Concept:** *What to version.* Code and small artefacts, yes. Large data, generated files and environment-specific files, no (`.gitignore`).

**Project example:** `.gitignore` entries: `data_raw/`, `data_cache/`, `artifacts/checkpoints/E*/best.pt`, `.env`; `artifacts/samples/ATTRIBUTION.txt` for the committed demo cases.

**Likely follow-ups:**
- *Why is the model in the repo?* It is small (26.8 MB), and Docker needs it to work straight after cloning.
- *Are the tests runnable without data?* Yes. They use synthetic phantoms.

**Say it like this:** "The repo has all the code, configs, tests, results and the deployed model, so the app runs straight after cloning. Only five small demo cases from the test split are included, with attribution; the full dataset and the large training checkpoints aren't. You download the public dataset yourself if you want to retrain."

### Q22. What would you say is the most important lesson from this project?

**Answer:** Honest evaluation matters more than a headline number. The transformer looked better on raw averages, but the paired bootstrap showed the gain wasn't significant. The text-attention idea looked appealing but was measurably worse, and sensitivity tests proved the model ignored the text. Building controls (E5) and significance tests changed the conclusions.

**Reasoning:** A reflective question. Pick one lesson and back it with evidence.

**Concept:** *Statistical significance.* With 72 patients, a 0.009 difference can be noise. Confidence intervals quantify that.

**Project example:** `scripts/paired_stats.py`; `paired_bootstrap_test.md`; the E4 vs E5 control design.

**Likely follow-ups:**
- *What else would make the conclusions stronger?* Multiple seeds per experiment, and an external test set.
- *Did anything surprise you?* E5 (learned tokens) did well on ET, but it tied E3 overall.

**Say it like this:** "The biggest lesson was that evaluation design changes conclusions. Raw averages said the transformer and the text module were interesting, but a paired bootstrap and a proper control showed one gain wasn't significant and the other idea actually hurt. I'd rather report that than a flattering number."
