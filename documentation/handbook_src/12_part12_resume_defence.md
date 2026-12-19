# Part 12 — Resume Defence

Putting a project on your resume is a promise: "ask me anything about this, and I will answer from real understanding". Interviewers test that promise by picking one line of your resume and drilling into it until you either show depth or run out of answers. This part prepares you for that, using only facts that the repository can prove.

## 12.1 Three honest resume bullet variants

Every number below can be traced to a file in the repository. Choose the variant that fits your resume's space.

### Short (one line)

- Built a multimodal brain-tumour MRI segmentation system (Swin-Transformer U-Net written from scratch in PyTorch) reaching 0.82 mean Dice on 72 held-out patients, served through a FastAPI + React app with 2D/3D visualisation and Docker deployment.

### Medium (three bullets)

- Implemented a 2.5D Swin-Transformer encoder + U-Net decoder from scratch in PyTorch (shifted windows, relative position bias; 7.0 M parameters) to segment whole tumour, tumour core and enhancing tumour from four MRI modalities; trained on 339 patients of the public MSD/BraTS-derived dataset on a 6 GB laptop GPU.
- Ran a five-experiment ablation (U-Net baseline, Swin, Dice-Focal loss, text-guided cross-attention and a learned-token control) evaluated per patient in 3D with paired bootstrap tests; best model reached Dice 0.903 (WT) / 0.813 (TC) / 0.750 (ET) on 72 held-out patients and showed that fixed-text attention significantly hurt performance.
- Deployed the model behind a FastAPI service with layered input validation and an evidence-grounded report, plus a React/TypeScript viewer (slice overlays, 3D meshes) and Docker Compose; covered by 48 automated tests.

### Detailed (portfolio or project section)

- **Data pipeline:** verified a 7.6 GB public dataset download by checksum; mapped MSD labels to BraTS regions with per-case consistency checks; brain-masked z-score normalisation and lossless 192x192 cropping (0 tumour voxels lost across 484 cases); patient-level 339/73/72 split to prevent leakage.
- **Modelling:** wrote a Swin-Transformer encoder (window and shifted-window attention, patch merging, stochastic depth) and a hybrid U-Net decoder; Dice + Focal loss for class imbalance; bf16 mixed precision, gradient accumulation, warmup + cosine schedule, early stopping, fully resumable checkpoints.
- **Evaluation:** per-patient 3D metrics in the original grid (Dice, IoU, precision, recall, specificity, HD95) with the BraTS empty-mask convention; paired bootstrap (10,000 resamples) to separate real differences from noise; a text-sensitivity test showing the text-attention model ignored its text input.
- **Engineering:** FastAPI backend (streamed uploads with size limit, NIfTI header checks, affine/shape validation, path-traversal-safe ids), React + TypeScript + Tailwind viewer with canvas overlays and Plotly 3D meshes, Docker Compose with nginx reverse proxy; 48 pytest unit and integration tests; model published on Kaggle.

> **Watch out:** Do not round 0.822 up to "0.83" or call it "state of the art". Small, exact, honest numbers are more convincing than impressive vague ones.

## 12.2 Claim-by-claim defence

For each claim you might write, the table lists the evidence, the likely challenge, and the safe answer. Detailed answers follow below the table.

| Claim | Evidence in repo | Likely challenge |
|---|---|---|
| "Swin Transformer written from scratch" | `src/models/swin.py` (188 lines), tests 17-19 | "Why not use a library? Is it really Swin?" |
| "Hybrid Swin-UNet, 7.0 M params" | `docs/ARCHITECTURE.md`, `train_summary.json` (7,012,717) | "Why so small compared with Swin-T?" |
| "0.82 mean Dice on 72 held-out patients" | `artifacts/results/E3_swinunet_dicefocal/summary_test.json` | "How was the test set kept clean? Comparable to BraTS?" |
| "Ablation of 5 experiments" | `configs/e1..e5`, `comparison_test.md` | "Which change mattered? Are differences significant?" |
| "Paired bootstrap tests" | `scripts/paired_stats.py`, `paired_bootstrap_test.md` | "Why bootstrap? What is a CI?" |
| "Text-Spatial Attention" | `src/attention/text_spatial.py`, E4 results, `text_sensitivity_test.json` | "Did text help? Is this vision-language?" |
| "Dice-Focal loss for class imbalance" | `src/losses/dice_focal.py`, tests 26-28 | "Explain focal loss. Why not weighted BCE?" |
| "FastAPI backend with validation" | `backend/app/main.py`, `service.py`, test_api.py | "Why async? What if two users upload?" |
| "React/TypeScript viewer, 2D + 3D" | `frontend/src/components/*` | "How do overlays work? Where do meshes come from?" |
| "Docker deployment" | `docker-compose.yml`, both Dockerfiles | "Is it in production? GPU?" |
| "48 automated tests" | `tests/`, `python -m pytest -q tests` | "What do they test? Any E2E?" |
| "Trained on a laptop GPU" | `model_benchmark.json`, training logs | "How did you fit it in 6 GB?" |

### Claim: "Swin Transformer written from scratch"

- **Evidence:** `src/models/swin.py` implements `window_partition`, `WindowAttention` with a learned relative-position-bias table, `SwinBlock` with cyclic shift and an attention mask, `PatchMerging`, `PatchEmbed`, `DropPath` and `SwinEncoder`. Tests check window round trips, feature-map sizes per stage, that shifts are used where there is more than one window, and that the shift mask blocks attention between wrapped regions.
- **Challenge:** "Why not use `timm` or MONAI's SwinUNETR?"
- **Defensible answer:** "Three reasons. My input has 12 channels, so ImageNet-pretrained weights would not load directly anyway. I wanted a configuration small enough for a 6 GB GPU and comparable in size to my U-Net baseline. And writing it myself forced me to understand the details, which I verified with unit tests. In a production team I would use a maintained library and pretrained weights."
- **Do not say:** "It is identical to Swin-T." It is a reduced version: embed dim 48 instead of 96, depths 2-2-2-2 instead of 2-2-6-2, window 6 instead of 7, no pretraining.

### Claim: "0.82 mean Dice on 72 held-out patients"

- **Evidence:** `summary_test.json` for E3 gives mean Dice 0.8219 (WT 0.903, TC 0.813, ET 0.750). The split is in `configs/split.json`; disjointness is asserted when the split is loaded.
- **Challenge:** "How do you know you did not tune on the test set?"
- **Defensible answer:** "Model selection used validation data only: early stopping on 25 fixed validation patients, and the deployed model was chosen by Dice on the full 73-patient validation split, where E3 scored 0.826. The threshold of 0.5 was fixed in advance. The test set was evaluated once per final checkpoint."
- **Challenge 2:** "How does this compare to BraTS winners at around 0.9?"
- **Defensible answer:** "It is not comparable. I used my own split of the MSD Task01 dataset, which is derived from BraTS 2016-17, evaluated locally, not on the official BraTS server and data. Winners also use 3D models, large ensembles and much more compute. My goal was a sound, honest pipeline, not a leaderboard result."
- **Do not say:** "near state of the art", "clinical-grade", "92% accuracy". (Accuracy is meaningless here: predicting all background would be over 98% "accurate".)

### Claim: "Ablation study"

- **Evidence:** five configs that differ in one factor at a time: E1 U-Net vs E2 Swin (architecture); E2 vs E3 (loss); E3 vs E4 (adding text attention); E4 vs E5 (text tokens vs learned tokens).
- **Challenge:** "So which change actually helped?"
- **Defensible answer:** "Honestly: the improvements from Swin and from Dice-Focal are consistent in direction but not statistically significant on 72 patients with one seed — E3 minus E1 is +0.009 mean Dice with a 95% CI of [-0.002, +0.019]. The one clear, significant result is negative: fixed-text attention (E4) is worse than E3 by 0.015, CI [+0.005, +0.023] in E3's favour."
- **Do not say:** "Swin significantly outperforms U-Net."

### Claim: "Text-Spatial Attention"

- **Evidence:** the module in `src/attention/text_spatial.py`; E4 uses 98 frozen BiomedBERT token embeddings of three fixed region descriptions; E5 is the identical module with learned tokens.
- **Challenge:** "So your model reads radiology reports?"
- **Defensible answer:** "No. The dataset has no per-patient reports, so the text is the same three definitions for every scan. It is a controlled experiment asking whether class semantics as attention keys help. They did not: the text model was significantly worse, and a sensitivity test showed it ignored the text — replacing the tokens with zeros or random vectors changed fewer than 0.5% of predicted voxels. A real test needs paired reports, such as TextBraTS."
- **Do not say:** "multimodal vision-language model", "uses clinical text", "text improves segmentation".

### Claim: "Docker deployment"

- **Evidence:** `docker-compose.yml` with a CPU backend image (non-root user, health check, model mounted read-only) and an nginx frontend that proxies `/api/`. It was built and run end to end; CPU inference took about 11 s per volume.
- **Challenge:** "Where is it deployed? How many users?"
- **Defensible answer:** "It is containerised and runs locally with one command; it is not hosted publicly and has no users. It is a research prototype: no authentication, one worker, one prediction at a time. For real use I would add auth, a GPU worker pool behind a queue, and object storage."
- **Do not say:** "production system", "scales to many users".

### Claim: "48 automated tests"

- **Evidence:** `python -m pytest -q tests` -> 48 passed.
- **Challenge:** "What do they cover? Do you test the model's accuracy?"
- **Defensible answer:** "Unit tests cover label mapping, preprocessing round trips, Swin internals, loss correctness and stability, metrics and the report's safety; integration tests run the FastAPI app with a tiny random checkpoint and real NIfTI uploads, checking status codes for every validation path. Model accuracy is evaluated separately by the evaluation script on real patients, not by unit tests. There are no automated browser tests or CI yet."

## 12.3 Technologies they may ask about

Be ready to explain each in two sentences and say where it is used.

| Technology | Where | One-line purpose |
|---|---|---|
| PyTorch | `src/models`, `src/training` | Define, train and run the neural network |
| NumPy / SciPy | `src/data`, `src/evaluation` | Array maths, erosion, distance transforms, resampling |
| nibabel | `src/data/preprocess.py` | Read/write NIfTI medical images |
| scikit-image | `src/inference/visualize.py` | Marching cubes for 3D meshes |
| Hugging Face transformers | `scripts/make_text_embeddings.py` | Run frozen BiomedBERT once, offline (E4 only) |
| FastAPI + uvicorn | `backend/app` | HTTP API and ASGI server |
| python-multipart | backend | Parse file uploads |
| React + TypeScript | `frontend/src` | Interactive viewer with type safety |
| Vite | `frontend` | Dev server with `/api` proxy, production build |
| Tailwind CSS | `frontend/src/index.css` | Utility-class styling |
| Plotly | `Mesh3D.tsx` | Interactive 3D mesh rendering |
| nginx | `frontend/nginx.conf` | Serve static files, reverse-proxy `/api/` |
| Docker / Compose | Dockerfiles, compose file | Reproducible deployment |
| pytest + TestClient | `tests/` | Unit and integration tests |

## 12.4 Numbers you must be able to back up

Memorise these and know the file each comes from:

| Number | Meaning | Source |
|---|---|---|
| 484 / 339 / 73 / 72 | Patients total / train / val / test | `configs/split.json`, test 14 |
| 0.822 | E3 test mean Dice (WT 0.903, TC 0.813, ET 0.750) | `E3.../summary_test.json` |
| 0.826 | E3 full-validation mean Dice (why E3 was deployed) | `comparison_val.md` |
| 5.0 mm | E3 WT HD95 (U-Net 8.9 mm) | `comparison_test.md` |
| +0.009 [-0.002, +0.019] | E3 - E1, not significant | `paired_bootstrap_test.md` |
| +0.015 [+0.005, +0.023] | E3 - E4, significant | same |
| < 0.5% | Voxels changed when E4's text is replaced | `text_sensitivity_test.json` |
| 7.0 M / 8.1 M | Swin-UNet / U-Net parameters | `train_summary.json` |
| 1.12 GB | Swin-UNet peak training memory at batch 16 | `model_benchmark.json` |
| 40 epochs, 124 min | E3 training length and time | `train_log.jsonl`, README |
| 26.8 MB | Deployed model file | `model_card.json` |
| ~11 s | CPU inference per volume in Docker | manual Docker check (README) |
| 48 | Automated tests | pytest |
| 0 | Tumour voxels lost by cropping, all cases | `dataset_inventory.json` (produced by `prepare_data.py`) |

> **Key idea:** If you are unsure of a number in the interview, say the approximate value and where it comes from ("about 0.82, from the test summary file") rather than guessing a precise value.

## 12.5 Weaknesses to own before they are found

Interviewers respect candidates who name their project's weaknesses first and explain what they would do. Here is how to frame each one.

| Weakness | How to frame it |
|---|---|
| One seed per experiment | "Small differences are within run-to-run noise; that is why I used paired bootstrap and why I call most gains non-significant. Next step: 3-5 seeds." |
| Only 72 test patients | "Enough to detect large effects, not 0.01 differences. The bootstrap CIs make this explicit." |
| 2.5D, not 3D | "A deliberate trade-off for a 6 GB GPU; it limits through-plane context to plus or minus one slice. A 3D model would be the next step on bigger hardware." |
| MSD data, not official BraTS 2020+ | "MSD is openly licensed and downloadable without registration; results are not leaderboard-comparable." |
| TSA did not help | "A negative result, measured properly with a matched control and a sensitivity test. The experiment was limited by the lack of per-patient text." |
| No pretraining, reduced Swin | "Because of 12-channel input and the compute budget; pretraining would likely help." |
| No authentication, single worker, files on disk | "Appropriate for a local research demo; production needs auth, a queue and object storage." |
| Uncalibrated probabilities | "The report says so explicitly; temperature scaling on validation data would fix it." |
| No automated E2E tests or CI | "Integration tests cover the API; I would add a Playwright E2E test and CI." |
| Requires preprocessed (skull-stripped, co-registered) input | "Stated in the UI and README; raw clinical DICOM would need a registration and skull-stripping pipeline first." |

## 12.6 Areas where you need deep understanding

If the interviewer is technical, they will go deep in one of these areas. You should be able to explain each one at a whiteboard:

1. **The data path:** MSD 4D file -> modality order -> label mapping -> brain mask -> z-score -> crop with offsets -> 2.5D stacking -> model -> sigmoid -> uncrop -> threshold -> hierarchy enforcement.
2. **Swin attention:** what a window is, why windows are shifted, why a mask is needed after a cyclic shift, what relative position bias is, why stage 4 has no shift.
3. **Why sigmoid and not softmax:** WT, TC and ET overlap, so each voxel can belong to several regions at once.
4. **Loss functions:** soft Dice, why "batch Dice", focal loss and the role of gamma.
5. **Evaluation:** per-patient 3D Dice in the original grid, macro averaging, the empty-mask convention, HD95, why mean ET HD95 is inflated.
6. **Statistics:** what a paired bootstrap is and how to read a confidence interval.
7. **The API:** async upload, thread pool, lock, how errors become status codes, where results are stored.
8. **The frontend:** how label PNGs are colourised on a canvas, why the Vite proxy makes canvas pixel access work, how 3D meshes are produced.

## 12.7 Interview simulation

The interviewer starts friendly and becomes progressively harder. After important turns there is a short **coaching note** explaining what makes the answer strong.

**Turn 1. Interviewer:** "Tell me about this brain tumour project on your resume."

**You:** "It is an end-to-end research prototype for segmenting brain tumours on MRI. You give it four co-registered MRI scans of a patient — T1, contrast-enhanced T1, T2 and FLAIR — and it outlines three nested tumour regions: whole tumour, tumour core and enhancing tumour. I built the data pipeline on a public dataset of 484 patients, trained five model variants including a Swin-Transformer U-Net I wrote from scratch, evaluated them on 72 held-out patients, and wrapped the best one in a FastAPI service with a React viewer that shows slice overlays, a 3D view and a measurement report. The best model gets 0.82 mean Dice on the held-out patients."

> **Coaching note:** Structure: what it does, input/output, what you built, one honest number. Under a minute.

**Turn 2. Interviewer:** "Why is this a useful problem?"

**You:** "Radiologists and researchers track these regions to measure tumour size and change over time. Outlining them by hand in 3D takes a long time and differs between readers. Automatic segmentation gives fast, repeatable volumes. My project is a research prototype, not a clinical tool, but the same pipeline structure is what a clinical tool would need."

**Turn 3. Interviewer:** "What exactly is Dice?"

**You:** "Dice measures overlap between the predicted mask and the true mask: twice the overlapping volume divided by the sum of both volumes. It is 1 for a perfect match and 0 for no overlap. I use it instead of accuracy because the tumour is only about 1% of the brain volume, so a model that predicts nothing would still have 99% accuracy but a Dice of 0."

> **Coaching note:** Explaining *why* accuracy is wrong shows understanding, not memorisation.

**Turn 4. Interviewer:** "Why three regions and not one tumour mask?"

**You:** "That is the BraTS convention. The regions are nested: enhancing tumour is inside the tumour core, which is inside the whole tumour (core plus surrounding edema). They matter for different reasons — enhancing tumour is what typically enhances with contrast, the core is what is usually removed surgically. Because they overlap, my model has three sigmoid outputs, one per region, instead of a softmax over exclusive classes."

**Turn 5. Interviewer:** "What does '2.5D' mean in your model?"

**You:** "The model is 2D: it predicts one axial slice at a time. But as input it gets the slice plus one neighbour above and below, for all four modalities — 3 slices times 4 modalities, 12 channels. So it has a bit of 3D context at the cost of a 2D model. I chose it because a full 3D model would not train well on a 6 GB laptop GPU in my time budget."

**Turn 6. Interviewer:** "Walk me through what happens when someone uploads a scan."

**You:** "The browser sends the four files as a multipart POST to `/predict`. FastAPI streams each file to a temporary folder with a 200 MB limit, checks the extension and the NIfTI header bytes, then loads the volumes in a thread pool and checks that shapes and affines match, values are finite and the brain mask is large enough. Preprocessing z-scores each modality inside the brain and crops 192 by 192 around it, recording the offsets. The model runs on batches of 16 slices; the probabilities are pasted back into the original 240 by 240 by 155 grid, thresholded at 0.5, and I enforce the nesting of the regions. Then deterministic code computes metrics if a label was supplied, builds the report, writes everything to a folder named by a random id, and returns JSON. The browser then fetches slice PNGs, the report and meshes by that id."

> **Coaching note:** This is the single most important answer. Practise it until it flows. Mention validation and the offsets — they show engineering care.

**Turn 7. Interviewer:** "Why did you write your own Swin instead of using a library?"

**You:** "My input has 12 channels and I trained from scratch, so pretrained weights were not directly usable; I needed a smaller configuration — embedding 48, depths 2-2-2-2, window 6 — to match the U-Net's size and my GPU; and I wanted to understand the mechanics. I verified it with unit tests on window partitioning, stage shapes and the shift mask. In a team setting I would use a maintained library."

**Turn 8. Interviewer:** "Explain shifted windows."

**You:** "Swin computes self-attention only inside fixed 6 by 6 windows, which keeps cost linear in image size instead of quadratic. But then information never crosses window borders. So every second block shifts the feature map by half a window — 3 pixels — before partitioning, so the new windows straddle the old borders. The shift is cyclic, which means pixels from the opposite edge wrap into the corner windows; an attention mask with large negative values stops those wrapped pixels from attending to unrelated ones. On the last stage the map is 6 by 6, a single window, so shifting would do nothing and I disable it."

> **Coaching note:** If you can explain the mask, you have shown you really understand Swin.

**Turn 9. Interviewer:** "Your Swin model beats the U-Net by less than one Dice point. Is that real?"

**You:** "Not conclusively. I ran a paired bootstrap over the 72 test patients: E3 minus the U-Net is +0.009 mean Dice with a 95% confidence interval from -0.002 to +0.019. The interval includes zero, so I cannot claim it is better. What I can say is that its whole-tumour boundary error, HD95, is lower — 5.0 versus 8.9 mm — and the direction is consistent. With one seed per model, run-to-run variation is a real factor."

**Turn 10. Interviewer:** "Explain the bootstrap in simple terms."

**You:** "I have the Dice of both models on the same 72 patients. I resample 72 patients with replacement 10,000 times, and each time compute the mean difference between the two models on that resample. The middle 95% of those 10,000 differences is the confidence interval. Pairing matters: I keep each patient's two scores together, because some patients are hard for every model, and pairing removes that shared difficulty from the comparison."

**Turn 11. Interviewer:** "Tell me about the text attention. Sounds like a vision-language model."

**You:** "It is a cross-attention module where image features attend to text token embeddings. But I want to be precise: the dataset has no per-patient reports, so the text is three fixed definitions of the regions, encoded once by a frozen BiomedBERT. It is the same for every patient. I built it to test whether class semantics help as attention keys, with a matched control that has learned tokens instead of text. The answer was no: the text version was significantly worse than both the control and the plain model, and when I replaced the text with zeros or random vectors, fewer than 0.5% of predicted voxels changed — the model had learned to ignore the text."

> **Coaching note:** Saying "it did not work, and here is how I proved it" is a strength. It shows scientific honesty and good experimental design (the matched control).

**Turn 12. Interviewer:** "If text is ignored, why is E4 worse at all?"

**You:** "Most likely optimisation, not information. The extra module adds about 1.9 million parameters and gated residual paths at the two deepest scales. With a fixed epoch budget and early stopping, E4 stopped after 20 epochs, while E3 ran all 40. So E4 probably converged to a worse point. That is a hypothesis — with one seed I cannot separate it from noise in the training process."

**Turn 13. Interviewer:** "Why Dice plus focal loss?"

**You:** "Class imbalance. Tumour is about 1% of voxels and enhancing tumour much less. Dice is a ratio of overlap, so it does not care how much background there is. Focal loss is cross-entropy multiplied by one minus the probability of the correct class, squared, so easy background pixels that the model already gets right contribute almost nothing and gradients focus on hard pixels at the boundary. I compute Dice over the whole batch rather than per slice, because many slices have no enhancing tumour and per-slice Dice would be zero divided by zero."

**Turn 14. Interviewer:** "Your API endpoint is async but you run the model in a thread pool. Why?"

**You:** "Async lets the single event loop handle other requests while waiting for I/O, like receiving upload chunks. But model inference is CPU or GPU heavy and blocking; if I ran it directly in the async function, the whole server would freeze for the duration. `run_in_threadpool` moves it to a worker thread so the event loop stays responsive — slice PNGs for other users still get served."

**Turn 15. Interviewer:** "So two users can run predictions in parallel?"

**You:** "Uploads and validation, yes. The model call itself, no: it is inside a threading lock, so predictions run one at a time on the GPU. That keeps memory predictable on a small GPU. Each prediction writes to its own folder named by a random UUID, so results never collide. The downside is throughput: requests queue behind the lock, and there is only one worker process."

**Turn 16. Interviewer:** "How would you scale this to a hospital network with thousands of scans a day?"

**You:** "Split it into an API tier and GPU worker tier. The API would accept uploads into object storage and put a job on a queue, returning a job id immediately. GPU workers pull jobs, run inference — batched, maybe exported to ONNX or TensorRT — and write results back to object storage, with metadata in a database. The frontend polls or subscribes for status. Add authentication, audit logs and de-identification because it is medical data. Thousands of scans a day is not much compute — at about 2 seconds of GPU time per scan, one GPU handles tens of thousands — the hard parts are reliability, security and integration with hospital systems such as PACS and DICOM."

> **Coaching note:** Ground your scaling answer in a measured number (about 2 s of GPU time per scan) — it shows you think quantitatively.

**Turn 17. Interviewer:** "What is the weakest engineering decision in the project?"

**You:** "Probably the broad `except Exception` in the predict endpoint, which maps any unexpected error to 400 'could not read NIfTI input'. If the disk is full, the user is told their file is bad, which is wrong and hides a server problem. I would narrow it, map storage errors to 5xx and log them. On the ML side, the weakest decision is running each experiment with a single seed, which limits what I can conclude."

> **Coaching note:** Choose a real, specific weakness and give the fix. Never answer "I don't think there are any."

**Turn 18. Interviewer:** "How do you know there is no data leakage?"

**You:** "The split is at patient level, never slice level: all slices of a patient go to one split. The split is generated once with a fixed seed from sorted case ids and saved to `split.json`, and every load asserts the three sets are disjoint; there is a unit test for it. Preprocessing statistics are per scan, not computed over the dataset, so normalisation cannot leak test information either. The bundled demo cases are taken from the test split, so the demo shows unseen patients."

**Turn 19. Interviewer:** "The model outputs probabilities. Can a doctor trust a 0.98?"

**You:** "No. The model was never calibrated, so 0.98 means 'relatively confident', not '98% chance of being right'. The report says this explicitly. To make probabilities meaningful I would fit temperature scaling on the validation set and check a reliability diagram, and I would still require human review."

**Turn 20. Interviewer:** "What happens if someone uploads a scan that is not skull-stripped?"

**You:** "It passes validation — the shapes and affines are fine — but my brain mask is 'all non-zero voxels', so it would include the skull and everything around it. Normalisation statistics and the crop would be wrong, and the predictions unreliable. The system has no check for this today; the UI and README state that inputs must be skull-stripped and co-registered. I would add a quality check, for example on the fraction of non-zero voxels, or run a skull-stripping step first."

**Turn 21. Interviewer:** "Your ET HD95 mean is 25 mm but WT is 5 mm. Why so bad?"

**You:** "It is mostly a convention effect. When exactly one of prediction and ground truth is empty, BraTS assigns the volume diagonal, 373 mm. Three test patients have no enhancing tumour in the ground truth, and a few small misses on either side produce these 373 mm values, which dominate the mean. The median ET HD95 is about 2.4 mm. I report the mean anyway to follow the convention honestly, and mention the median."

> **Coaching note:** Knowing *why* a metric looks bad is much stronger than hiding it.

**Turn 22. Interviewer:** "If you had one more month, what would you do?"

**You:** "Three things in order. First, run three to five seeds per experiment so I can make real claims about Swin versus U-Net and the loss. Second, train a 3D or larger-context model with pretraining, and add flip test-time augmentation, which is already half-implemented in the predictor. Third, get access to official BraTS 2020 with the TextBraTS paired reports, so the text-attention idea can be tested with per-patient text, which is the version that could actually help. On the engineering side, add CI, an end-to-end test and a job queue."

**Turn 23. Interviewer (final challenge):** "Honestly — what did *you* learn that a tutorial would not teach?"

**You:** "That most of the work is making results trustworthy, not making the model bigger. A silent label-mapping bug, a crop that drops tumour voxels, or evaluating on the cropped data instead of the original grid would all produce plausible-looking numbers. I learned to add checks for each of those, to compare against a matched control, and to use statistics before claiming an improvement. And on the systems side, that memory behaviour on Windows — worker processes and memory-mapped files — can matter as much as GPU speed."

## 12.8 Final checklist before the interview

- I can give the 1-minute summary (Turn 1) and the upload walkthrough (Turn 6) without notes.
- I know the five experiments and what each one changes.
- I can state test Dice for E3 and say which comparisons are significant.
- I can explain Swin windows, shifts and the mask.
- I can explain Dice, focal loss, HD95 and the bootstrap in plain words.
- I can describe the API's concurrency (async, thread pool, lock) and its limits.
- I can name three weaknesses and how to fix each.
- I will not claim: state of the art, clinical use, BraTS-leaderboard comparability, significant Swin superiority, vision-language learning, production scale, 3D modelling, or users.
