## 1.11 The whole project as a simple analogy

![Figure: the project in five boxes, for a non-technical listener](ARCHITECTURE_DIAGRAMS/d01_big_picture.mmd)

The diagram reads left to right. Four MRI scans of one patient go in. They are cleaned up (checked, brightness-normalised, trimmed to the brain). A trained neural network looks at every slice and colours each tiny cube of the brain as whole tumour, tumour core or enhancing tumour. The colour map then feeds two outputs: a measurements report (volumes, which slices the tumour covers, how big its largest cross-section is) and an interactive viewer (2D slices and a 3D model).

Now the analogy.

> **Analogy: the cartographer's office.** Imagine a mapping office that receives four aerial photos of the same region, each taken with a different camera: a normal camera, an infrared camera, one taken after spraying a dye that soaks into wet ground, and one that hides rivers. A flood has happened, and the office's job is to colour three nested zones on the map: everything affected (outer zone), the badly damaged area (middle zone), and the actively flooding area (inner zone).
>
> - The **front desk** (the web server) receives the photos, checks they are real photos of the same region taken from the same angle, and rejects anything else.
> - The **preparation room** (preprocessing) adjusts brightness so the photos are comparable and trims away the empty sea around the land.
> - The **expert cartographer** (the neural network) studied 339 previously mapped regions during training. She now looks at the new photos strip by strip, glancing at the strips just above and below for context, and colours each square metre.
> - The **quality rule** (hierarchy enforcement) makes sure the inner zone is never drawn outside the middle zone, and the middle never outside the outer.
> - The **surveyor** (the report) measures the coloured areas and writes down only facts: "outer zone covers 117.5 square kilometres", never opinions like "this flood was caused by...".
> - The **display room** (the web app) lets visitors flip through the map strips, see the expert's map next to a reference map, and rotate a 3D model.
>
> The cartographer is good but not perfect. She was trained only on maps from one country (one dataset), so she may struggle elsewhere, and she occasionally misses a small flooded patch. That is why the map is stamped "draft, not for official use".

Each element of the analogy maps to a real part of the code, which Part 2 walks through.

## 1.12 The 2-minute explanation (for anyone)

Read this out loud. It should take about two minutes.

> "Brain tumours called gliomas have three nested parts: the swelling around the tumour, the tumour core, and an actively growing rim. Doctors and researchers need to know exactly where each part is and how big it is — for example, to see if a tumour shrank after treatment.
>
> Normally an expert draws these outlines by hand on every slice of an MRI scan. A scan has 155 slices, so that is slow, and two experts never draw exactly the same outline.
>
> I built a system that does this automatically. You give it four MRI scans of the same patient — each MRI 'setting' highlights different tissue — and it outlines the three tumour regions in 3D in a few seconds. It then measures them and shows the result in a web app where you can scroll through the slices, compare against an expert's outline, and rotate a 3D model of the tumour.
>
> The core is a neural network I trained on 339 patients from a public research dataset. I tested it on 72 different patients it had never seen. Its outlines overlap the experts' outlines with a score of about 0.90 out of 1 for the whole tumour.
>
> I also tested an idea from current research — giving the model text descriptions of the tumour regions — and found that it did not help, which I reported honestly.
>
> It is a research prototype, not a medical device, but it is built like a real product: a tested backend, a web front end, and a one-command Docker deployment."

## 1.13 The 5-minute technical explanation (for an engineer)

This version assumes the listener knows what an API and a neural network are.

> **The task.** "It is 3D semantic segmentation of brain tumours from multimodal MRI. Input: four co-registered, skull-stripped volumes — T1, T1-contrast, T2 and FLAIR — each 240 by 240 by 155 voxels at 1 millimetre. Output: three overlapping binary masks — whole tumour, tumour core and enhancing tumour — which are the standard BraTS evaluation regions.
>
> **The data.** I used the Medical Segmentation Decathlon brain-tumour task: 484 labelled patients derived from BraTS 2016 and 2017, CC-BY-SA licensed. I verified the download against the S3 checksum, converted the MSD label convention to the BraTS convention with a per-case consistency check, and split by patient — 339 train, 73 validation, 72 test — so no patient's slices leak between splits.
>
> **Preprocessing.** Shared between training and serving: validate shapes and alignment, build a brain mask from non-zero voxels, z-score each modality inside the brain and clip to plus or minus five, then crop a 192 by 192 window around the brain. The crop offsets are stored so predictions are pasted back exactly into the original grid. I checked that the crop loses zero tumour voxels across all 484 cases.
>
> **The model.** It is 2.5D: for each axial slice the input is that slice plus its two neighbours, times four modalities, so twelve channels. The architecture is a hybrid: a Swin Transformer encoder I implemented from scratch — windowed self-attention, shifted windows, relative position bias, patch merging — plus a convolutional stem for full-resolution detail, and a U-Net style decoder with skip connections. Three sigmoid outputs, because the regions overlap. About 7 million parameters.
>
> **Training.** Dice plus focal loss to handle the extreme class imbalance — tumour is about 1% of the volume. AdamW, warmup plus cosine schedule, bf16 mixed precision, gradient accumulation, tumour-oversampled slices, flips and intensity augmentation, early stopping on per-patient validation Dice, and fully resumable checkpoints — because it trained on a 6 GB laptop GPU.
>
> **Evaluation.** Per patient, in 3D, in the original grid, with the BraTS conventions for empty masks and HD95. Five experiments: U-Net baseline, Swin with Dice-BCE, Swin with Dice-Focal, and two text-attention variants. Best test mean Dice is about 0.82; whole tumour 0.90. A paired bootstrap shows the Swin and loss gains are not statistically significant, and the text-attention variant is significantly worse.
>
> **Serving.** FastAPI loads the model once at startup. Uploads are streamed to disk with a size limit and header checks, inference runs in a thread pool behind a lock so one GPU job runs at a time, and results are stored as files under a random prediction ID. A React and TypeScript front end renders slices on a canvas and 3D meshes with Plotly. Docker Compose runs a CPU backend and an nginx front end that proxies the API. There are 48 pytest tests."

## 1.14 The 10-minute interview-ready explanation

This is the long form. It is structured as an interviewer would want it: problem, constraints, approach, results, engineering, honesty, future work. Practise it until you can deliver it naturally, not word for word. The headings are cues for you, not things to say.

### Opening: the problem and why it matters (about 1 minute)

> "The project is an end-to-end system for segmenting brain tumours from MRI. Gliomas, the most common primary malignant brain tumours, are tracked using three nested regions: whole tumour including edema, tumour core, and enhancing tumour. Measuring these by hand means outlining every slice of a 3D scan in several MRI sequences. It is slow and experts disagree at the boundaries. Automating it gives fast, consistent volumes — useful in research and as a first draft for experts.
>
> My goal was to build the whole pipeline properly, not just train a model: verified data, a leak-free split, a model I understood down to the attention masks, an honest evaluation, and a deployable application."

### Data and constraints (about 1.5 minutes)

> "The official BraTS datasets need registration and a data-use agreement, so I used the Medical Segmentation Decathlon brain-tumour task, which is an openly licensed redistribution of BraTS 2016 and 2017 data: 484 patients with expert labels. It is a 7.6 gigabyte archive; I verified it against the S3 multipart ETag rather than trusting the download.
>
> Two details mattered. First, MSD uses a different label numbering from BraTS, so I mapped it and asserted per case that the region voxel counts match the original labels. Second, I split by patient, not by slice. Adjacent slices of the same patient are nearly identical, so a slice-level split would leak test information into training and inflate the scores.
>
> The hardware constraint shaped everything: one laptop GPU with 6 gigabytes of memory and 16 gigabytes of RAM. That is why the model is 2.5D rather than fully 3D, why I cached preprocessed data in float16, and why training is resumable from every epoch."

### The model (about 2 minutes)

> "The input for each slice is twelve channels: three neighbouring slices times four modalities. That gives some through-plane context at 2D cost.
>
> I compared a conventional U-Net baseline — about 8 million parameters — with a hybrid model. The hybrid uses a Swin Transformer encoder, which I wrote from scratch: a 4 by 4 patch embedding, then four stages of Swin blocks. Each block runs self-attention inside 6 by 6 windows, and every second block shifts the windows by half a window so information flows between neighbouring windows; an attention mask stops tokens from attending across the wrap-around edge created by the shift. There is a learned relative position bias, and patch merging halves the resolution between stages. Because Transformers on 4 by 4 patches lose fine detail, I added a small convolutional stem whose full- and half-resolution features feed the decoder as skip connections. The decoder is U-Net style: upsample, concatenate the skip, refine with residual convolution blocks. The output is three sigmoid channels — not softmax — because the regions overlap.
>
> I deliberately reduced the Swin configuration — half the standard width and fewer blocks — to match the baseline's capacity and fit the GPU budget. I documented those reductions rather than hiding them.
>
> I also implemented a Text-Spatial Attention module: cross-attention from image features to token embeddings of text descriptions of the three regions, produced once by a frozen biomedical BERT model, with gated residuals that start near identity."

### Training and evaluation (about 2 minutes)

> "Tumour is roughly one percent of the voxels, and enhancing tumour much less, so the loss combines a batch-level soft Dice — which measures overlap and ignores the dominant background — with a focal loss, which down-weights easy background pixels. I also oversample slices containing tumour to 60 percent of each epoch.
>
> Training uses AdamW, warmup then cosine decay, bf16 mixed precision, gradient accumulation and clipping, and early stopping with patience 8 on per-patient 3D validation Dice. Checkpoints save the full optimiser, scheduler and random-number state atomically, so a crash or power loss resumes exactly.
>
> For evaluation, I paste predictions back into the original 240 by 240 by 155 grid and compute metrics per patient against the original label files, then average over patients. Threshold 0.5, fixed in advance; the only post-processing is enforcing that enhancing tumour sits inside the core and the core inside the whole tumour.
>
> I ran five experiments. On the 72 test patients, the Swin model with Dice-Focal loss scored mean Dice 0.822 — whole tumour 0.903, core 0.813, enhancing 0.750 — against 0.813 for the U-Net. I selected it for deployment using the full validation set, not the test set. Then I ran a paired bootstrap over patients. The Swin-versus-U-Net and Focal-versus-BCE improvements are consistent in direction but not statistically significant with 72 patients and one seed each, and I say so. The text-attention model was significantly worse than both the plain Swin model and the matched control with learned tokens. When I replaced its text with zeros, shuffled tokens or random vectors, fewer than half a percent of voxels changed. So the model had learned to ignore the text — which makes sense, because the text was identical for every patient and carried no case-specific information. A real test needs paired, patient-specific reports."

### Engineering and deployment (about 2 minutes)

> "The application has a FastAPI backend and a React and TypeScript front end.
>
> The backend loads the model once at startup and keeps running even if loading fails, reporting the problem through a health endpoint. Uploads are streamed to disk in chunks with a size limit, and I check the gzip magic bytes and the NIfTI header before parsing anything, so arbitrary files are rejected early. The heavy work — parsing and inference — runs in a thread pool so the server's event loop is never blocked, and a lock ensures one inference at a time on the GPU. Validation errors return 422, unreadable files 400, a missing model 503. Each prediction gets a random 128-bit ID, and results are written as files: a report, a downloadable NIfTI segmentation, and compact arrays the viewer reads slice by slice. Old results are pruned. IDs are validated against a strict pattern, which blocks path-traversal attempts.
>
> The front end draws slices on an HTML canvas. The label PNGs carry the raw label values, and the browser colours them, so toggling a region or changing opacity is instant with no new request. The 3D view uses marching-cubes meshes computed on the server, cached after the first request, and rendered with Plotly, which is loaded lazily because it is large.
>
> Docker Compose runs a CPU backend as a non-root user with a health check, and an nginx container that serves the built front end and proxies API calls. The model file is mounted read-only rather than baked into the image. There are 48 tests: preprocessing and label logic, the Swin internals such as the shift mask, losses against reference formulas, metrics against hand-computed values, and API tests including rejected uploads and malformed IDs."

### Closing: limitations and next steps (about 30 seconds)

> "The main limitations are the 2.5D design, single-seed experiments, training on one dataset only, and a single-process server. Next I would train a 3D model with pretraining, run several seeds, test on an external dataset, calibrate the probabilities, and — for scale — move inference to a job queue with GPU workers and object storage instead of local files."

> **Interview tip:** After this explanation, the interviewer will pick one thread and go deep. The most common threads are: the patient-level split (why), the shifted-window mask (how), the loss choice (why Dice + Focal), the significance testing (what it showed), and the text-attention result (why it failed). Parts 7, 8 and 11 prepare you for each.

## 1.15 Check yourself before moving on

You are ready for Part 2 when you can answer these without looking:

1. What are WT, TC and ET, and why are they nested?
2. Why does the model need four MRI modalities instead of one?
3. What is a voxel, and how does counting voxels give a volume in millilitres?
4. What is the difference between classification and segmentation?
5. What does a Dice score of 0.9 mean in words?
6. Who should and should not use this system?
7. Name three limitations of the project.
8. What did the text-attention experiment show?
