# Part 1 — Understanding the Project from Zero

This part answers one question before anything else: **what did you actually build, and why does it matter?** No code yet. By the end you should be able to explain the project to a non-technical friend, to an engineer, and to an interviewer.

## 1.1 What is this project, in one paragraph?

It is a computer system that looks at brain MRI scans of a patient with a brain tumour and automatically draws the outline of the tumour in 3D, split into three nested parts. It then measures those parts (for example, "the whole tumour is 117.5 millilitres") and shows the result in a web application where you can scroll through the scan slice by slice, rotate a 3D model of the tumour, and read a measurement report. Under the hood it is a deep-learning model you trained yourself, a Python web server that runs the model, and a browser front end that displays the result. It is a **research prototype**: it was trained and tested on public research data and must not be used to make decisions about real patients.

Before going further we need a vocabulary. Each term below will be used constantly.

## 1.2 The basic vocabulary

### What is an MRI scan?

**MRI** (magnetic resonance imaging) is a way of photographing the inside of the body using a strong magnet and radio waves instead of X-rays. The scanner does not produce one photo. It produces a **3D block of measurements** covering the whole head.

> **Analogy:** Think of a loaf of sliced bread. The whole loaf is the 3D scan. Each slice of bread is one 2D image. A radiologist looks at the loaf one slice at a time.

### Slice

A **slice** is one flat 2D image cut out of the 3D scan. In this project the scans are cut horizontally, like looking down at the top of someone's head. These horizontal slices are called **axial** slices. Each scan in our dataset has **155 axial slices**.

### Voxel

A photo is made of **pixels** (tiny coloured squares). A 3D scan is made of **voxels** — tiny cubes. Each voxel holds one number: how bright that small piece of tissue appeared. In our data each voxel is **1 mm × 1 mm × 1 mm**, and each scan is **240 × 240 × 155 voxels**, about 8.9 million voxels per scan.

Because each voxel is exactly 1 cubic millimetre, counting voxels gives a volume: 1000 voxels = 1000 mm³ = **1 millilitre (mL)**. The project uses this to report tumour volumes.

### Segmentation and mask

**Segmentation** means labelling every voxel with what it belongs to: "tumour" or "not tumour", or more finely "edema", "necrosis", and so on.

A **mask** is the result of segmentation for one category: a 3D block of the same size as the scan, where each voxel is 1 (belongs to the region) or 0 (does not). Colour the 1s yellow and lay the mask over the scan, and you see the tumour outlined.

> **Key idea:** Classification answers "is there a tumour in this scan?" with one answer. Segmentation answers "which exact voxels are tumour?" with 8.9 million answers. This project does segmentation.

### Neural network (high level)

A **neural network** is a mathematical function with millions of adjustable numbers called **parameters** (or weights). It takes an input (here, image slices) and produces an output (here, a tumour probability for every pixel). At first the parameters are random and the output is garbage. During **training**, you show it thousands of examples where the correct answer is known, measure how wrong it is, and nudge the parameters to make it a little less wrong. After enough examples it produces useful answers on scans it has never seen. Using a trained network on new data is called **inference**.

Your deployed network has about **7.0 million parameters**.

### Dice score (high level)

How do you measure whether a predicted outline matches the true one? The project's main measure is the **Dice score** (Dice coefficient). Picture two overlapping circles: the predicted tumour and the true tumour.

- If they overlap perfectly, Dice = 1.0.
- If they do not touch at all, Dice = 0.0.
- In between, Dice = 2 × (overlap) ÷ (size of prediction + size of truth).

A Dice of 0.90 means the prediction and the truth agree very well. Part 8 explains it mathematically.

### Ground truth

**Ground truth** is the "correct answer" a human expert drew by hand. The dataset comes with ground-truth segmentations for all 484 patients, which is what makes training and testing possible.

## 1.3 What problem does it solve?

### The medical problem: gliomas

A **glioma** is a tumour that grows from the supporting (glial) cells of the brain. Gliomas are the most common primary malignant brain tumours, meaning the most common cancers that start in the brain rather than spreading there from elsewhere.

A glioma is not a neat ball. It typically has layers:

- an **enhancing tumour (ET)** — actively growing tumour tissue with a leaky blood supply, which lights up when a contrast agent is injected;
- a **necrotic / non-enhancing core** — dead tissue or tumour tissue that does not light up, often in the middle;
- **edema** — swelling of the surrounding brain tissue caused by fluid, which can extend far beyond the tumour itself.

Doctors and researchers group these into three **nested regions**:

| Region | Plain meaning | Made of |
|---|---|---|
| **WT — whole tumour** | Everything abnormal, including the swelling | edema + necrotic/non-enhancing core + enhancing tumour |
| **TC — tumour core** | The tumour itself without the swelling (roughly what a surgeon would remove) | necrotic/non-enhancing core + enhancing tumour |
| **ET — enhancing tumour** | The actively growing rim that lights up with contrast | enhancing tumour only |

"Nested" means ET sits inside TC, and TC sits inside WT. That fact matters a lot later: the project enforces it in code.

![Figure: how dataset labels map to BraTS labels and the three nested regions](ARCHITECTURE_DIAGRAMS/d16_labels.mmd)

This diagram shows two things. On the left, the labels as stored in the dataset files (MSD convention: 1 = edema, 2 = non-enhancing tumour, 3 = enhancing tumour). In the middle, the same labels translated into the BraTS convention the project uses internally (2 = edema, 1 = necrotic/non-enhancing, 4 = enhancing). On the right, how those labels combine into the three regions: WT collects labels 1, 2 and 4; TC collects 1 and 4; ET is only 4. Part 2 shows where in the code this translation happens (`src/data/labels.py`).

### Why four MRI sequences?

An MRI scanner can be tuned to emphasise different tissue properties. Each tuning produces a different-looking image of the same head, called a **sequence** or **modality**. The dataset has four per patient, all aligned to the same 3D grid:

| Modality | What it emphasises | What it shows best for tumours |
|---|---|---|
| **T1** | Anatomy; fat bright, fluid dark | General brain structure; baseline for comparison with T1ce |
| **T1ce** (T1 with contrast enhancement, also called T1gd) | Same as T1 after injecting a gadolinium contrast agent | The **enhancing tumour**: leaky tumour vessels let contrast in, so ET appears bright; necrosis stays dark |
| **T2** | Fluid bright | Tumour and edema both bright |
| **FLAIR** (fluid-attenuated inversion recovery) | Like T2 but normal brain fluid (cerebrospinal fluid) is suppressed to dark | **Edema** and the whole tumour extent stand out clearly |

No single modality shows all three regions well. FLAIR is best for the whole tumour, T1ce is best for the enhancing part, and the comparison of T1 with T1ce shows what enhanced. That is why the model receives all four together and why the project is called **multimodal**.

> **Analogy:** It is like identifying a car at night. One photo with headlights on shows the lights, one with a flash shows the shape, one in infrared shows the warm engine. Together they tell you much more than any single photo.

### The practical problem: outlining by hand is slow and inconsistent

Doctors and researchers need these outlines for several reasons:

- **Measuring change over time.** Is the tumour shrinking after treatment? Comparing volumes between two scans months apart answers this better than eyeballing.
- **Treatment planning.** Radiotherapy and surgery planning need to know exactly where the tumour is.
- **Research.** Studies of tumour growth, response to drugs, or links between imaging and genetics need consistent measurements across hundreds of patients.

The traditional way to get an outline is for an expert to draw it by hand.

## 1.4 A practical real-world example

Imagine a patient, call her Patient A, who has a glioma. She is scanned in January and again in April after starting treatment. Her doctor wants to know whether the tumour has grown.

**Doing it by hand.** A trained annotator opens the January scan. Suppose the tumour appears on roughly 70 of the 155 axial slices (in the real test case BRATS_004, the predicted whole tumour spans slices 62 to 132, which is 71 slices). On each of those slices she must draw three outlines (WT, TC, ET), switching between FLAIR, T1ce and T2 to decide where each boundary lies. That is around 200 careful outlines for one scan, each requiring a judgement call at the boundary. It is slow, concentration-heavy expert work. Then she does the April scan too.

Two problems appear:

1. **Time.** Hours of expert time per patient do not scale to a clinic or a 500-patient study.
2. **Inconsistency.** Two experts drawing the same tumour disagree at the boundaries, especially for edema and for small enhancing regions. Even the same expert drawing twice will not match exactly. If January was outlined by one person and April by another, a 5% "growth" might just be a difference in drawing style.

**Doing it with this project.** The four MRI files are uploaded. The model outlines all three regions on every slice, in seconds on a GPU or tens of seconds on a CPU. The report states, for example, "Predicted whole tumor volume: 117.5 mL", the slice range, and the largest cross-section. The same model applied to both scans draws boundaries the same way each time, so differences between the scans reflect the images, not the annotator. A human still needs to check the result, because the model makes mistakes (Part 1.10 lists them).

> **Watch out:** This project is a research prototype trained only on public data. The example illustrates the *kind* of problem automated segmentation solves. Your system has not been validated for clinical use and must not be presented as a clinical tool.

## 1.5 Why does this problem exist at all?

Three reasons make this hard rather than trivial:

1. **The data is 3D and multi-channel.** A human sees one 2D slice at a time and must mentally integrate four modalities and 155 slices.
2. **Tumours vary enormously.** Size, shape, position, how much edema, whether an enhancing rim exists at all — every tumour is different. In our test set, 3 of 72 patients have no enhancing tumour at all.
3. **Boundaries are genuinely ambiguous.** Edema fades gradually into normal tissue. There is no sharp line, so even experts disagree.

Simple rules ("everything brighter than X on FLAIR is tumour") break down because intensities vary between scanners and patients, and because normal structures can be bright too. That is why learning from examples works better than hand-written rules.

## 1.6 How was this problem traditionally solved?

| Approach | How it works | Main limitation |
|---|---|---|
| **Manual outlining** | An expert draws each region on each slice in an image viewer | Slow; differs between experts; hard to scale |
| **Semi-automatic tools: thresholding** | Pick an intensity cut-off; everything brighter is "tumour" | MRI intensities have no fixed scale; normal tissue can pass the threshold; cannot separate the three sub-regions reliably |
| **Semi-automatic tools: region growing** | Click a seed point inside the tumour; the tool spreads to neighbouring voxels of similar brightness | Leaks into similar-looking healthy tissue; needs a human click and tuning per case |
| **Atlas-based methods** | Register (warp) the patient's brain to a reference "healthy" brain atlas; whatever does not match the atlas is abnormal | Tumours deform the brain, so the warping itself fails near the tumour; slow |
| **Classical machine learning** | Compute hand-designed features per voxel (intensity, texture, position) and train a classifier such as a random forest | Features are designed by hand and miss complex patterns; per-voxel classification ignores larger shapes |
| **Deep learning: CNNs and U-Net** | A convolutional neural network learns its own features directly from images; the U-Net shape (2015) became the standard for medical segmentation | Needs a lot of labelled data and a GPU; can fail silently on data unlike its training set |

A key event was the **BraTS challenge** (Brain Tumor Segmentation challenge), run every year since 2012. BraTS releases scans with expert ground-truth outlines and a standard way to score submissions, using exactly the WT/TC/ET regions and the Dice and HD95 metrics this project uses. Deep-learning models, especially U-Net variants, have dominated it for years. More recently **Transformer**-based models (originally from language processing) were adapted to images, including the **Swin Transformer**, and hybrid models such as Swin-UNETR combined Transformers with U-Net decoders.

Your project sits in this tradition: it uses the BraTS regions and metrics, a U-Net baseline, and a hybrid Swin-Transformer + U-Net model.

## 1.7 How does your project address those limitations?

| Limitation of older approaches | What your project does |
|---|---|
| Manual outlining is slow | Fully automatic: no clicks or seed points. Whole-volume inference takes about 1.7 s of model time on the laptop GPU (about 11 s end to end on CPU in Docker) |
| Manual outlining is inconsistent | The same model gives the same output for the same input every time (deterministic inference) |
| Thresholds break on varying intensities | Each modality is normalised per patient (z-score inside the brain) before the model sees it, then the model learns patterns rather than fixed cut-offs |
| Hand-designed features miss complex patterns | A neural network learns features from 339 training patients |
| One modality cannot show all regions | All four modalities are given to the model together |
| Single-slice methods ignore 3D context | 2.5D input: each prediction sees the slice above and below as well |
| Sub-regions can come out contradictory (ET outside WT) | The code enforces ET ⊆ TC ⊆ WT after prediction, so volumes and reports are always consistent |
| Results are hard to inspect | A web app shows overlays on every slice, ground truth side by side, a 3D model and a measurement report; the segmentation can be downloaded as a standard NIfTI file |

It also answers a research question honestly: does adding a **Text-Spatial Attention** module, which lets the image model look at text descriptions of the tumour regions, help? You tested it against a properly matched control and found it **did not help** — it made results significantly worse and the model learned to ignore the text. Part 2 and Part 7 return to this.

## 1.8 Who would use it?

| User | How they would use it | Appropriate? |
|---|---|---|
| **Medical-imaging researchers** | Get consistent first-draft segmentations and volumes for research cohorts, then correct them | Yes, as a research tool on BraTS-like data |
| **Students and educators** | Learn how a complete medical-AI pipeline works, from data to deployed app | Yes, this is a strong educational use |
| **Radiology-AI engineers** | Use it as a reference implementation of a segmentation service: preprocessing shared between training and serving, evaluation protocol, API design, Docker deployment | Yes |
| **Hiring managers / interviewers** | Evaluate your end-to-end engineering ability | Yes |
| **Clinicians treating patients** | Making diagnosis or treatment decisions | **No.** Not validated, not a medical device. The app and every report say so |

## 1.9 What makes it useful in the real world?

- **It is complete end to end.** Many student projects stop at a training notebook. This one goes from verified raw data, through a reproducible split, training with resumable checkpoints, evaluation in the original image grid, statistical comparison, model export, a REST API, a web viewer, and a Docker deployment. That end-to-end shape is what a real ML product needs.
- **Training and serving share the same preprocessing code** (`src/data/preprocess.py`). A very common real-world bug is a model that works in a notebook but fails in production because the production code prepares data slightly differently. This project avoids that by construction.
- **The evaluation is honest and standard.** Metrics are computed per patient, in 3D, in the original grid, on 72 patients never used for training or model selection, with the BraTS conventions. Differences between models are tested with a paired bootstrap rather than eyeballed.
- **The report is evidence-grounded.** Every sentence in it is a measurement computed from the masks. It never says "glioma", "grade", "diagnosis" or "prognosis"; a test enforces this.
- **The output is in a standard format.** The downloaded segmentation is a NIfTI file, readable by standard medical-imaging tools.

## 1.10 Main features and honest limitations

### Main features

[[IMPLEMENTED]] in the current code:

1. Segmentation of WT, TC and ET from T1, T1ce, T2 and FLAIR.
2. Two input formats: four separate 3D NIfTI files (BraTS style) or one 4D NIfTI file (MSD style).
3. Optional ground-truth upload, after which Dice, IoU, precision, recall, specificity and HD95 are computed for that case.
4. Input validation: file extension, upload size limit, gzip and NIfTI header checks, matching shapes and alignment between modalities, no NaN values, no blank volumes.
5. An evidence-grounded measurement report (JSON and Markdown).
6. A 2D viewer: any modality, three planes (axial, coronal, sagittal), overlay toggles per region, opacity, zoom and pan, ground truth vs prediction side by side, all four modalities side by side.
7. A 3D viewer showing surface meshes of each region, for prediction or ground truth.
8. Download of the segmentation as NIfTI.
9. A REST API with interactive documentation at `/docs`.
10. Docker Compose deployment (CPU).
11. Reproducible research pipeline: data verification, preprocessing, five experiments, evaluation, bootstrap statistics, figures, model export.
12. 48 automated tests.

### Honest limitations

You must be able to state these without being asked. Interviewers respect a candidate who knows the weaknesses of their own work.

- **Data.** Trained only on BraTS 2016/2017-derived MSD data. Performance on other scanners, hospitals, protocols or tumour types is unknown.
- **Input requirements.** Inputs must already be co-registered (all four modalities aligned on the same grid) and skull-stripped (skull removed). The project does not do these steps; raw hospital scans would need them first.
- **2.5D, not full 3D.** The model sees only one slice above and one below. A full 3D model could use more context.
- **Small model, short training, no pretraining.** The Swin encoder is a deliberately reduced version trained from scratch for at most 40 epochs on a laptop GPU.
- **One training run per experiment.** Small differences between experiments are within run-to-run noise. The bootstrap confirms most of them are not statistically significant.
- **Not comparable to the BraTS leaderboard.** Different data version, own split, own evaluation.
- **Uncalibrated probabilities.** The model's "0.98 probability" is a relative confidence, not a true probability of being correct.
- **Failure cases exist.** The worst test case, BRATS_380, is a small tumour the model largely misses (WT Dice 0.33).
- **Text-Spatial Attention was not shown to help.** The text was the same for every patient, so it carried no patient-specific information.
- **Engineering scope.** No authentication, no database, single worker process, one inference at a time. Fine for a prototype; not production-grade for many users (Part 7 discusses scaling).
- **Not a medical device.** Not clinically validated.

> **Interview tip:** If asked "What are the weaknesses of your project?", lead with the 2.5D design and single-seed experiments (technical), then the data domain (generalisation), then the engineering scope. Each comes with an improvement you can name: 3D models, multiple seeds, an external test set, a job queue.
