# Part 13 — Final Mastery Test

This is the last part of the handbook. Everything before it taught the project. This part checks whether you have actually learned it.

The test has four sections:

| Section | What it tests | Questions |
|---|---|---|
| A | Mixed technical knowledge, including short calculations | 50 |
| B | Architecture and trade-off reasoning | 20 |
| C | Debugging realistic failures | 15 |
| D | Difficult interviewer questions | 15 |

The answers are in a separate **Answer Key**, which comes after the questions. Do not look at it until you have written your own answers.

## How to take the test

1. **Use paper or a blank document.** Write your answer to every question before you check anything. Writing forces you to finish your thought; reading an answer and nodding along does not.
2. **Do not open the code during Sections A and B.** In an interview you will not have the code in front of you either. For Section C (debugging) you may keep a list of the repository's folders next to you, because a real engineer debugging a problem would know where to look.
3. **Time yourself.** A reasonable target:
   - Section A: 75 minutes (about 1.5 minutes per question).
   - Section B: 45 minutes.
   - Section C: 45 minutes.
   - Section D: 40 minutes. Answer these **out loud**, as if speaking to an interviewer, and record yourself if you can.
4. **For calculation questions, show the working.** The method matters more than the final number.
5. **Answer in your own words.** If you find yourself reciting a sentence from the handbook without being able to explain it, mark that question as "not mastered" even if the words were right.

## How to score yourself

Mark every question with one of three scores:

| Score | Meaning |
|---|---|
| 2 | Correct, complete, and you could explain *why* if asked a follow-up |
| 1 | Partly correct, or correct but you could not explain why |
| 0 | Wrong, missing, or guessed |

Maximum score: 100 questions × 2 = **200 points**.

| Total | What it means | What to do next |
|---|---|---|
| 170–200 | Interview-ready on this project | Revise only the questions you scored below 2; practise Section D aloud once more |
| 130–169 | Solid understanding with gaps | Re-read the handbook parts linked to your 0 and 1 answers, then retake those questions after two days |
| 90–129 | You know the outline but not the mechanics | Re-study Parts 2, 5, 7 and 9 (workflow, architecture, decisions, code walkthrough), then retake the whole test |
| below 90 | Not ready yet | Go back to Part 1 and work forward; the test will mean more on a second attempt |

Two extra rules make the score honest:

- **Any wrong number is a 0.** If you say the test mean Dice is 0.85, or that there are 400 patients, an interviewer will stop trusting the rest of your answer. The project's real numbers are fixed and you must know them exactly.
- **Any invented feature is a 0.** If you say the project has a database, a login system, or a language model that writes the report, that answer scores 0, because none of those exist.

After scoring, write down the three topics where you lost the most points. Those are the topics to revise first.

---

## Section A: 50 Mixed Technical Questions

**A1.** In one sentence, what does this project take as input and what does it produce as output?

**A2.** Name the four MRI modalities the model uses, and say in one phrase what each one is particularly good at showing.

**A3.** What are WT, TC and ET? Write which BraTS labels belong to each region.

**A4.** The dataset files use the MSD label convention. Write the mapping from MSD labels {0, 1, 2, 3} to BraTS labels, and name the function that performs it.

**A5.** Why does the model use three **sigmoid** outputs instead of one **softmax** over four classes?

**A6.** How many labelled patients are in the dataset, and how are they split into training, validation and test sets? What random seed is used?

**A7.** Why is the split done by **patient** and not by **slice**? Which function guarantees that no patient appears in two splits?

**A8.** Describe the brain mask used during preprocessing. How is it computed, and why does that method work for this dataset?

**A9.** Describe the intensity normalisation step exactly: which voxels are used, what formula, what clipping, and what happens to the background.

**A10.** The original grid is 240 × 240 in-plane. The model sees 192 × 192. Calculate the percentage reduction in the number of in-plane pixels, and explain how the crop position is chosen.

**A11.** After the model predicts on the cropped slices, how does the code put the prediction back into the original 240 × 240 × 155 grid? Name the function and the stored values it needs.

**A12.** What does "2.5D input" mean in this project? How many input channels does the model receive, and how is that number calculated from the config?

**A13.** At the first and last axial slice of a volume there is no neighbour on one side. What does `context_stack` do in that case?

**A14.** Calculation: a 12 × 192 × 192 input goes into the Swin patch embedding with patch size 4 and embedding dimension 48. What is the shape of the resulting token map?

**A15.** Calculation: a token map of shape (B, 48, 48, 48) in (batch, height, width, channels) order goes through one `PatchMerging` layer. What is the output shape, and what operations happen inside?

**A16.** Calculation: with window size 6, how many attention windows are there at each of the four Swin stages, and how many tokens are in each window?

**A17.** Why does stage 4 of the encoder use **no shifted windows**? Which line of logic decides that?

**A18.** What problem does the cyclic shift create, and how does the attention mask solve it?

**A19.** What is the **relative position bias** in window attention, and how many rows does its table have for window size 6?

**A20.** The Swin-UNet has two convolutional "stem" layers (`stem0`, `stem1`) that the plain Swin encoder does not have. What do they provide to the decoder, and why are they needed?

**A21.** Describe what one `UpBlock` in the decoder does, step by step.

**A22.** What is **stochastic depth** (DropPath), how is its rate set across the 8 Swin blocks, and is it active during inference?

**A23.** State the parameter counts of the U-Net baseline, the Swin-UNet, and the Swin-UNet with text TSA. Which model is the smallest?

**A24.** Write the soft Dice loss formula used in `soft_dice_loss`. Over which tensor dimensions are the sums taken, and why is this called "batch Dice"?

**A25.** What does the smoothing constant `s = 1` in the Dice loss protect against?

**A26.** Write the focal loss formula. What does γ = 2 do, and why is the loss computed from `binary_cross_entropy_with_logits` instead of from `log(sigmoid(z))` directly?

**A27.** Which experiments use Dice + BCE and which use Dice + Focal?

**A28.** Calculation: batch size is 16 and gradient accumulation is 2. What is the effective batch size? With 6000 slices per epoch, how many optimizer steps per epoch does the scheduler assume, and how many steps over 40 epochs?

**A29.** Calculation: with `samples_per_epoch = 6000` and `tumor_fraction = 0.6`, how many slices containing tumour are drawn each epoch? Why oversample tumour slices at all?

**A30.** Describe the learning-rate schedule: optimiser, base learning rate, weight decay, warmup length, and the shape of the curve after warmup.

**A31.** What does `torch.autocast(..., dtype=torch.bfloat16)` do during training, and why bf16 rather than fp16?

**A32.** What is the early-stopping rule? On what data is the stopping metric computed, and how many patients are used?

**A33.** What exactly is saved in `last.pt` that is not saved in `best.pt`, and why does `last.pt` need the extra information?

**A34.** Why does `_save` write to `last.pt.tmp` first and then call `replace`?

**A35.** Calculation: for one region, TP = 80, FP = 20, FN = 20. Compute Dice, IoU, precision and recall. Then state the general formula that converts Dice into IoU.

**A36.** Under the BraTS convention used in `region_metrics`, what Dice and HD95 does a patient get when (a) both the ground truth and the prediction are empty, and (b) exactly one of them is empty? Where does the number 373.13 come from?

**A37.** What is HD95, in plain words? How are the "surfaces" computed in `hd95`, and why is the 95th percentile used rather than the maximum?

**A38.** What is the difference between **macro** and **micro** Dice in `aggregate`? Which one is the headline number?

**A39.** Why is specificity close to 1 (for example 0.999) for every model, and why does that make it a weak metric here?

**A40.** State the test-set mean Dice of all five experiments, and the WT, TC and ET Dice of the deployed model.

**A41.** What threshold turns probabilities into masks, and was it tuned? What is the only post-processing step, and which two functions implement it?

**A42.** Calculation: a predicted whole-tumour mask has 117,480 voxels at 1 × 1 × 1 mm spacing. What volume does the report show, in mL? Show the conversion.

**A43.** Name four things the evidence-grounded report contains, and four things it deliberately never contains. Which test checks the second list?

**A44.** In the backend, why are `load_separate_modalities` and `service.run` called through `run_in_threadpool` inside `async` endpoints?

**A45.** List the checks `_save_upload` performs on each uploaded file, in order, and the HTTP status code returned when each fails.

**A46.** What does `valid_id` check, and which security problem does it prevent?

**A47.** What does `InferenceService._prune` do, and which setting controls it? What is the default?

**A48.** How does the browser receive the predicted segmentation for a single 2D slice, and how does `colorize` in `SliceViewer.tsx` turn it into coloured overlays?

**A49.** In Docker Compose, which container serves the web page, how does a request to `/api/health` reach the backend, and which host folders are mounted into the backend container (and with what permission)?

**A50.** How many automated tests does the project have? Name one test from each of the four test files and say what it protects against. Why can the tests run without downloading the dataset?

---

## Section B: 20 Architecture and Trade-off Questions

**B1.** Why did the project use a **2.5D** model (3 slices in, 1 slice out) instead of a full 3D model or a pure 2D model? Give one advantage and one cost of the choice.

**B2.** Why is the encoder a **hybrid** of a Swin Transformer and convolutional stem layers instead of a pure CNN or a pure Transformer?

**B3.** The Swin encoder is a reduced version of Swin-T (embedding 48 instead of 96, depths 2-2-2-2 instead of 2-2-6-2, window 6 instead of 7, no ImageNet pretraining). Justify each of these reductions.

**B4.** Why was the Swin encoder implemented **from scratch** instead of imported from a library such as `timm` or MONAI? What does that choice cost?

**B5.** The project keeps preprocessing in one module (`src/data/preprocess.py`) that is used by both training and the API. What failure does that design prevent?

**B6.** Why is the deployed model **E3** and not **E5**, even though E5 has a slightly higher test mean Dice (0.823 vs 0.822)?

**B7.** Experiment E5 exists only as a "control" for E4. Explain what a control experiment is and what E4 vs E5 tells you that E4 vs E3 cannot.

**B8.** The swin-vs-U-Net difference is "not statistically significant". Why use a **paired** bootstrap over patients rather than comparing two means, and what would make the comparison more conclusive?

**B9.** Why does the backend store results as **files in a folder per prediction** instead of in a database? When would a database become the better choice?

**B10.** Why does `InferenceService` hold a `threading.Lock` around `predict`, and what does that mean for throughput when several users submit at the same time?

**B11.** Why is the uvicorn server run with **one worker** in the Dockerfile? What would change if you used four workers?

**B12.** Why are slice images rendered **on the server** as PNG files instead of sending the whole 3D volume to the browser once?

**B13.** Why does the label PNG store the raw label numbers (0, 1, 2, 4) as grey levels, leaving colouring to the browser, instead of drawing coloured overlays on the server?

**B14.** The 3D mesh is computed lazily on the first request and cached to `mesh_pred.json`. Compare this with computing it inside `service.run` during prediction.

**B15.** Why is the backend Docker image **CPU-only**, and why is `model.pt` mounted as a read-only volume instead of being copied into the image?

**B16.** The project uses a fixed threshold of 0.5 and does not use test-time augmentation, connected-component filtering or ensembling. Why not, given that those tricks usually raise Dice?

**B17.** What design choices make the **report** trustworthy (non-hallucinating), and what is the trade-off compared with a report written by a language model?

**B18.** Training uses a `ThreadedBatchLoader` with GPU augmentation instead of a standard multi-process `DataLoader`. What problem on Windows did this solve, and what is the trade-off?

**B19.** The dataset reader uses `seek` + `read` instead of `np.memmap`. Explain the difference and why it mattered for long training runs.

**B20.** If this system had to serve thousands of hospitals instead of one demo user, list the five most important architectural changes, in order of priority, and justify the order.

---

## Section C: 15 Debugging Scenarios

For each scenario, write: (1) your first hypothesis, (2) what you would check and where, (3) the fix.

**C1.** You start the backend and open `http://localhost:8000/health`. It returns `{"status": "degraded", "model_loaded": false, "model_error": "FileNotFoundError: ..."}`. The server did not crash. What is wrong and how do you fix it?

**C2.** The React app shows a red dot and the message "Cannot reach the backend at /api. Is the FastAPI server running?" The backend terminal shows no errors.

**C3.** A user uploads four NIfTI files and gets `422 Invalid input: t2: affine differs from other modalities (not co-registered)`. The images look fine in a viewer.

**C4.** On one test patient, ET Dice is exactly 0 and ET HD95 is 373.13 mm, while WT and TC look good on screen. Is the model broken?

**C5.** On a new Windows laptop, running `.venv\Scripts\activate` in PowerShell prints an error about running scripts being disabled on this system.

**C6.** `uvicorn backend.app.main:app --port 8000` fails with an error saying the address or port is already in use.

**C7.** You try to train with `batch_size: 32` on the 6 GB laptop GPU and get `torch.OutOfMemoryError: CUDA out of memory`. How do you keep the same effective batch size and still train?

**C8.** You cloned the repository from GitHub, deleted the `artifacts/samples/` folder to save space, started the backend and frontend, and the "Held-out test case (bundled)" dropdown does not appear at all.

**C9.** In a custom notebook, you run the model on a patient and overlay the prediction on the original 240 × 240 image. The tumour outline is in the right shape but shifted by about 24 pixels.

**C10.** You write your own quick evaluation script and find patients where the predicted TC volume is larger than the predicted WT volume. The API never shows this. Why?

**C11.** During a long training run on Windows, the training process disappears without a Python traceback after several epochs. The machine has 16 GB of RAM and other applications open.

**C12.** With `docker compose up`, the frontend page loads at `localhost:8080`, but every API call returns `502 Bad Gateway` for the first minute, or permanently.

**C13.** The first time a user opens the "3D tumor" tab it takes many seconds; reopening it is fast. Is this a bug? Explain what is happening.

**C14.** A user uploads a large FLAIR file and gets `413 ... exceeds 200 MB upload limit`. Another deployment of the same code rejects a 6 MB file with 413. Explain both.

**C15.** A user uploads an MSD-style label file as ground truth with the convention left at the default "BraTS". Sometimes they get a `422` error; for another patient the request succeeds but TC Dice is unexpectedly very low while WT Dice is high. Explain both outcomes.

---

## Section D: 15 Difficult Interviewer Questions

Answer these out loud, in under two minutes each.

**D1.** "Your mean Dice is 0.82. The BraTS leaderboards show numbers around 0.9. Why should I be impressed?"

**D2.** "You claim the Swin Transformer is better than the U-Net, but your own statistics say the difference is not significant. So did the Transformer help or not?"

**D3.** "Your Text-Spatial Attention made results worse. Why is it still in the project, and why is it on your resume?"

**D4.** "What is the weakest engineering decision in this project?"

**D5.** "How do you know there is no data leakage between training and test?"

**D6.** "Why didn't you just use nnU-Net or MONAI's Swin-UNETR?"

**D7.** "Which parts of this project are actually AI, and which are ordinary code?"

**D8.** "What happens when the model is wrong? Who catches it?"

**D9.** "You trained each model once with one seed. Isn't every comparison you make just noise?"

**D10.** "Walk me through what happens, in order, from clicking Run to seeing the coloured overlay."

**D11.** "How would you redesign this to serve one million users?"

**D12.** "If you had one more month, what would you do first, and why that before anything else?"

**D13.** "Is this clinically useful? Could a hospital use it tomorrow?"

**D14.** "What happens if two users submit at the same time? What if the same prediction request is sent twice?"

**D15.** "Your validation metric during training and your reported test metric are computed differently. Isn't that inconsistent?"

---

When you have answered everything, continue to the **Answer Key**.
