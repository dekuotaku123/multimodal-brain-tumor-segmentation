## Level 6: Challenging Interviewer Questions

These questions are meant to put you under pressure. Here is the pattern for every answer:

1. Agree with the part that is true.
2. Give the evidence.
3. State the limit.
4. Say what you would do about it.

Never defend a claim the data does not support.

### Q136. Why did you choose this architecture?

**Answer:** I compared rather than chose upfront:
- a U-Net CNN baseline;
- a Swin-UNet, with windowed attention for longer-range context;
- text-conditioned variants of the Swin-UNet.

I deployed E3, the Swin-UNet with Dice+Focal. It had the best full-validation mean Dice (0.826), and on test it was best or tied-best (0.822 vs 0.823 for E5). The 2.5D design itself was a hardware decision: it fits on a 6 GB laptop GPU and still gives the model some 3D context.

**Reasoning:** Present the choice as evidence-driven, and name the hardware constraint.

**Concept:** *Choosing by validation:* pick the model on validation data; the test set only confirms the choice.

**Project example:** Full-validation mean Dice: E1 0.807, E2 0.818, E3 0.826, E4 0.808, E5 0.816.

**Likely follow-ups:**
- *Was the Swin better because of attention?* Not proven. See Q137.
- *Why 2.5D?* Memory, and the ability to use slice-level sampling.

**Say it like this:** "I didn't pick it upfront. I built a CNN baseline, a Swin-UNet and text-conditioned variants, and deployed whichever won on validation, which was the Swin-UNet with Dice plus focal loss. 2.5D was the hardware choice: it fits a 6 GB GPU but still sees neighbouring slices."

### Q137. Is the Swin-UNet really better than the U-Net?

**Answer:** Only partly. On test:
- E3 vs E1 mean Dice: +0.009, CI [−0.002, +0.019]. **Not significant.**
- E3 vs E2 (the same Swin with Dice+BCE): +0.007, also not significant overall, but significant on TC.
- WT HD95: 5.0 mm for E3 vs 8.9 mm for E1.

So the evidence suggests better boundary behaviour. It doesn't show that the Swin backbone is better in mean Dice. Also, E3 differs from E1 in both backbone and loss, so the two effects are confounded.

**Reasoning:** Separate what the data shows from what you'd like it to show.

**Concept:** *Confounding:* when two things change at once, you can't attribute the effect to either one.

**Project example:** E1 → E2 changes only the backbone: mean Dice +0.002. E2 → E3 changes only the loss: +0.007 (TC significant).

**Likely follow-ups:**
- *So what drove the gain?* Mostly the focal loss, especially for TC.
- *How would you settle it?* Train a U-Net with Dice+Focal, with several seeds each.

**Say it like this:** "Not convincingly in Dice. E3 beats the U-Net by under one point and the confidence interval crosses zero. Comparing the experiments one change at a time, the loss change did more than the backbone change. Where E3 is clearly better is boundary distance, with a WT HD95 of 5 mm versus 9."

### Q138. Why didn't you just use nnU-Net?

**Answer:** nnU-Net is the strongest standard baseline, and I'd expect it to beat my models in Dice. My aim was to understand and implement each piece myself: the Swin blocks, the losses, the metrics, the data pipeline and the serving stack. I also wanted to test a specific idea, text conditioning, on a 6 GB laptop GPU. A default 3D nnU-Net would need far more GPU memory and training time than I had.

**Reasoning:** Concede that it would be stronger, explain the different goal, and offer to compare.

**Concept:** *A baseline vs a contribution:* a strong baseline tells you how good "good" is.

**Project example:** All five of my models trained in 25–124 minutes on an RTX 4050 with a peak of about 1.2 GB of memory.

**Likely follow-ups:**
- *Would you add it?* Yes, as a reference row in the results table. [[PROPOSED]]
- *Do you know what nnU-Net automates?* Preprocessing, patch size, network depth, augmentation and ensembling, all configured from the dataset's properties.

**Say it like this:** "nnU-Net would very likely score higher, and it's the first baseline I'd add. My goal was to build and understand every component myself and test text conditioning within a laptop GPU's limits. I'd present it as a learning project with honest comparisons, not a state-of-the-art claim."

### Q139. Why include the text-conditioned model if it failed?

**Answer:** Because reporting negative results honestly is part of the result:
- E4 (BiomedBERT text) scored significantly *worse* than E3 (−0.015, CI excludes 0).
- The ablation shows it ignores the text: under 0.5% of voxels changed when the text was destroyed.
- E5 (learned tokens) matches E3, so the extra parameters didn't help either.

That rules out an attractive idea under these conditions, and it shows I test my own hypotheses.

**Reasoning:** A well-tested negative result is evidence of rigour.

**Concept:** *Ablation:* remove or replace one component and measure the change.

**Project example:** `text_sensitivity_test.json`; E3−E4 is +0.015 [+0.005, +0.023]; E5−E4 is +0.015, significant.

**Likely follow-ups:**
- *Why did it fail?* The text is the same fixed prompt for every patient, so it carries no information specific to the patient. The model learns to ignore it.
- *What would make text useful?* Text that varies per case, such as radiology reports. [[PROPOSED]]

**Say it like this:** "Because it's a real finding. The text model was significantly worse, and when I replaced the text with zeros or noise the predictions barely changed. It had learned to ignore the text. That makes sense: the prompt is identical for every patient, so it carries no information. I'd rather show that than hide it."

### Q140. 72 test patients is small. Can you trust your numbers?

**Answer:** For large differences, yes. For small ones, no. That is why I report bootstrap CIs:
- E3−E4 (+0.015) and E2−E4 (+0.007) exclude zero;
- E3−E1 (+0.009) doesn't.

I treat the CIs as the result, not the point estimates. The bootstrap covers only patient sampling, not training-seed noise, so the true uncertainty is larger.

**Reasoning:** Accept the limitation and show how it was handled.

**Concept:** The *standard error* of a mean shrinks like 1/√n. With 72 patients and per-patient Dice SDs of about 0.08 (WT) to 0.25 (ET), differences of about 1 point are near the noise floor.

**Project example:** E3 vs E5 is a tie (0.822 vs 0.823), and I say so instead of picking a winner.

**Likely follow-ups:**
- *Why not use more test data?* The split 339/73/72 balances training data against evaluation. Cross-validation would use all the data. [[PROPOSED]]
- *Is validation also used?* Yes. The same ranking appears on 73 validation patients.

**Say it like this:** "It's small. That's why every comparison has a paired bootstrap interval, and I only call a difference real if the interval excludes zero. Several of my differences don't, and I say so. Seed variance isn't included, so I'm conservative."

### Q141. Did you tune anything on the test set?

**Answer:** No. Choices were made on validation:
- the best epoch was chosen on the 25-case validation monitor;
- the deployed model was chosen on full-validation mean Dice, where E3 had the highest score (0.826).

The test set was evaluated with fixed settings: threshold 0.5, no post-processing, no TTA. Each experiment's design was decided before testing, although I did run five experiments in total, and looking at results between experiments is a mild form of selection.

**Reasoning:** Answer directly, then name the subtle risk yourself.

**Concept:** *Test-set leakage:* any decision informed by test results makes the test score optimistic.

**Project example:**
- The `evaluate.py` protocol records "threshold 0.5, no TTA, original grid".
- Validation and test numbers are reported side by side.

**Likely follow-ups:**
- *Was the 0.5 threshold tuned?* No, it's the default.
- *Why does the validation ranking matter?* E3 also leads on validation, so the choice doesn't depend on the test data.

**Say it like this:** "No. Epochs and the deployed model were chosen on validation, and the test set was run once with fixed settings and no post-processing. The honest caveat is that I ran five experiments in sequence, which is mild selection. That's why I report validation and test together."

### Q142. Why not 3D?

**Answer:** Memory and time on a 6 GB laptop GPU. 2.5D gives:
- three-slice context;
- large effective batches (16 × 2 accumulation);
- training in under two hours.

The cost is weaker consistency between slices, especially along the slice axis. I'd expect a 3D model to do somewhat better on TC and ET. I haven't measured that, so I don't claim it either way.

**Reasoning:** A real constraint, an honest cost, no invented numbers.

**Concept:** *2.5D* feeds neighbouring slices as channels, so it's a 2D network with some 3D context.

**Project example:** Peak training memory about 1.1–1.2 GB; inference about 430–445 slices per second.

**Likely follow-ups:**
- *Is the 2.5D context actually helping?* Not ablated against pure 2D. [[PROPOSED]]
- *How would you go 3D?* Patch-based training with sliding-window inference (Q111).

**Say it like this:** "Hardware. 2.5D let me train several models on a laptop GPU with a decent batch size. The trade-off is weaker consistency along the slice axis, and a 3D model would probably do a bit better on the inner regions, but I haven't measured that, so I won't claim it."

### Q143. Is this production ready?

**Answer:** It's deployable but not production ready.

What it has:
- Docker with a non-root user and a health check;
- validated uploads;
- 48 tests;
- a single-node design that works for one or a few users.

What it lacks:
- authentication;
- horizontal scaling;
- monitoring;
- external validation;
- regulatory approval.

It's a research and education tool, and labelled as one.

**Reasoning:** Separate "it runs reliably" from "it is safe to rely on".

**Concept:** *Production readiness* covers reliability, security, observability, scalability and, here, clinical validity.

**Project example:** "Research and education only" in the README and the report; the known `predict_sample` gap that can return 500.

**Likely follow-ups:**
- *What's the first thing you'd add?* Authentication, plus external validation.
- *Could it serve a lab internally?* Yes, behind a VPN and with these limits made clear.

**Say it like this:** "It's deployable, with Docker, health checks, upload validation and tests, but it's not production ready. There's no auth, no monitoring and no horizontal scaling, and clinically it's unvalidated outside one dataset. I'd call it a solid research tool."

### Q144. What did you write yourself, and what comes from libraries?

**Answer:**
- **Written in the project:**
  - the Swin-UNet: window attention, shift masks, patch merging, decoder;
  - the U-Net;
  - the TSA module;
  - the losses;
  - all metrics, including HD95 built on SciPy primitives;
  - preprocessing and label conversion;
  - the seek-read dataset and threaded loader;
  - GPU augmentation;
  - the trainer with exact resume;
  - the evaluation and bootstrap scripts;
  - the FastAPI service and the React viewer.
- **Libraries:**
  - PyTorch: tensors, autograd, SDPA, AdamW;
  - nibabel: NIfTI I/O;
  - SciPy: distance transforms, erosion, zoom;
  - scikit-image: marching cubes;
  - Hugging Face `transformers`: BiomedBERT, offline only;
  - FastAPI and Uvicorn;
  - React, Vite and Plotly.

**Reasoning:** Precise attribution. Don't claim library work as your own.

**Concept:** *Build vs reuse:* reimplement where you need understanding or control; reuse well-tested primitives.

**Project example:**
- `src/models/swin_unet.py` defines `WindowAttention`, `_shift_mask` and `PatchMerging`.
- `metrics.py` calls `scipy.ndimage.distance_transform_edt`.

**Likely follow-ups:**
- *Why reimplement Swin instead of using timm?* To control 12-channel input, the window size for 192 inputs, and to understand it fully.
- *Is BiomedBERT used at runtime?* No. The tokens were computed once and stored in the checkpoint.

**Say it like this:** "The models, losses, metrics, data pipeline, trainer, evaluation scripts and the web service are the project's own code. PyTorch, nibabel, SciPy for distance transforms, scikit-image for marching cubes, FastAPI and React are the libraries underneath. BiomedBERT was only used offline to create the text tokens."

### Q145. What are the weaknesses of this project?

**Answer:**
1. A single dataset, with no external validation.
2. One seed per experiment, so small differences are unresolved.
3. 2.5D rather than 3D.
4. No calibration or uncertainty.
5. Text conditioning didn't work.
6. No auth or scaling.
7. A known unhandled `ValidationError` in `predict_sample`.
8. Laterality in the report is image-geometry only.

**Reasoning:** Listing your own weaknesses first shows judgement.

**Concept:** *Threats to validity:* internal (bugs, leakage), external (generalisation) and statistical (power).

**Project example:** These are documented in the README and the handbook's limitations section, not hidden.

**Likely follow-ups:**
- *Which is most serious?* External validity. I don't know how it performs at a new hospital.
- *Which is easiest to fix?* The `predict_sample` error handling, a one-line `except`.

**Say it like this:** "The biggest is that everything is one public dataset, so I don't know how it generalises to a new hospital. Then single seeds, 2.5D, no uncertainty and no auth. I've documented all of them, and I'd fix external validation and seeds first."

### Q146. Your ET Dice is 0.75. Isn't that bad?

**Answer:** It's the hardest region and typically the lowest in BraTS-style results. ET is small and thin, and a few false-positive voxels on patients with no ET cost a whole 1.0 of Dice for that patient. The median ET Dice is about 0.83, versus a mean of 0.75: a few failures drag the mean down. E5 reaches 0.773. I don't claim parity with state-of-the-art, which is higher.

**Reasoning:** Give context and the median, without excuses.

**Concept:** *Skewed metric distributions:* the mean is sensitive to failures; the median shows the typical case.

**Project example:**
- Three test patients have no ET.
- The BraTS empty-mask rules (Q95) explain the outliers.
- E3's median ET HD95 is about 2.2 mm.

**Likely follow-ups:**
- *How to improve it?* Post-processing on ET volume, an ensemble, 3D context. [[PROPOSED]]
- *Is micro Dice higher?* Yes. Pooling voxels across patients reduces the effect of small-volume failures.

**Say it like this:** "ET is the hardest region, small and thin, and the mean is pulled down by a few patients, including ones with no ET where a single false positive scores zero. The median is about 0.83. It's below state-of-the-art and I say so, but the failure pattern points to clear fixes like ET post-processing."

### Q147. How do you know the model isn't just memorising?

**Answer:**
- The split is by patient, not by slice, so no slice from a test patient was ever seen in training.
- Test and validation scores are close: E3 0.822 vs 0.826.
- Early stopping monitored validation, so training stopped once validation Dice stopped improving.

**Reasoning:** Patient-level splitting is the key point for slice-based models.

**Concept:** *Data leakage via correlated samples:* neighbouring slices from one patient are nearly identical, so a split by slice would inflate the scores.

**Project example:** `splits.json` lists patient IDs per split. `SliceDataset` only samples slices from its own split's patients.

**Likely follow-ups:**
- *Could MSD have duplicate patients?* Not checked against outside sources. Within the dataset, IDs are unique.
- *What would memorisation look like?* High training Dice with low validation Dice, and early stopping triggering early.

**Say it like this:** "The split is by patient, so no slice of a test patient was ever in training, which is the trap with slice-based models. Validation and test scores agree closely, and best epochs were chosen on validation, so there's no sign of memorisation."

### Q148. Isn't the bootstrap invalid because you compare many pairs?

**Answer:** Each bootstrap CI is valid for its own comparison. With about 40 comparisons and no correction, though, a couple of "significant" results could be false positives. The main claims rest on results that are large relative to their CIs, such as E3 > E4. Borderline results like E2−E4 (+0.007) should be read cautiously. Holm or Bonferroni correction would make this explicit. [[PROPOSED]]

**Reasoning:** Accept the critique and say which conclusions survive it.

**Concept:** *Multiple comparisons:* run many tests at a 5% level and some will be significant by chance.

**Project example:** `paired_bootstrap_test.md` covers all pairs × 4 metrics (3 regions + mean).

**Likely follow-ups:**
- *Which conclusions survive correction?* E3/E5 > E4 most likely. Borderline region-level effects may not.
- *Is the bootstrap appropriate at n = 72?* It's reasonable. Percentile intervals are slightly narrow at small n.

**Say it like this:** "Fair point. I didn't correct for multiple comparisons, so I lean only on results that clear zero comfortably, like the text model being worse. Borderline ones I'd treat as suggestive, and adding Holm correction is easy."

### Q149. Why should I believe your HD95 numbers? You wrote the metric yourself.

**Answer:** The implementation follows the standard definition (medpy-style): symmetric surface distances, pooled, 95th percentile, in mm using the spacing. It's tested on known geometry: a cube shifted by 3 voxels gives about 3 mm, and doubling the spacing doubles it. Empty cases follow the BraTS convention (373.13 mm). I haven't cross-checked against medpy on real cases. That would be a quick addition. [[PROPOSED]]

**Reasoning:** Point to the tests and admit the missing cross-check.

**Concept:** *Verification against known answers:* synthetic inputs with analytically known outputs.

**Project example:** `test_hd95_shift` and `test_empty_handling` in the test suite.

**Likely follow-ups:**
- *Do conventions differ between libraries?* Yes: pooled vs per-direction, and surface definitions. That's why I documented mine.
- *Why mean vs median?* Means are inflated by the 373 mm empty-case penalties; I report both.

**Say it like this:** "It follows the standard definition and is unit-tested on shapes where the answer is known, including spacing. What I haven't done is cross-check it against medpy on real cases, and I'd add that before publishing."

### Q150. What happens if traffic increases 100×?

**Answer:** The current server would queue up. There is one worker, the lock serialises GPU inference, and each case takes about 1.7 s on GPU, so throughput is roughly 35 cases per minute at best. Requests would time out, and the 50-result disk pruning would delete results while people were still viewing them.

Fixes [[PROPOSED]]: a job queue, several GPU workers, shared result storage, a stateless API, and autoscaling on queue depth.

**Reasoning:** Do the throughput arithmetic, list what breaks, then the design.

**Concept:** *Capacity planning:* throughput = workers ÷ service time.

**Project example:** `threading.Lock`, `MAX_RESULTS = 50`, `uvicorn --workers 1`, nginx timeouts of 600 s.

**Likely follow-ups:**
- *Cheapest first step?* A queue with asynchronous status, so requests don't hold connections open.
- *Is CPU deployment viable at scale?* At about 11 s per case, you'd need many more cores.

**Say it like this:** "It would back up. One worker, one GPU lock, about 1.7 seconds per case, so a few dozen cases a minute, and pruning at 50 results would delete results people are still viewing. I'd move to a queue with GPU workers, shared storage and autoscaling."

### Q151. Your model was trained on preprocessed MSD. Isn't the demo misleading?

**Answer:** It would be if presented as clinical. It isn't:
- the demo uses MSD-format inputs: co-registered, skull-stripped, 1 mm;
- the UI, README and report all state that it's for research and education;
- the side statement in the report is explicitly "image geometry, not anatomy".

Raw hospital scans would need the preprocessing described in Q122.

**Reasoning:** Accept the point, and show that the limits are stated where users see them.

**Concept:** *Intended use:* the conditions under which a tool's performance claims hold.

**Project example:** The BRATS_004 demo case: Dice 0.944/0.860/0.832, WT 117.5 mL, with ground truth available for comparison.

**Likely follow-ups:**
- *What if a user uploads a raw scan?* Validation may pass, but the results would be unreliable. A warning or input-distribution check would help. [[PROPOSED]]
- *Is the demo case from test?* BRATS_004 is used as a sample. Its Dice is shown for illustration, not as a metric.

**Say it like this:** "It would be misleading if I implied it works on raw hospital scans, but every surface says research and education only, and the inputs must be MSD-style preprocessed volumes. The demo shows the pipeline working on its intended input, not a clinical claim."

### Q152. Why is your WT Dice ~0.90 when papers report ~0.92+?

**Answer:** Different setups:
- I use 2.5D rather than 3D;
- small models (about 7–9 M parameters);
- short training (15–40 epochs);
- no ensembling or post-processing;
- one seed;
- a 72-patient test split rather than an official leaderboard set.

The numbers aren't directly comparable, and I don't claim parity.

**Reasoning:** Explain the gap with concrete differences.

**Concept:** *Comparability:* scores are only comparable with the same data, split and protocol.

**Project example:** E3 WT 0.903; training time 124 min for E3 on one laptop GPU.

**Likely follow-ups:**
- *What would close the gap?* 3D, longer training, ensembles, post-processing.
- *Is the split standard?* No. MSD has no official labelled test set, so I made a seeded split.

**Say it like this:** "The setups differ: I trained small 2.5D models for under two hours each with one seed, no ensemble and no post-processing, on my own 72-patient split. I wouldn't compare directly with leaderboard numbers, and I don't claim to match them."

### Q153. Isn't 25 validation patients for checkpoint selection too few?

**Answer:** It's a speed trade-off. The 25-case monitor is cheap per epoch, and it showed the same ranking as the full 73-case validation. Selecting the maximum over epochs on a small set is optimistic (E3: monitor 0.871 vs 0.826 full validation). That's why the reported numbers come from the full validation and test sets, not the monitor.

**Reasoning:** Accept the bias and explain why the reported numbers avoid it.

**Concept:** *Winner's curse / selection bias:* the maximum of noisy estimates overestimates the true value.

**Project example:** `validate_cases` uses `val_cases: 25`; the final numbers come from `evaluate.py`.

**Likely follow-ups:**
- *Why not all 73?* Validation time per epoch, across 40 epochs.
- *Did it pick a bad epoch?* Possibly a slightly suboptimal one. The full-validation numbers are the check: E3 still ranks first there.

**Say it like this:** "It's a speed compromise. The small monitor is biased upward, which you can see: 0.87 on the monitor versus 0.83 on the full validation set. That's exactly why I never report the monitor number; the reported results come from full validation and test runs."

### Q154. You used focal loss; isn't that for detection?

**Answer:** It was introduced for detection, but it applies to any per-pixel classification with class imbalance. Tumour, and ET especially, is a small fraction of voxels. Focal loss down-weights the many easy background pixels. Combined with Dice, the result was the only significant region-level gain over Dice+BCE (TC, E3 vs E2).

**Reasoning:** Explain the general principle and the evidence.

**Concept:** *Class imbalance:* the rare class contributes little to the average loss unless it is reweighted.

**Project example:** γ = 2, no alpha (`alpha: None`); E2 → E3 TC 0.797 → 0.813, significant.

**Likely follow-ups:**
- *Why not just weighted BCE?* Focal weights adaptively by difficulty, not by a fixed class weight.
- *Did you tune γ?* No, I used the standard 2.

**Say it like this:** "It came from detection, but it's really a fix for imbalance, which segmentation has plenty of. Swapping BCE for focal, with everything else fixed, gave the only significant per-region gain: TC improved by about 1.6 points."

### Q155. How do you know your preprocessing doesn't lose tumour?

**Answer:** `prepare_data.py` counted the tumour voxels outside the crop for all 484 cases: zero. It also asserted that every converted region's voxel count matches the original labels. A round-trip test checks that `uncrop` exactly restores the label map. And all evaluation runs on the original grid, so any loss would show up as lower Dice.

**Reasoning:** Measured, asserted and tested: three independent checks.

**Concept:** *Invariant checking at transformation boundaries.*

**Project example:** `cases_with_crop_loss` in the inventory; `test_preprocess_and_uncrop`.

**Likely follow-ups:**
- *What about resampling?* MSD is already 1 mm, so resampling never ran on this data.
- *Slices outside the brain?* They are not predicted and set to 0. They contain no tumour.

**Say it like this:** "I counted it. Across all 484 patients, zero tumour voxels fall outside the crop. Label conversion is asserted per case, a test round-trips the crop exactly, and evaluation runs on the original grid, so any loss would show up as lower Dice."

### Q156. Your text model ignores text. Doesn't that mean your TSA module is buggy?

**Answer:** I checked that possibility. Unit tests confirm:
- attention rows sum to 1;
- masked tokens get zero weight;
- the fused and explicit paths agree;
- gradients flow, since the gates start at 0.1, not 0.

The gates are logged and they change during training. So the module works. The issue is the information content: the same three prompts are given to every patient, so the text tells the model nothing it can use.

**Reasoning:** Rule out a bug with tests, then give the real cause.

**Concept:** *Mutual information:* an input that is constant across samples carries no information about the target.

**Project example:** `test_tsa_attention_properties`, `tsa_gates` in `train_log.jsonl`. E5 with learned tokens behaves the same as E3.

**Likely follow-ups:**
- *Then why did E4 do worse?* Probably optimisation or capacity effects from the frozen BERT tokens. It's significantly worse, but small.
- *What experiment would separate the explanations?* Text that varies per case. [[PROPOSED]]

**Say it like this:** "I ruled that out. Tests verify the attention maths and masking, and the gates move during training. The deeper reason is that the prompt is identical for every patient, so it can't carry patient-specific information; ignoring it is the correct behaviour."

### Q157. Why should we trust anything you say about the code? Walk me through a bug you found.

**Answer:** The clearest one was memory use. With `np.memmap` on Windows, long training runs grew in RAM by about 10 GB until the process was killed. I traced it to mapped pages counting toward the working set and replaced memmap with seek+read through a parsed `.npy` header. A test checks that the new reader gives identical output to a full load. Atomic checkpointing and exact RNG resume came out of the same incident: runs were killed and had to resume cleanly.

**Reasoning:** A real bug, with its diagnosis, fix and test.

**Concept:** *Root cause analysis:* reproduce, isolate, fix, then add a test so it can't come back.

**Project example:** `_read_slices`, `test_seek_read_matches_full_load`, `_save` with `.tmp` + `replace`.

**Likely follow-ups:**
- *How did you diagnose it?* Watched process memory over epochs. It grew steadily even though the data size was fixed.
- *Any open bugs?* Yes: `predict_sample` can return 500 on a `ValidationError`.

**Say it like this:** "Training kept getting killed. Memory grew about 10 GB over a run. I traced it to memory-mapped arrays on Windows counting against the process, replaced them with plain seek-and-read using the .npy header, and added a test that the output is identical. That incident is also why checkpoints are atomic and resumes restore every RNG."

### Q158. Isn't a 2.5D model with flips enough? Why bother with Transformers at all?

**Answer:** Possibly, yes. The U-Net (E1) was within the noise of E3 on mean Dice. The Transformer encoder gave better boundary distances (WT HD95 5.0 vs 8.9 mm with the focal loss), but that is confounded with the loss. For a production choice with these results, a U-Net with Dice+Focal would be a strong and simpler candidate. I'd test that directly.

**Reasoning:** Agree where the data agrees.

**Concept:** *Occam's razor in model selection:* prefer the simpler model when performance is equivalent.

**Project example:** E1 mean 0.813 vs E3 0.822, CI crossing zero. U-Net 8.1 M vs Swin 7.0 M parameters.

**Likely follow-ups:**
- *So why deploy the Swin?* It was best on validation and HD95, and its size and speed are similar.
- *Next experiment?* A U-Net with Dice+Focal, with seeds.

**Say it like this:** "Maybe not. My U-Net is within noise of the Swin on mean Dice. The Swin's clearer advantage is boundary distance, and that's mixed up with the loss change. If I had to defend simplicity, a U-Net with focal loss would be my next experiment."

### Q159. How would you explain a wrong prediction to a doctor?

**Answer:** Honestly and with tools:
- show the overlay against the image;
- show which region is affected and the volume difference;
- show the uncertainty, once added;
- state that the tool is for research only.

I wouldn't make up a reason for the error. I'd log the case for error analysis, check whether it's an out-of-distribution input, and add similar cases to evaluation.

**Reasoning:** Communicate clearly, take responsibility and follow a process.

**Concept:** *Human-in-the-loop:* the clinician decides; the tool provides evidence and flags its own uncertainty.

**Project example:** The viewer shows prediction vs ground truth overlays, per-region volumes and a report with caveats.

**Likely follow-ups:**
- *Saliency maps?* They can mislead. I'd present them as hints, not explanations.
- *Who is accountable?* The clinician makes decisions; the tool must state its limits.

**Say it like this:** "I'd show them the overlay and the region and volume that's off, without pretending to know exactly why the network did it. Then I'd treat it as a data point: log it, check if the scan is unusual, and add cases like it to evaluation."

### Q160. Isn't this just a tutorial project with extra steps?

**Answer:** Some of it is standard: U-Nets, Dice loss. But the project includes things tutorials don't:
- a from-scratch Swin-UNet with tests on its internals;
- a controlled five-experiment comparison with paired bootstrap statistics;
- a negative result backed by an ablation;
- crash-safe, exactly resumable training;
- a memory-efficient Windows data reader;
- and a tested, containerised web service with a 3D viewer.

The value is the end-to-end rigour, not a single novel trick.

**Reasoning:** Don't overclaim novelty. Point to depth and rigour.

**Concept:** *Engineering depth vs research novelty:* both have value, and you should be clear which one you're claiming.

**Project example:** 48 tests, `paired_stats.py`, `text_sensitivity_test.json`, Docker Compose deployment.

**Likely follow-ups:**
- *What's the most original part?* The text-conditioning experiment and its ablation.
- *What would you cut?* Nothing in the evaluation. That's what makes the claims credible.

**Say it like this:** "The building blocks are standard, and I don't claim a new method. What's not tutorial-level is the rigour: a from-scratch Swin with tests, controlled experiments with confidence intervals, an honest negative result, crash-safe training and a tested, deployed application."

### Q161. You claim "~1.7 s per case on GPU". Under what conditions?

**Answer:** That's the measured end-to-end inference time for one case on the RTX 4050, with bf16, batch 16, no TTA, and the model already loaded. It includes preprocessing, the model and uncropping. In Docker on CPU it's about 11 s. Upload time, NIfTI decompression in the API and mesh generation (which is lazy) are excluded or vary by case.

**Reasoning:** Be precise about what a benchmark number includes.

**Concept:** *Benchmark conditions:* hardware, precision, batch size, warm vs cold start, and what's inside the timer.

**Project example:** `timing` from `Predictor.predict`; the UI's "model inference X s".

**Likely follow-ups:**
- *Cold start?* The first request is slower because of CUDA initialisation. A warm-up would fix it. [[PROPOSED]]
- *Throughput?* About 430–445 slices per second of model throughput.

**Say it like this:** "That's on the RTX 4050 with the model already loaded, bf16, no test-time augmentation, covering preprocessing, model and uncropping. On CPU in Docker it's around 11 seconds. Upload and 3D mesh generation aren't included."

### Q162. If I gave you a competitor's model with 0.85 mean Dice, would you switch?

**Answer:** Not on that number alone. I'd evaluate it on the same 72 test patients with the same protocol: original grid, the same empty-mask rules and HD95. Then I'd run the paired bootstrap against E3, check per-region and HD95 results, and compare latency, memory, licence and deployability. If it's significantly better under the same protocol and fits the constraints, yes, I'd switch.

**Reasoning:** Insist on a like-for-like comparison, then decide on evidence.

**Concept:** *Same-protocol evaluation:* numbers from different splits or metric conventions aren't comparable.

**Project example:** `evaluate.py` plus `paired_stats.py` exist exactly for adding one more row.

**Likely follow-ups:**
- *What if it's better but 10× slower?* It depends on the use case. For offline research, maybe acceptable.
- *What if its licence is restrictive?* That can be a deal-breaker for deployment.

**Say it like this:** "I'd run it through my evaluation on the same patients with the same metric rules and compare with paired confidence intervals, then look at speed, memory and licence. If it's genuinely better and practical, I'd switch. I'm not attached to my model."
