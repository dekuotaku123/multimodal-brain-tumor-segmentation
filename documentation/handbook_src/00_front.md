# How to Use This Handbook

## Who this handbook is for

This handbook is for the owner of the **Multimodal Brain Tumor Segmentation** project. It assumes you:

- can read basic Python and have seen some JavaScript;
- have **not** studied medical imaging, deep learning, web backends or deployment in any depth;
- need to explain, defend, run, debug and modify this project in a demanding software engineering interview.

Every technical term is explained in plain language before it is used. Every explanation is tied to a real file in the repository, so you can open the code and check it yourself. Nothing here describes features the code does not have. When a topic you might expect (a database, user logins, an LLM) does not apply to this project, the handbook says so directly and explains what the project does instead.

## How the 13 parts build on each other

The parts are ordered so that each one only relies on what came before it.

| Part | What you learn | Depends on |
|---|---|---|
| 1. Understanding the project | The medical problem, the users, the history of solutions, what you built and its limits | Nothing |
| 2. How it works | The full journey of one MRI scan through the system, stage by stage | Part 1 |
| 3. Run it from GitHub | Installing and running everything on a fresh Windows laptop | Parts 1–2 |
| 4. Project structure | What every folder and file is for and where to make changes | Parts 2–3 |
| 5. Architecture | The components, how they talk, where data lives, bottlenecks | Parts 2 and 4 |
| 6. Technology stack | Why PyTorch, FastAPI, React, Docker and the rest, with alternatives | Part 5 |
| 7. Engineering decisions | Each major decision, its alternatives and how to defend it | Parts 5–6 |
| 8. Technical concepts | HTTP, APIs, async, neural networks, attention, Dice, Docker and more | Can be read alongside Parts 2–7 |
| 9. Code walkthrough | The most important source files explained block by block | Parts 4 and 8 |
| 10. Testing and failures | The 48 tests, validation, error handling, failure scenarios | Part 9 |
| 11. Interview question bank | 170+ questions in seven difficulty levels with model answers | Everything above |
| 12. Resume defence | How to defend every claim, plus a mock interview | Part 11 |
| 13. Final mastery test | 100 questions with a separate answer section and a checklist | Everything |

> **Key idea:** Parts 1 and 2 are the foundation. If you cannot explain Part 2 from memory, the later parts will feel like disconnected facts. Re-read Part 2 until you can draw the workflow diagram yourself.

## A suggested two-week study plan

The plan assumes about 1.5 to 2 hours per day. Run the project early (Day 3): seeing it work makes everything else concrete.

| Day | Read | Do |
|---|---|---|
| 1 | Part 1 | Say the 2-minute explanation out loud without notes |
| 2 | Part 2 | Redraw the workflow diagram from memory; trace BRATS_004 yourself |
| 3 | Part 3 | Clone the repo, run the tests, start the backend and frontend |
| 4 | Part 4 | Open each folder in VS Code while reading; try one small change from "Where should you go?" |
| 5 | Part 5 | Explain the high-level architecture diagram to a friend |
| 6 | Part 6 | For each technology, say one alternative and why it lost |
| 7 | Part 7 (first half) | Answer the interview question at the end of each decision out loud |
| 8 | Part 7 (second half) | Same |
| 9 | Part 8 | Focus on attention, Dice, async and Docker |
| 10 | Part 9 | Read the code side by side with the walkthrough |
| 11 | Part 10 | Run `python -m pytest -q tests`; break one thing on purpose and watch a test fail |
| 12 | Part 11, Levels 1–4 | Answer each question before reading the model answer |
| 13 | Part 11, Levels 5–7, and Part 12 | Do the mock interview with a friend |
| 14 | Part 13 | Take the full mastery test; revisit any part where you scored poorly |

The separate **Quick Revision Guide** is for the evening before an interview. The separate **Interview Question Bank** contains Part 11 on its own so you can practise from it.

## Badge legend

Throughout the handbook, statements are tagged so you always know how solid they are:

- [[IMPLEMENTED]] — this exists in the code right now. You can point to the file.
- [[INFERRED]] — this is the design intent, worked out from the code, comments or documentation. It explains *why* something is the way it is, but the code itself does not state it as a fact.
- [[PROPOSED]] — this does **not** exist. It is an improvement you could add, and you should present it in an interview as future work, never as something you built.

> **Watch out:** In an interview, mixing these up is the fastest way to lose credibility. If you say "we cache results in Redis" and the interviewer asks to see it, you have a problem. This project has no Redis. The badges exist so you never make that mistake.

## Project at a glance

| Item | Fact |
|---|---|
| What it does | Segments (outlines, voxel by voxel) three nested brain-tumour regions — whole tumour (WT), tumour core (TC), enhancing tumour (ET) — from four MRI sequences (T1, T1ce, T2, FLAIR) |
| Dataset | Medical Segmentation Decathlon Task01_BrainTumour: 484 labelled patients derived from BraTS 2016/2017, 240×240×155 voxels at 1 mm, licence CC-BY-SA 4.0 |
| Data split | By patient: 339 train / 73 validation / 72 test (seed 42) |
| Deployed model | E3: hybrid Swin-Transformer encoder + U-Net decoder, 2.5D input (3 neighbouring slices × 4 modalities = 12 channels), Dice + Focal loss, 7.0 M parameters, 26.8 MB file |
| Headline result | Held-out test set (72 patients): mean Dice 0.822 (WT 0.903, TC 0.813, ET 0.750) |
| Experiments | E1 U-Net baseline, E2 Swin-UNet + Dice-BCE, E3 Swin-UNet + Dice-Focal, E4 + Text-Spatial Attention (text), E5 + attention with learned tokens |
| Honest findings | Swin vs U-Net and Focal vs BCE gains are not statistically significant; text attention with fixed prompts made results significantly worse, and the model ignored the text |
| Backend | Python 3.12, FastAPI + uvicorn, PyTorch inference, results saved as files on disk |
| Frontend | React 19 + TypeScript + Tailwind CSS v4, built with Vite; 2D canvas viewer and 3D Plotly meshes |
| Deployment | Docker Compose: CPU backend container + nginx frontend container |
| Tests | 48 pytest tests, all passing |
| Training hardware | One NVIDIA RTX 4050 Laptop GPU (6 GB), Windows 11 |
| Source code | https://github.com/dekuotaku123/multimodal-brain-tumor-segmentation |
| Trained model | https://www.kaggle.com/models/dekuotaku/brain-tumor-swin-unet |
| Demo video | Google Drive link in the repository README |
| Status | Research prototype. Not a medical device, not clinically validated |

## What this project does *not* contain

Knowing what is absent is as important as knowing what is present. This project has:

- **no database** — predictions are stored as files in folders on disk;
- **no user accounts, login, authentication or authorization**;
- **no API keys or secrets** — `.env` only holds paths, ports and limits;
- **no large language model, chatbot or prompt engineering at runtime** — the only AI at runtime is the segmentation network;
- **no message queue, background workers, Redis cache, Kubernetes or CI pipeline**.

When later parts discuss these topics, they explain what the project does instead and what you would add if the project grew.
