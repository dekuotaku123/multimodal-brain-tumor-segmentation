# Part 3 — Download and Run the Project from GitHub

This part assumes you have a brand-new Windows laptop with nothing on it, and that you want to get the project running yourself without asking anyone for help. Every command here was run on a real Windows 11 machine against a fresh clone of the public repository. The outputs quoted are real outputs from that run, trimmed only for length.

> **Key idea:** "Running the project" means three different things, and you should know which one you want before you start:
>
> 1. **Run the web app** (backend + frontend) with the trained model that is already in the repository. This is what you want for a demo. It needs no dataset and no GPU. **This is the main path of this part.**
> 2. **Run the automated tests**, to prove the code works. Also needs no dataset.
> 3. **Re-train the models from scratch.** This needs a 7.6 GB download, about 21 GB of cache space, and an NVIDIA GPU. It is covered only briefly at the end of Part 3. You do not need it to demo or defend the project.

## 3.1 The vocabulary you need first

Before typing any command, you need six ideas: Git, GitHub, repository, cloning, terminal and virtual environment. Each is explained below in plain words.

### What is Git?

**Simple definition.** Git is a program that records the history of a folder of files. Every time you "commit", Git takes a snapshot of all files and remembers who changed what and when.

> **Analogy:** Git is like the "version history" of a Google Doc, but for an entire folder of code, and it works offline on your own computer.

**Why it exists.** Without Git, people copy folders like `project_final`, `project_final2`, `project_final_REALLY`. Git replaces this with one folder plus a hidden database of every past version (the hidden `.git` folder).

**Why it matters here.** The project's whole code history lives in Git. When you "download" the project you actually ask Git to copy that history to your machine.

### What is GitHub?

**Simple definition.** GitHub is a website that stores Git repositories online so other people can see and download them.

> **Analogy:** If Git is your personal notebook with version history, GitHub is a public library shelf where you place a copy of the notebook so anyone can photocopy it.

This project lives at:

```text
https://github.com/dekuotaku123/multimodal-brain-tumor-segmentation
```

Git and GitHub are different things: Git is the tool on your computer; GitHub is one company's website that hosts Git repositories (GitLab and Bitbucket are alternatives).

### What is a repository?

A **repository** ("repo") is one project folder tracked by Git: all the files, plus the full history of changes. The project's repository contains the Python code (`src/`, `backend/`), the web interface (`frontend/`), configuration (`configs/`), scripts, tests, documentation and the deployed model weights (`artifacts/checkpoints/deploy/model.pt`).

### What does cloning mean?

**Cloning** means making a complete local copy of a repository from GitHub onto your computer, including its history. After cloning, the files are on your disk and you can run them without the internet (except for installing libraries).

The difference from clicking "Download ZIP" on GitHub: a ZIP gives you only the current files, with no history and no easy way to get later updates. A clone can be updated later with `git pull`. Either works for running the project; cloning is the professional habit.

### What is a terminal?

A **terminal** is a window where you type commands instead of clicking. On Windows the default is **PowerShell**. All commands in this part are written for PowerShell unless stated otherwise.

How to open it: press the Windows key, type `PowerShell`, press Enter. Or, once VS Code is installed, use **Terminal → New Terminal** inside VS Code (it opens PowerShell in the project folder, which is the most convenient).

> **Watch out:** Many tutorials on the internet are written for Linux/macOS "bash". Some bash commands do not work in PowerShell. For example, `cp` works in PowerShell (it is an alias for `Copy-Item`) but `source .venv/bin/activate` does not. When in doubt, use the commands exactly as written here.

### What is a virtual environment?

**Simple definition.** A virtual environment ("venv") is a private folder that holds one project's own copy of Python libraries.

> **Analogy:** Imagine each project gets its own toolbox. If project A needs an old hammer and project B needs a new one, they do not fight over the same hammer, because each has a separate box.

**Why it matters here.** This project needs specific libraries (PyTorch, FastAPI, nibabel, ...). Installing them into a venv inside the project folder (`.venv/`) keeps them separate from anything else on your laptop, and you can delete the folder to start over cleanly. The `.venv/` folder is listed in `.gitignore`, so it is never uploaded to GitHub.

## 3.2 Software to install (and how to check each one)

You need four programs for the main path, and two optional ones.

| Software | Needed for | Required? |
|---|---|---|
| Git | Cloning the repository | Yes |
| Python 3.12 | Backend, model, tests | Yes |
| Node.js (LTS) + npm | Frontend (web interface) | Yes, for the web app |
| VS Code | Reading/editing code | Strongly recommended |
| Docker Desktop | Running everything in containers | Optional |
| NVIDIA driver (+ CUDA PyTorch) | Faster inference / training on GPU | Optional |

The versions used for the verified fresh-clone run were: Git 2.56, Python 3.12.10, Node.js v24.21.0, npm 11.19.0, Docker 29.10.1.

### Git

**Install:** download from `https://git-scm.com/download/win` and run the installer with the default options.

**Check it:** open a **new** PowerShell window (a window opened before installing will not see the new program) and run:

```powershell
git --version
```

**What it does:** asks Git to print its version. If Git is installed and on your PATH (the list of folders Windows searches for programs), it answers.

**Success looks like:**

```text
git version 2.56.0.windows.2
```

**Common error:** `git : The term 'git' is not recognized as the name of a cmdlet...` → Git is not installed, or the terminal was opened before installation. Close all terminals, open a new one, try again. If it still fails, re-run the installer and keep the option "Git from the command line and also from 3rd-party software".

### Python 3.12

**Why 3.12 specifically:** the project was developed and tested with Python 3.12 (the Dockerfile also uses `python:3.12-slim`). PyTorch publishes wheels (pre-built packages) only for certain Python versions; using the same version avoids surprises.

**Install:** from `https://www.python.org/downloads/windows/`, download a **Python 3.12.x** Windows installer (64-bit). In the installer, tick **"Add python.exe to PATH"**. The installer also installs the **Python Launcher** called `py`, which lets you choose a version explicitly.

**Check it:**

```powershell
py -3.12 --version
```

**What it does:** the launcher `py` finds the installed Python 3.12 and prints its version.

**Success looks like:**

```text
Python 3.12.10
```

**Common errors:**
- `No suitable Python runtime found` or `Python 3.12 not found` → 3.12 is not installed (you may have a different version). Install 3.12 alongside; several versions can coexist.
- Typing `python` opens the Microsoft Store → Windows has a placeholder "app execution alias". Either install Python properly from python.org or turn the alias off in *Settings → Apps → Advanced app settings → App execution aliases*. Using `py -3.12` avoids this problem entirely.

### Node.js and npm

**What they are:** Node.js runs JavaScript outside the browser. The frontend's build tools (Vite, the TypeScript compiler) are JavaScript programs, so they need Node.js. **npm** (Node Package Manager) comes with Node.js and downloads JavaScript libraries (React, Plotly, Tailwind, ...).

**Install:** the **LTS** ("long-term support") version from `https://nodejs.org`. Any current LTS (v22 or newer) is fine; the frontend's Docker image uses Node 22, and the verified run used Node 24.

**Check both:**

```powershell
node -v
npm -v
```

**Success looks like:**

```text
v24.21.0
11.19.0
```

**Common error:** `npm : File C:\Program Files\nodejs\npm.ps1 cannot be loaded because running scripts is disabled on this system.` → this is the PowerShell execution policy, explained in Section 3.4. The same one-line fix solves it.

### VS Code

**Install:** from `https://code.visualstudio.com`. During installation tick **"Add to PATH"** so the `code` command works in terminals. After installing, open VS Code, go to the Extensions panel (the four-squares icon) and install the **Python** extension (publisher: Microsoft). It lets VS Code use your venv and run tests.

**Check it:**

```powershell
code --version
```

The first line printed is the version number.

### Docker Desktop (optional)

**What it is (short version):** Docker packages an application together with everything it needs into a "container" that runs the same way on any machine. Part 8 explains it properly. You only need it for the Docker path in Section 3.13.

**Install:** from `https://www.docker.com/products/docker-desktop/`. It requires WSL 2 (Windows Subsystem for Linux), which the installer offers to set up. Restart when asked, then start Docker Desktop once so the Docker engine runs.

**Check it:**

```powershell
docker --version
docker compose version
```

**Success looks like:**

```text
Docker version 29.10.1, build c48360f
```

**Common error:** `error during connect: ... The system cannot find the file specified` → the Docker engine is not running. Start Docker Desktop and wait until it says "Engine running".

### NVIDIA GPU driver (optional)

Only relevant if your laptop has an NVIDIA graphics card and you want faster inference or to retrain. Install the latest driver from NVIDIA (or through Windows Update / the NVIDIA App).

**Check it:**

```powershell
nvidia-smi
```

**Success looks like:** a table showing your GPU name (for example "NVIDIA GeForce RTX 4050 Laptop GPU"), driver version and memory. `nvidia-smi` is not recognized → no NVIDIA driver (or no NVIDIA GPU). That is fine: the app runs on the CPU.

> **Key idea:** The GPU is optional for running the app. On the verified CPU-only run, one full MRI volume took about 11 s of model time and about 18 s end to end. That is perfectly usable for a demo.

## 3.3 Clone the repository and open it in VS Code

### Choose where the project will live

Pick a short folder path **without spaces or special characters**, for example `C:\dev`. Short paths avoid Windows path-length problems with `node_modules`.

```powershell
mkdir C:\dev
cd C:\dev
```

**What these do:** `mkdir` creates the folder; `cd` ("change directory") moves the terminal into it. `mkdir` fails harmlessly with "An item with the specified name already exists" if the folder exists; just continue with `cd`.

### Clone

```powershell
git clone https://github.com/dekuotaku123/multimodal-brain-tumor-segmentation.git
```

**What it does:** contacts GitHub, downloads the whole repository (about 40 MB, mostly the model weights and figures) and creates a folder `multimodal-brain-tumor-segmentation` with the files and the hidden `.git` history.

**Where to run it:** in the parent folder you chose (`C:\dev`).

**Success looks like:**

```text
Cloning into 'multimodal-brain-tumor-segmentation'...
```

followed by progress lines and then a new prompt. (In some terminals, PowerShell prints Git's progress in red as if it were an error, with `NativeCommandError` underneath. That is a PowerShell display quirk: Git writes progress to its error stream. If the folder now exists with files in it, the clone worked.)

Then enter the folder and look at what arrived:

```powershell
cd multimodal-brain-tumor-segmentation
dir
```

You should see these folders and files (verified on a fresh clone):

```text
artifacts  backend  configs  docs  frontend  notebooks  scripts  src  tests
.dockerignore  .env.example  .gitattributes  .gitignore  DATASET_RESEARCH.md
docker-compose.yml  PROJECT_PROGRESS.md  README.md  requirements.txt
```

**Common errors:**
- `fatal: unable to access ... Could not resolve host: github.com` → no internet connection or a proxy/firewall blocks GitHub.
- `fatal: destination path 'multimodal-brain-tumor-segmentation' already exists and is not an empty directory` → you already cloned once. Either use the existing folder (`cd` into it and run `git pull` to update it) or delete it first.

> **Watch out — what a fresh clone does NOT contain.** These are deliberately excluded by `.gitignore` and you should not expect them:
> - the MRI dataset (`data_raw/`) and the preprocessed cache (`data_cache/`);
> - the per-experiment training checkpoints (`best.pt`, `last.pt`), only their logs and summaries;
> - `.env`, `.venv/`, `node_modules/`.
>
> What **is** included: all code, the deployed model `artifacts/checkpoints/deploy/model.pt` (E3, 26.8 MB), the text embeddings for E4 (`artifacts/text/region_text_embeddings.pt`), five demo cases from the held-out test split (`artifacts/samples/`, about 47 MB, with `ATTRIBUTION.txt` because the MSD data are CC-BY-SA 4.0), all results, logs and figures.

### Open it in VS Code

From the same terminal (you must be inside the project folder):

```powershell
code .
```

**What it does:** `code` starts VS Code; the dot `.` means "this current folder". VS Code opens with the project in the Explorer sidebar on the left.

If VS Code asks **"Do you trust the authors of the files in this folder?"**, choose **"Yes, I trust the authors"**; otherwise extensions (like the Python extension) are restricted.

**Common error:** `code : The term 'code' is not recognized` → VS Code was installed without "Add to PATH". Open VS Code manually and use **File → Open Folder...**, then select the project folder.

From now on, open terminals **inside VS Code** with **Terminal → New Terminal** (shortcut ``Ctrl+` ``). They start in the project root folder, which is where most commands must run.

> **Key idea:** "The project root" is the folder that contains `README.md`, `requirements.txt` and the `src/` folder. Almost every Python command in this part must be run from the root. Frontend commands are run from the `frontend` subfolder. Each command below says where.
