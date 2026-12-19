# Documentation

Study material for this project, generated from the source code at the current commit.

| File | What it is |
|---|---|
| `PROJECT_MASTER_HANDBOOK.pdf` | The complete beginner-to-expert handbook (Parts 1–13) |
| `PROJECT_MASTER_HANDBOOK.md` | Editable Markdown source of the whole handbook (diagrams inlined as Mermaid) |
| `INTERVIEW_QUESTION_BANK.pdf` | Part 11 on its own: every interview question with a full answer |
| `QUICK_REVISION_GUIDE.pdf` | Short revision sheet for the day before an interview |
| `ARCHITECTURE_DIAGRAMS/*.mmd` | Mermaid sources of every diagram |
| `ARCHITECTURE_DIAGRAMS/rendered/*.svg` | The same diagrams rendered as SVG |
| `handbook_src/` | Per-part Markdown sources that the build concatenates |
| `_build/` | Build script (Markdown + Mermaid → HTML → PDF with headless Chromium) |

## Rebuilding the PDFs

You need Node.js and Python 3 with PyMuPDF. PyMuPDF reads the generated PDF to fill in the table-of-contents page numbers and bookmarks.

```powershell
cd documentation\_build
npm install
npx playwright install chromium
py -3.12 -m pip install pymupdf
node build.mjs            # all three PDFs + PROJECT_MASTER_HANDBOOK.md
node build.mjs bank       # or just one: handbook | bank | revision
```

If you edit a chapter, edit the file in `handbook_src/`, then rebuild. The `.md` deliverable is overwritten by the build.
