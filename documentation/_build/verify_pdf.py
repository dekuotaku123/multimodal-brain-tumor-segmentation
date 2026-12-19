"""Layout checks for the generated PDFs: page count, bookmarks, text overflowing the
printable area, and PNG renders of selected pages for visual review.

  python verify_pdf.py <pdf> [--render 1,5,30] [--out dir]
"""
import argparse
import json
from pathlib import Path

import pymupdf

ap = argparse.ArgumentParser()
ap.add_argument("pdf")
ap.add_argument("--render", default="")
ap.add_argument("--out", default=".")
a = ap.parse_args()

doc = pymupdf.open(a.pdf)
W = doc[0].rect.width
left, right = 16 / 25.4 * 72 - 2, W - 16 / 25.4 * 72 + 2  # 16 mm side margins, 2 pt tolerance
overflow = []
for i, page in enumerate(doc):
    for b in page.get_text("dict")["blocks"]:
        for line in b.get("lines", []):
            for s in line["spans"]:
                x0, _, x1, _ = s["bbox"]
                if s["text"].strip() and (x1 > right or x0 < left):
                    overflow.append((i + 1, round(x0), round(x1), s["text"][:60]))
links = sum(1 for p in doc for l in p.get_links() if l.get("kind") in (pymupdf.LINK_GOTO, pymupdf.LINK_NAMED))
print(json.dumps({"pages": doc.page_count, "bookmarks": len(doc.get_toc()), "internal_links": links,
                  "overflow_spans": len(overflow), "overflow_examples": overflow[:15]}, indent=1))
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
for n in [int(x) for x in a.render.split(",") if x]:
    if 1 <= n <= doc.page_count:
        doc[n - 1].get_pixmap(dpi=75).save(out / f"{Path(a.pdf).stem}_p{n}.png")
