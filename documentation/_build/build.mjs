// Builds the handbook deliverables from documentation/handbook_src/*.md
//   node build.mjs            -> all documents
//   node build.mjs handbook   -> one document (handbook | bank | revision)
// Pipeline: Mermaid (.mmd) -> SVG in headless Chromium; Markdown -> HTML (marked);
// HTML -> PDF (Chromium) with footer page numbers + bookmarks; second pass fills the
// clickable table of contents with real page numbers read back from the first PDF.
import fs from 'node:fs'
import path from 'node:path'
import { execFileSync } from 'node:child_process'
import { fileURLToPath } from 'node:url'
import { chromium } from 'playwright'
import { Marked } from 'marked'

const HERE = path.dirname(fileURLToPath(import.meta.url))
const DOC = process.env.HB_OUT || path.resolve(HERE, '..')
const SRC = process.env.HB_SRC || path.join(DOC, 'handbook_src')
const DIA = path.join(DOC, 'ARCHITECTURE_DIAGRAMS')
const RENDERED = path.join(DIA, 'rendered')
const PYTHON = process.env.PDF_PY || 'python'
const only = process.argv[2]

const srcFiles = fs.readdirSync(SRC).filter((f) => /^\d\d[a-z]?_.*\.md$/.test(f)).sort()
const read = (f) => fs.readFileSync(path.join(SRC, f), 'utf8').replace(/^\uFEFF/, '')

const DOCS = {
  handbook: {
    title: 'Multimodal Brain Tumor Segmentation — Project Master Handbook',
    subtitle: 'From zero to interview-ready: purpose, workings, setup, architecture, code, decisions, testing and interview preparation',
    files: srcFiles, out: 'PROJECT_MASTER_HANDBOOK', tocLevels: [1, 2], md: true,
  },
  bank: {
    title: 'Interview Question Bank',
    subtitle: 'Multimodal Brain Tumor Segmentation — every question with answer, reasoning, concept, project example, follow-ups and a spoken answer',
    files: srcFiles.filter((f) => f.startsWith('11')), out: 'INTERVIEW_QUESTION_BANK', tocLevels: [2, 3],
  },
  revision: {
    title: 'Quick Revision Guide',
    subtitle: 'Multimodal Brain Tumor Segmentation — the night-before-the-interview summary',
    files: ['quick_revision.md'], out: 'QUICK_REVISION_GUIDE', tocLevels: [1, 2],
  },
}

// ---------- diagrams ----------
async function renderDiagrams(browser) {
  fs.mkdirSync(RENDERED, { recursive: true })
  const page = await browser.newPage()
  await page.setContent('<html><body></body></html>')
  await page.addScriptTag({ path: path.join(HERE, 'node_modules/mermaid/dist/mermaid.min.js') })
  await page.evaluate(() => window.mermaid.initialize({
    startOnLoad: false, theme: 'neutral', securityLevel: 'loose',
    fontFamily: 'Segoe UI, Arial, sans-serif', flowchart: { htmlLabels: true, curve: 'basis' },
    sequence: { useMaxWidth: true, wrap: true }, er: { useMaxWidth: true },
  }))
  const out = {}
  for (const f of fs.readdirSync(DIA).filter((f) => f.endsWith('.mmd')).sort()) {
    const name = f.replace(/\.mmd$/, '')
    const code = fs.readFileSync(path.join(DIA, f), 'utf8')
    const svg = await page.evaluate(async ([id, code]) => (await window.mermaid.render(id, code)).svg, [`m_${name}`, code])
    fs.writeFileSync(path.join(RENDERED, `${name}.svg`), svg)
    out[name] = svg
  }
  await page.close()
  console.log('diagrams rendered:', Object.keys(out).length)
  return out
}

// ---------- markdown ----------
const BADGES = {
  IMPLEMENTED: ['badge-impl', 'IMPLEMENTED'],
  INFERRED: ['badge-inf', 'INFERRED DESIGN INTENT'],
  PROPOSED: ['badge-prop', 'PROPOSED IMPROVEMENT'],
}
const esc = (s) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
const strip = (html) => html.replace(/<[^>]+>/g, '').replace(/&amp;/g, '&').replace(/&lt;/g, '<').replace(/&gt;/g, '>')
  .replace(/&quot;/g, '"').replace(/&#39;/g, "'")

function toHtml(md, svgs, headings) {
  const used = new Set()
  const slug = (t) => {
    let s = t.toLowerCase().replace(/<[^>]+>/g, '').replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '').slice(0, 60) || 'h'
    let k = s, n = 2
    while (used.has(k)) k = `${s}-${n++}`
    used.add(k)
    return k
  }
  let fig = 0
  md = md.replace(/!\[([^\]]*)\]\((?:\.\.\/)?ARCHITECTURE_DIAGRAMS\/(d\d\d_[a-z0-9_]+)\.mmd\)/g, (_, cap, name) => {
    if (!svgs[name]) return `**[missing diagram ${name}]**`
    fig += 1
    const caption = cap.replace(/^Figure:?\s*/i, '')
    return `\n<figure class="diagram"><div class="svgwrap">${svgs[name]}</div><figcaption>Figure ${fig}. ${esc(caption)}</figcaption></figure>\n`
  })
  md = md.replace(/\[\[(IMPLEMENTED|INFERRED|PROPOSED)\]\]/g, (_, k) => `<span class="badge ${BADGES[k][0]}">${BADGES[k][1]}</span>`)
  const marked = new Marked({ gfm: true })
  marked.use({
    renderer: {
      heading({ tokens, depth }) {
        const inner = this.parser.parseInline(tokens)
        const text = strip(inner)
        const id = slug(text)
        headings.push({ depth, text, id })
        const cls = depth === 1 ? ' class="part"' : ''
        return `<h${depth} id="${id}"${cls}>${inner}</h${depth}>\n`
      },
      blockquote({ tokens }) {
        const body = this.parser.parse(tokens)
        const m = strip(body).match(/^\s*(Analogy|Why it matters|Interview tip|Watch out|Key idea|Note|Example|Tip)/i)
        const kind = m ? m[1].toLowerCase().replace(/\s+/g, '-') : 'plain'
        return `<blockquote class="callout callout-${kind}">${body}</blockquote>\n`
      },
      listitem(item) {
        let inner = this.parser.parse(item.tokens, !!item.loose)
        if (item.task) {
          inner = inner.replace(/<input[^>]*>\s*/, '')
          return `<li class="task"><span class="box">${item.checked ? '&#10003;' : ''}</span>${inner}</li>\n`
        }
        return `<li>${inner}</li>\n`
      },
    },
  })
  return marked.parse(md)
}

const CSS = `
@page { size: A4; margin: 18mm 16mm 20mm 16mm; }
* { box-sizing: border-box; }
html { font-size: 10.4pt; }
body { font-family: "Segoe UI", Calibri, Arial, sans-serif; color: #1b2430; line-height: 1.5; margin: 0; }
h1, h2, h3, h4 { font-family: "Segoe UI Semibold", "Segoe UI", Arial, sans-serif; color: #0b3954; line-height: 1.25; break-after: avoid; }
h1.part { break-before: page; font-size: 22pt; border-bottom: 3px solid #0e7490; padding-bottom: 6px; margin-top: 0; }
h2 { font-size: 15pt; margin-top: 22px; border-bottom: 1px solid #cbd5e1; padding-bottom: 3px; }
h3 { font-size: 12pt; margin-top: 16px; color: #134e6f; }
h4 { font-size: 10.8pt; margin-top: 12px; color: #1e3a5f; }
p, li { orphans: 3; widows: 3; }
a { color: #0e7490; text-decoration: none; }
code { font-family: Consolas, "Cascadia Mono", monospace; font-size: 0.88em; background: #eef2f6; padding: 0 3px; border-radius: 3px; overflow-wrap: anywhere; }
pre { background: #0f1b2a; color: #e2e8f0; padding: 9px 11px; border-radius: 6px; font-size: 8.4pt; line-height: 1.38;
      white-space: pre-wrap; overflow-wrap: anywhere; word-break: break-word; break-inside: auto; }
pre code { background: none; padding: 0; color: inherit; font-size: inherit; }
table { border-collapse: collapse; width: 100%; margin: 10px 0; font-size: 9pt; table-layout: auto; break-inside: auto; }
th, td { border: 1px solid #cbd5e1; padding: 4px 6px; vertical-align: top; overflow-wrap: anywhere; word-break: break-word; }
th { background: #e0f2f7; color: #0b3954; text-align: left; }
tr { break-inside: avoid; }
tr:nth-child(even) td { background: #f8fafc; }
blockquote.callout { margin: 10px 0; padding: 7px 12px; border-left: 4px solid #94a3b8; background: #f1f5f9; border-radius: 4px; break-inside: avoid; }
blockquote.callout p { margin: 3px 0; }
.callout-analogy { border-color: #8b5cf6 !important; background: #f5f3ff !important; }
.callout-why-it-matters, .callout-key-idea { border-color: #0e7490 !important; background: #ecfeff !important; }
.callout-interview-tip, .callout-tip { border-color: #16a34a !important; background: #f0fdf4 !important; }
.callout-watch-out { border-color: #dc2626 !important; background: #fef2f2 !important; }
.badge { display: inline-block; font-size: 7.4pt; font-weight: 700; letter-spacing: .3px; padding: 1px 6px; border-radius: 9px; vertical-align: 1px; color: #fff; }
.badge-impl { background: #15803d; } .badge-inf { background: #b45309; } .badge-prop { background: #6d28d9; }
figure.diagram { margin: 14px 0; text-align: center; break-inside: avoid; }
figure.diagram .svgwrap svg { max-width: 100% !important; height: auto; max-height: 215mm; }
figcaption { font-size: 8.8pt; color: #475569; margin-top: 4px; font-style: italic; }
li.task { list-style: none; margin-left: -18px; }
li.task .box { display: inline-block; width: 11px; height: 11px; border: 1.3px solid #334155; border-radius: 2px; margin-right: 7px; vertical-align: -1px; font-size: 8pt; line-height: 10px; text-align: center; }
hr { border: none; border-top: 1px solid #cbd5e1; margin: 18px 0; }
.cover { height: 247mm; display: flex; flex-direction: column; justify-content: center; break-after: page; }
.cover .kicker { color: #0e7490; font-weight: 700; letter-spacing: 1.5px; font-size: 10pt; text-transform: uppercase; }
.cover h1 { font-size: 30pt; color: #0b3954; border: none; margin: 10px 0 14px; }
.cover .sub { font-size: 13pt; color: #334155; max-width: 150mm; }
.cover .meta { margin-top: 30px; font-size: 9.5pt; color: #475569; line-height: 1.7; }
.cover .rule { height: 5px; width: 80mm; background: linear-gradient(90deg,#0e7490,#38bdf8); margin: 18px 0; border-radius: 3px; }
nav.toc { break-after: page; }
nav.toc h2 { border: none; font-size: 18pt; margin-top: 0; }
nav.toc ol { list-style: none; padding: 0; margin: 0; }
nav.toc li { display: flex; align-items: baseline; font-size: 9.6pt; margin: 1.5px 0; }
nav.toc li.l1 { font-weight: 700; margin-top: 7px; font-size: 10.4pt; }
nav.toc li.l2 { padding-left: 14px; }
nav.toc li.l3 { padding-left: 28px; font-size: 8.9pt; }
nav.toc li a { color: #1b2430; }
nav.toc li .dots { flex: 1; border-bottom: 1px dotted #94a3b8; margin: 0 5px; transform: translateY(-3px); }
nav.toc li .pg { min-width: 22px; text-align: right; color: #0e7490; font-variant-numeric: tabular-nums; }
`

function page(doc, body, headings, pages) {
  const toc = headings.filter((h) => doc.tocLevels.includes(h.depth))
  const lvl = (d) => `l${d - doc.tocLevels[0] + 1}`
  const items = toc.map((h) => `<li class="${lvl(h.depth)}"><a href="#${h.id}">${esc(h.text)}</a><span class="dots"></span>` +
    `<span class="pg">${pages?.[h.id] ?? '000'}</span></li>`).join('\n')
  const today = new Date().toISOString().slice(0, 10)
  return `<!DOCTYPE html><html><head><meta charset="utf-8"><title>${esc(doc.title)}</title><style>${CSS}</style></head><body>
<section class="cover"><div class="kicker">Project study guide</div><h1>${esc(doc.title)}</h1><div class="rule"></div>
<div class="sub">${esc(doc.subtitle)}</div>
<div class="meta">Project: Multimodal Brain Tumor Segmentation (Swin-Transformer U-Net, FastAPI, React)<br>
Source code: github.com/dekuotaku123/multimodal-brain-tumor-segmentation<br>
Trained model: kaggle.com/models/dekuotaku/brain-tumor-swin-unet<br>Generated: ${today} from the repository at its current commit</div></section>
<nav class="toc"><h2>Contents</h2><ol>${items}</ol></nav>
<main>${body}</main></body></html>`
}

function pdfPages(pdfPath) {
  const py = `
import sys, json, pymupdf as fitz
doc = fitz.open(sys.argv[1]); out = {}
for p in doc:
    for l in p.get_links():
        if l.get("kind") == fitz.LINK_NAMED and l.get("nameddest"):
            nd = l["nameddest"]
            try: pg = doc.resolve_names()[nd]["page"]
            except Exception: continue
            out.setdefault(nd, pg + 1)
        elif l.get("kind") == fitz.LINK_GOTO and l.get("page", -1) >= 0 and l.get("uri"):
            out.setdefault(l["uri"].lstrip("#"), l["page"] + 1)
print(json.dumps(out))
`
  const tmp = path.join(HERE, '_pages.py')
  fs.writeFileSync(tmp, py)
  return JSON.parse(execFileSync(PYTHON, ['-W', 'ignore', tmp, pdfPath], { encoding: 'utf8', maxBuffer: 1 << 26 }))
}

async function buildDoc(browser, key, svgs) {
  const doc = DOCS[key]
  const md = doc.files.map(read).join('\n\n')
  if (doc.md) {
    // editable Markdown deliverable: diagrams inlined as mermaid fences (render on GitHub / VS Code)
    const mdOut = md.replace(/!\[([^\]]*)\]\((?:\.\.\/)?ARCHITECTURE_DIAGRAMS\/(d\d\d_[a-z0-9_]+)\.mmd\)/g, (_, cap, name) =>
      `*${cap}* (source: \`ARCHITECTURE_DIAGRAMS/${name}.mmd\`)\n\n\`\`\`mermaid\n${fs.readFileSync(path.join(DIA, name + '.mmd'), 'utf8').trim()}\n\`\`\``)
      .replace(/\[\[(IMPLEMENTED|INFERRED|PROPOSED)\]\]/g, (_, k) => `**[${BADGES[k][1]}]**`)
    fs.writeFileSync(path.join(DOC, `${doc.out}.md`), `# ${doc.title}\n\n_${doc.subtitle}_\n\n${mdOut}\n`)
  }
  const headings = []
  const body = toHtml(md, svgs, headings)
  const p = await browser.newPage()
  const pdfPath = path.join(DOC, `${doc.out}.pdf`)
  const opts = {
    path: pdfPath, format: 'A4', printBackground: true, tagged: true,
    displayHeaderFooter: true,
    headerTemplate: `<div style="font-size:7px;width:100%;padding:0 16mm;color:#94a3b8;font-family:Segoe UI,Arial">${esc(doc.title)}</div>`,
    footerTemplate: '<div style="font-size:8px;width:100%;text-align:center;color:#475569;font-family:Segoe UI,Arial">Page <span class="pageNumber"></span> of <span class="totalPages"></span></div>',
    margin: { top: '18mm', bottom: '20mm', left: '16mm', right: '16mm' },
  }
  const html1 = page(doc, body, headings, null)
  fs.writeFileSync(path.join(HERE, `_${key}.html`), html1)
  await p.setContent(html1, { waitUntil: 'load' })
  await p.pdf(opts)
  const pages = pdfPages(pdfPath)
  const missing = headings.filter((h) => doc.tocLevels.includes(h.depth) && !pages[h.id]).length
  await p.setContent(page(doc, body, headings, pages), { waitUntil: 'load' })
  await p.pdf(opts)
  await p.close()
  // bookmarks (PDF outline) from our own heading list: levels relative to the TOC's top level
  const top = doc.tocLevels[0]
  const toc = [[1, 'Contents', 2], ...headings.filter((h) => doc.tocLevels.includes(h.depth) && pages[h.id])
    .map((h) => [h.depth - top + 1, h.text, pages[h.id]])]
  const tj = path.join(HERE, '_toc.json')
  fs.writeFileSync(tj, JSON.stringify(toc))
  const py = path.join(HERE, '_settoc.py')
  fs.writeFileSync(py, 'import sys, json, pymupdf\nd = pymupdf.open(sys.argv[1])\nd.set_toc(json.load(open(sys.argv[2], encoding="utf-8")))\nd.set_metadata({"title": sys.argv[3], "author": "Project author", "subject": "Project study guide"})\nd.saveIncr()\n')
  execFileSync(PYTHON, ['-W', 'ignore', py, pdfPath, tj, doc.title])
  console.log(`${doc.out}.pdf built: ${headings.length} headings, toc entries without page: ${missing}`)
}

const browser = await chromium.launch()
const svgs = await renderDiagrams(browser)
for (const key of only ? [only] : Object.keys(DOCS)) {
  const files = DOCS[key].files.filter((f) => fs.existsSync(path.join(SRC, f)))
  if (!files.length) { console.log(`skip ${key}: no source files yet`); continue }
  DOCS[key].files = files
  await buildDoc(browser, key, svgs)
}
await browser.close()
