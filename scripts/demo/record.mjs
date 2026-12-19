// Records a 1920x1080 demo of the running app (real backend + real model predictions).
// Frames come from Chrome's screencast API (timestamped JPEGs) and are assembled by build_video.sh.
//   node record.mjs <app_url> <frames_dir>
import { chromium } from 'playwright'
import fs from 'node:fs'
import path from 'node:path'

const APP = process.argv[2] ?? 'http://localhost:5174'
const OUT = process.argv[3] ?? 'frames'
const RES = JSON.parse(fs.readFileSync(path.resolve('cards_data.json'), 'utf8'))
fs.rmSync(OUT, { recursive: true, force: true })
fs.mkdirSync(OUT, { recursive: true })

const browser = await chromium.launch({
  headless: true,
  args: ['--enable-unsafe-swiftshader', '--use-angle=swiftshader', '--ignore-gpu-blocklist'],
})
const ctx = await browser.newContext({ viewport: { width: 1920, height: 1080 }, deviceScaleFactor: 1 })
const page = await ctx.newPage()
const cdp = await ctx.newCDPSession(page)
const frames = []
const marks = {}
const mark = async (k) => { marks[k] = (await page.evaluate(() => performance.timeOrigin + performance.now())) / 1000 }
cdp.on('Page.screencastFrame', async ({ data, metadata, sessionId }) => {
  const f = path.join(OUT, `f${String(frames.length).padStart(6, '0')}.jpg`)
  fs.writeFileSync(f, Buffer.from(data, 'base64'))
  frames.push({ file: path.basename(f), t: metadata.timestamp })
  await cdp.send('Page.screencastFrameAck', { sessionId }).catch(() => {})
})
const startCast = () => cdp.send('Page.startScreencast', { format: 'jpeg', quality: 92, maxWidth: 1920, maxHeight: 1080, everyNthFrame: 1 })
const wait = (ms) => page.waitForTimeout(ms)

// ---------- overlay helpers: cursor + captions (injected into every page) ----------
const OVERLAY = `
(() => {
  if (window.__demo) return; window.__demo = true;
  const c = document.createElement('div');
  c.id='__cur'; c.style.cssText='position:fixed;left:0;top:0;width:22px;height:22px;z-index:2147483647;pointer-events:none;transition:transform 40ms linear';
  c.innerHTML='<svg width="22" height="22" viewBox="0 0 24 24"><path d="M3 2l7 19 2.5-7.5L20 11z" fill="#fff" stroke="#000" stroke-width="1.5"/></svg>';
  const cap = document.createElement('div');
  cap.id='__cap'; cap.style.cssText='position:fixed;left:50%;bottom:34px;transform:translateX(-50%);max-width:1500px;z-index:2147483646;pointer-events:none;background:rgba(2,6,23,.88);color:#f1f5f9;font:500 26px/1.35 Inter,Segoe UI,system-ui,sans-serif;padding:14px 26px;border-radius:14px;border:1px solid rgba(56,189,248,.45);box-shadow:0 10px 40px rgba(0,0,0,.5);opacity:0;transition:opacity 250ms;text-align:center';
  const add = () => { document.body.appendChild(c); document.body.appendChild(cap); };
  if (document.body) add(); else document.addEventListener('DOMContentLoaded', add);
  document.addEventListener('mousemove', e => { c.style.transform = 'translate(' + e.clientX + 'px,' + e.clientY + 'px)'; }, true);
  window.__caption = (t) => { if (t) cap.textContent = t; cap.style.opacity = t ? 1 : 0; };
})();`
await page.addInitScript(OVERLAY)
const caption = (t) => page.evaluate((t) => window.__caption && window.__caption(t), t)
let mx = 960, my = 540
async function moveTo(x, y, steps = 25) { await page.mouse.move(x, y, { steps }); mx = x; my = y }
async function moveToEl(loc, steps = 25) {
  const b = await loc.boundingBox()
  await moveTo(b.x + b.width / 2, b.y + b.height / 2, steps)
  return b
}
async function click(loc, pause = 500) { await moveToEl(loc); await wait(150); await loc.click(); await wait(pause) }

// ---------- cards ----------
const cardCss = `
  *{box-sizing:border-box} body{margin:0;width:1920px;height:1080px;background:radial-gradient(1200px 700px at 20% 10%,#0e3a4f 0%,#020617 60%);color:#e2e8f0;font-family:Inter,Segoe UI,system-ui,sans-serif;display:flex;align-items:center;justify-content:center}
  .w{width:1600px} h1{font-size:72px;margin:0 0 18px;letter-spacing:-1px} h2{font-size:52px;margin:0 0 28px}
  .sub{font-size:30px;color:#94a3b8;line-height:1.45} .tag{display:inline-block;font-size:22px;color:#38bdf8;border:1px solid #0e7490;border-radius:999px;padding:6px 18px;margin:0 10px 12px 0}
  table{border-collapse:collapse;width:100%;font-size:28px} th,td{padding:12px 16px;text-align:center;border-bottom:1px solid #1e293b} th{color:#94a3b8;font-weight:500} td:first-child,th:first-child{text-align:left}
  .best{color:#4ade80;font-weight:700} .bad{color:#f87171} .flow{display:flex;gap:18px;align-items:stretch;margin-top:20px}
  .box{flex:1;background:rgba(15,23,42,.85);border:1px solid #1e3a5f;border-radius:18px;padding:22px} .box b{display:block;font-size:28px;color:#38bdf8;margin-bottom:10px} .box span{font-size:22px;color:#cbd5e1;line-height:1.45}
  .arrow{align-self:center;font-size:40px;color:#38bdf8} ul{font-size:28px;line-height:1.6;color:#cbd5e1} .warn{font-size:22px;color:#fbbf24;margin-top:26px}`
async function card(html, ms, cap = '') {
  await page.setContent(`<html><head><style>${cardCss}</style></head><body><div class="w">${html}</div></body></html>`)
  await page.evaluate(OVERLAY)
  await caption(cap)
  await wait(400)
  // static pages may not emit screencast frames: capture the card explicitly
  const f = path.join(OUT, `card${String(frames.length).padStart(6, '0')}.jpg`)
  await page.screenshot({ path: f, type: 'jpeg', quality: 95 })
  frames.push({ file: path.basename(f), t: Date.now() / 1000 })
  await wait(ms - 400)
}

const r = RES.test
const row = (k, label) => {
  const v = r[k]
  const cls = (x, key) => (RES.best[key] === k ? 'best' : '')
  return `<tr><td>${label}</td><td class="${cls(0, 'WT')}">${v.WT.toFixed(3)}</td><td class="${cls(0, 'TC')}">${v.TC.toFixed(3)}</td><td class="${cls(0, 'ET')}">${v.ET.toFixed(3)}</td><td class="${cls(0, 'mean')}">${v.mean.toFixed(3)}</td></tr>`
}

// warm-up: one prediction so CUDA/cuDNN kernels are initialised before the recorded run
{ const r = await fetch(APP + '/api/predict/sample/BRATS_013', { method: 'POST' }); console.log('warm-up', r.status) }
await startCast()

// 1. title
await card(`<div class="tag">PyTorch</div><div class="tag">Swin Transformer</div><div class="tag">U-Net</div><div class="tag">Cross-attention</div><div class="tag">FastAPI</div><div class="tag">React + TypeScript</div><div class="tag">Docker</div>
  <h1>Multimodal Brain Tumor Segmentation</h1>
  <div class="sub">Hybrid Swin-Transformer encoder + U-Net decoder that segments glioma sub-regions<br>— whole tumor, tumor core, enhancing tumor — from T1, T1ce, T2 and FLAIR MRI.</div>
  <div class="warn">Research prototype · trained on public MSD Task01 / BraTS 2016–17 data · not for clinical use</div>`, 6500)

// 2. how it works
await card(`<h2>How it works</h2><div class="flow">
  <div class="box"><b>1 · Input</b><span>4 co-registered MRI modalities<br>T1 · T1ce · T2 · FLAIR<br>240×240×155 @ 1 mm</span></div><div class="arrow">→</div>
  <div class="box"><b>2 · Preprocess</b><span>validate · brain-masked z-score<br>192×192 brain crop<br>2.5D: 3 slices × 4 modalities</span></div><div class="arrow">→</div>
  <div class="box"><b>3 · Swin-UNet</b><span>shifted-window attention encoder (from scratch)<br>+ U-Net decoder · 7.0 M params<br>Dice + Focal loss</span></div><div class="arrow">→</div>
  <div class="box"><b>4 · Outputs</b><span>WT / TC / ET masks in 3D<br>evidence-grounded report<br>2D viewer · 3D meshes · NIfTI</span></div></div>
  <div class="sub" style="margin-top:34px">Trained on a laptop RTX 4050 (6 GB) · 484 patients, patient-level split 339 / 73 / 72 · all results below are on the 72 held-out test patients</div>`, 9000)

// 3. the app
await page.goto(APP)
await page.evaluate(OVERLAY)
await moveTo(960, 540, 1)
await page.getByText('API ok').waitFor({ timeout: 30000 })
await caption('The React app talks to the real FastAPI backend — the model is loaded once and cached.')
await wait(3500)
const select = page.locator('select').first()
await caption('Pick a held-out test patient (never seen in training) and run inference.')
await moveToEl(select)
await select.selectOption('BRATS_004')
await wait(1200)
await click(page.getByRole('button', { name: 'Run', exact: true }), 200)
await caption('Running inference…  (waiting time shortened in this video)')
await wait(1200); await mark('waitStart')
await page.getByText('2D viewer').waitFor({ timeout: 120000 })
await mark('waitEnd')
await caption('Prediction done: preprocessing + 2.5D inference over the whole volume, pasted back into the original 240×240×155 grid.')
await moveToEl(page.locator('text=Done in').first())
await wait(4000)

// 4. 2D viewer
const canv = page.locator('canvas')
await page.waitForTimeout(1500)
await caption('Ground truth (left) vs model prediction (right) — WT yellow, TC red, ET blue.')
await moveToEl(canv.nth(1))
await wait(4500)
const slider = page.locator('input[type=range]').first()
await caption('Scroll through axial slices.')
await moveToEl(slider)
await slider.focus()
for (let i = 0; i < 18; i++) { await page.keyboard.press('ArrowLeft'); await wait(90) }
for (let i = 0; i < 30; i++) { await page.keyboard.press('ArrowRight'); await wait(90) }
for (let i = 0; i < 12; i++) { await page.keyboard.press('ArrowLeft'); await wait(90) }
await wait(800)
await caption('Switch MRI modality: T1, contrast-enhanced T1, T2, FLAIR.')
for (const m of ['T1', 'T1CE', 'T2', 'FLAIR']) await click(page.getByRole('button', { name: m, exact: true }), 1100)
await caption('Toggle regions and overlay opacity — here only tumor core and enhancing tumor.')
await click(page.getByLabel('WT'), 1300)
const op = page.locator('input[type=range]').nth(1)
await moveToEl(op); await op.focus()
for (let i = 0; i < 6; i++) { await page.keyboard.press('ArrowRight'); await wait(120) }
await wait(1200)
await click(page.getByLabel('WT'), 1000)
await caption('Zoom and pan (works on both panels, kept in sync).')
const plus = page.getByRole('button', { name: '+', exact: true })
await click(plus, 400); await click(plus, 400); await click(plus, 700)
const b = await moveToEl(canv.nth(1))
await page.mouse.down(); await moveTo(b.x + b.width / 2 + 70, b.y + b.height / 2 + 50, 20); await page.mouse.up()
await wait(1500)
await click(page.getByRole('button', { name: 'Reset' }), 900)
await caption('All four modalities side by side, with the predicted segmentation.')
await click(page.getByRole('button', { name: 'All modalities' }), 3500)
await caption('Other planes: coronal view.')
await click(page.getByRole('button', { name: 'coronal' }), 2800)
await click(page.getByRole('button', { name: 'sagittal' }), 2500)

// 5. 3D
await caption('3D view: marching-cubes surfaces of the predicted tumor regions (Plotly).')
await click(page.getByRole('button', { name: '3D tumor' }), 200)
await page.locator('.js-plotly-plot').waitFor({ timeout: 120000 })
await page.waitForFunction(() => document.querySelectorAll('.js-plotly-plot canvas').length > 0, null, { timeout: 120000 })
await wait(2000)
const plot = await page.locator('.js-plotly-plot').boundingBox()
const cx = plot.x + plot.width / 2, cy = plot.y + plot.height / 2
await moveTo(cx, cy, 15)
for (let i = 0; i < 3; i++) { await page.mouse.wheel(0, -120); await wait(250) }
await wait(1000)
await caption('Rotate the tumor in 3D — semi-transparent whole tumor around the core and enhancing rim.')
await moveTo(cx, cy)
await page.mouse.down(); await moveTo(cx + 380, cy + 40, 30); await page.mouse.up(); await wait(1200)
await page.mouse.down(); await moveTo(cx - 120, cy - 120, 30); await page.mouse.up(); await wait(1500)
await caption('Hide the whole tumor to look at the core (red) and enhancing tumor (blue).')
await click(page.locator('label').filter({ hasText: 'WT' }).locator('input'), 1500)
await moveTo(cx, cy)
await page.mouse.down(); await moveTo(cx + 300, cy - 30, 30); await page.mouse.up(); await wait(2500)
await click(page.locator('label').filter({ hasText: 'WT' }).locator('input'), 1200)
await caption('Compare against the ground-truth surfaces.')
await click(page.getByRole('button', { name: 'Ground truth' }), 200)
await wait(4500)

// 6. report
await caption('Evidence-grounded report: every statement is measured from the predicted masks — no diagnosis, grade or prognosis.')
await click(page.getByRole('button', { name: 'Report & stats' }), 200)
for (let k = 0; k < 8; k++) {
  if (await page.getByRole('heading', { name: 'Evidence-grounded report' }).isVisible()) break
  console.log('report tab retry', k)
  await page.getByRole('button', { name: 'Report & stats' }).evaluate((el) => el.click())
  await wait(3000)
}
await page.getByRole('heading', { name: 'Evidence-grounded report' }).waitFor({ timeout: 30000 })
await wait(2500)
await moveTo(500, 700, 30)
await wait(4000)
await page.mouse.wheel(0, 500); await wait(2500)
await moveTo(1400, 600, 30)
await caption('Volumes, slice ranges, connected components — and, when ground truth is supplied, Dice / IoU / HD95.')
await wait(5000)
await caption('')

// 7. results
await card(`<h2>Results · 72 held-out test patients (mean Dice)</h2>
  <table><tr><th>Experiment</th><th>WT</th><th>TC</th><th>ET</th><th>Mean</th></tr>
  ${row('E1', 'E1 · U-Net baseline')}${row('E2', 'E2 · Swin-UNet (Dice+BCE)')}${row('E3', 'E3 · Swin-UNet + Dice-Focal &nbsp;<span style="color:#38bdf8">(deployed)</span>')}
  ${row('E4', 'E4 · + Text-Spatial Attention (text)')}${row('E5', 'E5 · + attention, learned tokens (no text)')}</table>
  <div class="sub" style="margin-top:22px;font-size:24px">Per-patient 3D metrics in the original grid · deployed model chosen on the validation split, not on test</div>`, 9500)
await card(`<h2>What we learned</h2><ul>
  <li>Swin + Dice-Focal is the strongest single model (WT 0.903, TC 0.813) — gains over the U-Net are consistent but <b>not statistically significant</b> on 72 patients (paired bootstrap).</li>
  <li class="bad">Text-Spatial Attention with fixed region descriptions made results <b>significantly worse</b> — the model learned to ignore the text (&lt;0.5% of voxels change when the text is shuffled).</li>
  <li>Honest negative result: real gains need <b>patient-specific</b> reports (e.g. TextBraTS on official BraTS 2020).</li>
  <li>Full stack: FastAPI · React/TypeScript · Docker Compose · 48 automated tests.</li></ul>
  <div class="warn">Research prototype — predictions are not a medical diagnosis.</div>`, 11000)

await mark('end')
await cdp.send('Page.stopScreencast')
await wait(300)
fs.writeFileSync(path.join(OUT, 'frames.json'), JSON.stringify({ frames, marks }))
console.log('frames', frames.length, 'duration', (frames.at(-1).t - frames[0].t).toFixed(1), 's')
await browser.close()
