import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { api, MODALITIES, REGION_COLORS, REGIONS, type Axis, type Modality, type PredictionResult, type Region } from '../api'

type Layer = 'pred' | 'gt'
const AXIS_DIM: Record<Axis, number> = { sagittal: 0, coronal: 1, axial: 2 }

async function loadBitmap(url: string): Promise<ImageBitmap> {
  const r = await fetch(url)
  if (!r.ok) throw new Error(`slice ${r.status}`)
  return createImageBitmap(await r.blob())
}

/** Label PNG (pixel = BraTS label 0/1/2/4) -> RGBA overlay honouring region toggles. */
function colorize(bmp: ImageBitmap, visible: Record<Region, boolean>, opacity: number): ImageData {
  const c = new OffscreenCanvas(bmp.width, bmp.height)
  const ctx = c.getContext('2d')!
  ctx.drawImage(bmp, 0, 0)
  const img = ctx.getImageData(0, 0, bmp.width, bmp.height)
  const d = img.data
  const a = Math.round(opacity * 255)
  for (let p = 0; p < d.length; p += 4) {
    const v = d[p]
    let col: [number, number, number] | null = null
    if (visible.WT && (v === 1 || v === 2 || v === 4)) col = REGION_COLORS.WT
    if (visible.TC && (v === 1 || v === 4)) col = REGION_COLORS.TC
    if (visible.ET && v === 4) col = REGION_COLORS.ET
    if (col) { d[p] = col[0]; d[p + 1] = col[1]; d[p + 2] = col[2]; d[p + 3] = a } else d[p + 3] = 0
  }
  return img
}

interface PanelProps {
  id: string; modality: Modality; axis: Axis; index: number; overlay: Layer | null
  visible: Record<Region, boolean>; opacity: number; zoom: number; pan: [number, number]
  title: string; onWheel: (e: React.WheelEvent) => void; onDrag: (dx: number, dy: number) => void
}

function Panel({ id, modality, axis, index, overlay, visible, opacity, zoom, pan, title, onWheel, onDrag }: PanelProps) {
  const ref = useRef<HTMLCanvasElement>(null)
  const drag = useRef<[number, number] | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [base, setBase] = useState<ImageBitmap | null>(null)
  const [label, setLabel] = useState<ImageBitmap | null>(null)

  useEffect(() => {
    let live = true
    loadBitmap(api.sliceUrl(id, modality, axis, index)).then((b) => live && setBase(b)).catch((e) => live && setErr(String(e)))
    return () => { live = false }
  }, [id, modality, axis, index])
  useEffect(() => {
    let live = true
    if (!overlay) { setLabel(null); return }
    loadBitmap(api.sliceUrl(id, overlay, axis, index)).then((b) => live && setLabel(b)).catch(() => live && setLabel(null))
    return () => { live = false }
  }, [id, overlay, axis, index])

  const overlayImg = useMemo(() => (label ? colorize(label, visible, opacity) : null), [label, visible, opacity])

  useEffect(() => {
    const cv = ref.current
    if (!cv || !base) return
    const ctx = cv.getContext('2d')!
    const S = cv.width
    ctx.fillStyle = '#000'; ctx.fillRect(0, 0, S, S)
    ctx.imageSmoothingEnabled = false
    const scale = (S / Math.max(base.width, base.height)) * zoom
    const w = base.width * scale, h = base.height * scale
    const x = (S - w) / 2 + pan[0], y = (S - h) / 2 + pan[1]
    ctx.drawImage(base, x, y, w, h)
    if (overlayImg) {
      const tmp = new OffscreenCanvas(overlayImg.width, overlayImg.height)
      tmp.getContext('2d')!.putImageData(overlayImg, 0, 0)
      ctx.drawImage(tmp, x, y, w, h)
    }
  }, [base, overlayImg, zoom, pan])

  return (
    <div className="flex flex-col items-center gap-1">
      <div className="label">{title}</div>
      <canvas
        ref={ref} width={384} height={384}
        className="aspect-square w-full max-w-[384px] cursor-grab rounded-lg border border-slate-800 active:cursor-grabbing"
        onWheel={onWheel}
        onMouseDown={(e) => { drag.current = [e.clientX, e.clientY] }}
        onMouseMove={(e) => {
          if (!drag.current) return
          onDrag(e.clientX - drag.current[0], e.clientY - drag.current[1]); drag.current = [e.clientX, e.clientY]
        }}
        onMouseUp={() => { drag.current = null }} onMouseLeave={() => { drag.current = null }}
      />
      {err && <div className="text-xs text-red-400">{err}</div>}
    </div>
  )
}

export default function SliceViewer({ result, initialSlice }: { result: PredictionResult; initialSlice?: number }) {
  const shape = result.meta.orig_shape
  const [modality, setModality] = useState<Modality>('flair')
  const [axis, setAxis] = useState<Axis>('axial')
  const [index, setIndex] = useState(initialSlice ?? Math.floor(shape[2] / 2))
  const [overlay, setOverlay] = useState<Layer | null>('pred')
  const [visible, setVisible] = useState<Record<Region, boolean>>({ WT: true, TC: true, ET: true })
  const [opacity, setOpacity] = useState(0.5)
  const [zoom, setZoom] = useState(1)
  const [pan, setPan] = useState<[number, number]>([0, 0])
  const [mode, setMode] = useState<'single' | 'gt-vs-pred' | 'modalities'>(result.has_ground_truth ? 'gt-vs-pred' : 'single')
  const maxIdx = shape[AXIS_DIM[axis]] - 1

  useEffect(() => { if (initialSlice !== undefined) { setAxis('axial'); setIndex(initialSlice) } }, [initialSlice])
  useEffect(() => { setIndex((i) => Math.min(i, maxIdx)) }, [maxIdx])

  const onWheel = useCallback((e: React.WheelEvent) => {
    if (e.ctrlKey || e.shiftKey) setZoom((z) => Math.min(8, Math.max(1, z * (e.deltaY < 0 ? 1.15 : 1 / 1.15))))
    else setIndex((i) => Math.min(maxIdx, Math.max(0, i + (e.deltaY < 0 ? 1 : -1))))
  }, [maxIdx])
  const onDrag = useCallback((dx: number, dy: number) => setPan(([x, y]) => [x + dx, y + dy]), [])

  const common = { id: result.prediction_id, axis, index, visible, opacity, zoom, pan, onWheel, onDrag }
  return (
    <div className="card space-y-4">
      <div className="flex flex-wrap items-end gap-4">
        <div>
          <div className="label mb-1">View</div>
          <div className="flex gap-1">
            {(['single', 'gt-vs-pred', 'modalities'] as const).map((m) => (
              <button key={m} disabled={m === 'gt-vs-pred' && !result.has_ground_truth}
                className={mode === m ? 'btn-primary' : 'btn-ghost'} onClick={() => setMode(m)}>
                {m === 'single' ? 'Single' : m === 'gt-vs-pred' ? 'GT vs Prediction' : 'All modalities'}
              </button>))}
          </div>
        </div>
        {mode !== 'modalities' && (
          <div>
            <div className="label mb-1">Modality</div>
            <div className="flex gap-1">
              {MODALITIES.map((m) => (
                <button key={m} className={modality === m ? 'btn-primary' : 'btn-ghost'} onClick={() => setModality(m)}>{m.toUpperCase()}</button>))}
            </div>
          </div>)}
        <div>
          <div className="label mb-1">Plane</div>
          <div className="flex gap-1">
            {(['axial', 'coronal', 'sagittal'] as Axis[]).map((a) => (
              <button key={a} className={axis === a ? 'btn-primary' : 'btn-ghost'}
                onClick={() => { setAxis(a); setIndex(Math.floor(shape[AXIS_DIM[a]] / 2)) }}>{a}</button>))}
          </div>
        </div>
        {mode !== 'gt-vs-pred' && (
          <div>
            <div className="label mb-1">Overlay</div>
            <div className="flex gap-1">
              <button className={overlay === null ? 'btn-primary' : 'btn-ghost'} onClick={() => setOverlay(null)}>None</button>
              <button className={overlay === 'pred' ? 'btn-primary' : 'btn-ghost'} onClick={() => setOverlay('pred')}>Prediction</button>
              <button disabled={!result.has_ground_truth} className={overlay === 'gt' ? 'btn-primary' : 'btn-ghost'} onClick={() => setOverlay('gt')}>Ground truth</button>
            </div>
          </div>)}
      </div>

      <div className="flex flex-wrap items-center gap-6">
        <label className="flex items-center gap-2 text-sm">
          <span className="label">Slice</span>
          <input type="range" min={0} max={maxIdx} value={index} onChange={(e) => setIndex(+e.target.value)} className="w-56 accent-cyan-500" />
          <span className="w-16 tabular-nums">{index}/{maxIdx}</span>
        </label>
        <label className="flex items-center gap-2 text-sm">
          <span className="label">Opacity</span>
          <input type="range" min={0} max={1} step={0.05} value={opacity} onChange={(e) => setOpacity(+e.target.value)} className="w-32 accent-cyan-500" />
        </label>
        <div className="flex items-center gap-3">
          {REGIONS.map((r) => (
            <label key={r} className="flex items-center gap-1 text-sm">
              <input type="checkbox" checked={visible[r]} onChange={(e) => setVisible({ ...visible, [r]: e.target.checked })} />
              <span className="inline-block h-3 w-3 rounded-sm" style={{ background: `rgb(${REGION_COLORS[r].join(',')})` }} />{r}
            </label>))}
        </div>
        <div className="flex items-center gap-1 text-sm">
          <span className="label">Zoom</span>
          <button className="btn-ghost" onClick={() => setZoom((z) => Math.max(1, z / 1.25))}>−</button>
          <span className="w-10 text-center tabular-nums">{zoom.toFixed(1)}×</span>
          <button className="btn-ghost" onClick={() => setZoom((z) => Math.min(8, z * 1.25))}>+</button>
          <button className="btn-ghost" onClick={() => { setZoom(1); setPan([0, 0]) }}>Reset</button>
        </div>
      </div>

      <div className={`grid gap-4 ${mode === 'single' ? 'grid-cols-1' : mode === 'gt-vs-pred' ? 'md:grid-cols-2' : 'grid-cols-2 xl:grid-cols-4'}`}>
        {mode === 'single' && <Panel {...common} modality={modality} overlay={overlay} title={`${modality.toUpperCase()} · ${overlay ?? 'no overlay'}`} />}
        {mode === 'gt-vs-pred' && <>
          <Panel {...common} modality={modality} overlay="gt" title="Ground truth" />
          <Panel {...common} modality={modality} overlay="pred" title="Prediction" />
        </>}
        {mode === 'modalities' && MODALITIES.map((m) => <Panel key={m} {...common} modality={m} overlay={overlay} title={m.toUpperCase()} />)}
      </div>
      <p className="text-xs text-slate-500">Scroll to change slice · Ctrl/Shift+scroll to zoom · drag to pan. Overlays are WT (edema+core) yellow, TC red, ET blue (inner regions drawn on top).</p>
    </div>
  )
}
