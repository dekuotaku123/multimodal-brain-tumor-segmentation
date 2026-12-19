import { useEffect, useRef, useState } from 'react'
import Plotly from 'plotly.js-dist-min'
import { api, REGION_COLORS, REGIONS, type Meshes, type Region } from '../api'

const OPACITY: Record<Region, number> = { WT: 0.18, TC: 0.45, ET: 0.9 }

export default function Mesh3D({ id, hasGt }: { id: string; hasGt: boolean }) {
  const ref = useRef<HTMLDivElement>(null)
  const [source, setSource] = useState<'pred' | 'gt'>('pred')
  const [data, setData] = useState<Meshes | null>(null)
  const [visible, setVisible] = useState<Record<Region, boolean>>({ WT: true, TC: true, ET: true })
  const [loading, setLoading] = useState(false)
  const [err, setErr] = useState<string | null>(null)

  useEffect(() => {
    let live = true
    setLoading(true); setErr(null)
    api.meshes(id, source).then((d) => live && setData(d)).catch((e) => live && setErr(e.message)).finally(() => live && setLoading(false))
    return () => { live = false }
  }, [id, source])

  useEffect(() => {
    const el = ref.current
    if (!el || !data) return
    const traces = REGIONS.filter((r) => visible[r] && data.regions[r]).map((r) => {
      const m = data.regions[r]!
      return {
        type: 'mesh3d' as const, name: r, x: m.x, y: m.y, z: m.z, i: m.i, j: m.j, k: m.k,
        color: `rgb(${REGION_COLORS[r].join(',')})`, opacity: OPACITY[r], flatshading: false,
        lighting: { ambient: 0.5, diffuse: 0.8, specular: 0.3, roughness: 0.5 }, showlegend: true, hoverinfo: 'name' as const,
      }
    })
    const [sx, sy, sz] = data.shape.map((s, i) => s * data.spacing[i])
    const layout = {
      paper_bgcolor: 'rgba(0,0,0,0)', margin: { l: 0, r: 0, t: 0, b: 0 }, height: 520,
      legend: { font: { color: '#cbd5e1' }, y: 0.9 },
      scene: {
        aspectmode: 'data' as const, bgcolor: '#020617',
        xaxis: { title: { text: 'x (mm)' }, range: [0, sx] as [number, number], color: '#64748b' },
        yaxis: { title: { text: 'y (mm)' }, range: [0, sy] as [number, number], color: '#64748b' },
        zaxis: { title: { text: 'z (mm)' }, range: [0, sz] as [number, number], color: '#64748b' },
      },
    }
    Plotly.react(el, traces, layout, { responsive: true, displaylogo: false })
  }, [data, visible])

  useEffect(() => () => { if (ref.current) Plotly.purge(ref.current) }, [])

  const empty = data && REGIONS.every((r) => !data.regions[r])
  return (
    <div className="card space-y-3">
      <div className="flex flex-wrap items-center gap-4">
        <div className="flex gap-1">
          <button className={source === 'pred' ? 'btn-primary' : 'btn-ghost'} onClick={() => setSource('pred')}>Prediction</button>
          <button disabled={!hasGt} className={source === 'gt' ? 'btn-primary' : 'btn-ghost'} onClick={() => setSource('gt')}>Ground truth</button>
        </div>
        {REGIONS.map((r) => (
          <label key={r} className="flex items-center gap-1 text-sm">
            <input type="checkbox" checked={visible[r]} onChange={(e) => setVisible({ ...visible, [r]: e.target.checked })} />
            <span className="inline-block h-3 w-3 rounded-sm" style={{ background: `rgb(${REGION_COLORS[r].join(',')})` }} />{r}
            {data?.regions[r] && <span className="text-xs text-slate-500">({data.regions[r]!.n_faces.toLocaleString()} faces)</span>}
          </label>))}
        {loading && <span className="text-sm text-slate-400">Extracting meshes…</span>}
      </div>
      {err && <div className="text-sm text-red-400">{err}</div>}
      {empty && <div className="text-sm text-slate-400">No tumor voxels in this segmentation — nothing to render.</div>}
      <div ref={ref} className="w-full" />
      <p className="text-xs text-slate-500">Marching-cubes surfaces of the actual segmentation masks (light Gaussian smoothing, downsampled grid to bound browser memory). Drag to rotate, scroll to zoom.</p>
    </div>
  )
}
