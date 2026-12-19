import { API_BASE, api, MODALITIES, REGION_COLORS, REGIONS, type ModelInfo, type PredictionResult, type Report } from '../api'

const fmt = (v: number | undefined | null, d = 3) => (v === undefined || v === null ? '—' : v.toFixed(d))

export function StatsPanel({ result, report }: { result: PredictionResult; report: Report | null }) {
  const wt = result.region_volumes_ml.WT
  return (
    <div className="card space-y-4">
      <h3 className="font-semibold">Prediction statistics</h3>
      <div className="grid grid-cols-3 gap-3">
        {REGIONS.map((r) => (
          <div key={r} className="rounded-lg border border-slate-800 p-3">
            <div className="flex items-center gap-2 text-xs text-slate-400">
              <span className="h-2.5 w-2.5 rounded-sm" style={{ background: `rgb(${REGION_COLORS[r].join(',')})` }} />{r} volume
            </div>
            <div className="text-2xl font-semibold tabular-nums">{result.region_volumes_ml[r].toFixed(1)}<span className="ml-1 text-sm text-slate-400">mL</span></div>
            {r !== 'WT' && wt > 0 && <div className="text-xs text-slate-500">{((100 * result.region_volumes_ml[r]) / wt).toFixed(1)}% of WT</div>}
          </div>))}
      </div>
      {report && (
        <table className="w-full text-sm">
          <thead className="text-left text-xs text-slate-400"><tr><th>Region</th><th>Voxels</th><th>Axial range</th><th>Components</th><th>Mean prob.</th></tr></thead>
          <tbody>
            {REGIONS.map((r) => {
              const s = report.region_statistics[r]
              return (<tr key={r} className="border-t border-slate-800">
                <td className="py-1">{r}</td><td className="tabular-nums">{s.voxels.toLocaleString()}</td>
                <td>{s.axial_slice_range ? `${s.axial_slice_range[0]}–${s.axial_slice_range[1]}` : '—'}</td>
                <td>{s.connected_components ?? '—'}</td><td>{fmt(s.mean_probability_inside)}</td></tr>)
            })}
          </tbody>
        </table>)}
      {result.metrics && (
        <div>
          <div className="label mb-1">Against supplied ground truth</div>
          <table className="w-full text-sm">
            <thead className="text-left text-xs text-slate-400"><tr><th>Region</th><th>Dice</th><th>IoU</th><th>Precision</th><th>Recall</th><th>HD95 (mm)</th></tr></thead>
            <tbody>
              {REGIONS.map((r) => { const m = result.metrics![r]; return (
                <tr key={r} className="border-t border-slate-800"><td className="py-1">{r}</td><td>{fmt(m.dice)}</td><td>{fmt(m.iou)}</td>
                  <td>{fmt(m.precision)}</td><td>{fmt(m.recall)}</td><td>{fmt(m.hd95, 1)}</td></tr>) })}
            </tbody>
          </table>
        </div>)}
      <div className="flex flex-wrap gap-3 text-xs text-slate-500">
        <span>Preprocess {result.timing.preprocess_s.toFixed(2)} s</span>
        <span>Inference {result.timing.inference_s.toFixed(2)} s ({result.model.device})</span>
        <span>Grid {result.meta.orig_shape.join('×')} @ {result.meta.spacing.join('×')} mm ({result.meta.orientation})</span>
        <a className="text-cyan-400 hover:underline" href={api.downloadUrl(result.prediction_id)}>Download segmentation (NIfTI)</a>
      </div>
    </div>
  )
}

export function ReportPanel({ report, onJump }: { report: Report | null; onJump: (z: number) => void }) {
  if (!report) return <div className="card text-sm text-slate-400">Loading report…</div>
  const wt = report.region_statistics.WT
  return (
    <div className="card space-y-3">
      <div className="flex items-center justify-between">
        <h3 className="font-semibold">Evidence-grounded report</h3>
        <a className="btn-ghost" href={`${API_BASE}/results/${report.prediction_id}/report?format=md`} target="_blank" rel="noreferrer">Markdown</a>
      </div>
      <div className="rounded-lg border border-amber-700/60 bg-amber-950/40 p-3 text-xs text-amber-200">{report.disclaimer}</div>
      <ul className="list-disc space-y-1 pl-5 text-sm">
        {report.findings.map((f, i) => <li key={i}>{f}</li>)}
      </ul>
      {wt.max_area_axial_slice !== undefined && (
        <button className="btn-ghost" onClick={() => onJump(wt.max_area_axial_slice!)}>Show largest WT cross-section (axial {wt.max_area_axial_slice})</button>)}
      {Object.keys(report.proportions).length > 0 && (
        <div className="grid grid-cols-2 gap-2 text-xs text-slate-400 md:grid-cols-4">
          {Object.entries(report.proportions).map(([k, v]) => <div key={k}><div>{k.replaceAll('_', ' ')}</div><div className="text-sm text-slate-200">{v === null ? '—' : v}</div></div>)}
        </div>)}
      <p className="text-xs italic text-slate-500">{report.confidence_note}</p>
    </div>
  )
}

export function ModalityPreview({ result }: { result: PredictionResult }) {
  const z = Math.floor(result.meta.orig_shape[2] / 2)
  return (
    <div className="card">
      <h3 className="mb-2 font-semibold">Modality preview <span className="text-xs font-normal text-slate-500">(axial {z})</span></h3>
      <div className="grid grid-cols-4 gap-2">
        {MODALITIES.map((m) => (
          <figure key={m} className="text-center">
            <img src={api.sliceUrl(result.prediction_id, m, 'axial', z)} alt={m} className="w-full rounded border border-slate-800 [image-rendering:pixelated]" />
            <figcaption className="mt-1 text-xs text-slate-400">{m.toUpperCase()}</figcaption>
          </figure>))}
      </div>
    </div>
  )
}

export function ModelInfoPanel({ info }: { info: ModelInfo | null }) {
  if (!info) return null
  return (
    <div className="card space-y-1 text-sm">
      <h3 className="mb-1 font-semibold">Model</h3>
      <div><span className="text-slate-400">Experiment:</span> {info.experiment}</div>
      <div><span className="text-slate-400">Architecture:</span> {String(info.model.name)}{info.model.tsa ? ` + TSA(${String(info.model.tsa)})` : ''}</div>
      <div><span className="text-slate-400">Parameters:</span> {(info.parameters / 1e6).toFixed(2)} M</div>
      <div><span className="text-slate-400">Input:</span> {info.input}</div>
      <div><span className="text-slate-400">Checkpoint epoch:</span> {info.epoch} · val mean Dice {fmt(info.best_val_dice)}</div>
      <div><span className="text-slate-400">Device:</span> {info.device}</div>
      <div><span className="text-slate-400">Training data:</span> {info.training_data}</div>
      <div className="pt-1 text-xs text-amber-300/80">{info.disclaimer}</div>
    </div>
  )
}
