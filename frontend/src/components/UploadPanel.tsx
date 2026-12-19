import { useState } from 'react'
import { api, MODALITIES, type Modality, type PredictionResult } from '../api'

interface Props {
  samples: string[]
  disabled: boolean
  onResult: (r: PredictionResult) => void
  onStatus: (s: { busy: boolean; message: string; error?: boolean }) => void
}

export default function UploadPanel({ samples, disabled, onResult, onStatus }: Props) {
  const [mode, setMode] = useState<'separate' | '4d'>('separate')
  const [files, setFiles] = useState<Partial<Record<Modality, File>>>({})
  const [img4d, setImg4d] = useState<File | null>(null)
  const [label, setLabel] = useState<File | null>(null)
  const [conv, setConv] = useState<'brats' | 'msd'>('brats')
  const [sample, setSample] = useState('')
  const [busy, setBusy] = useState(false)

  const ready = mode === '4d' ? !!img4d : MODALITIES.every((m) => files[m])

  async function run(fn: () => Promise<PredictionResult>, what: string) {
    setBusy(true)
    onStatus({ busy: true, message: `${what}: uploading & running inference…` })
    const t0 = performance.now()
    try {
      const r = await fn()
      onStatus({ busy: false, message: `Done in ${((performance.now() - t0) / 1000).toFixed(1)} s (model inference ${r.timing.inference_s.toFixed(1)} s on ${r.model.device}).` })
      onResult(r)
    } catch (e) {
      onStatus({ busy: false, message: (e as Error).message, error: true })
    } finally {
      setBusy(false)
    }
  }

  function submit() {
    const fd = new FormData()
    if (mode === '4d' && img4d) fd.append('image4d', img4d)
    else MODALITIES.forEach((m) => fd.append(m, files[m]!))
    if (label) { fd.append('label', label); fd.append('label_convention', conv) }
    run(() => api.predict(fd), 'Upload')
  }

  const fileInput = (key: string, onChange: (f: File | null) => void, current?: File | null) => (
    <label className="flex items-center justify-between gap-2 rounded-lg border border-dashed border-slate-700 px-3 py-2 text-sm hover:border-cyan-600">
      <span className="font-medium">{key}</span>
      <span className="truncate text-xs text-slate-400">{current ? `${current.name} (${(current.size / 2 ** 20).toFixed(1)} MB)` : 'choose .nii / .nii.gz'}</span>
      <input type="file" accept=".nii,.gz" className="hidden" onChange={(e) => onChange(e.target.files?.[0] ?? null)} />
    </label>
  )

  return (
    <div className="card space-y-4">
      <h2 className="text-lg font-semibold">Run segmentation</h2>
      {samples.length > 0 && (
        <div className="space-y-2">
          <div className="label">Held-out test case (bundled)</div>
          <div className="flex gap-2">
            <select value={sample} onChange={(e) => setSample(e.target.value)} className="flex-1 rounded-lg border border-slate-700 bg-slate-900 px-2 py-1.5 text-sm">
              <option value="">Select a sample…</option>
              {samples.map((s) => <option key={s}>{s}</option>)}
            </select>
            <button className="btn-primary" disabled={!sample || busy || disabled} onClick={() => run(() => api.predictSample(sample), sample)}>Run</button>
          </div>
        </div>)}
      <div className="space-y-2">
        <div className="flex items-center justify-between">
          <div className="label">Upload MRI (co-registered, skull-stripped, BraTS-style)</div>
          <div className="flex gap-1">
            <button className={mode === 'separate' ? 'btn-primary' : 'btn-ghost'} onClick={() => setMode('separate')}>4 files</button>
            <button className={mode === '4d' ? 'btn-primary' : 'btn-ghost'} onClick={() => setMode('4d')}>One 4D file</button>
          </div>
        </div>
        {mode === 'separate'
          ? MODALITIES.map((m) => <div key={m}>{fileInput(m.toUpperCase(), (f) => setFiles({ ...files, [m]: f ?? undefined }), files[m])}</div>)
          : fileInput('4D (FLAIR,T1,T1ce,T2)', setImg4d, img4d)}
        {fileInput('Ground truth (optional)', setLabel, label)}
        {label && (
          <label className="flex items-center gap-2 text-xs text-slate-400">Label convention
            <select value={conv} onChange={(e) => setConv(e.target.value as 'brats' | 'msd')} className="rounded border border-slate-700 bg-slate-900 px-1 py-0.5">
              <option value="brats">BraTS (1 NCR, 2 ED, 4 ET)</option>
              <option value="msd">MSD (1 ED, 2 NET, 3 ET)</option>
            </select>
          </label>)}
        <button className="btn-primary w-full" disabled={!ready || busy || disabled} onClick={submit}>{busy ? 'Running…' : 'Upload & segment'}</button>
      </div>
    </div>
  )
}
