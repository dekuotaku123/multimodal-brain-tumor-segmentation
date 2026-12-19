import { lazy, Suspense, useEffect, useState } from 'react'
import { api, type Health, type ModelInfo, type PredictionResult, type Report } from './api'
import { ModalityPreview, ModelInfoPanel, ReportPanel, StatsPanel } from './components/ResultPanels'
import SliceViewer from './components/SliceViewer'
import UploadPanel from './components/UploadPanel'

const Mesh3D = lazy(() => import('./components/Mesh3D'))

type Tab = 'viewer' | '3d' | 'report'

export default function App() {
  const [health, setHealth] = useState<Health | null>(null)
  const [healthErr, setHealthErr] = useState<string | null>(null)
  const [info, setInfo] = useState<ModelInfo | null>(null)
  const [samples, setSamples] = useState<string[]>([])
  const [result, setResult] = useState<PredictionResult | null>(null)
  const [report, setReport] = useState<Report | null>(null)
  const [status, setStatus] = useState<{ busy: boolean; message: string; error?: boolean } | null>(null)
  const [tab, setTab] = useState<Tab>('viewer')
  const [jump, setJump] = useState<number | undefined>()

  useEffect(() => {
    api.health().then((h) => { setHealth(h); if (h.model_loaded) api.modelInfo().then(setInfo).catch(() => {}) })
      .catch((e) => setHealthErr(e.message))
    api.samples().then((s) => setSamples(s.samples)).catch(() => {})
  }, [])

  // restore a result from the URL hash (#<prediction_id>) so results are shareable/reloadable
  useEffect(() => {
    const id = window.location.hash.slice(1)
    if (/^[0-9a-f]{32}$/.test(id)) api.result(id).then(setResult).catch(() => {})
  }, [])

  useEffect(() => {
    if (!result) return
    window.location.hash = result.prediction_id
    setReport(null)
    api.report(result.prediction_id).then((r) => { setReport(r); setJump(r.region_statistics.WT.max_area_axial_slice) })
      .catch((e) => setStatus({ busy: false, message: `Report: ${e.message}`, error: true }))
  }, [result])

  const ok = health?.model_loaded
  return (
    <div className="min-h-screen">
      <header className="border-b border-slate-800 bg-slate-950/80 px-6 py-3">
        <div className="mx-auto flex max-w-[1500px] items-center justify-between">
          <div>
            <h1 className="text-lg font-semibold">Multimodal Brain Tumor Segmentation</h1>
            <p className="text-xs text-slate-400">Swin-Transformer encoder · U-Net decoder · Text-Spatial Attention · research prototype, not for clinical use</p>
          </div>
          <div className="flex items-center gap-2 text-sm">
            <span className={`h-2.5 w-2.5 rounded-full ${ok ? 'bg-emerald-400' : healthErr ? 'bg-red-500' : 'bg-amber-400'}`} />
            {ok ? `API ok · model on ${info?.device ?? '…'}` : healthErr ?? (health ? `Model not loaded: ${health.model_error}` : 'Connecting…')}
          </div>
        </div>
      </header>

      <main className="mx-auto grid max-w-[1500px] gap-6 p-6 lg:grid-cols-[360px_1fr]">
        <aside className="space-y-4">
          <UploadPanel samples={samples} disabled={!ok} onResult={(r) => { setResult(r); setTab('viewer') }} onStatus={setStatus} />
          {status && (
            <div className={`card text-sm ${status.error ? 'border-red-800 text-red-300' : 'text-slate-300'}`}>
              {status.busy && <span className="mr-2 inline-block h-3 w-3 animate-spin rounded-full border-2 border-cyan-400 border-t-transparent align-middle" />}
              {status.message}
            </div>)}
          <ModelInfoPanel info={info} />
        </aside>

        <section className="min-w-0 space-y-4">
          {!result ? (
            <div className="card flex h-96 flex-col items-center justify-center gap-2 text-center text-slate-400">
              <div className="text-lg text-slate-300">No prediction yet</div>
              <p className="max-w-md text-sm">Upload T1, T1ce, T2 and FLAIR NIfTI volumes (co-registered and skull-stripped, as in BraTS), or run a bundled held-out test case.</p>
            </div>
          ) : (
            <>
              <div className="flex items-center justify-between">
                <div className="text-sm text-slate-400">Prediction <span className="font-mono text-slate-300">{result.prediction_id.slice(0, 8)}</span> · {result.source}</div>
                <div className="flex gap-1">
                  {(['viewer', '3d', 'report'] as Tab[]).map((t) => (
                    <button key={t} className={tab === t ? 'btn-primary' : 'btn-ghost'} onClick={() => setTab(t)}>
                      {t === 'viewer' ? '2D viewer' : t === '3d' ? '3D tumor' : 'Report & stats'}</button>))}
                </div>
              </div>
              {tab === 'viewer' && <><SliceViewer key={result.prediction_id} result={result} initialSlice={jump} /><ModalityPreview result={result} /></>}
              {tab === '3d' && <Suspense fallback={<div className="card text-sm text-slate-400">Loading 3D viewer…</div>}><Mesh3D id={result.prediction_id} hasGt={result.has_ground_truth} /></Suspense>}
              {tab === 'report' && (
                <div className="grid gap-4 xl:grid-cols-2">
                  <ReportPanel report={report} onJump={(z) => { setJump(z); setTab('viewer') }} />
                  <StatsPanel result={result} report={report} />
                </div>)}
            </>
          )}
        </section>
      </main>
    </div>
  )
}
