export const API_BASE: string = import.meta.env.VITE_API_BASE ?? '/api'

export type Region = 'WT' | 'TC' | 'ET'
export const REGIONS: Region[] = ['WT', 'TC', 'ET']
export type Modality = 't1' | 't1ce' | 't2' | 'flair'
export const MODALITIES: Modality[] = ['t1', 't1ce', 't2', 'flair']
export type Axis = 'axial' | 'coronal' | 'sagittal'

export interface Health { status: string; model_loaded: boolean; model_error: string | null; cuda_available: boolean }

export interface ModelInfo {
  experiment: string
  model: Record<string, unknown>
  epoch: number
  best_val_dice: number
  device: string
  parameters: number
  input: string
  threshold: number
  checkpoint: string
  training_data: string
  disclaimer: string
}

export interface RegionMetric { dice: number; iou: number; precision: number; recall: number; specificity: number; hd95?: number }

export interface PredictionResult {
  prediction_id: string
  source: string
  meta: { orig_shape: [number, number, number]; spacing: number[]; orientation: string; case_id: string }
  timing: { preprocess_s: number; inference_s: number }
  has_ground_truth: boolean
  metrics: Record<Region, RegionMetric> | null
  model: { experiment: string; epoch: number; device: string }
  region_volumes_ml: Record<Region, number>
}

export interface RegionStats {
  voxels: number
  volume_ml: number
  connected_components?: number
  largest_component_fraction?: number
  axial_slice_range?: [number, number]
  max_area_axial_slice?: number
  max_axial_area_mm2?: number
  bounding_box_extent_mm?: number[]
  mean_probability_inside?: number
  'fraction_voxels_prob_gt_0.9'?: number
}

export interface Report {
  prediction_id: string
  generated_utc: string
  disclaimer: string
  input: { orig_shape: number[]; spacing_mm: number[]; orientation: string }
  region_statistics: Record<Region, RegionStats>
  proportions: Record<string, number | null>
  findings: string[]
  confidence_note: string
  ground_truth_comparison?: Record<Region, Partial<RegionMetric>>
}

export interface MeshData { x: number[]; y: number[]; z: number[]; i: number[]; j: number[]; k: number[]; n_faces: number; step: number }
export interface Meshes { shape: number[]; spacing: number[]; regions: Record<Region, MeshData | null> }

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  let r: Response
  try {
    r = await fetch(`${API_BASE}${path}`, init)
  } catch {
    throw new Error(`Cannot reach the backend at ${API_BASE}. Is the FastAPI server running?`)
  }
  if (!r.ok) {
    let msg = `${r.status} ${r.statusText}`
    try {
      const body = await r.json()
      if (body?.detail) msg = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail)
    } catch { /* non-JSON error */ }
    throw new Error(msg)
  }
  return r.json() as Promise<T>
}

export const api = {
  health: () => req<Health>('/health'),
  modelInfo: () => req<ModelInfo>('/model/info'),
  samples: () => req<{ samples: string[] }>('/samples'),
  predictSample: (name: string) => req<PredictionResult>(`/predict/sample/${encodeURIComponent(name)}`, { method: 'POST' }),
  predict: (form: FormData) => req<PredictionResult>('/predict', { method: 'POST', body: form }),
  result: (id: string) => req<PredictionResult>(`/results/${id}`),
  report: (id: string) => req<Report>(`/results/${id}/report`),
  meshes: (id: string, source: 'pred' | 'gt') => req<Meshes>(`/results/${id}/mesh?source=${source}`),
  sliceUrl: (id: string, layer: Modality | 'pred' | 'gt', axis: Axis, index: number) =>
    `${API_BASE}/results/${id}/slice/${layer}/${axis}/${index}.png`,
  downloadUrl: (id: string) => `${API_BASE}/results/${id}/download/prediction_seg.nii.gz`,
}

export const REGION_COLORS: Record<Region, [number, number, number]> = {
  WT: [250, 204, 21], // yellow
  TC: [239, 68, 68], // red
  ET: [56, 189, 248], // sky blue
}
