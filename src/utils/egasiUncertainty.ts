import type {
  AbnormalityFinding,
  AlgorithmExecutionState,
  AlgorithmRuntimeAvailability,
  DetectedConflict,
  FindingUncertaintyDetail,
  MultimodalSource,
  QualitativeEvidenceState,
  SingleAlgorithmExecutionResult,
  UncertaintyAlgorithmId,
  UncertaintyAnalysisResponse,
  UncertaintyBand,
  UncertaintyGridHeatmap,
} from '../types/medical';
import { EGASI_REGISTRY_VERSION, migrateAlgorithmId } from './egasiRegistry';

export interface UncertaintyAlgorithmMeta {
  algorithmId: UncertaintyAlgorithmId;
  legacyId?: string;
  name: string;
  engine: string;
  availability: AlgorithmRuntimeAvailability;
  limitations: string;
}

export const EGASI_UNCERTAINTY_ALGORITHMS: UncertaintyAlgorithmMeta[] = [
  // Engine 2: 3D Uncertainty Mapping (A06 - A10)
  {
    algorithmId: 'A06',
    name: 'Monte Carlo Dropout',
    engine: '3D Uncertainty Mapping',
    availability: 'partially_operational',
    limitations: 'Variance/MI aggregation ready on genuine passes [T>=2]; live CNN dropout requires PyTorch & weights.',
  },
  {
    algorithmId: 'A07',
    name: 'Deep Ensembles',
    engine: '3D Uncertainty Mapping',
    availability: 'partially_operational',
    limitations: 'Ensemble JSD/variance ready on M>=2 passes; live checkpoints require trained models.',
  },
  {
    algorithmId: 'A08',
    name: 'Shannon Entropy',
    engine: '3D Uncertainty Mapping',
    availability: 'operational',
    limitations: 'Requires valid model probability distributions; never treats pixel brightness as probability.',
  },
  {
    algorithmId: 'A09',
    name: 'Test-Time Augmentation',
    engine: '3D Uncertainty Mapping',
    availability: 'partially_operational',
    limitations: 'Consensus/variance ready on genuine augmented predictions [K>=2]; live CNN TTA requires weights.',
  },
  {
    algorithmId: 'A10',
    name: 'Voxel-Wise Uncertainty Heatmap',
    engine: '3D Uncertainty Mapping',
    availability: 'partially_operational',
    limitations: 'Returns unavailable when model probability tensors are absent; never displays 2D image luminance as 3D uncertainty.',
  },

  // Additional Uncertainty & Validation Techniques (A26 - A40; migrated from legacy A11 - A25)
  {
    algorithmId: 'A26',
    legacyId: 'A11',
    name: 'Bayesian Uncertainty Estimation',
    engine: 'Additional Uncertainty & Validation Techniques',
    availability: 'partially_operational',
    limitations: 'Dirichlet conjugate posterior requires explicit evidence count vectors; never synthesized from confidence.',
  },
  {
    algorithmId: 'A27',
    legacyId: 'A12',
    name: 'Aleatoric Uncertainty Estimation',
    engine: 'Additional Uncertainty & Validation Techniques',
    availability: 'partially_operational',
    limitations: 'Isolates irreducible data noise when valid probability distributions exist.',
  },
  {
    algorithmId: 'A28',
    legacyId: 'A13',
    name: 'Epistemic Uncertainty Estimation',
    engine: 'Additional Uncertainty & Validation Techniques',
    availability: 'partially_operational',
    limitations: 'Requires >= 2 stochastic or ensemble passes for Mutual Information.',
  },
  {
    algorithmId: 'A29',
    legacyId: 'A14',
    name: 'Predictive Variance Mapping',
    engine: 'Additional Uncertainty & Validation Techniques',
    availability: 'partially_operational',
    limitations: 'Total variance decomposition requires >= 2 probability passes.',
  },
  {
    algorithmId: 'A30',
    legacyId: 'A15',
    name: 'Uncertainty Calibration Analysis',
    engine: 'Additional Uncertainty & Validation Techniques',
    availability: 'partially_operational',
    limitations: 'ECE/MCE/Brier require paired ground-truth labels; reports unknown otherwise.',
  },
  {
    algorithmId: 'A31',
    legacyId: 'A16',
    name: 'Multi-Scale Uncertainty Analysis',
    engine: 'Additional Uncertainty & Validation Techniques',
    availability: 'partially_operational',
    limitations: '1x/2x/4x pyramid pooling requires >= 4x4 model-derived probability grid.',
  },
  {
    algorithmId: 'A32',
    legacyId: 'A17',
    name: 'Boundary Uncertainty Detection',
    engine: 'Additional Uncertainty & Validation Techniques',
    availability: 'partially_operational',
    limitations: 'Spatial gradient ambiguity requires >= 3x3 segmentation probability grid.',
  },
  {
    algorithmId: 'A33',
    legacyId: 'A18',
    name: 'Anatomical Region-Wise Uncertainty',
    engine: 'Additional Uncertainty & Validation Techniques',
    availability: 'operational',
    limitations: 'Emits qualitative evidence states when model probability tensors are absent.',
  },
  {
    algorithmId: 'A34',
    legacyId: 'A19',
    name: 'Cross-Modal Uncertainty Fusion',
    engine: 'Additional Uncertainty & Validation Techniques',
    availability: 'partially_operational',
    limitations: 'Requires explicit positive measured variances; never assumes variance by modality.',
  },
  {
    algorithmId: 'A35',
    legacyId: 'A20',
    name: 'Uncertainty-Aware Segmentation Refinement',
    engine: 'Additional Uncertainty & Validation Techniques',
    availability: 'partially_operational',
    limitations: 'Requires paired probability & uncertainty grids.',
  },
  {
    algorithmId: 'A36',
    legacyId: 'A21',
    name: 'Uncertainty-Guided Active Learning',
    engine: 'Additional Uncertainty & Validation Techniques',
    availability: 'operational',
    limitations: 'Prioritizes regions/findings for specialist inspection; no runtime weight retraining.',
  },
  {
    algorithmId: 'A37',
    legacyId: 'A22',
    name: 'Out-of-Distribution Detection',
    engine: 'Additional Uncertainty & Validation Techniques',
    availability: 'partially_operational',
    limitations: 'Structural checks only unless caller supplies validated reference baseline stats.',
  },
  {
    algorithmId: 'A38',
    legacyId: 'A23',
    name: 'Conformal Prediction',
    engine: 'Additional Uncertainty & Validation Techniques',
    availability: 'partially_operational',
    limitations: 'Finite-sample guarantee requires held-out calibration scores & verified exchangeability.',
  },
  {
    algorithmId: 'A39',
    legacyId: 'A24',
    name: 'Uncertainty-Aware Evidence Fusion',
    engine: 'Additional Uncertainty & Validation Techniques',
    availability: 'operational',
    limitations: 'Emits null evidenceWeight when numeric uncertainty is unavailable; flags conflicts for review.',
  },
  {
    algorithmId: 'A40',
    legacyId: 'A25',
    name: 'Uncertainty-Driven Explainable AI',
    engine: 'Additional Uncertainty & Validation Techniques',
    availability: 'operational',
    limitations: 'Separates uncertainty/missing-data indicators from disease severity.',
  },
];

const VALID_UNCERTAINTY_IDS = new Set<string>(EGASI_UNCERTAINTY_ALGORITHMS.map((a) => a.algorithmId));
const EPS = 1e-12;

export function resolveUncertaintyAlgorithmId(id?: string | null, registryVersion?: string | null): UncertaintyAlgorithmId {
  const migrated = migrateAlgorithmId(id || 'A10', registryVersion);
  return (VALID_UNCERTAINTY_IDS.has(migrated) ? migrated : 'A10') as UncertaintyAlgorithmId;
}

export function uncertaintyToBand(value: number | null | undefined): UncertaintyBand {
  if (value === null || value === undefined || Number.isNaN(value)) return 'unknown';
  const v = Math.max(0, Math.min(1, value));
  if (v < 0.33) return 'low';
  if (v < 0.67) return 'intermediate';
  return 'high';
}

export function uncertaintyToRgba(
  value: number | null | undefined,
  alpha = 0.85
): [number, number, number, number] {
  const a = Math.max(0, Math.min(255, Math.round(alpha * 255)));
  if (value === null || value === undefined || Number.isNaN(value)) {
    return [128, 128, 128, a]; // Grey = Unknown / Unavailable
  }
  const v = Math.max(0, Math.min(1, value));
  if (v < 0.33) {
    const t = v / 0.33;
    return [
      Math.round(37 + t * (56 - 37)),
      Math.round(99 + t * (189 - 99)),
      Math.round(235 + t * (248 - 235)),
      a,
    ];
  }
  if (v < 0.67) {
    const t = (v - 0.33) / 0.34;
    return [
      Math.round(56 + t * (250 - 56)),
      Math.round(189 + t * (204 - 189)),
      Math.round(248 + t * (21 - 248)),
      a,
    ];
  }
  const t = (v - 0.67) / 0.33;
  return [
    Math.round(250 + t * (239 - 250)),
    Math.round(204 + t * (68 - 204)),
    Math.round(21 + t * (68 - 21)),
    a,
  ];
}

function normalizeDist(probs: number[]): number[] {
  const cleaned = probs.map((p) => Math.max(0, Number(p) || 0));
  const sum = cleaned.reduce((acc, v) => acc + v, 0);
  if (sum <= EPS) {
    return cleaned.length > 0 ? cleaned.map(() => 1 / cleaned.length) : [];
  }
  return cleaned.map((v) => v / sum);
}

function expandBinaryIfScalar(val: number | number[]): number[] {
  if (typeof val === 'number') {
    const p = Math.max(0, Math.min(1, val));
    return [p, 1 - p];
  }
  if (val.length === 1) {
    const p = Math.max(0, Math.min(1, val[0]));
    return [p, 1 - p];
  }
  return normalizeDist(val);
}

export function computeShannonEntropy(probs: number[] | number, normalized = true): number {
  const dist = expandBinaryIfScalar(probs);
  const k = dist.length;
  if (k <= 1) return 0;
  let h = 0;
  for (const p of dist) {
    if (p > EPS) h -= p * Math.log(p);
  }
  return normalized ? Math.max(0, Math.min(1, h / Math.log(k))) : h;
}

export function computeMonteCarloPassesStats(
  passes?: Array<Array<number | number[]>>
): {
  status: AlgorithmExecutionState;
  variances: number[];
  epistemicMI: number[];
  aleatoric: number[];
  meanUncertainty: number | null;
} {
  if (!passes || passes.length < 2 || passes[0].length === 0) {
    return {
      status: 'unavailable',
      variances: [],
      epistemicMI: [],
      aleatoric: [],
      meanUncertainty: null,
    };
  }
  const T = passes.length;
  const N = passes[0].length;
  if (passes.some((p) => p.length !== N)) {
    return { status: 'error', variances: [], epistemicMI: [], aleatoric: [], meanUncertainty: null };
  }

  const variances: number[] = [];
  const epistemicMI: number[] = [];
  const aleatoric: number[] = [];

  for (let i = 0; i < N; i++) {
    const dists = passes.map((p) => expandBinaryIfScalar(p[i]));
    const C = dists[0].length;
    const meanC = Array.from({ length: C }, (_, c) => dists.reduce((s, d) => s + d[c], 0) / T);
    const varItem =
      meanC.reduce((acc, m, c) => acc + dists.reduce((s, d) => s + (d[c] - m) ** 2, 0) / T, 0) /
      Math.max(1, C);
    const hMean = computeShannonEntropy(meanC, true);
    const eH = dists.reduce((s, d) => s + computeShannonEntropy(d, true), 0) / T;
    variances.push(Number(varItem.toFixed(6)));
    aleatoric.push(Number(eH.toFixed(6)));
    epistemicMI.push(Number(Math.max(0, hMean - eH).toFixed(6)));
  }

  const meanVar = variances.reduce((a, b) => a + b, 0) / variances.length;
  const meanEp = epistemicMI.reduce((a, b) => a + b, 0) / epistemicMI.length;
  return {
    status: 'completed',
    variances,
    epistemicMI,
    aleatoric,
    meanUncertainty: Number(Math.min(1, Math.sqrt(meanVar) * 2.0 + meanEp * 0.5).toFixed(6)),
  };
}

export function computeCalibrationMetrics(
  probs?: number[],
  labels?: number[],
  numBins = 10
): {
  status: AlgorithmExecutionState;
  calibrationStatus: 'calibrated' | 'uncalibrated' | 'unknown';
  ece: number | null;
  mce: number | null;
  brierScore: number | null;
} {
  if (!probs || !labels || probs.length === 0 || probs.length !== labels.length) {
    return { status: 'unavailable', calibrationStatus: 'unknown', ece: null, mce: null, brierScore: null };
  }
  const n = probs.length;
  const buckets: Array<Array<{ p: number; y: number }>> = Array.from({ length: numBins }, () => []);
  let brier = 0;
  for (let i = 0; i < n; i++) {
    const p = Math.max(1e-7, Math.min(1 - 1e-7, Number(probs[i])));
    const y = Number(labels[i]) > 0 ? 1 : 0;
    brier += (p - y) ** 2;
    const bIdx = Math.min(numBins - 1, Math.floor(p * numBins));
    buckets[bIdx].push({ p, y });
  }
  let ece = 0;
  let mce = 0;
  for (const b of buckets) {
    if (b.length === 0) continue;
    const avgC = b.reduce((s, x) => s + x.p, 0) / b.length;
    const avgA = b.reduce((s, x) => s + x.y, 0) / b.length;
    const gap = Math.abs(avgA - avgC);
    ece += (b.length / n) * gap;
    mce = Math.max(mce, gap);
  }
  return {
    status: 'completed',
    calibrationStatus: ece <= 0.08 ? 'calibrated' : 'uncalibrated',
    ece: Number(ece.toFixed(6)),
    mce: Number(mce.toFixed(6)),
    brierScore: Number((brier / n).toFixed(6)),
  };
}

export function computeBoundaryGrid(
  probGrid: Array<number | null>,
  width: number,
  height: number
): { values: Array<number | null>; mean: number | null; max: number | null; boundaryFraction: number | null } {
  if (!probGrid.length || width < 3 || height < 3 || probGrid.length !== width * height) {
    return { values: [], mean: null, max: null, boundaryFraction: null };
  }
  const out: Array<number | null> = new Array(width * height).fill(null);
  let sum = 0;
  let count = 0;
  let maxV = 0;
  let highCount = 0;
  for (let y = 0; y < height; y++) {
    const ym = Math.max(0, y - 1);
    const yp = Math.min(height - 1, y + 1);
    for (let x = 0; x < width; x++) {
      const xm = Math.max(0, x - 1);
      const xp = Math.min(width - 1, x + 1);
      const c = probGrid[y * width + x];
      const l = probGrid[y * width + xm];
      const r = probGrid[y * width + xp];
      const u = probGrid[ym * width + x];
      const d = probGrid[yp * width + x];
      if (c === null || l === null || r === null || u === null || d === null) continue;
      const gx = 0.5 * (r - l);
      const gy = 0.5 * (d - u);
      const gradMag = Math.min(1, Math.hypot(gx, gy) * 2.2);
      const prox = 1 - Math.abs(2 * Math.max(0, Math.min(1, c)) - 1);
      const score = Number(Math.min(1, 0.65 * gradMag + 0.35 * prox * (0.35 + gradMag)).toFixed(4));
      out[y * width + x] = score;
      sum += score;
      count++;
      if (score > maxV) maxV = score;
      if (score >= 0.45) highCount++;
    }
  }
  return count > 0
    ? {
        values: out,
        mean: Number((sum / count).toFixed(6)),
        max: Number(maxV.toFixed(6)),
        boundaryFraction: Number((highCount / count).toFixed(4)),
      }
    : { values: [], mean: null, max: null, boundaryFraction: null };
}

export function computeMultiScaleGrid(
  grid: Array<number | null>,
  width: number,
  height: number
): { values: Array<number | null>; scaleDiscrepancy: number | null } {
  if (!grid.length || width < 4 || height < 4 || grid.length !== width * height) {
    return { values: [], scaleDiscrepancy: null };
  }
  const downsample = (factor: number) => {
    const nw = Math.max(1, Math.floor(width / factor));
    const nh = Math.max(1, Math.floor(height / factor));
    const out: Array<number | null> = [];
    for (let ny = 0; ny < nh; ny++) {
      for (let nx = 0; nx < nw; nx++) {
        let s = 0;
        let c = 0;
        for (let dy = 0; dy < factor; dy++) {
          for (let dx = 0; dx < factor; dx++) {
            const v = grid[Math.min(height - 1, ny * factor + dy) * width + Math.min(width - 1, nx * factor + dx)];
            if (v !== null) {
              s += v;
              c++;
            }
          }
        }
        out.push(c > 0 ? s / c : null);
      }
    }
    return { out, nw, nh };
  };

  const g2 = downsample(2);
  const g4 = downsample(4);
  const out: Array<number | null> = [];
  let diffSum = 0;
  let diffCount = 0;

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const v1 = grid[y * width + x];
      const v2 = g2.out[Math.min(g2.nh - 1, Math.floor(y / 2)) * g2.nw + Math.min(g2.nw - 1, Math.floor(x / 2))];
      const v4 = g4.out[Math.min(g4.nh - 1, Math.floor(y / 4)) * g4.nw + Math.min(g4.nw - 1, Math.floor(x / 4))];
      if (v1 !== null && v4 !== null) {
        diffSum += Math.abs(v1 - v4);
        diffCount++;
      }
      if (v1 === null) {
        out.push(null);
      } else {
        const parts = [v1, v2, v4].filter((v): v is number => v !== null);
        const w = [0.5, 0.3, 0.2];
        let num = 0;
        let den = 0;
        parts.forEach((p, idx) => {
          num += p * w[idx];
          den += w[idx];
        });
        out.push(Number((num / den).toFixed(4)));
      }
    }
  }
  return {
    values: out,
    scaleDiscrepancy: diffCount > 0 ? Number((diffSum / diffCount).toFixed(6)) : null,
  };
}

export function computeConformalPrediction(
  classProbs?: Record<string, number>,
  calibrationScores?: number[],
  alpha = 0.1,
  exchangeabilityVerified = false
): {
  alpha: number;
  qHat: number | null;
  coverageStatus: 'guaranteed' | 'uncalibrated_unknown';
  exchangeabilityVerified: boolean;
  predictionSet: string[];
} {
  const safeAlpha = Math.max(0.01, Math.min(0.5, alpha));
  if (!calibrationScores || calibrationScores.length < 5 || !classProbs || Object.keys(classProbs).length === 0) {
    return {
      alpha: safeAlpha,
      qHat: null,
      coverageStatus: 'uncalibrated_unknown',
      exchangeabilityVerified: false,
      predictionSet: [],
    };
  }
  const sorted = [...calibrationScores].map((s) => Math.max(0, Math.min(1, s))).sort((a, b) => a - b);
  const n = sorted.length;
  const qLevel = Math.min(1, Math.ceil((n + 1) * (1 - safeAlpha)) / n);
  const idx = Math.min(n - 1, Math.max(0, Math.ceil(qLevel * n) - 1));
  const qHat = sorted[idx];
  const predSet = Object.entries(classProbs)
    .filter(([, p]) => 1 - Math.max(0, Math.min(1, p)) <= qHat + 1e-12)
    .map(([k]) => k);
  return {
    alpha: safeAlpha,
    qHat: Number(qHat.toFixed(6)),
    coverageStatus: exchangeabilityVerified ? 'guaranteed' : 'uncalibrated_unknown',
    exchangeabilityVerified,
    predictionSet: predSet,
  };
}

export interface ExplicitCrossModalEstimate {
  sourceId?: string;
  mean: number;
  variance: number;
}

export interface UncertaintyPipelineInput {
  caseId: string;
  selectedAlgorithm?: string;
  registryVersion?: string;
  modality?: string;
  organKey?: string;
  sourceType?: string;
  findings?: AbnormalityFinding[];
  sources?: MultimodalSource[];
  conflicts?: DetectedConflict[];
  probabilityPasses?: Array<Array<number | number[]>>;
  ensembleMembers?: Array<Array<number | number[]>>;
  ttaPredictions?: Array<Array<number | number[]>>;
  spatialProbGrid?: Array<number | null>;
  gridWidth?: number;
  gridHeight?: number;
  explicitEvidenceCounts?: number[][];
  explicitCrossModalEstimates?: ExplicitCrossModalEstimate[];
  explicitClassProbs?: Record<string, number>;
  calibrationProbs?: number[];
  calibrationLabels?: number[];
  calibrationScores?: number[];
  exchangeabilityVerified?: boolean;
  imageStats?: { intensity_mean?: number; intensity_std?: number; aspect_ratio?: number };
  referenceMean?: { intensity_mean?: number; intensity_std?: number; aspect_ratio?: number };
  referenceStd?: { intensity_mean?: number; intensity_std?: number; aspect_ratio?: number };
  hasVolumetric3d?: boolean;
}

/** Deterministic FNV-1a content hash so cache keys never collide on identical finding counts. */
function hashCachePayload(obj: unknown): string {
  const str = JSON.stringify(obj);
  let h1 = 0x811c9dc5;
  let h2 = 0x9e3779b9;
  for (let i = 0; i < str.length; i++) {
    const ch = str.charCodeAt(i);
    h1 ^= ch;
    h1 = Math.imul(h1, 0x01000193);
    h2 ^= ch + i;
    h2 = Math.imul(h2, 0x85ebca6b);
  }
  return `${(h1 >>> 0).toString(16)}-${(h2 >>> 0).toString(16)}`;
}

function classifyQualitativeState(
  f: AbnormalityFinding,
  conflictFindingIds: Set<string>,
  hasVol: boolean
): QualitativeEvidenceState {
  const label = `${f.sourceStatusLabel || ''} ${f.evidenceStatus || ''}`.toLowerCase();
  if (label.includes('negat') || label.includes('absent')) return 'Negated';
  if (conflictFindingIds.has(f.id) || label.includes('conflict')) return 'Conflicting';
  if (f.isUncertain || label.includes('uncertain') || label.includes('suspect')) return 'Suspected';
  if (f.locationKnown === false) return 'Unknown';
  if (!hasVol && (label.includes('estimate') || String(f.depth || '').toUpperCase().includes('UNKNOWN'))) {
    return 'Approximate location';
  }
  if (f.evidenceStatus === 'CONFIRMED IN SOURCE') return 'Documented';
  return 'Unknown';
}

const tsResultCache = new Map<string, UncertaintyAnalysisResponse>();

export function runUncertaintyAnalysisPipeline(input: UncertaintyPipelineInput): UncertaintyAnalysisResponse {
  const selectedAlg = resolveUncertaintyAlgorithmId(input.selectedAlgorithm, input.registryVersion);
  const findings = input.findings || [];
  const modality = input.modality || 'Other Medical';
  const organKey = input.organKey || 'unknown';
  const sourceType = input.sourceType || 'upload';
  const hasVol = Boolean(input.hasVolumetric3d);
  const conflicts = input.conflicts || [];

  const cacheKey = hashCachePayload({
    v: EGASI_REGISTRY_VERSION,
    caseId: input.caseId,
    selectedAlg,
    modality,
    organKey,
    sourceType,
    hasVol,
    findings: findings.map((f) => ({
      id: f.id,
      name: f.name,
      lat: f.laterality,
      loc: f.locationKnown,
      unc: f.isUncertain,
      ev: f.evidenceStatus,
      conf: f.confidence,
    })),
    conflictIds: conflicts.map((c) => c.conflict_id),
    sourceIds: (input.sources || []).map((s) => s.source_id),
    grid: input.spatialProbGrid ? [input.gridWidth, input.gridHeight, input.spatialProbGrid.length] : null,
  });

  const canCache =
    !input.probabilityPasses &&
    !input.ensembleMembers &&
    !input.ttaPredictions &&
    !input.spatialProbGrid &&
    !input.explicitEvidenceCounts &&
    !input.explicitCrossModalEstimates &&
    !input.explicitClassProbs &&
    !input.calibrationProbs &&
    !input.calibrationScores;

  if (canCache && tsResultCache.has(cacheKey)) {
    return tsResultCache.get(cacheKey)!;
  }

  const metaById = Object.fromEntries(
    EGASI_UNCERTAINTY_ALGORITHMS.map((m) => [m.algorithmId, m])
  ) as Record<UncertaintyAlgorithmId, UncertaintyAlgorithmMeta>;

  const algorithms = {} as Record<UncertaintyAlgorithmId, SingleAlgorithmExecutionResult>;

  const record = (
    id: UncertaintyAlgorithmId,
    executionStatus: AlgorithmExecutionState,
    durationMs: number,
    summary: string,
    metrics: Record<string, number | string | boolean | null>,
    reason?: string
  ) => {
    const meta = metaById[id];
    algorithms[id] = {
      algorithmId: id,
      ...(meta.legacyId ? { legacyId: meta.legacyId } : {}),
      name: meta.name,
      engine: meta.engine,
      availability: meta.availability,
      executionStatus,
      durationMs: Number(durationMs.toFixed(3)),
      summary,
      metrics,
      limitations: [meta.limitations],
      ...(reason ? { reason } : {}),
    };
  };

  // A06: Monte Carlo Dropout
  let t0 = performance.now();
  const mcStats = computeMonteCarloPassesStats(input.probabilityPasses);
  record(
    'A06',
    mcStats.status,
    performance.now() - t0,
    mcStats.status === 'completed'
      ? `MC Dropout variance over ${input.probabilityPasses?.length} genuine passes (mean u=${mcStats.meanUncertainty?.toFixed(3)}).`
      : 'Unavailable: live PyTorch CNN dropout weights or multi-pass predictions not supplied.',
    { meanUncertainty: mcStats.meanUncertainty },
    mcStats.status !== 'completed' ? 'PyTorch dropout weights / stochastic passes absent; never fabricating samples.' : undefined
  );

  // A07: Deep Ensembles
  t0 = performance.now();
  const ensStats = computeMonteCarloPassesStats(input.ensembleMembers);
  record(
    'A07',
    ensStats.status,
    performance.now() - t0,
    ensStats.status === 'completed'
      ? `Ensemble consensus over ${input.ensembleMembers?.length} checkpoints (mean u=${ensStats.meanUncertainty?.toFixed(3)}).`
      : 'Unavailable: multiple trained ensemble checkpoints not loaded.',
    { meanUncertainty: ensStats.meanUncertainty },
    ensStats.status !== 'completed' ? 'Requires M >= 2 trained model checkpoints.' : undefined
  );

  // A08: Shannon Entropy (ONLY on genuine model probabilities, never pixel luminance)
  t0 = performance.now();
  const probGrid = input.spatialProbGrid || [];
  const validProbs = probGrid.filter((v): v is number => v !== null && !Number.isNaN(v) && v >= 0 && v <= 1);
  let entMean: number | null = null;
  let entMax: number | null = null;
  if (validProbs.length > 0) {
    const hs = validProbs.map((p) => computeShannonEntropy(p, true));
    entMean = Number((hs.reduce((a, b) => a + b, 0) / hs.length).toFixed(4));
    entMax = Number(Math.max(...hs).toFixed(4));
    record('A08', 'completed', performance.now() - t0, `Normalized Shannon entropy mean=${entMean.toFixed(3)}, max=${entMax.toFixed(3)}.`, {
      meanEntropy: entMean,
      maxEntropy: entMax,
      samples: hs.length,
    });
  } else {
    record(
      'A08',
      'unavailable',
      performance.now() - t0,
      'Unavailable: no model-derived probability grid or softmax distributions supplied (image pixel brightness is never used as probability).',
      { meanEntropy: null, maxEntropy: null },
      'Requires model probability map or class probabilities.'
    );
  }

  // A09: Test-Time Augmentation
  t0 = performance.now();
  const ttaStats = computeMonteCarloPassesStats(input.ttaPredictions);
  record(
    'A09',
    ttaStats.status,
    performance.now() - t0,
    ttaStats.status === 'completed'
      ? `TTA consistency evaluated across ${input.ttaPredictions?.length} augmentations.`
      : 'Unavailable: augmented CNN prediction passes require model weights.',
    { meanUncertainty: ttaStats.meanUncertainty },
    ttaStats.status !== 'completed' ? 'Requires K >= 2 augmented CNN passes.' : undefined
  );

  // A26 (legacy A11): Bayesian Uncertainty Estimation (EXPLICIT Dirichlet counts only!)
  t0 = performance.now();
  const evCounts = (input.explicitEvidenceCounts || []).filter((vec) => Array.isArray(vec) && vec.length >= 2);
  if (evCounts.length > 0) {
    const vacuums = evCounts.map((vec) => {
      const k = vec.length;
      const sumAlpha = vec.reduce((s, e) => s + (Math.max(0, Number(e) || 0) + 1), 0);
      return Number(Math.min(1, k / Math.max(EPS, sumAlpha)).toFixed(4));
    });
    const meanVac = Number((vacuums.reduce((a, b) => a + b, 0) / vacuums.length).toFixed(4));
    record('A26', 'completed', performance.now() - t0, `Dirichlet epistemic vacuum mean=${meanVac.toFixed(3)} from ${evCounts.length} explicit evidence vector(s).`, {
      meanEpistemicVacuum: meanVac,
    });
  } else {
    record(
      'A26',
      'unavailable',
      performance.now() - t0,
      'Unavailable: explicit Dirichlet evidence counts not supplied (never synthesized from LLM confidence scores).',
      { meanEpistemicVacuum: null },
      'Requires explicit_evidence_counts.'
    );
  }

  // A27 (legacy A12): Aleatoric Uncertainty
  t0 = performance.now();
  if (mcStats.status === 'completed') {
    const mAl = Number((mcStats.aleatoric.reduce((a, b) => a + b, 0) / mcStats.aleatoric.length).toFixed(4));
    record('A27', 'completed', performance.now() - t0, `Expected conditional entropy aleatoric score=${mAl.toFixed(3)}.`, {
      meanAleatoric: mAl,
    });
  } else if (entMean !== null) {
    record('A27', 'partial', performance.now() - t0, `Single-pass entropy upper bound=${entMean.toFixed(3)} (multi-pass needed to separate epistemic).`, {
      meanAleatoric: entMean,
    });
  } else {
    record('A27', 'unavailable', performance.now() - t0, 'No model probability maps available for aleatoric estimation.', {
      meanAleatoric: null,
    });
  }

  // A28 (legacy A13): Epistemic Uncertainty
  t0 = performance.now();
  if (mcStats.status === 'completed' || ensStats.status === 'completed') {
    const src = mcStats.status === 'completed' ? mcStats.epistemicMI : ensStats.epistemicMI;
    const mEp = Number((src.reduce((a, b) => a + b, 0) / src.length).toFixed(4));
    record('A28', 'completed', performance.now() - t0, `Mutual Information epistemic uncertainty=${mEp.toFixed(4)}.`, {
      meanEpistemic: mEp,
    });
  } else {
    record(
      'A28',
      'unavailable',
      performance.now() - t0,
      'Unavailable: Mutual Information I(y;w|x) requires >= 2 stochastic or ensemble passes.',
      { meanEpistemic: null },
      'Requires >= 2 stochastic/ensemble passes.'
    );
  }

  // A29 (legacy A14): Predictive Variance Mapping
  t0 = performance.now();
  if (mcStats.status === 'completed' || ensStats.status === 'completed') {
    const src = mcStats.status === 'completed' ? mcStats.variances : ensStats.variances;
    const mv = Number((src.reduce((a, b) => a + b, 0) / src.length).toFixed(6));
    record('A29', 'completed', performance.now() - t0, `Predictive variance mapped (mean=${mv.toFixed(4)}).`, {
      meanVariance: mv,
    });
  } else {
    record('A29', 'unavailable', performance.now() - t0, 'Requires >= 2 probability passes to map variance.', {
      meanVariance: null,
    });
  }

  // A30 (legacy A15): Calibration Analysis
  t0 = performance.now();
  const cal = computeCalibrationMetrics(input.calibrationProbs, input.calibrationLabels);
  record(
    'A30',
    cal.status,
    performance.now() - t0,
    cal.status === 'completed'
      ? `ECE=${cal.ece?.toFixed(4)}, MCE=${cal.mce?.toFixed(4)}, Brier=${cal.brierScore?.toFixed(4)} (${cal.calibrationStatus}).`
      : 'Calibration status: unknown (paired ground-truth labels absent in live inference).',
    { calibrationStatus: cal.calibrationStatus, ece: cal.ece, mce: cal.mce, brierScore: cal.brierScore }
  );

  // A32 (legacy A17): Boundary Uncertainty Detection
  t0 = performance.now();
  const gw = input.gridWidth || 0;
  const gh = input.gridHeight || 0;
  const bnd = computeBoundaryGrid(probGrid, gw, gh);
  record(
    'A32',
    bnd.values.length > 0 ? 'completed' : 'unavailable',
    performance.now() - t0,
    bnd.values.length > 0
      ? `Contour gradient uncertainty detected (mean=${bnd.mean?.toFixed(3)}, boundary band=${((bnd.boundaryFraction || 0) * 100).toFixed(1)}%).`
      : 'Unavailable: requires >= 3x3 segmentation probability grid.',
    { meanBoundaryUncertainty: bnd.mean, boundaryFraction: bnd.boundaryFraction }
  );

  // Base grid for A10 & A31
  let activeGrid: Array<number | null> = [];
  let heatmapMode: UncertaintyGridHeatmap['mode'] = 'unavailable';
  if (selectedAlg === 'A32' && bnd.values.length > 0) {
    activeGrid = bnd.values;
    heatmapMode = 'boundary_band';
  } else if (validProbs.length > 0 && gw > 0 && gh > 0 && probGrid.length === gw * gh) {
    activeGrid = probGrid.map((p) => (p === null ? null : Number(computeShannonEntropy(p, true).toFixed(4))));
    heatmapMode = hasVol ? 'voxel_slice' : 'surface_projection';
  }

  // A31 (legacy A16): Multi-Scale Uncertainty Analysis
  t0 = performance.now();
  const ms = computeMultiScaleGrid(activeGrid, gw, gh);
  record(
    'A31',
    ms.values.length > 0 ? 'completed' : 'unavailable',
    performance.now() - t0,
    ms.values.length > 0
      ? `1x/2x/4x pyramid uncertainty discrepancy=${ms.scaleDiscrepancy?.toFixed(4)}.`
      : 'Unavailable: requires >= 4x4 model-derived probability grid.',
    { scaleDiscrepancy: ms.scaleDiscrepancy }
  );
  if (selectedAlg === 'A31' && ms.values.length > 0) {
    activeGrid = ms.values;
    heatmapMode = 'multiscale';
  }

  // A10: Voxel-Wise Uncertainty Heatmap
  t0 = performance.now();
  const knownGridVals = activeGrid.filter((v): v is number => v !== null);
  const heatmapGrid: UncertaintyGridHeatmap = {
    width: knownGridVals.length > 0 ? gw : 0,
    height: knownGridVals.length > 0 ? gh : 0,
    values: knownGridVals.length > 0 ? activeGrid : [],
    mode: knownGridVals.length > 0 ? heatmapMode : 'unavailable',
    meanUncertainty: knownGridVals.length > 0 ? Number((knownGridVals.reduce((a, b) => a + b, 0) / knownGridVals.length).toFixed(4)) : null,
    maxUncertainty: knownGridVals.length > 0 ? Number(Math.max(...knownGridVals).toFixed(4)) : null,
    unknownFraction: activeGrid.length > 0 ? Number(((activeGrid.length - knownGridVals.length) / activeGrid.length).toFixed(4)) : 1,
  };
  record(
    'A10',
    heatmapGrid.mode !== 'unavailable' ? 'completed' : 'unavailable',
    performance.now() - t0,
    heatmapGrid.mode !== 'unavailable'
      ? `Heatmap (${heatmapGrid.width}x${heatmapGrid.height}, ${heatmapGrid.mode}) mean=${heatmapGrid.meanUncertainty?.toFixed(3)}.`
      : 'Unavailable: model probability tensors absent; displaying Grey (Unknown) state instead of fabricating heatmap from image brightness.',
    { meanUncertainty: heatmapGrid.meanUncertainty, maxUncertainty: heatmapGrid.maxUncertainty }
  );

  // A33 (legacy A18): Anatomical Region-Wise Uncertainty (qualitative states when probability tensors absent!)
  t0 = performance.now();
  const conflictFindingIds = new Set<string>();
  conflicts.forEach((c) => (c.related_findings || []).forEach((rid) => conflictFindingIds.add(rid)));
  const hasModelProb = entMean !== null || mcStats.status === 'completed' || ensStats.status === 'completed';

  const findingUncertainties: FindingUncertaintyDetail[] = findings.map((f, idx) => {
    const region = f.locationDescription || f.regionHint || 'Unspecified region';
    const fid = f.id || `finding-${idx + 1}`;
    const qualitativeState = classifyQualitativeState(f, conflictFindingIds, hasVol);
    const drivers: string[] = [];

    if (!hasModelProb) {
      if (!hasVol) drivers.push('missing_3d_probability_tensor');
      if (f.locationKnown === false) drivers.push('unspecified_3d_coordinates');
      if (f.isUncertain) drivers.push('hedged_clinical_wording');
      if (conflictFindingIds.has(fid)) drivers.push('cross_source_conflict');
      return {
        findingId: fid,
        findingName: f.name,
        region,
        normalizedCoords: f.normalizedCoords,
        uncertaintyScore: null,
        band: 'unknown',
        qualitativeState,
        aleatoricScore: null,
        epistemicScore: null,
        entropyScore: null,
        boundaryScore: bnd.mean,
        calibrationStatus: cal.calibrationStatus,
        evidenceWeight: null,
        drivers: drivers.length > 0 ? drivers : ['no_model_probability_distribution'],
        explanation: `Qualitative state: ${qualitativeState}. Numeric uncertainty unavailable (Grey) because genuine model probability tensors are not present.`,
      };
    }

    const baseScore = mcStats.status === 'completed' ? mcStats.meanUncertainty : entMean;
    const clamped = baseScore !== null ? Number(Math.max(0, Math.min(1, baseScore)).toFixed(4)) : null;
    if (cal.calibrationStatus !== 'calibrated') drivers.push('uncalibrated_model_outputs');
    if (f.isUncertain) drivers.push('hedged_clinical_wording');
    return {
      findingId: fid,
      findingName: f.name,
      region,
      normalizedCoords: f.normalizedCoords,
      uncertaintyScore: clamped,
      band: uncertaintyToBand(clamped),
      qualitativeState,
      aleatoricScore: entMean,
      epistemicScore: mcStats.status === 'completed' ? mcStats.meanUncertainty : null,
      entropyScore: entMean,
      boundaryScore: bnd.mean,
      calibrationStatus: cal.calibrationStatus,
      evidenceWeight: clamped !== null ? Number(Math.max(0, Math.min(1, 1 - clamped)).toFixed(4)) : null,
      drivers,
      explanation: `Qualitative state: ${qualitativeState}. Model-derived uncertainty ${clamped?.toFixed(2) ?? 'unknown'} (${uncertaintyToBand(clamped)}).`,
    };
  });

  const knownFindingScores = findingUncertainties.map((f) => f.uncertaintyScore).filter((v): v is number => v !== null);
  const meanRegionU = knownFindingScores.length > 0
    ? Number((knownFindingScores.reduce((a, b) => a + b, 0) / knownFindingScores.length).toFixed(4))
    : null;
  record(
    'A33',
    findingUncertainties.length > 0 ? (hasModelProb ? 'completed' : 'partial') : 'unavailable',
    performance.now() - t0,
    findingUncertainties.length > 0
      ? `Region evidence states assigned for ${findingUncertainties.length} target(s); numeric mean=${meanRegionU?.toFixed(2) ?? 'unknown (qualitative only)'}.`
      : 'No abnormalities present in current case.',
    { count: findingUncertainties.length, meanRegionUncertainty: meanRegionU, qualitativeOnly: !hasModelProb }
  );

  // A34 (legacy A19): Cross-Modal Uncertainty Fusion (EXPLICIT positive measured variances ONLY!)
  t0 = performance.now();
  const validEstimates = (input.explicitCrossModalEstimates || []).filter(
    (e) => typeof e.mean === 'number' && typeof e.variance === 'number' && e.variance > 0 && Number.isFinite(e.variance)
  );
  if (validEstimates.length >= 2) {
    const ws = validEstimates.map((i) => 1 / i.variance);
    const wSum = ws.reduce((a, b) => a + b, 0);
    const fMean = validEstimates.reduce((s, it, idx) => s + ws[idx] * it.mean, 0) / wSum;
    const fVar = 1 / wSum + validEstimates.reduce((s, it, idx) => s + ws[idx] * (it.mean - fMean) ** 2, 0) / wSum;
    const fusedU = Number(Math.min(1, Math.sqrt(fVar)).toFixed(4));
    record('A34', 'completed', performance.now() - t0, `Inverse-variance cross-modal fusion across ${validEstimates.length} measured estimate(s): u=${fusedU.toFixed(3)}.`, {
      fusedMean: Number(fMean.toFixed(4)),
      fusedUncertainty: fusedU,
    });
  } else {
    record(
      'A34',
      'unavailable',
      performance.now() - t0,
      'Unavailable: requires >= 2 explicit positive measured variances (never assumes modality variances).',
      { fusedMean: null, fusedUncertainty: null }
    );
  }

  // A35 (legacy A20): Uncertainty-Aware Segmentation Refinement
  t0 = performance.now();
  if (validProbs.length > 0 && activeGrid.length === probGrid.length) {
    let rawPos = 0;
    let retainedPos = 0;
    let flagged = 0;
    for (let i = 0; i < probGrid.length; i++) {
      const p = probGrid[i];
      const u = activeGrid[i];
      const pos = p !== null && p >= 0.5;
      if (pos) rawPos++;
      if (pos && (u === null || u > 0.55)) flagged++;
      else if (pos) retainedPos++;
    }
    record('A35', 'completed', performance.now() - t0, `Refined mask: ${retainedPos}/${rawPos} positive regions retained; ${flagged} uncertain boundary points flagged.`, {
      rawPositive: rawPos,
      retainedPositive: retainedPos,
      flaggedUncertain: flagged,
    });
  } else {
    record('A35', 'unavailable', performance.now() - t0, 'Requires paired model probability & uncertainty grids.', {
      flaggedUncertain: null,
    });
  }

  // A37 (legacy A22): Out-of-Distribution Detection (NO hardcoded medical baseline stats!)
  t0 = performance.now();
  const shiftFlags: string[] = [];
  if (organKey === 'unknown') shiftFlags.push('unmapped_anatomical_domain');
  if (sourceType === 'camera') shiftFlags.push('camera_perspective_glare_shift');
  if ((modality.toLowerCase().includes('ct') || modality.toLowerCase().includes('mri')) && !hasVol) {
    shiftFlags.push('missing_3d_voxel_calibration');
  }
  const hasRef = Boolean(input.referenceMean && input.referenceStd);
  const zTerms: number[] = [];
  if (hasRef && input.imageStats) {
    (['intensity_mean', 'intensity_std', 'aspect_ratio'] as const).forEach((k) => {
      const val = input.imageStats?.[k];
      const rMean = input.referenceMean?.[k];
      const rStd = input.referenceStd?.[k];
      if (typeof val === 'number' && typeof rMean === 'number' && typeof rStd === 'number' && rStd > 0) {
        const z = Math.abs(val - rMean) / rStd;
        zTerms.push(z * z);
        if (z > 2.5) shiftFlags.push(`out_of_range_${k}`);
      }
    });
  }
  let oodScore: number | null = null;
  let oodDetected = organKey === 'unknown';
  let baselineStatus = 'uncalibrated_no_medical_baseline';
  if (zTerms.length > 0) {
    const maha = Math.sqrt(zTerms.reduce((a, b) => a + b, 0) / zTerms.length);
    oodScore = Number(Math.min(1, maha / 4.0).toFixed(4));
    oodDetected = oodDetected || maha >= 2.5;
    baselineStatus = 'caller_reference_supplied';
  }
  record(
    'A37',
    zTerms.length > 0 ? 'completed' : 'partial',
    performance.now() - t0,
    zTerms.length > 0
      ? `OOD distance evaluated against caller reference (score=${oodScore?.toFixed(2)}, shift=${oodDetected}).`
      : `Structural domain checks only (${shiftFlags.join(', ') || 'no structural flags'}); statistical baseline absent.`,
    { baselineStatus, oodScore, oodDetected, structuralFlagCount: shiftFlags.length }
  );

  // A38 (legacy A23): Conformal Prediction (ONLY explicit class probs, never LLM confidence!)
  t0 = performance.now();
  const conformalSet = computeConformalPrediction(
    input.explicitClassProbs,
    input.calibrationScores,
    0.1,
    Boolean(input.exchangeabilityVerified)
  );
  record(
    'A38',
    conformalSet.coverageStatus === 'guaranteed' ? 'completed' : conformalSet.qHat !== null ? 'partial' : 'unavailable',
    performance.now() - t0,
    conformalSet.coverageStatus === 'guaranteed'
      ? `Conformal prediction set (${conformalSet.predictionSet.length} class(es), qHat=${conformalSet.qHat?.toFixed(3)}).`
      : 'Coverage guarantee unavailable: requires explicit class probabilities, held-out calibration scores, and verified exchangeability.',
    {
      qHat: conformalSet.qHat,
      coverageStatus: conformalSet.coverageStatus,
      exchangeabilityVerified: conformalSet.exchangeabilityVerified,
    }
  );

  // A39 (legacy A24): Uncertainty-Aware Evidence Fusion (null weight when numeric uncertainty absent!)
  t0 = performance.now();
  let abstainCount = 0;
  findingUncertainties.forEach((fd) => {
    if (fd.uncertaintyScore === null) {
      fd.evidenceWeight = null;
      abstainCount++;
    } else {
      const penalty = 0.2 * Math.min(2, conflicts.length);
      fd.evidenceWeight = Number(Math.max(0.05, Math.min(1, (1 - fd.uncertaintyScore) * (1 - penalty))).toFixed(4));
      if (fd.uncertaintyScore >= 0.72 || conflicts.length > 0) abstainCount++;
    }
  });
  record('A39', 'completed', performance.now() - t0, `Evidence review applied across ${findingUncertainties.length} finding(s); ${abstainCount} flagged for verification.`, {
    abstentionCount: abstainCount,
  });

  // A36 (legacy A21): Uncertainty-Guided Active Learning
  t0 = performance.now();
  const activeLearningQueue = findingUncertainties
    .map((fd) => {
      const u = fd.uncertaintyScore;
      const acq = u === null ? 0.7 + (conflicts.length > 0 ? 0.2 : 0) : Math.min(1, 0.65 * u + (conflicts.length > 0 ? 0.2 : 0) + (!hasVol ? 0.1 : 0));
      return {
        targetId: fd.findingId,
        label: `${fd.findingName} (${fd.region})`,
        acquisitionScore: Number(acq.toFixed(4)),
        reason: u === null ? `Qualitative state: ${fd.qualitativeState || 'Unknown'} — missing probability tensor` : `Uncertainty ${u.toFixed(2)} (${fd.band})`,
      };
    })
    .sort((a, b) => b.acquisitionScore - a.acquisitionScore);
  record('A36', 'completed', performance.now() - t0, `Ranked ${activeLearningQueue.length} region(s) for specialist attention.`, {
    queueCount: activeLearningQueue.length,
  });

  const overallUncertaintyScore = meanRegionU ?? heatmapGrid.meanUncertainty;
  const overallBand = uncertaintyToBand(overallUncertaintyScore);

  // A40 (legacy A25): Uncertainty-Driven Explainable AI
  t0 = performance.now();
  const primaryDrivers: string[] = [];
  if (!hasModelProb) {
    primaryDrivers.push('Specialized CNN/segmentation probability tensors not present in current runtime');
  }
  if (cal.calibrationStatus !== 'calibrated') {
    primaryDrivers.push('Empirical probability calibration status: unknown/uncalibrated');
  }
  if (shiftFlags.length > 0) {
    primaryDrivers.push(`Structural shift indicators: ${shiftFlags.join(', ')}`);
  }
  findingUncertainties.forEach((f) => {
    f.drivers.forEach((d) => {
      if (!primaryDrivers.includes(d)) primaryDrivers.push(d);
    });
  });

  const nonSeverityNotice =
    'Uncertainty quantifies AI/measurement ambiguity and missing 3D data — it does NOT indicate disease severity or clinical urgency.';
  const headline =
    overallUncertaintyScore === null
      ? 'Numeric uncertainty unavailable (Grey / Unknown) — qualitative evidence states shown; model probability tensors are absent.'
      : overallUncertaintyScore >= 0.67
      ? `High estimation uncertainty (${overallUncertaintyScore.toFixed(2)}) — ambiguity or missing 3D calibration requires specialist review.`
      : overallUncertaintyScore >= 0.33
      ? `Intermediate uncertainty (${overallUncertaintyScore.toFixed(2)}) — partial metadata or boundary ambiguity limits certainty.`
      : `Low relative uncertainty (${overallUncertaintyScore.toFixed(2)}) across available model-derived evidence.`;
  const clinicalReviewAction =
    overallUncertaintyScore === null || overallUncertaintyScore >= 0.67
      ? 'Review original source image/report directly; corroborate with calibrated volumetric imaging where needed.'
      : 'Confirm anatomical boundaries on original scan; AI overlays remain decision-support only.';

  record('A40', 'completed', performance.now() - t0, headline, {
    driverCount: primaryDrivers.length,
  });

  const response: UncertaintyAnalysisResponse = {
    success: true,
    registryVersion: EGASI_REGISTRY_VERSION,
    caseId: input.caseId,
    selectedAlgorithm: selectedAlg,
    analyzedAt: new Date().toISOString(),
    overallUncertaintyScore,
    overallBand,
    calibrationStatus: cal.calibrationStatus,
    oodDetected,
    oodScore,
    algorithms,
    findingUncertainties,
    heatmapGrid,
    activeLearningQueue,
    conformalSet,
    xaiSummary: {
      headline,
      nonSeverityNotice,
      primaryDrivers: primaryDrivers.slice(0, 6),
      clinicalReviewAction,
    },
  };

  if (canCache) {
    if (tsResultCache.size >= 24) {
      const oldest = tsResultCache.keys().next().value;
      if (oldest) tsResultCache.delete(oldest);
    }
    tsResultCache.set(cacheKey, response);
  }
  return response;
}

/**
 * Image-quality luminance statistics extractor ONLY.
 * Output MUST NOT be passed into uncertainty algorithms as `spatialProbGrid`.
 */
export async function extractImageQualityStatsFromDataUrl(
  dataUrl: string,
  sampleSize = 32
): Promise<{
  intensity_mean: number;
  intensity_std: number;
  aspect_ratio: number;
} | null> {
  if (typeof document === 'undefined' || !dataUrl) return null;
  try {
    const img = await new Promise<HTMLImageElement>((resolve, reject) => {
      const el = new Image();
      el.onload = () => resolve(el);
      el.onerror = () => reject(new Error('Image load failed'));
      el.src = dataUrl;
    });

    const canvas = document.createElement('canvas');
    canvas.width = sampleSize;
    canvas.height = sampleSize;
    const ctx = canvas.getContext('2d');
    if (!ctx) return null;
    ctx.drawImage(img, 0, 0, sampleSize, sampleSize);
    const { data } = ctx.getImageData(0, 0, sampleSize, sampleSize);

    let sum = 0;
    const lums = new Float32Array(sampleSize * sampleSize);
    for (let i = 0; i < lums.length; i++) {
      const idx = i * 4;
      const lum = (0.299 * data[idx] + 0.587 * data[idx + 1] + 0.114 * data[idx + 2]) / 255;
      lums[i] = lum;
      sum += lum;
    }
    const mean = sum / lums.length;
    let varSum = 0;
    for (let i = 0; i < lums.length; i++) {
      varSum += (lums[i] - mean) ** 2;
    }
    const aspectRatio = img.height > 0 ? img.width / img.height : 1;

    return {
      intensity_mean: Number(mean.toFixed(4)),
      intensity_std: Number(Math.sqrt(varSum / lums.length).toFixed(4)),
      aspect_ratio: Number(aspectRatio.toFixed(4)),
    };
  } catch {
    return null;
  }
}
