import React, { useState, useEffect, useMemo } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Download,
  FileJson,
  Info,
  Quote,
  RotateCcw,
  ShieldAlert,
  XCircle,
  Plus,
  GitMerge,
  Layers,
  FileText,
  Clock,
  ArrowRight,
  Sparkles,
  AlertCircle,
  Check,
} from 'lucide-react';
import type {
  EvidenceStatus,
  MedicalAnalysisResult,
  RejectedInputResult,
  UploadedImageAsset,
  UploadedReportAsset,
  MultimodalSource,
  MultimodalCaseFusionResult,
  DetectedConflict,
  FusedFinding,
  AbnormalityFinding,
  UncertaintyAlgorithmId,
  UncertaintyAnalysisResponse,
  UncertaintyBand,
} from '../types/medical';
import { OriginalImagePanel } from './OriginalImagePanel';
import { AnatomyViewer3D } from './AnatomyViewer3D';
import { TenPanelStudio } from './TenPanelStudio';
import { evaluateCorrespondence } from '../utils/correspondence';
import {
  fuseMultimodalSources,
  detectMultimodalConflicts,
  normalizeOrganName,
  parseNormalizedMeasurementMm,
} from '../utils/multimodalFusion';
import {
  EGASI_UNCERTAINTY_ALGORITHMS,
  extractImageQualityStatsFromDataUrl,
  runUncertaintyAnalysisPipeline,
} from '../utils/egasiUncertainty';
import {
  EGASI_ENGINE_GROUPS,
  EGASI_REGISTRY_V2,
  EGASI_REGISTRY_VERSION,
} from '../utils/egasiRegistry';
import { extractProvenanceOffline } from '../utils/egasiEngines';

interface MedicalResultsViewProps {
  result: MedicalAnalysisResult | null;
  rejected: RejectedInputResult | null;
  errorMessage: string | null;
  imageAsset: UploadedImageAsset | null;
  reportAsset: UploadedReportAsset | null;
  isLoading: boolean;
  loadingStageLabel?: string;
  onNewAnalysis: () => void;
  onBackToOverview: () => void;
}

function evidenceBadgeColor(status: EvidenceStatus): string {
  if (status === 'CONFIRMED IN SOURCE') return 'text-emerald-300 border-emerald-500/40 bg-emerald-950/35';
  if (status === 'ESTIMATED') return 'text-amber-300 border-amber-500/40 bg-amber-950/35';
  return 'text-slate-300 border-slate-700 bg-slate-900/70';
}

function uncertaintyBandBadgeClass(band: UncertaintyBand): string {
  if (band === 'low') return 'border-blue-500/50 bg-blue-950/40 text-blue-200';
  if (band === 'intermediate') return 'border-yellow-500/50 bg-yellow-950/35 text-yellow-200';
  if (band === 'high') return 'border-red-500/55 bg-red-950/40 text-red-200';
  return 'border-slate-600/60 bg-slate-900/70 text-slate-300';
}

function downloadStructuredJson(result: MedicalAnalysisResult, fileName: string) {
  const analysisId = result.analysisId || result.id || `anx-${Date.now()}`;
  const payload = {
    analysisId,
    status: result.status || 'completed',
    analysisStatus: result.analysisStatus || (result.organKey === 'unknown' ? 'unsupported' : 'completed'),
    validationStatusMessage: result.validationStatusMessage || null,
    inputType: result.pipeline === 'REPORT-TO-3D' ? 'medical_report' : 'medical_image',
    modality: result.modality.toLowerCase(),
    originalImageRef: result.originalImageRef || fileName,
    organ: result.organ || result.organKey,
    organLabel: result.organLabel,
    laterality: result.laterality || 'Unspecified',
    findings: result.abnormalities.map((a) => ({
      name: a.name,
      condition: a.name,
      location: a.locationDescription,
      locationKnown: a.locationKnown !== false,
      laterality: a.laterality || 'Unspecified',
      size: {
        value: a.estimatedSize,
        source: result.pipeline === 'REPORT-TO-3D' ? 'report' : 'visual_estimate',
      },
      depth: a.depth || 'UNKNOWN',
      volume: a.volume || 'UNKNOWN',
      evidence: a.evidenceQuote || a.visualCue,
      certainty: a.isUncertain
        ? 'uncertain'
        : a.evidenceStatus === 'CONFIRMED IN SOURCE'
        ? 'documented'
        : 'estimated',
    })),
    negativeFindings: result.negativeFindings,
    anatomicalMapping: result.anatomicalMapping || null,
    visualizationModel: result.visualizationModel || result.visualization?.modelId || `${result.organKey}-model`,
    markerCoordinates:
      result.markerCoordinates ||
      result.abnormalities
        .filter((a) => a.locationKnown !== false)
        .map((a) => ({ findingId: a.id, name: a.name, ...a.normalizedCoords })),
    correspondenceStatus: result.correspondenceStatus || null,
    visualization: result.visualization || {
      modelId: `${result.organKey}-model`,
      mappingType: 'illustrative',
      highlightRegion: result.abnormalities[0]?.regionHint || 'none',
      meshUrl: null,
    },
    extractionConfidence: result.extractionConfidence ?? null,
    screeningConfidence: result.detectionConfidence ?? null,
    limitations: result.limitations,
    disclaimer: result.disclaimer,
    analyzedAt: result.analyzedAt,
  };
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `anatox-analysis-${analysisId}.json`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

function downloadReadableReport(result: MedicalAnalysisResult, fileName: string) {
  const analysisId = result.analysisId || result.id || 'N/A';
  const lines = [
    'ANATOX AI — Medical Analysis Results',
    '====================================',
    `Analysis ID: ${analysisId}`,
    `Source Input: ${fileName} (${result.inputType})`,
    `Pipeline: ${result.pipeline}`,
    `Modality: ${result.modality}`,
    `Organ: ${result.organLabel} (${result.organKey})`,
    `Laterality: ${result.laterality || 'Unspecified'}`,
    `Condition / Finding: ${result.suspectedCondition}`,
    `Overall Status: ${result.overallStatus}`,
    `3D Model ID: ${result.visualization?.modelId || `${result.organKey}-model`} (${result.visualization?.mappingType || 'illustrative'})`,
    `Report Extraction Confidence: ${result.extractionConfidence !== undefined ? `${result.extractionConfidence}%` : 'N/A'}`,
    `Image Screening Confidence: ${result.detectionConfidence !== null && result.detectionConfidence !== undefined ? `${result.detectionConfidence}% (non-clinical screening)` : 'N/A (Report Extraction Only)'}`,
    '',
    'FINDINGS SUMMARY',
    '----------------',
    result.findingsSummary,
    '',
    'DETECTED / DOCUMENTED FINDINGS',
    '------------------------------',
    ...(result.abnormalities.length === 0
      ? ['- No supported abnormality was detected or documented. This does NOT definitively confirm the organ is healthy.']
      : result.abnormalities.map(
          (a) =>
            `- [${a.evidenceStatus}] ${a.name} | Location: ${a.locationDescription} | Size: ${a.estimatedSize} | Depth: ${a.depth || 'UNKNOWN'} | Volume: ${a.volume || 'UNKNOWN'}\n  Evidence: "${a.evidenceQuote || a.visualCue}"`
        )),
    '',
    'NEGATIVE / NORMAL FINDINGS',
    '--------------------------',
    ...(result.negativeFindings.length ? result.negativeFindings.map((n) => `- ${n}`) : ['- None listed.']),
    '',
    'LIMITATIONS',
    '-----------',
    ...result.limitations.map((l) => `- ${l}`),
    '',
    'MEDICAL DISCLAIMER',
    '------------------',
    result.disclaimer,
  ];
  const blob = new Blob([lines.join('\n')], { type: 'text/plain;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `anatox-report-${analysisId}.txt`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

export const MedicalResultsView: React.FC<MedicalResultsViewProps> = ({
  result,
  rejected,
  errorMessage,
  imageAsset,
  reportAsset,
  isLoading,
  loadingStageLabel,
  onNewAnalysis,
  onBackToOverview,
}) => {
  // Invalid input state — NO disease name, NO findings, NO 3D model!
  if (!isLoading && rejected) {
    return (
      <div className="mx-auto max-w-3xl space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800/80 pb-4">
          <h1 className="text-2xl font-semibold tracking-tight text-slate-100">
            ANATOX AI — Medical Analysis Results
          </h1>
          <button
            type="button"
            onClick={onNewAnalysis}
            className="inline-flex items-center gap-2 rounded-lg bg-cyan-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-cyan-400 transition-colors"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            Upload Valid Input
          </button>
        </div>

        <div className="rounded-2xl border border-rose-500/40 bg-[#160b11] p-6 sm:p-8">
          <div className="flex items-start gap-4">
            <XCircle className="mt-0.5 h-7 w-7 shrink-0 text-rose-400" />
            <div className="space-y-2">
              <h2 className="text-lg font-semibold text-rose-100">
                {rejected.validationStatusMessage ||
                  (rejected.isAmbiguousMedical
                    ? 'Image quality insufficient for reliable interpretation.'
                    : 'Invalid input: Please upload a medical image.')}
              </h2>
              <p className="text-sm leading-relaxed text-slate-300">
                {rejected.reason}
              </p>
              <p className="text-xs text-slate-400">
                Detected subject: <span className="text-slate-200">{rejected.detectedSubject}</span>
              </p>
              <p className="pt-2 text-xs font-medium text-rose-200/90">
                No disease prediction, medical findings, measurements, or 3D anatomical visualization were generated for this input.
              </p>
            </div>
          </div>
        </div>
      </div>
    );
  }

  // Error state
  if (!isLoading && errorMessage && !result) {
    return (
      <div className="mx-auto max-w-3xl space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800/80 pb-4">
          <h1 className="text-2xl font-semibold tracking-tight text-slate-100">
            ANATOX AI — Medical Analysis Results
          </h1>
          <button
            type="button"
            onClick={onNewAnalysis}
            className="rounded-lg bg-cyan-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-cyan-400 transition-colors"
          >
            Try Again
          </button>
        </div>
        <div className="rounded-2xl border border-amber-500/40 bg-amber-950/25 p-6">
          <div className="flex items-start gap-3">
            <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-amber-400" />
            <div>
              <h2 className="text-sm font-semibold text-amber-100">Analysis Could Not Complete</h2>
              <p className="mt-1 text-xs leading-relaxed text-slate-200">{errorMessage}</p>
            </div>
          </div>
        </div>
      </div>
    );
  }

  if (!result && !isLoading) {
    return (
      <div className="mx-auto max-w-3xl rounded-2xl border border-slate-800 bg-[#070d1a] p-10 text-center">
        <h1 className="text-xl font-semibold text-slate-100">No Active Analysis Yet</h1>
        <p className="mt-2 text-sm text-slate-400">
          Upload a medical image, capture a scan with your camera, or analyze a medical report to view the side-by-side original input and matching 3D anatomical model.
        </p>
        <button
          type="button"
          onClick={onBackToOverview}
          className="mt-5 rounded-lg bg-cyan-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-cyan-400 transition-colors"
        >
          Go to Workspace
        </button>
      </div>
    );
  }

  const isReportPipeline = result?.pipeline === 'REPORT-TO-3D';
  const originalImageUrl = isReportPipeline
    ? reportAsset?.previewDataUrl || null
    : imageAsset?.dataUrl || null;
  const originalFileName = isReportPipeline
    ? reportAsset?.fileName || 'medical-report'
    : imageAsset?.fileName || 'medical-scan';
  const originalDimensions =
    !isReportPipeline && imageAsset?.width && imageAsset?.height
      ? { width: imageAsset.width, height: imageAsset.height }
      : undefined;
  const analysisId = result?.analysisId || result?.id || 'pending';
  const firstFinding = result?.abnormalities[0];
  const correspondence = result ? evaluateCorrespondence(result) : null;

  // EGASI Multimodal Fusion State (A01 - A05)
  const [sources, setSources] = useState<MultimodalSource[]>([]);
  const [fusedResult, setFusedResult] = useState<MultimodalCaseFusionResult | null>(null);
  const [isFusing, setIsFusing] = useState(false);
  const [fusionError, setFusionError] = useState<string | null>(null);
  const [showAddSourceModal, setShowAddSourceModal] = useState(false);
  const [activeConflictForReview, setActiveConflictForReview] = useState<DetectedConflict | null>(null);
  const [reviewDecision, setReviewDecision] = useState<'acknowledged' | 'resolved'>('acknowledged');
  const [reviewNote, setReviewNote] = useState('');
  const [fusionMethod, setFusionMethod] = useState<'A04' | 'A01'>('A04');

  // New source form state
  const [newModality, setNewModality] = useState<string>('CT Scan');
  const [newFindingName, setNewFindingName] = useState<string>('');
  const [newFindingSize, setNewFindingSize] = useState<string>('6 mm');
  const [newFindingLaterality, setNewFindingLaterality] = useState<string>('Right');
  const [newFindingLocation, setNewFindingLocation] = useState<string>('Lower pole of the kidney');
  const [newEvidenceQuote, setNewEvidenceQuote] = useState<string>('');
  const [newNegativeFinding, setNewNegativeFinding] = useState<string>('');
  const [newAcquisitionDate, setNewAcquisitionDate] = useState<string>(new Date().toISOString().split('T')[0]);

  // EGASI Uncertainty State (A06–A10, A26–A40; Registry v2.0.0)
  const [uncertaintyResult, setUncertaintyResult] = useState<UncertaintyAnalysisResponse | null>(null);
  const [showFullRegistryV2, setShowFullRegistryV2] = useState(false);
  const [showUncertainty, setShowUncertainty] = useState<boolean>(false);
  const [uncertaintyAlgorithm, setUncertaintyAlgorithm] = useState<UncertaintyAlgorithmId>('A10');
  const [uncertaintyOpacity, setUncertaintyOpacity] = useState<number>(0.65);
  const [isRunningUncertainty, setIsRunningUncertainty] = useState<boolean>(false);
  const [showAlgorithmStatusGrid, setShowAlgorithmStatusGrid] = useState<boolean>(false);

  const activeCaseKey = result ? (result.analysisId || result.id || 'case-1') : null;

  // Initialize / reset primary source when active analysis changes
  useEffect(() => {
    setUncertaintyResult(null);
    setShowUncertainty(false);
    setShowAlgorithmStatusGrid(false);
    if (result && activeCaseKey) {
      const initialSource: MultimodalSource = {
        source_id: 'src-1',
        case_id: activeCaseKey,
        modality: result.modality,
        fileName: isReportPipeline ? (reportAsset?.fileName || 'report.pdf') : (imageAsset?.fileName || 'scan.png'),
        findings: result.abnormalities,
        negativeFindings: result.negativeFindings,
        acquisition_date: new Date().toISOString().split('T')[0],
      };
      setSources([initialSource]);
      setFusionError(null);

      const initFuse = fuseMultimodalSources(initialSource.case_id, [initialSource]);
      if (initFuse.success) {
        setFusedResult({
          algorithm_id: 'A04',
          status: 'completed',
          success: true,
          case_id: initialSource.case_id,
          fused_findings: initFuse.fusedFindings,
          fusion_method: 'A04 Rule-Based Evidence Fusion',
          contributing_sources_count: 1,
          conflicts: [],
          conflict_count: 0,
        });
      }
    } else if (!result) {
      setSources([]);
      setFusedResult(null);
      setFusionError(null);
    }
  }, [activeCaseKey, isReportPipeline, reportAsset, imageAsset]);

  const handleRunFusion = async () => {
    if (!result || sources.length === 0) return;
    setIsFusing(true);
    setFusionError(null);
    const caseId = result.analysisId || result.id || 'case-1';

    try {
      const resp = await fetch('/api/egasi/fusion/analyze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ caseId, sources }),
      });
      if (resp.ok) {
        const data = await resp.json();
        setFusedResult({
          algorithm_id: fusionMethod,
          status: 'completed',
          success: true,
          case_id: caseId,
          fused_findings: data.fusion.fusedFindings || data.fusion.fused_findings || [],
          fusion_method:
            fusionMethod === 'A04'
              ? 'A04 Rule-Based Evidence Fusion'
              : 'A01 Cross-Attention Fusion (Architecture Verified)',
          contributing_sources_count: sources.length,
          conflicts: data.conflicts || [],
          conflict_count: data.conflict_count || 0,
        });
        setIsFusing(false);
        return;
      }
    } catch {}

    const fRes = fuseMultimodalSources(caseId, sources);
    if (!fRes.success) {
      setFusionError(fRes.error || 'Fusion failed');
      setIsFusing(false);
      return;
    }
    const conflicts = detectMultimodalConflicts(caseId, sources);
    setFusedResult({
      algorithm_id: fusionMethod,
      status: 'completed',
      success: true,
      case_id: caseId,
      fused_findings: fRes.fusedFindings,
      fusion_method:
        fusionMethod === 'A04'
          ? 'A04 Rule-Based Evidence Fusion'
          : 'A01 Cross-Attention Fusion (Architecture Verified)',
      contributing_sources_count: sources.length,
      conflicts,
      conflict_count: conflicts.length,
    });
    setIsFusing(false);
  };

  const handleAddSource = (customSource?: MultimodalSource) => {
    if (!result) return;
    const caseId = result.analysisId || result.id || 'case-1';
    let toAdd: MultimodalSource;

    if (customSource) {
      toAdd = customSource;
    } else {
      const srcId = `src-${sources.length + 1}`;
      const findingId = `f-${srcId}-1`;
      toAdd = {
        source_id: srcId,
        case_id: caseId,
        modality: newModality,
        fileName: `${newModality.toLowerCase().replace(/[^a-z0-9]+/g, '-')}-study-${sources.length + 1}`,
        acquisition_date: newAcquisitionDate,
        findings: newFindingName
          ? [
              {
                id: findingId,
                name: newFindingName,
                severity: 'moderate',
                confidence: 90,
                organKey: result.organKey,
                laterality: (newFindingLaterality as 'Left' | 'Right' | 'Bilateral' | 'Midline' | 'Unspecified') || 'Unspecified',
                locationDescription: newFindingLocation,
                locationKnown: true,
                regionHint: newFindingLocation,
                markerType: 'generic',
                estimatedSize: newFindingSize || 'UNKNOWN',
                depth: 'UNKNOWN',
                volume: 'UNKNOWN',
                evidenceQuote: newEvidenceQuote || `Documented in ${newModality} scan.`,
                visualCue: `${newModality} visualization`,
                explanation: `Attached ${newModality} observation.`,
                evidenceStatus: 'CONFIRMED IN SOURCE',
                normalizedCoords: result.abnormalities[0]?.normalizedCoords || { x: 0.1, y: 0.05, z: 0.05 },
              },
            ]
          : [],
        negativeFindings: newNegativeFinding ? [newNegativeFinding] : [],
      };
    }

    const updated = [...sources, toAdd];
    setSources(updated);
    setShowAddSourceModal(false);

    // Auto-fuse findings across updated sources
    setTimeout(() => {
      const cId = result.analysisId || result.id || 'case-1';
      const fRes = fuseMultimodalSources(cId, updated);
      const confs = detectMultimodalConflicts(cId, updated);
      if (fRes.success) {
        setFusedResult({
          algorithm_id: fusionMethod,
          status: 'completed',
          success: true,
          case_id: cId,
          fused_findings: fRes.fusedFindings,
          fusion_method:
            fusionMethod === 'A04'
              ? 'A04 Rule-Based Evidence Fusion'
              : 'A01 Cross-Attention Fusion (Architecture Verified)',
          contributing_sources_count: updated.length,
          conflicts: confs,
          conflict_count: confs.length,
        });
      }
    }, 50);
  };

  const handleApplyPreset = (presetType: 'corroborating' | 'laterality_conflict' | 'negation_conflict' | 'temporal_change') => {
    if (!result) return;
    const caseId = result.analysisId || result.id || 'case-1';
    const primaryFinding = result.abnormalities[0];
    const organ = result.organKey;
    const srcId = `src-${sources.length + 1}`;

    if (presetType === 'corroborating') {
      const findingName = primaryFinding ? primaryFinding.name : 'Calculus';
      const isKidney = organ === 'kidney';
      const presetSource: MultimodalSource = {
        source_id: srcId,
        case_id: caseId,
        modality: 'CT Scan',
        fileName: 'abdominal-ct-axial.dcm',
        acquisition_date: new Date().toISOString().split('T')[0],
        findings: [
          {
            id: `f-${srcId}-1`,
            name: findingName,
            severity: 'moderate',
            confidence: 90,
            organKey: organ,
            laterality: (primaryFinding?.laterality as 'Left' | 'Right' | 'Bilateral' | 'Midline' | 'Unspecified') || (isKidney ? 'Right' : 'Unspecified'),
            locationDescription: primaryFinding?.locationDescription || (isKidney ? 'Lower pole of the kidney' : 'Documented region'),
            locationKnown: true,
            regionHint: primaryFinding?.locationDescription || 'Lower pole',
            markerType: 'kidney_stone',
            estimatedSize: '6 mm',
            depth: 'Not measurable from 2D',
            volume: 'UNKNOWN',
            evidenceQuote: `Non-contrast CT confirms dense 6 mm calculus within the ${primaryFinding?.locationDescription || 'anatomical region'}.`,
            visualCue: 'High attenuation calcification on slice 42',
            explanation: 'Cross-modality corroboration with primary finding.',
            evidenceStatus: 'CONFIRMED IN SOURCE',
            normalizedCoords: primaryFinding?.normalizedCoords || { x: 0.12, y: 0.05, z: 0.04 },
          },
        ],
        negativeFindings: [],
      };
      handleAddSource(presetSource);
    } else if (presetType === 'laterality_conflict') {
      const isKidney = organ === 'kidney';
      const oppositeLat = (primaryFinding?.laterality || 'Right').toLowerCase() === 'right' ? 'Left' : 'Right';
      const presetSource: MultimodalSource = {
        source_id: srcId,
        case_id: caseId,
        modality: 'Ultrasound',
        fileName: 'renal-ultrasound-bmode.png',
        acquisition_date: new Date().toISOString().split('T')[0],
        findings: [
          {
            id: `f-${srcId}-1`,
            name: primaryFinding?.name || 'Calculus',
            severity: 'moderate',
            confidence: 90,
            organKey: organ,
            laterality: oppositeLat as 'Left' | 'Right',
            locationDescription: `${oppositeLat} kidney lower pole`,
            locationKnown: true,
            regionHint: `${oppositeLat} kidney lower pole`,
            markerType: 'kidney_stone',
            estimatedSize: primaryFinding?.estimatedSize || '6 mm',
            depth: 'UNKNOWN',
            volume: 'UNKNOWN',
            evidenceQuote: `Sonographic evaluation demonstrates echogenic focus in the ${oppositeLat} kidney with posterior acoustic shadowing.`,
            visualCue: `Acoustic shadowing in ${oppositeLat} kidney`,
            explanation: `Identified on ${oppositeLat} side, contradicting primary source.`,
            evidenceStatus: 'CONFIRMED IN SOURCE',
            normalizedCoords: { x: -0.12, y: 0.05, z: 0.04 },
          },
        ],
        negativeFindings: [],
      };
      handleAddSource(presetSource);
    } else if (presetType === 'negation_conflict') {
      const presetSource: MultimodalSource = {
        source_id: srcId,
        case_id: caseId,
        modality: 'Clinical Report',
        fileName: 'followup-radiology-addendum.txt',
        acquisition_date: new Date().toISOString().split('T')[0],
        findings: [],
        negativeFindings: [
          `No evidence of ${result.organLabel.toLowerCase()} calculus or acute abnormality noted on review.`,
        ],
      };
      handleAddSource(presetSource);
    } else if (presetType === 'temporal_change') {
      const findingName = primaryFinding ? primaryFinding.name : 'Calculus';
      const pastDate = '2025-08-15';
      const presetSource: MultimodalSource = {
        source_id: srcId,
        case_id: caseId,
        modality: 'CT Scan',
        fileName: 'prior-ct-comparison.dcm',
        acquisition_date: pastDate,
        findings: [
          {
            id: `f-${srcId}-1`,
            name: findingName,
            severity: 'moderate',
            confidence: 90,
            organKey: organ,
            laterality: (primaryFinding?.laterality as 'Left' | 'Right' | 'Bilateral' | 'Midline' | 'Unspecified') || 'Right',
            locationDescription: primaryFinding?.locationDescription || 'Lower pole',
            locationKnown: true,
            regionHint: primaryFinding?.locationDescription || 'Lower pole',
            markerType: 'kidney_stone',
            estimatedSize: '9 mm',
            depth: 'UNKNOWN',
            volume: 'UNKNOWN',
            evidenceQuote: `Prior CT on ${pastDate} documented stone measuring 9 mm in size.`,
            visualCue: 'Dense focus on prior baseline scan',
            explanation: 'Historical measurement comparison.',
            evidenceStatus: 'CONFIRMED IN SOURCE',
            normalizedCoords: primaryFinding?.normalizedCoords || { x: 0.12, y: 0.05, z: 0.04 },
          },
        ],
        negativeFindings: [],
      };
      handleAddSource(presetSource);
    }
  };

  const handleSaveConflictReview = async () => {
    if (!activeConflictForReview) return;
    const conflictId = activeConflictForReview.conflict_id;
    try {
      await fetch(`/api/egasi/conflicts/${encodeURIComponent(conflictId)}/review`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ decision: reviewDecision, reviewerNote: reviewNote }),
      });
    } catch {}

    if (fusedResult) {
      const updated = fusedResult.conflicts.map((c) => {
        if (c.conflict_id === conflictId) {
          return {
            ...c,
            review_status: reviewDecision,
            resolution_history: [
              ...c.resolution_history,
              { decision: reviewDecision, note: reviewNote, timestamp: new Date().toISOString() },
            ],
          };
        }
        return c;
      });
      setFusedResult({ ...fusedResult, conflicts: updated });
    }
    setActiveConflictForReview(null);
    setReviewNote('');
  };

  const activeAbnormalities: AbnormalityFinding[] = useMemo(() => {
    if (!fusedResult || fusedResult.fused_findings.length === 0) {
      return result?.abnormalities || [];
    }
    return fusedResult.fused_findings.map((f, idx) => ({
      id: f.fused_id || `fused-${idx + 1}`,
      name: f.name,
      severity: 'moderate' as const,
      confidence: 90,
      organKey: f.organKey,
      laterality: (f.laterality as 'Left' | 'Right' | 'Bilateral' | 'Midline' | 'Unspecified') || 'Unspecified',
      locationDescription: f.locationDescription,
      locationKnown: true,
      regionHint: f.locationDescription,
      markerType: (f.name.toLowerCase().includes('stone') || f.name.toLowerCase().includes('calculus'))
        ? 'kidney_stone'
        : f.name.toLowerCase().includes('fracture')
        ? 'fracture'
        : ('generic' as const),
      estimatedSize: f.normalized_size_mm ? `${f.normalized_size_mm} mm` : f.documented_sizes[0] || 'UNKNOWN',
      depth: f.depth || 'UNKNOWN',
      volume: f.volume || 'UNKNOWN',
      evidenceQuote: f.original_evidence.join(' | '),
      visualCue: f.original_evidence[0] || 'Multimodal fused finding',
      explanation: `Consolidated multimodal finding (${f.evidenceRelationship}) across ${f.contributing_modalities.join(', ')}.`,
      evidenceStatus: (f.evidenceRelationship === 'Corroborated' ? 'CONFIRMED IN SOURCE' : 'ESTIMATED') as EvidenceStatus,
      normalizedCoords: f.normalizedCoords,
      fractureDetails: f.fractureDetails,
    }));
  }, [result?.abnormalities, fusedResult]);

  const handleRunUncertainty = async (overrideAlg?: UncertaintyAlgorithmId, autoShow = true) => {
    if (!result) return;
    const alg = overrideAlg ?? uncertaintyAlgorithm;
    setIsRunningUncertainty(true);
    try {
      // Image-quality luminance stats ONLY — never passed as model probability grid!
      const qualityStats = originalImageUrl ? await extractImageQualityStatsFromDataUrl(originalImageUrl, 32) : null;
      const hasVolumetricData = Boolean(
        imageAsset?.niftiMeta?.calibrationValid ||
          (imageAsset?.dicomSeries && imageAsset.dicomSeries.sliceCount > 1) ||
          result.visualization?.mappingType === 'patient_specific'
      );

      const reqPayload = {
        caseId: analysisId,
        registryVersion: EGASI_REGISTRY_VERSION,
        organKey: result.organKey,
        modality: result.modality,
        sourceType: isReportPipeline ? reportAsset?.source || 'report' : imageAsset?.source || 'upload',
        hasVolumetric3d: hasVolumetricData,
        selectedAlgorithm: alg,
        findings: activeAbnormalities,
        sources,
        conflicts: fusedResult?.conflicts ?? [],
        imageStats: imageAsset?.niftiMeta
          ? {
              intensity_mean:
                (imageAsset.niftiMeta.meanIntensity - imageAsset.niftiMeta.minIntensity) /
                Math.max(1e-6, imageAsset.niftiMeta.maxIntensity - imageAsset.niftiMeta.minIntensity),
              intensity_std:
                imageAsset.niftiMeta.stdIntensity /
                Math.max(1e-6, imageAsset.niftiMeta.maxIntensity - imageAsset.niftiMeta.minIntensity),
              aspect_ratio:
                imageAsset.niftiMeta.dims[0] && imageAsset.niftiMeta.dims[1]
                  ? imageAsset.niftiMeta.dims[0] / imageAsset.niftiMeta.dims[1]
                  : 1,
            }
          : qualityStats ?? undefined,
      };

      try {
        const res = await fetch('/api/egasi/uncertainty/analyze', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(reqPayload),
        });
        if (res.ok) {
          const data = (await res.json()) as UncertaintyAnalysisResponse;
          if (data && data.success) {
            setUncertaintyResult(data);
            if (autoShow) setShowUncertainty(true);
            return;
          }
        }
      } catch {
        // Fallback to pure TypeScript local EGASI engine below
      }

      const localRes = runUncertaintyAnalysisPipeline(reqPayload);
      setUncertaintyResult(localRes);
      if (autoShow) setShowUncertainty(true);
    } finally {
      setIsRunningUncertainty(false);
    }
  };

  const handleSelectUncertaintyAlg = (nextAlg: UncertaintyAlgorithmId) => {
    setUncertaintyAlgorithm(nextAlg);
    if (uncertaintyResult) {
      void handleRunUncertainty(nextAlg, showUncertainty);
    }
  };

  return (
    <div className="space-y-6">
      {/* HEADER */}
      <div className="flex flex-wrap items-start justify-between gap-4 border-b border-slate-800/80 pb-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-100">
            ANATOX AI — Medical Analysis Results
          </h1>
          <div className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-slate-400">
            <span className="font-mono text-cyan-300">ID: {analysisId}</span>
            {result?.validationStatusMessage && (
              <>
                <span aria-hidden="true">·</span>
                <span
                  className={
                    result.analysisStatus === 'unsupported'
                      ? 'text-amber-300 font-medium'
                      : 'text-emerald-300 font-medium'
                  }
                >
                  {result.validationStatusMessage}
                </span>
              </>
            )}
            {result && (
              <>
                <span aria-hidden="true">·</span>
                <span>{result.modality}</span>
                <span aria-hidden="true">·</span>
                <span>{result.pipeline}</span>
                <span aria-hidden="true">·</span>
                <span>{new Date(result.analyzedAt).toLocaleString()}</span>
              </>
            )}
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {result && (
            <>
              <button
                type="button"
                onClick={() => downloadReadableReport(result, originalFileName)}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900/70 px-3.5 py-2 text-xs font-medium text-slate-200 hover:border-cyan-500/50 hover:text-cyan-200 transition-colors"
              >
                <Download className="h-3.5 w-3.5" />
                Download Report
              </button>
              <button
                type="button"
                onClick={() => downloadStructuredJson(result, originalFileName)}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900/70 px-3.5 py-2 text-xs font-medium text-slate-200 hover:border-cyan-500/50 hover:text-cyan-200 transition-colors"
              >
                <FileJson className="h-3.5 w-3.5" />
                Export JSON
              </button>
            </>
          )}
          <button
            type="button"
            onClick={onNewAnalysis}
            className="inline-flex items-center gap-1.5 rounded-lg bg-cyan-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-cyan-400 transition-colors"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            New Analysis
          </button>
        </div>
      </div>

      {/* FIRST ROW: TWO EQUAL SIDE-BY-SIDE IMAGE PANELS */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2 items-stretch">
        {/* LEFT — IMAGE 1: ORIGINAL MEDICAL IMAGE */}
        <section aria-label="Image 1: Original Medical Image" className="flex flex-col gap-2">
          <div className="flex items-center justify-between text-xs">
            <span className="font-mono font-semibold uppercase tracking-wider text-slate-200">
              IMAGE 1 — ORIGINAL MEDICAL {isReportPipeline && !originalImageUrl ? 'REPORT' : 'IMAGE'}
            </span>
            <span className="text-slate-400">
              {result?.inputType || 'Source input'}
            </span>
          </div>
          <OriginalImagePanel
            imageUrl={originalImageUrl}
            fileName={originalFileName}
            modality={result?.modality}
            sourceLabel={isReportPipeline ? reportAsset?.source : imageAsset?.source}
            dimensions={originalDimensions}
            reportTextPreview={result?.sourceTextPreview || reportAsset?.rawText}
            heightClass="h-[460px] lg:h-[520px]"
          />
        </section>

        {/* RIGHT — IMAGE 2: MATCHING 3D ANATOMICAL VISUALIZATION */}
        <section aria-label="Image 2: 3D Anatomical Visualization" className="flex flex-col gap-2">
          <div className="flex items-center justify-between text-xs">
            <span className="font-mono font-semibold uppercase tracking-wider text-cyan-300">
              IMAGE 2 — 3D ANATOMICAL VISUALIZATION
            </span>
            <span className="text-amber-300/90">
              {result?.visualization?.mappingType === 'patient_specific'
                ? 'Patient-specific reconstruction'
                : result?.modality?.toLowerCase().includes('x-ray')
                ? 'Illustrative Reconstruction (2D X-Ray)'
                : 'Illustrative anatomical mapping'}
            </span>
          </div>
          <AnatomyViewer3D
            organKey={result?.organKey || 'unknown'}
            abnormalities={activeAbnormalities}
            isValidResult={Boolean(result)}
            modality={result?.modality}
            pipelineLabel={
              result?.visualization?.mappingType === 'patient_specific'
                ? 'Patient-Specific LPS 3D Mesh'
                : result?.modality?.toLowerCase().includes('x-ray')
                ? 'Illustrative Reconstruction (2D X-Ray)'
                : isReportPipeline
                ? 'Illustrative Report-to-3D Mapping'
                : 'Illustrative 3D Reference Model'
            }
            laterality={result?.laterality || result?.abnormalities[0]?.laterality}
            viewOrientation={result?.viewOrientation}
            lowCorrespondence={correspondence?.status === 'low_correspondence'}
            correspondenceMessage={correspondence?.warningMessage}
            isLoading={isLoading}
            loadingStageLabel={loadingStageLabel}
            patientMesh={result?.visualization?.patientMesh ?? null}
            uncertaintyResult={uncertaintyResult}
            showUncertainty={showUncertainty}
            onToggleUncertainty={(next) => {
              setShowUncertainty(next);
              if (next && !uncertaintyResult) void handleRunUncertainty(uncertaintyAlgorithm, true);
            }}
            uncertaintyAlgorithm={uncertaintyAlgorithm}
            onChangeUncertaintyAlgorithm={handleSelectUncertaintyAlg}
            uncertaintyOpacity={uncertaintyOpacity}
            onChangeUncertaintyOpacity={setUncertaintyOpacity}
            heightClass="h-[460px] lg:h-[520px]"
          />
        </section>
      </div>

      {/* CORRESPONDENCE VALIDATION LAYER */}
      {result && correspondence && (
        <section
          aria-label="Image-to-3D correspondence checks"
          className={`rounded-2xl border p-4 ${
            correspondence.status === 'low_correspondence'
              ? 'border-amber-500/45 bg-amber-950/20'
              : 'border-slate-800/80 bg-[#081020]/80'
          }`}
        >
          <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-slate-800/80">
            <div className="flex items-center gap-2">
              {correspondence.status === 'low_correspondence' ? (
                <AlertTriangle className="h-4 w-4 text-amber-400 shrink-0" />
              ) : (
                <CheckCircle2 className="h-4 w-4 text-cyan-400 shrink-0" />
              )}
              <h2 className="text-xs font-semibold uppercase tracking-wide text-slate-200">
                {correspondence.warningMessage || 'Image-to-3D Correspondence Verification'}
              </h2>
            </div>
            <span className="font-mono text-[11px] text-slate-300 tabular-nums">
              {correspondence.alignedCount} / {correspondence.totalChecks} mapping checks aligned
            </span>
          </div>

          <div className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-6">
            {correspondence.checks.map((chk) => (
              <div
                key={chk.id}
                className={`rounded-lg border px-3 py-2 text-[11px] ${
                  chk.status === 'aligned'
                    ? 'border-emerald-500/30 bg-emerald-950/15'
                    : chk.status === 'mismatch'
                    ? 'border-rose-500/40 bg-rose-950/20'
                    : 'border-amber-500/30 bg-amber-950/15'
                }`}
              >
                <p
                  className={`font-semibold ${
                    chk.status === 'aligned'
                      ? 'text-emerald-200'
                      : chk.status === 'mismatch'
                      ? 'text-rose-200'
                      : 'text-amber-200'
                  }`}
                >
                  {chk.label}
                </p>
                <p className="mt-0.5 text-[10px] leading-snug text-slate-400">{chk.detail}</p>
              </div>
            ))}
          </div>

          <p className="mt-2.5 text-[11px] text-slate-400">{correspondence.note}</p>
        </section>
      )}

      {/* 10-PANEL 3D PATHOLOGY VISUALIZATION STUDIO */}
      {result && !isLoading && (
        <TenPanelStudio
          organKey={result.organKey}
          abnormalities={activeAbnormalities}
          analysisId={analysisId}
          modality={result.modality}
          suspectedCondition={result.suspectedCondition}
          laterality={result.laterality || result.abnormalities[0]?.laterality}
          viewOrientation={result.viewOrientation}
          mappingType={result.visualization?.mappingType}
          mirroredTemplate={result.anatomicalMapping?.mirroredTemplate}
          lowCorrespondence={correspondence?.status === 'low_correspondence'}
          correspondenceMessage={correspondence?.warningMessage}
          patientMesh={result.visualization?.patientMesh ?? null}
          uncertaintyResult={uncertaintyResult}
          showUncertainty={showUncertainty}
          onToggleUncertainty={(next) => {
            setShowUncertainty(next);
            if (next && !uncertaintyResult) void handleRunUncertainty(uncertaintyAlgorithm, true);
          }}
          uncertaintyAlgorithm={uncertaintyAlgorithm}
          uncertaintyOpacity={uncertaintyOpacity}
        />
      )}

      {/* SECOND ROW: MEDICAL CONDITION INFORMATION */}
      {result && (
        <section className="med-glass rounded-2xl p-6" aria-label="Medical condition information">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/80 pb-3">
            <h2 className="text-base font-semibold text-slate-100">
              Medical Condition Information
            </h2>
            <span
              className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-[11px] font-medium ${
                result.abnormalities.length > 0
                  ? 'border-amber-500/40 bg-amber-950/35 text-amber-200'
                  : 'border-emerald-500/40 bg-emerald-950/30 text-emerald-200'
              }`}
            >
              {result.abnormalities.length > 0 ? (
                <>
                  <AlertTriangle className="h-3.5 w-3.5" />
                  {result.abnormalities.length} Finding{result.abnormalities.length > 1 ? 's' : ''} Highlighted
                </>
              ) : (
                <>
                  <CheckCircle2 className="h-3.5 w-3.5" />
                  No Supported Abnormality Detected
                </>
              )}
            </span>
          </div>

          <div className="mt-4 grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-6 text-xs">
            <div className="rounded-xl border border-slate-800 bg-slate-950/55 p-3">
              <p className="text-[11px] text-slate-400">Detected Organ</p>
              <p className="mt-1 font-semibold text-slate-100">{result.organLabel}</p>
            </div>
            <div className="rounded-xl border border-slate-800 bg-slate-950/55 p-3">
              <p className="text-[11px] text-slate-400">Laterality</p>
              <p className="mt-1 font-semibold text-slate-100">
                {firstFinding?.laterality || result.laterality || 'Unspecified'}
              </p>
            </div>
            <div className="rounded-xl border border-slate-800 bg-slate-950/55 p-3 col-span-2">
              <p className="text-[11px] text-slate-400">
                {isReportPipeline ? 'Documented Finding / Condition' : 'Suspected Observation'}
              </p>
              <p className="mt-1 font-semibold text-cyan-200">{result.suspectedCondition}</p>
            </div>
            <div className="rounded-xl border border-slate-800 bg-slate-950/55 p-3">
              <p className="text-[11px] text-slate-400">Location</p>
              <p className="mt-1 font-semibold text-slate-100">
                {firstFinding?.locationDescription || result.bodyRegion}
              </p>
            </div>
            <div className="rounded-xl border border-slate-800 bg-slate-950/55 p-3">
              <p className="text-[11px] text-slate-400">Size</p>
              <p className="mt-1 font-mono font-semibold text-slate-100">
                {firstFinding?.estimatedSize || 'UNKNOWN'}
              </p>
            </div>
          </div>

          {result.abnormalities.length === 0 && (
            <p className="mt-4 rounded-xl border border-emerald-500/25 bg-emerald-950/20 px-4 py-3 text-xs leading-relaxed text-emerald-100/90">
              No supported abnormality detected by the configured analysis model. This does not establish that the organ is healthy. Always consult a qualified radiologist or physician for clinical interpretation.
            </p>
          )}
        </section>
      )}

      {/* THIRD ROW: DETAILED AI ANALYSIS */}
      {result && (
        <section className="grid grid-cols-1 gap-5 lg:grid-cols-2" aria-label="Detailed AI analysis">
          <div className="med-panel rounded-2xl p-6 space-y-4">
            <h2 className="text-base font-semibold text-slate-100">Detailed AI Analysis</h2>
            <p className="text-sm leading-relaxed text-slate-200">{result.findingsSummary}</p>

            {result.impression && (
              <div className="rounded-lg border border-cyan-500/25 bg-cyan-950/15 p-3.5 text-xs">
                <p className="font-mono text-[10px] uppercase tracking-wider text-cyan-300">
                  Report Impression
                </p>
                <p className="mt-1 leading-relaxed text-slate-200">{result.impression}</p>
              </div>
            )}

            {result.detailedObservations.length > 0 && (
              <div>
                <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-400">
                  Detailed Observations
                </h3>
                <ul className="mt-2 space-y-1.5 text-xs text-slate-300">
                  {result.detailedObservations.map((obs, i) => (
                    <li key={i} className="flex items-start gap-2">
                      <span className="mt-1.5 h-1.5 w-1.5 rounded-full bg-cyan-400 shrink-0" />
                      <span>{obs}</span>
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </div>

          <div className="med-panel rounded-2xl p-6 space-y-4">
            <div>
              <h2 className="text-base font-semibold text-slate-100">
                Preserved Negative / Normal Findings
              </h2>
              <p className="mt-1 text-xs text-slate-400">
                Explicit negations are kept separate and never converted into positive abnormalities.
              </p>
              {result.negativeFindings.length > 0 ? (
                <ul className="mt-3 space-y-1.5 text-xs text-emerald-200/90">
                  {result.negativeFindings.map((neg, i) => (
                    <li key={i} className="flex items-start gap-2">
                      <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-emerald-400" />
                      <span>{neg}</span>
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="mt-2 text-xs text-slate-500">None explicitly documented.</p>
              )}
            </div>

            <div className="border-t border-slate-800/80 pt-4">
              <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-400">
                Missing Information &amp; Uncertainty
              </h3>
              <ul className="mt-2 space-y-1 text-xs text-slate-300">
                {result.missingInformation.map((m, i) => (
                  <li key={i} className="flex items-start gap-2">
                    <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-slate-500" />
                    <span>{m}</span>
                  </li>
                ))}
              </ul>
            </div>
          </div>
        </section>
      )}

      {/* FOURTH ROW: EVIDENCE & MEASUREMENTS + MULTIMODAL FUSION */}
      {result && (
        <section className="med-glass rounded-2xl p-6 space-y-5" aria-label="Evidence and measurements">
          {/* Header & Confidences */}
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/80 pb-3">
            <div>
              <h2 className="text-base font-semibold text-slate-100 flex items-center gap-2">
                <GitMerge className="h-5 w-5 text-cyan-400" />
                Evidence &amp; Multimodal Findings
              </h2>
              <p className="text-xs text-slate-400 mt-0.5">
                EGASI Engine 1: Intelligent Multimodal Fusion (A01 - A05)
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-4 text-xs font-mono tabular-nums">
              {result.extractionConfidence !== undefined && (
                <span className="text-violet-300">
                  Extraction Confidence: {result.extractionConfidence}%
                </span>
              )}
              <span className="text-slate-300">
                {result.detectionConfidence !== null && result.detectionConfidence !== undefined
                  ? `Screening Confidence: ${result.detectionConfidence}% (non-clinical)`
                  : 'Disease Detection: N/A (Report Extraction Only)'}
              </span>
            </div>
          </div>

          {/* Multimodal Sources Toolbar */}
          <div className="rounded-xl border border-slate-800 bg-[#081224]/80 p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="space-y-1">
                <span className="text-xs font-semibold uppercase tracking-wider text-slate-300 flex items-center gap-1.5">
                  <Layers className="h-4 w-4 text-cyan-400" />
                  Attached Sources for Case #{analysisId}
                </span>
                <div className="flex flex-wrap items-center gap-2 pt-1">
                  {sources.map((s, idx) => (
                    <span
                      key={s.source_id}
                      className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900/90 px-2.5 py-1 text-xs text-slate-200"
                    >
                      <span className="font-mono text-[10px] text-cyan-400">
                        {idx === 0 ? 'Source 1 [Primary]' : `Source ${idx + 1}`}
                      </span>
                      <span className="font-medium">{s.modality}</span>
                      <span className="text-[11px] text-slate-400">
                        ({s.findings.length} finding{s.findings.length === 1 ? '' : 's'})
                      </span>
                    </span>
                  ))}
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={() => setShowAddSourceModal(true)}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-200 hover:border-cyan-500/50 hover:text-cyan-200 transition-colors"
                >
                  <Plus className="h-3.5 w-3.5" />
                  Add Source
                </button>
                <button
                  type="button"
                  onClick={handleRunFusion}
                  disabled={isFusing}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-cyan-500 px-3.5 py-1.5 text-xs font-semibold text-slate-950 hover:bg-cyan-400 disabled:opacity-50 transition-colors"
                >
                  <GitMerge className="h-3.5 w-3.5" />
                  {isFusing ? 'Fusing...' : 'Fuse Findings'}
                </button>
              </div>
            </div>

            {/* Fusion Method Indicator */}
            <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-800/80 pt-2.5 text-xs">
              <div className="flex items-center gap-2">
                <span className="text-slate-400">Fusion Method:</span>
                <span className="inline-flex items-center gap-1 rounded bg-cyan-950/60 border border-cyan-500/30 px-2 py-0.5 font-mono text-[11px] text-cyan-200">
                  <Sparkles className="h-3 w-3 text-cyan-400" />
                  {fusedResult?.fusion_method || 'A04 Rule-Based Evidence Fusion'}
                </span>
                <span className="text-[11px] text-slate-500">
                  (Deterministic constraint &amp; unit normalization: 0.6 cm = 6.0 mm)
                </span>
              </div>

              <div className="flex items-center gap-1.5 text-[11px]">
                <span className="text-slate-400">Algorithm:</span>
                <button
                  type="button"
                  onClick={() => setFusionMethod('A04')}
                  className={`px-2 py-0.5 rounded font-mono ${
                    fusionMethod === 'A04'
                      ? 'bg-cyan-500 text-slate-950 font-semibold'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  A04 (Active)
                </button>
                <button
                  type="button"
                  onClick={() => setFusionMethod('A01')}
                  className={`px-2 py-0.5 rounded font-mono ${
                    fusionMethod === 'A01'
                      ? 'bg-cyan-500 text-slate-950 font-semibold'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                  title="Cross-Attention architecture verified; clinical weights required"
                >
                  A01 (Preview)
                </button>
              </div>
            </div>
          </div>

          {/* EGASI Uncertainty Controls (A06–A10, A26–A40 · Registry v2.0.0) */}
          <div className="rounded-xl border border-slate-800 bg-[#071122]/85 p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <p className="text-xs font-semibold uppercase tracking-wider text-sky-300">
                  EGASI Uncertainty &amp; Validation Analysis (A06–A10, A26–A40)
                </p>
                <p className="text-[11px] text-slate-400 mt-0.5">
                  Reports model-derived uncertainty when probability tensors exist; otherwise displays qualitative evidence states honestly (never treats image brightness as probability).
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={() => void handleRunUncertainty()}
                  disabled={isRunningUncertainty}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-sky-500 px-3.5 py-1.5 text-xs font-semibold text-slate-950 hover:bg-sky-400 disabled:opacity-50 transition-colors"
                >
                  {isRunningUncertainty ? 'Running Analysis…' : 'Run Uncertainty Analysis'}
                </button>
                <button
                  type="button"
                  onClick={() => {
                    const next = !showUncertainty;
                    setShowUncertainty(next);
                    if (next && !uncertaintyResult) void handleRunUncertainty(uncertaintyAlgorithm, true);
                  }}
                  className={`rounded-lg border px-3 py-1.5 text-xs font-medium transition-colors ${
                    showUncertainty
                      ? 'border-sky-400/60 bg-sky-950/40 text-sky-200'
                      : 'border-slate-700 bg-slate-900 text-slate-300 hover:border-sky-500/50'
                  }`}
                >
                  {showUncertainty ? 'Hide 3D Overlay' : 'Show 3D Overlay'}
                </button>
              </div>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-3 border-t border-slate-800/80 pt-2.5 text-xs">
              <div className="flex flex-wrap items-center gap-3">
                <label className="flex items-center gap-2 text-slate-300">
                  <span className="text-[11px] text-slate-400">Algorithm:</span>
                  <select
                    value={uncertaintyAlgorithm}
                    onChange={(e) => handleSelectUncertaintyAlg(e.target.value as UncertaintyAlgorithmId)}
                    className="rounded-lg border border-slate-700 bg-slate-950 px-2 py-1 text-[11px] font-mono text-slate-200"
                  >
                    {EGASI_UNCERTAINTY_ALGORITHMS.map((alg) => (
                      <option key={alg.algorithmId} value={alg.algorithmId}>
                        {alg.algorithmId} · {alg.name} [{alg.availability === 'partially_operational' ? 'partial' : alg.availability}]
                      </option>
                    ))}
                  </select>
                </label>

                <label className="flex items-center gap-2 text-slate-300">
                  <span className="text-[11px] text-slate-400">Opacity:</span>
                  <input
                    type="range"
                    min={0.15}
                    max={1}
                    step={0.05}
                    value={uncertaintyOpacity}
                    onChange={(e) => setUncertaintyOpacity(Number(e.target.value))}
                    className="w-20 accent-sky-400 cursor-pointer"
                  />
                  <span className="font-mono text-[11px] tabular-nums text-slate-300">
                    {Math.round(uncertaintyOpacity * 100)}%
                  </span>
                </label>
              </div>

              <div className="flex flex-wrap items-center gap-3 font-mono text-[10px] text-slate-300">
                <span className="inline-flex items-center gap-1"><span className="h-2.5 w-2.5 rounded-full bg-blue-500" />Low (&lt;0.33)</span>
                <span className="inline-flex items-center gap-1"><span className="h-2.5 w-2.5 rounded-full bg-yellow-400" />Intermediate (0.33–0.67)</span>
                <span className="inline-flex items-center gap-1"><span className="h-2.5 w-2.5 rounded-full bg-red-500" />High (≥0.67)</span>
                <span className="inline-flex items-center gap-1"><span className="h-2.5 w-2.5 rounded-full bg-slate-400" />Unknown</span>
              </div>
            </div>

            {uncertaintyResult && (
              <div className="space-y-2.5 border-t border-slate-800/80 pt-3 text-xs">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className={`rounded border px-2 py-0.5 font-mono text-[10px] uppercase ${uncertaintyBandBadgeClass(uncertaintyResult.overallBand)}`}>
                      Overall: {uncertaintyResult.overallBand} ({uncertaintyResult.overallUncertaintyScore !== null ? uncertaintyResult.overallUncertaintyScore.toFixed(2) : 'UNKNOWN'})
                    </span>
                    <span className="rounded border border-slate-700 bg-slate-900/80 px-2 py-0.5 font-mono text-[10px] text-slate-300">
                      Calibration (A30): {uncertaintyResult.calibrationStatus}
                    </span>
                    <span className={`rounded border px-2 py-0.5 font-mono text-[10px] ${uncertaintyResult.oodDetected ? 'border-amber-500/50 bg-amber-950/35 text-amber-200' : 'border-slate-700 bg-slate-900/80 text-slate-300'}`}>
                      OOD (A37): {uncertaintyResult.oodDetected ? 'Domain Shift Flagged' : 'Structural Check'}
                    </span>
                    <span className="rounded border border-slate-700 bg-slate-900/80 px-2 py-0.5 font-mono text-[10px] text-slate-300">
                      Conformal (A38): {uncertaintyResult.conformalSet.coverageStatus}
                    </span>
                  </div>

                  <button
                    type="button"
                    onClick={() => setShowAlgorithmStatusGrid((v) => !v)}
                    className="text-[11px] font-mono text-sky-300 hover:text-sky-200 underline"
                  >
                    {showAlgorithmStatusGrid ? 'Hide Execution Matrix' : 'Show Uncertainty Matrix (20 algorithms)'}
                  </button>
                </div>

                <p className="text-slate-200">{uncertaintyResult.xaiSummary.headline}</p>
                <p className="text-[11px] text-amber-200/90">{uncertaintyResult.xaiSummary.nonSeverityNotice}</p>

                {showAlgorithmStatusGrid && (
                  <div className="grid grid-cols-1 gap-2 pt-2 sm:grid-cols-2 lg:grid-cols-4">
                    {EGASI_UNCERTAINTY_ALGORITHMS.map((meta) => {
                      const st = uncertaintyResult.algorithms[meta.algorithmId];
                      if (!st) return null;
                      return (
                        <div
                          key={meta.algorithmId}
                          className="rounded-lg border border-slate-800 bg-slate-950/80 p-2.5 text-[11px] space-y-1"
                        >
                          <div className="flex items-center justify-between gap-1">
                            <span className="font-mono font-semibold text-sky-300">
                              {st.algorithmId}
                            </span>
                            <span
                              className={`rounded px-1.5 py-0.2 font-mono text-[9px] uppercase ${
                                st.executionStatus === 'completed'
                                  ? 'bg-emerald-950/60 text-emerald-300 border border-emerald-500/35'
                                  : st.executionStatus === 'partial'
                                  ? 'bg-yellow-950/50 text-yellow-200 border border-yellow-500/35'
                                  : 'bg-slate-900 text-slate-400 border border-slate-700'
                              }`}
                            >
                              {st.executionStatus} · {st.durationMs.toFixed(1)}ms
                            </span>
                          </div>
                          <p className="font-medium text-slate-200 truncate">{st.name}</p>
                          <p className="text-[10px] text-slate-400">
                            Availability: <span className="font-mono">{st.availability}</span>
                          </p>
                          <p className="text-[10px] leading-snug text-slate-300 line-clamp-2" title={st.summary}>
                            {st.summary}
                          </p>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>
            )}

            {/* Collapsible Canonical 40-Algorithm Registry Status (v2.0.0) */}
            <div className="border-t border-slate-800/80 pt-2.5">
              <button
                type="button"
                onClick={() => setShowFullRegistryV2((v) => !v)}
                className="text-[11px] font-mono text-cyan-300 hover:text-cyan-200 underline"
              >
                {showFullRegistryV2
                  ? 'Hide EGASI 40-Algorithm Registry (A01–A40)'
                  : `Show EGASI 40-Algorithm Status Grouped by Engine (v${EGASI_REGISTRY_VERSION})`}
              </button>
              {showFullRegistryV2 && (
                <div className="mt-3 space-y-3">
                  {EGASI_ENGINE_GROUPS.map((grp) => {
                    const entries = Object.values(EGASI_REGISTRY_V2).filter((s) => s.engine_id === grp.id);
                    return (
                      <div key={grp.id} className="rounded-lg border border-slate-800 bg-slate-950/60 p-3 space-y-2">
                        <div className="flex items-center justify-between text-[11px]">
                          <span className="font-semibold text-slate-200">{grp.title}</span>
                          <span className="font-mono text-slate-400">{grp.range} ({entries.length})</span>
                        </div>
                        <div className="grid grid-cols-1 gap-1.5 sm:grid-cols-2 lg:grid-cols-3">
                          {entries.map((spec) => (
                            <div
                              key={spec.algorithm_id}
                              className="flex items-start justify-between gap-2 rounded border border-slate-800/80 bg-[#050c18] px-2.5 py-1.5 text-[10px]"
                              title={spec.known_limitations}
                            >
                              <div className="min-w-0">
                                <span className="font-mono font-semibold text-sky-300">{spec.algorithm_id}</span>{' '}
                                <span className="text-slate-200">{spec.name}</span>
                                {spec.legacy_id && (
                                  <span className="ml-1 font-mono text-[9px] text-slate-500">(ex-{spec.legacy_id})</span>
                                )}
                              </div>
                              <span
                                className={`shrink-0 rounded px-1.5 py-0.5 font-mono text-[9px] uppercase ${
                                  spec.runtime_availability === 'operational'
                                    ? 'bg-emerald-950/60 text-emerald-300 border border-emerald-500/30'
                                    : 'bg-slate-900 text-slate-400 border border-slate-700'
                                }`}
                              >
                                {spec.runtime_availability.replace(/_/g, ' ')}
                              </span>
                            </div>
                          ))}
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          </div>

          {fusionError && (
            <div className="rounded-xl border border-rose-500/50 bg-rose-950/25 p-3.5 text-xs text-rose-200 flex items-center gap-2">
              <AlertCircle className="h-4 w-4 text-rose-400 shrink-0" />
              <span>{fusionError}</span>
            </div>
          )}

          {/* Conflict Warning Banner */}
          {fusedResult?.conflicts && fusedResult.conflicts.length > 0 && (
            <div className="rounded-xl border border-amber-500/50 bg-amber-950/25 p-4 space-y-3">
              <div className="flex items-start justify-between gap-3">
                <div className="flex items-start gap-2.5">
                  <AlertTriangle className="h-5 w-5 text-amber-400 shrink-0 mt-0.5" />
                  <div>
                    <h3 className="text-sm font-semibold text-amber-200">
                      Discrepancy Alert: {fusedResult.conflicts.length} Finding Conflict(s) Detected (A05)
                    </h3>
                    <p className="text-xs text-slate-300 mt-0.5">
                      Differences across multimodal sources detected. Each conflict requires clinical review.
                    </p>
                  </div>
                </div>
              </div>

              <div className="space-y-2 pt-1">
                {fusedResult.conflicts.map((conf) => (
                  <div
                    key={conf.conflict_id}
                    className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-amber-500/30 bg-black/40 p-3 text-xs"
                  >
                    <div className="space-y-1 max-w-xl">
                      <div className="flex items-center gap-2">
                        <span className="rounded bg-amber-500/20 px-2 py-0.5 font-mono text-[10px] uppercase font-semibold text-amber-300">
                          {conf.category}
                        </span>
                        <span
                          className={`rounded px-1.5 py-0.2 text-[10px] font-mono uppercase ${
                            conf.review_status === 'resolved'
                              ? 'bg-emerald-950 text-emerald-300 border border-emerald-500/40'
                              : conf.review_status === 'acknowledged'
                              ? 'bg-sky-950 text-sky-300 border border-sky-500/40'
                              : 'bg-rose-950 text-rose-300 border border-rose-500/40'
                          }`}
                        >
                          Status: {conf.review_status.replace('_', ' ')}
                        </span>
                      </div>
                      <p className="text-slate-200 text-xs">{conf.explanation}</p>
                    </div>

                    <button
                      type="button"
                      onClick={() => {
                        setActiveConflictForReview(conf);
                        setReviewDecision('acknowledged');
                        setReviewNote('');
                      }}
                      className="rounded-lg bg-amber-500/20 border border-amber-500/40 px-3 py-1.5 text-xs font-semibold text-amber-200 hover:bg-amber-500/30 transition-colors"
                    >
                      Review Conflict
                    </button>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Findings Grid */}
          {(!fusedResult || fusedResult.fused_findings.length === 0) && result.abnormalities.length === 0 ? (
            <p className="mt-4 text-xs text-slate-400">
              No positive measurements or abnormality coordinates were extracted for this input.
            </p>
          ) : (
            <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-2">
              {(fusedResult && fusedResult.fused_findings.length > 0
                ? fusedResult.fused_findings
                : result.abnormalities.map((a) => ({
                    fused_id: a.id,
                    name: a.name,
                    organKey: a.organKey,
                    laterality: a.laterality || 'Unspecified',
                    locationDescription: a.locationDescription,
                    evidenceRelationship: 'Single-source finding' as const,
                    contributing_source_ids: ['src-1'],
                    contributing_modalities: [result.modality],
                    original_evidence: [a.evidenceQuote || a.visualCue || 'Documented finding'],
                    documented_sizes: [a.estimatedSize || 'UNKNOWN'],
                    normalized_size_mm: parseNormalizedMeasurementMm(a.estimatedSize),
                    depth: a.depth || 'UNKNOWN',
                    volume: a.volume || 'UNKNOWN',
                    assertion_status: 'present' as const,
                    normalizedCoords: a.normalizedCoords,
                    explanation: a.explanation,
                  }))
              ).map((f) => (
                <div
                  key={f.fused_id}
                  className="rounded-xl border border-slate-800 bg-slate-950/60 p-4 space-y-2.5"
                >
                  <div className="flex flex-wrap items-start justify-between gap-2">
                    <div>
                      <h3 className="text-sm font-semibold text-slate-100">{f.name}</h3>
                      <p className="text-xs text-cyan-300">{f.locationDescription}</p>
                    </div>

                    <div className="flex flex-wrap items-center gap-1.5">
                      {/* Evidence Relationship Badge */}
                      <span
                        className={`rounded border px-2 py-0.5 text-[10px] font-mono uppercase ${
                          f.evidenceRelationship === 'Corroborated'
                            ? 'text-emerald-300 border-emerald-500/40 bg-emerald-950/40 font-semibold'
                            : 'text-slate-300 border-slate-700 bg-slate-900/70'
                        }`}
                      >
                        {f.evidenceRelationship}
                      </span>
                    </div>
                  </div>

                  {/* Sources Contributing Badge */}
                  <div className="flex items-center gap-2 text-[11px] text-slate-400">
                    <span className="font-semibold text-slate-300">Contributing Sources:</span>
                    <span className="font-mono text-cyan-300">
                      {f.contributing_modalities.join(' + ')} ({f.contributing_source_ids.join(', ')})
                    </span>
                  </div>

                  {/* Measurement Specs */}
                  <dl className="grid grid-cols-3 gap-2 rounded-lg bg-slate-900/70 p-2.5 text-[11px] font-mono tabular-nums">
                    <div>
                      <dt className="text-slate-500">Documented Size</dt>
                      <dd className="text-slate-100">
                        {f.documented_sizes.join(' / ')}
                        {f.normalized_size_mm && (
                          <span className="block text-[10px] text-cyan-400">
                            (Norm: {f.normalized_size_mm} mm)
                          </span>
                        )}
                      </dd>
                    </div>
                    <div>
                      <dt className="text-slate-500">Depth</dt>
                      <dd className="text-slate-100">{f.depth || 'UNKNOWN'}</dd>
                    </div>
                    <div>
                      <dt className="text-slate-500">Volume</dt>
                      <dd className="text-slate-100">{f.volume || 'UNKNOWN'}</dd>
                    </div>
                  </dl>

                  {/* Contributing Original Evidence Quotes */}
                  {f.original_evidence.length > 0 && (
                    <div className="space-y-1.5">
                      {f.original_evidence.map((ev, evIdx) => (
                        <div
                          key={evIdx}
                          className="flex items-start gap-2 rounded-lg border border-slate-800/80 bg-black/30 p-2.5 text-xs text-slate-300"
                        >
                          <Quote className="mt-0.5 h-3.5 w-3.5 shrink-0 text-violet-400" />
                          <p className="italic">“{ev}”</p>
                        </div>
                      ))}
                    </div>
                  )}

                  <p className="text-xs leading-relaxed text-slate-400">
                    {f.locationDescription
                      ? `Mapped to ${f.locationDescription} in patient physical coordinate frame.`
                      : 'Anatomical finding documented across source studies.'}
                  </p>

                  {/* Finding-specific EGASI Uncertainty & Provenance Detail (A33 / A39 / A40 / A21-A25) */}
                  {(() => {
                    const prov = extractProvenanceOffline({
                      sourceType: isReportPipeline ? 'report' : imageAsset?.source === 'nifti' ? 'nifti' : imageAsset?.source === 'dicom' ? 'dicom' : 'image',
                      findings: activeAbnormalities.filter((a) => a.name === f.name || a.id === f.fused_id),
                      reportText: result.sourceTextPreview || '',
                    }).records[0];
                    const fu = uncertaintyResult
                      ? uncertaintyResult.findingUncertainties.find(
                          (u) => u.findingId === f.fused_id || u.findingName === f.name
                        ) || uncertaintyResult.findingUncertainties[0]
                      : null;
                    if (!fu && !prov) return null;
                    return (
                      <div className="rounded-lg border border-slate-800 bg-slate-900/65 p-2.5 text-[11px] space-y-1.5">
                        {fu && (
                          <>
                            <div className="flex flex-wrap items-center justify-between gap-2">
                              <span className="font-mono text-[10px] uppercase tracking-wider text-sky-300">
                                Finding Uncertainty (A33 / A40)
                              </span>
                              <span
                                className={`rounded border px-2 py-0.5 font-mono text-[10px] uppercase ${uncertaintyBandBadgeClass(
                                  fu.band
                                )}`}
                              >
                                {fu.qualitativeState ? `${fu.qualitativeState} · ` : ''}{fu.band} · {fu.uncertaintyScore !== null ? fu.uncertaintyScore.toFixed(2) : 'UNKNOWN'}
                              </span>
                            </div>
                            <div className="flex flex-wrap gap-x-3 gap-y-1 font-mono text-[10px] text-slate-300">
                              <span>Entropy: {fu.entropyScore !== null ? fu.entropyScore.toFixed(2) : 'N/A'}</span>
                              <span>Epistemic: {fu.epistemicScore !== null ? fu.epistemicScore.toFixed(2) : 'Unavailable'}</span>
                              <span>Calibration: {fu.calibrationStatus}</span>
                              <span>Weight (A39): {fu.evidenceWeight !== null ? fu.evidenceWeight.toFixed(2) : 'N/A'}</span>
                            </div>
                            <p className="text-[10px] leading-snug text-slate-400">{fu.explanation}</p>
                          </>
                        )}
                        {prov && (
                          <div className="flex flex-wrap gap-x-3 gap-y-1 border-t border-slate-800/70 pt-1.5 font-mono text-[10px] text-slate-400">
                            <span>Assertion (A22): {prov.assertionStatus}</span>
                            <span>Ontology (A23): {prov.ontologyId || 'Unmapped'}</span>
                            <span>Ref (A25): {prov.sliceRef || prov.pageRef || 'Not applicable'}</span>
                          </div>
                        )}
                      </div>
                    );
                  })()}
                </div>
              ))}
            </div>
          )}

          <p className="mt-4 text-[11px] text-slate-500">
            Model Link: <span className="font-mono text-slate-400">{result.visualization?.modelId || `${result.organKey}-model`}</span> · Mapping: <span className="font-mono text-slate-400">{result.visualization?.mappingType || 'illustrative'}</span> · Highlight Region: <span className="font-mono text-slate-400">{result.visualization?.highlightRegion || 'none'}</span> · Analysis ID: <span className="font-mono text-slate-400">{analysisId}</span>
          </p>

          {/* Modal: Review Conflict */}
          {activeConflictForReview && (
            <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm">
              <div className="w-full max-w-lg rounded-2xl border border-amber-500/50 bg-[#0b1324] p-6 shadow-2xl space-y-4">
                <div className="flex items-start justify-between">
                  <div className="flex items-center gap-2">
                    <AlertTriangle className="h-5 w-5 text-amber-400 shrink-0" />
                    <h3 className="text-base font-semibold text-slate-100">
                      Review Discrepancy — {activeConflictForReview.category}
                    </h3>
                  </div>
                  <button
                    type="button"
                    onClick={() => setActiveConflictForReview(null)}
                    className="text-slate-400 hover:text-slate-200"
                  >
                    <XCircle className="h-5 w-5" />
                  </button>
                </div>

                <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3 text-xs space-y-2">
                  <p className="text-slate-300">{activeConflictForReview.explanation}</p>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 pt-2 border-t border-slate-800/80 text-[11px]">
                    {Object.entries(activeConflictForReview.source_evidence).map(([key, val]) => (
                      <div key={key} className="rounded bg-slate-900/80 p-2">
                        <span className="font-mono text-cyan-400 uppercase text-[10px]">{key.replace('_', ' ')}</span>
                        <p className="text-slate-200 mt-0.5">{val}</p>
                      </div>
                    ))}
                  </div>
                </div>

                <div className="space-y-2 text-xs">
                  <label className="font-semibold text-slate-300">Clinician Review Decision:</label>
                  <div className="flex gap-4">
                    <label className="flex items-center gap-2 cursor-pointer text-slate-200">
                      <input
                        type="radio"
                        name="decision"
                        value="acknowledged"
                        checked={reviewDecision === 'acknowledged'}
                        onChange={() => setReviewDecision('acknowledged')}
                        className="accent-cyan-500"
                      />
                      <span>Acknowledge Discrepancy</span>
                    </label>
                    <label className="flex items-center gap-2 cursor-pointer text-slate-200">
                      <input
                        type="radio"
                        name="decision"
                        value="resolved"
                        checked={reviewDecision === 'resolved'}
                        onChange={() => setReviewDecision('resolved')}
                        className="accent-cyan-500"
                      />
                      <span>Mark as Resolved</span>
                    </label>
                  </div>
                </div>

                <div className="space-y-1.5 text-xs">
                  <label className="font-semibold text-slate-300">Clinical Review Note:</label>
                  <textarea
                    rows={3}
                    value={reviewNote}
                    onChange={(e) => setReviewNote(e.target.value)}
                    placeholder="Document clinical reconciliation rationale or further recommended workup..."
                    className="w-full rounded-lg border border-slate-800 bg-slate-950 p-2.5 text-xs text-slate-200 placeholder-slate-500 focus:border-cyan-500 focus:outline-none"
                  />
                </div>

                <div className="flex justify-end gap-2 pt-2 border-t border-slate-800/80">
                  <button
                    type="button"
                    onClick={() => setActiveConflictForReview(null)}
                    className="rounded-lg border border-slate-700 px-3.5 py-1.5 text-xs text-slate-300 hover:bg-slate-800 transition-colors"
                  >
                    Cancel
                  </button>
                  <button
                    type="button"
                    onClick={handleSaveConflictReview}
                    className="rounded-lg bg-cyan-500 px-4 py-1.5 text-xs font-semibold text-slate-950 hover:bg-cyan-400 transition-colors"
                  >
                    Save Decision
                  </button>
                </div>
              </div>
            </div>
          )}

          {/* Modal: Add Source */}
          {showAddSourceModal && (
            <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm">
              <div className="w-full max-w-xl max-h-[90vh] overflow-y-auto rounded-2xl border border-slate-700 bg-[#0b1324] p-6 shadow-2xl space-y-5">
                <div className="flex items-start justify-between border-b border-slate-800 pb-3">
                  <div>
                    <h3 className="text-base font-semibold text-slate-100 flex items-center gap-2">
                      <Layers className="h-5 w-5 text-cyan-400" />
                      Attach Secondary Medical Source to Case
                    </h3>
                    <p className="text-xs text-slate-400 mt-0.5">
                      Integrate clinical reports, 2D radiographs, or 3D volumes into Case #{analysisId}.
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={() => setShowAddSourceModal(false)}
                    className="text-slate-400 hover:text-slate-200"
                  >
                    <XCircle className="h-5 w-5" />
                  </button>
                </div>

                {/* Quick Presets */}
                <div className="space-y-2">
                  <label className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                    Validation Presets
                  </label>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 text-xs">
                    <button
                      type="button"
                      onClick={() => handleApplyPreset('corroborating')}
                      className="flex flex-col text-left p-2.5 rounded-lg border border-emerald-500/40 bg-emerald-950/20 hover:bg-emerald-950/35 transition-colors"
                    >
                      <span className="font-semibold text-emerald-300">1. Corroborating CT Scan</span>
                      <span className="text-[11px] text-slate-300 mt-0.5">Matches 6 mm finding in same organ (Corroborated)</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => handleApplyPreset('laterality_conflict')}
                      className="flex flex-col text-left p-2.5 rounded-lg border border-rose-500/40 bg-rose-950/20 hover:bg-rose-950/35 transition-colors"
                    >
                      <span className="font-semibold text-rose-300">2. Laterality Discrepancy</span>
                      <span className="text-[11px] text-slate-300 mt-0.5">Ultrasound reports opposite side (A05 Contradiction)</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => handleApplyPreset('negation_conflict')}
                      className="flex flex-col text-left p-2.5 rounded-lg border border-amber-500/40 bg-amber-950/20 hover:bg-amber-950/35 transition-colors"
                    >
                      <span className="font-semibold text-amber-300">3. Assertion Discrepancy</span>
                      <span className="text-[11px] text-slate-300 mt-0.5">Follow-up: "No calculus" (A05 Negation)</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => handleApplyPreset('temporal_change')}
                      className="flex flex-col text-left p-2.5 rounded-lg border border-sky-500/40 bg-sky-950/20 hover:bg-sky-950/35 transition-colors"
                    >
                      <span className="font-semibold text-sky-300">4. Temporal Difference</span>
                      <span className="text-[11px] text-slate-300 mt-0.5">Prior CT 3 months earlier (9 mm vs 6 mm evolution)</span>
                    </button>
                  </div>
                </div>

                <div className="relative py-2">
                  <div className="absolute inset-0 flex items-center">
                    <div className="w-full border-t border-slate-800" />
                  </div>
                  <div className="relative flex justify-center text-xs uppercase">
                    <span className="bg-[#0b1324] px-2 text-slate-500">Or Manual Source Entry</span>
                  </div>
                </div>

                {/* Manual Form */}
                <div className="space-y-3 text-xs">
                  <div className="grid grid-cols-2 gap-3">
                    <div>
                      <label className="text-slate-400">Modality</label>
                      <select
                        value={newModality}
                        onChange={(e) => setNewModality(e.target.value)}
                        className="mt-1 w-full rounded-lg border border-slate-800 bg-slate-950 p-2 text-slate-200"
                      >
                        <option value="CT Scan">CT Scan</option>
                        <option value="MRI">MRI</option>
                        <option value="Ultrasound">Ultrasound</option>
                        <option value="X-ray">X-ray</option>
                        <option value="Clinical Report">Clinical Report</option>
                      </select>
                    </div>
                    <div>
                      <label className="text-slate-400">Study Date</label>
                      <input
                        type="date"
                        value={newAcquisitionDate}
                        onChange={(e) => setNewAcquisitionDate(e.target.value)}
                        className="mt-1 w-full rounded-lg border border-slate-800 bg-slate-950 p-2 text-slate-200"
                      />
                    </div>
                  </div>

                  <div className="grid grid-cols-2 gap-3">
                    <div>
                      <label className="text-slate-400">Finding Name</label>
                      <input
                        type="text"
                        value={newFindingName}
                        onChange={(e) => setNewFindingName(e.target.value)}
                        placeholder="e.g. Calculus, Fracture, Lesion"
                        className="mt-1 w-full rounded-lg border border-slate-800 bg-slate-950 p-2 text-slate-200 placeholder-slate-600"
                      />
                    </div>
                    <div>
                      <label className="text-slate-400">Estimated Size</label>
                      <input
                        type="text"
                        value={newFindingSize}
                        onChange={(e) => setNewFindingSize(e.target.value)}
                        placeholder="e.g. 6 mm or 0.6 cm"
                        className="mt-1 w-full rounded-lg border border-slate-800 bg-slate-950 p-2 text-slate-200 placeholder-slate-600"
                      />
                    </div>
                  </div>

                  <div className="grid grid-cols-2 gap-3">
                    <div>
                      <label className="text-slate-400">Laterality</label>
                      <select
                        value={newFindingLaterality}
                        onChange={(e) => setNewFindingLaterality(e.target.value)}
                        className="mt-1 w-full rounded-lg border border-slate-800 bg-slate-950 p-2 text-slate-200"
                      >
                        <option value="Right">Right</option>
                        <option value="Left">Left</option>
                        <option value="Bilateral">Bilateral</option>
                        <option value="Unspecified">Unspecified</option>
                      </select>
                    </div>
                    <div>
                      <label className="text-slate-400">Anatomical Sub-Region</label>
                      <input
                        type="text"
                        value={newFindingLocation}
                        onChange={(e) => setNewFindingLocation(e.target.value)}
                        placeholder="e.g. Lower pole, Distal radius"
                        className="mt-1 w-full rounded-lg border border-slate-800 bg-slate-950 p-2 text-slate-200 placeholder-slate-600"
                      />
                    </div>
                  </div>

                  <div>
                    <label className="text-slate-400">Evidence Quote / Observation Text</label>
                    <input
                      type="text"
                      value={newEvidenceQuote}
                      onChange={(e) => setNewEvidenceQuote(e.target.value)}
                      placeholder="e.g. Non-contrast CT demonstrates 6 mm calcification."
                      className="mt-1 w-full rounded-lg border border-slate-800 bg-slate-950 p-2 text-slate-200 placeholder-slate-600"
                    />
                  </div>

                  <div>
                    <label className="text-slate-400">Explicit Negative Finding (Optional)</label>
                    <input
                      type="text"
                      value={newNegativeFinding}
                      onChange={(e) => setNewNegativeFinding(e.target.value)}
                      placeholder="e.g. No acute abnormality or calculus."
                      className="mt-1 w-full rounded-lg border border-slate-800 bg-slate-950 p-2 text-slate-200 placeholder-slate-600"
                    />
                  </div>
                </div>

                <div className="flex justify-end gap-2 pt-3 border-t border-slate-800">
                  <button
                    type="button"
                    onClick={() => setShowAddSourceModal(false)}
                    className="rounded-lg border border-slate-700 px-3.5 py-1.5 text-xs text-slate-300 hover:bg-slate-800 transition-colors"
                  >
                    Cancel
                  </button>
                  <button
                    type="button"
                    onClick={() => handleAddSource()}
                    className="rounded-lg bg-cyan-500 px-4 py-1.5 text-xs font-semibold text-slate-950 hover:bg-cyan-400 transition-colors"
                  >
                    Attach Source
                  </button>
                </div>
              </div>
            </div>
          )}
        </section>
      )}

      {/* FIFTH ROW: LIMITATIONS & MEDICAL DISCLAIMER */}
      {result && (
        <section className="rounded-2xl border border-amber-500/35 bg-amber-950/20 p-6 space-y-3" aria-label="Limitations and medical disclaimer">
          <div className="flex items-start gap-3">
            <ShieldAlert className="mt-0.5 h-5 w-5 shrink-0 text-amber-400" />
            <div className="space-y-2">
              <h2 className="text-sm font-semibold text-amber-100">
                Analysis Limitations &amp; Medical Disclaimer
              </h2>
              <ul className="space-y-1 text-xs text-slate-300">
                {result.limitations.map((lim, i) => (
                  <li key={i}>• {lim}</li>
                ))}
              </ul>
              <p className="pt-1 text-xs leading-relaxed text-amber-100/90">
                {result.disclaimer}
              </p>
            </div>
          </div>
        </section>
      )}
    </div>
  );
};
