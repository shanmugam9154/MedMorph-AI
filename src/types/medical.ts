export type OrganKey =
  | 'lungs'
  | 'brain'
  | 'heart'
  | 'liver'
  | 'kidney'
  | 'spine'
  | 'bone'
  | 'wrist'
  | 'unknown';

export type ModalityType =
  | 'X-ray'
  | 'CT Scan'
  | 'MRI'
  | 'Ultrasound'
  | 'Medical Report'
  | 'Other Medical';

export type SeverityLevel = 'normal' | 'low' | 'moderate' | 'high';

export type EvidenceStatus = 'CONFIRMED IN SOURCE' | 'ESTIMATED' | 'UNKNOWN';

export type PathologyMarkerType =
  | 'kidney_stone'
  | 'lung_opacity'
  | 'lesion'
  | 'fracture'
  | 'generic';

export type PipelineKind = 'REPORT-TO-3D' | 'SCAN-TO-3D';

export type SevenStageStep =
  | 'uploading'
  | 'validating'
  | 'analyzing'
  | 'extracting'
  | 'mapping'
  | 'generating3d'
  | 'rendering';

export type PipelineStage =
  | 'idle'
  | 'uploaded'
  | 'validating'
  | 'invalid'
  | 'extracting'
  | 'analyzing'
  | 'generating3d'
  | 'complete'
  | 'error';

export type AppRoute =
  | 'overview'
  | 'results'
  | 'image-analysis'
  | 'report-analysis'
  | 'camera'
  | 'viewer'
  | 'history'
  | 'about';

export interface DicomMetadata {
  isDicom: true;
  modality?: string;
  bodyPartExamined?: string;
  studyDate?: string;
  seriesDescription?: string;
  rows: number;
  columns: number;
  bitsAllocated: number;
  samplesPerPixel: number;
  photometricInterpretation?: string;
  windowCenter?: number;
  windowWidth?: number;
  rescaleSlope?: number;
  rescaleIntercept?: number;
  transferSyntaxUid?: string;
  pixelSpacing?: string;
  sliceThickness?: string;
  instanceNumber?: number;
  sliceLocation?: number;
  frameCount?: number;
}

export interface DicomSeriesSlice {
  fileName: string;
  instanceNumber: number;
  sliceLocation?: number;
  dataUrl: string;
  meta: DicomMetadata;
}

export interface DicomSeriesSummary {
  sliceCount: number;
  modality: string;
  bodyPartExamined: string;
  pixelSpacing?: string;
  sliceThickness?: string;
  rows: number;
  columns: number;
  reconstructionReady: boolean;
  reconstructionNote: string;
  slices: DicomSeriesSlice[];
}

export type FractureType =
  | 'hairline'
  | 'displaced'
  | 'non_displaced'
  | 'comminuted'
  | 'transverse'
  | 'oblique'
  | 'spiral'
  | 'intra_articular'
  | 'unspecified';

export type FractureBonePart =
  | 'radius'
  | 'ulna'
  | 'scaphoid'
  | 'carpal'
  | 'metacarpal'
  | 'femur_shaft'
  | 'femur_neck'
  | 'proximal'
  | 'distal'
  | 'unspecified';

export interface FractureDetails {
  fractureType: FractureType;
  affectedBone: FractureBonePart;
  displacementSupported: boolean;
  displacementDirection?: 'dorsal' | 'volar' | 'radial' | 'ulnar' | 'lateral' | 'medial' | 'none';
  angulationDeg?: number;
  fragmentCount?: number;
  fractureGapSupported: boolean;
  intraArticular?: boolean;
}

export interface AbnormalityFinding {
  id: string;
  name: string;
  severity: SeverityLevel;
  organKey?: OrganKey;
  laterality?: 'Left' | 'Right' | 'Bilateral' | 'Midline' | 'Unspecified';
  markerType?: PathologyMarkerType;
  locationDescription: string;
  regionHint: string;
  normalizedCoords: {
    x: number;
    y: number;
    z: number;
  };
  estimatedSize: string;
  depth?: string;
  volume?: string;
  confidence: number;
  evidenceStatus: EvidenceStatus;
  evidenceQuote?: string;
  pageRef?: string;
  sourceStatusLabel?: string; // e.g., "Documented finding" | "Visual estimate" | "Uncertain interpretation"
  locationKnown?: boolean;
  isUncertain?: boolean;
  fractureDetails?: FractureDetails;
  visualCue: string;
  explanation: string;
}

export interface ModelInfo {
  engine: string;
  pipeline: PipelineKind;
  specializedMedicalModel: boolean;
  reconstructionType: 'illustrative_anatomical_reference' | 'patient_specific_volumetric';
  backendRuntime: string;
}

export interface PatientMeshFragment {
  fragmentId: string;
  label: string;
  isFractureFragment?: boolean;
  voxelCount: number;
  centroidMm: [number, number, number];
  vertices: number[];
  indices: number[];
  normals?: number[];
}

export interface PatientMeshPayload {
  mappingType: 'patient_specific';
  orientation: 'LPS' | 'RAS';
  originMm: [number, number, number];
  spacingMm: [number, number, number];
  direction?: number[];
  sliceCount: number;
  voxelCount: number;
  segmentationEngine: string;
  organLabel: string;
  vertices: number[];
  indices: number[];
  normals?: number[];
  verticesCount: number;
  facesCount: number;
  centroidMm: [number, number, number];
  bboxMm: {
    min: [number, number, number];
    max: [number, number, number];
  };
  lesionCenterMm?: [number, number, number];
  fragments?: PatientMeshFragment[];
}

export interface VisualizationSpec {
  modelId: string;
  mappingType: 'illustrative' | 'patient_specific';
  highlightRegion: string;
  meshUrl: string | null;
  patientMesh?: PatientMeshPayload | null;
}

export interface AnatomicalMappingSummary {
  organKey: OrganKey;
  region: string;
  laterality: string;
  viewOrientation: string;
  mirroredTemplate: boolean;
  templateDisclosure: string;
}

export interface MedicalAnalysisResult {
  valid: true;
  id?: string;
  analysisId?: string;
  originalImageRef?: string;
  status?: 'completed' | 'inconclusive';
  analysisStatus?: 'completed' | 'inconclusive' | 'unsupported';
  validationStatusMessage?: string;
  pipeline: PipelineKind;
  inputType: string;
  modality: ModalityType;
  organ?: OrganKey;
  organKey: OrganKey;
  organLabel: string;
  bodyRegion: string;
  laterality?: string;
  viewOrientation: string;
  suspectedCondition: string;
  overallStatus: 'unremarkable' | 'possible_finding' | 'documented_finding' | 'inconclusive';
  findingsSummary: string;
  detailedObservations: string[];
  negativeFindings: string[];
  missingInformation: string[];
  abnormalities: AbnormalityFinding[];
  findings?: AbnormalityFinding[];
  anatomicalMapping?: AnatomicalMappingSummary;
  visualization?: VisualizationSpec;
  visualizationModel?: string;
  markerCoordinates?: Array<{
    findingId: string;
    name: string;
    x: number;
    y: number;
    z: number;
  }>;
  correspondenceStatus?: string;
  impression?: string;
  sourceTextPreview?: string;
  extractionConfidence?: number; // Report OCR/NLP extraction confidence only
  detectionConfidence?: number | null; // Disease detection confidence (null when only report extraction ran)
  confidence: number;
  confidenceNote: string;
  imageQualityAssessment: string;
  recommendations: string[];
  limitations: string[];
  disclaimer: string;
  modelInfo: ModelInfo;
  analyzedAt: string;
}

export interface RejectedInputResult {
  valid: false;
  rejectionMessage: string;
  validationStatusMessage?: string;
  detectedSubject: string;
  reason: string;
  isAmbiguousMedical?: boolean;
  isUnsupportedMedical?: boolean;
  confidence: number;
  analyzedAt: string;
}

export type AnalyzeApiResponse = MedicalAnalysisResult | RejectedInputResult;

export interface AnalysisHistoryEntry {
  id: string;
  fileName: string;
  source: 'upload' | 'camera' | 'report' | 'dicom' | 'nifti' | 'model3d' | 'sample';
  thumbnailDataUrl: string;
  dicomMeta?: DicomMetadata;
  result: MedicalAnalysisResult;
  savedAt: string;
}

export interface NiftiMetadata {
  isNifti: true;
  dims: number[];
  voxelSpacingMm: [number, number, number];
  datatypeCode: number;
  datatypeName: string;
  sliceCount: number;
  minIntensity: number;
  maxIntensity: number;
  meanIntensity: number;
  stdIntensity: number;
  orientationCode: 'RAS' | 'LPS' | 'UNKNOWN';
  calibrationValid: boolean;
  volumeBase64?: string;
}

export interface Uploaded3DModelMeta {
  is3DModel: true;
  format: 'glb' | 'gltf' | 'obj' | 'stl';
  meshCount: number;
  vertexCount: number;
  faceCount: number;
  boundingBoxSize: [number, number, number];
}

export interface UploadedImageAsset {
  fileName: string;
  mimeType: string;
  dataUrl: string;
  base64: string;
  source: 'upload' | 'camera' | 'report' | 'dicom' | 'nifti' | 'model3d' | 'sample';
  sizeBytes: number;
  width?: number;
  height?: number;
  dicomMeta?: DicomMetadata;
  dicomSeries?: DicomSeriesSummary;
  niftiMeta?: NiftiMetadata;
  uploaded3DMeta?: Uploaded3DModelMeta;
  uploadedPatientMesh?: PatientMeshPayload;
}

export interface UploadedReportAsset {
  fileName: string;
  mimeType: 'application/pdf' | 'image/jpeg' | 'image/png' | 'text/plain';
  base64?: string;
  rawText?: string;
  previewDataUrl?: string;
  sizeBytes: number;
  source: 'pdf' | 'image' | 'text' | 'demo';
}

export interface BackendHealthStatus {
  ok: boolean;
  geminiConfigured: boolean;
  backend: string;
  specializedClinicalModelConfigured: boolean;
  dicomParserAvailable: boolean;
  pythonFastApiAttached: boolean;
}

// ==============================================================================
// EGASI Phase 2: Intelligent Multimodal Fusion Types
// ==============================================================================

export interface MultimodalSource {
  source_id: string;
  case_id: string;
  modality: ModalityType | string;
  study_id?: string;
  acquisition_date?: string;
  fileName?: string;
  findings: AbnormalityFinding[];
  negativeFindings?: string[];
  modelInfo?: ModelInfo;
  processing_status?: 'completed' | 'pending' | 'failed';
}

export type EvidenceRelationship =
  | 'Corroborated'
  | 'Single-source finding'
  | 'Complementary evidence'
  | 'Conflicting evidence'
  | 'Insufficient information'
  | 'Unmatched finding';

export interface FusedFinding {
  fused_id: string;
  name: string;
  organKey: OrganKey;
  laterality: string;
  locationDescription: string;
  evidenceRelationship: EvidenceRelationship;
  contributing_source_ids: string[];
  contributing_modalities: string[];
  original_evidence: string[];
  documented_sizes: string[];
  normalized_size_mm?: number | null;
  depth?: string;
  volume?: string;
  assertion_status: 'present' | 'suspected' | 'negated' | 'unknown';
  normalizedCoords: { x: number; y: number; z: number };
  fractureDetails?: FractureDetails;
}

export interface DetectedConflict {
  conflict_id: string;
  case_id: string;
  category:
    | 'Laterality Discrepancy'
    | 'Assertion Discrepancy'
    | 'Incompatible Measurements'
    | 'Temporal Measurement Difference'
    | 'Anatomical Region Discrepancy';
  severity: 'low' | 'moderate' | 'high';
  related_findings: string[];
  source_evidence: Record<string, string>;
  explanation: string;
  review_status: 'pending_review' | 'acknowledged' | 'resolved';
  resolution_history: Array<{ decision: string; note: string; timestamp?: string }>;
}

export interface MultimodalCaseFusionResult {
  algorithm_id: 'A04' | 'A01';
  status: string;
  success: boolean;
  case_id: string;
  fused_findings: FusedFinding[];
  fusion_method: string;
  contributing_sources_count?: number;
  conflicts: DetectedConflict[];
  conflict_count: number;
}

// ==============================================================================
// EGASI Phase 3: Advanced Uncertainty & Validation Types (A06–A10, A26–A40)
// Registry v2.0.0 — legacy A11–A25 migrated to A26–A40
// ==============================================================================

export type UncertaintyAlgorithmId =
  | 'A06' | 'A07' | 'A08' | 'A09' | 'A10'
  | 'A26' | 'A27' | 'A28' | 'A29' | 'A30'
  | 'A31' | 'A32' | 'A33' | 'A34' | 'A35'
  | 'A36' | 'A37' | 'A38' | 'A39' | 'A40';

export type AlgorithmRuntimeAvailability =
  | 'operational'
  | 'partially_operational'
  | 'model_weights_required'
  | 'dependency_required'
  | 'unavailable';

export type AlgorithmExecutionState = 'completed' | 'partial' | 'unavailable' | 'skipped' | 'error';

export type UncertaintyBand = 'low' | 'intermediate' | 'high' | 'unknown';

export type QualitativeEvidenceState =
  | 'Documented'
  | 'Suspected'
  | 'Negated'
  | 'Conflicting'
  | 'Approximate location'
  | 'Unknown'
  | 'Unsupported';

export interface FindingUncertaintyDetail {
  findingId: string;
  findingName: string;
  region: string;
  normalizedCoords: { x: number; y: number; z: number };
  uncertaintyScore: number | null; // 0..1 when model probabilities exist, null when unknown/unavailable
  band: UncertaintyBand;
  qualitativeState?: QualitativeEvidenceState;
  aleatoricScore: number | null;
  epistemicScore: number | null;
  entropyScore: number | null;
  boundaryScore: number | null;
  calibrationStatus: 'calibrated' | 'uncalibrated' | 'unknown';
  evidenceWeight: number | null;
  drivers: string[];
  explanation: string;
}

export interface UncertaintyGridHeatmap {
  width: number;
  height: number;
  values: Array<number | null>; // Row-major normalized 0..1, or null = Grey/unknown
  mode: 'voxel_slice' | 'surface_projection' | 'boundary_band' | 'multiscale' | 'unavailable';
  meanUncertainty: number | null;
  maxUncertainty: number | null;
  unknownFraction: number;
}

export interface SingleAlgorithmExecutionResult {
  algorithmId: UncertaintyAlgorithmId;
  legacyId?: string;
  name: string;
  engine: string;
  availability: AlgorithmRuntimeAvailability;
  executionStatus: AlgorithmExecutionState;
  durationMs: number;
  summary: string;
  metrics: Record<string, number | string | boolean | null>;
  limitations: string[];
  reason?: string;
}

export interface UncertaintyAnalysisResponse {
  success: boolean;
  registryVersion?: string;
  caseId: string;
  selectedAlgorithm: UncertaintyAlgorithmId;
  analyzedAt: string;
  overallUncertaintyScore: number | null;
  overallBand: UncertaintyBand;
  calibrationStatus: 'calibrated' | 'uncalibrated' | 'unknown';
  oodDetected: boolean;
  oodScore: number | null;
  algorithms: Record<UncertaintyAlgorithmId, SingleAlgorithmExecutionResult>;
  findingUncertainties: FindingUncertaintyDetail[];
  heatmapGrid: UncertaintyGridHeatmap;
  activeLearningQueue: Array<{
    targetId: string;
    label: string;
    acquisitionScore: number;
    reason: string;
  }>;
  conformalSet: {
    alpha: number;
    qHat: number | null;
    coverageStatus: 'guaranteed' | 'uncalibrated_unknown';
    exchangeabilityVerified?: boolean;
    predictionSet: string[];
  };
  xaiSummary: {
    headline: string;
    nonSeverityNotice: string;
    primaryDrivers: string[];
    clinicalReviewAction: string;
  };
}

// ==============================================================================
// EGASI Engines 3, 4, 5 Types (A11–A25)
// ==============================================================================

export interface SpatialRelationshipEdge {
  sourceId: string;
  targetId: string;
  relation: 'INSIDE' | 'CONTAINS' | 'INTERSECTS' | 'OVERLAPS' | 'NEAR' | 'DISJOINT' | 'CLOSEST_TO';
  distanceMm: number | null;
  calibrated: boolean;
  method: string;
  note?: string;
}

export interface LongitudinalFindingMatch {
  matchStatus: 'matched' | 'new' | 'resolved' | 'ambiguous';
  previousFindingId?: string;
  currentFindingId?: string;
  findingName: string;
  organKey: string;
  laterality: string;
  distanceMm: number | null;
  previousVolumeMm3?: number | null;
  currentVolumeMm3?: number | null;
  volumeDeltaMm3?: number | null;
  percentageChange?: number | null;
  reason: string;
}

export interface ProvenanceRecord {
  findingId: string;
  findingName: string;
  sourceType: string;
  evidenceQuote?: string;
  charStart?: number;
  charEnd?: number;
  pageRef?: string | null;
  sliceRef?: string | null;
  assertionStatus: 'present' | 'suspected' | 'negated' | 'historical' | 'hypothetical' | 'unknown';
  ontologyId: string | null;
  externalOntologyId: string | null;
  landmarkMapped: boolean;
  allowsPositiveOverlay: boolean;
  disclaimer: string;
}
