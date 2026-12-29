import type { MedicalAnalysisResult } from '../types/medical';

export interface CorrespondenceCheckItem {
  id: string;
  label: string;
  status: 'aligned' | 'warning' | 'mismatch';
  detail: string;
}

export interface CorrespondenceReport {
  status: 'aligned' | 'partial' | 'low_correspondence';
  alignedCount: number;
  totalChecks: number;
  warningMessage: string | null;
  checks: CorrespondenceCheckItem[];
  note: string;
}

const KNOWN_REGION_KEYWORDS = [
  'upper',
  'lower',
  'mid',
  'middle',
  'pole',
  'pelvis',
  'hilum',
  'lobe',
  'apex',
  'basal',
  'base',
  'lingula',
  'frontal',
  'parietal',
  'occipital',
  'temporal',
  'cerebell',
  'brainstem',
  'pons',
  'ventricle',
  'atrium',
  'aort',
  'coronary',
  'lad',
  'gallbladder',
  'cervical',
  'thoracic',
  'lumbar',
  'sacr',
  'shaft',
  'neck',
  'head',
  'distal',
  'proximal',
  'condyle',
  'radius',
  'radial',
  'ulna',
  'ulnar',
  'carpal',
  'scaphoid',
  'lunate',
  'styloid',
  'wrist',
  'metacarp',
  'fracture',
];

/**
 * Deterministic structural validation comparing Image 1 analysis metadata
 * against the 3D anatomical mapping rendered in Image 2.
 * Never fabricates a diagnostic or 80% accuracy score.
 */
export function evaluateCorrespondence(result: MedicalAnalysisResult): CorrespondenceReport {
  const checks: CorrespondenceCheckItem[] = [];

  // 1. Organ identity mapping
  const organKnown = result.organKey !== 'unknown';
  checks.push({
    id: 'organ',
    label: 'Organ Identity',
    status: organKnown ? 'aligned' : 'mismatch',
    detail: organKnown
      ? `Mapped to ${result.organKey}-model (${result.organLabel})`
      : 'Unrecognized organ — refusing to display unrelated placeholder anatomy.',
  });

  // 2. Laterality mathematical consistency (Anterior frame: Patient Right = -X, Left = +X)
  let latStatus: CorrespondenceCheckItem['status'] = 'warning';
  let latDetail = 'Laterality not confirmed from source input.';
  if (result.abnormalities.length > 0) {
    const ab = result.abnormalities[0];
    const lat = (ab.laterality || '').toLowerCase();
    const loc = (ab.locationDescription || '').toLowerCase();
    const x = ab.normalizedCoords.x;
    if (ab.locationKnown === false) {
      latStatus = 'warning';
      latDetail = 'Location unspecified — laterality alignment not verified on 3D model.';
    } else if (result.organKey === 'wrist') {
      // Dedicated Left & Right wrist models:
      // Right wrist: radius = -X, ulna = +X | Left wrist: radius = +X, ulna = -X
      const isLeftWrist = lat === 'left';
      const expectedRadiusSign = isLeftWrist ? 1 : -1;
      const mentionsRadius = loc.includes('radius') || loc.includes('radial') || loc.includes('scaphoid') || loc.includes('trapez');
      const mentionsUlna = loc.includes('ulna') || loc.includes('ulnar') || loc.includes('triquetrum') || loc.includes('pisiform') || loc.includes('hamate');
      if (mentionsRadius && x * expectedRadiusSign < -0.05) {
        latStatus = 'mismatch';
        latDetail = `Radial/ulnar mismatch on ${isLeftWrist ? 'left' : 'right'} wrist: radial finding at X=${x.toFixed(2)}.`;
      } else if (mentionsUlna && x * expectedRadiusSign > 0.05) {
        latStatus = 'mismatch';
        latDetail = `Radial/ulnar mismatch on ${isLeftWrist ? 'left' : 'right'} wrist: ulnar finding at X=${x.toFixed(2)}.`;
      } else if (isLeftWrist || lat === 'right') {
        latStatus = 'aligned';
        latDetail = `Dedicated ${isLeftWrist ? 'Left' : 'Right'} wrist model verified (X=${x.toFixed(2)}).`;
      } else {
        latStatus = 'warning';
        latDetail = `Wrist laterality unspecified (defaulted to right-wrist geometry; X=${x.toFixed(2)}).`;
      }
    } else if (lat === 'left' && x <= 0) {
      latStatus = 'mismatch';
      latDetail = `Laterality mismatch: finding says Left, marker X=${x.toFixed(2)}.`;
    } else if (lat === 'right' && x >= 0) {
      latStatus = 'mismatch';
      latDetail = `Laterality mismatch: finding says Right, marker X=${x.toFixed(2)}.`;
    } else if (lat === 'left' || lat === 'right') {
      latStatus = 'aligned';
      latDetail = `${ab.laterality} verified (anterior view X=${x.toFixed(2)}).`;
    } else {
      latStatus = 'warning';
      latDetail = 'Laterality unspecified in source input.';
    }
  } else if (result.laterality && /^(left|right|bilateral)$/i.test(result.laterality)) {
    latStatus = 'aligned';
    latDetail = `Organ-level laterality reported as ${result.laterality} (no focal lesion to register).`;
  }
  checks.push({
    id: 'laterality',
    label: 'Laterality (L/R)',
    status: latStatus,
    detail: latDetail,
  });

  // 3. Anatomical region landmark mapping
  let regionStatus: CorrespondenceCheckItem['status'] = 'warning';
  let regionDetail = 'Whole-organ reference only — no localized finding to verify against source anatomy.';
  if (result.abnormalities.length > 0) {
    const ab = result.abnormalities[0];
    const loc = (ab.locationDescription || '').toLowerCase();
    const matched = KNOWN_REGION_KEYWORDS.some((kw) => loc.includes(kw));
    if (ab.locationKnown === false) {
      regionStatus = 'warning';
      regionDetail = 'Specific anatomical sub-region unknown — marker withheld.';
    } else {
      regionStatus = matched ? 'aligned' : 'warning';
      regionDetail = matched
        ? `Mapped to landmark: ${ab.locationDescription}`
        : `Coarse region only: ${ab.locationDescription}`;
    }
  }
  checks.push({
    id: 'region',
    label: 'Anatomical Region',
    status: regionStatus,
    detail: regionDetail,
  });

  // 4. Pathology marker type correspondence
  let markerStatus: CorrespondenceCheckItem['status'] = 'warning';
  let markerDetail = 'No localized pathology marker placed (zero supported focal findings).';
  if (result.abnormalities.length > 0) {
    const ab = result.abnormalities[0];
    const mType = ab.markerType || 'generic';
    if (ab.locationKnown === false) {
      markerStatus = 'warning';
      markerDetail = 'Marker withheld because anatomical sub-location is unspecified.';
    } else {
      markerStatus = mType !== 'generic' ? 'aligned' : 'warning';
      markerDetail = `Marker geometry: ${mType.replace('_', ' ')}`;
    }
  }
  checks.push({
    id: 'marker',
    label: 'Abnormality Marker',
    status: markerStatus,
    detail: markerDetail,
  });

  // 5. Camera orientation alignment
  const view = (result.viewOrientation || '').toLowerCase();
  const hasExplicitView = /ap|pa|anterior|posterior|lateral|sagittal|axial|coronal|report/.test(view);
  checks.push({
    id: 'orientation',
    label: 'View Orientation',
    status: hasExplicitView ? 'aligned' : 'warning',
    detail: hasExplicitView
      ? `Synced to ${result.viewOrientation}`
      : `Orientation indeterminate (${result.viewOrientation || 'default anterior'})`,
  });

  // 6. True spatial / pixel-level 3D registration (never aligned on 2D scans or illustrative templates!)
  const mesh = result.visualization?.patientMesh;
  const isVolumetricModality = result.modality === 'CT Scan' || result.modality === 'MRI';
  const hasCalibratedMesh = Boolean(
    mesh &&
      mesh.mappingType === 'patient_specific' &&
      Array.isArray(mesh.vertices) &&
      mesh.vertices.length >= 9 &&
      Array.isArray(mesh.spacingMm) &&
      mesh.spacingMm.length === 3
  );
  const isPatientSpecific =
    result.visualization?.mappingType === 'patient_specific' &&
    isVolumetricModality &&
    hasCalibratedMesh;

  checks.push({
    id: 'registration',
    label: 'Spatial Registration',
    status: isPatientSpecific ? 'aligned' : 'warning',
    detail: isPatientSpecific
      ? `Volumetric segmentation mesh preserves calibrated ${mesh!.orientation} spacing (${mesh!.spacingMm.map((n) => n.toFixed(2)).join('×')} mm).`
      : isVolumetricModality
      ? 'Illustrative template only — multi-slice DICOM/NIfTI Marching Cubes / TotalSegmentator mask not active.'
      : `2D ${result.modality} uses illustrative anatomical reference only — cannot claim patient-specific 3D reconstruction.`,
  });

  const alignedCount = checks.filter((c) => c.status === 'aligned').length;
  const hasMismatch = checks.some((c) => c.status === 'mismatch');

  const status: CorrespondenceReport['status'] =
    !organKnown || hasMismatch
      ? 'low_correspondence'
      : isPatientSpecific && alignedCount === checks.length
      ? 'aligned'
      : 'partial';

  return {
    status,
    alignedCount,
    totalChecks: checks.length,
    warningMessage:
      status === 'low_correspondence'
        ? 'LOW VISUAL CORRESPONDENCE — Anatomical visualization requires improved mapping.'
        : status === 'partial'
        ? 'PARTIAL / ILLUSTRATIVE MAPPING — Organ model loaded, but pixel-level image-to-3D registration is not verified.'
        : null,
    checks,
    note: isPatientSpecific
      ? 'Derived from volumetric segmentation masks preserving physical millimeter spacing and LPS orientation.'
      : 'Organ selection alone does NOT prove image-to-3D correspondence. Full alignment requires calibrated CT/MRI volumetric segmentation (MONAI / TotalSegmentator + DICOM spacing).',
  };
}
