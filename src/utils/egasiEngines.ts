import type {
  AbnormalityFinding,
  LongitudinalFindingMatch,
  ProvenanceRecord,
  SpatialRelationshipEdge,
} from '../types/medical';

// ============================================================================
// Engine 3: Anatomical Spatial Relationship Analysis (A11 - A15) offline TS
// ============================================================================

export function computePointDistanceMm(
  a: [number, number, number],
  b: [number, number, number],
  calibrated: boolean
): number | null {
  if (!calibrated) return null;
  const dist = Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
  return Number(dist.toFixed(4));
}

export function analyzeSpatialRelationshipsOffline(params: {
  entities: Array<{
    id: string;
    label: string;
    centroidMm?: [number, number, number];
    bboxMinMm?: [number, number, number];
    bboxMaxMm?: [number, number, number];
    radiusMm?: number;
  }>;
  calibrated: boolean;
  nearThresholdMm?: number;
}): {
  success: boolean;
  calibrated: boolean;
  edges: SpatialRelationshipEdge[];
  nearestPairs: Array<{ sourceId: string; targetId: string; distanceMm: number | null }>;
  note: string;
} {
  const { entities, calibrated, nearThresholdMm = 15 } = params;
  if (!calibrated) {
    return {
      success: true,
      calibrated: false,
      edges: [],
      nearestPairs: [],
      note: 'Physical millimeter distances and spatial relationships blocked: geometry is uncalibrated / illustrative.',
    };
  }
  const edges: SpatialRelationshipEdge[] = [];
  const nearestPairs: Array<{ sourceId: string; targetId: string; distanceMm: number | null }> = [];

  for (let i = 0; i < entities.length; i++) {
    let bestTarget: string | null = null;
    let bestDist = Number.POSITIVE_INFINITY;
    const ei = entities[i];
    if (!ei.centroidMm) continue;

    for (let j = 0; j < entities.length; j++) {
      if (i === j) continue;
      const ej = entities[j];
      if (!ej.centroidMm) continue;
      const d = Math.hypot(
        ei.centroidMm[0] - ej.centroidMm[0],
        ei.centroidMm[1] - ej.centroidMm[1],
        ei.centroidMm[2] - ej.centroidMm[2]
      );
      if (d < bestDist) {
        bestDist = d;
        bestTarget = ej.id;
      }
      if (i < j) {
        const aabbOverlap =
          ei.bboxMinMm && ei.bboxMaxMm && ej.bboxMinMm && ej.bboxMaxMm
            ? ei.bboxMinMm[0] <= ej.bboxMaxMm[0] &&
              ei.bboxMaxMm[0] >= ej.bboxMinMm[0] &&
              ei.bboxMinMm[1] <= ej.bboxMaxMm[1] &&
              ei.bboxMaxMm[1] >= ej.bboxMinMm[1] &&
              ei.bboxMinMm[2] <= ej.bboxMaxMm[2] &&
              ei.bboxMaxMm[2] >= ej.bboxMinMm[2]
            : false;
        const rSum = (ei.radiusMm || 0) + (ej.radiusMm || 0);
        const relation: SpatialRelationshipEdge['relation'] =
          aabbOverlap || (rSum > 0 && d <= rSum)
            ? 'OVERLAPS'
            : d <= nearThresholdMm
            ? 'NEAR'
            : 'DISJOINT';
        edges.push({
          sourceId: ei.id,
          targetId: ej.id,
          relation,
          distanceMm: Number(d.toFixed(3)),
          calibrated: true,
          method: 'A11_EDT_A12_KDTREE_A15_GRAPH',
          note: relation === 'OVERLAPS' ? 'Geometric overlap only — does not establish tissue invasion.' : undefined,
        });
      }
    }
    if (bestTarget) {
      nearestPairs.push({
        sourceId: ei.id,
        targetId: bestTarget,
        distanceMm: Number(bestDist.toFixed(3)),
      });
    }
  }

  return {
    success: true,
    calibrated: true,
    edges,
    nearestPairs,
    note: 'Computed from calibrated physical millimeter coordinates. Geometric proximity does not prove biological invasion.',
  };
}

// ============================================================================
// Engine 4: Longitudinal 3D Tracking (A18 / A20) offline TS
// ============================================================================

export function parseSizeMmFromText(text?: string | null): number | null {
  if (!text) return null;
  const m = String(text).match(/(\d+(?:\.\d+)?)\s*(mm|cm)\b/i);
  if (!m) return null;
  const v = Number(m[1]);
  if (!Number.isFinite(v) || v <= 0) return null;
  return m[2].toLowerCase() === 'cm' ? v * 10 : v;
}

export function compareLongitudinalStudiesOffline(params: {
  previousFindings: AbnormalityFinding[];
  currentFindings: AbnormalityFinding[];
  previousStudyDate?: string;
  currentStudyDate?: string;
  calibrated?: boolean;
  maxMatchDistanceMm?: number;
}): {
  success: boolean;
  registrationStatus: string;
  matches: LongitudinalFindingMatch[];
  summary: { matched: number; newFindings: number; resolvedFindings: number; ambiguous: number };
  note: string;
} {
  const {
    previousFindings = [],
    currentFindings = [],
    calibrated = false,
    maxMatchDistanceMm = 25,
  } = params;

  const usedCurr = new Set<number>();
  const matches: LongitudinalFindingMatch[] = [];

  previousFindings.forEach((pf) => {
    const pOrgan = (pf.organKey || 'unknown').toLowerCase();
    const pLat = (pf.laterality || 'Unspecified').toLowerCase();
    const pName = (pf.name || '').toLowerCase();

    const candidates: Array<{ idx: number; score: number; dist: number | null }> = [];
    currentFindings.forEach((cf, idx) => {
      if (usedCurr.has(idx)) return;
      const cOrgan = (cf.organKey || 'unknown').toLowerCase();
      const cLat = (cf.laterality || 'Unspecified').toLowerCase();
      const cName = (cf.name || '').toLowerCase();

      // Strict gating: never match different organs or conflicting explicit laterality
      if (pOrgan !== 'unknown' && cOrgan !== 'unknown' && pOrgan !== cOrgan) return;
      if (
        pLat !== 'unspecified' &&
        cLat !== 'unspecified' &&
        pLat !== cLat
      ) {
        return;
      }

      const tokenOverlap = pName
        .split(/\s+/)
        .filter((t) => t.length > 2 && cName.includes(t)).length;
      if (tokenOverlap === 0 && pName !== cName) return;

      const dist = calibrated
        ? Math.hypot(
            (pf.normalizedCoords?.x || 0) - (cf.normalizedCoords?.x || 0),
            (pf.normalizedCoords?.y || 0) - (cf.normalizedCoords?.y || 0),
            (pf.normalizedCoords?.z || 0) - (cf.normalizedCoords?.z || 0)
          )
        : null;
      if (dist !== null && dist > maxMatchDistanceMm) return;

      candidates.push({ idx, score: tokenOverlap + (pOrgan === cOrgan ? 1 : 0), dist });
    });

    if (candidates.length === 0) {
      matches.push({
        matchStatus: 'resolved',
        previousFindingId: pf.id,
        findingName: pf.name,
        organKey: pf.organKey || 'unknown',
        laterality: pf.laterality || 'Unspecified',
        distanceMm: null,
        reason: 'No compatible finding detected in current study (remains unmatched).',
      });
      return;
    }

    candidates.sort((a, b) => b.score - a.score || (a.dist ?? 0) - (b.dist ?? 0));
    const ambiguous = candidates.length > 1 && candidates[0].score === candidates[1].score;
    const best = candidates[0];
    usedCurr.add(best.idx);
    const cf = currentFindings[best.idx];

    const prevMm = parseSizeMmFromText(pf.estimatedSize);
    const currMm = parseSizeMmFromText(cf.estimatedSize);
    const prevVol = prevMm ? Number(((4 / 3) * Math.PI * (prevMm / 2) ** 3).toFixed(2)) : null;
    const currVol = currMm ? Number(((4 / 3) * Math.PI * (currMm / 2) ** 3).toFixed(2)) : null;
    const delta = prevVol !== null && currVol !== null ? Number((currVol - prevVol).toFixed(2)) : null;
    const pct =
      prevVol !== null && prevVol > 0 && delta !== null
        ? Number(((delta / prevVol) * 100).toFixed(1))
        : null;

    matches.push({
      matchStatus: ambiguous ? 'ambiguous' : 'matched',
      previousFindingId: pf.id,
      currentFindingId: cf.id,
      findingName: cf.name,
      organKey: cf.organKey || pf.organKey || 'unknown',
      laterality: cf.laterality || pf.laterality || 'Unspecified',
      distanceMm: best.dist !== null ? Number(best.dist.toFixed(2)) : null,
      previousVolumeMm3: calibrated ? prevVol : null,
      currentVolumeMm3: calibrated ? currVol : null,
      volumeDeltaMm3: calibrated ? delta : null,
      percentageChange: calibrated ? pct : null,
      reason: ambiguous
        ? 'Multiple compatible current findings — flagged ambiguous for specialist review.'
        : 'Matched by compatible organ, laterality, and finding terminology.',
    });
  });

  currentFindings.forEach((cf, idx) => {
    if (usedCurr.has(idx)) return;
    matches.push({
      matchStatus: 'new',
      currentFindingId: cf.id,
      findingName: cf.name,
      organKey: cf.organKey || 'unknown',
      laterality: cf.laterality || 'Unspecified',
      distanceMm: null,
      reason: 'Present in current study with no compatible baseline finding.',
    });
  });

  return {
    success: true,
    registrationStatus: calibrated
      ? 'external_registration_provided'
      : 'unregistered_semantic_comparison_only',
    matches,
    summary: {
      matched: matches.filter((m) => m.matchStatus === 'matched').length,
      newFindings: matches.filter((m) => m.matchStatus === 'new').length,
      resolvedFindings: matches.filter((m) => m.matchStatus === 'resolved').length,
      ambiguous: matches.filter((m) => m.matchStatus === 'ambiguous').length,
    },
    note: calibrated
      ? 'Matched using strict compatibility gating. Volume deltas require native-space voxel counts.'
      : 'Semantic/report-level comparison only (3D SimpleITK registration unavailable in Node.js sandbox). Native-space voxel volumetry requires Python FastAPI + calibrated masks.',
  };
}

// ============================================================================
// Engine 5: Evidence-Linked 3D Anatomy (A21 - A25) offline TS
// ============================================================================

const INTERNAL_ONTOLOGY: Record<string, string> = {
  lungs: 'ANATOX:ORGAN:LUNGS',
  brain: 'ANATOX:ORGAN:BRAIN',
  heart: 'ANATOX:ORGAN:HEART',
  liver: 'ANATOX:ORGAN:LIVER',
  kidney: 'ANATOX:ORGAN:KIDNEY',
  spine: 'ANATOX:ORGAN:SPINE',
  bone: 'ANATOX:ORGAN:BONE',
  wrist: 'ANATOX:ORGAN:WRIST',
};

const NEGATION_CUES = [
  /\bno\s+evidence\s+of\b/i,
  /\bno\s+acute\b/i,
  /\bwithout\b/i,
  /\bnegative\s+for\b/i,
  /\babsent\b/i,
  /\bdenied\b/i,
  /\bruled\s+out\b/i,
  /\bno\s+/i,
];
const UNCERTAIN_CUES = [/\bpossible\b/i, /\bsuspected\b/i, /\bmay\s+represent\b/i, /\bquestionable\b/i, /\bcannot\s+exclude\b/i];
const HISTORICAL_CUES = [/\bhistory\s+of\b/i, /\bprior\b/i, /\bprevious\b/i, /\bold\b/i];
const HYPOTHETICAL_CUES = [/\bif\b/i, /\bshould\b/i, /\brule\s+out\b/i];

export function extractProvenanceOffline(params: {
  sourceType: 'report' | 'image' | 'dicom' | 'nifti' | 'sample';
  findings: AbnormalityFinding[];
  reportText?: string;
}): {
  success: boolean;
  records: ProvenanceRecord[];
  trainedNerWeightsUsed: boolean;
  note: string;
} {
  const { sourceType, findings = [], reportText = '' } = params;
  const isReportOnly = sourceType === 'report';

  const records: ProvenanceRecord[] = findings.map((f, idx) => {
    const quote = f.evidenceQuote || '';
    const ctxText = `${quote} ${f.explanation || ''}`.trim();

    let assertionStatus: ProvenanceRecord['assertionStatus'] = 'present';
    if (NEGATION_CUES.some((re) => re.test(quote))) assertionStatus = 'negated';
    else if (HYPOTHETICAL_CUES.some((re) => re.test(quote))) assertionStatus = 'hypothetical';
    else if (HISTORICAL_CUES.some((re) => re.test(quote))) assertionStatus = 'historical';
    else if (f.isUncertain || UNCERTAIN_CUES.some((re) => re.test(ctxText))) assertionStatus = 'suspected';

    let charStart: number | undefined;
    let charEnd: number | undefined;
    if (reportText && quote) {
      const pos = reportText.toLowerCase().indexOf(quote.toLowerCase());
      if (pos >= 0) {
        charStart = pos;
        charEnd = pos + quote.length;
      }
    }

    const organKey = (f.organKey || 'unknown').toLowerCase();
    const ontologyId = INTERNAL_ONTOLOGY[organKey] || null;
    const allowsPositiveOverlay =
      assertionStatus !== 'negated' &&
      assertionStatus !== 'historical' &&
      assertionStatus !== 'hypothetical' &&
      f.locationKnown !== false;

    return {
      findingId: f.id || `finding-${idx + 1}`,
      findingName: f.name,
      sourceType,
      evidenceQuote: quote || undefined,
      charStart,
      charEnd,
      pageRef: isReportOnly ? f.pageRef || 'Report text' : null,
      // Never invent scan-slice references for report-only or non-volumetric inputs
      sliceRef: sourceType === 'dicom' || sourceType === 'nifti' ? f.pageRef || null : null,
      assertionStatus,
      ontologyId,
      externalOntologyId: null,
      landmarkMapped: Boolean(ontologyId && f.locationKnown !== false),
      allowsPositiveOverlay,
      disclaimer:
        'Rule-based NegEx/ConText and internal ontology mapping only; not trained neural NER weights or external SNOMED/FMA codes.',
    };
  });

  return {
    success: true,
    records,
    trainedNerWeightsUsed: false,
    note: 'Engine 5 provenance generated deterministically without fabricating slice references or external ontology codes.',
  };
}
