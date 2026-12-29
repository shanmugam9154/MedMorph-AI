/**
 * EGASI Phase 2: Intelligent Multimodal Fusion (A01 - A05)
 * Pure TypeScript implementation providing:
 * - A03: Anatomical Knowledge Graph
 * - A04: Rule-Based Evidence Fusion
 * - A05: Contradiction Detection
 * Fully functional offline and in Node.js server without external dependencies.
 */

import type {
  AbnormalityFinding,
  DetectedConflict,
  FusedFinding,
  MultimodalCaseFusionResult,
  MultimodalSource,
  OrganKey,
} from '../types/medical';

export const ORGAN_ALIASES: Record<string, OrganKey> = {
  renal: 'kidney',
  kidneys: 'kidney',
  kidney: 'kidney',
  hepatic: 'liver',
  liver: 'liver',
  pulmonary: 'lungs',
  lung: 'lungs',
  lungs: 'lungs',
  cerebral: 'brain',
  brain: 'brain',
  cardiac: 'heart',
  heart: 'heart',
  vertebral: 'spine',
  spine: 'spine',
  wrist: 'wrist',
  'distal radius': 'wrist',
  radius: 'wrist',
  ulna: 'wrist',
  scaphoid: 'wrist',
  carpal: 'wrist',
  femur: 'bone',
  bone: 'bone',
  'long bone': 'bone',
};

export function normalizeOrganName(name?: string): OrganKey {
  if (!name) return 'unknown';
  const clean = name.trim().toLowerCase();
  return ORGAN_ALIASES[clean] || (clean as OrganKey) || 'unknown';
}

/**
 * Normalizes measurement string (e.g. "0.6 cm", "6 mm", "24.5 mm") to millimeters.
 * 0.6 cm == 6 mm
 */
export function parseNormalizedMeasurementMm(sizeStr?: string): number | null {
  if (!sizeStr || sizeStr === 'UNKNOWN') return null;
  const match = sizeStr.toLowerCase().match(/([\d.]+)\s*(mm|cm)/);
  if (!match) return null;
  const val = parseFloat(match[1]);
  if (isNaN(val)) return null;
  const unit = match[2];
  return unit === 'cm' ? Math.round(val * 100) / 10 : Math.round(val * 10) / 10;
}

export function isCompatibleRegion(regA: string, regB: string): boolean {
  const a = (regA || '').toLowerCase().trim();
  const b = (regB || '').toLowerCase().trim();
  if (!a || !b || a === 'unspecified' || b === 'unspecified') return true;
  if (a === b) return true;

  // Strict anatomical boundary check: Lower pole vs Upper pole must NOT be merged!
  if ((a.includes('lower') && b.includes('upper')) || (a.includes('upper') && b.includes('lower'))) {
    return false;
  }
  if ((a.includes('distal') && b.includes('proximal')) || (a.includes('proximal') && b.includes('distal'))) {
    return false;
  }

  return a.includes(b) || b.includes(a);
}

export function areFindingsCorroborating(fA: AbnormalityFinding, fB: AbnormalityFinding): boolean {
  const orgA = normalizeOrganName(fA.organKey);
  const orgB = normalizeOrganName(fB.organKey);
  if (orgA !== orgB) return false;

  const latA = (fA.laterality || 'Unspecified').toLowerCase();
  const latB = (fB.laterality || 'Unspecified').toLowerCase();
  if (latA !== 'unspecified' && latB !== 'unspecified' && latA !== latB) {
    return false;
  }

  const regA = fA.regionHint || fA.locationDescription || '';
  const regB = fB.regionHint || fB.locationDescription || '';
  if (!isCompatibleRegion(regA, regB)) {
    return false;
  }

  const pathA = (fA.name || fA.markerType || '').toLowerCase();
  const pathB = (fB.name || fB.markerType || '').toLowerCase();

  if (pathA === pathB) return true;

  const synonymClusters = [
    ['calculus', 'stone', 'nephrolithiasis', 'urolithiasis', 'calcification'],
    ['fracture', 'break'],
    ['lesion', 'mass', 'nodule', 'neoplasm'],
    ['opacity', 'consolidation', 'infiltrate'],
    ['effusion', 'fluid'],
  ];

  for (const cluster of synonymClusters) {
    const hasA = cluster.some((term) => pathA.includes(term));
    const hasB = cluster.some((term) => pathB.includes(term));
    if (hasA && hasB) {
      return true;
    }
  }

  return false;
}

/**
 * A04: Rule-Based Evidence Fusion Engine
 */
export function fuseMultimodalSources(
  caseId: string,
  sources: MultimodalSource[]
): { success: boolean; error?: string; fusedFindings: FusedFinding[] } {
  // 1. Case Compatibility Check: reject combining different patients/cases
  for (const s of sources) {
    const sCase = s.case_id || caseId;
    if (sCase !== caseId) {
      return {
        success: false,
        error: `Sources belong to different pseudonymous cases ('${sCase}' vs '${caseId}'). Fusion rejected for patient safety.`,
        fusedFindings: [],
      };
    }
  }

  if (sources.length === 0) {
    return { success: true, fusedFindings: [] };
  }

  const allFindings: Array<{ sourceId: string; modality: string; finding: AbnormalityFinding }> = [];
  for (const s of sources) {
    for (const f of s.findings) {
      allFindings.push({ sourceId: s.source_id, modality: String(s.modality), finding: f });
    }
  }

  const visited = new Set<number>();
  const fusedFindings: FusedFinding[] = [];

  for (let i = 0; i < allFindings.length; i++) {
    if (visited.has(i)) continue;
    const cluster = [allFindings[i]];
    visited.add(i);

    for (let j = 0; j < allFindings.length; j++) {
      if (visited.has(j)) continue;
      if (areFindingsCorroborating(allFindings[i].finding, allFindings[j].finding)) {
        cluster.push(allFindings[j]);
        visited.add(j);
      }
    }

    const contributingSourceIds = Array.from(new Set(cluster.map((c) => c.sourceId)));
    const contributingModalities = Array.from(new Set(cluster.map((c) => c.modality)));
    const originalEvidence = cluster
      .map((c) => c.finding.evidenceQuote || c.finding.visualCue)
      .filter((e): e is string => Boolean(e));

    const documentedSizes = cluster
      .map((c) => c.finding.estimatedSize)
      .filter((s): s is string => Boolean(s) && s !== 'UNKNOWN');

    const normSizes = documentedSizes
      .map((s) => parseNormalizedMeasurementMm(s))
      .filter((n): n is number => n !== null);

    // Prefer coordinates from image/scan source if available
    let coords = cluster[0].finding.normalizedCoords;
    for (const c of cluster) {
      if (['X-ray', 'CT Scan', 'MRI', 'Ultrasound'].includes(c.modality) && c.finding.locationKnown) {
        coords = c.finding.normalizedCoords;
        break;
      }
    }

    const rel = cluster.length > 1 ? 'Corroborated' : 'Single-source finding';

    fusedFindings.push({
      fused_id: `fused-${fusedFindings.length + 1}`,
      name: cluster[0].finding.name,
      organKey: normalizeOrganName(cluster[0].finding.organKey),
      laterality: cluster[0].finding.laterality || 'Unspecified',
      locationDescription: cluster[0].finding.locationDescription,
      evidenceRelationship: rel,
      contributing_source_ids: contributingSourceIds,
      contributing_modalities: contributingModalities,
      original_evidence: originalEvidence,
      documented_sizes: documentedSizes.length > 0 ? documentedSizes : ['UNKNOWN'],
      normalized_size_mm: normSizes.length > 0 ? normSizes[0] : null,
      depth: cluster[0].finding.depth || 'UNKNOWN',
      volume: cluster[0].finding.volume || 'UNKNOWN',
      assertion_status: 'present',
      normalizedCoords: coords,
      fractureDetails: cluster[0].finding.fractureDetails,
    });
  }

  return { success: true, fusedFindings };
}

/**
 * A05: Contradiction Detection Engine
 */
export function detectMultimodalConflicts(
  caseId: string,
  sources: MultimodalSource[],
  reviewStore: Record<string, { status: string; history: Array<{ decision: string; note: string }> }> = {}
): DetectedConflict[] {
  const conflicts: DetectedConflict[] = [];

  const allFindings: Array<{ sourceId: string; modality: string; date?: string; finding: AbnormalityFinding }> = [];
  for (const s of sources) {
    for (const f of s.findings) {
      allFindings.push({ sourceId: s.source_id, modality: String(s.modality), date: s.acquisition_date, finding: f });
    }
  }

  const allNegatives: Array<{ sourceId: string; modality: string; date?: string; text: string }> = [];
  for (const s of sources) {
    for (const neg of s.negativeFindings || []) {
      allNegatives.push({ sourceId: s.source_id, modality: String(s.modality), date: s.acquisition_date, text: neg });
    }
  }

  // 1. Assertion Discrepancies: Positive finding vs Negated statement
  for (const pos of allFindings) {
    const posName = (pos.finding.name || '').toLowerCase();
    const posOrgan = normalizeOrganName(pos.finding.organKey);

    for (const neg of allNegatives) {
      const negText = neg.text.toLowerCase();
      const mentionsOrgan = negText.includes(posOrgan) || (posOrgan === 'kidney' && negText.includes('renal'));
      const mentionsPathology = ['calculus', 'stone', 'fracture', 'lesion', 'mass', 'opacity'].some(
        (term) => negText.includes(term) && posName.includes(term)
      );

      if (mentionsOrgan && mentionsPathology) {
        const conflictId = `conf-assertion-${pos.finding.id}`;
        const existingReview = reviewStore[conflictId];
        conflicts.push({
          conflict_id: conflictId,
          case_id: caseId,
          category: 'Assertion Discrepancy',
          severity: 'high',
          related_findings: [pos.finding.id, neg.text.slice(0, 60)],
          source_evidence: {
            positive_source: `${pos.modality} (${pos.sourceId}): ${pos.finding.name}`,
            negative_source: `${neg.modality} (${neg.sourceId}): ${neg.text}`,
          },
          explanation: `Source ${pos.sourceId} reports presence of ${pos.finding.name}, whereas Source ${neg.sourceId} explicitly notes: "${neg.text}".`,
          review_status: (existingReview?.status as any) || 'pending_review',
          resolution_history: existingReview?.history || [],
        });
      }
    }
  }

  // 2. Pairwise Finding Checks: Laterality & Measurements
  for (let i = 0; i < allFindings.length; i++) {
    for (let j = i + 1; j < allFindings.length; j++) {
      const a = allFindings[i];
      const b = allFindings[j];

      const orgA = normalizeOrganName(a.finding.organKey);
      const orgB = normalizeOrganName(b.finding.organKey);
      if (orgA !== orgB) continue;

      const pathA = (a.finding.name || '').toLowerCase();
      const pathB = (b.finding.name || '').toLowerCase();
      const samePathology = ['calculus', 'stone', 'fracture', 'lesion', 'mass', 'nodule'].some(
        (t) => pathA.includes(t) && pathB.includes(t)
      );
      if (!samePathology) continue;

      // Laterality Discrepancy
      const latA = (a.finding.laterality || 'Unspecified').toLowerCase();
      const latB = (b.finding.laterality || 'Unspecified').toLowerCase();
      if (['left', 'right'].includes(latA) && ['left', 'right'].includes(latB) && latA !== latB) {
        const conflictId = `conf-lat-${a.finding.id}-${b.finding.id}`;
        const existingReview = reviewStore[conflictId];
        conflicts.push({
          conflict_id: conflictId,
          case_id: caseId,
          category: 'Laterality Discrepancy',
          severity: 'high',
          related_findings: [a.finding.id, b.finding.id],
          source_evidence: {
            source_a: `${a.modality} (${a.sourceId}): ${a.finding.laterality} ${orgA}`,
            source_b: `${b.modality} (${b.sourceId}): ${b.finding.laterality} ${orgB}`,
          },
          explanation: `Discrepant laterality detected: Source ${a.sourceId} indicates ${a.finding.laterality} laterality, while Source ${b.sourceId} reports ${b.finding.laterality} laterality for ${orgA}.`,
          review_status: (existingReview?.status as any) || 'pending_review',
          resolution_history: existingReview?.history || [],
        });
      }

      // Measurement Discrepancies
      const mmA = parseNormalizedMeasurementMm(a.finding.estimatedSize);
      const mmB = parseNormalizedMeasurementMm(b.finding.estimatedSize);
      if (mmA !== null && mmB !== null) {
        const isTemporal = Boolean(a.date && b.date && a.date !== b.date);
        // Differ by more than 20%
        if (Math.abs(mmA - mmB) / Math.max(mmA, mmB) > 0.2) {
          const conflictId = `conf-meas-${a.finding.id}-${b.finding.id}`;
          const existingReview = reviewStore[conflictId];
          if (isTemporal) {
            conflicts.push({
              conflict_id: conflictId,
              case_id: caseId,
              category: 'Temporal Measurement Difference',
              severity: 'moderate',
              related_findings: [a.finding.id, b.finding.id],
              source_evidence: {
                baseline: `${a.modality} (${a.date}): ${a.finding.estimatedSize} (${mmA} mm)`,
                follow_up: `${b.modality} (${b.date}): ${b.finding.estimatedSize} (${mmB} mm)`,
              },
              explanation: `Temporal measurement evolution noted between ${a.date} (${mmA} mm) and ${b.date} (${mmB} mm). Not an intrinsic contradiction.`,
              review_status: (existingReview?.status as any) || 'acknowledged',
              resolution_history: existingReview?.history || [{ decision: 'acknowledged', note: 'Temporal difference' }],
            });
          } else {
            conflicts.push({
              conflict_id: conflictId,
              case_id: caseId,
              category: 'Incompatible Measurements',
              severity: 'moderate',
              related_findings: [a.finding.id, b.finding.id],
              source_evidence: {
                source_a: `${a.modality} (${a.sourceId}): ${a.finding.estimatedSize} (${mmA} mm)`,
                source_b: `${b.modality} (${b.sourceId}): ${b.finding.estimatedSize} (${mmB} mm)`,
              },
              explanation: `Same-study measurement discrepancy: ${a.finding.estimatedSize} (${mmA} mm) vs ${b.finding.estimatedSize} (${mmB} mm).`,
              review_status: (existingReview?.status as any) || 'pending_review',
              resolution_history: existingReview?.history || [],
            });
          }
        }
      }
    }
  }

  return conflicts;
}

/**
 * A03: Anatomical Knowledge Graph (In-Memory TS implementation)
 */
export interface KGNode {
  id: string;
  type: string;
  properties: Record<string, any>;
}

export interface KGEdge {
  source: string;
  target: string;
  relation: string;
  properties?: Record<string, any>;
}

export class AnatomicalKnowledgeGraph {
  public caseId: string;
  public nodes: Map<string, KGNode> = new Map();
  public edges: KGEdge[] = [];

  constructor(caseId: string) {
    this.caseId = caseId;
    this.addNode(caseId, 'Case', { caseId });
  }

  addNode(id: string, type: string, properties: Record<string, any> = {}) {
    this.nodes.set(id, { id, type, properties });
  }

  addEdge(source: string, target: string, relation: string, properties: Record<string, any> = {}) {
    if (!this.nodes.has(source)) this.addNode(source, 'Unknown');
    if (!this.nodes.has(target)) this.addNode(target, 'Unknown');
    this.edges.push({ source, target, relation, properties });
  }

  populateFromFinding(finding: AbnormalityFinding, sourceId: string) {
    const organ = normalizeOrganName(finding.organKey);
    const organId = `organ:${organ}`;
    const regionId = `region:${organ}:${(finding.regionHint || 'region').toLowerCase()}`;
    const findingId = `finding:${finding.id}`;
    const sourceIdNode = `source:${sourceId}`;

    this.addNode(sourceIdNode, 'MedicalSource', { sourceId });
    this.addEdge(this.caseId, sourceIdNode, 'CONTAINS_SOURCE');

    this.addNode(organId, 'Organ', { name: organ });
    this.addNode(regionId, 'AnatomicalRegion', { name: finding.regionHint, organ });
    this.addEdge(regionId, organId, 'PART_OF');

    this.addNode(findingId, 'PathologicalFinding', {
      name: finding.name,
      laterality: finding.laterality,
      organ,
    });
    this.addEdge(findingId, regionId, 'LOCATED_IN');
    this.addEdge(findingId, sourceIdNode, 'OBSERVED_IN');

    if (finding.evidenceQuote) {
      const evId = `evidence:${finding.id}`;
      this.addNode(evId, 'EvidenceReference', { text: finding.evidenceQuote });
      this.addEdge(findingId, evId, 'SUPPORTED_BY');
    }
  }

  queryFindingsByOrgan(organ: string): KGNode[] {
    const targetOrgan = normalizeOrganName(organ as OrganKey);
    const results: KGNode[] = [];
    for (const node of this.nodes.values()) {
      if (node.type === 'PathologicalFinding' && normalizeOrganName(node.properties.organ) === targetOrgan) {
        results.push(node);
      }
    }
    return results;
  }

  queryEvidenceForFinding(findingId: string): string[] {
    const target = findingId.startsWith('finding:') ? findingId : `finding:${findingId}`;
    const evidences: string[] = [];
    for (const edge of this.edges) {
      if (edge.source === target && edge.relation === 'SUPPORTED_BY') {
        const node = this.nodes.get(edge.target);
        if (node?.properties.text) evidences.push(node.properties.text);
      }
    }
    return evidences;
  }
}
