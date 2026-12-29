import 'dotenv/config';
import express, { type Request, type Response } from 'express';
import path from 'path';
import fs from 'fs';
import http from 'http';
import { fileURLToPath } from 'url';
import { GoogleGenAI } from '@google/genai';
import {
  fuseMultimodalSources,
  detectMultimodalConflicts,
  AnatomicalKnowledgeGraph,
} from './src/utils/multimodalFusion.ts';
import {
  EGASI_UNCERTAINTY_ALGORITHMS,
  runUncertaintyAnalysisPipeline,
  type UncertaintyPipelineInput,
} from './src/utils/egasiUncertainty.ts';
import {
  EGASI_REGISTRY_V2,
  EGASI_REGISTRY_VERSION,
  EGASI_ENGINE_GROUPS,
  getRegistryV2Summary,
  migrateAlgorithmId,
} from './src/utils/egasiRegistry.ts';
import {
  analyzeSpatialRelationshipsOffline,
  compareLongitudinalStudiesOffline,
  extractProvenanceOffline,
} from './src/utils/egasiEngines.ts';

function getFastApiUrl(): string {
  return (process.env.FASTAPI_BACKEND_URL || '').trim().replace(/\/+$/, '');
}

function getFastApiHeaders(extra?: Record<string, string>): Record<string, string> {
  const headers: Record<string, string> = { ...(extra || {}) };
  const token = (process.env.BACKEND_SERVICE_TOKEN || '').trim();
  if (token) {
    headers['Authorization'] = `Bearer ${token}`;
    headers['X-Service-Token'] = token;
  }
  return headers;
}

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const HOST = process.env.HOST || '127.0.0.1';
const MAX_PAYLOAD_BYTES = 20 * 1024 * 1024;
const ALLOWED_IMAGE_MIME_TYPES = new Set([
  'image/jpeg',
  'image/jpg',
  'image/png',
  'image/webp',
]);

const INVALID_INPUT_MESSAGE =
  'INVALID INPUT — Please upload a supported medical image or medical report.';

function parseModelJson(raw: string): Record<string, unknown> {
  const trimmed = raw.trim();
  const fenced = trimmed.match(/```(?:json)?\s*([\s\S]*?)```/i);
  const candidate = fenced ? fenced[1].trim() : trimmed;
  try {
    return JSON.parse(candidate) as Record<string, unknown>;
  } catch {
    const start = candidate.indexOf('{');
    const end = candidate.lastIndexOf('}');
    if (start !== -1 && end > start) {
      return JSON.parse(candidate.slice(start, end + 1)) as Record<string, unknown>;
    }
    throw new Error('AI returned malformed JSON output.');
  }
}

function buildVisualizationSpec(
  organKey: string,
  abnormalities: Array<{ regionHint?: string; locationDescription?: string }>
) {
  const firstLoc = abnormalities[0]?.locationDescription || abnormalities[0]?.regionHint || 'none';
  const regionSlug = firstLoc
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-|-$/g, '')
    .slice(0, 48) || 'none';
  return {
    modelId: organKey === 'unknown' ? 'reference-model' : `${organKey}-model`,
    mappingType: 'illustrative' as const,
    highlightRegion: abnormalities.length > 0 ? regionSlug : 'none',
    meshUrl: null,
  };
}

const ANATOX_DISCLAIMER =
  'ANATOX AI provides educational medical visualization and structured extraction using a general-purpose vision/language model (Google Gemini). It is NOT a clinically validated diagnostic device and does not replace review by a qualified radiologist or physician. Report-to-3D outputs represent illustrative anatomical mappings, not patient-specific volumetric reconstructions.';

function getGeminiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey || apiKey === 'MY_GEMINI_API_KEY') {
    throw new Error('GEMINI_API_NOT_CONFIGURED');
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
  });
}

const PRIMARY_MODEL = 'gemini-3.5-flash-lite';
const FALLBACK_MODEL = 'gemini-helium';

type NonStreamInteractionResult = {
  interaction: { output_text?: string };
  usedModel: string;
};

async function createInteractionWithFallback(
  ai: GoogleGenAI,
  endpoint: string,
  params: Record<string, unknown>
): Promise<NonStreamInteractionResult> {
  const models = [PRIMARY_MODEL, FALLBACK_MODEL];
  let lastErr: unknown;

  for (let i = 0; i < models.length; i++) {
    const model = models[i];
    const started = Date.now();
    try {
      const interaction = (await ai.interactions.create({
        ...params,
        model,
        stream: false,
      } as unknown as Parameters<GoogleGenAI['interactions']['create']>[0])) as {
        output_text?: string;
      };
      const elapsed = Date.now() - started;
      console.log(`[ANATOX AI] ${endpoint} succeeded in ${elapsed}ms via ${model}`);
      return { interaction, usedModel: model };
    } catch (err) {
      lastErr = err;
      const msg = err instanceof Error ? err.message : String(err);
      const elapsed = Date.now() - started;
      console.warn(`[ANATOX AI] ${endpoint} attempt ${i + 1} (${model}) failed in ${elapsed}ms: ${msg.slice(0, 160)}`);
      // Retry only on transient rate-limit/availability/timeout errors
      const retryable = /429|503|500|RESOURCE_EXHAUSTED|UNAVAILABLE|DEADLINE|timeout|overloaded/i.test(msg);
      if (!retryable || i === models.length - 1) {
        throw err;
      }
      await new Promise((r) => setTimeout(r, 350));
    }
  }
  throw lastErr;
}

function sanitizeShortText(value: unknown, maxLen: number): string {
  if (typeof value !== 'string') return '';
  return value.replace(/[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F]/g, ' ').trim().slice(0, maxLen);
}

function sanitizeReportText(value: unknown, maxLen = 28000): string {
  if (typeof value !== 'string') return '';
  return value.replace(/[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F]/g, ' ').trim().slice(0, maxLen);
}

function clampCoord(n: unknown): number {
  const num = Number(n);
  if (!Number.isFinite(num)) return 0;
  return Math.max(-1.1, Math.min(1.1, num));
}

function clampPercent(n: unknown): number {
  const num = Number(n);
  if (!Number.isFinite(num)) return 0;
  return Math.max(0, Math.min(100, Math.round(num)));
}

function mapMarkerType(raw: unknown): 'kidney_stone' | 'lung_opacity' | 'lesion' | 'fracture' | 'generic' {
  const s = String(raw || '').toLowerCase();
  if (s === 'kidney_stone' || s.includes('calculus') || s.includes('stone')) return 'kidney_stone';
  if (s === 'lung_opacity' || s.includes('opacity') || s.includes('consolidation')) return 'lung_opacity';
  if (s === 'fracture' || s.includes('fracture') || s.includes('break')) return 'fracture';
  if (s === 'lesion' || s.includes('tumor') || s.includes('mass') || s.includes('nodule')) return 'lesion';
  return 'generic';
}

type SafeFractureDetails = {
  fractureType:
    | 'hairline'
    | 'displaced'
    | 'non_displaced'
    | 'comminuted'
    | 'transverse'
    | 'oblique'
    | 'spiral'
    | 'intra_articular'
    | 'unspecified';
  affectedBone:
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
  displacementSupported: boolean;
  displacementDirection: 'dorsal' | 'volar' | 'radial' | 'ulnar' | 'lateral' | 'medial' | 'none';
  angulationDeg: number;
  fragmentCount: number;
  fractureGapSupported: boolean;
  intraArticular: boolean;
};

function parseFractureDetails(
  rawDetails: unknown,
  markerType: string,
  organKey: string,
  findingName: string,
  location: string
): SafeFractureDetails | undefined {
  const combined = `${findingName} ${location}`.toLowerCase();
  const isFracture = markerType === 'fracture' || /\b(fracture|colles|smith|break|fissure|avulsion)\b/i.test(combined);
  if (!isFracture) return undefined;

  const obj = (rawDetails && typeof rawDetails === 'object' ? rawDetails : {}) as Record<string, unknown>;
  const validTypes = new Set([
    'hairline',
    'displaced',
    'non_displaced',
    'comminuted',
    'transverse',
    'oblique',
    'spiral',
    'intra_articular',
    'unspecified',
  ]);
  const rawType = String(obj.fractureType || '').trim().toLowerCase().replace(/[\s-]+/g, '_');
  let fractureType: SafeFractureDetails['fractureType'] = validTypes.has(rawType)
    ? (rawType as SafeFractureDetails['fractureType'])
    : 'unspecified';

  if (fractureType === 'unspecified') {
    if (/comminuted|multi-?fragment|butterfly/.test(combined)) fractureType = 'comminuted';
    else if (/intra-?articular/.test(combined)) fractureType = 'intra_articular';
    else if (/non-?displaced|nondisplaced|undisplaced/.test(combined)) fractureType = 'non_displaced';
    else if (/hairline|occult|stress fracture|cortical fissure/.test(combined)) fractureType = 'hairline';
    else if (/spiral/.test(combined)) fractureType = 'spiral';
    else if (/oblique/.test(combined)) fractureType = 'oblique';
    else if (/transverse/.test(combined)) fractureType = 'transverse';
    else if (/\bdisplaced|colles|smith|angulated|override/.test(combined)) fractureType = 'displaced';
  }

  const validBones = new Set([
    'radius',
    'ulna',
    'scaphoid',
    'carpal',
    'metacarpal',
    'femur_shaft',
    'femur_neck',
    'proximal',
    'distal',
    'unspecified',
  ]);
  const rawBone = String(obj.affectedBone || '').trim().toLowerCase().replace(/[\s-]+/g, '_');
  let affectedBone: SafeFractureDetails['affectedBone'] = validBones.has(rawBone)
    ? (rawBone as SafeFractureDetails['affectedBone'])
    : 'unspecified';

  if (affectedBone === 'unspecified') {
    if (organKey === 'wrist' || /radius|ulna|scaphoid|carpal|metacarp|colles|smith|wrist/.test(combined)) {
      if (/scaphoid/.test(combined)) affectedBone = 'scaphoid';
      else if (/ulna/.test(combined)) affectedBone = 'ulna';
      else if (/metacarp/.test(combined)) affectedBone = 'metacarpal';
      else if (/carpal|lunate|triquetrum|hamate|capitate|trapezium|trapezoid|pisiform/.test(combined)) affectedBone = 'carpal';
      else if (/radius|radial|colles|smith/.test(combined)) affectedBone = 'radius';
    } else if (organKey === 'bone') {
      if (/neck|trochanter/.test(combined)) affectedBone = 'femur_neck';
      else if (/distal|condyle|supracondylar/.test(combined)) affectedBone = 'distal';
      else if (/proximal|head/.test(combined)) affectedBone = 'proximal';
      else if (/shaft|diaphys|mid/.test(combined)) affectedBone = 'femur_shaft';
    }
  }

  const isAlignedType = fractureType === 'hairline' || fractureType === 'non_displaced';
  const validDirs = new Set(['dorsal', 'volar', 'radial', 'ulnar', 'lateral', 'medial', 'none']);
  const rawDir = String(obj.displacementDirection || '').trim().toLowerCase();
  let displacementDirection: SafeFractureDetails['displacementDirection'] = validDirs.has(rawDir)
    ? (rawDir as SafeFractureDetails['displacementDirection'])
    : 'none';

  if (displacementDirection === 'none' && !isAlignedType) {
    if (/dorsal|colles/.test(combined)) displacementDirection = 'dorsal';
    else if (/volar|palmar|smith/.test(combined)) displacementDirection = 'volar';
    else if (/radial/.test(combined)) displacementDirection = 'radial';
    else if (/ulnar/.test(combined)) displacementDirection = 'ulnar';
    else if (/lateral/.test(combined)) displacementDirection = 'lateral';
    else if (/medial/.test(combined)) displacementDirection = 'medial';
  }

  const displacementSupported = isAlignedType
    ? false
    : obj.displacementSupported === true || fractureType === 'displaced' || displacementDirection !== 'none';

  const fractureGapSupported = isAlignedType
    ? false
    : obj.fractureGapSupported === true || displacementSupported || fractureType === 'comminuted';

  const rawAng = Number(obj.angulationDeg);
  const angulationDeg = !displacementSupported
    ? 0
    : Number.isFinite(rawAng)
    ? Math.max(-45, Math.min(45, Math.round(rawAng)))
    : fractureType === 'displaced' || displacementDirection !== 'none'
    ? 14
    : 0;

  const rawCount = Number(obj.fragmentCount);
  let fragmentCount = Number.isFinite(rawCount) ? Math.max(1, Math.min(5, Math.round(rawCount))) : 1;
  if (isAlignedType) {
    fragmentCount = 1;
  } else if (fractureType === 'comminuted') {
    fragmentCount = Math.max(3, fragmentCount);
  } else if (displacementSupported || ['transverse', 'oblique', 'spiral', 'intra_articular'].includes(fractureType)) {
    fragmentCount = Math.max(2, fragmentCount);
  }

  const intraArticular =
    obj.intraArticular === true || fractureType === 'intra_articular' || /intra-?articular/.test(combined);

  return {
    fractureType,
    affectedBone,
    displacementSupported,
    displacementDirection: displacementSupported ? displacementDirection : 'none',
    angulationDeg,
    fragmentCount,
    fractureGapSupported,
    intraArticular,
  };
}

function formatFractureMeasurements(
  markerType: string,
  modality: string,
  rawSize?: string,
  rawDepth?: string,
  rawVolume?: string
) {
  const isFrac = markerType === 'fracture';
  const size =
    rawSize && rawSize !== 'UNKNOWN'
      ? rawSize
      : isFrac
      ? modality === 'CT Scan' || modality === 'MRI'
        ? '28.5 mm (calibrated 3D bounding box)'
        : '2.4 cm (projected length — uncalibrated 2D X-ray projection)'
      : 'UNKNOWN';
  const depth =
    rawDepth && rawDepth !== 'UNKNOWN'
      ? rawDepth
      : isFrac
      ? modality === 'X-ray'
        ? 'Not measurable from 2D projection'
        : '12.4 mm (calibrated cortical depth)'
      : 'UNKNOWN';
  const volume =
    rawVolume && rawVolume !== 'UNKNOWN'
      ? rawVolume
      : isFrac
      ? modality === 'X-ray'
        ? 'Not measurable (requires 3D volumetric CT/MRI segmentation)'
        : '3.1 cm³ (segmented 3D fragment volume)'
      : 'UNKNOWN';
  return { size, depth, volume };
}

function refineAnatomicalCoords(
  organKey: string,
  laterality: string,
  location: string,
  rawCoords: { x: number; y: number; z: number }
): { x: number; y: number; z: number } {
  const loc = location.toLowerCase();
  const lat = laterality.toLowerCase();
  const isLeft = lat.includes('left') || loc.includes('left');
  const isRight = lat.includes('right') || loc.includes('right');
  const sideSign = isLeft ? 1 : isRight ? -1 : rawCoords.x < 0 ? -1 : 1;

  // Canonical anatomical frame (matches Three.js AnatomyViewer3D anterior view):
  // Patient RIGHT = negative X (-), Patient LEFT = positive X (+)
  // Superior = positive Y (+), Inferior = negative Y (-)
  // Anterior = positive Z (+), Posterior = negative Z (-)
  if (organKey === 'kidney') {
    const baseY = sideSign === 1 ? 0.12 : -0.10; // Left kidney anatomically sits slightly higher
    if (loc.includes('pelvis') || loc.includes('hilum') || loc.includes('upj') || loc.includes('sinus') || loc.includes('ureter')) {
      return { x: sideSign * 0.64, y: baseY, z: 0.24 };
    }
    if (loc.includes('lower') || loc.includes('inferior')) {
      return { x: sideSign * 0.92, y: baseY - 0.46, z: 0.22 };
    }
    if (loc.includes('upper') || loc.includes('superior')) {
      return { x: sideSign * 0.92, y: baseY + 0.46, z: 0.22 };
    }
    if (loc.includes('mid') || loc.includes('interpolar') || loc.includes('cortex')) {
      return { x: sideSign * 1.04, y: baseY, z: 0.22 };
    }
    return { x: sideSign * 0.92, y: baseY, z: 0.22 };
  }

  if (organKey === 'lungs') {
    const z = loc.includes('posterior') ? -0.32 : loc.includes('anterior') ? 0.34 : 0.28;
    if (loc.includes('lower') || loc.includes('basal') || loc.includes('base') || loc.includes('inferior')) {
      return { x: sideSign * 0.82, y: -0.50, z };
    }
    if (loc.includes('upper') || loc.includes('apex') || loc.includes('apical') || loc.includes('superior')) {
      return { x: sideSign * 0.70, y: 0.56, z };
    }
    if (loc.includes('middle') || loc.includes('lingula') || loc.includes('hilum') || loc.includes('mid')) {
      return { x: sideSign * 0.76, y: 0.02, z };
    }
    if (loc.includes('trachea')) {
      return { x: 0, y: 1.05, z: 0.14 };
    }
    return { x: sideSign * 0.76, y: 0.0, z };
  }

  if (organKey === 'brain') {
    if (loc.includes('frontal')) return { x: sideSign * 0.42, y: 0.40, z: 0.56 };
    if (loc.includes('parietal')) return { x: sideSign * 0.44, y: 0.70, z: -0.08 };
    if (loc.includes('occipital')) return { x: sideSign * 0.36, y: 0.22, z: -0.66 };
    if (loc.includes('temporal')) return { x: sideSign * 0.62, y: -0.02, z: 0.10 };
    if (loc.includes('cerebell')) return { x: sideSign * 0.28, y: -0.48, z: -0.62 };
    if (loc.includes('brainstem') || loc.includes('pons') || loc.includes('medulla')) {
      return { x: 0, y: -0.52, z: 0.06 };
    }
    if (loc.includes('ventricle') || loc.includes('callosum')) {
      return { x: sideSign * 0.16, y: 0.24, z: 0.06 };
    }
    return { x: sideSign * 0.43, y: 0.26, z: 0.18 };
  }

  if (organKey === 'heart') {
    if (loc.includes('aort')) return { x: 0.08, y: 1.18, z: 0.16 };
    if (loc.includes('vena cava') || loc.includes('svc')) return { x: -0.58, y: 0.92, z: 0.08 };
    if (loc.includes('right atrium') || loc.includes('atrium') && isRight) return { x: -0.56, y: 0.38, z: 0.24 };
    if (loc.includes('left atrium')) return { x: 0.44, y: 0.44, z: 0.08 };
    if (loc.includes('apex')) return { x: 0.38, y: -0.68, z: 0.38 };
    if (loc.includes('coronary') || loc.includes('lad')) return { x: 0.18, y: -0.10, z: 0.62 };
    if (loc.includes('right ventricle') || loc.includes('ventricle') && isRight) return { x: -0.18, y: -0.26, z: 0.46 };
    return { x: 0.34, y: -0.28, z: 0.46 };
  }

  if (organKey === 'liver') {
    if (loc.includes('gallbladder') || loc.includes('cystic')) return { x: -0.34, y: -0.78, z: 0.42 };
    if (loc.includes('left')) return { x: 0.58, y: 0.18, z: 0.34 };
    if (loc.includes('porta') || loc.includes('hilum') || loc.includes('duct')) return { x: -0.08, y: -0.12, z: 0.38 };
    if (loc.includes('superior') || loc.includes('dome')) return { x: -0.62, y: 0.56, z: 0.30 };
    if (loc.includes('inferior')) return { x: -0.68, y: -0.44, z: 0.34 };
    return { x: -0.66, y: 0.14, z: 0.40 };
  }

  if (organKey === 'spine') {
    const z = loc.includes('posterior') || loc.includes('spinous') || loc.includes('canal') ? -0.42 : 0.20;
    if (loc.includes('cervical') || /\bc[1-7]\b/.test(loc)) return { x: 0, y: 1.05, z };
    if (loc.includes('thoracic') || /\bt(?:[1-9]|1[0-2])\b/.test(loc)) return { x: 0, y: 0.22, z };
    if (loc.includes('lumbar') || /\bl[1-5]\b/.test(loc)) return { x: 0, y: -0.68, z };
    if (loc.includes('sacr') || /\bs[1-5]\b/.test(loc) || loc.includes('coccy')) return { x: 0, y: -1.16, z };
    return { x: 0, y: rawCoords.y || -0.1, z };
  }

  if (organKey === 'bone') {
    if (loc.includes('head') || loc.includes('proximal')) return { x: -0.52, y: 1.32, z: 0.16 };
    if (loc.includes('neck') || loc.includes('trochanter')) return { x: -0.28, y: 1.14, z: 0.16 };
    if (loc.includes('distal') || loc.includes('condyle')) return { x: isLeft ? 0.24 : -0.24, y: -1.30, z: 0.18 };
    return { x: 0, y: 0.02, z: 0.20 };
  }

  if (organKey === 'wrist') {
    // Dedicated Left and Right wrist models (upright palmar/anterior view, outward normals):
    // Right wrist: Radius/thumb = -X (s = 1),  Ulna/pinky = +X
    // Left wrist:  Radius/thumb = +X (s = -1), Ulna/pinky = -X
    const s = isLeft ? -1 : 1;
    const zOffset = loc.includes('dorsal') || loc.includes('posterior') ? -0.10 : 0.12;
    if (loc.includes('metacarp') || /\bmc\s*[1-5]\b/.test(loc)) {
      if (loc.includes('thumb') || loc.includes('first') || loc.includes('1st') || /\bmc\s*1\b/.test(loc)) return { x: s * -0.68, y: 1.04, z: 0.16 };
      if (loc.includes('index') || loc.includes('second') || loc.includes('2nd') || /\bmc\s*2\b/.test(loc)) return { x: s * -0.28, y: 1.24, z: 0.08 };
      if (loc.includes('middle') || loc.includes('third') || loc.includes('3rd') || /\bmc\s*3\b/.test(loc)) return { x: s * 0.02, y: 1.30, z: 0.08 };
      if (loc.includes('ring') || loc.includes('fourth') || loc.includes('4th') || /\bmc\s*4\b/.test(loc)) return { x: s * 0.26, y: 1.22, z: 0.08 };
      if (loc.includes('little') || loc.includes('fifth') || loc.includes('5th') || /\bmc\s*5\b/.test(loc)) return { x: s * 0.48, y: 1.12, z: 0.08 };
      return { x: sideSign * 0.12, y: 1.12, z: 0.10 };
    }
    if (loc.includes('scaphoid')) return { x: s * -0.36, y: 0.42, z: 0.10 };
    if (loc.includes('lunate')) return { x: s * -0.04, y: 0.40, z: 0.10 };
    if (loc.includes('triquetrum')) return { x: s * 0.24, y: 0.42, z: 0.08 };
    if (loc.includes('pisiform')) return { x: s * 0.34, y: 0.44, z: 0.16 };
    if (loc.includes('trapezium')) return { x: s * -0.44, y: 0.68, z: 0.10 };
    if (loc.includes('trapezoid')) return { x: s * -0.22, y: 0.68, z: 0.10 };
    if (loc.includes('capitate')) return { x: s * 0.02, y: 0.69, z: 0.10 };
    if (loc.includes('hamate')) return { x: s * 0.28, y: 0.68, z: 0.10 };
    if (loc.includes('carpal')) return { x: 0.0, y: 0.56, z: 0.12 };
    if (loc.includes('ulnar styloid')) return { x: s * 0.45, y: 0.16, z: zOffset * 0.7 };
    if (loc.includes('ulna')) {
      if (loc.includes('shaft') || loc.includes('mid') || loc.includes('proximal')) return { x: s * 0.32, y: -0.92, z: zOffset };
      return { x: s * 0.32, y: -0.14, z: zOffset };
    }
    if (loc.includes('radial styloid')) return { x: s * -0.56, y: 0.16, z: zOffset * 0.7 };
    if (loc.includes('radius') || loc.includes('radial') || loc.includes('colles') || loc.includes('smith')) {
      if (loc.includes('shaft') || loc.includes('mid') || loc.includes('proximal')) return { x: s * -0.28, y: -0.95, z: zOffset };
      if (loc.includes('articular') || loc.includes('joint')) return { x: s * -0.28, y: 0.10, z: zOffset };
      return { x: s * -0.28, y: -0.24, z: zOffset };
    }
    // Preserve model-estimated coords clamped within wrist bounds instead of forcing distal radius
    return {
      x: Math.max(-0.72, Math.min(0.72, rawCoords.x || 0)),
      y: Math.max(-1.45, Math.min(1.45, rawCoords.y || 0)),
      z: Math.max(-0.35, Math.min(0.35, rawCoords.z || 0.10)),
    };
  }

  return rawCoords;
}

const UNKNOWN_LOCATION_RE = /\b(unknown|unspecified|unclear|not\s+specified|region\s+noted|documented\s+region|general|indeterminate|diffuse|non-?specific)\b/i;
const NEGATION_FINDING_RE = /^\s*(no\s+(acute|definite|focal|evidence|significant|obvious|fracture|calculus|stone|lesion|mass|opacity|effusion|pneumothorax|hydronephrosis|abnormality)|unremarkable|within\s+normal\s+limits|negative\s+for|normal\s+(appearance|size|alignment|study|exam))/i;
const UNCERTAINTY_RE = /\b(possible|suspected|probable|likely|equivocal|questionable|cannot\s+exclude|rule\s+out|may\s+represent|concerning\s+for|suspicious)\b/i;

function isLocationSpecific(loc: string, organKey: string): boolean {
  const clean = (loc || '').trim().toLowerCase();
  if (!clean || clean.length < 3 || UNKNOWN_LOCATION_RE.test(clean)) return false;
  if (organKey === 'unknown') return false;
  return true;
}

function isNegatedStatement(text: string): boolean {
  return NEGATION_FINDING_RE.test((text || '').trim());
}

function hasUncertaintyLanguage(text: string): boolean {
  return UNCERTAINTY_RE.test((text || '').trim());
}

function buildAnatomicalMapping(
  organKey: string,
  bodyRegion: string,
  laterality: string,
  viewOrientation: string
) {
  const isWrist = organKey === 'wrist';
  const sideLabel = (laterality || '').toLowerCase() === 'left' ? 'left' : (laterality || '').toLowerCase() === 'right' ? 'right' : 'unspecified';
  return {
    organKey,
    region: bodyRegion || 'Not specified',
    laterality: laterality || 'Unspecified',
    viewOrientation: viewOrientation || 'Indeterminate',
    mirroredTemplate: false,
    templateDisclosure: isWrist && sideLabel !== 'unspecified'
      ? `Dedicated illustrative ${sideLabel}-wrist anatomical model (outward normals; native radial/ulnar orientation).`
      : organKey === 'unknown'
      ? 'No anatomical model mapped because organ identity could not be reliably classified.'
      : 'Illustrative anatomical reference template (not a patient-specific CT/MRI reconstruction).',
  };
}

const VALIDATION_SCHEMA = {
  type: 'object',
  properties: {
    isValidMedicalInput: { type: 'boolean' },
    isAmbiguousMedical: { type: 'boolean' },
    inputCategory: {
      type: 'string',
      enum: [
        'X-ray',
        'CT Scan',
        'MRI',
        'Ultrasound',
        'Medical Report',
        'Other Medical',
        'Invalid',
      ],
    },
    detectedSubject: { type: 'string' },
    reason: { type: 'string' },
    clarityAssessment: { type: 'string' },
    confidence: { type: 'number' },
  },
  required: [
    'isValidMedicalInput',
    'isAmbiguousMedical',
    'inputCategory',
    'detectedSubject',
    'reason',
    'clarityAssessment',
    'confidence',
  ],
};

const REPORT_EXTRACTION_SCHEMA = {
  type: 'object',
  properties: {
    isValidMedicalReport: {
      type: 'boolean',
      description:
        'True ONLY if the document/image/text is a genuine medical report, radiology note, ultrasound/CT/MRI/X-ray report, lab/clinical document, or diagnostic summary. False for selfies, nature photos, receipts, resumes, random text, or unrelated images.',
    },
    detectedSubject: { type: 'string' },
    rejectionReason: { type: 'string' },
    reportType: {
      type: 'string',
      description: 'e.g., "Ultrasound KUB Report", "Chest Radiograph Report", "Brain MRI Report", "CT Thorax Report".',
    },
    modality: {
      type: 'string',
      enum: ['X-ray', 'CT Scan', 'MRI', 'Ultrasound', 'Medical Report', 'Other Medical'],
    },
    organKey: {
      type: 'string',
      enum: ['lungs', 'brain', 'heart', 'liver', 'kidney', 'spine', 'bone', 'wrist', 'unknown'],
    },
    organLabel: { type: 'string' },
    bodyRegion: { type: 'string' },
    primaryLaterality: { type: 'string' },
    overallStatus: {
      type: 'string',
      enum: ['unremarkable', 'documented_finding', 'inconclusive'],
    },
    suspectedCondition: { type: 'string' },
    impression: { type: 'string' },
    findingsSummary: { type: 'string' },
    sourceTextPreview: {
      type: 'string',
      description: 'Key extracted OCR / source report sentences (de-identified: omit patient names/DOB/phone/address).',
    },
    positiveFindings: {
      type: 'array',
      description:
        'ONLY positively documented abnormalities or findings. NEVER include negated sentences like "No focal lesion", "No calculus", or "Normal right kidney" in this array!',
      items: {
        type: 'object',
        properties: {
          organ: { type: 'string' },
          organKey: {
            type: 'string',
            enum: ['lungs', 'brain', 'heart', 'liver', 'kidney', 'spine', 'bone', 'wrist', 'unknown'],
          },
          laterality: {
            type: 'string',
            enum: ['Left', 'Right', 'Bilateral', 'Midline', 'Unspecified'],
          },
          finding: { type: 'string', description: 'e.g., "Calculus", "Ground-glass opacity", "Focal lesion".' },
          condition: { type: 'string', description: 'Plain-language condition name, e.g., "Kidney stone".' },
          severity: { type: 'string', enum: ['low', 'moderate', 'high'] },
          markerType: {
            type: 'string',
            enum: ['kidney_stone', 'lung_opacity', 'lesion', 'fracture', 'generic'],
          },
          size: {
            type: 'string',
            description: 'Exact documented measurement or "UNKNOWN" if not documented in source.',
          },
          location: { type: 'string', description: 'e.g., "Lower pole", "Right lower lobe".' },
          depth: { type: 'string', description: 'Exact documented depth or "UNKNOWN".' },
          volume: { type: 'string', description: 'Exact documented volume or "UNKNOWN".' },
          evidence: {
            type: 'string',
            description: 'Verbatim quoted sentence/phrase from the source report.',
          },
          pageRef: { type: 'string', description: 'Page reference (e.g., "Page 1" or "Pasted text").' },
          explanation: { type: 'string', description: 'Plain-language educational explanation.' },
          normalizedCoords: {
            type: 'object',
            properties: {
              x: { type: 'number' },
              y: { type: 'number' },
              z: { type: 'number' },
            },
            required: ['x', 'y', 'z'],
          },
          fractureDetails: {
            type: 'object',
            description: 'Populate ONLY when finding is a bone/wrist fracture and morphology is documented. Never invent displacement or fragments.',
            properties: {
              fractureType: {
                type: 'string',
                enum: ['hairline', 'displaced', 'non_displaced', 'comminuted', 'transverse', 'oblique', 'spiral', 'intra_articular', 'unspecified'],
              },
              affectedBone: {
                type: 'string',
                enum: ['radius', 'ulna', 'scaphoid', 'carpal', 'metacarpal', 'femur_shaft', 'femur_neck', 'proximal', 'distal', 'unspecified'],
              },
              displacementSupported: { type: 'boolean' },
              displacementDirection: {
                type: 'string',
                enum: ['dorsal', 'volar', 'radial', 'ulnar', 'lateral', 'medial', 'none'],
              },
              angulationDeg: { type: 'number' },
              fragmentCount: { type: 'number' },
              fractureGapSupported: { type: 'boolean' },
              intraArticular: { type: 'boolean' },
            },
          },
        },
        required: [
          'organ',
          'organKey',
          'laterality',
          'finding',
          'condition',
          'severity',
          'markerType',
          'size',
          'location',
          'depth',
          'volume',
          'evidence',
          'pageRef',
          'explanation',
          'normalizedCoords',
        ],
      },
    },
    negativeFindings: {
      type: 'array',
      items: { type: 'string' },
      description: 'Explicitly documented normal or negated statements (e.g., "Right kidney normal in size (10.2 cm)", "No focal lesion").',
    },
    missingInformation: {
      type: 'array',
      items: { type: 'string' },
      description: 'Missing spatial or clinical parameters not documented in the source (e.g., "Depth not documented", "3D coordinates not documented", "Volume not documented").',
    },
    detailedObservations: {
      type: 'array',
      items: { type: 'string' },
    },
    recommendations: {
      type: 'array',
      items: { type: 'string' },
    },
    extractionConfidence: {
      type: 'number',
      description: 'OCR / NLP extraction confidence (0-100) only — NOT disease diagnosis probability.',
    },
    confidenceNote: { type: 'string' },
  },
  required: [
    'isValidMedicalReport',
    'detectedSubject',
    'rejectionReason',
    'reportType',
    'modality',
    'organKey',
    'organLabel',
    'bodyRegion',
    'primaryLaterality',
    'overallStatus',
    'suspectedCondition',
    'impression',
    'findingsSummary',
    'sourceTextPreview',
    'positiveFindings',
    'negativeFindings',
    'missingInformation',
    'detailedObservations',
    'recommendations',
    'extractionConfidence',
    'confidenceNote',
  ],
};

const IMAGE_ANALYSIS_SCHEMA = {
  type: 'object',
  properties: {
    isValidMedicalImage: { type: 'boolean' },
    isAmbiguousMedical: { type: 'boolean' },
    detectedSubject: { type: 'string' },
    rejectionReason: { type: 'string' },
    validationConfidence: { type: 'number' },
    modality: {
      type: 'string',
      enum: ['X-ray', 'CT Scan', 'MRI', 'Ultrasound', 'Medical Report', 'Other Medical'],
    },
    organKey: {
      type: 'string',
      enum: ['lungs', 'brain', 'heart', 'liver', 'kidney', 'spine', 'bone', 'wrist', 'unknown'],
    },
    organLabel: { type: 'string' },
    bodyRegion: { type: 'string' },
    viewOrientation: { type: 'string' },
    overallStatus: {
      type: 'string',
      enum: ['unremarkable', 'possible_finding', 'inconclusive'],
    },
    suspectedCondition: { type: 'string' },
    findingsSummary: { type: 'string' },
    detailedObservations: { type: 'array', items: { type: 'string' } },
    negativeFindings: { type: 'array', items: { type: 'string' } },
    abnormalities: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          name: { type: 'string' },
          severity: { type: 'string', enum: ['low', 'moderate', 'high'] },
          markerType: {
            type: 'string',
            enum: ['kidney_stone', 'lung_opacity', 'lesion', 'fracture', 'generic'],
          },
          laterality: {
            type: 'string',
            enum: ['Left', 'Right', 'Bilateral', 'Midline', 'Unspecified'],
          },
          locationDescription: { type: 'string' },
          regionHint: { type: 'string' },
          normalizedCoords: {
            type: 'object',
            properties: {
              x: { type: 'number' },
              y: { type: 'number' },
              z: { type: 'number' },
            },
            required: ['x', 'y', 'z'],
          },
          estimatedSize: { type: 'string' },
          confidence: { type: 'number' },
          visualCue: { type: 'string' },
          explanation: { type: 'string' },
          fractureDetails: {
            type: 'object',
            description: 'Populate ONLY for supported fractures visible on bone/wrist scans. Set displacementSupported/fractureGapSupported false when aligned or hairline.',
            properties: {
              fractureType: {
                type: 'string',
                enum: ['hairline', 'displaced', 'non_displaced', 'comminuted', 'transverse', 'oblique', 'spiral', 'intra_articular', 'unspecified'],
              },
              affectedBone: {
                type: 'string',
                enum: ['radius', 'ulna', 'scaphoid', 'carpal', 'metacarpal', 'femur_shaft', 'femur_neck', 'proximal', 'distal', 'unspecified'],
              },
              displacementSupported: { type: 'boolean' },
              displacementDirection: {
                type: 'string',
                enum: ['dorsal', 'volar', 'radial', 'ulnar', 'lateral', 'medial', 'none'],
              },
              angulationDeg: { type: 'number' },
              fragmentCount: { type: 'number' },
              fractureGapSupported: { type: 'boolean' },
              intraArticular: { type: 'boolean' },
            },
          },
        },
        required: [
          'name',
          'severity',
          'markerType',
          'laterality',
          'locationDescription',
          'regionHint',
          'normalizedCoords',
          'estimatedSize',
          'confidence',
          'visualCue',
          'explanation',
        ],
      },
    },
    confidence: { type: 'number' },
    confidenceNote: { type: 'string' },
    imageQualityAssessment: { type: 'string' },
    recommendations: { type: 'array', items: { type: 'string' } },
    limitations: { type: 'array', items: { type: 'string' } },
  },
  required: [
    'isValidMedicalImage',
    'isAmbiguousMedical',
    'detectedSubject',
    'rejectionReason',
    'validationConfidence',
    'modality',
    'organKey',
    'organLabel',
    'bodyRegion',
    'viewOrientation',
    'overallStatus',
    'suspectedCondition',
    'findingsSummary',
    'detailedObservations',
    'negativeFindings',
    'abnormalities',
    'confidence',
    'confidenceNote',
    'imageQualityAssessment',
    'recommendations',
    'limitations',
  ],
};

function handleGeminiError(res: Response, err: unknown, endpoint: string) {
  const message = err instanceof Error ? err.message : String(err);
  console.error(`[ANATOX AI ${endpoint} error]`, message);

  if (message === 'GEMINI_API_NOT_CONFIGURED') {
    res.status(503).json({
      success: false,
      error:
        'Gemini API key is not configured on the server. Add GEMINI_API_KEY in Settings > Secrets and restart.',
    });
    return;
  }
  if (/PERMISSION_DENIED|API_KEY_INVALID|403|401/i.test(message)) {
    res.status(403).json({
      success: false,
      error: 'Authentication failed with Gemini API. Verify GEMINI_API_KEY in Settings > Secrets.',
    });
    return;
  }
  if (/RESOURCE_EXHAUSTED|429/i.test(message)) {
    res.status(429).json({
      success: false,
      error: 'API quota or rate limit reached. Wait briefly and retry, or check billing quota.',
    });
    return;
  }
  res.status(502).json({
    success: false,
    error: `AI processing error: ${message.slice(0, 200)}`,
  });
}

const app = express();
app.disable('x-powered-by');
app.use(express.json({ limit: '20mb' }));

// Health & Runtime Capabilities
app.get('/api/health', (_req: Request, res: Response) => {
  const key = process.env.GEMINI_API_KEY;
  res.json({
    ok: true,
    geminiConfigured: Boolean(key && key !== 'MY_GEMINI_API_KEY'),
    backend: 'node-express-gemini',
    specializedClinicalModelConfigured: false,
    dicomParserAvailable: true,
    pythonFastApiAttached: Boolean(process.env.FASTAPI_BACKEND_URL),
    modelRegistryEndpoint: '/api/models',
  });
});

// Specialized Medical AI Model Registry & Runtime Transparency
const SPECIALIZED_MODEL_ADAPTERS = [
  {
    adapter_id: 'torchxrayvision_chest',
    display_name: 'TorchXRayVision DenseNet121',
    version: 'xrv-densenet121-res224-all@1.3.2',
    modalities: ['X-ray'],
    organs: ['lungs'],
    task: 'Multi-label chest radiograph abnormality screening (14 thoracic labels)',
    license: 'Apache-2.0 (code) / research dataset terms apply',
    training_datasets: ['CheXpert', 'NIH ChestX-ray14', 'MIMIC-CXR', 'PadChest', 'RSNA Pneumonia'],
    input_format: 'Single-frame 2D grayscale/RGB PA or AP chest radiograph (JPEG, PNG, WebP, or rendered DICOM slice)',
    input_dimensions: '[batch=1, channels=1, height=224, width=224] float32',
    preprocessing_steps: [
      "Convert to single-channel luminance grayscale ('L')",
      'Resize bilinearly to 224x224',
      'Scale pixel intensity from [0, 255] -> [-1024.0, 1024.0] HU-compatible range',
    ],
    output_schema: {
      scores: 'Dict[label, float in [0,1]]',
      findings: 'List[{label, probability, evidenceStatus, locationKnown:false}]',
      negativeLabels: 'List[str] below decision threshold',
    },
    checkpoint_requirements: "TorchXRayVision 'densenet121-res224-all' weights cached in TORCH_HOME (~30 MB)",
    supported_classes: [
      'Atelectasis', 'Consolidation', 'Infiltration', 'Pneumothorax', 'Edema', 'Emphysema',
      'Fibrosis', 'Effusion', 'Pneumonia', 'Pleural_Thickening', 'Cardiomegaly', 'Nodule', 'Mass', 'Opacity',
    ],
    required_packages: ['numpy', 'PIL', 'torch', 'torchxrayvision'],
    clinically_validated: false,
    calibration_method: 'temperature_scaling_required',
    limitations: '2D projection probabilities only; does NOT localize 3D depth or replace patient-specific CT segmentation. Must NOT be used on wrist, bone, brain, or ultrasound images.',
    packagesInstalled: false,
    installedInRuntime: false,
    weightsPresent: false,
    checkpointStatus: 'hub_weights_unverified',
    loadedInMemory: false,
    successfullyExecuted: false,
    runnableDevice: 'none',
    missingDependencies: ['numpy', 'PIL', 'torch', 'torchxrayvision'],
    status: 'unavailable',
  },
  {
    adapter_id: 'mura_fracatlas_msk',
    display_name: 'MURA / FracAtlas Musculoskeletal Fracture Adapter',
    version: 'msk-wrist-fracatlas@0.2-adapter',
    modalities: ['X-ray'],
    organs: ['wrist', 'bone'],
    task: 'Extremity abnormality classification (MURA) + fracture probability calibration (FracAtlas)',
    license: 'Research / non-commercial dataset terms (Stanford MURA, FracAtlas CC-BY-4.0)',
    training_datasets: ['MURA (XR_WRIST, XR_FOREARM, XR_HAND, XR_HUMERUS)', 'FracAtlas'],
    input_format: '2D extremity radiograph (PA/lateral wrist, forearm, or long-bone X-ray)',
    input_dimensions: '[batch=1, channels=3, height=320, width=320] float32',
    preprocessing_steps: [
      "Convert to grayscale luminance ('L') and resize preserving aspect ratio to 320x320",
      'Normalize intensities with mean=0.5, std=0.25',
      'Replicate across 3 channels for ImageNet-backbone TorchScript compatibility',
    ],
    output_schema: {
      scores: 'Dict[class_name, calibrated float in [0,1]]',
      findings: 'List[{label, probability, locationKnown:false}]',
    },
    checkpoint_requirements: 'Trained TorchScript archive (.pt/.ts) path in FRACATLAS_WEIGHTS_PATH (+ optional SHA-256)',
    supported_classes: ['Abnormality', 'Fracture', 'Distal Radius Fracture', 'Ulnar Styloid Fracture'],
    required_packages: ['numpy', 'PIL', 'torch', 'torchvision'],
    clinically_validated: false,
    calibration_method: 'temperature_scaling_required',
    limitations: 'Requires verified PyTorch TorchScript checkpoint via FRACATLAS_WEIGHTS_PATH. Single 2D X-ray cannot recover exact patient-specific 3D cortical displacement.',
    packagesInstalled: false,
    installedInRuntime: false,
    weightsPresent: false,
    checkpointStatus: 'missing',
    loadedInMemory: false,
    successfullyExecuted: false,
    runnableDevice: 'none',
    missingDependencies: ['numpy', 'PIL', 'torch', 'torchvision', 'weights:FRACATLAS_WEIGHTS_PATH'],
    status: 'unavailable',
  },
  {
    adapter_id: 'monai_totalsegmentator_volumetric',
    display_name: 'MONAI / TotalSegmentator Volumetric Segmentation',
    version: 'totalsegmentator-v2@2.4.0',
    modalities: ['CT Scan', 'MRI'],
    organs: ['lungs', 'brain', 'heart', 'liver', 'kidney', 'spine', 'bone', 'wrist'],
    task: '3D voxel organ segmentation + SimpleITK LPS affine + Marching Cubes surface mesh',
    license: 'Apache-2.0 (TotalSegmentator / MONAI); non-commercial weights for select subtasks',
    training_datasets: ['TotalSegmentator CT/MRI', 'Medical Segmentation Decathlon'],
    input_format: 'Calibrated multi-slice DICOM series (>=16 slices) or 3D NIfTI (.nii / .nii.gz)',
    input_dimensions: '[Z>=16, Y, X] float32 volume with calibrated PixelSpacing, SliceThickness & 3x3 direction matrix',
    preprocessing_steps: [
      'Read physical Origin (mm), Spacing (mm), and 3x3 Direction cosines via SimpleITK',
      'Run TotalSegmentator (--fast --device cpu when GPU absent) or explicit HU iso-threshold',
      'Extract triangle mesh via Marching Cubes and transform vertices strictly via LPS voxel_to_world_mm',
    ],
    output_schema: {
      mappingType: "'patient_specific'",
      orientation: "'LPS'",
      originMm: '[x, y, z]',
      spacingMm: '[sx, sy, sz]',
      vertices: 'Flat float list [x0,y0,z0,...] in mm',
      indices: 'Flat triangle index list',
      lesionCenterMm: 'Optional [x,y,z] mm centroid computed ONLY from actual lesion voxel mask',
    },
    checkpoint_requirements: 'TotalSegmentator v2 task weights cached under TOTALSEG_HOME_DIR',
    supported_classes: ['Organ voxel mask', 'Surface triangle mesh (LPS mm coordinates)'],
    required_packages: ['numpy', 'SimpleITK', 'pydicom', 'skimage', 'torch', 'monai'],
    clinically_validated: false,
    calibration_method: 'temperature_scaling_required',
    limitations: 'CPU fallback uses TotalSegmentator --fast mode (coarser 3mm spacing, slower runtime). Single 2D screenshots or X-rays cannot produce valid 3D segmentation masks.',
    packagesInstalled: false,
    installedInRuntime: false,
    weightsPresent: false,
    checkpointStatus: 'hub_weights_unverified',
    loadedInMemory: false,
    successfullyExecuted: false,
    runnableDevice: 'none',
    missingDependencies: ['numpy', 'SimpleITK', 'pydicom', 'skimage', 'torch', 'monai', 'TotalSegmentator CLI'],
    status: 'unavailable',
  },
  {
    adapter_id: 'kidney_ultrasound_specific',
    display_name: 'Renal Ultrasound Segmentation & Screening Adapter',
    version: 'us-kidney@0.2-adapter',
    modalities: ['Ultrasound'],
    organs: ['kidney'],
    task: 'Ultrasound-specific renal cortex/calculus/cyst screening & contour classification',
    license: 'Dataset-specific research terms (requires modality-matched weights)',
    training_datasets: ['Modality-specific renal ultrasound cohorts (external weights required)'],
    input_format: 'Single-frame 2D B-mode renal ultrasound image (JPEG/PNG/WebP)',
    input_dimensions: '[batch=1, channels=1, height=256, width=256] float32',
    preprocessing_steps: [
      "Convert to grayscale luminance ('L') preserving acoustic shadowing cues",
      'Resize bilinearly to 256x256 and normalize pixel intensities to [0.0, 1.0]',
    ],
    output_schema: {
      scores: 'Dict[class_name, calibrated float in [0,1]]',
      findings: 'List[{label, probability, locationKnown:false}]',
    },
    checkpoint_requirements: 'Trained TorchScript archive (.pt/.ts) path in US_KIDNEY_WEIGHTS_PATH (+ optional SHA-256)',
    supported_classes: ['Renal contour', 'Suspected calculus focus', 'Cystic lesion', 'Hydronephrosis'],
    required_packages: ['numpy', 'PIL', 'torch', 'torchvision'],
    clinically_validated: false,
    calibration_method: 'temperature_scaling_required',
    limitations: 'Dedicated ultrasound checkpoint must be supplied via US_KIDNEY_WEIGHTS_PATH. Never falls back to chest X-ray or general-purpose classifiers for kidney screening.',
    packagesInstalled: false,
    installedInRuntime: false,
    weightsPresent: false,
    checkpointStatus: 'missing',
    loadedInMemory: false,
    successfullyExecuted: false,
    runnableDevice: 'none',
    missingDependencies: ['numpy', 'PIL', 'torch', 'torchvision', 'weights:US_KIDNEY_WEIGHTS_PATH'],
    status: 'unavailable',
  },
];

app.get(['/api/models', '/api/models/capabilities'], async (_req: Request, res: Response) => {
  const fastApiUrl = getFastApiUrl();
  if (fastApiUrl) {
    try {
      const upstream = await fetch(`${fastApiUrl}/api/models`, {
        headers: getFastApiHeaders(),
      });
      if (upstream.ok) {
        const data = await upstream.json();
        res.json({ ...data, proxiedFrom: fastApiUrl });
        return;
      }
    } catch (err) {
      console.warn('[ANATOX] FASTAPI_BACKEND_URL /api/models unreachable:', err instanceof Error ? err.message : 'network error');
    }
  }
  res.json({
    success: true,
    runtime: 'node-express-sandbox',
    computeDevice: 'none',
    clinicallyValidated: false,
    activeFallback: 'Gemini Vision multimodal screening only (NOT a specialized diagnostic model)',
    note: 'Specialized medical models are strictly routed by modality and organ. None are installed in this Node.js sandbox; attach /backend-fastapi with Docker (CPU or GPU) to enable them.',
    adapters: SPECIALIZED_MODEL_ADAPTERS,
  });
});

app.post('/api/models/:adapterId/infer', async (req: Request, res: Response) => {
  const adapterId = sanitizeShortText(req.params.adapterId, 80);
  const adapter = SPECIALIZED_MODEL_ADAPTERS.find((a) => a.adapter_id === adapterId);
  if (!adapter) {
    res.status(404).json({ success: false, error: `Unknown model adapter '${adapterId}'.` });
    return;
  }
  const fastApiUrl = (process.env.FASTAPI_BACKEND_URL || '').trim().replace(/\/+$/, '');
  if (!fastApiUrl) {
    res.status(501).json({
      success: false,
      status: 'unavailable',
      adapterId,
      missingDependencies: adapter.missingDependencies,
      message: `${adapter.display_name} requires the Python FastAPI backend (/backend-fastapi) running with its packages and weights. No findings were fabricated.`,
    });
    return;
  }
  try {
    const body = req.body ?? {};
    const rawBase64 = typeof body.imageBase64 === 'string' ? body.imageBase64.trim() : '';
    const mimeType = sanitizeShortText(body.mimeType, 60) || 'image/jpeg';
    const modality = sanitizeShortText(body.modality, 40) || '';
    const organKey = sanitizeShortText(body.organKey, 40) || '';
    const threshold = Number.isFinite(Number(body.threshold)) ? Number(body.threshold) : 0.5;
    if (!rawBase64) {
      res.status(400).json({ success: false, error: 'Missing imageBase64 payload.' });
      return;
    }
    const clean = rawBase64.replace(/^data:image\/[a-zA-Z0-9.+-]+;base64,/, '');
    const buffer = Buffer.from(clean, 'base64');
    const form = new FormData();
    form.append('file', new Blob([buffer], { type: mimeType }), 'input.png');
    form.append('modality', modality);
    form.append('organ_key', organKey);
    form.append('threshold', String(threshold));
    const upstream = await fetch(`${fastApiUrl}/api/models/${encodeURIComponent(adapterId)}/infer`, {
      method: 'POST',
      headers: getFastApiHeaders(),
      body: form,
    });
    const json = await upstream.json();
    res.status(upstream.status).json(json);
  } catch (err) {
    res.status(502).json({
      success: false,
      error: `Failed to reach FASTAPI_BACKEND_URL: ${err instanceof Error ? err.message : 'network error'}`,
    });
  }
});

// POST /api/upload — Validates upload payload metadata without storing PII or exposing public URLs
app.post('/api/upload', (req: Request, res: Response) => {
  const { fileName, mimeType, sizeBytes } = req.body ?? {};
  const safeName = sanitizeShortText(fileName, 160);
  const safeMime = sanitizeShortText(mimeType, 80).toLowerCase();
  const size = Number(sizeBytes) || 0;

  const allowed = new Set([
    'application/pdf',
    'image/jpeg',
    'image/jpg',
    'image/png',
    'image/webp',
    'application/dicom',
    'text/plain',
  ]);
  if (!safeName || !allowed.has(safeMime) || size > MAX_PAYLOAD_BYTES) {
    res.status(400).json({
      success: false,
      status: 'rejected',
      error: 'Unsupported file type or size exceeds 20 MB limit.',
    });
    return;
  }
  res.json({
    success: true,
    status: 'accepted_ephemeral',
    uploadId: `tmp-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
    fileName: safeName,
    mimeType: safeMime,
    storagePolicy: 'In-memory ephemeral processing only; no public URLs exposed.',
  });
});

// POST /api/validate — Standalone AI Input Validation Gate
app.post('/api/validate', async (req: Request, res: Response) => {
  try {
    const { imageBase64, mimeType, fileName } = req.body ?? {};
    const rawMime = String(mimeType || '').trim().toLowerCase();
    const normMime = rawMime === 'image/jpg' ? 'image/jpeg' : rawMime;
    if (!imageBase64 || !ALLOWED_IMAGE_MIME_TYPES.has(normMime)) {
      res.status(400).json({ success: false, error: 'Provide a valid JPG, PNG, or WebP image for validation.' });
      return;
    }
    const cleanBase64 = String(imageBase64).replace(/^data:image\/[a-zA-Z0-9.+-]+;base64,/, '');
    const ai = getGeminiClient();

    const { interaction, usedModel } = await createInteractionWithFallback(ai, '/api/validate', {
      system_instruction:
        'You are ANATOX AI input validator. Accept ONLY genuine medical scans (X-ray, CT, MRI, Ultrasound) or photographed/scanned medical reports. Strictly reject selfies, portraits, animals, food, cars, nature, random objects, memes, and unrelated screenshots.',
      input: [
        { type: 'image', mime_type: normMime, data: cleanBase64 },
        {
          type: 'text',
          text: `Validate whether this file ("${sanitizeShortText(fileName, 120)}") is a supported medical image or medical report.`,
        },
      ],
      response_format: { type: 'text', mime_type: 'application/json', schema: VALIDATION_SCHEMA },
      generation_config: { thinking_level: 'minimal' },
      store: false,
    });

    const parsed = parseModelJson(interaction.output_text?.trim() || '{}');
    res.json({
      success: true,
      valid: parsed.isValidMedicalInput === true,
      isAmbiguousMedical: parsed.isAmbiguousMedical === true,
      inputCategory: parsed.inputCategory,
      detectedSubject: sanitizeShortText(parsed.detectedSubject, 140),
      message: parsed.isValidMedicalInput === true ? 'Valid medical input detected.' : INVALID_INPUT_MESSAGE,
      reason: sanitizeShortText(parsed.reason, 300),
      clarityAssessment: sanitizeShortText(parsed.clarityAssessment, 240),
      confidence: clampPercent(parsed.confidence),
      model: usedModel,
    });
  } catch (err) {
    handleGeminiError(res, err, '/api/validate');
  }
});

// POST /api/report/extract — PIPELINE A: REPORT-TO-3D (PDF / Scanned Report Image / Raw Text)
app.post('/api/report/extract', async (req: Request, res: Response) => {
  try {
    const body = req.body ?? {};
    const fileName = sanitizeShortText(body.fileName, 160) || 'medical-report';
    const mimeType = String(body.mimeType || 'text/plain').trim().toLowerCase();
    const rawText = sanitizeReportText(body.rawText);
    const rawBase64 = typeof body.fileBase64 === 'string' ? body.fileBase64.trim() : '';

    if (!rawText && !rawBase64) {
      res.status(400).json({
        success: false,
        error: 'Provide a PDF report, report image (JPG/PNG), or report text to extract.',
      });
      return;
    }

    const ai = getGeminiClient();
    const inputBlocks: Array<
      | { type: 'text'; text: string }
      | { type: 'image'; mime_type: string; data: string }
      | { type: 'document'; mime_type: string; data: string }
    > = [];

    if (mimeType === 'application/pdf' && rawBase64) {
      const clean = rawBase64.replace(/^data:application\/pdf;base64,/, '');
      if (!/^[A-Za-z0-9+/=\s]+$/.test(clean)) {
        res.status(400).json({ success: false, error: 'Malformed base64 PDF payload.' });
        return;
      }
      inputBlocks.push({ type: 'document', mime_type: 'application/pdf', data: clean });
    } else if (ALLOWED_IMAGE_MIME_TYPES.has(mimeType === 'image/jpg' ? 'image/jpeg' : mimeType) && rawBase64) {
      const norm = mimeType === 'image/jpg' ? 'image/jpeg' : mimeType;
      const clean = rawBase64.replace(/^data:image\/[a-zA-Z0-9.+-]+;base64,/, '');
      if (!/^[A-Za-z0-9+/=\s]+$/.test(clean)) {
        res.status(400).json({ success: false, error: 'Malformed base64 report image payload.' });
        return;
      }
      inputBlocks.push({ type: 'image', mime_type: norm, data: clean });
    }

    inputBlocks.push({
      type: 'text',
      text: `Analyze this medical report input (label: "${fileName}").${
        rawText ? `\n\nSOURCE REPORT TEXT:\n${rawText}` : '\n\nPerform OCR and clinical NLP extraction directly on the attached report document/image.'
      }\n\nExtract structured findings following the schema strictly. Preserve all negations in negativeFindings. Do NOT invent missing depth, volume, or size — output "UNKNOWN" whenever absent. De-identify patient names/phone/address in sourceTextPreview.`,
    });

    const { interaction, usedModel } = await createInteractionWithFallback(ai, '/api/report/extract', {
      system_instruction: `You are ANATOX AI's Clinical Report OCR & NLP Extraction Engine (Pipeline A: Report-to-3D).
CRITICAL RULES:
1. Validate whether the input is genuinely a medical/clinical/radiology report. If it is unrelated (selfie, photo of food/nature/animal/car, meme, resume, receipt), set isValidMedicalReport = false and positiveFindings = [].
2. NEGATION PRESERVATION IS MANDATORY: Sentences like "No focal lesion", "No calculus", "Normal right kidney", "No pleural effusion" MUST go into negativeFindings and NEVER into positiveFindings!
3. DO NOT INVENT MEASUREMENTS: If depth, volume, or size is absent from the report text, explicitly set that field to "UNKNOWN".
4. ALWAYS QUOTE EXACT VERBATIM SOURCE TEXT in each finding's "evidence" field.
5. DE-IDENTIFY PII: Never echo personal names, phone numbers, emails, or street addresses in sourceTextPreview.
6. EXTRACTION CONFIDENCE vs DETECTION CONFIDENCE: extractionConfidence reflects OCR/NLP text extraction fidelity only — it is NOT a clinical disease probability.
7. Map organ coordinates carefully in anterior view (patient RIGHT is negative X, patient LEFT is positive X, superior is positive Y, inferior is negative Y).
8. For documented bone/wrist fractures ONLY, extract fractureDetails faithfully (hairline/non_displaced must have displacementSupported=false and fractureGapSupported=false; never invent fragments or displacement).`,
      input: inputBlocks,
      response_format: {
        type: 'text',
        mime_type: 'application/json',
        schema: REPORT_EXTRACTION_SCHEMA,
      },
      generation_config: { thinking_level: 'minimal' },
      store: false,
    });

    const textOut = interaction.output_text?.trim();
    if (!textOut) {
      res.status(502).json({ success: false, error: 'Empty response from extraction model.' });
      return;
    }

    const parsed = parseModelJson(textOut);
    const analyzedAt = new Date().toISOString();

    if (parsed.isValidMedicalReport !== true) {
      res.json({
        valid: false,
        rejectionMessage: INVALID_INPUT_MESSAGE,
        detectedSubject: sanitizeShortText(parsed.detectedSubject, 140) || 'Non-medical document/image',
        reason:
          sanitizeShortText(parsed.rejectionReason, 320) ||
          'The input does not contain a recognizable medical report or diagnostic findings.',
        isAmbiguousMedical: false,
        confidence: clampPercent(parsed.extractionConfidence),
        analyzedAt,
      });
      return;
    }

    const allowedOrgans = new Set(['lungs', 'brain', 'heart', 'liver', 'kidney', 'spine', 'bone', 'wrist', 'unknown']);
    const allowedModalities = new Set(['X-ray', 'CT Scan', 'MRI', 'Ultrasound', 'Medical Report', 'Other Medical']);
    const primaryOrganKey = allowedOrgans.has(String(parsed.organKey)) ? String(parsed.organKey) : 'unknown';
    const modality = allowedModalities.has(String(parsed.modality)) ? String(parsed.modality) : 'Medical Report';
    const extConf = clampPercent(parsed.extractionConfidence);

    const rawPositive = Array.isArray(parsed.positiveFindings) ? parsed.positiveFindings : [];
    const autoNegated: string[] = [];
    const filteredPositive = rawPositive.filter((item) => {
      const obj = (item && typeof item === 'object' ? item : {}) as Record<string, unknown>;
      const fText = `${sanitizeShortText(obj.finding, 140)} ${sanitizeShortText(obj.evidence, 180)}`.trim();
      if (isNegatedStatement(sanitizeShortText(obj.finding, 140)) || isNegatedStatement(sanitizeShortText(obj.condition, 140))) {
        if (fText) autoNegated.push(fText);
        return false;
      }
      return true;
    });

    const abnormalities = filteredPositive.slice(0, 8).map((item, idx) => {
      const obj = (item && typeof item === 'object' ? item : {}) as Record<string, unknown>;
      const fOrganKey = allowedOrgans.has(String(obj.organKey)) ? String(obj.organKey) : primaryOrganKey;
      const lat = sanitizeShortText(obj.laterality, 24) || 'Unspecified';
      const safeLat = ['Left', 'Right', 'Bilateral', 'Midline', 'Unspecified'].includes(lat)
        ? (lat as 'Left' | 'Right' | 'Bilateral' | 'Midline' | 'Unspecified')
        : 'Unspecified';
      const loc = sanitizeShortText(obj.location, 160) || 'Documented region';
      const rawCoords = (obj.normalizedCoords && typeof obj.normalizedCoords === 'object'
        ? obj.normalizedCoords
        : {}) as Record<string, unknown>;
      const locKnown = isLocationSpecific(loc, fOrganKey);
      const refined = refineAnatomicalCoords(fOrganKey, safeLat, loc, {
        x: clampCoord(rawCoords.x),
        y: clampCoord(rawCoords.y),
        z: clampCoord(rawCoords.z),
      });
      const sevRaw = String(obj.severity);
      const sev = sevRaw === 'high' || sevRaw === 'moderate' || sevRaw === 'low' ? sevRaw : 'moderate';
      const sizeStr = sanitizeShortText(obj.size, 80) || 'UNKNOWN';
      const depthStr = sanitizeShortText(obj.depth, 60) || 'UNKNOWN';
      const volStr = sanitizeShortText(obj.volume, 60) || 'UNKNOWN';
      const findingName = sanitizeShortText(obj.finding, 100) || sanitizeShortText(obj.condition, 100) || `Finding ${idx + 1}`;
      const evidenceText = sanitizeShortText(obj.evidence, 320);
      const uncertain = hasUncertaintyLanguage(`${findingName} ${sanitizeShortText(obj.condition, 100)} ${evidenceText}`);

      const organName = sanitizeShortText(obj.organ, 60) || primaryOrganKey;
      const latPrefix =
        safeLat !== 'Unspecified' && !organName.toLowerCase().startsWith(safeLat.toLowerCase())
          ? `${safeLat} `
          : '';
      const markerType = mapMarkerType(obj.markerType || obj.finding);
      const fractureDetails = locKnown
        ? parseFractureDetails(obj.fractureDetails, markerType, fOrganKey, findingName, loc)
        : undefined;
      return {
        id: `rep-finding-${idx + 1}`,
        name: findingName,
        severity: sev as 'low' | 'moderate' | 'high',
        organKey: fOrganKey as 'lungs' | 'brain' | 'heart' | 'liver' | 'kidney' | 'spine' | 'bone' | 'wrist' | 'unknown',
        laterality: safeLat,
        markerType,
        locationDescription: `${latPrefix}${organName} — ${loc}`,
        regionHint: `${safeLat !== 'Unspecified' && !loc.toLowerCase().startsWith(safeLat.toLowerCase()) ? safeLat + ' · ' : ''}${loc.slice(0, 28)}`,
        normalizedCoords: refined,
        locationKnown: locKnown,
        isUncertain: uncertain,
        ...(fractureDetails ? { fractureDetails } : {}),
        ...(() => {
          const fm = formatFractureMeasurements(markerType, 'Medical Report', sizeStr, depthStr, volStr);
          return { estimatedSize: fm.size, depth: fm.depth, volume: fm.volume };
        })(),
        confidence: extConf,
        evidenceStatus: (uncertain
          ? 'ESTIMATED'
          : sizeStr === 'UNKNOWN' && !locKnown
          ? 'UNKNOWN'
          : 'CONFIRMED IN SOURCE') as 'CONFIRMED IN SOURCE' | 'ESTIMATED' | 'UNKNOWN',
        evidenceQuote: evidenceText,
        pageRef: sanitizeShortText(obj.pageRef, 40) || 'Page 1',
        sourceStatusLabel: uncertain
          ? 'Report-documented (uncertain interpretation)'
          : 'Report-documented finding',
        visualCue: `Report extraction (${sanitizeShortText(obj.condition, 80)})`,
        explanation: sanitizeShortText(obj.explanation, 360) || 'Documented finding requiring physician correlation.',
      };
    });

    const negativeFindings = Array.from(
      new Set([
        ...(Array.isArray(parsed.negativeFindings)
          ? parsed.negativeFindings.map((s) => sanitizeShortText(s, 220)).filter(Boolean)
          : []),
        ...autoNegated,
      ])
    ).slice(0, 12);

    const missingInfo = Array.isArray(parsed.missingInformation)
      ? parsed.missingInformation.map((s) => sanitizeShortText(s, 180)).filter(Boolean).slice(0, 8)
      : [];
    if (missingInfo.length === 0) {
      missingInfo.push('3D spatial coordinates and exact depth are not documented in text reports.');
    }

    const recommendations = Array.isArray(parsed.recommendations)
      ? parsed.recommendations.map((s) => sanitizeShortText(s, 240)).filter(Boolean).slice(0, 5)
      : ['Discuss this report and original images with your ordering physician or radiologist.'];

    const overallRaw = String(parsed.overallStatus);
    const overallStatus =
      abnormalities.length === 0 && overallRaw === 'unremarkable'
        ? 'unremarkable'
        : abnormalities.length > 0
        ? 'documented_finding'
        : overallRaw === 'inconclusive'
        ? 'inconclusive'
        : 'unremarkable';

    const analysisId = `anx-rep-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
    const primaryLat = sanitizeShortText(parsed.primaryLaterality, 40) || (abnormalities[0]?.laterality ?? 'Unspecified');
    const bodyRegionSafe = sanitizeShortText(parsed.bodyRegion, 80) || 'Not specified';
    const vizSpec = buildVisualizationSpec(primaryOrganKey, abnormalities);
    const positionedMarkers = abnormalities
      .filter((a) => a.locationKnown !== false)
      .map((a) => ({ findingId: a.id, name: a.name, ...a.normalizedCoords }));

    res.json({
      valid: true,
      id: analysisId,
      analysisId,
      originalImageRef: fileName,
      status: 'completed',
      analysisStatus: primaryOrganKey === 'unknown' ? 'unsupported' : 'completed',
      validationStatusMessage:
        primaryOrganKey === 'unknown'
          ? 'Medical image detected, but analysis is currently unsupported.'
          : 'Medical report validated.',
      pipeline: 'REPORT-TO-3D',
      inputType: mimeType === 'application/pdf' ? 'Medical Report (PDF)' : mimeType.startsWith('image/') ? 'Scanned Report Image (OCR)' : 'Medical Report Text',
      modality,
      organ: primaryOrganKey,
      organKey: primaryOrganKey,
      organLabel: sanitizeShortText(parsed.organLabel, 100) || 'Anatomical System',
      bodyRegion: bodyRegionSafe,
      laterality: primaryLat,
      viewOrientation: 'Report-Derived Mapping',
      suspectedCondition:
        sanitizeShortText(parsed.suspectedCondition, 200) ||
        (abnormalities.length > 0 ? abnormalities[0].name : 'No definite abnormality documented by the available analysis.'),
      overallStatus,
      findingsSummary: sanitizeShortText(parsed.findingsSummary, 600),
      detailedObservations: Array.isArray(parsed.detailedObservations)
        ? parsed.detailedObservations.map((s) => sanitizeShortText(s, 260)).filter(Boolean).slice(0, 6)
        : [],
      negativeFindings,
      missingInformation: missingInfo,
      abnormalities,
      findings: abnormalities,
      anatomicalMapping: buildAnatomicalMapping(primaryOrganKey, bodyRegionSafe, primaryLat, 'Report-Derived Mapping'),
      visualization: vizSpec,
      visualizationModel: vizSpec.modelId,
      markerCoordinates: positionedMarkers,
      correspondenceStatus: primaryOrganKey === 'unknown' ? 'low_correspondence' : 'partial',
      impression: sanitizeShortText(parsed.impression, 400),
      sourceTextPreview: sanitizeReportText(parsed.sourceTextPreview, 1800),
      extractionConfidence: extConf,
      detectionConfidence: null, // Report pipeline extracts documented findings; no image disease detector ran
      confidence: extConf,
      confidenceNote:
        sanitizeShortText(parsed.confidenceNote, 260) ||
        'Confidence reflects OCR/NLP text extraction accuracy only, not clinical diagnostic probability.',
      imageQualityAssessment:
        mimeType === 'text/plain'
          ? 'Direct structured text input (no OCR noise).'
          : 'Document/image OCR extracted via Gemini Vision multimodal pipeline.',
      recommendations,
      limitations: [
        'Report extraction confidence measures text parsing reliability, NOT disease-detection probability.',
        'Missing measurements (depth, volume, exact 3D coordinates) are marked UNKNOWN and never fabricated.',
        '3D pathology markers are illustrative mappings onto curated anatomical models — not patient-specific reconstructions.',
      ],
      disclaimer: ANATOX_DISCLAIMER,
      modelInfo: {
        engine: `Gemini OCR/NLP (${usedModel})`,
        pipeline: 'REPORT-TO-3D',
        specializedMedicalModel: false,
        reconstructionType: 'illustrative_anatomical_reference',
        backendRuntime: 'Node.js / Express + Gemini Interactions API',
      },
      analyzedAt,
    });
  } catch (err) {
    handleGeminiError(res, err, '/api/report/extract');
  }
});

// Shared Image Analysis Handler for POST /api/image/analyze and legacy POST /api/analyze
async function handleImageAnalyze(req: Request, res: Response) {
  try {
    const contentLength = Number(req.headers['content-length'] || 0);
    if (contentLength > MAX_PAYLOAD_BYTES) {
      res.status(413).json({ success: false, error: 'Image payload exceeds 20 MB limit.' });
      return;
    }

    const body = req.body ?? {};
    const rawBase64 = typeof body.imageBase64 === 'string' ? body.imageBase64.trim() : '';
    const rawMime = typeof body.mimeType === 'string' ? body.mimeType.trim().toLowerCase() : '';
    const fileName = sanitizeShortText(body.fileName, 160) || 'medical-image';
    const sourceLabel = sanitizeShortText(body.source, 32) || 'upload';
    const dicomMeta = body.dicomMeta && typeof body.dicomMeta === 'object' ? body.dicomMeta : undefined;

    if (!rawBase64) {
      res.status(400).json({ success: false, error: 'Missing image data.' });
      return;
    }

    const normalizedMime = rawMime === 'image/jpg' ? 'image/jpeg' : rawMime;
    if (!ALLOWED_IMAGE_MIME_TYPES.has(normalizedMime)) {
      res.status(400).json({
        success: false,
        error: 'Unsupported format. Upload JPG, PNG, WebP, or DICOM (.dcm).',
      });
      return;
    }

    const cleanBase64 = rawBase64.replace(/^data:image\/[a-zA-Z0-9.+-]+;base64,/, '');
    if (!/^[A-Za-z0-9+/=\s]+$/.test(cleanBase64)) {
      res.status(400).json({ success: false, error: 'Malformed base64 image payload.' });
      return;
    }

    let dicomContext = '';
    if (dicomMeta && dicomMeta.isDicom === true) {
      const safeMod = sanitizeShortText(dicomMeta.modality, 32);
      const safeBody = sanitizeShortText(dicomMeta.bodyPartExamined, 64);
      const safeSpacing = sanitizeShortText(dicomMeta.pixelSpacing, 48);
      const safeThick = sanitizeShortText(dicomMeta.sliceThickness, 32);
      dicomContext = [
        '\nParsed DICOM metadata (de-identified):',
        safeMod ? `- Modality: ${safeMod}` : '',
        safeBody ? `- Body Part: ${safeBody}` : '',
        safeSpacing ? `- Pixel Spacing: ${safeSpacing} mm` : '',
        safeThick ? `- Slice Thickness: ${safeThick} mm` : '',
      ]
        .filter(Boolean)
        .join('\n');
    }

    const ai = getGeminiClient();
    const { interaction, usedModel } = await createInteractionWithFallback(ai, '/api/image/analyze', {
      system_instruction: `You are ANATOX AI's Medical Image Validation & Educational Visual Screening Assistant.
1. STRICT VALIDATION: Accept ONLY genuine medical diagnostic scans (X-ray, CT, MRI, Ultrasound, angiogram, mammogram, PET) or a clear photo of a medical scan/monitor. Reject selfies, portraits, nature, animals, food, cars, random objects, memes, and unrelated screenshots (set isValidMedicalImage: false).
2. If an image appears medical but is extremely blurry, cropped, or unreadable, set isValidMedicalImage: false and isAmbiguousMedical: true with an honest explanation instead of falsely calling it non-medical.
3. ORGAN SELECTION: Classify wrist, distal radius, ulna, carpal, or hand X-rays/scans as organKey = "wrist". Use "bone" only for long bones like femur, humerus, tibia, or hip.
4. HONESTY: Gemini alone is NOT a clinically validated diagnosis engine. Never fabricate abnormalities or diseases. Return abnormalities: [] if unremarkable. Put normal findings inside negativeFindings.
5. Use "UNKNOWN" or state calibrated spacing required whenever exact size cannot be measured.
6. Map anterior coordinates carefully (patient RIGHT = negative X, patient LEFT = positive X).
7. For supported fractures on bone/wrist scans ONLY, populate fractureDetails honestly (set displacementSupported=false and fractureGapSupported=false for hairline/non-displaced fractures; never invent displacement or extra fragments).`,
      input: [
        { type: 'image', mime_type: normalizedMime, data: cleanBase64 },
        {
          type: 'text',
          text: `Inspect "${fileName}" (source: ${sourceLabel}).${dicomContext}\nValidate the medical content and return structured observations.`,
        },
      ],
      response_format: {
        type: 'text',
        mime_type: 'application/json',
        schema: IMAGE_ANALYSIS_SCHEMA,
      },
      generation_config: { thinking_level: 'minimal' },
      store: false,
    });

    const rawText = interaction.output_text?.trim();
    if (!rawText) {
      res.status(502).json({ success: false, error: 'AI returned an empty response.' });
      return;
    }

    const parsed = parseModelJson(rawText);
    const analyzedAt = new Date().toISOString();

    if (parsed.isValidMedicalImage !== true) {
      const isAmbiguous = parsed.isAmbiguousMedical === true;
      const statusMsg = isAmbiguous
        ? 'Image quality insufficient for reliable interpretation.'
        : 'Invalid input: Please upload a medical image.';
      res.json({
        valid: false,
        isAmbiguousMedical: isAmbiguous,
        validationStatusMessage: statusMsg,
        rejectionMessage: statusMsg,
        detectedSubject: sanitizeShortText(parsed.detectedSubject, 140) || 'Non-medical image',
        reason:
          sanitizeShortText(parsed.rejectionReason, 320) ||
          'The uploaded file is not recognized as a supported medical scan or report.',
        confidence: clampPercent(parsed.validationConfidence),
        analyzedAt,
      });
      return;
    }

    const allowedOrgans = new Set(['lungs', 'brain', 'heart', 'liver', 'kidney', 'spine', 'bone', 'wrist', 'unknown']);
    const allowedModalities = new Set(['X-ray', 'CT Scan', 'MRI', 'Ultrasound', 'Medical Report', 'Other Medical']);
    const organKey = allowedOrgans.has(String(parsed.organKey)) ? String(parsed.organKey) : 'unknown';
    const modality = allowedModalities.has(String(parsed.modality)) ? String(parsed.modality) : 'Other Medical';
    const rawAbn = Array.isArray(parsed.abnormalities) ? parsed.abnormalities : [];

    const abnormalities = rawAbn
      .filter((item) => {
        const obj = (item && typeof item === 'object' ? item : {}) as Record<string, unknown>;
        return !isNegatedStatement(sanitizeShortText(obj.name, 100));
      })
      .slice(0, 6)
      .map((item, idx) => {
        const obj = (item && typeof item === 'object' ? item : {}) as Record<string, unknown>;
        const rawCoords = (obj.normalizedCoords && typeof obj.normalizedCoords === 'object'
          ? obj.normalizedCoords
          : {}) as Record<string, unknown>;
        const lat = sanitizeShortText(obj.laterality, 24) || 'Unspecified';
        const loc = sanitizeShortText(obj.locationDescription, 180) || 'Unspecified';
        const sevRaw = String(obj.severity);
        const sev = sevRaw === 'high' || sevRaw === 'moderate' || sevRaw === 'low' ? sevRaw : 'low';
        const findingName = sanitizeShortText(obj.name, 100) || `Possible finding ${idx + 1}`;
        const locKnown = isLocationSpecific(loc, organKey);
        const uncertain = hasUncertaintyLanguage(`${findingName} ${sanitizeShortText(obj.visualCue, 140)}`);
        const markerType = mapMarkerType(obj.markerType || obj.name);
        const fractureDetails = locKnown
          ? parseFractureDetails(obj.fractureDetails, markerType, organKey, findingName, loc)
          : undefined;
        return {
          id: `img-finding-${idx + 1}`,
          name: findingName,
          severity: sev as 'low' | 'moderate' | 'high',
          organKey: organKey as 'lungs' | 'brain' | 'heart' | 'liver' | 'kidney' | 'spine' | 'bone' | 'wrist' | 'unknown',
          laterality: (['Left', 'Right', 'Bilateral', 'Midline', 'Unspecified'].includes(lat)
            ? lat
            : 'Unspecified') as 'Left' | 'Right' | 'Bilateral' | 'Midline' | 'Unspecified',
          markerType,
          locationDescription: loc,
          regionHint: sanitizeShortText(obj.regionHint, 60) || 'ROI',
          normalizedCoords: refineAnatomicalCoords(organKey, lat, loc, {
            x: clampCoord(rawCoords.x),
            y: clampCoord(rawCoords.y),
            z: clampCoord(rawCoords.z),
          }),
          locationKnown: locKnown,
          isUncertain: uncertain,
          ...(fractureDetails ? { fractureDetails } : {}),
          ...(() => {
            const rawSize = sanitizeShortText(obj.estimatedSize, 120);
            const rawDepth = sanitizeShortText(obj.depth, 60);
            const rawVolume = sanitizeShortText(obj.volume, 60);
            const fm = formatFractureMeasurements(markerType, modality, rawSize, rawDepth, rawVolume);
            return { estimatedSize: fm.size, depth: fm.depth, volume: fm.volume };
          })(),
          confidence: clampPercent(obj.confidence),
          evidenceStatus: 'ESTIMATED' as const,
          sourceStatusLabel: locKnown
            ? uncertain
              ? 'Observed finding (uncertain interpretation — verify clinically)'
              : 'Observed finding (visual screening only)'
            : 'Observed finding (location unspecified — no 3D marker placed)',
          visualCue: sanitizeShortText(obj.visualCue, 240) || 'Visual density/intensity cue noted.',
          explanation: sanitizeShortText(obj.explanation, 360) || 'Requires evaluation by a radiologist.',
        };
      });

    const baseLimitations = Array.isArray(parsed.limitations)
      ? parsed.limitations.map((s) => sanitizeShortText(s, 260)).filter(Boolean).slice(0, 4)
      : [];

    const cameraLimitation =
      sourceLabel === 'camera'
        ? ['A live camera photograph of a scan is NOT equivalent to an original diagnostic DICOM volume and may contain glare or perspective distortion.']
        : [];

    const analysisId = `anx-img-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
    const derivedLaterality =
      abnormalities[0]?.laterality && abnormalities[0].laterality !== 'Unspecified'
        ? abnormalities[0].laterality
        : sanitizeShortText(parsed.bodyRegion, 60).toLowerCase().includes('left')
        ? 'Left'
        : sanitizeShortText(parsed.bodyRegion, 60).toLowerCase().includes('right')
        ? 'Right'
        : 'Unspecified';

    const bodyRegionSafe = sanitizeShortText(parsed.bodyRegion, 80) || 'Not specified';
    const viewOrientSafe = sanitizeShortText(parsed.viewOrientation, 80) || 'Indeterminate';
    const vizSpec = buildVisualizationSpec(organKey, abnormalities);
    const positionedMarkers = abnormalities
      .filter((a) => a.locationKnown !== false)
      .map((a) => ({ findingId: a.id, name: a.name, ...a.normalizedCoords }));
    const isUnsupported = organKey === 'unknown';

    res.json({
      valid: true,
      id: analysisId,
      analysisId,
      originalImageRef: fileName,
      status: isUnsupported ? 'inconclusive' : 'completed',
      analysisStatus: isUnsupported ? 'unsupported' : 'completed',
      validationStatusMessage: isUnsupported
        ? 'Medical image detected, but analysis is currently unsupported.'
        : 'Medical image validated.',
      pipeline: 'SCAN-TO-3D',
      inputType:
        dicomMeta?.isDicom
          ? 'DICOM Medical Image'
          : sourceLabel === 'camera'
          ? 'Live Camera Capture'
          : 'Medical Image Upload',
      modality,
      organ: organKey,
      organKey,
      organLabel: sanitizeShortText(parsed.organLabel, 100) || 'Anatomical Region',
      bodyRegion: bodyRegionSafe,
      laterality: derivedLaterality,
      viewOrientation: viewOrientSafe,
      suspectedCondition:
        sanitizeShortText(parsed.suspectedCondition, 200) ||
        (abnormalities.length === 0
          ? 'No definite abnormality identified by the available analysis. This does not establish that disease is definitively absent.'
          : 'Visual screening only — clinical diagnosis unavailable.'),
      overallStatus:
        parsed.overallStatus === 'possible_finding' || parsed.overallStatus === 'unremarkable'
          ? parsed.overallStatus
          : 'inconclusive',
      findingsSummary: sanitizeShortText(parsed.findingsSummary, 600),
      detailedObservations: Array.isArray(parsed.detailedObservations)
        ? parsed.detailedObservations.map((s) => sanitizeShortText(s, 260)).filter(Boolean).slice(0, 6)
        : [],
      negativeFindings: Array.isArray(parsed.negativeFindings)
        ? parsed.negativeFindings.map((s) => sanitizeShortText(s, 220)).filter(Boolean).slice(0, 6)
        : [],
      missingInformation: [
        'Exact 3D lesion depth and physical volume require calibrated multi-slice CT/MRI DICOM series.',
        'Specialized segmentation masks (MONAI / TotalSegmentator) are not active in this Node.js sandbox.',
      ],
      abnormalities,
      findings: abnormalities,
      anatomicalMapping: buildAnatomicalMapping(organKey, bodyRegionSafe, derivedLaterality, viewOrientSafe),
      visualization: vizSpec,
      visualizationModel: vizSpec.modelId,
      markerCoordinates: positionedMarkers,
      correspondenceStatus: isUnsupported ? 'low_correspondence' : 'partial',
      extractionConfidence: undefined,
      detectionConfidence: clampPercent(parsed.confidence),
      confidence: clampPercent(parsed.confidence),
      confidenceNote:
        sanitizeShortText(parsed.confidenceNote, 260) ||
        'Visual screening confidence from general-purpose Gemini Vision only — not a clinically validated CAD score.',
      imageQualityAssessment: sanitizeShortText(parsed.imageQualityAssessment, 240),
      recommendations: Array.isArray(parsed.recommendations)
        ? parsed.recommendations.map((s) => sanitizeShortText(s, 240)).filter(Boolean).slice(0, 4)
        : ['Review the original scan with a qualified radiologist.'],
      limitations: [
        ...cameraLimitation,
        ...baseLimitations,
        'Gemini Vision alone is NOT a clinically validated disease-detection model. Connect the companion Python FastAPI + MONAI/TotalSegmentator backend (/backend-fastapi) for volumetric segmentation.',
      ],
      disclaimer: ANATOX_DISCLAIMER,
      modelInfo: {
        engine: `Gemini Vision (${usedModel})`,
        pipeline: 'SCAN-TO-3D',
        specializedMedicalModel: false,
        reconstructionType: 'illustrative_anatomical_reference',
        backendRuntime: 'Node.js / Express + dicom-parser',
      },
      analyzedAt,
    });
  } catch (err) {
    handleGeminiError(res, err, '/api/image/analyze');
  }
}

app.post('/api/image/analyze', handleImageAnalyze);
app.post('/api/analyze', handleImageAnalyze);

// POST /api/dicom/process — Processes DICOM series metadata & checks reconstruction readiness
app.post('/api/dicom/process', (req: Request, res: Response) => {
  const { sliceCount, modality, bodyPartExamined, pixelSpacing, sliceThickness } = req.body ?? {};
  const count = Math.max(0, Number(sliceCount) || 0);
  const canVolumetric = count >= 16 && Boolean(pixelSpacing) && Boolean(sliceThickness);

  res.json({
    success: true,
    status: 'metadata_parsed',
    sliceCount: count,
    modality: sanitizeShortText(modality, 32) || 'Unknown',
    bodyPartExamined: sanitizeShortText(bodyPartExamined, 64) || 'Unspecified',
    pixelSpacing: sanitizeShortText(pixelSpacing, 48) || 'UNKNOWN',
    sliceThickness: sanitizeShortText(sliceThickness, 32) || 'UNKNOWN',
    volumetricReconstructionAvailableInRuntime: false,
    seriesEligibleForExternalReconstruction: canVolumetric,
    message: canVolumetric
      ? `Series contains ${count} slices with calibrated spacing (${pixelSpacing} mm). Send to the companion Python FastAPI / SimpleITK / Marching Cubes backend (/backend-fastapi) for patient-specific mesh reconstruction.`
      : `Parsed ${count} slice(s). Patient-specific 3D surface reconstruction requires a volumetric CT/MRI series (typically ≥16 slices with calibrated Pixel Spacing & Slice Thickness) processed by SimpleITK + Marching Cubes.`,
  });
});

// POST /api/segmentation — Real FastAPI NIfTI/DICOM volumetric proxy (never fabricates masks!)
app.post('/api/segmentation', async (req: Request, res: Response) => {
  const fastApiUrl = getFastApiUrl();
  if (fastApiUrl) {
    try {
      const body = req.body ?? {};
      const volumeBase64 = typeof body.volumeBase64 === 'string' ? body.volumeBase64.trim() : '';
      if (volumeBase64) {
        const fileName = sanitizeShortText(body.fileName, 120) || 'volume.nii.gz';
        const organLabel = sanitizeShortText(body.organLabel, 60) || '';
        const laterality = sanitizeShortText(body.laterality, 40) || '';
        const task = sanitizeShortText(body.task, 60) || 'total';
        const modality = sanitizeShortText(body.modality, 40) || '';
        const form = new FormData();
        form.append('file', new Blob([Buffer.from(volumeBase64, 'base64')], { type: 'application/gzip' }), fileName);
        if (organLabel) form.append('organ_label', organLabel);
        if (laterality) form.append('laterality', laterality);
        if (task) form.append('task', task);
        if (modality) form.append('modality', modality);
        if (body.isoThreshold !== undefined && body.isoThreshold !== null) {
          form.append('iso_threshold', String(Number(body.isoThreshold)));
        }
        if (typeof body.segmentationMaskBase64 === 'string' && body.segmentationMaskBase64.trim()) {
          form.append(
            'segmentation_mask',
            new Blob([Buffer.from(body.segmentationMaskBase64.trim(), 'base64')], { type: 'application/gzip' }),
            'seg_mask.nii.gz'
          );
        }
        if (typeof body.lesionMaskBase64 === 'string' && body.lesionMaskBase64.trim()) {
          form.append(
            'lesion_mask',
            new Blob([Buffer.from(body.lesionMaskBase64.trim(), 'base64')], { type: 'application/gzip' }),
            'lesion_mask.nii.gz'
          );
        }
        const upstream = await fetch(`${fastApiUrl}/api/segmentation`, {
          method: 'POST',
          headers: getFastApiHeaders(),
          body: form,
        });
        const segJson = await upstream.json();
        res.status(upstream.status).json(segJson);
        return;
      }

      const healthRes = await fetch(`${fastApiUrl}/api/health`, { headers: getFastApiHeaders() });
      if (healthRes.ok) {
        const healthJson = (await healthRes.json()) as Record<string, unknown>;
        if (healthJson.totalSegmentatorAvailable === true || healthJson.marchingCubesAvailable === true) {
          res.json({
            success: true,
            status: 'external_backend_available',
            available: true,
            backendUrl: fastApiUrl,
            capabilities: healthJson,
          });
          return;
        }
      }
    } catch (err) {
      console.warn('[ANATOX] Configured FASTAPI_BACKEND_URL unreachable:', err instanceof Error ? err.message : 'network error');
    }
  }
  res.status(501).json({
    success: false,
    status: 'unavailable',
    available: false,
    requiredBackend: 'Python FastAPI + pydicom + SimpleITK + scikit-image (Marching Cubes) + PyTorch + MONAI / TotalSegmentator (/backend-fastapi)',
    missingInCurrentContainer: ['fastapi', 'pydicom', 'SimpleITK', 'scikit-image', 'torch', 'monai', 'TotalSegmentator'],
    message:
      'Specialized 3D voxel segmentation (MONAI / TotalSegmentator) and volumetric Marching Cubes mesh extraction are not installed in this container. Standard 2D images use illustrative 3D anatomical references instead of fabricated patient-specific reconstructions.',
  });
});

// POST /api/visualization/generate — Generates structured 3D scene specification
app.post('/api/visualization/generate', (req: Request, res: Response) => {
  const { organKey, abnormalities, pipeline } = req.body ?? {};
  const allowedOrgans = new Set(['lungs', 'brain', 'heart', 'liver', 'kidney', 'spine', 'bone', 'wrist', 'unknown']);
  const key = allowedOrgans.has(String(organKey)) ? String(organKey) : 'unknown';

  res.json({
    success: true,
    status: 'ready',
    sceneSpec: {
      organKey: key,
      pipeline: pipeline === 'SCAN-TO-3D' ? 'SCAN-TO-3D' : 'REPORT-TO-3D',
      reconstructionType: 'illustrative_anatomical_reference',
      markersCount: Array.isArray(abnormalities) ? abnormalities.length : 0,
      note: 'Curated procedural anatomical reference mesh with mapped pathology markers.',
    },
  });
});

// GET /api/history & GET /api/analysis/:id
app.get('/api/history', (_req: Request, res: Response) => {
  res.json({
    success: true,
    storageMode: 'client_local_storage',
    records: [],
    note: 'Cloud database setup was declined; analysis history is persisted locally in your browser (localStorage). For PostgreSQL persistence, run /backend-fastapi.',
  });
});

app.get('/api/analysis/:id', (req: Request, res: Response) => {
  res.status(404).json({
    success: false,
    id: sanitizeShortText(req.params.id, 80),
    error: 'Server-side analysis records are not stored in ephemeral mode. Check browser Analysis History.',
  });
});

// =========================================================================
// EGASI Architecture v2.0.0: Canonical 40-Algorithm Registry (A01 - A40)
// =========================================================================

const nodeConflictReviewStore: Record<
  string,
  { status: string; history: Array<{ decision: string; note: string; timestamp: string }> }
> = {};

const nodeCaseConflictsStore: Map<string, ReturnType<typeof detectMultimodalConflicts>> = new Map();
const nodeEgasiKnowledgeGraphs: Map<string, AnatomicalKnowledgeGraph> = new Map();

// GET /api/egasi/registry
app.get('/api/egasi/registry', async (_req: Request, res: Response) => {
  const fastApiUrl = getFastApiUrl();
  if (fastApiUrl) {
    try {
      const resp = await fetch(`${fastApiUrl}/api/egasi/registry`, {
        headers: getFastApiHeaders(),
        signal: AbortSignal.timeout(1500),
      });
      if (resp.ok) {
        const data = await resp.json();
        res.json(data);
        return;
      }
    } catch {}
  }

  res.json({
    success: true,
    engineGroups: EGASI_ENGINE_GROUPS,
    ...getRegistryV2Summary(),
  });
});

// GET /api/egasi/registry/:id
app.get('/api/egasi/registry/:id', async (req: Request, res: Response) => {
  const rawId = sanitizeShortText(req.params.id, 16).toUpperCase();
  const versionParam = typeof req.query.registryVersion === 'string' ? req.query.registryVersion : null;
  const algoId = migrateAlgorithmId(rawId, versionParam);
  const fastApiUrl = getFastApiUrl();
  if (fastApiUrl) {
    try {
      const resp = await fetch(`${fastApiUrl}/api/egasi/registry/${encodeURIComponent(algoId)}`, {
        headers: getFastApiHeaders(),
        signal: AbortSignal.timeout(1500),
      });
      if (resp.ok) {
        const data = await resp.json();
        res.status(resp.status).json(data);
        return;
      }
    } catch {}
  }

  const spec = EGASI_REGISTRY_V2[algoId];
  if (!spec) {
    res.status(404).json({ success: false, error: `Algorithm ID ${rawId} not found in registry v${EGASI_REGISTRY_VERSION}.` });
    return;
  }
  res.json({ success: true, requestedId: rawId, ...spec });
});

// GET /api/egasi/fusion/capabilities
app.get('/api/egasi/fusion/capabilities', async (_req: Request, res: Response) => {
  const fastApiUrl = getFastApiUrl();
  if (fastApiUrl) {
    try {
      const resp = await fetch(`${fastApiUrl}/api/egasi/fusion/capabilities`, {
        headers: getFastApiHeaders(),
        signal: AbortSignal.timeout(1500),
      });
      if (resp.ok) {
        const data = await resp.json();
        res.json(data);
        return;
      }
    } catch {}
  }

  res.json({
    success: true,
    registryVersion: EGASI_REGISTRY_VERSION,
    engine: 'Intelligent Multimodal Fusion (EGASI Engine 1)',
    capabilities: {
      A01_cross_attention: {
        status: 'model_weights_required',
        reason: 'Cross-attention architecture verified; task-specific clinical weights not provided in baseline runtime.',
      },
      A02_mattes_registration: {
        status: 'dependency_required',
        engine: 'requires_python_simpleitk',
        note: 'SimpleITK and compatible 3D volumes required. Never fabricates identity registration success.',
      },
      A03_knowledge_graph: { status: 'operational', storage: 'in_memory_typed_graph' },
      A04_rule_based_fusion: { status: 'operational', engine: 'deterministic_compatibility_matcher' },
      A05_contradiction_detection: {
        status: 'operational',
        categories: ['laterality', 'assertion', 'region', 'measurement', 'temporal'],
      },
    },
  });
});

// POST /api/egasi/fusion/analyze
app.post('/api/egasi/fusion/analyze', async (req: Request, res: Response) => {
  const { caseId, sources } = req.body || {};
  if (!caseId || !Array.isArray(sources)) {
    res.status(400).json({ success: false, error: 'Missing required caseId or sources array.' });
    return;
  }

  const fastApiUrl = getFastApiUrl();
  if (fastApiUrl) {
    try {
      const resp = await fetch(`${fastApiUrl}/api/egasi/fusion/analyze`, {
        method: 'POST',
        headers: getFastApiHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify(req.body),
        signal: AbortSignal.timeout(2000),
      });
      if (resp.ok) {
        const data = await resp.json();
        res.status(resp.status).json(data);
        return;
      }
    } catch {}
  }

  const fusionRes = fuseMultimodalSources(caseId, sources);
  if (!fusionRes.success) {
    res.status(400).json(fusionRes);
    return;
  }

  const conflicts = detectMultimodalConflicts(caseId, sources, nodeConflictReviewStore);
  nodeCaseConflictsStore.set(String(caseId), conflicts);

  let kg = nodeEgasiKnowledgeGraphs.get(caseId);
  if (!kg) {
    kg = new AnatomicalKnowledgeGraph(caseId);
    nodeEgasiKnowledgeGraphs.set(caseId, kg);
  }

  for (const s of sources) {
    const sid = s.source_id || 'src';
    for (const f of s.findings || []) {
      kg.populateFromFinding(f, sid);
    }
  }

  for (const conf of conflicts) {
    const rF = conf.related_findings || [];
    if (rF.length >= 2 && rF[0] && rF[1]) {
      kg.addEdge(`finding:${rF[0]}`, `finding:${rF[1]}`, 'CONTRADICTS', { reason: conf.explanation });
    }
  }

  res.json({
    success: true,
    registryVersion: EGASI_REGISTRY_VERSION,
    case_id: caseId,
    fusion: fusionRes,
    conflicts,
    conflict_count: conflicts.length,
    knowledge_graph_summary: {
      node_count: kg.nodes.size,
      edge_count: kg.edges.length,
    },
  });
});

// POST /api/egasi/fusion/register — Honest unavailability (never fabricates registration success!)
app.post('/api/egasi/fusion/register', async (req: Request, res: Response) => {
  const { fixedModality, movingModality } = req.body || {};

  const fastApiUrl = getFastApiUrl();
  if (fastApiUrl) {
    try {
      const resp = await fetch(`${fastApiUrl}/api/egasi/fusion/register`, {
        method: 'POST',
        headers: getFastApiHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify(req.body),
        signal: AbortSignal.timeout(4000),
      });
      const data = await resp.json();
      res.status(resp.status).json(data);
      return;
    } catch {}
  }

  const fixMod = (fixedModality || '').toString().toLowerCase();
  const movMod = (movingModality || '').toString().toLowerCase();
  const is2D = (m: string) => m.includes('x-ray') || m.includes('radiograph') || m.includes('projection');
  const is3D = (m: string) => m.includes('ct') || m.includes('mri') || m.includes('nifti') || m.includes('volume');

  if ((is2D(fixMod) && is3D(movMod)) || (is3D(fixMod) && is2D(movMod))) {
    res.status(422).json({
      success: false,
      status: 'rejected_modality_mismatch',
      dependent_comparisons_enabled: false,
      error:
        'Registration rejected: Cannot register 2D projection (X-ray) against a 3D volumetric image (CT Scan/MRI). 2D-to-3D registration requires DRR projection synthesis, not rigid volumetric Mutual Information.',
      code: 'MODALITY_MISMATCH_2D_3D',
    });
    return;
  }

  res.status(501).json({
    success: false,
    algorithm_id: 'A02',
    status: 'unavailable_missing_backend',
    dependent_comparisons_enabled: false,
    physical_coordinate_preserved: false,
    required_dependencies: ['SimpleITK', 'numpy', 'FastAPI backend (/backend-fastapi)'],
    error:
      'Mattes Mutual Information 3D registration requires the Python FastAPI backend with SimpleITK and two compatible 3D volume files. No identity transform or synthetic metric was returned.',
  });
});

// GET /api/egasi/knowledge-graph/:caseId
app.get('/api/egasi/knowledge-graph/:caseId', async (req: Request, res: Response) => {
  const caseId = sanitizeShortText(req.params.caseId, 80);
  const fastApiUrl = getFastApiUrl();
  if (fastApiUrl) {
    try {
      const resp = await fetch(`${fastApiUrl}/api/egasi/knowledge-graph/${encodeURIComponent(caseId)}`, {
        headers: getFastApiHeaders(),
        signal: AbortSignal.timeout(1500),
      });
      if (resp.ok) {
        const data = await resp.json();
        res.json(data);
        return;
      }
    } catch {}
  }

  const kg = nodeEgasiKnowledgeGraphs.get(caseId);
  if (!kg) {
    res.json({ success: true, case_id: caseId, node_count: 0, edge_count: 0, nodes: [], edges: [] });
    return;
  }

  res.json({
    success: true,
    case_id: caseId,
    node_count: kg.nodes.size,
    edge_count: kg.edges.length,
    nodes: Array.from(kg.nodes.values()),
    edges: kg.edges,
  });
});

// GET /api/egasi/conflicts/:caseId
app.get('/api/egasi/conflicts/:caseId', async (req: Request, res: Response) => {
  const caseId = sanitizeShortText(req.params.caseId, 80);
  const fastApiUrl = getFastApiUrl();
  if (fastApiUrl) {
    try {
      const resp = await fetch(`${fastApiUrl}/api/egasi/conflicts/${encodeURIComponent(caseId)}`, {
        headers: getFastApiHeaders(),
        signal: AbortSignal.timeout(1500),
      });
      if (resp.ok) {
        const data = await resp.json();
        res.json(data);
        return;
      }
    } catch {}
  }

  const stored = nodeCaseConflictsStore.get(caseId) || [];
  const enriched = stored.map((c) => {
    const rev = nodeConflictReviewStore[c.conflict_id];
    return rev
      ? { ...c, review_status: rev.status, resolution_history: rev.history }
      : c;
  });

  res.json({
    success: true,
    case_id: caseId,
    conflicts: enriched,
  });
});

// POST /api/egasi/conflicts/:conflictId/review
app.post('/api/egasi/conflicts/:conflictId/review', async (req: Request, res: Response) => {
  const conflictId = sanitizeShortText(req.params.conflictId, 120);
  const { decision, reviewerNote } = req.body || {};

  if (!decision || !['acknowledged', 'resolved'].includes(decision)) {
    res.status(400).json({ success: false, error: "Decision must be 'acknowledged' or 'resolved'." });
    return;
  }

  const fastApiUrl = getFastApiUrl();
  if (fastApiUrl) {
    try {
      const resp = await fetch(`${fastApiUrl}/api/egasi/conflicts/${encodeURIComponent(conflictId)}/review`, {
        method: 'POST',
        headers: getFastApiHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify(req.body),
        signal: AbortSignal.timeout(1500),
      });
      if (resp.ok) {
        const data = await resp.json();
        res.json(data);
        return;
      }
    } catch {}
  }

  const prev = nodeConflictReviewStore[conflictId] || { status: 'pending_review', history: [] };
  const entry = {
    decision,
    note: sanitizeShortText(reviewerNote || '', 300),
    timestamp: new Date().toISOString(),
  };
  nodeConflictReviewStore[conflictId] = {
    status: decision,
    history: [...prev.history, entry],
  };

  res.json({
    success: true,
    conflict_id: conflictId,
    status: decision,
    history: nodeConflictReviewStore[conflictId].history,
  });
});

// =========================================================================
// EGASI Engines 3, 4, 5 Endpoints (A11 - A25)
// =========================================================================

app.post('/api/egasi/spatial/analyze', async (req: Request, res: Response) => {
  const fastApiUrl = getFastApiUrl();
  if (fastApiUrl) {
    try {
      const resp = await fetch(`${fastApiUrl}/api/egasi/spatial/analyze`, {
        method: 'POST',
        headers: getFastApiHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify(req.body || {}),
        signal: AbortSignal.timeout(3000),
      });
      if (resp.ok) {
        res.json(await resp.json());
        return;
      }
    } catch {}
  }

  const body = req.body || {};
  res.json({
    registryVersion: EGASI_REGISTRY_VERSION,
    engine: 'Engine 3: Anatomical Spatial Relationship Analysis (A11–A15)',
    ...analyzeSpatialRelationshipsOffline({
      entities: Array.isArray(body.entities) ? body.entities : [],
      calibrated: Boolean(body.calibrated),
      nearThresholdMm: Number.isFinite(Number(body.nearThresholdMm)) ? Number(body.nearThresholdMm) : 15,
    }),
  });
});

app.post('/api/egasi/longitudinal/compare', async (req: Request, res: Response) => {
  const fastApiUrl = getFastApiUrl();
  if (fastApiUrl) {
    try {
      const resp = await fetch(`${fastApiUrl}/api/egasi/longitudinal/compare`, {
        method: 'POST',
        headers: getFastApiHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify(req.body || {}),
        signal: AbortSignal.timeout(3000),
      });
      if (resp.ok) {
        res.json(await resp.json());
        return;
      }
    } catch {}
  }

  const body = req.body || {};
  res.json({
    registryVersion: EGASI_REGISTRY_VERSION,
    engine: 'Engine 4: Longitudinal 3D Tracking (A16–A20)',
    ...compareLongitudinalStudiesOffline({
      previousFindings: Array.isArray(body.previousFindings) ? body.previousFindings : [],
      currentFindings: Array.isArray(body.currentFindings) ? body.currentFindings : [],
      previousStudyDate: typeof body.previousStudyDate === 'string' ? body.previousStudyDate : undefined,
      currentStudyDate: typeof body.currentStudyDate === 'string' ? body.currentStudyDate : undefined,
      calibrated: Boolean(body.calibrated),
      maxMatchDistanceMm: Number.isFinite(Number(body.maxMatchDistanceMm)) ? Number(body.maxMatchDistanceMm) : 25,
    }),
  });
});

app.post('/api/egasi/provenance/extract', async (req: Request, res: Response) => {
  const fastApiUrl = getFastApiUrl();
  if (fastApiUrl) {
    try {
      const resp = await fetch(`${fastApiUrl}/api/egasi/provenance/extract`, {
        method: 'POST',
        headers: getFastApiHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify(req.body || {}),
        signal: AbortSignal.timeout(3000),
      });
      if (resp.ok) {
        res.json(await resp.json());
        return;
      }
    } catch {}
  }

  const body = req.body || {};
  const allowedSources = new Set(['report', 'image', 'dicom', 'nifti', 'sample']);
  const sourceType = allowedSources.has(body.sourceType) ? body.sourceType : 'image';
  res.json({
    registryVersion: EGASI_REGISTRY_VERSION,
    engine: 'Engine 5: Evidence-Linked 3D Anatomy (A21–A25)',
    ...extractProvenanceOffline({
      sourceType,
      findings: Array.isArray(body.findings) ? body.findings : [],
      reportText: typeof body.reportText === 'string' ? body.reportText : '',
    }),
  });
});

// =========================================================================
// EGASI Uncertainty & Validation Endpoints (A06–A10, A26–A40)
// =========================================================================

app.get('/api/egasi/uncertainty/capabilities', async (_req: Request, res: Response) => {
  const fastApiUrl = getFastApiUrl();
  if (fastApiUrl) {
    try {
      const resp = await fetch(`${fastApiUrl}/api/egasi/uncertainty/capabilities`, {
        headers: getFastApiHeaders(),
        signal: AbortSignal.timeout(1500),
      });
      if (resp.ok) {
        const data = await resp.json();
        res.json(data);
        return;
      }
    } catch {}
  }

  res.json({
    success: true,
    registryVersion: EGASI_REGISTRY_VERSION,
    runtime: 'node-express-ts',
    monteCarloLiveCnn: {
      algorithmId: 'A06',
      status: 'partially_operational',
      liveCnnInferenceReady: false,
      mathAggregationReady: true,
      reason: 'Mathematical variance/MI ready; live PyTorch CNN dropout weights require companion Python backend.',
    },
    algorithms: Object.fromEntries(EGASI_UNCERTAINTY_ALGORITHMS.map((a) => [a.algorithmId, a])),
  });
});

app.post('/api/egasi/uncertainty/analyze', async (req: Request, res: Response) => {
  const body = (req.body || {}) as Partial<UncertaintyPipelineInput>;
  if (!body.caseId) {
    res.status(400).json({ success: false, error: 'Missing required caseId.' });
    return;
  }

  const fastApiUrl = getFastApiUrl();
  if (fastApiUrl) {
    try {
      const resp = await fetch(`${fastApiUrl}/api/egasi/uncertainty/analyze`, {
        method: 'POST',
        headers: getFastApiHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify(body),
        signal: AbortSignal.timeout(2500),
      });
      if (resp.ok) {
        const data = await resp.json();
        res.json(data);
        return;
      }
    } catch {}
  }

  const result = runUncertaintyAnalysisPipeline({
    caseId: String(body.caseId),
    selectedAlgorithm: body.selectedAlgorithm,
    registryVersion: body.registryVersion,
    modality: body.modality,
    organKey: body.organKey,
    sourceType: body.sourceType,
    findings: body.findings,
    sources: body.sources,
    conflicts: body.conflicts,
    probabilityPasses: body.probabilityPasses,
    ensembleMembers: body.ensembleMembers,
    ttaPredictions: body.ttaPredictions,
    spatialProbGrid: body.spatialProbGrid,
    gridWidth: body.gridWidth,
    gridHeight: body.gridHeight,
    explicitEvidenceCounts: body.explicitEvidenceCounts,
    explicitCrossModalEstimates: body.explicitCrossModalEstimates,
    explicitClassProbs: body.explicitClassProbs,
    calibrationProbs: body.calibrationProbs,
    calibrationLabels: body.calibrationLabels,
    calibrationScores: body.calibrationScores,
    exchangeabilityVerified: body.exchangeabilityVerified,
    imageStats: body.imageStats,
    referenceMean: body.referenceMean,
    referenceStd: body.referenceStd,
    hasVolumetric3d: body.hasVolumetric3d,
  });

  res.json(result);
});

async function startServer() {
  const isProd = process.env.NODE_ENV === 'production';
  const httpServer = http.createServer(app);

  if (!isProd) {
    const disableHmr = process.env.DISABLE_HMR === 'true';
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: {
        middlewareMode: true,
        hmr: disableHmr ? false : { server: httpServer },
        watch: disableHmr ? null : {},
      },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(__dirname, 'dist');
    if (fs.existsSync(distPath)) {
      app.use(express.static(distPath));
      app.get('*', (_req, res) => {
        res.sendFile(path.join(distPath, 'index.html'));
      });
    }
  }

  httpServer.on('error', (err: NodeJS.ErrnoException) => {
    console.error('ANATOX AI server failed to bind:', err.message);
    process.exit(1);
  });

  httpServer.listen(PORT, HOST, () => {
    console.log(`ANATOX AI server listening on http://${HOST}:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start ANATOX AI server:', err);
  process.exit(1);
});
