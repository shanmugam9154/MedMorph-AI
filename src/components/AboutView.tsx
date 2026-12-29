import React from 'react';
import {
  ShieldAlert,
  Layers,
  Cpu,
  Database,
  FileCode2,
  Box,
  FileSearch,
  Server,
} from 'lucide-react';
import type { BackendHealthStatus } from '../types/medical';
import { HERO_BACKDROP_PATH } from '../utils/samples';

interface AboutViewProps {
  health: BackendHealthStatus | null;
}

export const AboutView: React.FC<AboutViewProps> = ({ health }) => {
  const architectureRows = [
    {
      icon: FileSearch,
      title: 'Pipeline A · Report-to-3D (Primary Prototype)',
      detail:
        'Accepts PDF medical reports, scanned report photos (JPG/PNG), or pasted clinical text. Extracts structured findings with negation preservation, laterality awareness, verbatim source evidence quotes, UNKNOWN markers for missing depth/volume, and separates OCR/NLP extraction confidence from disease detection confidence.',
    },
    {
      icon: Layers,
      title: 'Pipeline B · Scan-to-3D (Interactive Imaging)',
      detail:
        'Supports JPG, PNG, live camera capture, and single or multi-slice Part 10 DICOM (.dcm) files parsed client-side via dicom-parser. Checks series geometry (slice count, pixel spacing, slice thickness) to report reconstruction readiness without fabricating patient-specific meshes.',
    },
    {
      icon: Cpu,
      title: 'Server-Side AI Validation & Extraction',
      detail: health?.geminiConfigured
        ? 'Active Node.js / Express backend calling Google Gemini (gemini-3.5-flash-lite primary with gemini-helium fallback) via the server-side Interactions API with strict JSON schema validation. Non-medical photos, selfies, and unrelated documents are rejected with INVALID INPUT before any 3D finding is generated.'
        : 'Server-side Gemini integration is configured in code; add GEMINI_API_KEY in Secrets to enable live report extraction and medical image validation.',
    },
    {
      icon: Server,
      title: 'Companion Python FastAPI Service (/backend-fastapi/)',
      detail: health?.pythonFastApiAttached
        ? 'An external Python FastAPI backend URL is attached via FASTAPI_BACKEND_URL for advanced DICOM volume processing and segmentation workflows.'
        : 'A ready-to-run companion Python FastAPI project is included under /backend-fastapi/ with pydicom, SimpleITK, marching cubes mesh helpers, PyMuPDF/Tesseract OCR, SQLAlchemy PostgreSQL models, and optional MONAI/TotalSegmentator hooks. It is not executed directly inside this Node.js web sandbox.',
    },
    {
      icon: FileCode2,
      title: 'Privacy & Ephemeral Handling',
      detail:
        'DICOM parser strips patient-identifying header tags in the browser before transmission. Uploads are processed ephemerally in memory with no public file URLs exposed, and GEMINI_API_KEY stays strictly on the server.',
    },
    {
      icon: Database,
      title: 'Local Analysis History',
      detail:
        'Browser localStorage persists up to 24 validated reports and scan entries with side-by-side historical comparison and JSON export. Cloud database storage is disabled per your workspace preference.',
    },
    {
      icon: Box,
      title: 'Illustrative 3D Reference vs. Patient-Specific Mesh',
      detail:
        'Interactive Three.js organs (lungs, brain, heart, liver, kidneys, spine, bone) use procedural geometries, PBR lighting, clipping-plane cross-sections, and pathology-specific markers (e.g., renal calculus crystal, pulmonary opacity cloud). These represent illustrative anatomical mappings—true patient-specific 3D reconstruction requires volumetric CT/MRI DICOM series processed through clinical segmentation and marching cubes.',
    },
  ];

  return (
    <div className="mx-auto max-w-5xl space-y-8">
      <div className="relative overflow-hidden rounded-2xl border border-slate-800 bg-[#070d1a]">
        <img
          src={HERO_BACKDROP_PATH}
          alt="ANATOX AI anatomical visualization concept"
          className="h-56 w-full object-cover opacity-55"
        />
        <div className="absolute inset-0 bg-gradient-to-t from-[#060a13] via-[#060a13]/75 to-transparent" />
        <div className="absolute bottom-0 left-0 right-0 p-6 sm:p-8">
          <h1 className="text-2xl sm:text-3xl font-semibold tracking-tight text-slate-100">
            About ANATOX AI
          </h1>
          <p className="mt-2 max-w-2xl text-sm leading-relaxed text-slate-300">
            An evidence-linked medical report and imaging workstation that turns 2D clinical reports and medical scans into interactive 3D anatomical visualizations with transparent confidence reporting.
          </p>
        </div>
      </div>

      <div className="med-panel rounded-2xl p-6">
        <h2 className="text-lg font-semibold text-slate-100">System Architecture</h2>
        <p className="mt-1 text-xs text-slate-400">
          Transparent overview of active Node.js/React capabilities alongside the companion Python FastAPI volumetric pipeline.
        </p>

        <div className="mt-5 divide-y divide-slate-800/80">
          {architectureRows.map((row) => {
            const Icon = row.icon;
            return (
              <div key={row.title} className="flex items-start gap-4 py-4">
                <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-slate-700/80 bg-slate-900/70 text-cyan-300">
                  <Icon className="h-4 w-4" />
                </div>
                <div>
                  <h3 className="text-sm font-semibold text-slate-100">{row.title}</h3>
                  <p className="mt-1 text-xs leading-relaxed text-slate-400">{row.detail}</p>
                </div>
              </div>
            );
          })}
        </div>
      </div>

      <div className="rounded-2xl border border-amber-500/35 bg-amber-950/20 p-6">
        <div className="flex items-start gap-3">
          <ShieldAlert className="mt-0.5 h-5 w-5 shrink-0 text-amber-400" />
          <div className="space-y-2">
            <h2 className="text-base font-semibold text-amber-100">
              Clinical Capabilities &amp; Medical Disclaimer
            </h2>
            <p className="text-xs leading-relaxed text-slate-200/90">
              Specialized FDA-cleared radiology segmentation models (such as clinical MONAI / TotalSegmentator deployments) are <strong>not actively running</strong> in this web sandbox. ANATOX AI uses a general-purpose vision/language model (Google Gemini) for educational extraction, input validation, and illustrative visualization mapping.
            </p>
            <p className="text-xs leading-relaxed text-slate-300">
              Do not rely on ANATOX AI to diagnose, rule out, monitor, or treat any medical condition. Always consult a qualified radiologist or licensed healthcare professional to interpret diagnostic reports and medical imaging.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
};
