import React from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Download,
  Info,
  Quote,
  ShieldAlert,
  Stethoscope,
  XCircle,
} from 'lucide-react';
import type { EvidenceStatus, MedicalAnalysisResult, RejectedInputResult } from '../types/medical';

interface InsightsPanelProps {
  result: MedicalAnalysisResult | null;
  rejected: RejectedInputResult | null;
  errorMessage: string | null;
  isLoading: boolean;
  expanded?: boolean;
  onOpenFullInsights?: () => void;
}

function evidenceStatusStyle(status: EvidenceStatus): string {
  if (status === 'CONFIRMED IN SOURCE') return 'text-emerald-300';
  if (status === 'ESTIMATED') return 'text-amber-300';
  return 'text-slate-400';
}

function downloadReport(result: MedicalAnalysisResult) {
  const lines = [
    'ANATOX AI — EVIDENCE-LINKED IMAGING & REPORT SUMMARY',
    '====================================================',
    `Pipeline: ${result.pipeline}`,
    `Input Type: ${result.inputType}`,
    `Analyzed At: ${new Date(result.analyzedAt).toLocaleString()}`,
    `Modality: ${result.modality}`,
    `Detected Organ: ${result.organLabel}`,
    `Body Region: ${result.bodyRegion}`,
    `Laterality: ${result.laterality || 'Unspecified'}`,
    `Overall Status: ${result.overallStatus}`,
    `Impression / Condition: ${result.suspectedCondition}`,
    `Report Extraction Confidence: ${result.extractionConfidence !== undefined ? `${result.extractionConfidence}%` : 'N/A'}`,
    `Disease Detection Confidence: ${result.detectionConfidence !== null && result.detectionConfidence !== undefined ? `${result.detectionConfidence}%` : 'N/A (Report Extraction Only)'}`,
    '',
    'FINDINGS SUMMARY',
    '----------------',
    result.findingsSummary,
    '',
    'POSITIVE / DOCUMENTED FINDINGS',
    '------------------------------',
    ...(result.abnormalities.length === 0
      ? ['- None documented or localized.']
      : result.abnormalities.map(
          (a) =>
            `- [${a.evidenceStatus}] ${a.name} | Location: ${a.locationDescription} | Size: ${a.estimatedSize} | Depth: ${a.depth || 'UNKNOWN'} | Volume: ${a.volume || 'UNKNOWN'}\n  Evidence: "${a.evidenceQuote || a.visualCue}" (${a.pageRef || 'Source'})\n  Context: ${a.explanation}`
        )),
    '',
    'NEGATIVE / NORMAL FINDINGS (PRESERVED)',
    '--------------------------------------',
    ...(result.negativeFindings.length > 0
      ? result.negativeFindings.map((n) => `- ${n}`)
      : ['- None explicitly listed.']),
    '',
    'MISSING INFORMATION',
    '-------------------',
    ...result.missingInformation.map((m) => `- ${m}`),
    '',
    'RECOMMENDATIONS',
    '---------------',
    ...result.recommendations.map((r) => `- ${r}`),
    '',
    'LIMITATIONS',
    '-----------',
    ...result.limitations.map((l) => `- ${l}`),
    '',
    'DISCLAIMER',
    '----------',
    result.disclaimer,
  ];
  const blob = new Blob([lines.join('\n')], { type: 'text/plain;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `anatox-report-${result.organKey}-${new Date().toISOString().slice(0, 10)}.txt`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

export const InsightsPanel: React.FC<InsightsPanelProps> = ({
  result,
  rejected,
  errorMessage,
  isLoading,
  expanded = false,
  onOpenFullInsights,
}) => {
  if (isLoading) {
    return (
      <div className="flex flex-col gap-3 py-6">
        <div className="h-4 w-32 rounded bg-slate-800 animate-pulse" />
        <div className="h-16 w-full rounded-lg bg-slate-800/70 animate-pulse" />
        <div className="h-12 w-full rounded-lg bg-slate-800/60 animate-pulse" />
        <div className="h-24 w-full rounded-lg bg-slate-800/50 animate-pulse" />
        <p className="pt-2 text-xs text-slate-400">
          Validating input, extracting structured clinical evidence, and preparing 3D mapping…
        </p>
      </div>
    );
  }

  if (errorMessage) {
    return (
      <div className="rounded-xl border border-amber-500/40 bg-amber-950/25 p-4">
        <div className="flex items-start gap-2.5">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
          <div>
            <h4 className="text-sm font-semibold text-amber-200">Processing Error</h4>
            <p className="mt-1 text-xs leading-relaxed text-slate-200">{errorMessage}</p>
          </div>
        </div>
      </div>
    );
  }

  if (rejected) {
    const isWarning = rejected.isAmbiguousMedical === true;
    return (
      <div className="flex flex-col gap-3">
        <div
          className={`rounded-xl border p-4 ${
            isWarning
              ? 'border-amber-500/45 bg-amber-950/25'
              : 'border-rose-500/45 bg-rose-950/30'
          }`}
        >
          <div className="flex items-start gap-2.5">
            {isWarning ? (
              <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-amber-400" />
            ) : (
              <XCircle className="mt-0.5 h-5 w-5 shrink-0 text-rose-400" />
            )}
            <div>
              <h4
                className={`whitespace-pre-line text-xs font-semibold leading-relaxed ${
                  isWarning ? 'text-amber-100' : 'text-rose-100'
                }`}
              >
                {rejected.rejectionMessage}
              </h4>
              <p className="mt-2 text-xs leading-relaxed text-slate-200/90">{rejected.reason}</p>
            </div>
          </div>
        </div>
        <dl className="divide-y divide-slate-800/80 rounded-xl border border-slate-800/80 bg-slate-950/40 px-3.5 text-xs">
          <div className="flex justify-between gap-3 py-2.5">
            <dt className="text-slate-400">Detected Subject</dt>
            <dd className="text-right font-medium text-slate-200">{rejected.detectedSubject}</dd>
          </div>
          <div className="flex justify-between gap-3 py-2.5">
            <dt className="text-slate-400">Validation Confidence</dt>
            <dd className="font-mono text-slate-200 tabular-nums">{rejected.confidence}%</dd>
          </div>
          <div className="flex justify-between gap-3 py-2.5">
            <dt className="text-slate-400">3D Output</dt>
            <dd className={isWarning ? 'text-amber-300' : 'text-rose-300'}>Blocked</dd>
          </div>
        </dl>
      </div>
    );
  }

  if (!result) {
    return (
      <div className="flex flex-col items-center justify-center rounded-xl border border-slate-800/70 bg-slate-950/30 px-5 py-10 text-center">
        <Stethoscope className="h-7 w-7 text-cyan-400/70" />
        <h4 className="mt-3 text-sm font-medium text-slate-200">
          Ready for Report-to-3D or Scan-to-3D
        </h4>
        <p className="mt-1.5 max-w-xs text-xs leading-relaxed text-slate-400">
          Upload a PDF medical report, try the Ultrasound KUB demo case, capture a scan with your camera, or upload JPG/PNG/DICOM files to inspect traceable insights here.
        </p>
      </div>
    );
  }

  const statusTone =
    result.overallStatus === 'documented_finding'
      ? { icon: CheckCircle2, label: 'Documented Source Finding', className: 'text-emerald-300' }
      : result.overallStatus === 'possible_finding'
      ? { icon: AlertTriangle, label: 'Possible Visual Finding', className: 'text-amber-300' }
      : result.overallStatus === 'unremarkable'
      ? { icon: CheckCircle2, label: 'Unremarkable / No Positive Finding', className: 'text-cyan-300' }
      : { icon: Info, label: 'Inconclusive', className: 'text-sky-300' };
  const StatusIcon = statusTone.icon;

  return (
    <div className="flex flex-col gap-4">
      {/* Primary Finding Header */}
      <div className="border-b border-slate-800/80 pb-3.5">
        <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
          <span className={`inline-flex items-center gap-1.5 font-medium ${statusTone.className}`}>
            <StatusIcon className="h-3.5 w-3.5 shrink-0" />
            {statusTone.label}
          </span>
          <span className="font-mono text-slate-400">{result.pipeline}</span>
        </div>
        <h3 className="mt-1.5 text-base font-semibold leading-snug text-slate-100">
          {result.suspectedCondition}
        </h3>
        <div className="mt-1 flex flex-wrap items-center gap-x-2 text-[11px] text-slate-400">
          <span>{result.inputType}</span>
          <span aria-hidden="true">·</span>
          <span>{result.modality}</span>
          <span aria-hidden="true">·</span>
          <span>{result.organLabel}</span>
        </div>
      </div>

      {/* Separated Confidence Scores (Report Extraction vs. Disease Detection!) */}
      <dl className={`grid gap-3 ${expanded ? 'sm:grid-cols-2 lg:grid-cols-4' : 'grid-cols-2'}`}>
        <div>
          <dt className="text-[11px] text-slate-500">Extraction Confidence</dt>
          <dd className="mt-0.5 font-mono text-xs font-medium text-cyan-200 tabular-nums">
            {result.extractionConfidence !== undefined ? `${result.extractionConfidence}% (NLP/OCR)` : 'N/A'}
          </dd>
        </div>
        <div>
          <dt className="text-[11px] text-slate-500">Detection Confidence</dt>
          <dd className="mt-0.5 font-mono text-xs font-medium text-slate-300 tabular-nums">
            {result.detectionConfidence !== null && result.detectionConfidence !== undefined
              ? `${result.detectionConfidence}% (Screening)`
              : 'UNKNOWN / N/A'}
          </dd>
        </div>
        <div>
          <dt className="text-[11px] text-slate-500">Body Region</dt>
          <dd className="mt-0.5 text-xs font-medium text-slate-200">{result.bodyRegion}</dd>
        </div>
        <div>
          <dt className="text-[11px] text-slate-500">Laterality</dt>
          <dd className="mt-0.5 text-xs font-medium text-slate-200">
            {result.laterality || result.abnormalities[0]?.laterality || 'Unspecified'}
          </dd>
        </div>
      </dl>

      {/* Findings Summary */}
      <div>
        <h4 className="text-xs font-semibold text-slate-300">Analysis Explanation</h4>
        <p className="mt-1 text-xs leading-relaxed text-slate-300">{result.findingsSummary}</p>
        <p className="mt-1 text-[11px] text-slate-500">{result.confidenceNote}</p>
      </div>

      {/* Structured Findings with Evidence Status & Quoted Source Evidence */}
      <div>
        <h4 className="text-xs font-semibold text-slate-300">
          Mapped Findings ({result.abnormalities.length})
        </h4>
        {result.abnormalities.length === 0 ? (
          <p className="mt-1.5 rounded-lg border border-slate-800/80 bg-slate-950/40 px-3 py-2.5 text-xs text-slate-400">
            No positive finding documented or localized. Negative findings are preserved below and no pathology markers were placed on the 3D organ.
          </p>
        ) : (
          <div className="mt-2 flex flex-col gap-2.5">
            {result.abnormalities.map((ab) => (
              <div
                key={ab.id}
                className="rounded-xl border border-slate-700/80 bg-slate-950/55 p-3 space-y-1.5"
              >
                <div className="flex items-start justify-between gap-2">
                  <p className="text-xs font-semibold text-slate-100">{ab.name}</p>
                  <span className={`font-mono text-[10px] font-medium whitespace-nowrap ${evidenceStatusStyle(ab.evidenceStatus)}`}>
                    {ab.evidenceStatus}
                  </span>
                </div>
                <p className="text-[11px] text-slate-300">
                  <strong className="text-slate-200">Location:</strong> {ab.locationDescription}
                </p>
                <div className="flex flex-wrap gap-x-3 gap-y-0.5 font-mono text-[10px] text-slate-400 tabular-nums">
                  <span>Size: {ab.estimatedSize}</span>
                  <span>Depth: {ab.depth || 'UNKNOWN'}</span>
                  <span>Volume: {ab.volume || 'UNKNOWN'}</span>
                </div>
                {ab.evidenceQuote && (
                  <blockquote className="mt-1 flex items-start gap-1.5 rounded-lg bg-slate-900/70 p-2 text-[11px] italic text-cyan-200/90">
                    <Quote className="mt-0.5 h-3 w-3 shrink-0 text-cyan-400/70" />
                    <span>
                      {ab.evidenceQuote}
                      {ab.pageRef ? <span className="not-italic text-slate-500"> ({ab.pageRef})</span> : null}
                    </span>
                  </blockquote>
                )}
                <p className="text-[11px] leading-relaxed text-slate-400">{ab.explanation}</p>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Explicitly Preserved Negative / Normal Findings */}
      {result.negativeFindings && result.negativeFindings.length > 0 && (
        <div>
          <h4 className="text-xs font-semibold text-emerald-300/90">
            Negative &amp; Normal Findings (Preserved)
          </h4>
          <ul className="mt-1.5 space-y-1 text-xs text-slate-300">
            {result.negativeFindings.map((neg, i) => (
              <li key={i} className="flex items-start gap-2">
                <span className="mt-1.5 h-1 w-1 rounded-full bg-emerald-400 shrink-0" />
                <span>{neg}</span>
              </li>
            ))}
          </ul>
        </div>
      )}

      {/* Missing / Unknown Spatial Data */}
      {result.missingInformation && result.missingInformation.length > 0 && (
        <div>
          <h4 className="text-xs font-semibold text-slate-400">
            Missing / UNKNOWN Information
          </h4>
          <ul className="mt-1 space-y-1 text-[11px] text-slate-400">
            {result.missingInformation.map((m, i) => (
              <li key={i} className="flex items-start gap-2">
                <span className="mt-1.5 h-1 w-1 rounded-full bg-slate-500 shrink-0" />
                <span>{m}</span>
              </li>
            ))}
          </ul>
        </div>
      )}

      {/* Recommendations & Limitations */}
      {expanded && (
        <div className="grid gap-4 md:grid-cols-2 border-t border-slate-800/80 pt-4">
          <div>
            <h4 className="text-xs font-semibold text-slate-300">Recommendations</h4>
            <ul className="mt-1.5 space-y-1.5 text-xs text-slate-300">
              {result.recommendations.map((rec, i) => (
                <li key={i} className="flex items-start gap-2">
                  <span className="mt-1.5 h-1 w-1 rounded-full bg-cyan-400 shrink-0" />
                  <span>{rec}</span>
                </li>
              ))}
            </ul>
          </div>
          <div>
            <h4 className="text-xs font-semibold text-slate-300">Medical &amp; Model Limitations</h4>
            <ul className="mt-1.5 space-y-1.5 text-xs text-slate-400">
              {result.limitations.map((lim, i) => (
                <li key={i} className="flex items-start gap-2">
                  <span className="mt-1.5 h-1 w-1 rounded-full bg-slate-500 shrink-0" />
                  <span>{lim}</span>
                </li>
              ))}
            </ul>
          </div>
        </div>
      )}

      {/* Actions */}
      <div className="flex flex-wrap items-center gap-2 pt-1">
        <button
          type="button"
          onClick={() => downloadReport(result)}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900/70 px-3 py-2 text-xs font-medium text-slate-200 hover:border-cyan-500/50 hover:text-cyan-200 transition-colors"
        >
          <Download className="h-3.5 w-3.5" />
          Export Report
        </button>
        {!expanded && onOpenFullInsights && (
          <button
            type="button"
            onClick={onOpenFullInsights}
            className="inline-flex items-center gap-1.5 rounded-lg border border-cyan-500/35 bg-cyan-500/10 px-3 py-2 text-xs font-medium text-cyan-200 hover:bg-cyan-500/20 transition-colors"
          >
            Full Details
          </button>
        )}
      </div>

      {/* Mandatory Medical Disclaimer */}
      <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3 text-[11px] leading-relaxed text-slate-400">
        <div className="flex items-start gap-2">
          <ShieldAlert className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-400" />
          <span>{result.disclaimer}</span>
        </div>
      </div>
    </div>
  );
};
