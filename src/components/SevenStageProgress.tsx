import React from 'react';
import { Check, Loader2, AlertTriangle } from 'lucide-react';
import type { SevenStageStep } from '../types/medical';

export const SEVEN_STAGES: Array<{ key: SevenStageStep; label: string }> = [
  { key: 'uploading', label: '1. Uploading' },
  { key: 'validating', label: '2. Validating' },
  { key: 'analyzing', label: '3. Analyzing' },
  { key: 'extracting', label: '4. Extracting findings' },
  { key: 'mapping', label: '5. Mapping anatomy' },
  { key: 'generating3d', label: '6. Generating 3D' },
  { key: 'rendering', label: '7. Rendering results' },
];

interface SevenStageProgressProps {
  currentStep: SevenStageStep | null;
  failed?: boolean;
  errorMessage?: string | null;
}

export const SevenStageProgress: React.FC<SevenStageProgressProps> = ({
  currentStep,
  failed = false,
  errorMessage,
}) => {
  if (!currentStep) return null;
  const activeIdx = SEVEN_STAGES.findIndex((s) => s.key === currentStep);

  return (
    <div
      className="med-panel rounded-xl px-4 py-3.5"
      role="status"
      aria-live="polite"
      aria-label="Analysis pipeline stages"
    >
      <div className="mb-2.5 flex items-center justify-between gap-2 text-xs">
        <span className="font-semibold text-cyan-300">
          {failed ? 'Analysis Stopped' : `Stage ${activeIdx + 1} of 7 · ${SEVEN_STAGES[activeIdx]?.label.replace(/^\d+\.\s*/, '')}`}
        </span>
        {!failed && (
          <span className="inline-flex items-center gap-1.5 text-[11px] text-slate-400">
            <Loader2 className="h-3.5 w-3.5 animate-spin text-cyan-400" />
            Processing…
          </span>
        )}
      </div>

      <div className="grid grid-cols-2 gap-1.5 sm:grid-cols-4 lg:grid-cols-7">
        {SEVEN_STAGES.map((stage, idx) => {
          const isDone = !failed && idx < activeIdx;
          const isCurrent = idx === activeIdx;
          return (
            <div
              key={stage.key}
              className={`flex items-center gap-1.5 rounded-lg border px-2 py-1.5 text-[11px] font-medium transition-colors ${
                failed && isCurrent
                  ? 'border-rose-500/60 bg-rose-950/40 text-rose-200'
                  : isDone
                  ? 'border-emerald-500/40 bg-emerald-950/25 text-emerald-200'
                  : isCurrent
                  ? 'border-cyan-400/60 bg-cyan-950/35 text-cyan-100'
                  : 'border-slate-800/80 bg-slate-950/40 text-slate-500'
              }`}
            >
              {failed && isCurrent ? (
                <AlertTriangle className="h-3 w-3 shrink-0 text-rose-400" />
              ) : isDone ? (
                <Check className="h-3 w-3 shrink-0 text-emerald-400" />
              ) : isCurrent ? (
                <Loader2 className="h-3 w-3 shrink-0 animate-spin text-cyan-300" />
              ) : (
                <span className="h-1.5 w-1.5 shrink-0 rounded-full bg-slate-600" />
              )}
              <span className="truncate">{stage.label}</span>
            </div>
          );
        })}
      </div>

      {failed && errorMessage && (
        <p className="mt-2.5 text-xs text-rose-300">{errorMessage}</p>
      )}
    </div>
  );
};
