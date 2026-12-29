import React from 'react';
import {
  Upload,
  ShieldCheck,
  ScanSearch,
  FileSearch,
  Box,
  Eye,
  ArrowRight,
  AlertTriangle,
} from 'lucide-react';
import type { PipelineKind, PipelineStage } from '../types/medical';

interface WorkflowStripProps {
  stage: PipelineStage;
  pipeline?: PipelineKind;
}

const REPORT_STEPS = [
  { key: 'upload', label: 'Upload Report', Icon: Upload },
  { key: 'validate', label: 'Validate Input', Icon: ShieldCheck },
  { key: 'extract', label: 'OCR / Clinical NLP', Icon: FileSearch },
  { key: 'generate', label: 'Anatomical Mapping', Icon: Box },
  { key: 'view', label: '3D Model', Icon: Eye },
] as const;

const SCAN_STEPS = [
  { key: 'upload', label: 'Upload Scan', Icon: Upload },
  { key: 'validate', label: 'Validate Scan', Icon: ShieldCheck },
  { key: 'analyze', label: 'AI Analysis', Icon: ScanSearch },
  { key: 'generate', label: 'Generate 3D Model', Icon: Box },
  { key: 'view', label: 'Interactive View', Icon: Eye },
] as const;

function getStepIndex(stage: PipelineStage): { active: number; failed?: number } {
  switch (stage) {
    case 'idle':
      return { active: -1 };
    case 'uploaded':
      return { active: 0 };
    case 'validating':
      return { active: 1 };
    case 'invalid':
      return { active: 1, failed: 1 };
    case 'extracting':
    case 'analyzing':
      return { active: 2 };
    case 'generating3d':
      return { active: 3 };
    case 'complete':
      return { active: 5 };
    case 'error':
      return { active: 2, failed: 2 };
    default:
      return { active: -1 };
  }
}

export const WorkflowStrip: React.FC<WorkflowStripProps> = ({
  stage,
  pipeline = 'REPORT-TO-3D',
}) => {
  const { active, failed } = getStepIndex(stage);
  const steps = pipeline === 'REPORT-TO-3D' ? REPORT_STEPS : SCAN_STEPS;

  return (
    <div
      className="med-panel rounded-xl px-4 py-3"
      aria-label="Analysis workflow progress"
    >
      <div className="mb-2 flex items-center justify-between gap-2 text-[11px]">
        <span className="font-semibold tracking-wide text-cyan-300 uppercase">
          {pipeline === 'REPORT-TO-3D'
            ? 'Pipeline A · Report-to-3D'
            : 'Pipeline B · Scan-to-3D'}
        </span>
        <span className="text-slate-500">
          {stage === 'idle' && 'Waiting for input'}
          {stage === 'uploaded' && 'Ready to analyze'}
          {stage === 'validating' && 'Verifying medical input'}
          {stage === 'invalid' && 'Input rejected'}
          {stage === 'extracting' && 'Extracting structured clinical findings'}
          {stage === 'analyzing' && 'Screening medical image'}
          {stage === 'generating3d' && 'Mapping coordinates onto 3D reference'}
          {stage === 'complete' && 'Visualization ready'}
          {stage === 'error' && 'Processing error'}
        </span>
      </div>

      <div className="flex items-center justify-between gap-2 overflow-x-auto med-scrollbar pb-0.5">
        {steps.map((step, idx) => {
          const isFailed = failed === idx;
          const isDone = active > idx && failed === undefined;
          const isCurrent = active === idx && failed === undefined;
          const Icon = isFailed ? AlertTriangle : step.Icon;

          return (
            <React.Fragment key={step.key}>
              <div className="flex items-center gap-2 shrink-0">
                <div
                  className={`flex h-7 w-7 items-center justify-center rounded-lg border transition-colors ${
                    isFailed
                      ? 'border-rose-500/60 bg-rose-500/15 text-rose-300'
                      : isDone
                      ? 'border-cyan-500/50 bg-cyan-500/15 text-cyan-300'
                      : isCurrent
                      ? 'border-blue-400/70 bg-blue-500/20 text-blue-200'
                      : 'border-slate-800 bg-slate-900/70 text-slate-500'
                  }`}
                >
                  <Icon className="h-3.5 w-3.5" />
                </div>
                <span
                  className={`text-xs font-medium whitespace-nowrap ${
                    isFailed
                      ? 'text-rose-300'
                      : isDone
                      ? 'text-slate-100'
                      : isCurrent
                      ? 'text-cyan-200'
                      : 'text-slate-500'
                  }`}
                >
                  {step.label}
                </span>
              </div>
              {idx < steps.length - 1 && (
                <ArrowRight
                  className={`h-3.5 w-3.5 shrink-0 ${
                    isDone ? 'text-cyan-500/70' : 'text-slate-700'
                  }`}
                  aria-hidden="true"
                />
              )}
            </React.Fragment>
          );
        })}
      </div>
    </div>
  );
};
