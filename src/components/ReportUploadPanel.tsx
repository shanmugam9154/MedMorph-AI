import React, { useRef, useState } from 'react';
import {
  FileText,
  UploadCloud,
  ScanSearch,
  Trash2,
  AlertCircle,
  Loader2,
  Sparkles,
} from 'lucide-react';
import type { UploadedReportAsset } from '../types/medical';
import { SYNTHETIC_DEMO_REPORTS, type SyntheticDemoReport } from '../utils/demoCases';

interface ReportUploadPanelProps {
  reportAsset: UploadedReportAsset | null;
  onReportReady: (asset: UploadedReportAsset) => void;
  onClearReport: () => void;
  onExtractReport: (override?: UploadedReportAsset) => void;
  isBusy: boolean;
  error: string | null;
  onError: (msg: string | null) => void;
  compact?: boolean;
}

export const ReportUploadPanel: React.FC<ReportUploadPanelProps> = ({
  reportAsset,
  onReportReady,
  onClearReport,
  onExtractReport,
  isBusy,
  error,
  onError,
  compact = false,
}) => {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = useState(false);
  const [mode, setMode] = useState<'file' | 'text'>('file');
  const [pastedText, setPastedText] = useState('');

  const handleFile = async (file: File) => {
    onError(null);
    if (file.size > 15 * 1024 * 1024) {
      onError('Report file exceeds 15 MB limit.');
      return;
    }

    const lower = file.name.toLowerCase();
    const isPdf = file.type === 'application/pdf' || lower.endsWith('.pdf');
    const isPng = file.type === 'image/png' || lower.endsWith('.png');
    const isJpg =
      file.type === 'image/jpeg' ||
      file.type === 'image/jpg' ||
      lower.endsWith('.jpg') ||
      lower.endsWith('.jpeg');

    if (!isPdf && !isPng && !isJpg) {
      onError('Unsupported report format. Upload a PDF report or JPG/PNG scan of a printed report.');
      return;
    }

    try {
      const dataUrl = await new Promise<string>((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(String(reader.result));
        reader.onerror = () => reject(new Error('Could not read the report file.'));
        reader.readAsDataURL(file);
      });
      const base64 = dataUrl.split(',')[1] ?? '';
      onReportReady({
        fileName: file.name,
        mimeType: isPdf ? 'application/pdf' : isPng ? 'image/png' : 'image/jpeg',
        base64,
        previewDataUrl: isPdf ? undefined : dataUrl,
        sizeBytes: file.size,
        source: isPdf ? 'pdf' : 'image',
      });
    } catch (err) {
      onError(err instanceof Error ? err.message : 'Unable to read report file.');
    }
  };

  const handleSubmitText = () => {
    onError(null);
    const trimmed = pastedText.trim();
    if (trimmed.length < 15) {
      onError('Paste at least a short medical report snippet to extract findings.');
      return;
    }
    const textAsset: UploadedReportAsset = {
      fileName: 'pasted-medical-report.txt',
      mimeType: 'text/plain',
      rawText: trimmed,
      sizeBytes: trimmed.length,
      source: 'text',
    };
    onReportReady(textAsset);
    onExtractReport(textAsset);
  };

  const handleRunDemo = (demo: SyntheticDemoReport) => {
    onError(null);
    const demoAsset: UploadedReportAsset = {
      fileName: `${demo.id}.txt`,
      mimeType: 'text/plain',
      rawText: demo.text,
      sizeBytes: demo.text.length,
      source: 'demo',
    };
    setPastedText(demo.text);
    onReportReady(demoAsset);
    onExtractReport(demoAsset);
  };

  return (
    <div className="flex flex-col gap-3">
      <input
        ref={inputRef}
        type="file"
        accept=".pdf,.jpg,.jpeg,.png,application/pdf,image/jpeg,image/png"
        className="hidden"
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) void handleFile(f);
          e.target.value = '';
        }}
      />

      {/* Mode Switch */}
      <div className="flex items-center gap-1 rounded-lg bg-slate-950/75 p-0.5">
        <button
          type="button"
          onClick={() => setMode('file')}
          className={`flex-1 rounded-md px-2.5 py-1 text-[11px] font-medium transition-colors whitespace-nowrap ${
            mode === 'file' ? 'bg-violet-500/25 text-violet-200' : 'text-slate-400 hover:text-slate-200'
          }`}
        >
          PDF / Photo
        </button>
        <button
          type="button"
          onClick={() => setMode('text')}
          className={`flex-1 rounded-md px-2.5 py-1 text-[11px] font-medium transition-colors whitespace-nowrap ${
            mode === 'text' ? 'bg-violet-500/25 text-violet-200' : 'text-slate-400 hover:text-slate-200'
          }`}
        >
          Paste Text
        </button>
      </div>

      {mode === 'file' ? (
        reportAsset && reportAsset.source !== 'text' && reportAsset.source !== 'demo' ? (
          <div className="flex flex-col gap-2.5">
            {reportAsset.previewDataUrl ? (
              <div className="aspect-[4/3] w-full overflow-hidden rounded-xl border border-slate-700/80 bg-black">
                <img
                  src={reportAsset.previewDataUrl}
                  alt={reportAsset.fileName}
                  className="h-full w-full object-contain"
                />
              </div>
            ) : (
              <div className="flex items-center gap-3 rounded-xl border border-violet-500/35 bg-violet-950/20 p-4">
                <FileText className="h-7 w-7 shrink-0 text-violet-300" />
                <div className="min-w-0">
                  <p className="truncate text-xs font-semibold text-slate-100">{reportAsset.fileName}</p>
                  <p className="text-[11px] font-mono text-slate-400">
                    PDF Report · {(reportAsset.sizeBytes / 1024).toFixed(1)} KB
                  </p>
                </div>
              </div>
            )}

            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => onExtractReport()}
                disabled={isBusy}
                className="inline-flex flex-1 items-center justify-center gap-2 rounded-lg bg-violet-500 px-4 py-2.5 text-xs font-semibold text-white hover:bg-violet-400 transition-colors disabled:opacity-60"
              >
                {isBusy ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" />
                    Extracting OCR &amp; Findings…
                  </>
                ) : (
                  <>
                    <ScanSearch className="h-4 w-4" />
                    Extract Report to 3D
                  </>
                )}
              </button>
              <button
                type="button"
                onClick={onClearReport}
                disabled={isBusy}
                className="rounded-lg border border-slate-700 p-2.5 text-slate-400 hover:border-rose-500/50 hover:text-rose-300 transition-colors"
                aria-label="Remove report"
              >
                <Trash2 className="h-4 w-4" />
              </button>
            </div>
          </div>
        ) : (
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragging(false);
              const f = e.dataTransfer.files?.[0];
              if (f) void handleFile(f);
            }}
            onClick={() => inputRef.current?.click()}
            role="button"
            tabIndex={0}
            onKeyDown={(e) => {
              if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault();
                inputRef.current?.click();
              }
            }}
            className={`flex cursor-pointer flex-col items-center justify-center rounded-xl border border-dashed px-4 text-center transition-colors ${
              compact ? 'py-7' : 'py-12'
            } ${
              dragging
                ? 'border-violet-400 bg-violet-500/10'
                : 'border-slate-700/80 bg-[#070c18]/70 hover:border-violet-400/60'
            }`}
          >
            <div className="flex h-10 w-10 items-center justify-center rounded-xl border border-violet-500/35 bg-violet-500/10 text-violet-300">
              <UploadCloud className="h-5 w-5" />
            </div>
            <p className="mt-2.5 text-xs font-semibold text-slate-100">
              Drop PDF report or scanned photo
            </p>
            <p className="mt-1 text-[11px] text-slate-400">
              PDF, JPG, PNG · OCR + Clinical NLP Extraction
            </p>
          </div>
        )
      ) : (
        <div className="flex flex-col gap-2">
          <textarea
            value={pastedText}
            onChange={(e) => setPastedText(e.target.value)}
            rows={compact ? 5 : 9}
            placeholder="Paste ultrasound, X-ray, CT, or MRI report text (de-identified)…"
            className="w-full rounded-xl border border-slate-700/80 bg-[#050912] p-3 text-xs leading-relaxed text-slate-200 placeholder:text-slate-500 focus:border-violet-400 focus:outline-none med-scrollbar"
          />
          <button
            type="button"
            onClick={handleSubmitText}
            disabled={isBusy}
            className="inline-flex w-full items-center justify-center gap-2 rounded-lg bg-violet-500 px-4 py-2.5 text-xs font-semibold text-white hover:bg-violet-400 transition-colors disabled:opacity-60"
          >
            {isBusy ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                Extracting Findings…
              </>
            ) : (
              <>
                <Sparkles className="h-4 w-4" />
                Extract Findings to 3D
              </>
            )}
          </button>
        </div>
      )}

      {error && (
        <div className="flex items-start gap-2 rounded-lg border border-rose-500/35 bg-rose-950/35 p-2.5 text-xs text-rose-200">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
          <span>{error}</span>
        </div>
      )}

      {/* Synthetic Demo Cases (Real live Gemini Report-to-3D extraction!) */}
      <div className="border-t border-slate-800/80 pt-3">
        <div className="flex items-center justify-between">
          <p className="text-[11px] font-medium text-slate-400">
            Synthetic demo reports (live extraction)
          </p>
          <span className="text-[10px] text-violet-300">Pipeline A</span>
        </div>
        <div className="mt-2 flex flex-col gap-1.5">
          {SYNTHETIC_DEMO_REPORTS.slice(0, compact ? 2 : 4).map((demo) => (
            <button
              key={demo.id}
              type="button"
              disabled={isBusy}
              onClick={() => handleRunDemo(demo)}
              className="rounded-lg border border-slate-800 bg-slate-950/70 px-3 py-2 text-left transition-colors hover:border-violet-400/50 disabled:opacity-50"
            >
              <div className="flex items-center justify-between gap-2">
                <p className="truncate text-xs font-medium text-slate-200">{demo.title}</p>
                <span className="text-[10px] text-slate-500 shrink-0">{demo.modality}</span>
              </div>
              <p className="mt-0.5 truncate text-[10px] text-slate-400">{demo.summary}</p>
            </button>
          ))}
        </div>
      </div>
    </div>
  );
};
