import React, { useMemo, useState } from 'react';
import {
  Search,
  Trash2,
  Download,
  ArrowUpRight,
  Clock,
  FolderOpen,
  GitCompare,
  AlertTriangle,
} from 'lucide-react';
import type { AnalysisHistoryEntry, ModalityType } from '../types/medical';
import { exportHistoryAsJson } from '../utils/historyStore';
import { compareLongitudinalStudiesOffline } from '../utils/egasiEngines';

interface HistoryViewProps {
  entries: AnalysisHistoryEntry[];
  onLoadEntry: (entry: AnalysisHistoryEntry) => void;
  onDeleteEntry: (id: string) => void;
  onClearAll: () => void;
  onStartNewScan: () => void;
}

const FILTERS: Array<'All' | ModalityType> = [
  'All',
  'Ultrasound',
  'X-ray',
  'CT Scan',
  'MRI',
  'Medical Report',
];

export const HistoryView: React.FC<HistoryViewProps> = ({
  entries,
  onLoadEntry,
  onDeleteEntry,
  onClearAll,
  onStartNewScan,
}) => {
  const [query, setQuery] = useState('');
  const [modalityFilter, setModalityFilter] = useState<'All' | ModalityType>('All');
  const [confirmClear, setConfirmClear] = useState(false);
  const [compareIds, setCompareIds] = useState<string[]>([]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return entries.filter((item) => {
      if (modalityFilter !== 'All' && item.result.modality !== modalityFilter) return false;
      if (!q) return true;
      return (
        item.fileName.toLowerCase().includes(q) ||
        item.result.organLabel.toLowerCase().includes(q) ||
        item.result.suspectedCondition.toLowerCase().includes(q) ||
        item.result.modality.toLowerCase().includes(q)
      );
    });
  }, [entries, query, modalityFilter]);

  const toggleCompare = (id: string) => {
    setCompareIds((prev) => {
      if (prev.includes(id)) return prev.filter((x) => x !== id);
      if (prev.length >= 2) return [prev[1], id];
      return [...prev, id];
    });
  };

  const comparedEntries = compareIds
    .map((id) => entries.find((e) => e.id === id))
    .filter((x): x is AnalysisHistoryEntry => Boolean(x));

  const isIncomparablePair =
    comparedEntries.length === 2 &&
    (comparedEntries[0].result.organKey !== comparedEntries[1].result.organKey ||
      comparedEntries[0].result.modality !== comparedEntries[1].result.modality);

  const longitudinalComparison = useMemo(() => {
    if (comparedEntries.length !== 2 || isIncomparablePair) return null;
    const sorted = [...comparedEntries].sort(
      (a, b) => new Date(a.savedAt).getTime() - new Date(b.savedAt).getTime()
    );
    const calibrated = Boolean(
      sorted[0].result.visualization?.mappingType === 'patient_specific' &&
        sorted[1].result.visualization?.mappingType === 'patient_specific'
    );
    return {
      previousDate: sorted[0].savedAt,
      currentDate: sorted[1].savedAt,
      ...compareLongitudinalStudiesOffline({
        previousFindings: sorted[0].result.abnormalities,
        currentFindings: sorted[1].result.abnormalities,
        previousStudyDate: sorted[0].savedAt,
        currentStudyDate: sorted[1].savedAt,
        calibrated,
      }),
    };
  }, [comparedEntries, isIncomparablePair]);

  return (
    <div className="mx-auto max-w-6xl space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-slate-800/80 pb-5">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-100">
            Analysis History &amp; Comparison
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Stored locally in browser storage ({entries.length} records). Select any two analyses to compare documented findings side-by-side.
          </p>
        </div>
        <div className="flex items-center gap-2">
          {entries.length > 0 && (
            <>
              <button
                type="button"
                onClick={() => exportHistoryAsJson(entries)}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900/70 px-3.5 py-2 text-xs font-medium text-slate-200 hover:border-cyan-500/50 transition-colors"
              >
                <Download className="h-3.5 w-3.5" />
                Export JSON
              </button>
              {confirmClear ? (
                <button
                  type="button"
                  onClick={() => {
                    onClearAll();
                    setCompareIds([]);
                    setConfirmClear(false);
                  }}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-rose-500/60 bg-rose-500/20 px-3.5 py-2 text-xs font-medium text-rose-200 hover:bg-rose-500/30 transition-colors"
                >
                  Confirm Clear
                </button>
              ) : (
                <button
                  type="button"
                  onClick={() => setConfirmClear(true)}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900/70 px-3.5 py-2 text-xs font-medium text-slate-300 hover:border-rose-500/50 hover:text-rose-200 transition-colors"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                  Clear All
                </button>
              )}
            </>
          )}
        </div>
      </div>

      {/* Side-by-Side Historical Comparison Panel */}
      {comparedEntries.length === 2 && (
        <div className="med-panel rounded-2xl p-5 space-y-4 border-cyan-500/35">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="inline-flex items-center gap-2 text-sm font-semibold text-cyan-200">
              <GitCompare className="h-4 w-4" />
              Side-by-Side Comparison
            </h2>
            <button
              type="button"
              onClick={() => setCompareIds([])}
              className="text-xs text-slate-400 hover:text-slate-200"
            >
              Clear comparison
            </button>
          </div>

          {isIncomparablePair && (
            <div className="flex items-start gap-2 rounded-lg border border-amber-500/40 bg-amber-950/25 p-3 text-xs text-amber-200">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
              <span>
                These studies differ in modality or organ system. Disease progression or measurement changes cannot be reliably inferred from incomparable imaging studies.
              </span>
            </div>
          )}

          <div className="grid gap-4 md:grid-cols-2">
            {comparedEntries.map((item) => (
              <div key={item.id} className="rounded-xl border border-slate-800 bg-slate-950/60 p-4 space-y-2 text-xs">
                <div className="flex items-center justify-between text-[11px] text-slate-400">
                  <span>{item.result.modality} · {item.result.pipeline}</span>
                  <span className="font-mono tabular-nums">{new Date(item.savedAt).toLocaleDateString()}</span>
                </div>
                <h3 className="text-sm font-semibold text-slate-100">{item.result.organLabel}</h3>
                <p className="text-slate-300">{item.result.suspectedCondition}</p>
                <div className="border-t border-slate-800 pt-2 space-y-1">
                  <p className="text-[11px] font-medium text-slate-400">
                    Documented / Estimated Findings ({item.result.abnormalities.length}):
                  </p>
                  {item.result.abnormalities.length === 0 ? (
                    <p className="text-[11px] text-slate-500">None positive.</p>
                  ) : (
                    item.result.abnormalities.map((a) => (
                      <p key={a.id} className="font-mono text-[11px] text-cyan-200 tabular-nums">
                        · {a.name} — {a.estimatedSize} ({a.locationDescription})
                      </p>
                    ))
                  )}
                </div>
              </div>
            ))}
          </div>

          {longitudinalComparison && (
            <div className="rounded-xl border border-slate-800 bg-slate-950/75 p-4 space-y-2.5 text-xs">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <p className="font-mono text-[11px] uppercase tracking-wider text-cyan-300">
                  Engine 4 Longitudinal Match Summary (A18 / A20)
                </p>
                <span className="font-mono text-[10px] text-slate-400">
                  {longitudinalComparison.registrationStatus}
                </span>
              </div>
              <div className="flex flex-wrap gap-x-4 gap-y-1 font-mono text-[11px] text-slate-300">
                <span>Matched: {longitudinalComparison.summary.matched}</span>
                <span>New: {longitudinalComparison.summary.newFindings}</span>
                <span>Unmatched/Resolved: {longitudinalComparison.summary.resolvedFindings}</span>
                <span>Ambiguous: {longitudinalComparison.summary.ambiguous}</span>
              </div>
              <p className="text-[11px] text-slate-400">{longitudinalComparison.note}</p>
            </div>
          )}
        </div>
      )}

      {/* Filters & Search */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-1 rounded-lg bg-slate-900/80 p-1">
          {FILTERS.map((f) => (
            <button
              key={f}
              type="button"
              onClick={() => setModalityFilter(f)}
              className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                modalityFilter === f
                  ? 'bg-cyan-500/20 text-cyan-200'
                  : 'text-slate-400 hover:text-slate-100'
              }`}
            >
              {f}
            </button>
          ))}
        </div>

        <div className="relative w-full sm:w-64">
          <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-500" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search organ, file, finding…"
            className="w-full rounded-lg border border-slate-800 bg-slate-950/70 py-2 pl-9 pr-3 text-xs text-slate-100 placeholder:text-slate-500 focus:border-cyan-500/60 focus:outline-none"
          />
        </div>
      </div>

      {/* Empty State or Card Grid */}
      {entries.length === 0 ? (
        <div className="med-panel flex flex-col items-center justify-center rounded-xl px-6 py-16 text-center">
          <FolderOpen className="h-8 w-8 text-slate-500" />
          <h3 className="mt-3 text-base font-medium text-slate-200">No saved analyses yet</h3>
          <p className="mt-1.5 max-w-sm text-xs text-slate-400">
            Validated reports and medical scans analyzed in ANATOX AI are automatically saved locally for comparison and 3D reloading.
          </p>
          <button
            type="button"
            onClick={onStartNewScan}
            className="mt-5 rounded-lg bg-cyan-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-cyan-400 transition-colors"
          >
            Start First Analysis
          </button>
        </div>
      ) : filtered.length === 0 ? (
        <div className="med-panel rounded-xl px-6 py-12 text-center text-xs text-slate-400">
          No analysis records match your current search or modality filter.
        </div>
      ) : (
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {filtered.map((entry) => {
            const isSelected = compareIds.includes(entry.id);
            return (
              <div
                key={entry.id}
                className={`med-panel flex flex-col overflow-hidden rounded-xl transition-colors ${
                  isSelected ? 'border-cyan-400/70' : 'hover:border-cyan-500/40'
                }`}
              >
                <div className="relative aspect-[16/10] w-full overflow-hidden bg-black flex items-center justify-center">
                  {entry.thumbnailDataUrl ? (
                    <img
                      src={entry.thumbnailDataUrl}
                      alt={entry.fileName}
                      className="h-full w-full object-contain"
                    />
                  ) : (
                    <span className="font-mono text-xs text-violet-300">
                      {entry.result.pipeline} · {entry.result.modality}
                    </span>
                  )}
                </div>
                <div className="flex flex-1 flex-col p-4">
                  <div className="flex items-center gap-2 text-[11px] text-slate-400">
                    <span>{entry.result.modality}</span>
                    <span aria-hidden="true">·</span>
                    <span className="font-mono">{entry.result.pipeline}</span>
                  </div>
                  <h3 className="mt-1.5 text-sm font-semibold text-slate-100 line-clamp-1">
                    {entry.result.organLabel}
                  </h3>
                  <p className="mt-1 text-xs leading-relaxed text-slate-300 line-clamp-2">
                    {entry.result.suspectedCondition}
                  </p>
                  <div className="mt-auto flex items-center justify-between gap-2 pt-4 text-[11px] text-slate-500">
                    <span className="inline-flex items-center gap-1 font-mono tabular-nums">
                      <Clock className="h-3 w-3" />
                      {new Date(entry.savedAt).toLocaleDateString()}
                    </span>
                    <div className="flex items-center gap-1.5">
                      <button
                        type="button"
                        onClick={() => toggleCompare(entry.id)}
                        className={`rounded-md px-2 py-1 text-[11px] font-medium transition-colors ${
                          isSelected
                            ? 'bg-cyan-500/25 text-cyan-200'
                            : 'text-slate-400 hover:bg-slate-800 hover:text-slate-100'
                        }`}
                      >
                        {isSelected ? 'Selected' : 'Compare'}
                      </button>
                      <button
                        type="button"
                        onClick={() => onDeleteEntry(entry.id)}
                        className="rounded p-1.5 text-slate-400 hover:bg-slate-800 hover:text-rose-300 transition-colors"
                        aria-label={`Delete ${entry.fileName}`}
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                      <button
                        type="button"
                        onClick={() => onLoadEntry(entry)}
                        className="inline-flex items-center gap-1 rounded-md bg-cyan-500/15 px-2.5 py-1 text-xs font-medium text-cyan-200 hover:bg-cyan-500/25 transition-colors"
                      >
                        Open 3D
                        <ArrowUpRight className="h-3 w-3" />
                      </button>
                    </div>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
};
