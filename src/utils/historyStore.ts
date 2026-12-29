import type { AnalysisHistoryEntry } from '../types/medical';

const STORAGE_KEY = 'anatox_ai_analysis_history_v1';
const LEGACY_STORAGE_KEY = 'medmorph_ai_analysis_history_v1';
const MAX_ENTRIES = 24;

export function loadHistory(): AnalysisHistoryEntry[] {
  try {
    const raw =
      window.localStorage.getItem(STORAGE_KEY) ||
      window.localStorage.getItem(LEGACY_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed.filter(
      (item): item is AnalysisHistoryEntry =>
        Boolean(item && typeof item.id === 'string' && item.result && item.result.valid === true)
    );
  } catch {
    return [];
  }
}

export function saveHistory(entries: AnalysisHistoryEntry[]): boolean {
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(entries.slice(0, MAX_ENTRIES)));
    return true;
  } catch {
    // Handle storage quota gracefully by pruning oldest entries
    try {
      const trimmed = entries.slice(0, 8);
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(trimmed));
      return true;
    } catch {
      return false;
    }
  }
}

export function addHistoryEntry(entry: AnalysisHistoryEntry): AnalysisHistoryEntry[] {
  const existing = loadHistory();
  const next = [entry, ...existing.filter((e) => e.id !== entry.id)].slice(0, MAX_ENTRIES);
  saveHistory(next);
  return next;
}

export function removeHistoryEntry(id: string): AnalysisHistoryEntry[] {
  const next = loadHistory().filter((e) => e.id !== id);
  saveHistory(next);
  return next;
}

export function clearAllHistory(): void {
  try {
    window.localStorage.removeItem(STORAGE_KEY);
    window.localStorage.removeItem(LEGACY_STORAGE_KEY);
  } catch {
    // Ignore storage errors
  }
}

export function exportHistoryAsJson(entries: AnalysisHistoryEntry[]): void {
  const payload = {
    application: 'ANATOX AI',
    exportedAt: new Date().toISOString(),
    storageNote: 'Exported from local browser storage (not a clinical EHR record).',
    count: entries.length,
    analyses: entries.map((e) => ({
      id: e.id,
      fileName: e.fileName,
      source: e.source,
      savedAt: e.savedAt,
      dicomMeta: e.dicomMeta ?? null,
      result: e.result,
    })),
  };
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `anatox-history-${new Date().toISOString().slice(0, 10)}.json`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}
