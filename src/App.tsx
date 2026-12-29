import React, { useCallback, useEffect, useState } from 'react';
import {
  Camera,
  Upload,
  Menu,
  X,
  Maximize2,
  FileText,
  ScanSearch,
  AlertTriangle,
  Columns2,
} from 'lucide-react';
import type {
  AnalysisHistoryEntry,
  AnalyzeApiResponse,
  AppRoute,
  BackendHealthStatus,
  MedicalAnalysisResult,
  OrganKey,
  PipelineKind,
  PipelineStage,
  RejectedInputResult,
  SevenStageStep,
  UploadedImageAsset,
  UploadedReportAsset,
} from './types/medical';
import { AnatomyViewer3D } from './components/AnatomyViewer3D';
import { ReportUploadPanel } from './components/ReportUploadPanel';
import { ImageUploadPanel } from './components/ImageUploadPanel';
import { CameraCapture } from './components/CameraCapture';
import { InsightsPanel } from './components/InsightsPanel';
import { WorkflowStrip } from './components/WorkflowStrip';
import { SevenStageProgress, SEVEN_STAGES } from './components/SevenStageProgress';
import { MedicalResultsView } from './components/MedicalResultsView';
import { HistoryView } from './components/HistoryView';
import { AboutView } from './components/AboutView';
import {
  addHistoryEntry,
  clearAllHistory,
  loadHistory,
  removeHistoryEntry,
} from './utils/historyStore';
import { createThumbnailDataUrl } from './utils/dicom';
import { SAMPLE_SCANS } from './utils/samples';

const NAV_ITEMS: Array<{ key: AppRoute; label: string }> = [
  { key: 'overview', label: 'Overview' },
  { key: 'report-analysis', label: 'Reports' },
  { key: 'image-analysis', label: 'Scans' },
  { key: 'history', label: 'History' },
  { key: 'about', label: 'About' },
];

function getStageLabel(step: SevenStageStep | null): string | undefined {
  if (!step) return undefined;
  return SEVEN_STAGES.find((s) => s.key === step)?.label;
}

export default function App() {
  const [route, setRoute] = useState<AppRoute>('overview');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [leftInputTab, setLeftInputTab] = useState<'report' | 'scan' | 'camera'>('scan');

  const [reportAsset, setReportAsset] = useState<UploadedReportAsset | null>(null);
  const [reportError, setReportError] = useState<string | null>(null);

  const [imageAsset, setImageAsset] = useState<UploadedImageAsset | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [analysisError, setAnalysisError] = useState<string | null>(null);

  const [activePipeline, setActivePipeline] = useState<PipelineKind>('SCAN-TO-3D');
  const [pipelineStage, setPipelineStage] = useState<PipelineStage>('idle');
  const [sevenStage, setSevenStage] = useState<SevenStageStep | null>(null);
  const [sevenStageFailed, setSevenStageFailed] = useState(false);

  const [analysisResult, setAnalysisResult] = useState<MedicalAnalysisResult | null>(null);
  const [rejectedResult, setRejectedResult] = useState<RejectedInputResult | null>(null);
  const [dicomServerNote, setDicomServerNote] = useState<string | null>(null);

  const [viewerOrgan, setViewerOrgan] = useState<OrganKey>('kidney');
  const [history, setHistory] = useState<AnalysisHistoryEntry[]>([]);
  const [health, setHealth] = useState<BackendHealthStatus | null>(null);

  useEffect(() => {
    setHistory(loadHistory());
    fetch('/api/health')
      .then((res) => (res.ok ? res.json() : null))
      .then((data: BackendHealthStatus | null) => {
        if (data) setHealth(data);
      })
      .catch(() => {
        // Ignore transient health fetch error
      });
  }, []);

  const isBusy =
    pipelineStage === 'validating' ||
    pipelineStage === 'extracting' ||
    pipelineStage === 'analyzing' ||
    pipelineStage === 'generating3d';

  const handleResetWorkspace = useCallback(() => {
    setReportAsset(null);
    setReportError(null);
    setImageAsset(null);
    setUploadError(null);
    setAnalysisError(null);
    setAnalysisResult(null);
    setRejectedResult(null);
    setDicomServerNote(null);
    setActivePipeline('SCAN-TO-3D');
    setPipelineStage('idle');
    setSevenStage(null);
    setSevenStageFailed(false);
    setViewerOrgan('kidney');
    setLeftInputTab('scan');
    setRoute('overview');
  }, []);

  const handleReportReady = useCallback((nextReport: UploadedReportAsset) => {
    setReportAsset(nextReport);
    setReportError(null);
    setAnalysisError(null);
    setAnalysisResult(null);
    setRejectedResult(null);
    setSevenStage(null);
    setSevenStageFailed(false);
    setActivePipeline('REPORT-TO-3D');
    setPipelineStage('uploaded');
  }, []);

  const handleImageReady = useCallback((nextAsset: UploadedImageAsset) => {
    setImageAsset(nextAsset);
    setUploadError(null);
    setAnalysisError(null);
    setAnalysisResult(null);
    setRejectedResult(null);
    setDicomServerNote(null);
    setSevenStage(null);
    setSevenStageFailed(false);
    setActivePipeline('SCAN-TO-3D');
    setPipelineStage('uploaded');
  }, []);

  const runReportExtraction = useCallback(
    async (overrideReport?: UploadedReportAsset) => {
      const target = overrideReport ?? reportAsset;
      if (!target) {
        setReportError('Please upload a PDF/image report, paste text, or choose a sample report.');
        return;
      }

      setActivePipeline('REPORT-TO-3D');
      setReportAsset(target);
      setReportError(null);
      setAnalysisError(null);
      setRejectedResult(null);
      setAnalysisResult(null);
      setDicomServerNote(null);
      setSevenStageFailed(false);
      setSevenStage('uploading');
      setPipelineStage('extracting');

      try {
        await new Promise((r) => window.setTimeout(r, 120));
        setSevenStage('validating');

        const apiPromise = fetch('/api/report/extract', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            fileName: target.fileName,
            mimeType: target.mimeType,
            fileBase64: target.base64,
            rawText: target.rawText,
          }),
        });

        setSevenStage('analyzing');
        const res = await apiPromise;
        setSevenStage('extracting');

        const payload = await res.json().catch(() => null);
        if (!res.ok) {
          const msg =
            (payload && typeof payload.error === 'string' && payload.error) ||
            `Server returned HTTP ${res.status}. Please try again.`;
          setAnalysisError(msg);
          setSevenStageFailed(true);
          setPipelineStage('error');
          setRoute('results');
          return;
        }

        const data = payload as AnalyzeApiResponse;
        if (!data.valid) {
          setRejectedResult(data);
          setSevenStageFailed(true);
          setPipelineStage('invalid');
          setRoute('results');
          return;
        }

        setSevenStage('mapping');
        setPipelineStage('generating3d');
        await new Promise((r) => window.setTimeout(r, 160));

        setSevenStage('generating3d');
        setAnalysisResult(data);
        setViewerOrgan(data.organKey);

        const thumb = target.previewDataUrl
          ? await createThumbnailDataUrl(target.previewDataUrl, 320)
          : '';
        const entry: AnalysisHistoryEntry = {
          id: data.analysisId || data.id || `report-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
          fileName: target.fileName,
          source: 'report',
          thumbnailDataUrl: thumb,
          result: data,
          savedAt: new Date().toISOString(),
        };
        setHistory(addHistoryEntry(entry));

        setSevenStage('rendering');
        setRoute('results');
        window.setTimeout(() => {
          setPipelineStage('complete');
          setSevenStage(null);
        }, 280);
      } catch (err) {
        setAnalysisError(
          err instanceof Error
            ? `Network error during report extraction: ${err.message}`
            : 'Unable to reach the report extraction server.'
        );
        setSevenStageFailed(true);
        setPipelineStage('error');
        setRoute('results');
      }
    },
    [reportAsset]
  );

  const runImageAnalysis = useCallback(
    async (overrideAsset?: UploadedImageAsset) => {
      const target = overrideAsset ?? imageAsset;
      if (!target) {
        setUploadError('Please upload a medical image, DICOM file, or capture a photo first.');
        return;
      }

      if (!target.base64) {
        setUploadError('Uploaded image data could not be read. Please replace the file and try again.');
        return;
      }

      setActivePipeline('SCAN-TO-3D');
      setImageAsset(target);
      setUploadError(null);
      setAnalysisError(null);
      setRejectedResult(null);
      setAnalysisResult(null);
      setDicomServerNote(null);
      setSevenStageFailed(false);
      setSevenStage('uploading');
      setPipelineStage('validating');

      try {
        if (target.dicomSeries) {
          const dicomRes = await fetch('/api/dicom/process', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              sliceCount: target.dicomSeries.sliceCount,
              modality: target.dicomSeries.modality,
              bodyPartExamined: target.dicomSeries.bodyPartExamined,
              pixelSpacing: target.dicomSeries.pixelSpacing,
              sliceThickness: target.dicomSeries.sliceThickness,
            }),
          });
          if (dicomRes.ok) {
            const dicomPayload = (await dicomRes.json().catch(() => null)) as {
              message?: string;
            } | null;
            if (dicomPayload?.message) setDicomServerNote(dicomPayload.message);
          }
        }

        await new Promise((r) => window.setTimeout(r, 120));
        setSevenStage('validating');

        const apiPromise = fetch('/api/image/analyze', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            imageBase64: target.base64,
            mimeType: target.mimeType,
            fileName: target.fileName,
            source: target.source,
            dicomMeta: target.dicomMeta,
          }),
        });

        setSevenStage('analyzing');
        setPipelineStage('analyzing');
        const res = await apiPromise;
        setSevenStage('extracting');

        const payload = await res.json().catch(() => null);
        if (!res.ok) {
          const msg =
            (payload && typeof payload.error === 'string' && payload.error) ||
            `Server returned HTTP ${res.status}. Please try again.`;
          setAnalysisError(msg);
          setSevenStageFailed(true);
          setPipelineStage('error');
          setRoute('results');
          return;
        }

        const data = payload as AnalyzeApiResponse;
        if (!data.valid) {
          setRejectedResult(data);
          setSevenStageFailed(true);
          setPipelineStage('invalid');
          setRoute('results');
          return;
        }

        if (target.uploadedPatientMesh) {
          data.visualization = {
            modelId: data.visualization?.modelId || `${data.organKey}-uploaded-mesh`,
            mappingType: 'patient_specific',
            highlightRegion: data.visualization?.highlightRegion || data.abnormalities[0]?.regionHint || 'uploaded_mesh',
            meshUrl: null,
            patientMesh: target.uploadedPatientMesh,
          };
          data.modelInfo = {
            ...data.modelInfo,
            reconstructionType: 'patient_specific_volumetric',
          };
        }

        setSevenStage('mapping');
        setPipelineStage('generating3d');
        await new Promise((r) => window.setTimeout(r, 160));

        setSevenStage('generating3d');
        setAnalysisResult(data);
        setViewerOrgan(data.organKey);

        const thumb = await createThumbnailDataUrl(target.dataUrl, 320);
        const entry: AnalysisHistoryEntry = {
          id: data.analysisId || data.id || `scan-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
          fileName: target.fileName,
          source: target.source,
          thumbnailDataUrl: thumb,
          dicomMeta: target.dicomMeta,
          result: data,
          savedAt: new Date().toISOString(),
        };
        setHistory(addHistoryEntry(entry));

        setSevenStage('rendering');
        setRoute('results');
        window.setTimeout(() => {
          setPipelineStage('complete');
          setSevenStage(null);
        }, 280);
      } catch (err) {
        setAnalysisError(
          err instanceof Error
            ? `Network error during image analysis: ${err.message}`
            : 'Unable to reach the analysis server.'
        );
        setSevenStageFailed(true);
        setPipelineStage('error');
        setRoute('results');
      }
    },
    [imageAsset]
  );

  // Camera captures ALWAYS pass through the exact same runImageAnalysis pipeline!
  const handleCameraCapture = useCallback(
    (captured: UploadedImageAsset, autoAnalyze?: boolean) => {
      handleImageReady(captured);
      if (autoAnalyze) {
        void runImageAnalysis(captured);
      } else if (route === 'camera') {
        setRoute('overview');
        setLeftInputTab('scan');
      }
    },
    [handleImageReady, route, runImageAnalysis]
  );

  const handleLoadHistoryEntry = useCallback((entry: AnalysisHistoryEntry) => {
    setRejectedResult(null);
    setAnalysisError(null);
    setUploadError(null);
    setReportError(null);
    setDicomServerNote(null);
    setSevenStage(null);
    setSevenStageFailed(false);
    setAnalysisResult(entry.result);
    setViewerOrgan(entry.result.organKey);
    setActivePipeline(entry.result.pipeline);
    setPipelineStage('complete');

    if (entry.result.pipeline === 'REPORT-TO-3D') {
      setReportAsset({
        fileName: entry.fileName,
        mimeType: entry.thumbnailDataUrl ? 'image/jpeg' : 'text/plain',
        previewDataUrl: entry.thumbnailDataUrl || undefined,
        rawText: entry.result.sourceTextPreview || '',
        sizeBytes: 0,
        source: 'demo',
      });
      setLeftInputTab('report');
    } else {
      setImageAsset({
        fileName: entry.fileName,
        mimeType: 'image/jpeg',
        dataUrl: entry.thumbnailDataUrl,
        base64: entry.thumbnailDataUrl.split(',')[1] ?? '',
        source: entry.source,
        sizeBytes: 0,
        dicomMeta: entry.dicomMeta,
      });
      setLeftInputTab('scan');
    }
    setRoute('results');
  }, []);

  const handleDeleteHistoryEntry = useCallback((id: string) => {
    setHistory(removeHistoryEntry(id));
  }, []);

  const handleClearHistory = useCallback(() => {
    clearAllHistory();
    setHistory([]);
  }, []);

  const navigate = (target: AppRoute) => {
    setRoute(target);
    setMobileMenuOpen(false);
  };

  const viewerPipelineLabel =
    analysisResult?.pipeline === 'SCAN-TO-3D'
      ? 'Illustrative 3D Reference Model'
      : 'Illustrative Report-to-3D Mapping';

  const currentStageLabel = getStageLabel(sevenStage);

  return (
    <div className="flex min-h-screen flex-col text-slate-100">
      {/* Strict 3-Zone Top Bar */}
      <header className="sticky top-0 z-40 border-b border-slate-800/80 bg-[#060a13]/90 backdrop-blur-md">
        <div className="mx-auto flex h-16 max-w-[1600px] items-center justify-between gap-8 px-4 sm:px-6">
          <button
            type="button"
            onClick={() => navigate('overview')}
            className="text-lg font-semibold tracking-tight text-slate-100 whitespace-nowrap shrink-0 hover:text-cyan-300 transition-colors"
          >
            ANATOX AI
          </button>

          <nav className="hidden md:flex items-center gap-7 text-sm font-medium text-slate-400">
            {NAV_ITEMS.map((item) => {
              const active =
                route === item.key ||
                (item.key === 'overview' &&
                  (route === 'viewer' || route === 'camera' || route === 'results'));
              return (
                <button
                  key={item.key}
                  type="button"
                  onClick={() => navigate(item.key)}
                  className={`relative py-1 transition-colors whitespace-nowrap shrink-0 ${
                    active ? 'text-cyan-300' : 'hover:text-slate-100'
                  }`}
                >
                  {item.label}
                  {active && (
                    <span className="absolute inset-x-0 -bottom-[21px] h-[2px] bg-cyan-400" />
                  )}
                </button>
              );
            })}
          </nav>

          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={handleResetWorkspace}
              className="rounded-lg bg-cyan-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-cyan-400 transition-colors whitespace-nowrap shrink-0"
            >
              New Analysis
            </button>
            <button
              type="button"
              onClick={() => setMobileMenuOpen((v) => !v)}
              className="md:hidden rounded-lg border border-slate-700 p-2 text-slate-300 hover:text-slate-100"
              aria-label="Toggle navigation menu"
            >
              {mobileMenuOpen ? <X className="h-4 w-4" /> : <Menu className="h-4 w-4" />}
            </button>
          </div>
        </div>

        {mobileMenuOpen && (
          <nav className="md:hidden border-t border-slate-800/80 bg-[#070d19] px-4 py-3 flex flex-wrap gap-2">
            {[
              { key: 'overview' as AppRoute, label: 'Overview' },
              { key: 'results' as AppRoute, label: 'Two-Image Results' },
              { key: 'report-analysis' as AppRoute, label: 'Report Analysis' },
              { key: 'image-analysis' as AppRoute, label: 'Medical Image Analysis' },
              { key: 'camera' as AppRoute, label: 'Camera Scanner' },
              { key: 'viewer' as AppRoute, label: '3D Visualization' },
              { key: 'history' as AppRoute, label: 'Analysis History' },
              { key: 'about' as AppRoute, label: 'About ANATOX AI' },
            ].map((item) => (
              <button
                key={item.key}
                type="button"
                onClick={() => navigate(item.key)}
                className={`rounded-lg px-3 py-1.5 text-xs font-medium whitespace-nowrap ${
                  route === item.key
                    ? 'bg-cyan-500/20 text-cyan-200'
                    : 'text-slate-300 hover:bg-slate-800'
                }`}
              >
                {item.label}
              </button>
            ))}
          </nav>
        )}
      </header>

      <main className="mx-auto w-full max-w-[1600px] flex-1 px-4 py-5 sm:px-6 space-y-4">
        {health && !health.geminiConfigured && (
          <div className="flex items-start gap-2.5 rounded-xl border border-amber-500/40 bg-amber-950/25 px-4 py-3 text-xs text-amber-200">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
            <span>
              Gemini API key is not configured on the server. Add{' '}
              <code className="font-mono">GEMINI_API_KEY</code> in Settings &gt; Secrets to enable
              live report extraction and medical image validation. You can still inspect all
              interactive 3D reference organs.
            </span>
          </div>
        )}

        {/* Live 7-Stage Pipeline Progress Banner whenever analysis runs */}
        {sevenStage && (isBusy || sevenStageFailed) && (
          <SevenStageProgress
            currentStep={sevenStage}
            failed={sevenStageFailed}
            errorMessage={analysisError || rejectedResult?.rejectionMessage || null}
          />
        )}

        {/* Section 1: Overview 3-Panel Workspace */}
        {route === 'overview' && (
          <div className="flex flex-col gap-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h1 className="text-lg sm:text-xl font-semibold tracking-tight text-slate-100">
                  Report-to-3D &amp; Medical Imaging Workspace
                </h1>
                <p className="text-xs text-slate-400">
                  Upload a scan, capture via camera, or analyze a report to view your preserved original image side by side with the matching 3D anatomical model.
                </p>
              </div>
              <div className="flex items-center gap-1.5 overflow-x-auto">
                {(analysisResult || rejectedResult) && (
                  <button
                    type="button"
                    onClick={() => navigate('results')}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-cyan-500/50 bg-cyan-500/15 px-3 py-1.5 text-xs font-semibold text-cyan-200 hover:bg-cyan-500/25 transition-colors whitespace-nowrap shrink-0"
                  >
                    <Columns2 className="h-3.5 w-3.5" />
                    Two-Image Results
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => navigate('report-analysis')}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-900/70 px-3 py-1.5 text-xs font-medium text-slate-300 hover:border-cyan-500/40 hover:text-cyan-200 transition-colors whitespace-nowrap shrink-0"
                >
                  <FileText className="h-3.5 w-3.5" />
                  Report Analysis
                </button>
                <button
                  type="button"
                  onClick={() => navigate('image-analysis')}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-900/70 px-3 py-1.5 text-xs font-medium text-slate-300 hover:border-cyan-500/40 hover:text-cyan-200 transition-colors whitespace-nowrap shrink-0"
                >
                  <ScanSearch className="h-3.5 w-3.5" />
                  Medical Image Analysis
                </button>
                <button
                  type="button"
                  onClick={() => navigate('camera')}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-900/70 px-3 py-1.5 text-xs font-medium text-slate-300 hover:border-cyan-500/40 hover:text-cyan-200 transition-colors whitespace-nowrap shrink-0"
                >
                  <Camera className="h-3.5 w-3.5" />
                  Camera Scanner
                </button>
                <button
                  type="button"
                  onClick={() => navigate('viewer')}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-900/70 px-3 py-1.5 text-xs font-medium text-slate-300 hover:border-cyan-500/40 hover:text-cyan-200 transition-colors whitespace-nowrap shrink-0"
                >
                  <Maximize2 className="h-3.5 w-3.5" />
                  3D Visualization
                </button>
              </div>
            </div>

            <div className="grid grid-cols-1 gap-4 lg:grid-cols-12 items-start">
              {/* LEFT PANEL */}
              <section
                aria-label="Medical report or image input"
                className="med-glass rounded-2xl p-4 lg:col-span-3"
              >
                <div className="mb-3 grid grid-cols-3 gap-1 rounded-lg bg-slate-950/75 p-1">
                  <button
                    type="button"
                    onClick={() => {
                      setLeftInputTab('scan');
                      setActivePipeline('SCAN-TO-3D');
                    }}
                    className={`inline-flex items-center justify-center gap-1 rounded-md px-2 py-1.5 text-xs font-medium transition-colors whitespace-nowrap ${
                      leftInputTab === 'scan'
                        ? 'bg-cyan-500/20 text-cyan-200'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    <Upload className="h-3.5 w-3.5" />
                    Scan
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setLeftInputTab('report');
                      setActivePipeline('REPORT-TO-3D');
                    }}
                    className={`inline-flex items-center justify-center gap-1 rounded-md px-2 py-1.5 text-xs font-medium transition-colors whitespace-nowrap ${
                      leftInputTab === 'report'
                        ? 'bg-cyan-500/20 text-cyan-200'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    <FileText className="h-3.5 w-3.5" />
                    Report
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setLeftInputTab('camera');
                      setActivePipeline('SCAN-TO-3D');
                    }}
                    className={`inline-flex items-center justify-center gap-1 rounded-md px-2 py-1.5 text-xs font-medium transition-colors whitespace-nowrap ${
                      leftInputTab === 'camera'
                        ? 'bg-cyan-500/20 text-cyan-200'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    <Camera className="h-3.5 w-3.5" />
                    Camera
                  </button>
                </div>

                {leftInputTab === 'report' && (
                  <ReportUploadPanel
                    reportAsset={reportAsset}
                    onReportReady={handleReportReady}
                    onClearReport={() => {
                      setReportAsset(null);
                      setReportError(null);
                    }}
                    onExtractReport={runReportExtraction}
                    isBusy={isBusy}
                    error={reportError}
                    onError={setReportError}
                    compact
                  />
                )}

                {leftInputTab === 'scan' && (
                  <ImageUploadPanel
                    asset={imageAsset}
                    onAssetReady={handleImageReady}
                    onClearAsset={() => {
                      setImageAsset(null);
                      setUploadError(null);
                      setDicomServerNote(null);
                    }}
                    onAnalyze={runImageAnalysis}
                    onSwitchToCamera={() => setLeftInputTab('camera')}
                    isBusy={isBusy}
                    uploadError={uploadError}
                    onUploadError={setUploadError}
                    compact
                  />
                )}

                {leftInputTab === 'camera' && (
                  <CameraCapture
                    onCapture={handleCameraCapture}
                    compact
                    isBusy={isBusy}
                  />
                )}

                {dicomServerNote && (
                  <div className="mt-3 rounded-lg border border-blue-500/30 bg-blue-950/25 p-2.5 text-[11px] leading-relaxed text-blue-200">
                    {dicomServerNote}
                  </div>
                )}
              </section>

              {/* CENTER PANEL */}
              <section
                aria-label="Interactive 3D anatomical viewer"
                className="lg:col-span-6"
              >
                <AnatomyViewer3D
                  organKey={viewerOrgan}
                  abnormalities={analysisResult?.abnormalities ?? []}
                  isValidResult={Boolean(analysisResult)}
                  pipelineLabel={viewerPipelineLabel}
                  viewOrientation={analysisResult?.viewOrientation}
                  patientMesh={
                    analysisResult?.visualization?.patientMesh ??
                    imageAsset?.uploadedPatientMesh ??
                    null
                  }
                  modality={analysisResult?.modality}
                  rejectedState={Boolean(rejectedResult)}
                  rejectionMessage={rejectedResult?.rejectionMessage}
                  isLoading={isBusy}
                  loadingStageLabel={currentStageLabel}
                  compact
                />
              </section>

              {/* RIGHT PANEL */}
              <section
                aria-label="AI medical insights"
                className="med-glass rounded-2xl p-4 lg:col-span-3 lg:max-h-[600px] lg:overflow-y-auto med-scrollbar"
              >
                <div className="mb-3 flex items-center justify-between">
                  <h2 className="text-sm font-semibold text-slate-100">AI Medical Insights</h2>
                  {analysisResult && (
                    <span className="text-[11px] text-slate-400 font-mono">
                      {analysisResult.modality}
                    </span>
                  )}
                </div>
                <InsightsPanel
                  result={analysisResult}
                  rejected={rejectedResult}
                  errorMessage={analysisError}
                  isLoading={isBusy}
                  onOpenFullInsights={() => navigate('results')}
                />
              </section>
            </div>

            <WorkflowStrip stage={pipelineStage} pipeline={activePipeline} />
          </div>
        )}

        {/* Section 2: DEDICATED TWO-IMAGE SIDE-BY-SIDE RESULTS PAGE */}
        {route === 'results' && (
          <MedicalResultsView
            result={analysisResult}
            rejected={rejectedResult}
            errorMessage={analysisError}
            imageAsset={imageAsset}
            reportAsset={reportAsset}
            isLoading={isBusy}
            loadingStageLabel={currentStageLabel}
            onNewAnalysis={handleResetWorkspace}
            onBackToOverview={() => navigate('overview')}
          />
        )}

        {/* Section 3: Dedicated Report Analysis (Pipeline A) */}
        {route === 'report-analysis' && (
          <div className="mx-auto max-w-6xl space-y-6">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800/80 pb-4">
              <div>
                <h1 className="text-2xl font-semibold tracking-tight text-slate-100">
                  Report Analysis · Report-to-3D
                </h1>
                <p className="mt-1 text-sm text-slate-400">
                  Upload a PDF report, photographed report image, or paste text to extract findings and open the side-by-side results view.
                </p>
              </div>
              <button
                type="button"
                onClick={() => navigate('overview')}
                className="rounded-lg border border-slate-700 px-3.5 py-2 text-xs font-medium text-slate-200 hover:border-cyan-500/50 transition-colors"
              >
                Open 3D Workspace
              </button>
            </div>

            <div className="grid gap-6 lg:grid-cols-5 items-start">
              <div className="med-glass rounded-2xl p-5 lg:col-span-2">
                <ReportUploadPanel
                  reportAsset={reportAsset}
                  onReportReady={handleReportReady}
                  onClearReport={() => {
                    setReportAsset(null);
                    setReportError(null);
                  }}
                  onExtractReport={(override) => {
                    void runReportExtraction(override);
                  }}
                  isBusy={isBusy}
                  error={reportError}
                  onError={setReportError}
                />
              </div>

              <div className="med-glass rounded-2xl p-5 lg:col-span-3">
                <h2 className="mb-3 text-sm font-semibold text-slate-100">
                  Structured Clinical Extraction &amp; Source Evidence
                </h2>
                <InsightsPanel
                  result={analysisResult?.pipeline === 'REPORT-TO-3D' ? analysisResult : null}
                  rejected={activePipeline === 'REPORT-TO-3D' ? rejectedResult : null}
                  errorMessage={activePipeline === 'REPORT-TO-3D' ? analysisError : null}
                  isLoading={isBusy && activePipeline === 'REPORT-TO-3D'}
                  onOpenFullInsights={() => navigate('results')}
                  expanded
                />
              </div>
            </div>
          </div>
        )}

        {/* Section 4: Dedicated Medical Image Analysis (Pipeline B) */}
        {route === 'image-analysis' && (
          <div className="mx-auto max-w-6xl space-y-6">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800/80 pb-4">
              <div>
                <h1 className="text-2xl font-semibold tracking-tight text-slate-100">
                  Medical Image Analysis · Scan-to-3D
                </h1>
                <p className="mt-1 text-sm text-slate-400">
                  Upload JPG, JPEG, PNG, or single/multi-slice Part 10 DICOM (.dcm) files. After analysis, your exact original image appears side by side with its matching 3D anatomical visualization.
                </p>
              </div>
              <button
                type="button"
                onClick={() => navigate('overview')}
                className="rounded-lg border border-slate-700 px-3.5 py-2 text-xs font-medium text-slate-200 hover:border-cyan-500/50 transition-colors"
              >
                Open 3D Workspace
              </button>
            </div>

            <div className="grid gap-6 lg:grid-cols-5 items-start">
              <div className="space-y-4 lg:col-span-2">
                <div className="med-glass rounded-2xl p-5">
                  <ImageUploadPanel
                    asset={imageAsset}
                    onAssetReady={handleImageReady}
                    onClearAsset={() => {
                      setImageAsset(null);
                      setUploadError(null);
                      setDicomServerNote(null);
                    }}
                    onAnalyze={(override) => {
                      void runImageAnalysis(override);
                    }}
                    onSwitchToCamera={() => navigate('camera')}
                    isBusy={isBusy}
                    uploadError={uploadError}
                    onUploadError={setUploadError}
                  />
                </div>

                {dicomServerNote && (
                  <div className="rounded-xl border border-blue-500/35 bg-blue-950/25 p-4 text-xs leading-relaxed text-blue-200">
                    {dicomServerNote}
                  </div>
                )}

                <div className="med-panel rounded-2xl p-5">
                  <h2 className="text-sm font-semibold text-slate-100">Supported Modalities</h2>
                  <p className="mt-1 text-xs text-slate-400">
                    Unrelated photos (selfies, animals, nature, food, objects) are strictly rejected before analysis.
                  </p>
                  <div className="mt-4 space-y-3">
                    {SAMPLE_SCANS.map((s) => (
                      <div key={s.id} className="flex items-center gap-3">
                        <img
                          src={s.imagePath}
                          alt={s.title}
                          className="h-12 w-16 rounded-md border border-slate-800 object-cover bg-black shrink-0"
                        />
                        <div className="min-w-0">
                          <p className="text-xs font-semibold text-slate-200">{s.modality}</p>
                          <p className="text-[11px] text-slate-400 truncate">{s.description}</p>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              </div>

              <div className="med-glass rounded-2xl p-5 lg:col-span-3">
                <h2 className="mb-3 text-sm font-semibold text-slate-100">
                  Validation &amp; Screening Observations
                </h2>
                <InsightsPanel
                  result={analysisResult?.pipeline === 'SCAN-TO-3D' ? analysisResult : null}
                  rejected={activePipeline === 'SCAN-TO-3D' ? rejectedResult : null}
                  errorMessage={activePipeline === 'SCAN-TO-3D' ? analysisError : null}
                  isLoading={isBusy && activePipeline === 'SCAN-TO-3D'}
                  onOpenFullInsights={() => navigate('results')}
                  expanded
                />
              </div>
            </div>
          </div>
        )}

        {/* Section 5: Camera Scanner (Same Backend Pipeline -> Two-Image Results!) */}
        {route === 'camera' && (
          <div className="mx-auto max-w-4xl space-y-5">
            <div className="border-b border-slate-800/80 pb-4">
              <h1 className="text-2xl font-semibold tracking-tight text-slate-100">
                Camera Scanner
              </h1>
              <p className="mt-1 text-sm text-slate-400">
                Captured images run through the exact same validation, analysis, and Two-Image Results pipeline as file uploads.
              </p>
            </div>
            <div className="med-glass rounded-2xl p-5">
              <CameraCapture onCapture={handleCameraCapture} isBusy={isBusy} />
            </div>
            <div className="med-panel rounded-xl p-4 text-xs leading-relaxed text-slate-400">
              <strong className="text-slate-200">Capture tips:</strong> Hold the camera perpendicular to the display or film, minimize glare, and keep the entire anatomical frame inside the cyan guide. Camera captures are screened with reduced confidence disclosures.
            </div>
          </div>
        )}

        {/* Section 6: Expanded 3D Visualization Studio */}
        {route === 'viewer' && (
          <div className="space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h1 className="text-xl font-semibold tracking-tight text-slate-100">
                  Interactive 3D Anatomical Visualization
                </h1>
                <p className="text-xs text-slate-400">
                  Inspect all 7 reference organs in 360°, toggle pathology markers, compare normal vs. affected views, and slice along axial, sagittal, or coronal planes.
                </p>
              </div>
              <button
                type="button"
                onClick={() => navigate('overview')}
                className="rounded-lg border border-slate-700 px-3.5 py-2 text-xs font-medium text-slate-200 hover:border-cyan-500/50 transition-colors"
              >
                Back to Overview
              </button>
            </div>
            <AnatomyViewer3D
              organKey={viewerOrgan}
              abnormalities={
                analysisResult && analysisResult.organKey === viewerOrgan
                  ? analysisResult.abnormalities
                  : []
              }
              isValidResult={Boolean(analysisResult)}
              pipelineLabel={viewerPipelineLabel}
              patientMesh={
                analysisResult?.visualization?.patientMesh ??
                imageAsset?.uploadedPatientMesh ??
                null
              }
              modality={analysisResult?.modality}
              rejectedState={false}
              isLoading={false}
              showOrganSwitcher
              onSelectOrgan={(org) => setViewerOrgan(org)}
            />
          </div>
        )}

        {/* Section 7: Analysis History & Comparison */}
        {route === 'history' && (
          <HistoryView
            entries={history}
            onLoadEntry={handleLoadHistoryEntry}
            onDeleteEntry={handleDeleteHistoryEntry}
            onClearAll={handleClearHistory}
            onStartNewScan={() => navigate('image-analysis')}
          />
        )}

        {/* Section 8: About ANATOX AI */}
        {route === 'about' && <AboutView health={health} />}
      </main>

      <footer className="mt-8 border-t border-slate-800/70 py-4 text-center text-[11px] text-slate-500">
        ANATOX AI · Evidence-linked medical visualization only — not a medical device or clinical diagnosis. Always consult a qualified radiologist or licensed healthcare professional.
      </footer>
    </div>
  );
}
