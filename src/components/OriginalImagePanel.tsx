import React, { useEffect, useState } from 'react';
import { ZoomIn, ZoomOut, RotateCcw, Maximize2, Minimize2, FileText } from 'lucide-react';

interface OriginalImagePanelProps {
  imageUrl?: string | null;
  fileName: string;
  modality?: string;
  sourceLabel?: string;
  dimensions?: { width?: number; height?: number };
  reportTextPreview?: string;
  heightClass?: string;
}

export const OriginalImagePanel: React.FC<OriginalImagePanelProps> = ({
  imageUrl,
  fileName,
  modality,
  sourceLabel,
  dimensions,
  reportTextPreview,
  heightClass = 'h-[460px] lg:h-[520px]',
}) => {
  const viewportRef = React.useRef<HTMLDivElement | null>(null);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [dragging, setDragging] = useState(false);
  const [dragStart, setDragStart] = useState({ x: 0, y: 0 });
  const [isFullscreen, setIsFullscreen] = useState(false);

  const hasImage = Boolean(imageUrl && imageUrl.length > 0);

  useEffect(() => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
  }, [imageUrl, fileName]);

  useEffect(() => {
    const el = viewportRef.current;
    if (!el || !hasImage) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const delta = e.deltaY < 0 ? 0.2 : -0.2;
      setZoom((z) => {
        const next = Math.max(1, Math.min(5, Number((z + delta).toFixed(2))));
        if (next === 1) setPan({ x: 0, y: 0 });
        return next;
      });
    };
    el.addEventListener('wheel', onWheel, { passive: false });
    return () => el.removeEventListener('wheel', onWheel);
  }, [hasImage]);

  useEffect(() => {
    if (!isFullscreen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setIsFullscreen(false);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [isFullscreen]);

  const clampZoom = (next: number) => Math.max(1, Math.min(5, Number(next.toFixed(2))));

  const handleZoomIn = () => setZoom((z) => clampZoom(z + 0.35));
  const handleZoomOut = () => {
    setZoom((z) => {
      const next = clampZoom(z - 0.35);
      if (next === 1) setPan({ x: 0, y: 0 });
      return next;
    });
  };
  const handleReset = () => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (zoom <= 1 || !imageUrl) return;
    setDragging(true);
    setDragStart({ x: e.clientX - pan.x, y: e.clientY - pan.y });
    e.currentTarget.setPointerCapture(e.pointerId);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!dragging || zoom <= 1) return;
    setPan({ x: e.clientX - dragStart.x, y: e.clientY - dragStart.y });
  };

  const handlePointerUp = () => setDragging(false);

  return (
    <div
      className={
        isFullscreen
          ? 'fixed inset-0 z-50 flex h-screen w-screen flex-col bg-[#050912]'
          : `relative flex w-full flex-col overflow-hidden rounded-xl border border-slate-800/80 bg-[#050912] ${heightClass}`
      }
    >
      {/* Top-Left Metadata Overlay */}
      <div className="flex items-center justify-between gap-2 border-b border-slate-800/80 bg-[#070d1a] px-3.5 py-2.5">
        <div className="min-w-0">
          <p className="truncate text-sm font-semibold text-slate-100" title={fileName}>
            {fileName}
          </p>
          <div className="mt-0.5 flex flex-wrap items-center gap-x-2 text-[11px] text-slate-400">
            <span>{modality || 'Pending Modality'}</span>
            {sourceLabel && (
              <>
                <span aria-hidden="true">·</span>
                <span className="capitalize">{sourceLabel}</span>
              </>
            )}
            {dimensions?.width && dimensions?.height && (
              <>
                <span aria-hidden="true">·</span>
                <span className="font-mono tabular-nums">
                  {dimensions.width}×{dimensions.height}px
                </span>
              </>
            )}
          </div>
        </div>

        {/* Controls */}
        <div className="flex items-center gap-1 rounded-lg border border-slate-800 bg-slate-950/75 p-1 shrink-0">
          {hasImage && (
            <>
              <button
                type="button"
                onClick={handleZoomIn}
                className="rounded p-1.5 text-slate-300 hover:bg-slate-800 hover:text-cyan-300 transition-colors"
                aria-label="Zoom in original image"
                title="Zoom in"
              >
                <ZoomIn className="h-4 w-4" />
              </button>
              <button
                type="button"
                onClick={handleZoomOut}
                className="rounded p-1.5 text-slate-300 hover:bg-slate-800 hover:text-cyan-300 transition-colors"
                aria-label="Zoom out original image"
                title="Zoom out"
              >
                <ZoomOut className="h-4 w-4" />
              </button>
              <button
                type="button"
                onClick={handleReset}
                className="rounded p-1.5 text-slate-300 hover:bg-slate-800 hover:text-cyan-300 transition-colors"
                aria-label="Reset image zoom"
                title="Reset zoom"
              >
                <RotateCcw className="h-4 w-4" />
              </button>
            </>
          )}
          <button
            type="button"
            onClick={() => setIsFullscreen((v) => !v)}
            className="rounded p-1.5 text-slate-300 hover:bg-slate-800 hover:text-cyan-300 transition-colors"
            aria-label={isFullscreen ? 'Exit fullscreen' : 'Fullscreen original image'}
            title={isFullscreen ? 'Exit fullscreen' : 'Fullscreen'}
          >
            {isFullscreen ? <Minimize2 className="h-4 w-4" /> : <Maximize2 className="h-4 w-4" />}
          </button>
        </div>
      </div>

      {/* Content Area — Preserves exact user-uploaded or camera-captured image */}
      <div
        ref={viewportRef}
        className={`relative flex flex-1 items-center justify-center overflow-hidden bg-black ${
          hasImage && zoom > 1 ? 'cursor-grab active:cursor-grabbing' : ''
        }`}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerUp}
      >
        {hasImage ? (
          <img
            src={imageUrl!}
            alt={`Original medical input: ${fileName}`}
            draggable={false}
            style={{
              transform: `translate3d(${pan.x}px, ${pan.y}px, 0) scale(${zoom})`,
              transformOrigin: 'center center',
            }}
            className="max-h-full max-w-full select-none object-contain transition-transform duration-75"
          />
        ) : (
          <div className="flex h-full w-full flex-col overflow-hidden bg-[#060c18] p-5">
            <div className="mb-3 flex items-center gap-2 text-violet-300">
              <FileText className="h-5 w-5 shrink-0" />
              <span className="text-xs font-semibold uppercase tracking-wide">
                Original Source Report Document (Text / PDF)
              </span>
            </div>
            <div className="flex-1 overflow-y-auto rounded-lg border border-slate-800 bg-slate-950/70 p-4 font-mono text-xs leading-relaxed text-slate-300 whitespace-pre-wrap med-scrollbar">
              {reportTextPreview
                ? reportTextPreview
                : 'No raster image preview available for this PDF/text report. Extracted findings and verbatim source quotes are linked below.'}
            </div>
          </div>
        )}

        {hasImage && zoom > 1 && (
          <div className="pointer-events-none absolute bottom-3 left-3 rounded bg-slate-950/85 border border-slate-700 px-2.5 py-1 font-mono text-[11px] text-cyan-200 tabular-nums">
            {Math.round(zoom * 100)}%
          </div>
        )}

        {hasImage && (
          <div className="pointer-events-none absolute bottom-3 right-3 rounded bg-slate-950/85 border border-slate-800 px-2.5 py-1 text-[10px] text-slate-400">
            Preserved original upload · Scroll or click + to zoom
          </div>
        )}
      </div>
    </div>
  );
};
