import React, { useEffect, useRef, useState, useCallback } from 'react';
import { Camera, SwitchCamera, RotateCcw, Sparkles, VideoOff, AlertCircle } from 'lucide-react';
import type { UploadedImageAsset } from '../types/medical';

interface CameraCaptureProps {
  onCapture: (asset: UploadedImageAsset, autoAnalyze?: boolean) => void;
  compact?: boolean;
  isBusy?: boolean;
}

export const CameraCapture: React.FC<CameraCaptureProps> = ({
  onCapture,
  compact = false,
  isBusy = false,
}) => {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);

  const [streaming, setStreaming] = useState(false);
  const [facingMode, setFacingMode] = useState<'environment' | 'user'>('environment');
  const [capturedUrl, setCapturedUrl] = useState<string | null>(null);
  const [capturedDimensions, setCapturedDimensions] = useState<{ w: number; h: number } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [starting, setStarting] = useState(false);

  const stopStream = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setStreaming(false);
  }, []);

  const startCamera = useCallback(
    async (mode: 'environment' | 'user') => {
      stopStream();
      setError(null);
      setStarting(true);

      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        setError('Live camera API is not supported in this browser. Please use Image Upload instead.');
        setStarting(false);
        return;
      }

      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: {
            facingMode: { ideal: mode },
            width: { ideal: 1280 },
            height: { ideal: 960 },
          },
          audio: false,
        });
        streamRef.current = stream;
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          await videoRef.current.play();
        }
        setStreaming(true);
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        if (/Permission|NotAllowed/i.test(msg)) {
          setError('Camera permission was denied. Allow camera access in your browser settings or upload an image file.');
        } else if (/NotFound|DevicesNotFound/i.test(msg)) {
          setError('No camera device was detected on this system.');
        } else {
          setError(`Unable to start camera: ${msg}`);
        }
      } finally {
        setStarting(false);
      }
    },
    [stopStream]
  );

  useEffect(() => {
    return () => {
      stopStream();
    };
  }, [stopStream]);

  const handleCaptureFrame = () => {
    const video = videoRef.current;
    if (!video || !streaming) return;
    const width = video.videoWidth || 1280;
    const height = video.videoHeight || 960;
    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.drawImage(video, 0, 0, width, height);
    const dataUrl = canvas.toDataURL('image/jpeg', 0.92);
    setCapturedUrl(dataUrl);
    setCapturedDimensions({ w: width, h: height });
    stopStream();
  };

  const handleSwitchCamera = () => {
    const next = facingMode === 'environment' ? 'user' : 'environment';
    setFacingMode(next);
    if (streaming) {
      void startCamera(next);
    }
  };

  const handleUseCapture = (analyzeNow: boolean) => {
    if (!capturedUrl) return;
    const base64 = capturedUrl.split(',')[1] ?? '';
    const approxBytes = Math.round((base64.length * 3) / 4);
    onCapture(
      {
        fileName: `camera-scan-${new Date().toISOString().replace(/[:.]/g, '-')}.jpg`,
        mimeType: 'image/jpeg',
        dataUrl: capturedUrl,
        base64,
        source: 'camera',
        sizeBytes: approxBytes,
        width: capturedDimensions?.w,
        height: capturedDimensions?.h,
      },
      analyzeNow
    );
  };

  const handleRetake = () => {
    setCapturedUrl(null);
    setCapturedDimensions(null);
    void startCamera(facingMode);
  };

  return (
    <div className="flex flex-col gap-3">
      <div
        className={`relative w-full overflow-hidden rounded-xl border border-slate-800 bg-[#050912] ${
          compact ? 'aspect-[4/3]' : 'aspect-[16/10] max-h-[520px]'
        }`}
      >
        {capturedUrl ? (
          <img
            src={capturedUrl}
            alt="Captured scan preview"
            className="h-full w-full object-contain bg-black"
          />
        ) : (
          <video
            ref={videoRef}
            playsInline
            muted
            className={`h-full w-full object-cover ${streaming ? 'opacity-100' : 'opacity-0'}`}
          />
        )}

        {!streaming && !capturedUrl && (
          <div className="absolute inset-0 flex flex-col items-center justify-center p-6 text-center">
            <div className="flex h-12 w-12 items-center justify-center rounded-xl border border-cyan-500/30 bg-cyan-500/10 text-cyan-300">
              {error ? <VideoOff className="h-6 w-6 text-rose-400" /> : <Camera className="h-6 w-6" />}
            </div>
            <p className="mt-3 text-sm font-medium text-slate-200">
              {starting ? 'Requesting camera permission…' : 'Live Camera Scan Capture'}
            </p>
            <p className="mt-1 max-w-xs text-xs text-slate-400">
              Position a medical scan, film X-ray, or lightbox screen evenly inside the frame and avoid harsh glare.
            </p>
            <button
              type="button"
              onClick={() => void startCamera(facingMode)}
              disabled={starting}
              className="mt-4 inline-flex items-center gap-2 rounded-lg bg-cyan-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-cyan-400 transition-colors disabled:opacity-60"
            >
              <Camera className="h-4 w-4" />
              {starting ? 'Starting Camera…' : 'Enable Live Camera'}
            </button>
          </div>
        )}

        {/* Framing guide reticle while live */}
        {streaming && !capturedUrl && (
          <div className="pointer-events-none absolute inset-6 rounded-lg border border-cyan-400/35">
            <div className="absolute left-0 top-0 h-5 w-5 border-l-2 border-t-2 border-cyan-400" />
            <div className="absolute right-0 top-0 h-5 w-5 border-r-2 border-t-2 border-cyan-400" />
            <div className="absolute bottom-0 left-0 h-5 w-5 border-b-2 border-l-2 border-cyan-400" />
            <div className="absolute bottom-0 right-0 h-5 w-5 border-b-2 border-r-2 border-cyan-400" />
          </div>
        )}
      </div>

      {error && (
        <div className="flex items-start gap-2 rounded-lg border border-rose-500/35 bg-rose-950/35 p-3 text-xs text-rose-200">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
          <span>{error}</span>
        </div>
      )}

      {/* Action Buttons */}
      <div className="flex flex-wrap items-center gap-2">
        {streaming && !capturedUrl && (
          <>
            <button
              type="button"
              onClick={handleCaptureFrame}
              className="inline-flex flex-1 items-center justify-center gap-2 rounded-lg bg-cyan-500 px-4 py-2.5 text-xs font-semibold text-slate-950 hover:bg-cyan-400 transition-colors"
            >
              <Camera className="h-4 w-4" />
              Capture Image
            </button>
            <button
              type="button"
              onClick={handleSwitchCamera}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900/70 px-3 py-2.5 text-xs font-medium text-slate-200 hover:border-cyan-500/50 hover:text-cyan-200 transition-colors"
              title="Switch camera"
            >
              <SwitchCamera className="h-4 w-4" />
              Switch
            </button>
            <button
              type="button"
              onClick={stopStream}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900/70 px-3 py-2.5 text-xs font-medium text-slate-300 hover:border-slate-500 transition-colors"
            >
              Stop
            </button>
          </>
        )}

        {capturedUrl && (
          <>
            <button
              type="button"
              onClick={() => handleUseCapture(true)}
              disabled={isBusy}
              className="inline-flex flex-1 items-center justify-center gap-2 rounded-lg bg-cyan-500 px-4 py-2.5 text-xs font-semibold text-slate-950 hover:bg-cyan-400 transition-colors disabled:opacity-60"
            >
              <Sparkles className="h-4 w-4" />
              {isBusy ? 'Analyzing…' : 'Analyze Captured Image'}
            </button>
            <button
              type="button"
              onClick={handleRetake}
              disabled={isBusy}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900/70 px-3.5 py-2.5 text-xs font-medium text-slate-200 hover:border-cyan-500/50 transition-colors"
            >
              <RotateCcw className="h-4 w-4" />
              Retake
            </button>
          </>
        )}
      </div>
    </div>
  );
};
