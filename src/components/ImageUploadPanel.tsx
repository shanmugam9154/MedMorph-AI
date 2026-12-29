import React, { useRef, useState } from 'react';
import {
  UploadCloud,
  ScanSearch,
  Trash2,
  AlertCircle,
  FileImage,
  Camera,
  Loader2,
  Layers,
} from 'lucide-react';
import type { UploadedImageAsset } from '../types/medical';
import {
  isDicomFile,
  parseDicomSeriesToAsset,
  parseDicomToImageAsset,
  readStandardImageToAsset,
} from '../utils/dicom';
import { isNiftiFile, parseNiftiToImageAsset } from '../utils/nifti';
import { is3DModelFile, parse3DModelToImageAsset } from '../utils/model3d';
import { SAMPLE_SCANS, loadSampleAsAsset, type SampleScanPreset } from '../utils/samples';

interface ImageUploadPanelProps {
  asset: UploadedImageAsset | null;
  onAssetReady: (asset: UploadedImageAsset) => void;
  onClearAsset: () => void;
  onAnalyze: (overrideAsset?: UploadedImageAsset) => void;
  onSwitchToCamera?: () => void;
  isBusy: boolean;
  uploadError: string | null;
  onUploadError: (msg: string | null) => void;
  compact?: boolean;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export const ImageUploadPanel: React.FC<ImageUploadPanelProps> = ({
  asset,
  onAssetReady,
  onClearAsset,
  onAnalyze,
  onSwitchToCamera,
  isBusy,
  uploadError,
  onUploadError,
  compact = false,
}) => {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = useState(false);
  const [parsing, setParsing] = useState(false);
  const [activeSliceIdx, setActiveSliceIdx] = useState(0);
  const [loadingSampleId, setLoadingSampleId] = useState<string | null>(null);

  const handleFiles = async (fileList: FileList | File[]) => {
    const files = Array.from(fileList);
    if (files.length === 0) return;

    onUploadError(null);
    const dicomFiles = files.filter(isDicomFile);

    setParsing(true);
    try {
      if (dicomFiles.length > 1) {
        const seriesAsset = await parseDicomSeriesToAsset(dicomFiles);
        const mid = Math.floor((seriesAsset.dicomSeries?.slices.length ?? 1) / 2);
        setActiveSliceIdx(mid);
        onAssetReady(seriesAsset);
        return;
      }

      const file = files[0];
      const maxBytes = 15 * 1024 * 1024;
      if (file.size > maxBytes) {
        onUploadError('File exceeds 15 MB limit. Upload a smaller image or DICOM file.');
        return;
      }

      const dicom = isDicomFile(file);
      const nifti = isNiftiFile(file);
      const model3d = is3DModelFile(file);
      const lower = file.name.toLowerCase();
      const isStandard =
        file.type === 'image/jpeg' ||
        file.type === 'image/jpg' ||
        file.type === 'image/png' ||
        file.type === 'image/webp' ||
        lower.endsWith('.jpg') ||
        lower.endsWith('.jpeg') ||
        lower.endsWith('.png') ||
        lower.endsWith('.webp');

      if (!dicom && !nifti && !model3d && !isStandard) {
        onUploadError(
          'Unsupported file type. Upload JPG, PNG, WebP, DICOM (.dcm), NIfTI (.nii/.nii.gz), or 3D Mesh (.glb/.gltf/.obj/.stl).'
        );
        return;
      }

      const prepared = dicom
        ? await parseDicomToImageAsset(file)
        : nifti
        ? await parseNiftiToImageAsset(file)
        : model3d
        ? await parse3DModelToImageAsset(file)
        : await readStandardImageToAsset(file, 'upload');
      setActiveSliceIdx(0);
      onAssetReady(prepared);
    } catch (err) {
      onUploadError(err instanceof Error ? err.message : 'Unable to read the selected file(s).');
    } finally {
      setParsing(false);
    }
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragging(false);
    if (e.dataTransfer.files?.length) {
      void handleFiles(e.dataTransfer.files);
    }
  };

  const handleSliceChange = (index: number) => {
    setActiveSliceIdx(index);
    if (!asset?.dicomSeries) return;
    const slice = asset.dicomSeries.slices[index];
    if (!slice) return;
    onAssetReady({
      ...asset,
      dataUrl: slice.dataUrl,
      base64: slice.dataUrl.split(',')[1] ?? '',
      dicomMeta: slice.meta,
    });
  };

  const handleSampleClick = async (sample: SampleScanPreset) => {
    onUploadError(null);
    setLoadingSampleId(sample.id);
    try {
      const sampleAsset = await loadSampleAsAsset(sample);
      onAssetReady(sampleAsset);
      onAnalyze(sampleAsset);
    } catch (err) {
      onUploadError(err instanceof Error ? err.message : 'Could not load sample image.');
    } finally {
      setLoadingSampleId(null);
    }
  };

  const currentSlice = asset?.dicomSeries?.slices[activeSliceIdx];

  return (
    <div className="flex flex-col gap-3">
      <input
        ref={inputRef}
        type="file"
        multiple
        accept=".jpg,.jpeg,.png,.webp,.dcm,.dicom,.nii,.nii.gz,.glb,.gltf,.obj,.stl,image/jpeg,image/png,image/webp,application/dicom"
        className="hidden"
        onChange={(e) => {
          if (e.target.files?.length) void handleFiles(e.target.files);
          e.target.value = '';
        }}
      />

      {asset ? (
        <div className="flex flex-col gap-2.5">
          <div
            className={`relative w-full overflow-hidden rounded-xl border border-slate-700/80 bg-[#050912] ${
              compact ? 'aspect-[4/3]' : 'h-[360px]'
            }`}
          >
            <img
              src={currentSlice ? currentSlice.dataUrl : asset.dataUrl}
              alt={`Preview of ${asset.fileName}`}
              className="h-full w-full object-contain"
            />
            {isBusy && (
              <div className="pointer-events-none absolute inset-0 overflow-hidden bg-cyan-950/20">
                <div className="h-12 w-full bg-gradient-to-b from-cyan-400/40 via-cyan-400/15 to-transparent animate-med-scan" />
              </div>
            )}
          </div>

          {/* Multi-slice DICOM stack scrubber */}
          {asset.dicomSeries && asset.dicomSeries.sliceCount > 1 && (
            <div className="rounded-lg border border-cyan-500/25 bg-cyan-950/15 px-3 py-2">
              <div className="flex items-center justify-between text-[11px] font-mono text-cyan-200 tabular-nums">
                <span className="inline-flex items-center gap-1.5">
                  <Layers className="h-3 w-3" />
                  Slice {activeSliceIdx + 1} / {asset.dicomSeries.sliceCount}
                </span>
                {currentSlice?.sliceLocation !== undefined && (
                  <span className="text-slate-400">z = {currentSlice.sliceLocation.toFixed(1)} mm</span>
                )}
              </div>
              <input
                type="range"
                min={0}
                max={asset.dicomSeries.sliceCount - 1}
                value={activeSliceIdx}
                onChange={(e) => handleSliceChange(Number(e.target.value))}
                className="mt-1.5 w-full accent-cyan-400 cursor-pointer"
                aria-label="DICOM slice selector"
              />
              <p className="mt-1 text-[10px] leading-relaxed text-slate-400">
                {asset.dicomSeries.reconstructionNote}
              </p>
            </div>
          )}

          {/* Unboxed file metadata */}
          <div className="flex items-start justify-between gap-2 text-xs">
            <div className="min-w-0">
              <p className="truncate font-medium text-slate-200">{asset.fileName}</p>
              <div className="mt-0.5 flex flex-wrap items-center gap-x-1.5 text-[11px] font-mono text-slate-400 tabular-nums">
                <span>
                  {asset.dicomMeta
                    ? 'DICOM'
                    : asset.niftiMeta
                    ? 'NIFTI'
                    : asset.uploaded3DMeta
                    ? asset.uploaded3DMeta.format.toUpperCase()
                    : asset.mimeType.replace('image/', '').toUpperCase()}
                </span>
                <span aria-hidden="true">·</span>
                <span>{formatBytes(asset.sizeBytes)}</span>
                {asset.width && asset.height && (
                  <>
                    <span aria-hidden="true">·</span>
                    <span>
                      {asset.width}×{asset.height}
                    </span>
                  </>
                )}
              </div>
            </div>
            <button
              type="button"
              onClick={onClearAsset}
              disabled={isBusy}
              className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-800 hover:text-rose-300 transition-colors disabled:opacity-50"
              aria-label="Remove image"
            >
              <Trash2 className="h-4 w-4" />
            </button>
          </div>

          {/* Parsed DICOM Technical Header (de-identified) */}
          {asset.dicomMeta && (
            <div className="rounded-lg border border-cyan-500/25 bg-cyan-950/15 p-2.5 text-[11px]">
              <p className="font-mono text-[10px] uppercase tracking-wider text-cyan-300">
                De-identified DICOM Header
              </p>
              <dl className="mt-1.5 grid grid-cols-2 gap-x-3 gap-y-1 font-mono text-slate-300 tabular-nums">
                <div>
                  <dt className="text-slate-500">Modality</dt>
                  <dd>{asset.dicomMeta.modality || 'Unspecified'}</dd>
                </div>
                <div>
                  <dt className="text-slate-500">Body Part</dt>
                  <dd>{asset.dicomMeta.bodyPartExamined || 'Unspecified'}</dd>
                </div>
                <div>
                  <dt className="text-slate-500">Bit Depth</dt>
                  <dd>{asset.dicomMeta.bitsAllocated}-bit</dd>
                </div>
                <div>
                  <dt className="text-slate-500">Spacing</dt>
                  <dd className="truncate">{asset.dicomMeta.pixelSpacing || 'UNKNOWN'}</dd>
                </div>
              </dl>
            </div>
          )}

          {/* Parsed NIfTI Volume Header */}
          {asset.niftiMeta && (
            <div className="rounded-lg border border-cyan-500/25 bg-cyan-950/15 p-2.5 text-[11px]">
              <p className="font-mono text-[10px] uppercase tracking-wider text-cyan-300">
                De-identified NIfTI Volume Header
              </p>
              <dl className="mt-1.5 grid grid-cols-2 gap-x-3 gap-y-1 font-mono text-slate-300 tabular-nums">
                <div>
                  <dt className="text-slate-500">Dimensions</dt>
                  <dd>{asset.niftiMeta.dims.join('×')}</dd>
                </div>
                <div>
                  <dt className="text-slate-500">Voxel Spacing</dt>
                  <dd>{asset.niftiMeta.voxelSpacingMm.map((n) => n.toFixed(2)).join('×')} mm</dd>
                </div>
                <div>
                  <dt className="text-slate-500">Datatype</dt>
                  <dd>{asset.niftiMeta.datatypeName}</dd>
                </div>
                <div>
                  <dt className="text-slate-500">Orientation</dt>
                  <dd>{asset.niftiMeta.orientationCode}</dd>
                </div>
              </dl>
            </div>
          )}

          {/* Parsed 3D Mesh Asset Metadata */}
          {asset.uploaded3DMeta && (
            <div className="rounded-lg border border-cyan-500/25 bg-cyan-950/15 p-2.5 text-[11px]">
              <p className="font-mono text-[10px] uppercase tracking-wider text-cyan-300">
                Uploaded 3D Model Geometry
              </p>
              <dl className="mt-1.5 grid grid-cols-2 gap-x-3 gap-y-1 font-mono text-slate-300 tabular-nums">
                <div>
                  <dt className="text-slate-500">Format / Meshes</dt>
                  <dd>{asset.uploaded3DMeta.format.toUpperCase()} ({asset.uploaded3DMeta.meshCount})</dd>
                </div>
                <div>
                  <dt className="text-slate-500">Vertices / Faces</dt>
                  <dd>{asset.uploaded3DMeta.vertexCount.toLocaleString()} / {asset.uploaded3DMeta.faceCount.toLocaleString()}</dd>
                </div>
              </dl>
            </div>
          )}

          {/* Primary Analyze CTA */}
          <div className="flex items-center gap-2 pt-0.5">
            <button
              type="button"
              onClick={() => onAnalyze()}
              disabled={isBusy}
              className="inline-flex flex-1 items-center justify-center gap-2 rounded-lg bg-cyan-500 px-4 py-2.5 text-xs font-semibold text-slate-950 hover:bg-cyan-400 transition-colors disabled:opacity-60"
            >
              {isBusy ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  Validating &amp; Analyzing…
                </>
              ) : (
                <>
                  <ScanSearch className="h-4 w-4" />
                  Analyze Scan
                </>
              )}
            </button>
            <button
              type="button"
              onClick={() => inputRef.current?.click()}
              disabled={isBusy}
              className="rounded-lg border border-slate-700 bg-slate-900/70 px-3 py-2.5 text-xs font-medium text-slate-200 hover:border-cyan-500/50 transition-colors disabled:opacity-50 whitespace-nowrap"
            >
              Replace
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
          onDrop={handleDrop}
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
              ? 'border-cyan-400 bg-cyan-500/10'
              : 'border-slate-700/80 bg-[#070c18]/70 hover:border-cyan-500/50 hover:bg-slate-900/40'
          }`}
        >
          <div className="flex h-10 w-10 items-center justify-center rounded-xl border border-cyan-500/30 bg-cyan-500/10 text-cyan-300">
            {parsing ? (
              <Loader2 className="h-5 w-5 animate-spin" />
            ) : (
              <UploadCloud className="h-5 w-5" />
            )}
          </div>
          <p className="mt-2.5 text-xs font-semibold text-slate-100">
            {parsing ? 'Reading scan / volume / 3D mesh…' : 'Drop medical scan, NIfTI, or 3D mesh'}
          </p>
          <p className="mt-1 text-[11px] text-slate-400">
            JPG, PNG, DICOM (.dcm), NIfTI (.nii/.nii.gz), or .glb/.obj/.stl
          </p>
          <p className="mt-1.5 font-mono text-[10px] text-slate-500">
            Pipeline B · Non-medical images rejected
          </p>
        </div>
      )}

      {onSwitchToCamera && !asset && (
        <button
          type="button"
          onClick={onSwitchToCamera}
          className="inline-flex items-center justify-center gap-2 rounded-lg border border-slate-700/80 bg-slate-900/50 px-3.5 py-2 text-xs font-medium text-slate-200 hover:border-cyan-500/50 hover:text-cyan-200 transition-colors"
        >
          <Camera className="h-3.5 w-3.5" />
          Open Live Camera Scanner
        </button>
      )}

      {uploadError && (
        <div className="flex items-start gap-2 rounded-lg border border-rose-500/35 bg-rose-950/35 p-3 text-xs text-rose-200">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
          <span>{uploadError}</span>
        </div>
      )}

      {/* Sample Diagnostic Scans */}
      <div className="border-t border-slate-800/80 pt-3">
        <div className="flex items-center justify-between gap-2">
          <p className="text-[11px] font-medium text-slate-400">Sample diagnostic scans</p>
          <span className="text-[10px] text-slate-500">Live AI gate</span>
        </div>
        <div className="mt-2 grid grid-cols-3 gap-2">
          {SAMPLE_SCANS.map((sample) => (
            <button
              key={sample.id}
              type="button"
              disabled={isBusy || loadingSampleId !== null}
              onClick={() => void handleSampleClick(sample)}
              className="group overflow-hidden rounded-lg border border-slate-800 bg-slate-950/70 text-left transition-colors hover:border-cyan-500/50 disabled:opacity-60"
            >
              <div className="relative aspect-[4/3] w-full overflow-hidden bg-black">
                <img
                  src={sample.imagePath}
                  alt={sample.title}
                  className="h-full w-full object-cover transition-transform duration-300 group-hover:scale-105"
                />
                {loadingSampleId === sample.id && (
                  <div className="absolute inset-0 flex items-center justify-center bg-slate-950/75">
                    <Loader2 className="h-4 w-4 animate-spin text-cyan-300" />
                  </div>
                )}
              </div>
              <div className="p-1.5">
                <p className="truncate text-[10px] font-medium text-slate-200">{sample.modality}</p>
                <p className="truncate text-[9px] text-slate-500">{sample.region}</p>
              </div>
            </button>
          ))}
        </div>
      </div>

      {!compact && (
        <div className="flex items-start gap-2 rounded-lg bg-slate-900/50 px-3 py-2.5 text-[11px] text-slate-400">
          <FileImage className="mt-0.5 h-3.5 w-3.5 shrink-0 text-cyan-400/80" />
          <span>
            Select multiple uncompressed `.dcm` files to sort a CT/MRI slice stack locally. Patient-specific 3D surface reconstruction requires the companion Python FastAPI / SimpleITK / Marching Cubes backend.
          </span>
        </div>
      )}
    </div>
  );
};
