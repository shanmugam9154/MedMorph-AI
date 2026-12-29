import dicomParser from 'dicom-parser';
import type {
  DicomMetadata,
  DicomSeriesSlice,
  DicomSeriesSummary,
  UploadedImageAsset,
} from '../types/medical';

function parseFirstNumber(str: string | undefined): number | undefined {
  if (!str) return undefined;
  const first = str.split('\\')[0]?.trim();
  const n = Number(first);
  return Number.isFinite(n) ? n : undefined;
}

export function isDicomFile(file: File): boolean {
  const lower = file.name.toLowerCase();
  return (
    lower.endsWith('.dcm') ||
    lower.endsWith('.dicom') ||
    file.type === 'application/dicom' ||
    file.type === 'application/dicom+json'
  );
}

/**
 * Parses an uncompressed DICOM Part 10 file (Implicit/Explicit VR Little Endian),
 * extracts non-PII technical metadata, and renders the pixel matrix onto an HTML5
 * canvas to produce a PNG preview suitable for Gemini Vision screening.
 */
export async function parseDicomToImageAsset(file: File): Promise<UploadedImageAsset> {
  const arrayBuffer = await file.arrayBuffer();
  const byteArray = new Uint8Array(arrayBuffer);

  let dataSet: dicomParser.DataSet;
  try {
    dataSet = dicomParser.parseDicom(byteArray);
  } catch (err) {
    throw new Error(
      `Unable to parse DICOM structure in "${file.name}". Ensure it is a valid DICOM Part 10 file. (${
        err instanceof Error ? err.message : 'parse error'
      })`
    );
  }

  const rows = dataSet.uint16('x00280010') ?? 0;
  const columns = dataSet.uint16('x00280011') ?? 0;
  const bitsAllocated = dataSet.uint16('x00280100') ?? 8;
  const samplesPerPixel = dataSet.uint16('x00280002') ?? 1;
  const pixelRepresentation = dataSet.uint16('x00280103') ?? 0;
  const photometric = dataSet.string('x00280004') || 'MONOCHROME2';
  const transferSyntax = dataSet.string('x00020010');

  const compressedSyntaxes = new Set([
    '1.2.840.10008.1.2.4.50',
    '1.2.840.10008.1.2.4.51',
    '1.2.840.10008.1.2.4.57',
    '1.2.840.10008.1.2.4.70',
    '1.2.840.10008.1.2.4.80',
    '1.2.840.10008.1.2.4.90',
    '1.2.840.10008.1.2.4.91',
    '1.2.840.10008.1.2.5',
  ]);

  if (transferSyntax && compressedSyntaxes.has(transferSyntax.trim())) {
    throw new Error(
      `Compressed DICOM transfer syntax (${transferSyntax.trim()}) requires the companion Python FastAPI backend (pydicom / pylibjpeg). Export as uncompressed DICOM, PNG, or JPEG for browser preview.`
    );
  }

  const pixelElement = dataSet.elements.x7fe00010;
  if (!pixelElement || rows <= 0 || columns <= 0) {
    throw new Error(
      `DICOM file "${file.name}" does not contain readable uncompressed pixel data (7FE0,0010).`
    );
  }

  const rescaleSlope = parseFirstNumber(dataSet.string('x00281053')) ?? 1;
  const rescaleIntercept = parseFirstNumber(dataSet.string('x00281052')) ?? 0;
  const windowCenter = parseFirstNumber(dataSet.string('x00281050'));
  const windowWidth = parseFirstNumber(dataSet.string('x00281051'));
  const frameCount = parseFirstNumber(dataSet.string('x00280008')) ?? 1;
  const instanceNumber = parseFirstNumber(dataSet.string('x00200013')) ?? 1;
  const sliceLocation = parseFirstNumber(dataSet.string('x00201041'));

  const dicomMeta: DicomMetadata = {
    isDicom: true,
    modality: dataSet.string('x00080060'),
    bodyPartExamined: dataSet.string('x00180015'),
    studyDate: dataSet.string('x00080020'),
    seriesDescription: dataSet.string('x0008103e'),
    rows,
    columns,
    bitsAllocated,
    samplesPerPixel,
    photometricInterpretation: photometric,
    windowCenter,
    windowWidth,
    rescaleSlope,
    rescaleIntercept,
    transferSyntaxUid: transferSyntax,
    pixelSpacing: dataSet.string('x00280030'),
    sliceThickness: dataSet.string('x00180050'),
    instanceNumber,
    sliceLocation,
    frameCount,
  };

  const canvas = document.createElement('canvas');
  canvas.width = columns;
  canvas.height = rows;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('Could not initialize canvas to render DICOM pixels.');

  const imgData = ctx.createImageData(columns, rows);
  const out = imgData.data;
  const numPixels = rows * columns;

  if (samplesPerPixel === 3) {
    const start = pixelElement.dataOffset;
    if (start + numPixels * 3 > byteArray.length) {
      throw new Error('DICOM RGB pixel buffer is truncated.');
    }
    for (let i = 0; i < numPixels; i++) {
      const p = start + i * 3;
      const o = i * 4;
      out[o] = byteArray[p];
      out[o + 1] = byteArray[p + 1];
      out[o + 2] = byteArray[p + 2];
      out[o + 3] = 255;
    }
  } else {
    const values = new Float32Array(numPixels);
    let minVal = Infinity;
    let maxVal = -Infinity;

    if (bitsAllocated === 16) {
      const byteOffset = pixelElement.dataOffset;
      if (byteOffset + numPixels * 2 > byteArray.length) {
        throw new Error('DICOM 16-bit pixel buffer is truncated.');
      }
      const view = new DataView(byteArray.buffer, byteArray.byteOffset + byteOffset, numPixels * 2);
      for (let i = 0; i < numPixels; i++) {
        const raw = pixelRepresentation === 1 ? view.getInt16(i * 2, true) : view.getUint16(i * 2, true);
        const rescaled = raw * rescaleSlope + rescaleIntercept;
        values[i] = rescaled;
        if (rescaled < minVal) minVal = rescaled;
        if (rescaled > maxVal) maxVal = rescaled;
      }
    } else if (bitsAllocated === 8) {
      const byteOffset = pixelElement.dataOffset;
      if (byteOffset + numPixels > byteArray.length) {
        throw new Error('DICOM 8-bit pixel buffer is truncated.');
      }
      for (let i = 0; i < numPixels; i++) {
        const raw = byteArray[byteOffset + i];
        const rescaled = raw * rescaleSlope + rescaleIntercept;
        values[i] = rescaled;
        if (rescaled < minVal) minVal = rescaled;
        if (rescaled > maxVal) maxVal = rescaled;
      }
    } else {
      throw new Error(`Unsupported DICOM bit depth: ${bitsAllocated}-bit.`);
    }

    const wc = windowCenter ?? (minVal + maxVal) / 2;
    const ww = Math.max(1, windowWidth ?? maxVal - minVal);
    const low = wc - ww / 2;
    const invert = photometric.trim().toUpperCase() === 'MONOCHROME1';

    for (let i = 0; i < numPixels; i++) {
      let norm = ((values[i] - low) / ww) * 255;
      if (norm < 0) norm = 0;
      if (norm > 255) norm = 255;
      const g = invert ? 255 - Math.round(norm) : Math.round(norm);
      const o = i * 4;
      out[o] = g;
      out[o + 1] = g;
      out[o + 2] = g;
      out[o + 3] = 255;
    }
  }

  ctx.putImageData(imgData, 0, 0);

  const maxDim = 1600;
  let finalCanvas = canvas;
  if (columns > maxDim || rows > maxDim) {
    const scale = maxDim / Math.max(columns, rows);
    const scaled = document.createElement('canvas');
    scaled.width = Math.round(columns * scale);
    scaled.height = Math.round(rows * scale);
    const sCtx = scaled.getContext('2d');
    if (sCtx) {
      sCtx.drawImage(canvas, 0, 0, scaled.width, scaled.height);
      finalCanvas = scaled;
    }
  }

  const dataUrl = finalCanvas.toDataURL('image/png');
  const base64 = dataUrl.split(',')[1] ?? '';

  return {
    fileName: file.name,
    mimeType: 'image/png',
    dataUrl,
    base64,
    source: 'dicom',
    sizeBytes: file.size,
    width: columns,
    height: rows,
    dicomMeta,
  };
}

/**
 * Parses a multi-slice DICOM series, sorts slices anatomically by SliceLocation or InstanceNumber,
 * and evaluates readiness for volumetric patient-specific 3D mesh reconstruction.
 */
export async function parseDicomSeriesToAsset(files: File[]): Promise<UploadedImageAsset> {
  const maxSlices = 48;
  const subset = files.slice(0, maxSlices);
  const slices: DicomSeriesSlice[] = [];
  let totalBytes = 0;

  for (const f of subset) {
    totalBytes += f.size;
    const asset = await parseDicomToImageAsset(f);
    if (asset.dicomMeta) {
      slices.push({
        fileName: f.name,
        instanceNumber: asset.dicomMeta.instanceNumber ?? slices.length + 1,
        sliceLocation: asset.dicomMeta.sliceLocation,
        dataUrl: asset.dataUrl,
        meta: asset.dicomMeta,
      });
    }
  }

  if (slices.length === 0) {
    throw new Error('No readable DICOM slices were found in the selection.');
  }

  slices.sort((a, b) => {
    if (a.sliceLocation !== undefined && b.sliceLocation !== undefined) {
      return a.sliceLocation - b.sliceLocation;
    }
    return a.instanceNumber - b.instanceNumber;
  });

  const mid = slices[Math.floor(slices.length / 2)];
  const meta = mid.meta;
  const reconstructionReady =
    slices.length >= 16 && Boolean(meta.pixelSpacing) && Boolean(meta.sliceThickness);

  const summary: DicomSeriesSummary = {
    sliceCount: slices.length,
    modality: meta.modality || 'Unknown',
    bodyPartExamined: meta.bodyPartExamined || 'Unspecified',
    pixelSpacing: meta.pixelSpacing,
    sliceThickness: meta.sliceThickness,
    rows: meta.rows,
    columns: meta.columns,
    reconstructionReady,
    reconstructionNote: reconstructionReady
      ? `Calibrated ${slices.length}-slice stack ready for the companion Python FastAPI / SimpleITK / Marching Cubes backend.`
      : `${slices.length}-slice preview loaded. Patient-specific 3D surface reconstruction requires ≥16 calibrated slices with Pixel Spacing and Slice Thickness.`,
    slices,
  };

  return {
    fileName: `${slices.length}-slice DICOM series (${meta.modality || 'DICOM'})`,
    mimeType: 'image/png',
    dataUrl: mid.dataUrl,
    base64: mid.dataUrl.split(',')[1] ?? '',
    source: 'dicom',
    sizeBytes: totalBytes,
    width: meta.columns,
    height: meta.rows,
    dicomMeta: meta,
    dicomSeries: summary,
  };
}

export async function readStandardImageToAsset(
  file: File,
  source: 'upload' | 'camera' = 'upload'
): Promise<UploadedImageAsset> {
  const rawUrl = await new Promise<string>((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(new Error(`Could not read file "${file.name}".`));
    reader.readAsDataURL(file);
  });

  const img = await new Promise<HTMLImageElement>((resolve, reject) => {
    const el = new Image();
    el.onload = () => resolve(el);
    el.onerror = () => reject(new Error(`"${file.name}" is not a readable image file.`));
    el.src = rawUrl;
  });

  const maxDim = 1600;
  const needsResize = img.width > maxDim || img.height > maxDim;
  let dataUrl = rawUrl;
  let mimeType = file.type === 'image/png' ? 'image/png' : 'image/jpeg';

  if (needsResize || (file.type !== 'image/png' && file.type !== 'image/jpeg')) {
    const scale = Math.min(1, maxDim / Math.max(img.width, img.height));
    const canvas = document.createElement('canvas');
    canvas.width = Math.max(1, Math.round(img.width * scale));
    canvas.height = Math.max(1, Math.round(img.height * scale));
    const ctx = canvas.getContext('2d');
    if (ctx) {
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
      mimeType = file.type === 'image/png' ? 'image/png' : 'image/jpeg';
      dataUrl = canvas.toDataURL(mimeType, 0.92);
    }
  }

  const base64 = dataUrl.split(',')[1] ?? '';
  return {
    fileName: file.name,
    mimeType,
    dataUrl,
    base64,
    source,
    sizeBytes: file.size,
    width: img.width,
    height: img.height,
  };
}

export async function createThumbnailDataUrl(dataUrl: string, maxSide = 220): Promise<string> {
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () => {
      const scale = Math.min(1, maxSide / Math.max(img.width, img.height));
      const canvas = document.createElement('canvas');
      canvas.width = Math.max(1, Math.round(img.width * scale));
      canvas.height = Math.max(1, Math.round(img.height * scale));
      const ctx = canvas.getContext('2d');
      if (!ctx) {
        resolve(dataUrl);
        return;
      }
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
      resolve(canvas.toDataURL('image/jpeg', 0.72));
    };
    img.onerror = () => resolve(dataUrl);
    img.src = dataUrl;
  });
}
