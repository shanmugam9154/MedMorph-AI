import type { NiftiMetadata, UploadedImageAsset } from '../types/medical';

export function isNiftiFile(fileOrName: File | string): boolean {
  const name = (typeof fileOrName === 'string' ? fileOrName : fileOrName.name).toLowerCase();
  return name.endsWith('.nii') || name.endsWith('.nii.gz');
}

export interface ParsedNiftiVolume {
  meta: NiftiMetadata;
  width: number;
  height: number;
  midSliceUint8: Uint8ClampedArray;
}

const NIFTI_DATATYPES: Record<number, { name: string; bytes: number }> = {
  2: { name: 'UINT8', bytes: 1 },
  4: { name: 'INT16', bytes: 2 },
  8: { name: 'INT32', bytes: 4 },
  16: { name: 'FLOAT32', bytes: 4 },
  64: { name: 'FLOAT64', bytes: 8 },
  256: { name: 'INT8', bytes: 1 },
  512: { name: 'UINT16', bytes: 2 },
  768: { name: 'UINT32', bytes: 4 },
};

async function maybeDecompressGzip(file: File): Promise<ArrayBuffer> {
  const raw = await file.arrayBuffer();
  const bytes = new Uint8Array(raw);
  const isGzipMagic = bytes.length >= 2 && bytes[0] === 0x1f && bytes[1] === 0x8b;
  if (!isGzipMagic && !file.name.toLowerCase().endsWith('.gz')) {
    return raw;
  }
  if (typeof DecompressionStream === 'undefined') {
    throw new Error('This browser does not support native gzip decompression for .nii.gz files.');
  }
  const ds = new DecompressionStream('gzip');
  const stream = new Blob([raw]).stream().pipeThrough(ds);
  return await new Response(stream).arrayBuffer();
}

export function parseNiftiBuffer(buffer: ArrayBuffer): ParsedNiftiVolume {
  if (buffer.byteLength < 352) {
    throw new Error('Invalid NIfTI file: buffer shorter than 348-byte NIfTI-1 header.');
  }
  const view = new DataView(buffer);
  const sizeLE = view.getInt32(0, true);
  const sizeBE = view.getInt32(0, false);

  let littleEndian = true;
  if (sizeLE === 348) {
    littleEndian = true;
  } else if (sizeBE === 348) {
    littleEndian = false;
  } else {
    throw new Error('Unsupported or corrupt NIfTI header (expected NIfTI-1 sizeof_hdr = 348).');
  }

  const magicBytes = new Uint8Array(buffer, 344, 4);
  const magic = String.fromCharCode(...magicBytes).replace(/\0/g, '');
  if (magic && magic !== 'n+1' && magic !== 'ni1') {
    throw new Error(`Unexpected NIfTI magic signature "${magic}".`);
  }

  const ndim = view.getInt16(40, littleEndian);
  if (ndim < 2 || ndim > 7) {
    throw new Error(`Invalid NIfTI dim[0] = ${ndim}.`);
  }

  const dims: number[] = [];
  for (let i = 1; i <= Math.min(4, ndim); i++) {
    dims.push(Math.max(1, view.getInt16(40 + i * 2, littleEndian)));
  }
  const nx = dims[0] || 1;
  const ny = dims[1] || 1;
  const nz = dims[2] || 1;

  const datatypeCode = view.getInt16(70, littleEndian);
  const dtInfo = NIFTI_DATATYPES[datatypeCode];
  if (!dtInfo) {
    throw new Error(`Unsupported NIfTI datatype code ${datatypeCode}.`);
  }

  const pixdim1 = Math.abs(view.getFloat32(80, littleEndian));
  const pixdim2 = Math.abs(view.getFloat32(84, littleEndian));
  const pixdim3 = Math.abs(view.getFloat32(88, littleEndian));
  const calibrationValid = pixdim1 > 0 && pixdim2 > 0 && pixdim3 > 0;
  const voxelSpacingMm: [number, number, number] = [
    Number((pixdim1 > 0 ? pixdim1 : 1).toFixed(4)),
    Number((pixdim2 > 0 ? pixdim2 : 1).toFixed(4)),
    Number((pixdim3 > 0 ? pixdim3 : 1).toFixed(4)),
  ];

  const voxOffsetRaw = Math.floor(view.getFloat32(108, littleEndian));
  const voxOffset = voxOffsetRaw >= 348 && voxOffsetRaw < buffer.byteLength ? voxOffsetRaw : 352;
  const sclSlopeRaw = view.getFloat32(112, littleEndian);
  const sclInterRaw = view.getFloat32(116, littleEndian);
  const sclSlope = Number.isFinite(sclSlopeRaw) && sclSlopeRaw !== 0 ? sclSlopeRaw : 1;
  const sclInter = Number.isFinite(sclInterRaw) ? sclInterRaw : 0;

  const qformCode = view.getInt16(252, littleEndian);
  const sformCode = view.getInt16(254, littleEndian);
  let orientationCode: 'RAS' | 'LPS' | 'UNKNOWN' = 'UNKNOWN';
  if (sformCode > 0) {
    const srowX0 = view.getFloat32(280, littleEndian);
    const srowY1 = view.getFloat32(300, littleEndian);
    if (srowX0 > 0 && srowY1 > 0) orientationCode = 'RAS';
    else if (srowX0 < 0 && srowY1 < 0) orientationCode = 'LPS';
    else orientationCode = 'RAS';
  } else if (qformCode > 0) {
    orientationCode = 'RAS';
  }

  const sliceVoxels = nx * ny;
  const totalVoxels = sliceVoxels * nz;
  const requiredBytes = voxOffset + totalVoxels * dtInfo.bytes;
  if (requiredBytes > buffer.byteLength) {
    throw new Error('Truncated NIfTI voxel payload relative to declared dimensions.');
  }

  const readVoxel = (voxelIdx: number): number => {
    const offset = voxOffset + voxelIdx * dtInfo.bytes;
    let raw = 0;
    switch (datatypeCode) {
      case 2:
        raw = view.getUint8(offset);
        break;
      case 256:
        raw = view.getInt8(offset);
        break;
      case 4:
        raw = view.getInt16(offset, littleEndian);
        break;
      case 512:
        raw = view.getUint16(offset, littleEndian);
        break;
      case 8:
        raw = view.getInt32(offset, littleEndian);
        break;
      case 768:
        raw = view.getUint32(offset, littleEndian);
        break;
      case 16:
        raw = view.getFloat32(offset, littleEndian);
        break;
      case 64:
        raw = view.getFloat64(offset, littleEndian);
        break;
    }
    const scaled = raw * sclSlope + sclInter;
    return Number.isFinite(scaled) ? scaled : 0;
  };

  // Sample stats across volume (strided when large to protect 4 GB RAM laptops)
  const stride = Math.max(1, Math.floor(totalVoxels / 120000));
  let minVal = Infinity;
  let maxVal = -Infinity;
  let sum = 0;
  let count = 0;
  for (let i = 0; i < totalVoxels; i += stride) {
    const v = readVoxel(i);
    if (v < minVal) minVal = v;
    if (v > maxVal) maxVal = v;
    sum += v;
    count++;
  }
  const meanVal = count > 0 ? sum / count : 0;
  let varSum = 0;
  for (let i = 0; i < totalVoxels; i += stride) {
    const v = readVoxel(i);
    varSum += (v - meanVal) ** 2;
  }
  const stdVal = count > 0 ? Math.sqrt(varSum / count) : 0;

  // Render central axial slice with percentile/min-max contrast scaling
  const midZ = Math.floor(nz / 2);
  const sliceStart = midZ * sliceVoxels;
  const sliceVals = new Float32Array(sliceVoxels);
  let sMin = Infinity;
  let sMax = -Infinity;
  for (let i = 0; i < sliceVoxels; i++) {
    const val = readVoxel(sliceStart + i);
    sliceVals[i] = val;
    if (val < sMin) sMin = val;
    if (val > sMax) sMax = val;
  }
  const span = Math.max(1e-6, sMax - sMin);
  const midSliceUint8 = new Uint8ClampedArray(sliceVoxels * 4);
  for (let y = 0; y < ny; y++) {
    const srcRow = (ny - 1 - y) * nx;
    const dstRow = y * nx;
    for (let x = 0; x < nx; x++) {
      const norm = Math.max(0, Math.min(255, Math.round(((sliceVals[srcRow + x] - sMin) / span) * 255)));
      const p = (dstRow + x) * 4;
      midSliceUint8[p] = norm;
      midSliceUint8[p + 1] = norm;
      midSliceUint8[p + 2] = norm;
      midSliceUint8[p + 3] = 255;
    }
  }

  return {
    meta: {
      isNifti: true,
      dims,
      voxelSpacingMm,
      datatypeCode,
      datatypeName: dtInfo.name,
      sliceCount: nz,
      minIntensity: Number((Number.isFinite(minVal) ? minVal : 0).toFixed(4)),
      maxIntensity: Number((Number.isFinite(maxVal) ? maxVal : 0).toFixed(4)),
      meanIntensity: Number(meanVal.toFixed(4)),
      stdIntensity: Number(stdVal.toFixed(4)),
      orientationCode,
      calibrationValid,
    },
    width: nx,
    height: ny,
    midSliceUint8,
  };
}

export async function parseNiftiToImageAsset(file: File): Promise<UploadedImageAsset> {
  const buffer = await maybeDecompressGzip(file);
  const parsed = parseNiftiBuffer(buffer);

  const canvas = document.createElement('canvas');
  canvas.width = parsed.width;
  canvas.height = parsed.height;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('2D canvas unavailable to render NIfTI central slice.');

  const imageData = new ImageData(new Uint8ClampedArray(parsed.midSliceUint8), parsed.width, parsed.height);
  ctx.putImageData(imageData, 0, 0);
  const dataUrl = canvas.toDataURL('image/png');
  const base64 = dataUrl.split(',')[1] ?? '';

  return {
    fileName: file.name,
    mimeType: 'image/png',
    dataUrl,
    base64,
    source: 'nifti',
    sizeBytes: file.size,
    width: parsed.width,
    height: parsed.height,
    niftiMeta: parsed.meta,
  };
}
