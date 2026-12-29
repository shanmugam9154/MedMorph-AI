import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { OBJLoader } from 'three/addons/loaders/OBJLoader.js';
import { STLLoader } from 'three/addons/loaders/STLLoader.js';
import type { PatientMeshPayload, Uploaded3DModelMeta, UploadedImageAsset } from '../types/medical';

export type Supported3DFormat = 'glb' | 'gltf' | 'obj' | 'stl';

export function get3DModelFormat(fileName: string): Supported3DFormat | null {
  const lower = fileName.toLowerCase();
  if (lower.endsWith('.glb')) return 'glb';
  if (lower.endsWith('.gltf')) return 'gltf';
  if (lower.endsWith('.obj')) return 'obj';
  if (lower.endsWith('.stl')) return 'stl';
  return null;
}

export function is3DModelFile(fileOrName: File | string): boolean {
  const name = typeof fileOrName === 'string' ? fileOrName : fileOrName.name;
  return get3DModelFormat(name) !== null;
}

export function extractMeshPayloadFromObject3D(
  root: THREE.Object3D,
  fileName: string,
  format: Supported3DFormat,
  maxVertices = 120000
): { payload: PatientMeshPayload; meta: Uploaded3DModelMeta } {
  root.updateMatrixWorld(true);

  const vertices: number[] = [];
  const indices: number[] = [];
  const normals: number[] = [];
  let meshCount = 0;

  const box = new THREE.Box3();
  const vTemp = new THREE.Vector3();
  const nTemp = new THREE.Vector3();
  const normalMat = new THREE.Matrix3();

  root.traverse((obj) => {
    const mesh = obj as THREE.Mesh;
    if (!mesh.isMesh || !mesh.geometry) return;
    meshCount++;

    const geo = mesh.geometry as THREE.BufferGeometry;
    const posAttr = geo.attributes.position;
    if (!posAttr) return;

    if (!geo.attributes.normal) {
      geo.computeVertexNormals();
    }
    const normAttr = geo.attributes.normal;
    normalMat.getNormalMatrix(mesh.matrixWorld);

    const baseVertexOffset = vertices.length / 3;
    const remainingBudget = Math.max(0, maxVertices - baseVertexOffset);
    if (remainingBudget < 3) return;

    const copyCount = Math.min(posAttr.count, remainingBudget);
    for (let i = 0; i < copyCount; i++) {
      vTemp.fromBufferAttribute(posAttr, i).applyMatrix4(mesh.matrixWorld);
      vertices.push(Number(vTemp.x.toFixed(4)), Number(vTemp.y.toFixed(4)), Number(vTemp.z.toFixed(4)));
      box.expandByPoint(vTemp);

      if (normAttr && i < normAttr.count) {
        nTemp.fromBufferAttribute(normAttr, i).applyMatrix3(normalMat).normalize();
        normals.push(Number(nTemp.x.toFixed(4)), Number(nTemp.y.toFixed(4)), Number(nTemp.z.toFixed(4)));
      }
    }

    if (geo.index) {
      const idxArr = geo.index.array;
      for (let i = 0; i + 2 < idxArr.length; i += 3) {
        const a = idxArr[i];
        const b = idxArr[i + 1];
        const c = idxArr[i + 2];
        if (a < copyCount && b < copyCount && c < copyCount) {
          indices.push(baseVertexOffset + a, baseVertexOffset + b, baseVertexOffset + c);
        }
      }
    } else {
      for (let i = 0; i + 2 < copyCount; i += 3) {
        indices.push(baseVertexOffset + i, baseVertexOffset + i + 1, baseVertexOffset + i + 2);
      }
    }
  });

  if (vertices.length < 9 || indices.length < 3) {
    throw new Error('Uploaded 3D file contains no valid triangle mesh geometry.');
  }

  const size = new THREE.Vector3();
  const center = new THREE.Vector3();
  box.getSize(size);
  box.getCenter(center);

  // Remap Three.js viewer axes back into canonical LPS input coordinates
  // so buildPatientSpecificMesh transforms identically without orientation distortion.
  const lpsVertices = new Array<number>(vertices.length);
  const lpsNormals = normals.length === vertices.length ? new Array<number>(normals.length) : undefined;
  for (let i = 0; i < vertices.length; i += 3) {
    lpsVertices[i] = vertices[i];
    lpsVertices[i + 1] = -vertices[i + 2];
    lpsVertices[i + 2] = vertices[i + 1];
    if (lpsNormals) {
      lpsNormals[i] = normals[i];
      lpsNormals[i + 1] = -normals[i + 2];
      lpsNormals[i + 2] = normals[i + 1];
    }
  }

  const cleanLabel = fileName.replace(/\.(glb|gltf|obj|stl)$/i, '').replace(/[_-]+/g, ' ').trim() || 'Uploaded 3D Specimen';
  const payload: PatientMeshPayload = {
    mappingType: 'patient_specific',
    orientation: 'LPS',
    originMm: [box.min.x, -box.max.z, box.min.y],
    spacingMm: [1, 1, 1],
    sliceCount: 1,
    voxelCount: Math.round(vertices.length / 3),
    segmentationEngine: `Uploaded 3D Mesh (${format.toUpperCase()})`,
    organLabel: cleanLabel,
    vertices: lpsVertices,
    indices,
    normals: lpsNormals,
    verticesCount: Math.round(vertices.length / 3),
    facesCount: Math.round(indices.length / 3),
    centroidMm: [center.x, -center.z, center.y],
    bboxMm: {
      min: [box.min.x, -box.max.z, box.min.y],
      max: [box.max.x, -box.min.z, box.max.y],
    },
  };

  const meta: Uploaded3DModelMeta = {
    is3DModel: true,
    format,
    meshCount,
    vertexCount: payload.verticesCount,
    faceCount: payload.facesCount,
    boundingBoxSize: [
      Number(size.x.toFixed(3)),
      Number(size.y.toFixed(3)),
      Number(size.z.toFixed(3)),
    ],
  };

  return { payload, meta };
}

function renderWireframeFallbackPreview(payload: PatientMeshPayload): string {
  const w = 640;
  const h = 480;
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  if (!ctx) return '';

  ctx.fillStyle = '#050810';
  ctx.fillRect(0, 0, w, h);

  const verts = payload.vertices;
  const [cx, cy, cz] = payload.centroidMm;
  const maxSpan = Math.max(
    1e-4,
    payload.bboxMm.max[0] - payload.bboxMm.min[0],
    payload.bboxMm.max[1] - payload.bboxMm.min[1],
    payload.bboxMm.max[2] - payload.bboxMm.min[2]
  );
  const scale = (Math.min(w, h) * 0.72) / maxSpan;

  ctx.fillStyle = '#38bdf8';
  const step = Math.max(3, Math.floor(verts.length / 18000) * 3);
  for (let i = 0; i < verts.length; i += step) {
    const x = w / 2 + (verts[i] - cx) * scale;
    const y = h / 2 - (verts[i + 2] - cz) * scale;
    ctx.fillRect(x, y, 1.5, 1.5);
  }
  return canvas.toDataURL('image/png');
}

function render3DPreviewSnapshot(root: THREE.Object3D, payload: PatientMeshPayload): string {
  const w = 640;
  const h = 480;
  let renderer: THREE.WebGLRenderer | null = null;
  try {
    renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
    renderer.setSize(w, h);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    const scene = new THREE.Scene();
    scene.background = new THREE.Color('#04070e');

    const hemi = new THREE.HemisphereLight(0xeef2f7, 0x0f172a, 1.1);
    const key = new THREE.DirectionalLight(0xfff4e2, 2.2);
    key.position.set(-4, 5, 5);
    const rim = new THREE.DirectionalLight(0x94a3b8, 1.0);
    rim.position.set(4, 2, -4);
    scene.add(hemi, key, rim);

    const previewClone = root.clone(true);
    const box = new THREE.Box3().setFromObject(previewClone);
    const center = new THREE.Vector3();
    const size = new THREE.Vector3();
    box.getCenter(center);
    box.getSize(size);
    const maxDim = Math.max(1e-4, size.x, size.y, size.z);
    const scale = 2.6 / maxDim;
    previewClone.position.sub(center);
    const wrapper = new THREE.Group();
    wrapper.add(previewClone);
    wrapper.scale.setScalar(scale);

    wrapper.traverse((o) => {
      const m = o as THREE.Mesh;
      if (m.isMesh && !m.material) {
        m.material = new THREE.MeshStandardMaterial({
          color: 0xe6dcc8,
          roughness: 0.72,
          metalness: 0.04,
          side: THREE.DoubleSide,
        });
      }
    });
    scene.add(wrapper);

    const camera = new THREE.PerspectiveCamera(40, w / h, 0.1, 100);
    camera.position.set(0.6, 0.5, 4.4);
    camera.lookAt(0, 0, 0);
    renderer.render(scene, camera);
    return renderer.domElement.toDataURL('image/png');
  } catch {
    return renderWireframeFallbackPreview(payload);
  } finally {
    try {
      renderer?.dispose();
      renderer?.forceContextLoss();
    } catch {
      // Ignore cleanup warnings
    }
  }
}

export async function parse3DModelToImageAsset(file: File): Promise<UploadedImageAsset> {
  const format = get3DModelFormat(file.name);
  if (!format) {
    throw new Error('Unsupported 3D model extension. Upload .glb, .gltf, .obj, or .stl.');
  }

  let root: THREE.Object3D;
  if (format === 'glb' || format === 'gltf') {
    const loader = new GLTFLoader();
    const buf = await file.arrayBuffer();
    const gltf = await new Promise<{ scene: THREE.Group }>((resolve, reject) => {
      loader.parse(buf, '', resolve, reject);
    });
    root = gltf.scene;
  } else if (format === 'obj') {
    const loader = new OBJLoader();
    const text = await file.text();
    root = loader.parse(text);
  } else {
    const loader = new STLLoader();
    const buf = await file.arrayBuffer();
    const geo = loader.parse(buf);
    const mat = new THREE.MeshStandardMaterial({
      color: 0xebe2cf,
      roughness: 0.78,
      metalness: 0.02,
      side: THREE.DoubleSide,
    });
    root = new THREE.Mesh(geo, mat);
  }

  const { payload, meta } = extractMeshPayloadFromObject3D(root, file.name, format);
  const dataUrl = render3DPreviewSnapshot(root, payload);
  const base64 = dataUrl.split(',')[1] ?? '';

  return {
    fileName: file.name,
    mimeType: 'image/png',
    dataUrl,
    base64,
    source: 'model3d',
    sizeBytes: file.size,
    width: 640,
    height: 480,
    uploaded3DMeta: meta,
    uploadedPatientMesh: payload,
  };
}
