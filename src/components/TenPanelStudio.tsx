import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import * as THREE from 'three';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import {
  AlertTriangle,
  ChevronLeft,
  ChevronRight,
  Download,
  Eye,
  EyeOff,
  Maximize2,
  RefreshCw,
  Ruler,
  X,
} from 'lucide-react';
import type {
  AbnormalityFinding,
  OrganKey,
  PatientMeshPayload,
  UncertaintyAlgorithmId,
  UncertaintyAnalysisResponse,
} from '../types/medical';
import { createAnatomicalTextures } from '../three/anatomicalTextures';
import {
  buildAnatomicalOrgan,
  ORGAN_CATALOG,
  type BuiltOrganModel,
} from '../three/anatomicalModels';

interface PanelSpec {
  id: number;
  code: string;
  title: string;
  subtitle: string;
  mode: 'solid' | 'xray' | 'slice';
  showAnteriorRL?: boolean;
  explodedFragments?: boolean;
  explanatoryOnly?: boolean;
  cameraPos: (focus: THREE.Vector3, radius: number, orient: string, laterality?: string) => THREE.Vector3;
  cameraTarget: (focus: THREE.Vector3, center: THREE.Vector3) => THREE.Vector3;
  slicePlane?: (focus: THREE.Vector3, organKey: OrganKey) => THREE.Plane;
}

interface RenderedPanel {
  spec: PanelSpec;
  dataUrl: string;
}

interface TenPanelStudioProps {
  organKey: OrganKey;
  abnormalities: AbnormalityFinding[];
  analysisId: string;
  modality: string;
  suspectedCondition: string;
  laterality?: string;
  viewOrientation?: string;
  mappingType?: string;
  mirroredTemplate?: boolean;
  lowCorrespondence?: boolean;
  correspondenceMessage?: string | null;
  patientMesh?: PatientMeshPayload | null;
  uncertaintyResult?: UncertaintyAnalysisResponse | null;
  showUncertainty?: boolean;
  onToggleUncertainty?: (show: boolean) => void;
  uncertaintyAlgorithm?: UncertaintyAlgorithmId;
  uncertaintyOpacity?: number;
}

function getDocumentedSize(abnormalities: AbnormalityFinding[]): string | null {
  for (const ab of abnormalities) {
    const raw = (ab.estimatedSize || '').trim();
    if (
      raw &&
      raw.toUpperCase() !== 'UNKNOWN' &&
      !raw.toLowerCase().includes('requires') &&
      !raw.toLowerCase().includes('not specified')
    ) {
      return raw;
    }
  }
  return null;
}

function getDefaultOrganFocus(organKey: OrganKey): THREE.Vector3 {
  switch (organKey) {
    case 'wrist':
      return new THREE.Vector3(-0.24, -0.10, 0.04);
    case 'kidney':
      return new THREE.Vector3(0.0, -0.15, 0.12);
    case 'lungs':
      return new THREE.Vector3(0.0, 0.05, 0.12);
    case 'brain':
      return new THREE.Vector3(0.0, 0.18, 0.15);
    case 'heart':
      return new THREE.Vector3(0.05, -0.05, 0.16);
    case 'liver':
      return new THREE.Vector3(-0.2, 0.05, 0.14);
    case 'spine':
      return new THREE.Vector3(0.0, 0.0, 0.08);
    case 'bone':
      return new THREE.Vector3(0.0, 0.25, 0.08);
    default:
      return new THREE.Vector3(0, 0, 0);
  }
}

const PANEL_SPECS: PanelSpec[] = [
  {
    id: 1,
    code: 'PANEL 01',
    title: 'Full Anatomical View',
    subtitle: 'Primary anterior survey',
    mode: 'solid',
    showAnteriorRL: true,
    cameraPos: (_focus, r) => new THREE.Vector3(0.15, 0.18, Math.max(4.6, r * 2.55)),
    cameraTarget: (_focus, c) => c.clone(),
  },
  {
    id: 2,
    code: 'PANEL 02',
    title: 'Anatomical Region View',
    subtitle: 'Medium regional framing',
    mode: 'solid',
    showAnteriorRL: true,
    cameraPos: (focus, r) =>
      new THREE.Vector3(focus.x + 0.35, focus.y + 0.25, Math.max(2.9, r * 1.62)),
    cameraTarget: (focus) => focus.clone().lerp(new THREE.Vector3(0, 0, 0), 0.35),
  },
  {
    id: 3,
    code: 'PANEL 03',
    title: 'Abnormality Close-Up',
    subtitle: 'Anterior target zoom',
    mode: 'solid',
    showAnteriorRL: true,
    cameraPos: (focus) => new THREE.Vector3(focus.x + 0.12, focus.y + 0.08, focus.z + 1.82),
    cameraTarget: (focus) => focus.clone(),
  },
  {
    id: 4,
    code: 'PANEL 04',
    title: 'Anatomical Detail View',
    subtitle: 'Lateral oblique context',
    mode: 'solid',
    cameraPos: (focus) => new THREE.Vector3(focus.x - 1.95, focus.y + 0.42, focus.z + 1.55),
    cameraTarget: (focus) => focus.clone().lerp(new THREE.Vector3(0, 0, 0), 0.25),
  },
  {
    id: 5,
    code: 'PANEL 05',
    title: 'High-Magnification View',
    subtitle: 'Macro structure inspection',
    mode: 'solid',
    cameraPos: (focus) => new THREE.Vector3(focus.x + 0.06, focus.y - 0.04, focus.z + 1.24),
    cameraTarget: (focus) => focus.clone(),
  },
  {
    id: 6,
    code: 'PANEL 06',
    title: 'Second Close-Up View',
    subtitle: 'Opposite oblique macro',
    mode: 'solid',
    cameraPos: (focus) => new THREE.Vector3(focus.x + 1.28, focus.y + 0.36, focus.z + 1.08),
    cameraTarget: (focus) => focus.clone(),
  },
  {
    id: 7,
    code: 'PANEL 07',
    title: 'Pathology Detail',
    subtitle: 'X-ray translucent shell',
    mode: 'xray',
    showAnteriorRL: true,
    cameraPos: (focus, r) =>
      new THREE.Vector3(focus.x + 0.22, focus.y + 0.16, Math.max(2.35, r * 1.28)),
    cameraTarget: (focus) => focus.clone().lerp(new THREE.Vector3(0, 0, 0), 0.25),
  },
  {
    id: 8,
    code: 'PANEL 08',
    title: 'Internal Structure View',
    subtitle: 'Illustrative cross-section',
    mode: 'slice',
    showAnteriorRL: true,
    cameraPos: (focus, r) =>
      new THREE.Vector3(focus.x + 0.18, focus.y + 0.14, Math.max(2.25, r * 1.22)),
    cameraTarget: (focus) => focus.clone(),
    slicePlane: (focus, organKey) => {
      // Slice coronally right through the focus landmark so internal core/pyramids/trabeculae appear
      const planeZ = organKey === 'wrist' ? focus.z - 0.02 : focus.z;
      return new THREE.Plane(new THREE.Vector3(0, 0, -1), planeZ);
    },
  },
  {
    id: 9,
    code: 'PANEL 09',
    title: 'Angled 3D View',
    subtitle: 'Posterior-oblique 3/4 view',
    mode: 'solid',
    cameraPos: (_focus, r) => new THREE.Vector3(-1.85, 1.45, -Math.max(3.6, r * 1.95)),
    cameraTarget: (_focus, c) => c.clone(),
  },
  {
    id: 10,
    code: 'PANEL 10',
    title: 'Final Detailed View',
    subtitle: 'Hero elevated close-up',
    mode: 'solid',
    cameraPos: (focus) => new THREE.Vector3(focus.x - 0.62, focus.y + 0.58, focus.z + 1.52),
    cameraTarget: (focus) => focus.clone(),
  },
];

const FRACTURE_PANEL_SPECS: PanelSpec[] = [
  {
    id: 1,
    code: 'PANEL 01',
    title: 'Complete Anatomical View',
    subtitle: 'Full intact & injured anatomy',
    mode: 'solid',
    showAnteriorRL: true,
    cameraPos: (_focus, r) => new THREE.Vector3(0.15, 0.18, Math.max(4.6, r * 2.55)),
    cameraTarget: (_focus, c) => c.clone(),
  },
  {
    id: 2,
    code: 'PANEL 02',
    title: 'Fracture-Region Close-Up',
    subtitle: 'Targeted fracture surface zoom',
    mode: 'solid',
    showAnteriorRL: true,
    cameraPos: (focus) => new THREE.Vector3(focus.x + 0.18, focus.y + 0.14, focus.z + 1.65),
    cameraTarget: (focus) => focus.clone(),
  },
  {
    id: 3,
    code: 'PANEL 03',
    title: 'Anterior View',
    subtitle: 'Palmar / coronal alignment',
    mode: 'solid',
    showAnteriorRL: true,
    cameraPos: (focus) => new THREE.Vector3(focus.x, focus.y + 0.04, focus.z + 2.35),
    cameraTarget: (focus) => focus.clone(),
  },
  {
    id: 4,
    code: 'PANEL 04',
    title: 'Posterior View',
    subtitle: 'Dorsal cortex & tilt check',
    mode: 'solid',
    cameraPos: (focus) => new THREE.Vector3(focus.x, focus.y + 0.04, focus.z - 2.35),
    cameraTarget: (focus) => focus.clone(),
  },
  {
    id: 5,
    code: 'PANEL 05',
    title: 'Lateral View',
    subtitle: 'Radial / lateral sagittal profile',
    mode: 'solid',
    cameraPos: (focus, _r, _o, lat) => {
      const s = (lat || '').toLowerCase() === 'left' ? -1 : 1;
      return new THREE.Vector3(focus.x + s * -2.25, focus.y + 0.10, focus.z + 0.15);
    },
    cameraTarget: (focus) => focus.clone(),
  },
  {
    id: 6,
    code: 'PANEL 06',
    title: 'Medial View',
    subtitle: 'Ulnar / medial profile',
    mode: 'solid',
    cameraPos: (focus, _r, _o, lat) => {
      const s = (lat || '').toLowerCase() === 'left' ? -1 : 1;
      return new THREE.Vector3(focus.x + s * 2.25, focus.y + 0.10, focus.z + 0.15);
    },
    cameraTarget: (focus) => focus.clone(),
  },
  {
    id: 7,
    code: 'PANEL 07',
    title: 'Oblique View',
    subtitle: '3/4 cortical fissure survey',
    mode: 'solid',
    cameraPos: (focus) => new THREE.Vector3(focus.x - 1.35, focus.y + 0.48, focus.z + 1.58),
    cameraTarget: (focus) => focus.clone(),
  },
  {
    id: 8,
    code: 'PANEL 08',
    title: 'Exploded Fragment View',
    subtitle: 'Explanatory (not real displacement)',
    mode: 'solid',
    explodedFragments: true,
    explanatoryOnly: true,
    cameraPos: (focus) => new THREE.Vector3(focus.x + 0.52, focus.y + 0.34, focus.z + 2.28),
    cameraTarget: (focus) => focus.clone(),
  },
  {
    id: 9,
    code: 'PANEL 09',
    title: 'Cross-Sectional Fracture View',
    subtitle: 'Cancellous core & cortical wall',
    mode: 'slice',
    showAnteriorRL: true,
    cameraPos: (focus, r) => new THREE.Vector3(focus.x + 0.20, focus.y + 0.12, Math.max(2.05, r * 1.15)),
    cameraTarget: (focus) => focus.clone(),
    slicePlane: (focus, organKey) => {
      const planeZ = organKey === 'wrist' ? focus.z - 0.02 : focus.z;
      return new THREE.Plane(new THREE.Vector3(0, 0, -1), planeZ);
    },
  },
  {
    id: 10,
    code: 'PANEL 10',
    title: 'Detailed Fragment Alignment View',
    subtitle: 'High-mag articular congruence',
    mode: 'solid',
    showAnteriorRL: true,
    cameraPos: (focus) => new THREE.Vector3(focus.x + 0.28, focus.y + 0.38, focus.z + 1.36),
    cameraTarget: (focus) => focus.clone(),
  },
];

function applyShellOpacity(built: BuiltOrganModel, xray: boolean) {
  built.shellMaterials.forEach(({ mat, baseOpacity }) => {
    if (xray) {
      mat.transparent = true;
      mat.opacity = Math.min(baseOpacity, 0.24);
      mat.depthWrite = false;
    } else {
      mat.transparent = baseOpacity < 0.99;
      mat.opacity = baseOpacity;
      mat.depthWrite = baseOpacity >= 0.45;
    }
    mat.needsUpdate = true;
  });
}

function disposeBuiltModel(built: BuiltOrganModel | null, holder: THREE.Group) {
  if (!built) return;
  holder.remove(built.group);
  built.disposables.forEach((d) => {
    try {
      d.dispose();
    } catch {
      // Ignore disposal warnings
    }
  });
}

function downloadDataUrl(dataUrl: string, fileName: string) {
  const link = document.createElement('a');
  link.href = dataUrl;
  link.download = fileName;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
}

function loadImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('Failed to load rendered panel image'));
    img.src = src;
  });
}

export const TenPanelStudio: React.FC<TenPanelStudioProps> = ({
  organKey,
  abnormalities,
  analysisId,
  modality,
  suspectedCondition,
  laterality,
  viewOrientation = 'Anterior / Coronal',
  mappingType = 'illustrative',
  mirroredTemplate = false,
  lowCorrespondence = false,
  correspondenceMessage,
  patientMesh = null,
  uncertaintyResult = null,
  showUncertainty: controlledShowUncertainty,
  onToggleUncertainty,
  uncertaintyAlgorithm = 'A10',
  uncertaintyOpacity = 0.65,
}) => {
  const [panels, setPanels] = useState<RenderedPanel[]>([]);
  const [isRendering, setIsRendering] = useState<boolean>(false);
  const [renderError, setRenderError] = useState<string | null>(null);
  const [showMarkers, setShowMarkers] = useState<boolean>(true);
  const [internalShowUncertainty, setInternalShowUncertainty] = useState<boolean>(false);
  const [showMeasurements, setShowMeasurements] = useState<boolean>(true);
  const [activeIndex, setActiveIndex] = useState<number | null>(null);
  const [isExportingSheet, setIsExportingSheet] = useState<boolean>(false);
  const [renderTrigger, setRenderTrigger] = useState<number>(0);

  const showUncertainty = controlledShowUncertainty ?? internalShowUncertainty;
  const setShowUncertainty = (next: boolean) => {
    setInternalShowUncertainty(next);
    onToggleUncertainty?.(next);
  };

  const canvasCacheRef = useRef<string | null>(null);
  const catalogInfo = ORGAN_CATALOG[organKey] ?? ORGAN_CATALOG.lungs;
  const documentedSize = useMemo(() => getDocumentedSize(abnormalities), [abnormalities]);
  const isBlocked = organKey === 'unknown' || lowCorrespondence;
  const isIllustrative = mappingType !== 'patient_specific';
  const hasFractureWorkflow = useMemo(
    () =>
      (patientMesh?.fragments?.length ?? 0) > 1 ||
      abnormalities.some(
        (a) =>
          a.locationKnown !== false &&
          (a.markerType === 'fracture' ||
            /\b(fracture|colles|smith|fissure|break|comminuted)\b/i.test(
              `${a.name} ${a.locationDescription}`
            ))
      ),
    [abnormalities, patientMesh]
  );
  const activeSpecs = useMemo(
    () => (hasFractureWorkflow ? FRACTURE_PANEL_SPECS : PANEL_SPECS),
    [hasFractureWorkflow]
  );

  // Close/navigate fullscreen lightbox with keyboard
  useEffect(() => {
    if (activeIndex === null) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setActiveIndex(null);
      if (e.key === 'ArrowRight') {
        setActiveIndex((prev) => (prev === null ? null : (prev + 1) % activeSpecs.length));
      }
      if (e.key === 'ArrowLeft') {
        setActiveIndex((prev) =>
          prev === null ? null : (prev - 1 + activeSpecs.length) % activeSpecs.length
        );
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [activeIndex, activeSpecs.length]);

  // Single-context sequential offscreen Three.js 10-panel capture
  useEffect(() => {
    if (isBlocked) {
      setPanels([]);
      setIsRendering(false);
      setRenderError(null);
      return;
    }

    let cancelled = false;
    setIsRendering(true);
    setRenderError(null);

    const timer = window.setTimeout(() => {
      if (cancelled) return;

      const W = 640;
      const H = 420;
      let renderer: THREE.WebGLRenderer | null = null;
      let pmrem: THREE.PMREMGenerator | null = null;
      let envTex: THREE.Texture | null = null;
      let textures: ReturnType<typeof createAnatomicalTextures> | null = null;
      let builtCurrent: BuiltOrganModel | null = null;
      const holder = new THREE.Group();

      try {
        renderer = new THREE.WebGLRenderer({
          antialias: true,
          preserveDrawingBuffer: true,
          powerPreference: 'high-performance',
        });
        renderer.setSize(W, H);
        renderer.setPixelRatio(1);
        renderer.outputColorSpace = THREE.SRGBColorSpace;
        renderer.toneMapping = THREE.ACESFilmicToneMapping;
        renderer.toneMappingExposure = 1.06;
        renderer.shadowMap.enabled = true;
        renderer.shadowMap.type = THREE.PCFShadowMap;
        renderer.localClippingEnabled = true;

        const scene = new THREE.Scene();
        scene.background = new THREE.Color('#030508');
        scene.fog = new THREE.FogExp2('#030508', 0.032);

        pmrem = new THREE.PMREMGenerator(renderer);
        envTex = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
        scene.environment = envTex;

        const camera = new THREE.PerspectiveCamera(38, W / H, 0.1, 100);

        // Calibrated 3-point neutral studio lighting matching main viewer
        const hemi = new THREE.HemisphereLight(0xeef2f7, 0x0f172a, 0.90);
        scene.add(hemi);

        const keyLight = new THREE.DirectionalLight(0xfff4e2, 2.45);
        keyLight.position.set(-4.5, 6.2, 5.2);
        keyLight.castShadow = true;
        keyLight.shadow.mapSize.set(1024, 1024);
        keyLight.shadow.bias = -0.0004;
        keyLight.shadow.normalBias = 0.018;
        scene.add(keyLight);

        const rimLight = new THREE.DirectionalLight(0xcbd5e1, 1.15);
        rimLight.position.set(4.2, 3.2, -4.5);
        scene.add(rimLight);

        const fillLight = new THREE.DirectionalLight(0x94a3b8, 0.55);
        fillLight.position.set(0.0, -3.2, 3.5);
        scene.add(fillLight);

        scene.add(holder);

        textures = createAnatomicalTextures(Math.min(4, renderer.capabilities.getMaxAnisotropy()));

        const wristSide = (laterality || '').toLowerCase() === 'left' ? 'left' : 'right';
        const positionedAb = abnormalities.find((a) => a.locationKnown !== false);
        const defaultFocus = getDefaultOrganFocus(organKey);
        if (organKey === 'wrist' && wristSide === 'left') {
          defaultFocus.x = -defaultFocus.x;
        }
        const focus = positionedAb
          ? new THREE.Vector3(
              positionedAb.normalizedCoords.x,
              positionedAb.normalizedCoords.y,
              positionedAb.normalizedCoords.z
            )
          : defaultFocus;

        const showAbn = showMarkers && Boolean(positionedAb);
        const uncertaintyOverlay = showUncertainty
          ? {
              enabled: true,
              algorithmId: uncertaintyAlgorithm,
              opacity: uncertaintyOpacity,
              result: uncertaintyResult,
            }
          : undefined;

        // Build base solid model once for shared panels
        builtCurrent = buildAnatomicalOrgan(
          organKey,
          textures,
          abnormalities,
          showAbn,
          [],
          laterality,
          patientMesh,
          false,
          uncertaintyOverlay
        );
        holder.add(builtCurrent.group);
        const radius = builtCurrent.boundingRadius || 1.85;
        const modelCenter = new THREE.Vector3(0, 0.05, 0);

        const results: RenderedPanel[] = [];
        const solidBuilt = builtCurrent;

        for (const spec of activeSpecs) {
          if (cancelled) break;

          if (spec.explodedFragments) {
            const explodedBuilt = buildAnatomicalOrgan(
              organKey,
              textures,
              abnormalities,
              showAbn,
              [],
              laterality,
              patientMesh,
              true,
              uncertaintyOverlay
            );
            holder.remove(solidBuilt.group);
            if (builtCurrent !== solidBuilt) {
              disposeBuiltModel(builtCurrent, holder);
            }
            holder.add(explodedBuilt.group);
            builtCurrent = explodedBuilt;
            applyShellOpacity(explodedBuilt, false);
          } else if (spec.mode === 'solid') {
            if (builtCurrent !== solidBuilt) {
              disposeBuiltModel(builtCurrent, holder);
              holder.add(solidBuilt.group);
              builtCurrent = solidBuilt;
            }
            applyShellOpacity(solidBuilt, false);
          } else if (spec.mode === 'xray') {
            if (builtCurrent !== solidBuilt) {
              disposeBuiltModel(builtCurrent, holder);
              holder.add(solidBuilt.group);
              builtCurrent = solidBuilt;
            }
            applyShellOpacity(solidBuilt, true);
          } else if (spec.mode === 'slice') {
            const clipPlane = spec.slicePlane
              ? spec.slicePlane(focus, organKey)
              : new THREE.Plane(new THREE.Vector3(0, 0, -1), focus.z);
            const sliced = buildAnatomicalOrgan(
              organKey,
              textures,
              abnormalities,
              showAbn,
              [clipPlane],
              laterality,
              patientMesh,
              false,
              uncertaintyOverlay
            );
            holder.remove(solidBuilt.group);
            if (builtCurrent !== solidBuilt) {
              disposeBuiltModel(builtCurrent, holder);
            }
            holder.add(sliced.group);
            builtCurrent = sliced;
          }

          const camPos = spec.cameraPos(focus, radius, viewOrientation, laterality);
          const camTarget = spec.cameraTarget(focus, modelCenter);
          camera.position.copy(camPos);
          camera.lookAt(camTarget);
          camera.updateMatrixWorld();

          renderer.render(scene, camera);
          results.push({
            spec,
            dataUrl: renderer.domElement.toDataURL('image/png'),
          });
        }

        // Clean up any sliced temp model and base solid model
        if (builtCurrent && builtCurrent !== solidBuilt) {
          disposeBuiltModel(builtCurrent, holder);
        }
        disposeBuiltModel(solidBuilt, holder);

        if (!cancelled) {
          setPanels(results);
          canvasCacheRef.current = null;
        }
      } catch (err) {
        if (!cancelled) {
          setRenderError(
            err instanceof Error
              ? `Could not render 10-panel WebGL views: ${err.message}`
              : 'WebGL is unavailable for offscreen 10-panel generation.'
          );
          setPanels([]);
        }
      } finally {
        try {
          textures?.dispose();
        } catch {
          // Ignore disposal errors
        }
        try {
          envTex?.dispose();
        } catch {
          // Ignore disposal errors
        }
        try {
          pmrem?.dispose();
        } catch {
          // Ignore disposal errors
        }
        try {
          renderer?.dispose();
          renderer?.forceContextLoss();
        } catch {
          // Ignore disposal errors
        }
        if (!cancelled) {
          setIsRendering(false);
        }
      }
    }, 60);

    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [
    organKey,
    abnormalities,
    laterality,
    patientMesh,
    showMarkers,
    showUncertainty,
    uncertaintyAlgorithm,
    uncertaintyOpacity,
    uncertaintyResult,
    viewOrientation,
    isBlocked,
    renderTrigger,
    activeSpecs,
  ]);

  const handleExportCompositeSheet = useCallback(async () => {
    if (panels.length !== 10 || isExportingSheet) return;
    setIsExportingSheet(true);
    try {
      const cols = 5;
      const rows = 2;
      const pad = 20;
      const gap = 14;
      const headerH = 92;
      const footerH = 56;
      const cellW = 480;
      const cellImgH = 315;
      const cellCapH = 56;
      const cellH = cellImgH + cellCapH;

      const totalW = pad * 2 + cols * cellW + (cols - 1) * gap;
      const totalH = headerH + rows * cellH + (rows - 1) * gap + footerH;

      const canvas = document.createElement('canvas');
      canvas.width = totalW;
      canvas.height = totalH;
      const ctx = canvas.getContext('2d');
      if (!ctx) throw new Error('2D canvas unavailable');

      // Dark charcoal clinical sheet background
      ctx.fillStyle = '#05070c';
      ctx.fillRect(0, 0, totalW, totalH);

      // Header bar
      ctx.fillStyle = '#0a101d';
      ctx.fillRect(0, 0, totalW, headerH);
      ctx.strokeStyle = '#1e293b';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(0, headerH);
      ctx.lineTo(totalW, headerH);
      ctx.stroke();

      ctx.fillStyle = '#22d3ee';
      ctx.font = 'bold 20px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.fillText('ANATOX AI  —  10-PANEL 3D ANATOMICAL VISUALIZATION SHEET', pad, 36);

      ctx.fillStyle = '#cbd5e1';
      ctx.font = '15px system-ui, -apple-system, sans-serif';
      const metaLine = `ID: ${analysisId}   |   Organ: ${catalogInfo.title}   |   Modality: ${modality}   |   Finding: ${suspectedCondition}`;
      ctx.fillText(metaLine.slice(0, 155), pad, 66);

      if (isIllustrative) {
        const is2DXray = (modality || '').toLowerCase().includes('x-ray');
        ctx.fillStyle = '#f59e0b';
        ctx.font = 'bold 14px ui-monospace, SFMono-Regular, Menlo, monospace';
        ctx.textAlign = 'right';
        ctx.fillText(
          is2DXray ? 'ILLUSTRATIVE RECONSTRUCTION (2D X-RAY)' : 'ILLUSTRATIVE 3D REFERENCE',
          totalW - pad,
          36
        );
        ctx.textAlign = 'left';
      }

      // Draw all 10 panels
      const imgs = await Promise.all(panels.map((p) => loadImage(p.dataUrl)));
      panels.forEach((panel, idx) => {
        const col = idx % cols;
        const row = Math.floor(idx / cols);
        const x = pad + col * (cellW + gap);
        const y = headerH + 14 + row * (cellH + gap);

        // Panel card border
        ctx.fillStyle = '#080c15';
        ctx.fillRect(x, y, cellW, cellH);
        ctx.strokeStyle = '#1f2937';
        ctx.lineWidth = 1.5;
        ctx.strokeRect(x, y, cellW, cellH);

        // Image
        ctx.drawImage(imgs[idx], x + 1, y + 1, cellW - 2, cellImgH - 2);

        // Anterior orientation badges (RAD/ULN flipped cleanly for Left vs Right wrist; R/L for bilateral torso/head)
        if (panel.spec.showAnteriorRL) {
          const isLeftWrist = organKey === 'wrist' && (laterality || '').toLowerCase() === 'left';
          const leftLabel = organKey === 'wrist' ? (isLeftWrist ? 'ULN' : 'RAD') : 'R';
          const rightLabel = organKey === 'wrist' ? (isLeftWrist ? 'RAD' : 'ULN') : 'L';
          const badgeW = organKey === 'wrist' ? 36 : 22;
          ctx.fillStyle = 'rgba(2, 6, 23, 0.78)';
          ctx.fillRect(x + 10, y + cellImgH / 2 - 12, badgeW, 24);
          ctx.fillRect(x + cellW - 10 - badgeW, y + cellImgH / 2 - 12, badgeW, 24);
          ctx.fillStyle = '#67e8f9';
          ctx.font = 'bold 11px ui-monospace, monospace';
          ctx.fillText(leftLabel, x + 16, y + cellImgH / 2 + 4);
          ctx.fillText(rightLabel, x + cellW - 4 - badgeW, y + cellImgH / 2 + 4);
        }

        // Caption strip
        ctx.fillStyle = '#0b1120';
        ctx.fillRect(x + 1, y + cellImgH, cellW - 2, cellCapH - 1);
        ctx.strokeStyle = '#1e293b';
        ctx.beginPath();
        ctx.moveTo(x, y + cellImgH);
        ctx.lineTo(x + cellW, y + cellImgH);
        ctx.stroke();

        ctx.fillStyle = '#22d3ee';
        ctx.font = 'bold 12px ui-monospace, monospace';
        ctx.fillText(panel.spec.code, x + 12, y + cellImgH + 21);

        ctx.fillStyle = '#f1f5f9';
        ctx.font = 'bold 14px system-ui, sans-serif';
        ctx.fillText(panel.spec.title, x + 12, y + cellImgH + 41);

        if (panel.spec.explanatoryOnly) {
          ctx.fillStyle = 'rgba(120, 53, 15, 0.90)';
          ctx.fillRect(x + cellW - 154, y + 10, 144, 22);
          ctx.fillStyle = '#fde68a';
          ctx.font = 'bold 10px ui-monospace, monospace';
          ctx.textAlign = 'right';
          ctx.fillText('EXPLANATORY ONLY', x + cellW - 16, y + 25);
          ctx.textAlign = 'left';
        }

        if (showMeasurements && documentedSize && (panel.spec.id === 2 || panel.spec.id === 3 || panel.spec.id === 10)) {
          ctx.fillStyle = '#fde68a';
          ctx.font = '12px ui-monospace, monospace';
          ctx.textAlign = 'right';
          ctx.fillText(`Doc. size: ${documentedSize}`, x + cellW - 12, y + cellImgH + 21);
          ctx.textAlign = 'left';
        }
      });

      // Footer disclosure
      ctx.fillStyle = '#94a3b8';
      ctx.font = '12px system-ui, sans-serif';
      const footerNote =
        'All 10 views are rendered sequentially from the same ANATOX AI anatomical model and analysis ID. Illustrative reference only — not a patient-specific CT/MRI reconstruction or clinical diagnosis.';
      ctx.fillText(footerNote, pad, totalH - 22);

      const url = canvas.toDataURL('image/png');
      canvasCacheRef.current = url;
      downloadDataUrl(url, `anatox-10panel-${organKey}-${analysisId}.png`);
    } finally {
      setIsExportingSheet(false);
    }
  }, [
    panels,
    isExportingSheet,
    analysisId,
    catalogInfo.title,
    modality,
    suspectedCondition,
    isIllustrative,
    showMeasurements,
    documentedSize,
    organKey,
  ]);

  const activePanel = activeIndex !== null ? panels[activeIndex] ?? null : null;

  return (
    <section
      aria-label="10-Panel 3D Anatomical Visualization Studio"
      className="rounded-2xl border border-slate-800 bg-[#05070c] p-5 sm:p-6 space-y-4"
    >
      {/* Studio Header */}
      <div className="flex flex-wrap items-start justify-between gap-3 border-b border-slate-800/80 pb-4">
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2.5">
            <h2 className="text-base font-semibold tracking-tight text-slate-100">
              10-Panel 3D Pathology Visualization Studio
            </h2>
            {isIllustrative && (
              <span
                className="border border-amber-500/40 bg-amber-950/30 px-2 py-0.5 font-mono text-[10px] uppercase tracking-wider text-amber-300"
                title="2D X-rays do not carry calibrated 3D depth; this reconstruction visualizes findings without fabricating unverified 3D bone measurements."
              >
                {(modality || '').toLowerCase().includes('x-ray')
                  ? 'Illustrative Reconstruction (2D X-Ray)'
                  : 'Illustrative 3D Reference'}
              </span>
            )}
            {mirroredTemplate && (
              <span className="border border-sky-500/40 bg-sky-950/30 px-2 py-0.5 font-mono text-[10px] uppercase tracking-wider text-sky-300">
                Right-Wrist Template (Left Finding)
              </span>
            )}
          </div>
          <p className="text-xs text-slate-400">
            Multi-angle, close-up, X-ray transparency, and cross-section views rendered sequentially from the exact same{' '}
            <span className="text-slate-200 font-medium">{catalogInfo.title}</span> model ·{' '}
            <span className="font-mono text-cyan-300">ID: {analysisId}</span>
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => setShowMarkers((v) => !v)}
            disabled={isBlocked}
            className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-[11px] font-medium transition-colors disabled:opacity-40 ${
              showMarkers
                ? 'border-amber-500/50 bg-amber-950/25 text-amber-200'
                : 'border-slate-700 bg-slate-900/60 text-slate-300 hover:border-slate-500'
            }`}
          >
            {showMarkers ? <Eye className="h-3.5 w-3.5" /> : <EyeOff className="h-3.5 w-3.5" />}
            Markers
          </button>

          <button
            type="button"
            onClick={() => setShowUncertainty(!showUncertainty)}
            disabled={isBlocked}
            className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-[11px] font-medium transition-colors disabled:opacity-40 ${
              showUncertainty
                ? 'border-sky-500/60 bg-sky-950/35 text-sky-200'
                : 'border-slate-700 bg-slate-900/60 text-slate-300 hover:border-sky-500/50'
            }`}
          >
            {showUncertainty ? <Eye className="h-3.5 w-3.5" /> : <EyeOff className="h-3.5 w-3.5" />}
            Uncertainty
          </button>

          <button
            type="button"
            onClick={() => setShowMeasurements((v) => !v)}
            disabled={isBlocked}
            className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-[11px] font-medium transition-colors disabled:opacity-40 ${
              showMeasurements
                ? 'border-cyan-500/50 bg-cyan-950/25 text-cyan-200'
                : 'border-slate-700 bg-slate-900/60 text-slate-300 hover:border-slate-500'
            }`}
          >
            <Ruler className="h-3.5 w-3.5" />
            Measurements
          </button>

          <button
            type="button"
            onClick={() => setRenderTrigger((n) => n + 1)}
            disabled={isBlocked || isRendering}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900/60 px-3 py-1.5 text-[11px] font-medium text-slate-200 hover:border-cyan-500/50 hover:text-cyan-200 transition-colors disabled:opacity-40"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${isRendering ? 'animate-spin' : ''}`} />
            Regenerate
          </button>

          <button
            type="button"
            onClick={handleExportCompositeSheet}
            disabled={isBlocked || panels.length !== 10 || isExportingSheet}
            className="inline-flex items-center gap-1.5 rounded-lg bg-cyan-500 px-3.5 py-1.5 text-[11px] font-semibold text-slate-950 hover:bg-cyan-400 transition-colors disabled:opacity-40"
          >
            <Download className="h-3.5 w-3.5" />
            {isExportingSheet ? 'Exporting Sheet…' : 'Export 10-Panel PNG'}
          </button>
        </div>
      </div>

      {/* Blocked State when correspondence is too low or organ is unknown */}
      {isBlocked && (
        <div className="rounded-xl border border-amber-500/45 bg-[#16100a] p-6 text-center space-y-2">
          <div className="inline-flex items-center gap-2 font-mono text-[11px] uppercase tracking-wider text-amber-400">
            <AlertTriangle className="h-4 w-4" />
            10-Panel Generation Paused — Correspondence Guard
          </div>
          <p className="text-sm font-medium text-amber-100">
            {correspondenceMessage ||
              'LOW VISUAL CORRESPONDENCE — Anatomical visualization requires improved mapping.'}
          </p>
          <p className="mx-auto max-w-xl text-xs leading-relaxed text-slate-300">
            No unrelated placeholder 10-panel sheet was rendered because the organ system, laterality, or anatomical coordinates could not be reliably mapped to a dedicated model.
          </p>
        </div>
      )}

      {/* WebGL Error State */}
      {!isBlocked && renderError && (
        <div className="rounded-xl border border-rose-500/40 bg-[#160b11] p-5 text-xs text-rose-200">
          {renderError}
        </div>
      )}

      {/* Loading Skeleton Grid */}
      {!isBlocked && !renderError && isRendering && panels.length === 0 && (
        <div className="grid grid-cols-2 gap-3 lg:grid-cols-5">
          {activeSpecs.map((spec) => (
            <div
              key={spec.id}
              className="overflow-hidden border border-slate-800 bg-[#080d17]"
            >
              <div className="aspect-[640/420] animate-pulse bg-slate-900/90 flex items-center justify-center font-mono text-[10px] text-slate-500">
                Rendering {spec.code}…
              </div>
              <div className="border-t border-slate-800/80 px-2.5 py-2 space-y-0.5">
                <p className="font-mono text-[10px] text-cyan-400/80">{spec.code}</p>
                <p className="text-[11px] font-medium text-slate-200 truncate">{spec.title}</p>
              </div>
            </div>
          ))}
        </div>
      )}

      {/* Rendered 10-Panel Bordered Clinical Workstation Grid */}
      {!isBlocked && !renderError && panels.length > 0 && (
        <>
          <div className="grid grid-cols-2 gap-3 lg:grid-cols-5">
            {panels.map((panel, idx) => (
              <div
                key={panel.spec.id}
                className={`group overflow-hidden border border-slate-800 bg-[#070b14] transition-colors hover:border-cyan-500/60 ${
                  isRendering ? 'opacity-65' : ''
                }`}
              >
                <button
                  type="button"
                  onClick={() => setActiveIndex(idx)}
                  className="relative block w-full overflow-hidden bg-[#05070c] text-left focus:outline-none focus:ring-1 focus:ring-cyan-400"
                  aria-label={`Inspect ${panel.spec.code} — ${panel.spec.title}`}
                >
                  <img
                    src={panel.dataUrl}
                    alt={`${panel.spec.code} — ${panel.spec.title} for ${catalogInfo.title}`}
                    className="block aspect-[640/420] w-full object-cover transition-transform duration-200 group-hover:scale-[1.03]"
                  />

                  {/* Anterior orientation badges (RAD/ULN oriented for Left vs Right wrist, R/L for bilateral organs) */}
                  {panel.spec.showAnteriorRL && (
                    <>
                      <span className="pointer-events-none absolute left-1.5 top-1/2 -translate-y-1/2 border border-slate-700/70 bg-slate-950/80 px-1 py-0.5 font-mono text-[9px] font-semibold text-cyan-200">
                        {organKey === 'wrist'
                          ? (laterality || '').toLowerCase() === 'left'
                            ? 'ULN'
                            : 'RAD'
                          : 'R'}
                      </span>
                      <span className="pointer-events-none absolute right-1.5 top-1/2 -translate-y-1/2 border border-slate-700/70 bg-slate-950/80 px-1 py-0.5 font-mono text-[9px] font-semibold text-cyan-200">
                        {organKey === 'wrist'
                          ? (laterality || '').toLowerCase() === 'left'
                            ? 'RAD'
                            : 'ULN'
                          : 'L'}
                      </span>
                    </>
                  )}

                  {/* Documented measurement overlay ONLY when source documents a size */}
                  {showMeasurements &&
                    documentedSize &&
                    (panel.spec.id === 2 || panel.spec.id === 3 || panel.spec.id === 5) && (
                      <span className="pointer-events-none absolute left-1.5 top-1.5 border border-amber-500/50 bg-slate-950/85 px-1.5 py-0.5 font-mono text-[9px] text-amber-200">
                        {documentedSize}
                      </span>
                    )}

                  {/* Explanatory disclosure on Exploded Fragment View (Panel 08) */}
                  {panel.spec.explanatoryOnly && (
                    <span className="pointer-events-none absolute right-1.5 top-1.5 border border-amber-500/60 bg-amber-950/90 px-1.5 py-0.5 font-mono text-[9px] font-semibold text-amber-200">
                      EXPLANATORY ONLY
                    </span>
                  )}

                  {/* Illustrative cross-section disclosure */}
                  {panel.spec.mode === 'slice' && (
                    <span className="pointer-events-none absolute right-1.5 top-1.5 border border-violet-500/50 bg-slate-950/85 px-1.5 py-0.5 font-mono text-[9px] text-violet-200">
                      {hasFractureWorkflow ? 'Fracture Section' : 'Illustrative Slice'}
                    </span>
                  )}

                  <span className="pointer-events-none absolute right-1.5 bottom-1.5 rounded bg-slate-950/80 p-1 text-slate-300 opacity-0 transition-opacity group-hover:opacity-100">
                    <Maximize2 className="h-3 w-3" />
                  </span>
                </button>

                <div className="border-t border-slate-800/80 bg-[#080d18] px-2.5 py-2 flex items-start justify-between gap-2">
                  <div className="min-w-0">
                    <p className="font-mono text-[10px] font-semibold tracking-wide text-cyan-400">
                      {panel.spec.code}
                    </p>
                    <p className="text-[11px] font-medium text-slate-100 truncate">
                      {panel.spec.title}
                    </p>
                    <p className="text-[10px] text-slate-400 truncate">{panel.spec.subtitle}</p>
                  </div>
                  <button
                    type="button"
                    onClick={() =>
                      downloadDataUrl(
                        panel.dataUrl,
                        `anatox-${organKey}-panel-${String(panel.spec.id).padStart(2, '0')}-${analysisId}.png`
                      )
                    }
                    className="mt-0.5 rounded p-1 text-slate-400 hover:bg-slate-800 hover:text-cyan-300 transition-colors shrink-0"
                    title={`Download ${panel.spec.code} PNG`}
                    aria-label={`Download ${panel.spec.code} PNG`}
                  >
                    <Download className="h-3.5 w-3.5" />
                  </button>
                </div>
              </div>
            ))}
          </div>

          {/* Minimal Legend & Honesty Footer */}
          <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-800/70 pt-3 text-[11px] text-slate-400">
            <div className="flex flex-wrap items-center gap-4">
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2 w-2 rounded-full bg-red-500" />
                {hasFractureWorkflow ? 'Fracture surface & exposed cortical rim' : 'High-contrast pathology locator'}
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2 w-2 rounded-full bg-amber-400" />
                {hasFractureWorkflow ? 'Exploded view = explanatory only' : 'Calculus / moderate finding marker'}
              </span>
              {showMeasurements && documentedSize && (
                <span className="font-mono text-amber-200/90">
                  Documented size: {documentedSize}
                </span>
              )}
              {showUncertainty && (
                <span className="inline-flex items-center gap-2 font-mono text-[10px] text-sky-200">
                  <span>Uncertainty ({uncertaintyAlgorithm}):</span>
                  <span className="inline-flex items-center gap-1"><span className="h-2 w-2 rounded-full bg-blue-500" />Low</span>
                  <span className="inline-flex items-center gap-1"><span className="h-2 w-2 rounded-full bg-yellow-400" />Med</span>
                  <span className="inline-flex items-center gap-1"><span className="h-2 w-2 rounded-full bg-red-500" />High</span>
                  <span className="inline-flex items-center gap-1"><span className="h-2 w-2 rounded-full bg-slate-400" />Unknown</span>
                  <span className="text-slate-400">(Uncertainty ≠ Severity)</span>
                </span>
              )}
            </div>
            <span>
              Click any panel to inspect fullscreen · {hasFractureWorkflow ? 'Panel 08 Exploded View shows explanatory separation only; Panel 09 slices through the fracture line.' : 'Panel 08 cross-section is illustrative unless calibrated CT/MRI segmentation is provided.'}
            </span>
          </div>
        </>
      )}

      {/* Iframe-Safe Fullscreen Lightbox */}
      {activePanel && activeIndex !== null && (
        <div
          className="fixed inset-0 z-50 flex flex-col bg-[#04060b]/96 p-4 sm:p-6"
          role="dialog"
          aria-modal="true"
          aria-label={`${activePanel.spec.code} — ${activePanel.spec.title}`}
        >
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-3">
            <div>
              <p className="font-mono text-xs font-semibold text-cyan-400">
                {activePanel.spec.code} · {activeIndex + 1} / 10
              </p>
              <h3 className="text-base font-semibold text-slate-100">
                {activePanel.spec.title}{' '}
                <span className="font-normal text-slate-400">— {activePanel.spec.subtitle}</span>
              </h3>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() =>
                  downloadDataUrl(
                    activePanel.dataUrl,
                    `anatox-${organKey}-panel-${String(activePanel.spec.id).padStart(2, '0')}-${analysisId}.png`
                  )
                }
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-200 hover:border-cyan-500/50 hover:text-cyan-200"
              >
                <Download className="h-3.5 w-3.5" />
                Download Panel PNG
              </button>
              <button
                type="button"
                onClick={() => setActiveIndex(null)}
                className="rounded-lg border border-slate-700 bg-slate-900 p-1.5 text-slate-300 hover:text-slate-100"
                aria-label="Close fullscreen panel"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
          </div>

          <div className="relative flex flex-1 items-center justify-center overflow-hidden py-4">
            <button
              type="button"
              onClick={() =>
                setActiveIndex((prev) =>
                  prev === null ? null : (prev - 1 + activeSpecs.length) % activeSpecs.length
                )
              }
              className="absolute left-2 sm:left-4 z-10 rounded-full border border-slate-700 bg-slate-900/90 p-2 text-slate-200 hover:border-cyan-400 hover:text-cyan-300"
              aria-label="Previous panel"
            >
              <ChevronLeft className="h-5 w-5" />
            </button>

            <img
              src={activePanel.dataUrl}
              alt={`${activePanel.spec.code} — ${activePanel.spec.title}`}
              className="max-h-full max-w-full border border-slate-800 bg-[#05070c] object-contain"
            />

            <button
              type="button"
              onClick={() =>
                setActiveIndex((prev) => (prev === null ? null : (prev + 1) % activeSpecs.length))
              }
              className="absolute right-2 sm:right-4 z-10 rounded-full border border-slate-700 bg-slate-900/90 p-2 text-slate-200 hover:border-cyan-400 hover:text-cyan-300"
              aria-label="Next panel"
            >
              <ChevronRight className="h-5 w-5" />
            </button>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-800 pt-2.5 text-xs text-slate-400">
            <span>
              {catalogInfo.title} · Modality: {modality} · Analysis ID:{' '}
              <span className="font-mono text-cyan-300">{analysisId}</span>
            </span>
            <span>Use ← / → arrow keys to cycle views · Esc to close</span>
          </div>
        </div>
      )}
    </section>
  );
};
