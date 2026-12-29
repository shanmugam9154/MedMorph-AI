import React, { useEffect, useRef, useState, useCallback } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { GLTFExporter } from 'three/addons/exporters/GLTFExporter.js';
import {
  ZoomIn,
  ZoomOut,
  RotateCcw,
  Layers,
  Tag,
  Columns2,
  Eye,
  ChevronDown,
  ChevronUp,
  Scissors,
  Info,
  X,
  Maximize2,
  Minimize2,
  Ruler,
  UnfoldVertical,
  Download,
} from 'lucide-react';
import type {
  AbnormalityFinding,
  OrganKey,
  PatientMeshPayload,
  UncertaintyAlgorithmId,
  UncertaintyAnalysisResponse,
} from '../types/medical';
import { EGASI_UNCERTAINTY_ALGORITHMS } from '../utils/egasiUncertainty';
import {
  createAnatomicalTextures,
  type ProceduralTextureSet,
} from '../three/anatomicalTextures';
import {
  buildAnatomicalOrgan,
  ORGAN_CATALOG,
  type BuiltOrganModel,
} from '../three/anatomicalModels';

type SliceAxis = 'off' | 'axial' | 'sagittal' | 'coronal';
type CompareMode = 'affected' | 'normal' | 'split';

interface ProjectedLabel {
  id: string;
  label: string;
  x: number;
  y: number;
  visible: boolean;
  type: 'organ' | 'abnormality';
  severity?: string;
  detail?: string;
}

interface SelectedPartInfo {
  name: string;
  description: string;
}

interface AnatomyViewer3DProps {
  organKey: OrganKey;
  abnormalities: AbnormalityFinding[];
  isValidResult: boolean;
  pipelineLabel?: string;
  laterality?: string;
  viewOrientation?: string;
  lowCorrespondence?: boolean;
  correspondenceMessage?: string | null;
  rejectedState?: boolean;
  rejectionMessage?: string;
  isLoading?: boolean;
  loadingStageLabel?: string;
  heightClass?: string;
  compact?: boolean;
  onSelectOrgan?: (organ: OrganKey) => void;
  showOrganSwitcher?: boolean;
  patientMesh?: PatientMeshPayload | null;
  modality?: string;
  uncertaintyResult?: UncertaintyAnalysisResponse | null;
  showUncertainty?: boolean;
  onToggleUncertainty?: (show: boolean) => void;
  uncertaintyAlgorithm?: UncertaintyAlgorithmId;
  onChangeUncertaintyAlgorithm?: (alg: UncertaintyAlgorithmId) => void;
  uncertaintyOpacity?: number;
  onChangeUncertaintyOpacity?: (opacity: number) => void;
}

function getCameraPosForOrientation(viewOrientation?: string): THREE.Vector3 {
  const v = (viewOrientation || '').toLowerCase();
  if (v.includes('axial') || v.includes('transverse')) {
    return new THREE.Vector3(0, 5.4, 1.35);
  }
  if (v.includes('left lateral') || v.includes('sagittal left')) {
    return new THREE.Vector3(5.3, 0.35, 0.45);
  }
  if (v.includes('lateral') || v.includes('sagittal')) {
    return new THREE.Vector3(-5.3, 0.35, 0.45);
  }
  if (v.includes('posterior') && !v.includes('anterior')) {
    return new THREE.Vector3(-0.35, 0.5, -5.4);
  }
  return new THREE.Vector3(0.35, 0.45, 5.35);
}

const _projVec = new THREE.Vector3();
const _targetPos = new THREE.Vector3();
const _targetLook = new THREE.Vector3();

function detectSoftwareGl(): boolean {
  try {
    const gl = document.createElement('canvas').getContext('webgl2');
    if (!gl) return true;
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    const param = ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER;
    const gpu = String(gl.getParameter(param));
    gl.getExtension('WEBGL_lose_context')?.loseContext();
    return /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(gpu);
  } catch {
    return true;
  }
}

export const AnatomyViewer3D: React.FC<AnatomyViewer3DProps> = ({
  organKey,
  abnormalities,
  isValidResult,
  pipelineLabel,
  laterality,
  viewOrientation,
  lowCorrespondence = false,
  correspondenceMessage,
  rejectedState = false,
  rejectionMessage,
  isLoading = false,
  loadingStageLabel,
  heightClass,
  compact = false,
  onSelectOrgan,
  showOrganSwitcher = false,
  patientMesh = null,
  modality,
  uncertaintyResult = null,
  showUncertainty: controlledShowUncertainty,
  onToggleUncertainty,
  uncertaintyAlgorithm: controlledUncertaintyAlg,
  onChangeUncertaintyAlgorithm,
  uncertaintyOpacity: controlledUncertaintyOpacity,
  onChangeUncertaintyOpacity,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasMountRef = useRef<HTMLDivElement | null>(null);

  const [sliceAxis, setSliceAxis] = useState<SliceAxis>('off');
  const [sliceOffset, setSliceOffset] = useState<number>(0);
  const [compareMode, setCompareMode] = useState<CompareMode>('affected');
  const [showLabels, setShowLabels] = useState<boolean>(true);
  const [showMeasurements, setShowMeasurements] = useState<boolean>(true);
  const [showMarkers, setShowMarkers] = useState<boolean>(true);
  const [internalShowUncertainty, setInternalShowUncertainty] = useState<boolean>(false);
  const [internalUncertaintyAlg, setInternalUncertaintyAlg] = useState<UncertaintyAlgorithmId>('A10');
  const [internalUncertaintyOpacity, setInternalUncertaintyOpacity] = useState<number>(0.65);
  const [xrayShell, setXrayShell] = useState<boolean>(false);
  const [explodedFragments, setExplodedFragments] = useState<boolean>(false);
  const [dockOpen, setDockOpen] = useState<boolean>(true);
  const [infoOpen, setInfoOpen] = useState<boolean>(false);
  const [isFullscreen, setIsFullscreen] = useState<boolean>(false);
  const [isExportingGlb, setIsExportingGlb] = useState<boolean>(false);
  const [webglError, setWebglError] = useState<string | null>(null);
  const [labels, setLabels] = useState<ProjectedLabel[]>([]);
  const [selectedPart, setSelectedPart] = useState<SelectedPartInfo | null>(null);

  const showUncertainty = controlledShowUncertainty ?? internalShowUncertainty;
  const uncertaintyAlgorithm = controlledUncertaintyAlg ?? internalUncertaintyAlg;
  const uncertaintyOpacity = controlledUncertaintyOpacity ?? internalUncertaintyOpacity;

  const setShowUncertainty = (next: boolean) => {
    setInternalShowUncertainty(next);
    onToggleUncertainty?.(next);
  };
  const setUncertaintyAlgorithm = (alg: UncertaintyAlgorithmId) => {
    setInternalUncertaintyAlg(alg);
    onChangeUncertaintyAlgorithm?.(alg);
  };
  const setUncertaintyOpacity = (op: number) => {
    setInternalUncertaintyOpacity(op);
    onChangeUncertaintyOpacity?.(op);
  };

  const is2DXrayIllustrative = !patientMesh && (modality || '').toLowerCase().includes('x-ray');

  const hasFractureMode = Boolean(
    (patientMesh?.fragments?.length ?? 0) > 1 ||
      abnormalities.some(
        (a) =>
          a.locationKnown !== false &&
          (a.markerType === 'fracture' ||
            /\b(fracture|colles|smith|fissure|break|comminuted)\b/i.test(
              `${a.name} ${a.locationDescription}`
            ))
      )
  );

  useEffect(() => {
    setExplodedFragments(false);
  }, [organKey, abnormalities, patientMesh]);

  useEffect(() => {
    if (!isFullscreen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setIsFullscreen(false);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [isFullscreen]);

  const sceneRef = useRef<{
    renderer: THREE.WebGLRenderer;
    scene: THREE.Scene;
    camera: THREE.PerspectiveCamera;
    controls: OrbitControls;
    textures: ProceduralTextureSet;
    clipPlane: THREE.Plane;
    mainHolder: THREE.Group;
    normalHolder: THREE.Group;
    builtMain: BuiltOrganModel | null;
    builtNormal: BuiltOrganModel | null;
    isSoftwareGl: boolean;
    requestRender: () => void;
    transitionCamera: (pos: THREE.Vector3, look: THREE.Vector3) => void;
  } | null>(null);

  const stateRef = useRef({
    organKey,
    abnormalities,
    laterality,
    patientMesh,
    compareMode,
    showLabels,
    showMarkers,
    showUncertainty,
    uncertaintyAlgorithm,
    uncertaintyOpacity,
    uncertaintyResult,
    xrayShell,
    explodedFragments,
    sliceAxis,
    sliceOffset,
    isValidResult,
  });

  useEffect(() => {
    stateRef.current = {
      organKey,
      abnormalities,
      laterality,
      patientMesh,
      compareMode,
      showLabels,
      showMarkers,
      showUncertainty,
      uncertaintyAlgorithm,
      uncertaintyOpacity,
      uncertaintyResult,
      xrayShell,
      explodedFragments,
      sliceAxis,
      sliceOffset,
      isValidResult,
    };
  }, [
    organKey,
    abnormalities,
    laterality,
    patientMesh,
    compareMode,
    showLabels,
    showMarkers,
    showUncertainty,
    uncertaintyAlgorithm,
    uncertaintyOpacity,
    uncertaintyResult,
    xrayShell,
    explodedFragments,
    sliceAxis,
    sliceOffset,
    isValidResult,
  ]);

  const catalogInfo = ORGAN_CATALOG[organKey] ?? ORGAN_CATALOG.lungs;

  const projectLabels = useCallback(() => {
    const ctx = sceneRef.current;
    const el = containerRef.current;
    if (!ctx || !el || !stateRef.current.showLabels) {
      setLabels([]);
      return;
    }
    const width = el.clientWidth;
    const height = el.clientHeight;
    if (width === 0 || height === 0) return;

    const next: ProjectedLabel[] = [];
    const main = ctx.builtMain;
    if (main) {
      const offsetX = ctx.mainHolder.position.x;
      for (const anchor of main.labelAnchors) {
        if (stateRef.current.compareMode === 'normal' && anchor.type === 'abnormality') {
          continue;
        }
        _projVec.copy(anchor.position);
        _projVec.x += offsetX;
        _projVec.project(ctx.camera);
        const visible = _projVec.z >= -1 && _projVec.z <= 1;
        next.push({
          id: anchor.id,
          label: anchor.label,
          x: ((_projVec.x + 1) / 2) * width,
          y: (-(_projVec.y - 1) / 2) * height,
          visible,
          type: anchor.type,
          severity: anchor.severity,
          detail: anchor.detail,
        });
      }
    }
    setLabels(next);
  }, []);

  const disposeBuilt = useCallback((built: BuiltOrganModel | null, holder: THREE.Group) => {
    if (!built) return;
    holder.remove(built.group);
    built.disposables.forEach((d) => {
      try {
        d.dispose();
      } catch {
        // Ignore disposal warnings
      }
    });
  }, []);

  const rebuildModels = useCallback(() => {
    const ctx = sceneRef.current;
    if (!ctx) return;

    disposeBuilt(ctx.builtMain, ctx.mainHolder);
    disposeBuilt(ctx.builtNormal, ctx.normalHolder);
    ctx.builtMain = null;
    ctx.builtNormal = null;

    const {
      organKey: key,
      abnormalities: abn,
      laterality: lat,
      patientMesh: meshData,
      compareMode: mode,
      showMarkers: markersOn,
      showUncertainty: uncertaintyOn,
      uncertaintyAlgorithm: uAlg,
      uncertaintyOpacity: uOpacity,
      uncertaintyResult: uRes,
      xrayShell: xray,
      explodedFragments: exploded,
      sliceAxis: axis,
    } = stateRef.current;

    const planes = axis === 'off' ? [] : [ctx.clipPlane];
    const showAbn = mode !== 'normal' && markersOn && abn.length > 0;
    const uncertaintyOverlay =
      mode !== 'normal' && uncertaintyOn
        ? {
            enabled: true,
            algorithmId: uAlg,
            opacity: uOpacity,
            result: uRes,
          }
        : undefined;

    const builtMain = buildAnatomicalOrgan(
      key,
      ctx.textures,
      abn,
      showAbn,
      planes,
      lat,
      meshData,
      mode !== 'normal' && exploded,
      uncertaintyOverlay
    );
    ctx.mainHolder.add(builtMain.group);
    ctx.builtMain = builtMain;

    if (mode === 'split') {
      ctx.mainHolder.position.set(1.85, 0.1, 0);
      const builtNormal = buildAnatomicalOrgan(key, ctx.textures, [], false, planes, lat, null);
      ctx.normalHolder.add(builtNormal.group);
      ctx.normalHolder.position.set(-1.85, 0.1, 0);
      ctx.normalHolder.visible = true;
      ctx.builtNormal = builtNormal;
    } else {
      ctx.mainHolder.position.set(0, 0.1, 0);
      ctx.normalHolder.visible = false;
    }

    // Apply shell opacity override if X-ray transparency mode is active
    const applyOpacity = (b: BuiltOrganModel | null) => {
      if (!b) return;
      b.shellMaterials.forEach(({ mat, baseOpacity }) => {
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
    };
    applyOpacity(ctx.builtMain);
    applyOpacity(ctx.builtNormal);

    ctx.requestRender();
    projectLabels();
  }, [disposeBuilt, projectLabels]);

  // Mount Three.js WebGL scene once
  useEffect(() => {
    const mount = canvasMountRef.current;
    const container = containerRef.current;
    if (!mount || !container) return;

    let renderer: THREE.WebGLRenderer;
    const isSoftwareGl = detectSoftwareGl();

    try {
      renderer = new THREE.WebGLRenderer({
        antialias: !isSoftwareGl,
        powerPreference: 'high-performance',
      });
    } catch {
      setWebglError('WebGL is unavailable in this browser context. Interactive 3D rendering could not start.');
      return;
    }

    let disposed = false;
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.06;
    renderer.setPixelRatio(isSoftwareGl ? 1 : Math.min(window.devicePixelRatio || 1, 2));
    renderer.shadowMap.enabled = !isSoftwareGl;
    renderer.shadowMap.type = THREE.PCFShadowMap;
    renderer.localClippingEnabled = true;

    const width = Math.max(200, container.clientWidth);
    const height = Math.max(200, container.clientHeight);
    renderer.setSize(width, height);
    mount.innerHTML = '';
    mount.appendChild(renderer.domElement);

    const onContextLost = (e: Event) => {
      e.preventDefault();
      setWebglError('3D graphics context was interrupted. Reload the view to restore rendering.');
    };
    const onContextRestored = () => {
      setWebglError(null);
      requestRender();
    };
    renderer.domElement.addEventListener('webglcontextlost', onContextLost);
    renderer.domElement.addEventListener('webglcontextrestored', onContextRestored);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color('#030508');
    scene.fog = new THREE.FogExp2('#030508', 0.038);

    const pmrem = new THREE.PMREMGenerator(renderer);
    const envTex = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    scene.environment = envTex;
    pmrem.dispose();

    const camera = new THREE.PerspectiveCamera(40, width / height, 0.1, 100);
    camera.position.set(0.55, 0.65, 5.4);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = !isSoftwareGl;
    controls.dampingFactor = 0.07;
    controls.minDistance = 2.0;
    controls.maxDistance = 12.0;
    controls.target.set(0, 0.1, 0);

    // Calibrated three-point neutral clinical studio lighting (upper-left key light)
    const hemi = new THREE.HemisphereLight(0xeef2f7, 0x0f172a, 0.90);
    scene.add(hemi);

    const keyLight = new THREE.DirectionalLight(0xfff4e2, 2.45);
    keyLight.position.set(-4.5, 6.2, 5.2);
    if (!isSoftwareGl) {
      keyLight.castShadow = true;
      keyLight.shadow.mapSize.set(2048, 2048);
      keyLight.shadow.camera.left = -4;
      keyLight.shadow.camera.right = 4;
      keyLight.shadow.camera.top = 4;
      keyLight.shadow.camera.bottom = -4;
      keyLight.shadow.bias = -0.0004;
      keyLight.shadow.normalBias = 0.018;
    }
    scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0xcbd5e1, 1.15);
    rimLight.position.set(4.2, 3.2, -4.5);
    scene.add(rimLight);

    const fillLight = new THREE.DirectionalLight(0x94a3b8, 0.55);
    fillLight.position.set(0.0, -3.2, 3.5);
    scene.add(fillLight);

    const textures = createAnatomicalTextures(renderer.capabilities.getMaxAnisotropy());

    // Calibrated radial stage base beneath floating anatomical specimen
    const baseGeo = new THREE.PlaneGeometry(5.8, 5.8);
    const baseMat = new THREE.MeshBasicMaterial({
      map: textures.shadowDisc,
      transparent: true,
      depthWrite: false,
      opacity: 0.9,
    });
    const basePlane = new THREE.Mesh(baseGeo, baseMat);
    basePlane.rotation.x = -Math.PI / 2;
    basePlane.position.y = -1.92;
    scene.add(basePlane);

    const clipPlane = new THREE.Plane(new THREE.Vector3(0, -1, 0), 0);

    const mainHolder = new THREE.Group();
    const normalHolder = new THREE.Group();
    scene.add(mainHolder, normalHolder);

    let frameId = 0;
    let renderBusy = false;
    let renderDirty = false;
    let camTransitionActive = false;
    let lastTime = performance.now();

    function afterDraw(cb: () => void) {
      if (disposed) return;
      const gl = renderer.getContext() as WebGL2RenderingContext;
      const sync = gl && typeof gl.fenceSync === 'function'
        ? gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0)
        : null;
      if (gl && typeof gl.flush === 'function') gl.flush();
      const poll = () => {
        if (disposed) {
          if (sync && gl && typeof gl.deleteSync === 'function') gl.deleteSync(sync);
          return;
        }
        const state = sync && gl.getSyncParameter
          ? gl.getSyncParameter(sync, gl.SYNC_STATUS)
          : gl.SIGNALED;
        if (state === gl.UNSIGNALED) {
          frameId = window.setTimeout(poll, 5);
        } else {
          if (sync && gl.deleteSync) gl.deleteSync(sync);
          frameId = window.setTimeout(() => {
            if (!disposed) cb();
          }, 80);
        }
      };
      frameId = window.setTimeout(poll, 5);
    }

    function requestRender() {
      if (disposed) return;
      if (renderBusy) {
        renderDirty = true;
        return;
      }
      renderBusy = true;
      frameId = requestAnimationFrame(() => {
        if (disposed) return;
        renderDirty = false;
        const now = performance.now();
        const dt = Math.min(0.05, (now - lastTime) / 1000);
        lastTime = now;

        if (camTransitionActive) {
          const factor = 1 - Math.exp(-8 * dt);
          camera.position.lerp(_targetPos, factor);
          controls.target.lerp(_targetLook, factor);
          if (
            camera.position.distanceTo(_targetPos) < 0.02 &&
            controls.target.distanceTo(_targetLook) < 0.02
          ) {
            camera.position.copy(_targetPos);
            controls.target.copy(_targetLook);
            camTransitionActive = false;
          } else {
            renderDirty = true;
          }
        }

        controls.update();
        renderer.render(scene, camera);
        projectLabels();

        const done = () => {
          renderBusy = false;
          if (renderDirty) requestRender();
        };
        if (isSoftwareGl) afterDraw(done);
        else done();
      });
    }

    const transitionCamera = (pos: THREE.Vector3, look: THREE.Vector3) => {
      _targetPos.copy(pos);
      _targetLook.copy(look);
      if (isSoftwareGl) {
        camera.position.copy(pos);
        controls.target.copy(look);
        camTransitionActive = false;
        requestRender();
      } else {
        camTransitionActive = true;
        requestRender();
      }
    };

    controls.addEventListener('start', () => {
      camTransitionActive = false;
    });
    controls.addEventListener('change', () => {
      requestRender();
    });

    // Click-to-inspect anatomical part raycasting
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    let downX = 0;
    let downY = 0;
    const onPointerDown = (e: PointerEvent) => {
      downX = e.clientX;
      downY = e.clientY;
    };
    const onPointerUp = (e: PointerEvent) => {
      if (Math.hypot(e.clientX - downX, e.clientY - downY) > 6) return;
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);
      const targets: THREE.Object3D[] = [];
      if (sceneRef.current?.builtMain) targets.push(sceneRef.current.builtMain.group);
      const hits = raycaster.intersectObjects(targets, true);
      if (hits.length > 0) {
        let obj: THREE.Object3D | null = hits[0].object;
        while (obj && !obj.userData?.partName) obj = obj.parent;
        if (obj?.userData?.partName) {
          setSelectedPart({
            name: String(obj.userData.partName),
            description: String(obj.userData.partDescription || ''),
          });
          return;
        }
      }
      setSelectedPart(null);
    };
    renderer.domElement.addEventListener('pointerdown', onPointerDown);
    renderer.domElement.addEventListener('pointerup', onPointerUp);

    const handleResize = () => {
      const w = Math.max(200, container.clientWidth);
      const h = Math.max(200, container.clientHeight);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
      requestRender();
    };
    const ro = new ResizeObserver(handleResize);
    ro.observe(container);

    sceneRef.current = {
      renderer,
      scene,
      camera,
      controls,
      textures,
      clipPlane,
      mainHolder,
      normalHolder,
      builtMain: null,
      builtNormal: null,
      isSoftwareGl,
      requestRender,
      transitionCamera,
    };

    if (!isSoftwareGl) {
      renderer.compile(scene, camera);
    }

    rebuildModels();

    return () => {
      disposed = true;
      cancelAnimationFrame(frameId);
      clearTimeout(frameId);
      ro.disconnect();
      renderer.domElement.removeEventListener('pointerdown', onPointerDown);
      renderer.domElement.removeEventListener('pointerup', onPointerUp);
      renderer.domElement.removeEventListener('webglcontextlost', onContextLost);
      renderer.domElement.removeEventListener('webglcontextrestored', onContextRestored);
      if (sceneRef.current) {
        disposeBuilt(sceneRef.current.builtMain, sceneRef.current.mainHolder);
        disposeBuilt(sceneRef.current.builtNormal, sceneRef.current.normalHolder);
      }
      baseGeo.dispose();
      baseMat.dispose();
      textures.dispose();
      envTex.dispose();
      controls.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === mount) {
        mount.removeChild(renderer.domElement);
      }
      sceneRef.current = null;
    };
  }, [disposeBuilt, projectLabels, rebuildModels]);

  // Rebuild organ geometry when organKey, abnormalities, compareMode, showMarkers, showUncertainty, xrayShell, explodedFragments, sliceAxis, or viewOrientation changes
  useEffect(() => {
    rebuildModels();
    if (compareMode === 'split') {
      sceneRef.current?.transitionCamera(new THREE.Vector3(0, 0.85, 8.2), new THREE.Vector3(0, 0.1, 0));
    } else {
      sceneRef.current?.transitionCamera(getCameraPosForOrientation(viewOrientation), new THREE.Vector3(0, 0.1, 0));
    }
  }, [
    organKey,
    abnormalities,
    laterality,
    patientMesh,
    compareMode,
    showMarkers,
    showUncertainty,
    uncertaintyAlgorithm,
    uncertaintyOpacity,
    uncertaintyResult,
    xrayShell,
    explodedFragments,
    sliceAxis,
    viewOrientation,
    rebuildModels,
  ]);

  // Update cross-section clipping plane offset without rebuilding geometry
  useEffect(() => {
    const ctx = sceneRef.current;
    if (!ctx) return;
    if (sliceAxis === 'axial') {
      ctx.clipPlane.set(new THREE.Vector3(0, -1, 0), sliceOffset);
    } else if (sliceAxis === 'sagittal') {
      ctx.clipPlane.set(new THREE.Vector3(-1, 0, 0), sliceOffset);
    } else if (sliceAxis === 'coronal') {
      ctx.clipPlane.set(new THREE.Vector3(0, 0, -1), sliceOffset);
    }
    ctx.requestRender();
  }, [sliceAxis, sliceOffset]);

  // Refresh projected DOM labels when showLabels toggles
  useEffect(() => {
    projectLabels();
  }, [showLabels, projectLabels]);

  const handleZoom = (deltaFactor: number) => {
    const ctx = sceneRef.current;
    if (!ctx) return;
    const offset = ctx.camera.position.clone().sub(ctx.controls.target);
    const nextDist = THREE.MathUtils.clamp(offset.length() * deltaFactor, 2.0, 12.0);
    offset.setLength(nextDist);
    ctx.transitionCamera(ctx.controls.target.clone().add(offset), ctx.controls.target.clone());
  };

  const handleResetView = () => {
    const ctx = sceneRef.current;
    if (!ctx) return;
    setSelectedPart(null);
    if (compareMode === 'split') {
      ctx.transitionCamera(new THREE.Vector3(0, 0.65, 8.2), new THREE.Vector3(0, 0.1, 0));
    } else {
      ctx.transitionCamera(getCameraPosForOrientation(viewOrientation), new THREE.Vector3(0, 0.1, 0));
    }
  };

  const handleExportGlb = useCallback(() => {
    const builtGroup = sceneRef.current?.builtMain?.group;
    if (!builtGroup || isExportingGlb) return;
    setIsExportingGlb(true);
    try {
      const exporter = new GLTFExporter();
      exporter.parse(
        builtGroup,
        (result) => {
          try {
            const buffer =
              result instanceof ArrayBuffer
                ? result
                : new TextEncoder().encode(JSON.stringify(result)).buffer;
            const blob = new Blob([buffer], {
              type: result instanceof ArrayBuffer ? 'model/gltf-binary' : 'model/gltf+json',
            });
            const url = URL.createObjectURL(blob);
            const link = document.createElement('a');
            link.href = url;
            link.download = `anatox-${organKey}-${patientMesh ? 'patient' : 'model'}.${
              result instanceof ArrayBuffer ? 'glb' : 'gltf'
            }`;
            document.body.appendChild(link);
            link.click();
            document.body.removeChild(link);
            window.setTimeout(() => URL.revokeObjectURL(url), 1000);
          } finally {
            setIsExportingGlb(false);
          }
        },
        () => {
          setIsExportingGlb(false);
        },
        { binary: true }
      );
    } catch {
      setIsExportingGlb(false);
    }
  }, [isExportingGlb, organKey, patientMesh]);

  const organChoices: Array<{ key: OrganKey; label: string }> = [
    { key: 'lungs', label: 'Lungs' },
    { key: 'brain', label: 'Brain' },
    { key: 'heart', label: 'Heart' },
    { key: 'liver', label: 'Liver' },
    { key: 'kidney', label: 'Kidneys' },
    { key: 'spine', label: 'Spine' },
    { key: 'bone', label: 'Bone' },
    { key: 'wrist', label: 'Wrist' },
  ];

  return (
    <div
      ref={containerRef}
      className={
        isFullscreen
          ? 'fixed inset-0 z-50 h-screen w-screen overflow-hidden bg-[#06090f]'
          : `relative w-full overflow-hidden rounded-xl border border-slate-800/80 bg-[#06090f] ${
              heightClass ||
              (compact
                ? 'h-[480px] lg:h-[600px]'
                : 'h-[580px] lg:h-[calc(100vh-180px)] min-h-[540px]')
            }`
      }
    >
      {/* Dedicated WebGL Mount Container */}
      <div ref={canvasMountRef} className="absolute inset-0 h-full w-full cursor-grab active:cursor-grabbing" />

      {/* WebGL Error Fallback */}
      {webglError && (
        <div className="absolute inset-0 z-30 flex items-center justify-center bg-[#060a13] p-6 text-center">
          <div className="max-w-sm rounded-xl border border-slate-700 bg-slate-900/90 p-5">
            <p className="text-sm font-semibold text-slate-100">3D Viewer Unavailable</p>
            <p className="mt-2 text-xs text-slate-400">{webglError}</p>
          </div>
        </div>
      )}

      {/* Rejected non-medical input overlay (never show fake 3D medical results!) */}
      {rejectedState && (
        <div className="absolute inset-0 z-25 flex items-center justify-center bg-[#060a13]/92 p-6 text-center">
          <div className="max-w-md rounded-xl border border-rose-500/40 bg-[#140a10] p-6">
            <p className="text-xs font-mono uppercase tracking-wider text-rose-400">
              Validation Gate Triggered
            </p>
            <h3 className="mt-2 whitespace-pre-line text-sm font-semibold leading-relaxed text-rose-100">
              {rejectionMessage ||
                'INVALID INPUT\nThe uploaded image is not recognized as a supported medical image or report. Please upload a valid medical scan or medical report.'}
            </h3>
            <p className="mt-2 text-xs leading-relaxed text-slate-300">
              No 3D anatomical visualization or medical findings were generated for this input.
            </p>
          </div>
        </div>
      )}

      {/* Processing Overlay */}
      {isLoading && (
        <div className="absolute inset-0 z-25 flex flex-col items-center justify-center bg-[#060a13]/85 p-6 text-center">
          <div className="relative h-24 w-24 overflow-hidden rounded-full border border-cyan-500/40 bg-slate-900/70">
            <div className="absolute inset-x-0 top-0 h-5 bg-gradient-to-b from-cyan-400/50 to-transparent animate-med-scan" />
            <div className="flex h-full w-full items-center justify-center font-mono text-xs text-cyan-300">
              3D
            </div>
          </div>
          <p className="mt-4 text-sm font-medium text-slate-100">
            {loadingStageLabel || 'Analyzing scan & preparing anatomical model'}
          </p>
          <p className="mt-1 text-xs text-slate-400">
            Validating diagnostic modality before rendering reference geometry
          </p>
        </div>
      )}

      {/* Low Visual Correspondence guard — never show unrelated placeholder lungs! */}
      {!rejectedState && !isLoading && (organKey === 'unknown' || lowCorrespondence) && (
        <div className="absolute inset-0 z-25 flex items-center justify-center bg-[#060a13]/94 p-6 text-center">
          <div className="max-w-md rounded-xl border border-amber-500/45 bg-[#16100a] p-6">
            <p className="font-mono text-[11px] uppercase tracking-wider text-amber-400">
              Correspondence Guard
            </p>
            <h3 className="mt-2 text-sm font-semibold leading-relaxed text-amber-100">
              {correspondenceMessage ||
                'LOW VISUAL CORRESPONDENCE — Anatomical visualization requires improved mapping.'}
            </h3>
            <p className="mt-2 text-xs leading-relaxed text-slate-300">
              No unrelated placeholder organ model was rendered because organ identity, laterality, or anatomical coordinates could not be reliably mapped.
            </p>
          </div>
        </div>
      )}

      {/* Radiological Orientation Badges (Anterior/Coronal view: RAD/ULN for wrist; R/L for bilateral torso/head) */}
      {!rejectedState &&
        !isLoading &&
        organKey !== 'unknown' &&
        !lowCorrespondence &&
        !/(lateral|sagittal|posterior|axial|transverse)/i.test(viewOrientation || '') && (
          <>
            <div
              className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 z-10 rounded bg-slate-950/75 border border-slate-700/70 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-cyan-200"
              title={
                organKey === 'wrist'
                  ? (laterality || '').toLowerCase() === 'left'
                    ? 'Ulnar (Pinky) Side'
                    : 'Radial (Thumb) Side'
                  : 'Patient Right'
              }
            >
              {organKey === 'wrist'
                ? (laterality || '').toLowerCase() === 'left'
                  ? 'ULN'
                  : 'RAD'
                : 'R'}
            </div>
            <div
              className="pointer-events-none absolute right-3 top-1/2 -translate-y-1/2 z-10 rounded bg-slate-950/75 border border-slate-700/70 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-cyan-200"
              title={
                organKey === 'wrist'
                  ? (laterality || '').toLowerCase() === 'left'
                    ? 'Radial (Thumb) Side'
                    : 'Ulnar (Pinky) Side'
                  : 'Patient Left'
              }
            >
              {organKey === 'wrist'
                ? (laterality || '').toLowerCase() === 'left'
                  ? 'RAD'
                  : 'ULN'
                : 'L'}
            </div>
          </>
        )}

      {/* Top-Left Minimal Model Label */}
      <div className="pointer-events-none absolute left-4 top-4 z-10 max-w-[68%]">
        <div className="pointer-events-auto med-surface-over-gl rounded-lg px-3.5 py-2">
          <div className="flex items-center gap-2">
            <h3 className="text-sm font-semibold text-slate-100 truncate">
              {catalogInfo.title}
            </h3>
            <button
              type="button"
              onClick={() => setInfoOpen((v) => !v)}
              className="rounded p-1 text-slate-400 hover:bg-slate-800 hover:text-cyan-300 transition-colors shrink-0"
              aria-label="Toggle organ information panel"
              title="Organ information"
            >
              <Info className="h-3.5 w-3.5" />
            </button>
          </div>
          <div className="mt-0.5 flex flex-wrap items-center gap-x-2 text-[11px] text-slate-400">
            <span>{catalogInfo.system}</span>
            <span aria-hidden="true">·</span>
            <span
              className={is2DXrayIllustrative ? 'text-amber-300/95' : 'text-cyan-300/90'}
              title={
                is2DXrayIllustrative
                  ? 'Single-projection 2D radiographs cannot directly measure 3D depth; geometry outside the imaged plane is illustrative.'
                  : undefined
              }
            >
              {is2DXrayIllustrative
                ? 'Illustrative Reconstruction (2D X-Ray)'
                : pipelineLabel || 'Illustrative 3D Reference Model'}
            </span>
          </div>
          {hasFractureMode && compareMode !== 'normal' && (
            <div className="mt-1 flex flex-wrap items-center gap-1.5 text-[10px] font-mono text-rose-300">
              <span>
                3D Fracture Reconstruction Active
                {abnormalities[0]?.fractureDetails
                  ? ` · ${abnormalities[0].fractureDetails.fractureType.replace(/_/g, ' ').toUpperCase()} (${abnormalities[0].fractureDetails.affectedBone.replace(/_/g, ' ')})`
                  : ''}
              </span>
            </div>
          )}
        </div>
      </div>

      {/* Explicit Explanatory Banner when Exploded Fragment View is Active */}
      {explodedFragments && hasFractureMode && compareMode !== 'normal' && !rejectedState && !isLoading && (
        <div className="pointer-events-none absolute inset-x-0 top-20 z-15 flex justify-center px-4">
          <div className="rounded-lg border border-amber-500/60 bg-[#1a1106]/95 px-3 py-1.5 text-center text-[11px] font-mono text-amber-200 shadow-lg">
            EXPLODED FRAGMENT VIEW — Explanatory separation only (NOT actual anatomical displacement)
          </div>
        </div>
      )}

      {/* Top-Right Quick Camera Actions */}
      <div className="absolute right-4 top-4 z-10 flex items-center gap-1 med-surface-over-gl rounded-lg p-1">
        <button
          type="button"
          onClick={() => handleZoom(0.8)}
          className="rounded p-1.5 text-slate-300 hover:bg-slate-800 hover:text-cyan-300 transition-colors"
          aria-label="Zoom in"
          title="Zoom in"
        >
          <ZoomIn className="h-4 w-4" />
        </button>
        <button
          type="button"
          onClick={() => handleZoom(1.25)}
          className="rounded p-1.5 text-slate-300 hover:bg-slate-800 hover:text-cyan-300 transition-colors"
          aria-label="Zoom out"
          title="Zoom out"
        >
          <ZoomOut className="h-4 w-4" />
        </button>
        <button
          type="button"
          onClick={handleResetView}
          className="rounded p-1.5 text-slate-300 hover:bg-slate-800 hover:text-cyan-300 transition-colors"
          aria-label="Reset camera view"
          title="Reset view"
        >
          <RotateCcw className="h-4 w-4" />
        </button>
        <button
          type="button"
          onClick={handleExportGlb}
          disabled={
            rejectedState ||
            isLoading ||
            organKey === 'unknown' ||
            lowCorrespondence ||
            isExportingGlb
          }
          className="rounded p-1.5 text-slate-300 hover:bg-slate-800 hover:text-cyan-300 transition-colors disabled:opacity-40"
          aria-label="Export 3D GLB model"
          title="Export 3D fragment mesh (.glb)"
        >
          <Download className="h-4 w-4" />
        </button>
        <button
          type="button"
          onClick={() => setIsFullscreen((v) => !v)}
          className="rounded p-1.5 text-slate-300 hover:bg-slate-800 hover:text-cyan-300 transition-colors"
          aria-label={isFullscreen ? 'Exit fullscreen' : 'Fullscreen 3D view'}
          title={isFullscreen ? 'Exit fullscreen' : 'Fullscreen'}
        >
          {isFullscreen ? <Minimize2 className="h-4 w-4" /> : <Maximize2 className="h-4 w-4" />}
        </button>
      </div>

      {/* Split Comparison Headers */}
      {compareMode === 'split' && !rejectedState && !isLoading && (
        <div className="pointer-events-none absolute inset-x-0 top-20 z-10 flex justify-around px-6 text-[11px] font-medium">
          <span className="med-surface-over-gl rounded px-2.5 py-1 text-slate-300">
            Normal Reference Anatomy
          </span>
          <span className="med-surface-over-gl rounded px-2.5 py-1 text-cyan-300">
            {abnormalities.length > 0 ? 'With Mapped Findings' : 'Screened Reference'}
          </span>
        </div>
      )}

      {/* Projected 3D Anatomical Callout Labels */}
      {showLabels && !rejectedState && !isLoading && compareMode !== 'split' && (
        <div className="pointer-events-none absolute inset-0 z-10 overflow-hidden">
          {labels.map((lbl) =>
            lbl.visible ? (
              <div
                key={lbl.id}
                style={{
                  transform: `translate3d(${Math.round(lbl.x)}px, ${Math.round(lbl.y)}px, 0) translate(-50%, -100%)`,
                }}
                className="absolute left-0 top-0"
              >
                <div
                  className={`whitespace-nowrap rounded px-2 py-0.5 text-[10px] font-medium tracking-wide ${
                    lbl.type === 'abnormality'
                      ? lbl.severity === 'high'
                        ? 'bg-rose-950/95 border border-rose-500/70 text-rose-200'
                        : 'bg-amber-950/95 border border-amber-500/70 text-amber-200'
                      : 'bg-[#090f1d]/85 border border-slate-700/70 text-slate-200'
                  }`}
                >
                  {(() => {
                    const text =
                      lbl.type === 'abnormality' && !showMeasurements
                        ? lbl.label.split(' · ')[0]
                        : lbl.label;
                    return lbl.type === 'abnormality' ? `⚠ ${text}` : text;
                  })()}
                </div>
              </div>
            ) : null
          )}
        </div>
      )}

      {/* Selected Part Inspection Toast */}
      {selectedPart && !infoOpen && !rejectedState && (
        <div className="absolute left-4 bottom-24 z-15 max-w-xs med-surface-over-gl rounded-lg p-3">
          <div className="flex items-start justify-between gap-2">
            <div>
              <p className="text-xs font-semibold text-cyan-300">{selectedPart.name}</p>
              <p className="mt-0.5 text-[11px] leading-relaxed text-slate-300">
                {selectedPart.description}
              </p>
            </div>
            <button
              type="button"
              onClick={() => setSelectedPart(null)}
              className="rounded p-0.5 text-slate-400 hover:text-slate-100"
              aria-label="Close part details"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      )}

      {/* Collapsible Organ Information Drawer */}
      {infoOpen && (
        <div className="absolute left-4 top-20 z-20 max-w-sm med-surface-over-gl rounded-xl p-4 shadow-2xl">
          <div className="flex items-start justify-between gap-3">
            <div>
              <p className="text-[11px] font-mono uppercase tracking-wider text-cyan-400">
                Organ Reference Panel
              </p>
              <h4 className="mt-0.5 text-sm font-semibold text-slate-100">
                {catalogInfo.title}
              </h4>
            </div>
            <button
              type="button"
              onClick={() => setInfoOpen(false)}
              className="rounded p-1 text-slate-400 hover:bg-slate-800 hover:text-slate-100"
              aria-label="Close organ info"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
          <p className="mt-2 text-xs leading-relaxed text-slate-300">{catalogInfo.summary}</p>
          <div className="mt-3">
            <p className="text-[11px] font-medium text-slate-400">Key anatomical structures</p>
            <ul className="mt-1 space-y-1 text-xs text-slate-300">
              {catalogInfo.keyStructures.map((item) => (
                <li key={item} className="flex items-start gap-2">
                  <span className="mt-1.5 h-1 w-1 rounded-full bg-cyan-400 shrink-0" />
                  <span>{item}</span>
                </li>
              ))}
            </ul>
          </div>
          <p className="mt-3 border-t border-slate-800 pt-2.5 text-[11px] text-slate-400">
            <strong className="text-slate-300">Cross-section tip:</strong>{' '}
            {catalogInfo.internalCrossSectionNote}
          </p>
          <p className="mt-2 text-[11px] text-amber-300/90">
            Patient-specific reconstruction requires calibrated multi-slice CT/MRI DICOM series. This model is an illustrative anatomical reference.
          </p>
        </div>
      )}

      {/* Optional Organ Reference Switcher (for standalone 3D explorer mode) */}
      {showOrganSwitcher && onSelectOrgan && (
        <div className="absolute right-4 top-16 z-10 flex flex-wrap justify-end gap-1 max-w-[320px]">
          {organChoices.map((org) => (
            <button
              key={org.key}
              type="button"
              onClick={() => onSelectOrgan(org.key)}
              className={`rounded-md px-2.5 py-1 text-[11px] font-medium transition-colors whitespace-nowrap shrink-0 ${
                organKey === org.key
                  ? 'bg-cyan-500/20 border border-cyan-400/50 text-cyan-200'
                  : 'med-surface-over-gl text-slate-400 hover:text-slate-100'
              }`}
            >
              {org.label}
            </button>
          ))}
        </div>
      )}

      {/* Unified Collapsible Bottom Control Dock (Zero Viewport Occlusion) */}
      <div className="pointer-events-none absolute inset-x-0 bottom-3 z-20 flex flex-col items-center px-3">
        <button
          type="button"
          onClick={() => setDockOpen((v) => !v)}
          className="pointer-events-auto mb-1.5 inline-flex items-center gap-1.5 rounded-t-md med-surface-over-gl px-3 py-1 text-[11px] font-medium text-slate-300 hover:text-cyan-300 transition-colors whitespace-nowrap"
        >
          {dockOpen ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronUp className="h-3.5 w-3.5" />}
          {dockOpen ? 'Hide Controls' : 'Show Controls'}
        </button>

        {dockOpen && (
          <div className="pointer-events-auto med-surface-over-gl flex flex-wrap items-center justify-center gap-x-3 gap-y-2 rounded-xl px-3.5 py-2.5 max-w-[96%]">
            {/* Normal vs Affected Comparison */}
            <div className="flex items-center gap-1 rounded-lg bg-slate-950/70 p-0.5">
              {(['affected', 'normal', 'split'] as CompareMode[]).map((mode) => (
                <button
                  key={mode}
                  type="button"
                  onClick={() => setCompareMode(mode)}
                  className={`inline-flex items-center gap-1 rounded-md px-2.5 py-1 text-[11px] font-medium transition-colors whitespace-nowrap shrink-0 ${
                    compareMode === mode
                      ? 'bg-cyan-500/20 text-cyan-200'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {mode === 'split' && <Columns2 className="h-3 w-3" />}
                  {mode === 'affected' ? 'Findings' : mode === 'normal' ? 'Normal' : 'Compare'}
                </button>
              ))}
            </div>

            {/* Cross-Section Slicing Controls */}
            <div className="flex items-center gap-1.5">
              <Scissors className="h-3.5 w-3.5 text-slate-400 shrink-0" />
              <div className="flex items-center gap-0.5 rounded-lg bg-slate-950/70 p-0.5">
                {(['off', 'axial', 'sagittal', 'coronal'] as SliceAxis[]).map((ax) => (
                  <button
                    key={ax}
                    type="button"
                    onClick={() => {
                      setSliceAxis(ax);
                      if (ax !== 'off' && sliceAxis === 'off') setSliceOffset(0);
                    }}
                    className={`rounded-md px-2 py-1 text-[11px] font-medium capitalize transition-colors whitespace-nowrap shrink-0 ${
                      sliceAxis === ax
                        ? 'bg-violet-500/25 text-violet-200'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    {ax === 'off' ? 'Solid' : ax}
                  </button>
                ))}
              </div>
              {sliceAxis !== 'off' && (
                <div className="flex items-center gap-1.5 pl-1">
                  <input
                    type="range"
                    min={-1.35}
                    max={1.35}
                    step={0.05}
                    value={sliceOffset}
                    onChange={(e) => setSliceOffset(Number(e.target.value))}
                    aria-label="Cross-section slice depth"
                    className="w-20 accent-violet-400 cursor-pointer"
                  />
                  <span className="w-9 font-mono text-[10px] text-slate-300 tabular-nums">
                    {sliceOffset.toFixed(2)}
                  </span>
                </div>
              )}
            </div>

            {/* Layer Visibility: X-ray Shell, Markers & Labels */}
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => setXrayShell((v) => !v)}
                className={`inline-flex items-center gap-1 rounded-md px-2.5 py-1 text-[11px] font-medium border transition-colors whitespace-nowrap shrink-0 ${
                  xrayShell
                    ? 'border-cyan-400/50 bg-cyan-500/15 text-cyan-200'
                    : 'border-slate-700/80 text-slate-300 hover:border-slate-500'
                }`}
              >
                <Layers className="h-3.5 w-3.5" />
                X-Ray Shell
              </button>
              <button
                type="button"
                onClick={() => setShowMarkers((v) => !v)}
                className={`inline-flex items-center gap-1 rounded-md px-2.5 py-1 text-[11px] font-medium border transition-colors whitespace-nowrap shrink-0 ${
                  showMarkers
                    ? 'border-amber-400/50 bg-amber-500/15 text-amber-200'
                    : 'border-slate-700/80 text-slate-300 hover:border-slate-500'
                }`}
              >
                Markers
              </button>
              <button
                type="button"
                onClick={() => setShowUncertainty(!showUncertainty)}
                className={`inline-flex items-center gap-1 rounded-md px-2.5 py-1 text-[11px] font-medium border transition-colors whitespace-nowrap shrink-0 ${
                  showUncertainty
                    ? 'border-sky-400/60 bg-sky-500/20 text-sky-200'
                    : 'border-slate-700/80 text-slate-300 hover:border-sky-400/50'
                }`}
                title="Toggle independent 3D EGASI Uncertainty Visualization Layer"
              >
                Uncertainty
              </button>
              <button
                type="button"
                onClick={() => setShowLabels((v) => !v)}
                className={`inline-flex items-center gap-1 rounded-md px-2.5 py-1 text-[11px] font-medium border transition-colors whitespace-nowrap shrink-0 ${
                  showLabels
                    ? 'border-cyan-400/50 bg-cyan-500/15 text-cyan-200'
                    : 'border-slate-700/80 text-slate-300 hover:border-slate-500'
                }`}
              >
                <Tag className="h-3.5 w-3.5" />
                Labels
              </button>
              <button
                type="button"
                onClick={() => setShowMeasurements((v) => !v)}
                className={`inline-flex items-center gap-1 rounded-md px-2.5 py-1 text-[11px] font-medium border transition-colors whitespace-nowrap shrink-0 ${
                  showMeasurements
                    ? 'border-cyan-400/50 bg-cyan-500/15 text-cyan-200'
                    : 'border-slate-700/80 text-slate-300 hover:border-slate-500'
                }`}
              >
                <Ruler className="h-3.5 w-3.5" />
                Measurements
              </button>
              {hasFractureMode && compareMode !== 'normal' && (
                <button
                  type="button"
                  onClick={() => setExplodedFragments((v) => !v)}
                  className={`inline-flex items-center gap-1 rounded-md px-2.5 py-1 text-[11px] font-medium border transition-colors whitespace-nowrap shrink-0 ${
                    explodedFragments
                      ? 'border-amber-400/70 bg-amber-500/20 text-amber-200'
                      : 'border-slate-700/80 text-slate-300 hover:border-amber-400/50 hover:text-amber-200'
                  }`}
                  title="Explanatory separation of fracture fragments (not real clinical displacement)"
                >
                  <UnfoldVertical className="h-3.5 w-3.5" />
                  {explodedFragments ? 'Exploded (Explanatory)' : 'Explode Fragments'}
                </button>
              )}
            </div>

            {/* Minimal Uncertainty Layer Bar (only shown when Uncertainty overlay is toggled ON) */}
            {showUncertainty && compareMode !== 'normal' && (
              <div className="flex flex-wrap items-center justify-center gap-x-3 gap-y-1.5 w-full border-t border-slate-800/80 pt-2 text-[10px]">
                <label className="flex items-center gap-1.5 text-slate-300">
                  <span className="font-mono text-sky-300">Alg:</span>
                  <select
                    value={uncertaintyAlgorithm}
                    onChange={(e) => setUncertaintyAlgorithm(e.target.value as UncertaintyAlgorithmId)}
                    aria-label="Select uncertainty algorithm"
                    className="rounded border border-slate-700 bg-slate-950 px-1.5 py-0.5 text-[10px] font-mono text-slate-200"
                  >
                    {EGASI_UNCERTAINTY_ALGORITHMS.map((alg) => (
                      <option key={alg.algorithmId} value={alg.algorithmId}>
                        {alg.algorithmId}: {alg.name}
                      </option>
                    ))}
                  </select>
                </label>

                <label className="flex items-center gap-1.5 text-slate-300">
                  <span className="font-mono text-sky-300">Opacity:</span>
                  <input
                    type="range"
                    min={0.15}
                    max={1}
                    step={0.05}
                    value={uncertaintyOpacity}
                    onChange={(e) => setUncertaintyOpacity(Number(e.target.value))}
                    aria-label="Uncertainty overlay opacity"
                    className="w-16 accent-sky-400 cursor-pointer"
                  />
                  <span className="w-7 font-mono tabular-nums text-slate-400">
                    {Math.round(uncertaintyOpacity * 100)}%
                  </span>
                </label>

                <div className="flex flex-wrap items-center gap-2 font-mono text-[10px] text-slate-300">
                  <span className="inline-flex items-center gap-1">
                    <span className="h-2 w-2 rounded-full bg-blue-500" />
                    Low
                  </span>
                  <span className="inline-flex items-center gap-1">
                    <span className="h-2 w-2 rounded-full bg-yellow-400" />
                    Med
                  </span>
                  <span className="inline-flex items-center gap-1">
                    <span className="h-2 w-2 rounded-full bg-red-500" />
                    High
                  </span>
                  <span className="inline-flex items-center gap-1">
                    <span className="h-2 w-2 rounded-full bg-slate-400" />
                    Unknown
                  </span>
                  <span className="text-slate-400">· Uncertainty ≠ Severity</span>
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Discreet interaction hint when no labels conflict */}
      {!compact && !rejectedState && !isLoading && (
        <div className="pointer-events-none absolute right-4 bottom-24 z-10 hidden xl:flex items-center gap-1.5 text-[10px] text-slate-500">
          <Eye className="h-3 w-3" />
          <span>Drag to rotate 360° · Scroll to zoom · Click organ parts to inspect</span>
        </div>
      )}
    </div>
  );
};
