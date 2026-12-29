import * as THREE from 'three';
import type {
  AbnormalityFinding,
  OrganKey,
  PatientMeshPayload,
  UncertaintyAlgorithmId,
  UncertaintyAnalysisResponse,
} from '../types/medical';
import { uncertaintyToRgba } from '../utils/egasiUncertainty';
import type { ProceduralTextureSet } from './anatomicalTextures';

export interface OrganCatalogInfo {
  key: OrganKey;
  title: string;
  system: string;
  summary: string;
  keyStructures: string[];
  commonModalities: string[];
  internalCrossSectionNote: string;
}

export const ORGAN_CATALOG: Record<OrganKey, OrganCatalogInfo> = {
  lungs: {
    key: 'lungs',
    title: 'Thoracic Lungs & Airway Tree',
    system: 'Respiratory System',
    summary:
      'Bilateral pulmonary lobes enclosed in pleural membranes, ventilated via the cartilaginous trachea and bifurcating bronchial tree flanking the central cardiac silhouette.',
    keyStructures: [
      'Right Lung (Superior, Middle, Inferior Lobes)',
      'Left Lung (Superior, Inferior Lobes + Cardiac Notch)',
      'Trachea & Cartilaginous Rings',
      'Mainstem Bronchi & Secondary Branches',
      'Diaphragm Dome & Ribcage Reference Frame',
    ],
    commonModalities: ['X-ray (PA/Lateral)', 'CT Thorax', 'PET/CT'],
    internalCrossSectionNote: 'Slice along coronal or axial planes to expose the branching bronchial tree inside the pulmonary parenchyma.',
  },
  brain: {
    key: 'brain',
    title: 'Cerebrum, Cerebellum & Brainstem',
    system: 'Central Nervous System',
    summary:
      'Paired cerebral hemispheres featuring folded cortical gyri and sulci, connected by the corpus callosum above the furrowed cerebellum and descending pons/medulla.',
    keyStructures: [
      'Left & Right Cerebral Hemispheres',
      'Lateral Ventricles (Deep Internal Pair)',
      'Corpus Callosum White-Matter Arch',
      'Cerebellar Hemispheres',
      'Pons & Medulla Oblongata Brainstem',
    ],
    commonModalities: ['MRI (T1/T2/FLAIR)', 'CT Head', 'MRA'],
    internalCrossSectionNote: 'Use axial or sagittal slicing to reveal the deep lateral ventricles and corpus callosum arch.',
  },
  heart: {
    key: 'heart',
    title: 'Cardiac Chambers & Great Vessels',
    system: 'Cardiovascular System',
    summary:
      'Four-chambered muscular pump positioned obliquely in the mediastinum with aortic arch, pulmonary trunk, venae cavae, and branching epicardial coronary arteries.',
    keyStructures: [
      'Left & Right Ventricles',
      'Left & Right Atria',
      'Aortic Arch & Supra-Aortic Branches',
      'Pulmonary Trunk & Superior Vena Cava',
      'Anterior Coronary Arterial Branches',
    ],
    commonModalities: ['Echocardiogram (Ultrasound)', 'CT Angiography', 'Cardiac MRI'],
    internalCrossSectionNote: 'Cut along coronal or axial planes to inspect internal ventricular chamber geometry.',
  },
  liver: {
    key: 'liver',
    title: 'Hepatobiliary System (Liver & Gallbladder)',
    system: 'Digestive & Metabolic System',
    summary:
      'Wedge-shaped largest internal organ composed of tapered right and left hepatic lobes, falciform ligament divider, inferior gallbladder, and portal venous inflow.',
    keyStructures: [
      'Right & Left Hepatic Lobes',
      'Falciform Ligament Plane',
      'Gallbladder & Cystic Duct',
      'Hepatic Portal Vein & IVC',
      'Intrahepatic Biliary Branches',
    ],
    commonModalities: ['Abdominal CT', 'Ultrasound', 'MRI Abdomen'],
    internalCrossSectionNote: 'Slice coronally or axially to visualize internal portal venous branches.',
  },
  kidney: {
    key: 'kidney',
    title: 'Bilateral Renal System & Ureters',
    system: 'Renal / Urinary System',
    summary:
      'Retroperitoneal bean-shaped paired kidneys with adrenal glands superiorly, central renal sinus, internal medullary pyramids, renal vascular pedicle, and descending ureters.',
    keyStructures: [
      'Right & Left Renal Cortex',
      'Medullary Pyramids & Calyces',
      'Renal Pelvis & Descending Ureters',
      'Abdominal Aorta & Renal Arteries',
      'Inferior Vena Cava & Adrenal Glands',
    ],
    commonModalities: ['Renal Ultrasound', 'CT KUB / Abdomen', 'MRI'],
    internalCrossSectionNote: 'Use coronal clipping to inspect the internal renal pyramids and calyceal collecting system.',
  },
  spine: {
    key: 'spine',
    title: 'Articulated Vertebral Column',
    system: 'Musculoskeletal / Axial Skeleton',
    summary:
      'Stacked vertebral bodies cushioned by intervertebral discs, featuring posterior spinous and transverse processes protecting the central spinal canal and nerve roots.',
    keyStructures: [
      'Vertebral Bodies (Cortical & Trabecular)',
      'Intervertebral Fibrocartilage Discs',
      'Spinous & Transverse Processes',
      'Central Spinal Canal & Cord',
      'Laminae & Articular Pillars',
    ],
    commonModalities: ['Spine MRI', 'CT Spine', 'X-ray (AP/Lateral)'],
    internalCrossSectionNote: 'Slice sagittally or axially to observe the intervertebral discs and central spinal canal.',
  },
  bone: {
    key: 'bone',
    title: 'Long Bone Cortical & Trabecular Structure',
    system: 'Musculoskeletal System',
    summary:
      'Articulated diaphysis shaft with dense cortical outer shell, proximal and distal epiphyses, cartilage articular caps, and inner medullary canal.',
    keyStructures: [
      'Proximal Epiphysis & Articular Head',
      'Cortical Diaphysis Shaft',
      'Medullary Canal (Internal Core)',
      'Metaphyseal Flare & Growth Zone',
      'Distal Condyles',
    ],
    commonModalities: ['X-ray', 'CT Extremity', 'MRI'],
    internalCrossSectionNote: 'Use sagittal or coronal slicing to inspect the medullary cavity inside the cortical shaft.',
  },
  wrist: {
    key: 'wrist',
    title: 'Wrist Joint & Distal Forearm (Radius / Ulna)',
    system: 'Musculoskeletal / Upper Extremity',
    summary:
      'Articulated distal radius and ulna supporting the proximal and distal carpal rows (scaphoid, lunate, triquetrum, pisiform, trapezium, trapezoid, capitate, hamate) and five metacarpal bases.',
    keyStructures: [
      'Distal Radius & Radial Styloid Process',
      'Distal Ulna, Head & Ulnar Styloid',
      'Proximal Carpal Row (Scaphoid, Lunate, Triquetrum, Pisiform)',
      'Distal Carpal Row (Trapezium, Trapezoid, Capitate, Hamate)',
      'Metacarpals I–V & Internal Trabecular Core',
    ],
    commonModalities: ['Wrist X-ray (PA / Lateral / Oblique)', 'CT Wrist', 'MRI Wrist'],
    internalCrossSectionNote: 'Slice coronally or sagittally to inspect the trabecular metaphysis and cortical shell of the distal radius.',
  },
  unknown: {
    key: 'unknown',
    title: 'Anatomical Reference Frame',
    system: 'General Reference',
    summary:
      'Illustrative reference model shown when an uploaded medical image spans multiple regions or when the specific organ system could not be uniquely classified.',
    keyStructures: [
      'Thoracic Reference Volume',
      'Spinal Axis Column',
      'Cranial Reference Node',
    ],
    commonModalities: ['X-ray', 'CT Scan', 'MRI', 'Ultrasound'],
    internalCrossSectionNote: 'Upload a targeted single-region scan to view its dedicated anatomical organ system.',
  },
};

export interface UncertaintyOverlayOptions {
  enabled: boolean;
  algorithmId: UncertaintyAlgorithmId;
  opacity: number;
  result?: UncertaintyAnalysisResponse | null;
}

export interface BuiltOrganModel {
  group: THREE.Group;
  shellMaterials: Array<{ mat: THREE.MeshPhysicalMaterial | THREE.MeshStandardMaterial; baseOpacity: number }>;
  internalMaterials: Array<THREE.MeshPhysicalMaterial | THREE.MeshStandardMaterial>;
  disposables: Array<{ dispose: () => void }>;
  markerGroup: THREE.Group;
  uncertaintyGroup?: THREE.Group;
  boundingRadius: number;
  fractureMeta?: {
    fractureCount: number;
    hasFragments: boolean;
    summaryLabel: string | null;
  };
  labelAnchors: Array<{
    id: string;
    label: string;
    position: THREE.Vector3;
    type: 'organ' | 'abnormality';
    severity?: string;
    detail?: string;
  }>;
}

function tagPart(
  obj: THREE.Object3D,
  name: string,
  description: string,
  isShell = false
) {
  obj.userData.partName = name;
  obj.userData.partDescription = description;
  obj.userData.isShell = isShell;
}

function createOrganicDeformedGeometry(
  base: THREE.BufferGeometry,
  deform: (v: THREE.Vector3) => void
): THREE.BufferGeometry {
  const pos = base.attributes.position;
  const v = new THREE.Vector3();
  for (let i = 0; i < pos.count; i++) {
    v.fromBufferAttribute(pos, i);
    deform(v);
    pos.setXYZ(i, v.x, v.y, v.z);
  }
  pos.needsUpdate = true;
  base.computeVertexNormals();
  return base;
}

function buildLungs(
  textures: ProceduralTextureSet,
  shellMats: BuiltOrganModel['shellMaterials'],
  internalMats: BuiltOrganModel['internalMaterials'],
  disposables: BuiltOrganModel['disposables'],
  clippingPlanes: THREE.Plane[]
): { group: THREE.Group; anchors: BuiltOrganModel['labelAnchors'] } {
  const group = new THREE.Group();

  const lungMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#53b7cf'),
    map: textures.lungColor,
    bumpMap: textures.lungBump,
    bumpScale: 0.045,
    roughness: 0.42,
    metalness: 0.05,
    clearcoat: 0.42,
    clearcoatRoughness: 0.35,
    transparent: true,
    opacity: 0.72,
    side: THREE.DoubleSide,
    clippingPlanes,
    depthWrite: true,
  });
  shellMats.push({ mat: lungMat, baseOpacity: 0.72 });
  disposables.push(lungMat);

  const airwayMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#b6d4e8'),
    roughness: 0.48,
    metalness: 0.12,
    side: THREE.DoubleSide,
    clippingPlanes,
  });
  internalMats.push(airwayMat);
  disposables.push(airwayMat);

  const heartMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#7c5296'),
    map: textures.heartColor,
    roughness: 0.52,
    metalness: 0.04,
    clearcoat: 0.3,
    transparent: true,
    opacity: 0.62,
    side: THREE.DoubleSide,
    clippingPlanes,
  });
  shellMats.push({ mat: heartMat, baseOpacity: 0.62 });
  disposables.push(heartMat);

  const ribMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#94a3b8'),
    roughness: 0.38,
    metalness: 0.25,
    transparent: true,
    opacity: 0.14,
    depthWrite: false,
    clippingPlanes,
  });
  shellMats.push({ mat: ribMat, baseOpacity: 0.14 });
  disposables.push(ribMat);

  const createLungMesh = (side: -1 | 1) => {
    const g = createOrganicDeformedGeometry(new THREE.SphereGeometry(0.76, 48, 40), (v) => {
      // Taller cone-like pulmonary shape with domed apex and concave base
      const ny = v.y / 0.76; // -1 to 1
      v.y *= 1.52;
      const taper = THREE.MathUtils.lerp(1.16, 0.48, (ny + 1) * 0.5);
      v.x *= taper * (side === -1 ? 0.96 : 0.88);
      v.z *= taper * 0.86;
      // Medial flattening toward mediastinum
      if (Math.sign(v.x) === -side) {
        v.x *= 0.52;
      }
      // Left lung cardiac notch
      if (side === 1 && v.x < 0.08 && v.y < 0.2 && v.y > -0.82 && v.z > -0.2) {
        v.x += 0.2 * (1 - Math.abs(v.y + 0.3) / 0.6);
      }
      // Diaphragmatic concavity at bottom
      if (v.y < -0.78) {
        const radial = Math.sqrt(v.x * v.x + v.z * v.z);
        v.y += Math.max(0, 0.34 - radial * 0.36);
      }
      // Gentle costal ridge modulation
      v.x += Math.sin(v.y * 9.5) * 0.015;
    });
    disposables.push(g);
    const mesh = new THREE.Mesh(g, lungMat);
    mesh.position.set(side * 0.76, -0.05, 0);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    mesh.renderOrder = 2;
    tagPart(
      mesh,
      side === -1 ? 'Right Lung' : 'Left Lung',
      side === -1
        ? 'Three-lobed right pulmonary volume (superior, middle, inferior lobes).'
        : 'Two-lobed left pulmonary volume with medial cardiac notch.',
      true
    );
    return mesh;
  };

  group.add(createLungMesh(-1));
  group.add(createLungMesh(1));

  // Trachea tube + cartilaginous rings
  const tracheaCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(0, 1.72, -0.02),
    new THREE.Vector3(0, 1.25, -0.01),
    new THREE.Vector3(0, 0.78, 0.0),
  ]);
  const tracheaGeo = new THREE.TubeGeometry(tracheaCurve, 24, 0.13, 18, false);
  disposables.push(tracheaGeo);
  const trachea = new THREE.Mesh(tracheaGeo, airwayMat);
  tagPart(trachea, 'Trachea', 'Cartilage-reinforced main conducting airway.');
  group.add(trachea);

  const ringGeo = new THREE.TorusGeometry(0.145, 0.019, 10, 22);
  disposables.push(ringGeo);
  for (let i = 0; i < 9; i++) {
    const ring = new THREE.Mesh(ringGeo, airwayMat);
    ring.rotation.x = Math.PI / 2;
    ring.position.set(0, 0.88 + i * 0.095, -0.01);
    tagPart(ring, 'Tracheal Cartilage', 'C-shaped hyaline cartilage ring maintaining airway patency.');
    group.add(ring);
  }

  // Bifurcating bronchial trees (visible through translucent lungs and in cross-section)
  const addBranch = (pts: THREE.Vector3[], radius: number, name: string) => {
    const curve = new THREE.CatmullRomCurve3(pts);
    const geo = new THREE.TubeGeometry(curve, 18, radius, 12, false);
    disposables.push(geo);
    const mesh = new THREE.Mesh(geo, airwayMat);
    tagPart(mesh, name, 'Intrapulmonary conducting bronchus branching into lobar segments.');
    group.add(mesh);
  };

  for (const side of [-1, 1] as const) {
    // Primary bronchus
    addBranch(
      [
        new THREE.Vector3(0, 0.78, 0),
        new THREE.Vector3(side * 0.34, 0.56, 0.02),
        new THREE.Vector3(side * 0.62, 0.25, 0.03),
      ],
      0.088,
      side === -1 ? 'Right Main Bronchus' : 'Left Main Bronchus'
    );
    // Upper lobar
    addBranch(
      [
        new THREE.Vector3(side * 0.38, 0.52, 0.02),
        new THREE.Vector3(side * 0.68, 0.64, 0.08),
        new THREE.Vector3(side * 0.88, 0.82, 0.02),
      ],
      0.048,
      'Superior Lobar Bronchus'
    );
    // Middle / Lingular
    addBranch(
      [
        new THREE.Vector3(side * 0.52, 0.36, 0.03),
        new THREE.Vector3(side * 0.86, 0.14, 0.2),
        new THREE.Vector3(side * 1.04, -0.05, 0.12),
      ],
      0.042,
      'Middle / Lingular Bronchus'
    );
    // Lower lobar branches
    addBranch(
      [
        new THREE.Vector3(side * 0.62, 0.25, 0.03),
        new THREE.Vector3(side * 0.84, -0.24, -0.05),
        new THREE.Vector3(side * 0.98, -0.66, -0.14),
      ],
      0.046,
      'Inferior Lobar Bronchus'
    );
    addBranch(
      [
        new THREE.Vector3(side * 0.72, -0.05, -0.02),
        new THREE.Vector3(side * 1.06, -0.45, 0.12),
      ],
      0.034,
      'Basal Segmental Bronchus'
    );
  }

  // Subtle central cardiac silhouette
  const medHeartGeo = createOrganicDeformedGeometry(new THREE.SphereGeometry(0.46, 32, 24), (v) => {
    v.y *= 1.18;
    v.z *= 0.82;
    v.x *= 0.92;
    if (v.y < 0) {
      v.x += v.y * -0.18;
    }
  });
  disposables.push(medHeartGeo);
  const medHeart = new THREE.Mesh(medHeartGeo, heartMat);
  medHeart.position.set(0.18, -0.28, 0.14);
  medHeart.rotation.z = -0.22;
  medHeart.renderOrder = 1;
  tagPart(medHeart, 'Cardiac Silhouette', 'Mediastinal position of the heart between the left and right lungs.', true);
  group.add(medHeart);

  // Subtle anatomical ribcage arcs for spatial framing
  for (let i = 0; i < 6; i++) {
    const y = 0.78 - i * 0.34;
    const rx = THREE.MathUtils.lerp(1.22, 1.48, Math.sin((i / 5) * Math.PI * 0.72));
    const rz = THREE.MathUtils.lerp(0.72, 0.88, Math.sin((i / 5) * Math.PI * 0.72));
    const pts: THREE.Vector3[] = [];
    for (let a = 0; a <= 18; a++) {
      const theta = -Math.PI * 0.92 + (a / 18) * Math.PI * 1.84;
      pts.push(new THREE.Vector3(Math.sin(theta) * rx, y - Math.cos(theta) * 0.16, Math.cos(theta) * rz));
    }
    const rCurve = new THREE.CatmullRomCurve3(pts);
    const rGeo = new THREE.TubeGeometry(rCurve, 28, 0.024, 6, false);
    disposables.push(rGeo);
    const rib = new THREE.Mesh(rGeo, ribMat);
    tagPart(rib, 'Costal Arch Reference', 'Translucent ribcage reference framing the pulmonary space.', true);
    group.add(rib);
  }

  return {
    group,
    anchors: [
      { id: 'lbl-r-lung', label: 'Right Lung', position: new THREE.Vector3(-0.98, 0.32, 0.25), type: 'organ' },
      { id: 'lbl-l-lung', label: 'Left Lung', position: new THREE.Vector3(0.95, 0.26, 0.25), type: 'organ' },
      { id: 'lbl-trachea', label: 'Trachea', position: new THREE.Vector3(0, 1.45, 0.18), type: 'organ' },
      { id: 'lbl-heart-sil', label: 'Cardiac Silhouette', position: new THREE.Vector3(0.24, -0.35, 0.56), type: 'organ' },
    ],
  };
}

function buildBrain(
  textures: ProceduralTextureSet,
  shellMats: BuiltOrganModel['shellMaterials'],
  internalMats: BuiltOrganModel['internalMaterials'],
  disposables: BuiltOrganModel['disposables'],
  clippingPlanes: THREE.Plane[]
): { group: THREE.Group; anchors: BuiltOrganModel['labelAnchors'] } {
  const group = new THREE.Group();

  const cortexMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#6fb5ec'),
    map: textures.brainColor,
    bumpMap: textures.brainBump,
    bumpScale: 0.085,
    roughness: 0.45,
    metalness: 0.04,
    clearcoat: 0.38,
    clearcoatRoughness: 0.4,
    transparent: true,
    opacity: 0.9,
    side: THREE.DoubleSide,
    clippingPlanes,
  });
  shellMats.push({ mat: cortexMat, baseOpacity: 0.9 });
  disposables.push(cortexMat);

  const cerebellumMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#5a8fc4'),
    bumpMap: textures.brainBump,
    bumpScale: 0.09,
    roughness: 0.52,
    metalness: 0.05,
    side: THREE.DoubleSide,
    clippingPlanes,
  });
  shellMats.push({ mat: cerebellumMat, baseOpacity: 1 });
  disposables.push(cerebellumMat);

  const deepMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#22d3ee'),
    roughness: 0.3,
    metalness: 0.15,
    transparent: true,
    opacity: 0.72,
    emissive: new THREE.Color('#083344'),
    emissiveIntensity: 0.55,
    side: THREE.DoubleSide,
    clippingPlanes,
  });
  internalMats.push(deepMat);
  disposables.push(deepMat);

  const stemMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#a7c2dc'),
    roughness: 0.5,
    metalness: 0.08,
    side: THREE.DoubleSide,
    clippingPlanes,
  });
  internalMats.push(stemMat);
  disposables.push(stemMat);

  // Dual Cerebral Hemispheres
  for (const side of [-1, 1] as const) {
    const hemiGeo = createOrganicDeformedGeometry(new THREE.SphereGeometry(0.84, 52, 42), (v) => {
      v.x *= 0.68;
      v.y *= 0.92;
      v.z *= 1.32;
      // Flatten longitudinal fissure face
      if (Math.sign(v.x) === -side) {
        v.x *= 0.24;
      }
      // Subtle temporal lobe protrusion
      if (v.y < 0 && v.z > -0.35 && v.z < 0.65 && Math.sign(v.x) === side) {
        v.x += side * 0.14 * Math.exp(-Math.pow((v.y + 0.38) * 2.2, 2));
      }
      // Subtle cortical fold displacement
      const fold =
        Math.sin(v.z * 9.5 + v.y * 5.2) * 0.028 +
        Math.cos(v.x * 11 + v.z * 6.5) * 0.022;
      v.addScaledVector(v.clone().normalize(), fold);
    });
    disposables.push(hemiGeo);
    const hemi = new THREE.Mesh(hemiGeo, cortexMat);
    hemi.position.set(side * 0.43, 0.22, 0.02);
    hemi.castShadow = true;
    hemi.receiveShadow = true;
    tagPart(
      hemi,
      side === -1 ? 'Right Cerebral Hemisphere' : 'Left Cerebral Hemisphere',
      'Folded cerebral cortex (frontal, parietal, temporal, and occipital lobes).',
      true
    );
    group.add(hemi);
  }

  // Deep internal Corpus Callosum arch
  const callosumCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(0, 0.24, 0.42),
    new THREE.Vector3(0, 0.46, 0.15),
    new THREE.Vector3(0, 0.42, -0.22),
    new THREE.Vector3(0, 0.2, -0.46),
  ]);
  const callosumGeo = new THREE.TubeGeometry(callosumCurve, 24, 0.11, 14, false);
  disposables.push(callosumGeo);
  const callosum = new THREE.Mesh(callosumGeo, stemMat);
  tagPart(callosum, 'Corpus Callosum', 'Major white-matter commissure bridging both cerebral hemispheres.');
  group.add(callosum);

  // Paired internal lateral ventricles (exposed clearly on slicing or X-ray mode)
  for (const side of [-1, 1] as const) {
    const vCurve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(side * 0.14, 0.24, 0.36),
      new THREE.Vector3(side * 0.18, 0.34, 0.0),
      new THREE.Vector3(side * 0.22, 0.22, -0.36),
      new THREE.Vector3(side * 0.32, -0.02, -0.14),
    ]);
    const vGeo = new THREE.TubeGeometry(vCurve, 20, 0.075, 12, false);
    disposables.push(vGeo);
    const vent = new THREE.Mesh(vGeo, deepMat);
    tagPart(vent, 'Lateral Ventricle', 'CSF-filled deep ventricular cavity within the cerebral hemisphere.');
    group.add(vent);
  }

  // Cerebellum (bilateral furrowed posterior lobes)
  for (const side of [-1, 1] as const) {
    const cbGeo = createOrganicDeformedGeometry(new THREE.SphereGeometry(0.4, 32, 24), (v) => {
      v.x *= 0.92;
      v.y *= 0.68;
      v.z *= 0.86;
      v.x += Math.sin(v.y * 26) * 0.018;
    });
    disposables.push(cbGeo);
    const cb = new THREE.Mesh(cbGeo, cerebellumMat);
    cb.position.set(side * 0.26, -0.48, -0.58);
    cb.castShadow = true;
    tagPart(cb, 'Cerebellum', 'Coordinates balance, posture, and fine motor execution.', true);
    group.add(cb);
  }

  // Brainstem (Pons & Medulla)
  const stemCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(0, -0.06, -0.04),
    new THREE.Vector3(0, -0.42, -0.12),
    new THREE.Vector3(0, -0.96, -0.22),
    new THREE.Vector3(0, -1.32, -0.25),
  ]);
  const stemGeo = new THREE.TubeGeometry(stemCurve, 20, 0.16, 16, false);
  disposables.push(stemGeo);
  const stem = new THREE.Mesh(stemGeo, stemMat);
  tagPart(stem, 'Brainstem', 'Pons and medulla oblongata linking cerebrum to spinal cord.');
  group.add(stem);

  const ponsGeo = new THREE.SphereGeometry(0.24, 24, 20);
  ponsGeo.scale(1.05, 0.88, 1.0);
  disposables.push(ponsGeo);
  const pons = new THREE.Mesh(ponsGeo, stemMat);
  pons.position.set(0, -0.34, -0.04);
  tagPart(pons, 'Pons', 'Anterior bulge of the brainstem relaying cortical signals.');
  group.add(pons);

  return {
    group,
    anchors: [
      { id: 'lbl-r-hemi', label: 'Right Hemisphere', position: new THREE.Vector3(-0.78, 0.55, 0.35), type: 'organ' },
      { id: 'lbl-l-hemi', label: 'Left Hemisphere', position: new THREE.Vector3(0.78, 0.55, 0.35), type: 'organ' },
      { id: 'lbl-cerebellum', label: 'Cerebellum', position: new THREE.Vector3(0.45, -0.52, -0.78), type: 'organ' },
      { id: 'lbl-stem', label: 'Brainstem', position: new THREE.Vector3(0, -1.08, 0.05), type: 'organ' },
    ],
  };
}

function buildHeart(
  textures: ProceduralTextureSet,
  shellMats: BuiltOrganModel['shellMaterials'],
  internalMats: BuiltOrganModel['internalMaterials'],
  disposables: BuiltOrganModel['disposables'],
  clippingPlanes: THREE.Plane[]
): { group: THREE.Group; anchors: BuiltOrganModel['labelAnchors'] } {
  const group = new THREE.Group();

  const myoMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#c0566b'),
    map: textures.heartColor,
    roughness: 0.42,
    metalness: 0.05,
    clearcoat: 0.48,
    clearcoatRoughness: 0.32,
    transparent: true,
    opacity: 0.86,
    side: THREE.DoubleSide,
    clippingPlanes,
  });
  shellMats.push({ mat: myoMat, baseOpacity: 0.86 });
  disposables.push(myoMat);

  const arteryMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#e05d67'),
    roughness: 0.36,
    metalness: 0.08,
    clippingPlanes,
  });
  internalMats.push(arteryMat);
  disposables.push(arteryMat);

  const veinMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#3b82f6'),
    roughness: 0.4,
    metalness: 0.1,
    clippingPlanes,
  });
  internalMats.push(veinMat);
  disposables.push(veinMat);

  // Ventricular body
  const ventGeo = createOrganicDeformedGeometry(new THREE.SphereGeometry(0.86, 48, 36), (v) => {
    v.y *= 1.24;
    v.z *= 0.88;
    v.x *= 0.96;
    if (v.y < 0) {
      const t = Math.abs(v.y) / 1.07;
      v.x *= 1 - t * 0.52;
      v.z *= 1 - t * 0.46;
      v.x += t * 0.38; // apex points left-inferior
    }
  });
  disposables.push(ventGeo);
  const vent = new THREE.Mesh(ventGeo, myoMat);
  vent.position.set(0.05, -0.22, 0);
  vent.castShadow = true;
  tagPart(vent, 'Ventricular Myocardium', 'Left and right ventricular chambers propelling systemic and pulmonary blood flow.', true);
  group.add(vent);

  // Atria
  const rAtriumGeo = new THREE.SphereGeometry(0.46, 28, 22);
  const lAtriumGeo = new THREE.SphereGeometry(0.42, 28, 22);
  disposables.push(rAtriumGeo, lAtriumGeo);
  const rAtrium = new THREE.Mesh(rAtriumGeo, myoMat);
  rAtrium.position.set(-0.56, 0.38, 0.02);
  const lAtrium = new THREE.Mesh(lAtriumGeo, myoMat);
  lAtrium.position.set(0.44, 0.44, -0.18);
  tagPart(rAtrium, 'Right Atrium', 'Receives deoxygenated venous return from venae cavae.', true);
  tagPart(lAtrium, 'Left Atrium', 'Receives oxygenated pulmonary venous blood.', true);
  group.add(rAtrium, lAtrium);

  // Aortic arch
  const aortaCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(0.04, 0.35, 0.12),
    new THREE.Vector3(-0.08, 1.15, 0.16),
    new THREE.Vector3(0.18, 1.48, -0.05),
    new THREE.Vector3(0.32, 1.1, -0.35),
    new THREE.Vector3(0.24, -0.25, -0.58),
  ]);
  const aortaGeo = new THREE.TubeGeometry(aortaCurve, 34, 0.2, 16, false);
  disposables.push(aortaGeo);
  const aorta = new THREE.Mesh(aortaGeo, arteryMat);
  tagPart(aorta, 'Aortic Arch', 'Primary systemic arterial trunk exiting the left ventricle.');
  group.add(aorta);

  // Supra-aortic branches
  for (const [bx, bz] of [
    [-0.08, 0.12],
    [0.06, 0.04],
    [0.19, -0.08],
  ]) {
    const bCurve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(bx, 1.38, bz),
      new THREE.Vector3(bx + 0.04, 1.78, bz),
    ]);
    const bGeo = new THREE.TubeGeometry(bCurve, 10, 0.065, 10, false);
    disposables.push(bGeo);
    group.add(new THREE.Mesh(bGeo, arteryMat));
  }

  // Pulmonary trunk
  const pulmCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(-0.18, 0.28, 0.34),
    new THREE.Vector3(-0.04, 0.88, 0.28),
    new THREE.Vector3(0.55, 0.96, 0.08),
  ]);
  const pulmGeo = new THREE.TubeGeometry(pulmCurve, 22, 0.16, 14, false);
  disposables.push(pulmGeo);
  const pulm = new THREE.Mesh(pulmGeo, veinMat);
  tagPart(pulm, 'Pulmonary Trunk', 'Routes deoxygenated blood from right ventricle to the lungs.');
  group.add(pulm);

  // Superior Vena Cava
  const svcCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(-0.62, 0.56, -0.08),
    new THREE.Vector3(-0.62, 1.48, -0.1),
  ]);
  const svcGeo = new THREE.TubeGeometry(svcCurve, 12, 0.15, 14, false);
  disposables.push(svcGeo);
  const svc = new THREE.Mesh(svcGeo, veinMat);
  tagPart(svc, 'Superior Vena Cava', 'Returns venous blood from upper body into right atrium.');
  group.add(svc);

  // Epicardial coronary artery branches
  const corCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(0.08, 0.42, 0.65),
    new THREE.Vector3(0.18, -0.02, 0.78),
    new THREE.Vector3(0.28, -0.58, 0.6),
    new THREE.Vector3(0.36, -1.04, 0.32),
  ]);
  const corGeo = new THREE.TubeGeometry(corCurve, 24, 0.036, 10, false);
  disposables.push(corGeo);
  const cor = new THREE.Mesh(corGeo, arteryMat);
  tagPart(cor, 'LAD Coronary Artery', 'Left anterior descending coronary branch supplying myocardium.');
  group.add(cor);

  return {
    group,
    anchors: [
      { id: 'lbl-aorta', label: 'Aortic Arch', position: new THREE.Vector3(0.1, 1.48, 0.18), type: 'organ' },
      { id: 'lbl-svc', label: 'Superior Vena Cava', position: new THREE.Vector3(-0.76, 1.15, 0.05), type: 'organ' },
      { id: 'lbl-vent', label: 'Left Ventricle', position: new THREE.Vector3(0.62, -0.45, 0.55), type: 'organ' },
      { id: 'lbl-cor', label: 'LAD Artery', position: new THREE.Vector3(0.24, -0.15, 0.85), type: 'organ' },
    ],
  };
}

function buildLiver(
  textures: ProceduralTextureSet,
  shellMats: BuiltOrganModel['shellMaterials'],
  internalMats: BuiltOrganModel['internalMaterials'],
  disposables: BuiltOrganModel['disposables'],
  clippingPlanes: THREE.Plane[]
): { group: THREE.Group; anchors: BuiltOrganModel['labelAnchors'] } {
  const group = new THREE.Group();

  const liverMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#7f6880'),
    map: textures.liverColor,
    roughness: 0.38,
    metalness: 0.06,
    clearcoat: 0.55,
    clearcoatRoughness: 0.25,
    transparent: true,
    opacity: 0.82,
    side: THREE.DoubleSide,
    clippingPlanes,
  });
  shellMats.push({ mat: liverMat, baseOpacity: 0.82 });
  disposables.push(liverMat);

  const gbMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#10b981'),
    roughness: 0.32,
    metalness: 0.05,
    clearcoat: 0.45,
    clippingPlanes,
  });
  internalMats.push(gbMat);
  disposables.push(gbMat);

  const portalMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#38bdf8'),
    roughness: 0.4,
    metalness: 0.12,
    clippingPlanes,
  });
  internalMats.push(portalMat);
  disposables.push(portalMat);

  const liverGeo = createOrganicDeformedGeometry(new THREE.SphereGeometry(1.05, 52, 40), (v) => {
    v.x *= 1.38;
    v.y *= 0.82;
    v.z *= 0.72;
    // Taper left lobe across positive X
    if (v.x > 0) {
      const t = v.x / 1.45;
      v.y *= 1 - t * 0.58;
      v.y += t * 0.22;
      v.z *= 1 - t * 0.36;
    } else {
      // Rounded dome of right hepatic lobe
      v.y += Math.max(0, 0.22 - Math.abs(v.x + 0.6) * 0.28);
    }
    // Slight inferior concavity
    if (v.y < -0.2) {
      v.y += Math.max(0, (v.x + 0.3) * 0.18);
    }
  });
  disposables.push(liverGeo);
  const liver = new THREE.Mesh(liverGeo, liverMat);
  liver.castShadow = true;
  tagPart(liver, 'Hepatic Parenchyma', 'Right and left hepatic lobes surrounding portal vascular branches.', true);
  group.add(liver);

  // Gallbladder pear shape under inferior border
  const gbPts = [
    new THREE.Vector2(0.0, 0.0),
    new THREE.Vector2(0.16, 0.08),
    new THREE.Vector2(0.21, 0.26),
    new THREE.Vector2(0.13, 0.48),
    new THREE.Vector2(0.05, 0.64),
  ];
  const gbGeo = new THREE.LatheGeometry(gbPts, 24);
  disposables.push(gbGeo);
  const gb = new THREE.Mesh(gbGeo, gbMat);
  gb.position.set(-0.34, -0.78, 0.35);
  gb.rotation.z = -0.35;
  gb.rotation.x = 0.28;
  tagPart(gb, 'Gallbladder', 'Stores and concentrates bile beneath the right hepatic lobe.');
  group.add(gb);

  // Internal portal venous branches
  const mainPortal = new THREE.CatmullRomCurve3([
    new THREE.Vector3(0.05, -0.68, -0.18),
    new THREE.Vector3(0.0, -0.12, -0.05),
    new THREE.Vector3(-0.62, 0.14, 0.04),
  ]);
  const mpGeo = new THREE.TubeGeometry(mainPortal, 20, 0.09, 12, false);
  disposables.push(mpGeo);
  const mp = new THREE.Mesh(mpGeo, portalMat);
  tagPart(mp, 'Portal Vein', 'Intrahepatic portal venous distribution trunk.');
  group.add(mp);

  const leftPortal = new THREE.CatmullRomCurve3([
    new THREE.Vector3(0.0, -0.12, -0.05),
    new THREE.Vector3(0.55, 0.18, 0.06),
    new THREE.Vector3(0.95, 0.24, 0.04),
  ]);
  const lpGeo = new THREE.TubeGeometry(leftPortal, 18, 0.068, 12, false);
  disposables.push(lpGeo);
  group.add(new THREE.Mesh(lpGeo, portalMat));

  return {
    group,
    anchors: [
      { id: 'lbl-r-lobe', label: 'Right Hepatic Lobe', position: new THREE.Vector3(-0.88, 0.35, 0.45), type: 'organ' },
      { id: 'lbl-l-lobe', label: 'Left Hepatic Lobe', position: new THREE.Vector3(0.86, 0.22, 0.25), type: 'organ' },
      { id: 'lbl-gb', label: 'Gallbladder', position: new THREE.Vector3(-0.34, -0.78, 0.56), type: 'organ' },
    ],
  };
}

function buildKidneys(
  textures: ProceduralTextureSet,
  shellMats: BuiltOrganModel['shellMaterials'],
  internalMats: BuiltOrganModel['internalMaterials'],
  disposables: BuiltOrganModel['disposables'],
  clippingPlanes: THREE.Plane[]
): { group: THREE.Group; anchors: BuiltOrganModel['labelAnchors'] } {
  const group = new THREE.Group();

  const renalMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#5a9fd4'),
    map: textures.kidneyColor,
    roughness: 0.38,
    metalness: 0.05,
    clearcoat: 0.45,
    transparent: true,
    opacity: 0.8,
    side: THREE.DoubleSide,
    clippingPlanes,
  });
  shellMats.push({ mat: renalMat, baseOpacity: 0.8 });
  disposables.push(renalMat);

  const aortaMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#e05d67'),
    roughness: 0.38,
    clippingPlanes,
  });
  const ivcMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#3b82f6'),
    roughness: 0.38,
    clippingPlanes,
  });
  const ureterMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#e2c799'),
    roughness: 0.45,
    clippingPlanes,
  });
  internalMats.push(aortaMat, ivcMat, ureterMat);
  disposables.push(aortaMat, ivcMat, ureterMat);

  // Central aorta and IVC
  const aortaGeo = new THREE.CylinderGeometry(0.11, 0.1, 2.5, 16);
  const ivcGeo = new THREE.CylinderGeometry(0.125, 0.115, 2.5, 16);
  disposables.push(aortaGeo, ivcGeo);
  const aorta = new THREE.Mesh(aortaGeo, aortaMat);
  aorta.position.set(0.15, -0.1, -0.12);
  const ivc = new THREE.Mesh(ivcGeo, ivcMat);
  ivc.position.set(-0.16, -0.1, -0.1);
  tagPart(aorta, 'Abdominal Aorta', 'Supplies oxygenated arterial blood to the renal arteries.');
  tagPart(ivc, 'Inferior Vena Cava', 'Drains filtered venous blood from bilateral renal veins.');
  group.add(aorta, ivc);

  for (const side of [-1, 1] as const) {
    const kGeo = createOrganicDeformedGeometry(new THREE.SphereGeometry(0.56, 36, 28), (v) => {
      v.y *= 1.38;
      v.z *= 0.68;
      v.x *= 0.78;
      // Classic medial renal hilum indentation
      if (Math.sign(v.x) === -side) {
        v.x += side * 0.24 * Math.exp(-v.y * v.y * 4.5);
      }
    });
    disposables.push(kGeo);
    const kidney = new THREE.Mesh(kGeo, renalMat);
    const yOff = side === -1 ? -0.1 : 0.12; // Left kidney sits slightly higher
    kidney.position.set(side * 0.92, yOff, 0);
    kidney.rotation.z = side * -0.12;
    kidney.castShadow = true;
    tagPart(
      kidney,
      side === -1 ? 'Right Kidney' : 'Left Kidney',
      'Retroperitoneal filtration organ with cortex, medullary pyramids, and hilum.',
      true
    );
    group.add(kidney);

    // Internal medullary pyramids visible in cross-section
    for (let p = -2; p <= 2; p++) {
      const pyGeo = new THREE.ConeGeometry(0.12, 0.24, 12);
      disposables.push(pyGeo);
      const py = new THREE.Mesh(pyGeo, aortaMat);
      py.position.set(side * 0.88, yOff + p * 0.22, 0);
      py.rotation.z = side * (Math.PI / 2) + p * 0.22 * side;
      group.add(py);
    }

    // Adrenal gland cap
    const adGeo = new THREE.SphereGeometry(0.22, 18, 14);
    adGeo.scale(1.1, 0.58, 0.8);
    disposables.push(adGeo);
    const adrenal = new THREE.Mesh(adGeo, ureterMat);
    adrenal.position.set(side * 0.78, yOff + 0.82, 0.02);
    tagPart(adrenal, 'Adrenal Gland', 'Endocrine gland situated superiorly above the kidney.');
    group.add(adrenal);

    // Renal artery & ureter
    const raCurve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(0.15, yOff + 0.08, -0.12),
      new THREE.Vector3(side * 0.68, yOff + 0.06, -0.02),
    ]);
    const raGeo = new THREE.TubeGeometry(raCurve, 12, 0.055, 10, false);
    disposables.push(raGeo);
    group.add(new THREE.Mesh(raGeo, aortaMat));

    const uCurve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(side * 0.64, yOff - 0.08, 0.02),
      new THREE.Vector3(side * 0.46, yOff - 0.6, 0.05),
      new THREE.Vector3(side * 0.42, -1.42, 0.06),
    ]);
    const uGeo = new THREE.TubeGeometry(uCurve, 18, 0.04, 10, false);
    disposables.push(uGeo);
    const ureter = new THREE.Mesh(uGeo, ureterMat);
    tagPart(ureter, 'Ureter', 'Transports urine from the renal pelvis toward the bladder.');
    group.add(ureter);
  }

  return {
    group,
    anchors: [
      { id: 'lbl-r-kid', label: 'Right Kidney', position: new THREE.Vector3(-1.18, 0.15, 0.25), type: 'organ' },
      { id: 'lbl-l-kid', label: 'Left Kidney', position: new THREE.Vector3(1.18, 0.35, 0.25), type: 'organ' },
      { id: 'lbl-aorta', label: 'Abdominal Aorta', position: new THREE.Vector3(0.18, 0.9, 0.12), type: 'organ' },
    ],
  };
}

function buildSpine(
  textures: ProceduralTextureSet,
  shellMats: BuiltOrganModel['shellMaterials'],
  internalMats: BuiltOrganModel['internalMaterials'],
  disposables: BuiltOrganModel['disposables'],
  clippingPlanes: THREE.Plane[]
): { group: THREE.Group; anchors: BuiltOrganModel['labelAnchors'] } {
  const group = new THREE.Group();

  const boneMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#eae0cc'),
    map: textures.boneColor,
    bumpMap: textures.boneBump,
    bumpScale: 0.024,
    roughness: 0.78,
    metalness: 0.02,
    side: THREE.DoubleSide,
    clippingPlanes,
  });
  shellMats.push({ mat: boneMat, baseOpacity: 1 });
  disposables.push(boneMat);

  const discMat = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color('#22d3ee'),
    roughness: 0.35,
    metalness: 0.08,
    clearcoat: 0.3,
    transparent: true,
    opacity: 0.78,
    clippingPlanes,
  });
  internalMats.push(discMat);
  disposables.push(discMat);

  const count = 8;
  const bodyGeo = new THREE.CylinderGeometry(0.46, 0.49, 0.24, 24);
  const discGeo = new THREE.CylinderGeometry(0.44, 0.44, 0.09, 24);
  const spinousGeo = new THREE.BoxGeometry(0.11, 0.18, 0.56);
  const transGeo = new THREE.BoxGeometry(1.18, 0.11, 0.14);
  disposables.push(bodyGeo, discGeo, spinousGeo, transGeo);

  for (let i = 0; i < count; i++) {
    const t = i / (count - 1);
    const y = (t - 0.5) * 2.55;
    const lordosisZ = Math.sin(t * Math.PI) * 0.22;
    const scale = THREE.MathUtils.lerp(1.14, 0.86, t);

    const seg = new THREE.Group();
    seg.position.set(0, y, lordosisZ);
    seg.scale.setScalar(scale);

    const body = new THREE.Mesh(bodyGeo, boneMat);
    body.castShadow = true;
    tagPart(body, `Vertebral Body V${count - i}`, 'Weight-bearing cortical and trabecular vertebral body.', true);
    seg.add(body);

    const spinous = new THREE.Mesh(spinousGeo, boneMat);
    spinous.position.set(0, -0.05, -0.58);
    spinous.rotation.x = 0.22;
    seg.add(spinous);

    const trans = new THREE.Mesh(transGeo, boneMat);
    trans.position.set(0, 0.02, -0.34);
    seg.add(trans);

    if (i < count - 1) {
      const disc = new THREE.Mesh(discGeo, discMat);
      disc.position.set(0, 0.17, 0);
      tagPart(disc, 'Intervertebral Disc', 'Fibrocartilaginous cushion absorbing axial spinal loads.');
      seg.add(disc);
    }

    group.add(seg);
  }

  // Central spinal cord column inside neural canal
  const cordCurve = new THREE.CatmullRomCurve3(
    Array.from({ length: 8 }, (_, i) => {
      const t = i / 7;
      return new THREE.Vector3(0, (t - 0.5) * 2.68, Math.sin(t * Math.PI) * 0.22 - 0.36);
    })
  );
  const cordGeo = new THREE.TubeGeometry(cordCurve, 28, 0.095, 12, false);
  disposables.push(cordGeo);
  const cord = new THREE.Mesh(cordGeo, discMat);
  tagPart(cord, 'Spinal Cord', 'Central neural bundle coursing inside the vertebral canal.');
  group.add(cord);

  return {
    group,
    anchors: [
      { id: 'lbl-vb', label: 'Vertebral Body', position: new THREE.Vector3(0.55, 0.55, 0.25), type: 'organ' },
      { id: 'lbl-disc', label: 'Intervertebral Disc', position: new THREE.Vector3(-0.56, -0.05, 0.25), type: 'organ' },
      { id: 'lbl-cord', label: 'Spinal Canal', position: new THREE.Vector3(0.05, -0.75, -0.45), type: 'organ' },
    ],
  };
}

type ResolvedFracture = {
  findingId: string;
  name: string;
  fractureType:
    | 'hairline'
    | 'displaced'
    | 'non_displaced'
    | 'comminuted'
    | 'transverse'
    | 'oblique'
    | 'spiral'
    | 'intra_articular'
    | 'unspecified';
  affectedBone:
    | 'radius'
    | 'ulna'
    | 'scaphoid'
    | 'carpal'
    | 'metacarpal'
    | 'femur_shaft'
    | 'femur_neck'
    | 'proximal'
    | 'distal'
    | 'unspecified';
  displacementSupported: boolean;
  displacementDirection: 'dorsal' | 'volar' | 'radial' | 'ulnar' | 'lateral' | 'medial' | 'none';
  angulationRad: number;
  fragmentCount: number;
  fractureGapSupported: boolean;
  intraArticular: boolean;
  coords: THREE.Vector3;
  locationDescription: string;
  explanation: string;
  estimatedSize: string;
};

function resolveFractureSpecs(
  organKey: OrganKey,
  abnormalities: AbnormalityFinding[],
  showAbnormalities: boolean
): ResolvedFracture[] {
  if (!showAbnormalities || !abnormalities || abnormalities.length === 0) return [];
  const out: ResolvedFracture[] = [];
  for (const ab of abnormalities) {
    if (ab.locationKnown === false) continue;
    const combined = `${ab.name} ${ab.locationDescription} ${ab.visualCue}`.toLowerCase();
    const isFracture =
      ab.markerType === 'fracture' ||
      /\b(fracture|colles|smith|fissure|break|avulsion|comminuted)\b/i.test(combined);
    if (!isFracture) continue;

    const fd = ab.fractureDetails;
    let fractureType = fd?.fractureType || 'unspecified';
    if (fractureType === 'unspecified') {
      if (/comminuted|multi-?fragment|butterfly/.test(combined)) fractureType = 'comminuted';
      else if (/intra-?articular/.test(combined)) fractureType = 'intra_articular';
      else if (/non-?displaced|nondisplaced|undisplaced/.test(combined)) fractureType = 'non_displaced';
      else if (/hairline|occult|stress fracture|fissure/.test(combined)) fractureType = 'hairline';
      else if (/spiral/.test(combined)) fractureType = 'spiral';
      else if (/oblique/.test(combined)) fractureType = 'oblique';
      else if (/transverse/.test(combined)) fractureType = 'transverse';
      else if (/\bdisplaced|colles|smith|angulat/.test(combined)) fractureType = 'displaced';
    }

    const rawBone = String(fd?.affectedBone || 'unspecified').toLowerCase();
    let affectedBone: ResolvedFracture['affectedBone'] =
      rawBone === 'radius' ||
      rawBone === 'ulna' ||
      rawBone === 'scaphoid' ||
      rawBone === 'carpal' ||
      rawBone === 'metacarpal' ||
      rawBone === 'femur_shaft' ||
      rawBone === 'femur_neck' ||
      rawBone === 'proximal' ||
      rawBone === 'distal'
        ? rawBone
        : 'unspecified';
    if (affectedBone === 'unspecified') {
      const boneSearch = `${rawBone} ${combined}`;
      if (organKey === 'wrist' || /radius|ulna|scaphoid|carpal|metacarp|colles|smith|wrist/.test(boneSearch)) {
        if (/scaphoid/.test(boneSearch)) affectedBone = 'scaphoid';
        else if (/ulna/.test(boneSearch)) affectedBone = 'ulna';
        else if (/metacarp/.test(boneSearch)) affectedBone = 'metacarpal';
        else if (/carpal|lunate|triquetrum|hamate|capitate|trapezium|trapezoid|pisiform/.test(boneSearch)) affectedBone = 'carpal';
        else if (/radius|radial|colles|smith/.test(boneSearch)) affectedBone = 'radius';
        else if (organKey === 'wrist') affectedBone = 'radius';
      } else if (organKey === 'bone') {
        if (/neck|trochanter|subcapital/.test(boneSearch)) affectedBone = 'femur_neck';
        else if (/distal|condyle|supracondylar/.test(boneSearch)) affectedBone = 'distal';
        else if (/proximal|head/.test(boneSearch)) affectedBone = 'proximal';
        else affectedBone = 'femur_shaft';
      }
    }

    if (affectedBone === 'unspecified') continue;

    const isAligned = fractureType === 'hairline' || fractureType === 'non_displaced';
    let displacementDirection = fd?.displacementDirection || 'none';
    if (displacementDirection === 'none' && !isAligned) {
      if (/dorsal|colles/.test(combined)) displacementDirection = 'dorsal';
      else if (/volar|palmar|smith/.test(combined)) displacementDirection = 'volar';
      else if (/radial/.test(combined)) displacementDirection = 'radial';
      else if (/ulnar/.test(combined)) displacementDirection = 'ulnar';
      else if (/lateral/.test(combined)) displacementDirection = 'lateral';
      else if (/medial/.test(combined)) displacementDirection = 'medial';
    }

    const displacementSupported = isAligned
      ? false
      : Boolean(fd?.displacementSupported || fractureType === 'displaced' || displacementDirection !== 'none');
    const fractureGapSupported = isAligned
      ? false
      : Boolean(fd?.fractureGapSupported || displacementSupported || fractureType === 'comminuted');
    const rawDeg = fd?.angulationDeg ?? (displacementSupported ? 16 : 0);
    const clampedDeg = displacementSupported ? Math.max(-36, Math.min(36, rawDeg)) : 0;
    const fragmentCount = isAligned
      ? 1
      : fractureType === 'comminuted'
      ? Math.max(3, Math.min(5, fd?.fragmentCount ?? 4))
      : Math.max(2, Math.min(3, fd?.fragmentCount ?? 2));
    const intraArticular = Boolean(
      fd?.intraArticular || fractureType === 'intra_articular' || /intra-?articular/.test(combined)
    );

    out.push({
      findingId: ab.id,
      name: ab.name,
      fractureType,
      affectedBone,
      displacementSupported,
      displacementDirection: displacementSupported ? displacementDirection : 'none',
      angulationRad: THREE.MathUtils.degToRad(clampedDeg),
      fragmentCount,
      fractureGapSupported,
      intraArticular,
      coords: new THREE.Vector3(ab.normalizedCoords.x, ab.normalizedCoords.y, ab.normalizedCoords.z),
      locationDescription: ab.locationDescription,
      explanation: ab.explanation,
      estimatedSize: ab.estimatedSize,
    });
  }
  return out;
}

function evalLatheProfileRadius(pts: THREE.Vector2[], y: number): number {
  if (y <= pts[0].y) return Math.max(0.01, pts[0].x);
  if (y >= pts[pts.length - 1].y) return Math.max(0.01, pts[pts.length - 1].x);
  for (let i = 0; i < pts.length - 1; i++) {
    const a = pts[i];
    const b = pts[i + 1];
    if (y >= a.y && y <= b.y) {
      const span = b.y - a.y || 1e-5;
      const t = (y - a.y) / span;
      return Math.max(0.012, a.x + (b.x - a.x) * t);
    }
  }
  return 0.14;
}

type CrossSectionModulator = (
  theta: number,
  y: number,
  baseRad: number
) => { rx: number; rz: number; xOff?: number; zOff?: number };

function evalFractureSurfaceY(
  theta: number,
  yBreak: number,
  fractureType: ResolvedFracture['fractureType'],
  slopeScale = 1.0
): number {
  const c = Math.cos(theta);
  const s = Math.sin(theta);
  // Sharp jagged cortical serration combining high-frequency teeth + triangle sawtooth
  const saw = 2 * Math.abs(((theta * 3.0) / Math.PI) % 2 - 1) - 1;
  const jagged =
    0.018 * Math.sin(theta * 5 + 0.4) +
    0.012 * Math.cos(theta * 11 - 0.7) +
    0.010 * saw;
  switch (fractureType) {
    case 'transverse':
      return yBreak + (0.016 * Math.sin(theta * 6) + 0.011 * saw + 0.008 * Math.cos(theta * 13)) * slopeScale;
    case 'oblique':
      return yBreak + (0.21 * c + jagged * 1.15) * slopeScale;
    case 'spiral': {
      const wrapped = ((theta % (Math.PI * 2)) / (Math.PI * 2)) - 0.5;
      return yBreak + (0.35 * wrapped + 0.045 * Math.sin(theta * 2) + jagged * 0.8) * slopeScale;
    }
    case 'hairline':
      return yBreak + (0.072 * c + 0.015 * Math.sin(theta * 7) + 0.007 * saw) * slopeScale;
    case 'intra_articular':
      return yBreak + (0.058 * c - 0.042 * s + jagged * 1.1) * slopeScale;
    case 'comminuted':
      return yBreak + (0.115 * c - 0.065 * s + 0.028 * Math.sin(theta * 4) + jagged * 1.25) * slopeScale;
    default:
      return yBreak + (0.085 * c - 0.052 * s + jagged * 1.15) * slopeScale;
  }
}

function createFractureMaterials(
  textures: ProceduralTextureSet,
  clippingPlanes: THREE.Plane[],
  disposables: BuiltOrganModel['disposables']
) {
  const fractureEdgeMat = new THREE.MeshStandardMaterial({
    color: 0xc44932,
    emissive: 0x3b120b,
    emissiveIntensity: 0.06,
    roughness: 0.88,
    metalness: 0.02,
    bumpMap: textures.boneBump,
    bumpScale: 0.052,
    side: THREE.DoubleSide,
    clippingPlanes,
    clipShadows: true,
  });
  const cancellousCoreMat = new THREE.MeshStandardMaterial({
    color: 0x9b3322,
    emissive: 0x260b07,
    emissiveIntensity: 0.04,
    roughness: 0.94,
    metalness: 0.0,
    bumpMap: textures.boneBump,
    bumpScale: 0.068,
    side: THREE.DoubleSide,
    clippingPlanes,
    clipShadows: true,
  });
  const fissureLineMat = new THREE.LineBasicMaterial({
    color: 0x992b1a,
    linewidth: 2,
  });
  disposables.push(fractureEdgeMat, cancellousCoreMat, fissureLineMat);
  return { fractureEdgeMat, cancellousCoreMat, fissureLineMat };
}

function createIvoryCorticalBoneMaterial(
  textures: ProceduralTextureSet,
  clippingPlanes: THREE.Plane[],
  vertexColors = true
): THREE.MeshStandardMaterial {
  return new THREE.MeshStandardMaterial({
    color: 0xf1e8d6,
    map: textures.boneColor,
    bumpMap: textures.boneBump,
    bumpScale: 0.026,
    roughness: 0.80,
    metalness: 0.02,
    vertexColors,
    side: THREE.DoubleSide,
    clippingPlanes,
    clipShadows: true,
  });
}

/**
 * Builds an intact or fractured bone segment from yStartFn(theta) to yEndFn(theta) with:
 * - Anatomically asymmetrical cross-sections (volar concavity, dorsal Lister tubercle, radial styloid flare)
 * - Per-vertex color transition strictly near genuine broken cortical lips (ivory -> terracotta-crimson)
 * - Thick cortical rim beveling inward to a recessed porous cancellous bone core
 */
function buildCorticalSegmentMesh(
  pts: THREE.Vector2[],
  scaleXZ: [number, number],
  yStartFn: (theta: number) => number,
  yEndFn: (theta: number) => number,
  capBottomFracture: boolean,
  capTopFracture: boolean,
  boneMat: THREE.Material,
  fractureEdgeMat: THREE.Material,
  cancellousMat: THREE.Material,
  disposables: BuiltOrganModel['disposables'],
  crossMod?: CrossSectionModulator
): THREE.Group {
  const segGroup = new THREE.Group();
  const radialSegs = 56;
  const heightSegs = 18;
  const [sx, sz] = scaleXZ;

  const evalPointXZ = (theta: number, y: number): { x: number; z: number; rad: number } => {
    const baseRad = evalLatheProfileRadius(pts, y);
    if (crossMod) {
      const m = crossMod(theta, y, baseRad);
      return {
        x: Math.cos(theta) * m.rx + (m.xOff ?? 0),
        z: Math.sin(theta) * m.rz + (m.zOff ?? 0),
        rad: (m.rx + m.rz) * 0.5,
      };
    }
    return {
      x: Math.cos(theta) * baseRad * sx,
      z: Math.sin(theta) * baseRad * sz,
      rad: baseRad * ((sx + sz) * 0.5),
    };
  };

  // 1. Outer cortical wall with vertex-colored fracture lip tinting
  const positions: number[] = [];
  const uvs: number[] = [];
  const colors: number[] = [];
  const indices: number[] = [];

  for (let h = 0; h <= heightSegs; h++) {
    const t = h / heightSegs;
    for (let r = 0; r <= radialSegs; r++) {
      const u = r / radialSegs;
      const theta = u * Math.PI * 2;
      const y0 = yStartFn(theta);
      const y1 = yEndFn(theta);
      const y = y0 + (y1 - y0) * t;
      const { x, z } = evalPointXZ(theta, y);
      positions.push(x, y, z);
      uvs.push(u, (y + 1.6) / 3.2);

      // Subtle localized discoloration ONLY along the genuine exposed fracture lip
      let lipMix = 0;
      if (capBottomFracture) {
        const distBot = Math.max(0, y - y0);
        if (distBot < 0.048) lipMix = Math.max(lipMix, 1 - distBot / 0.048);
      }
      if (capTopFracture) {
        const distTop = Math.max(0, y1 - y);
        if (distTop < 0.048) lipMix = Math.max(lipMix, 1 - distTop / 0.048);
      }
      const w = lipMix * lipMix; // sharp cortical edge transition, 100% pure white beyond 4.8 units/100
      colors.push(
        THREE.MathUtils.lerp(1.0, 0.78, w),
        THREE.MathUtils.lerp(1.0, 0.34, w),
        THREE.MathUtils.lerp(1.0, 0.23, w)
      );
    }
  }

  for (let h = 0; h < heightSegs; h++) {
    for (let r = 0; r < radialSegs; r++) {
      const a = h * (radialSegs + 1) + r;
      const b = a + radialSegs + 1;
      const c = b + 1;
      const d = a + 1;
      indices.push(a, b, d, b, c, d);
    }
  }

  const wallGeo = new THREE.BufferGeometry();
  wallGeo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  wallGeo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  wallGeo.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
  wallGeo.setIndex(indices);
  wallGeo.computeVertexNormals();
  disposables.push(wallGeo);

  const wallMesh = new THREE.Mesh(wallGeo, boneMat);
  wallMesh.castShadow = true;
  wallMesh.receiveShadow = true;
  segGroup.add(wallMesh);

  // 2. Thick cortical fracture rim + recessed cancellous core inside the broken bone face
  const addFracturePlaneCap = (yFn: (theta: number) => number, flipNormal: boolean) => {
    const capPos: number[] = [];
    const capUvs: number[] = [];
    const capIdx: number[] = [];
    const rimPos: number[] = [];
    const rimUvs: number[] = [];
    const rimIdx: number[] = [];

    const recess = flipNormal ? 0.015 : -0.015; // recess cancellous core inward inside cortical wall
    let avgY = 0;
    let avgX = 0;
    let avgZ = 0;
    for (let r = 0; r < radialSegs; r++) {
      const th = (r / radialSegs) * Math.PI * 2;
      const yy = yFn(th);
      const pt = evalPointXZ(th, yy);
      avgY += yy;
      avgX += pt.x;
      avgZ += pt.z;
    }
    avgY /= radialSegs;
    avgX /= radialSegs;
    avgZ /= radialSegs;
    capPos.push(avgX, avgY + recess * 1.15, avgZ); // index 0
    capUvs.push(0.5, 0.5);

    for (let r = 0; r <= radialSegs; r++) {
      const u = r / radialSegs;
      const theta = u * Math.PI * 2;
      const y = yFn(theta);
      const { x, z } = evalPointXZ(theta, y);
      const ix = avgX + (x - avgX) * 0.62;
      const iz = avgZ + (z - avgZ) * 0.62;
      const innerY = y + recess;

      capPos.push(ix, innerY, iz);
      capUvs.push(0.5 + 0.35 * Math.cos(theta), 0.5 + 0.35 * Math.sin(theta));
      rimPos.push(ix, innerY, iz, x * 1.008, y, z * 1.008);
      rimUvs.push(u, 0.1, u, 0.9);
    }

    for (let r = 1; r <= radialSegs; r++) {
      if (flipNormal) capIdx.push(0, r + 1, r);
      else capIdx.push(0, r, r + 1);
    }

    for (let r = 0; r < radialSegs; r++) {
      const a = r * 2;
      const b = a + 1;
      const c = a + 3;
      const d = a + 2;
      if (flipNormal) rimIdx.push(a, d, b, b, d, c);
      else rimIdx.push(a, b, d, b, c, d);
    }

    const capGeo = new THREE.BufferGeometry();
    capGeo.setAttribute('position', new THREE.Float32BufferAttribute(capPos, 3));
    capGeo.setAttribute('uv', new THREE.Float32BufferAttribute(capUvs, 2));
    capGeo.setIndex(capIdx);
    capGeo.computeVertexNormals();

    const rimGeo = new THREE.BufferGeometry();
    rimGeo.setAttribute('position', new THREE.Float32BufferAttribute(rimPos, 3));
    rimGeo.setAttribute('uv', new THREE.Float32BufferAttribute(rimUvs, 2));
    rimGeo.setIndex(rimIdx);
    rimGeo.computeVertexNormals();

    disposables.push(capGeo, rimGeo);
    const capMesh = new THREE.Mesh(capGeo, cancellousMat);
    const rimMesh = new THREE.Mesh(rimGeo, fractureEdgeMat);
    capMesh.receiveShadow = true;
    rimMesh.castShadow = true;
    rimMesh.receiveShadow = true;
    segGroup.add(capMesh, rimMesh);
  };

  if (capBottomFracture) addFracturePlaneCap(yStartFn, true);
  if (capTopFracture) addFracturePlaneCap(yEndFn, false);

  return segGroup;
}

/**
 * Adds a visible hairline/non-displaced cortical fracture seam right on an aligned bone surface
 * without creating artificial bone gaps, torus rings, or displaced shards.
 */
function buildHairlineCrackOverlay(
  pts: THREE.Vector2[],
  scaleXZ: [number, number],
  yBreak: number,
  fractureType: ResolvedFracture['fractureType'],
  fissureMat: THREE.LineBasicMaterial,
  fractureEdgeMat: THREE.Material,
  disposables: BuiltOrganModel['disposables'],
  slopeScale = 1.0,
  crossMod?: CrossSectionModulator
): THREE.Group {
  const crackGroup = new THREE.Group();
  const [sx, sz] = scaleXZ;
  const steps = 72;
  const linePts: number[] = [];
  const ribbonPos: number[] = [];
  const ribbonIdx: number[] = [];

  const getCrackXZ = (theta: number, y: number) => {
    const baseRad = evalLatheProfileRadius(pts, y) * 1.012;
    if (crossMod) {
      const m = crossMod(theta, y, baseRad);
      return {
        x: Math.cos(theta) * m.rx * 1.012 + (m.xOff ?? 0),
        z: Math.sin(theta) * m.rz * 1.012 + (m.zOff ?? 0),
      };
    }
    return {
      x: Math.cos(theta) * baseRad * sx,
      z: Math.sin(theta) * baseRad * sz,
    };
  };

  for (let i = 0; i <= steps; i++) {
    const theta = (i / steps) * Math.PI * 2;
    const y = evalFractureSurfaceY(theta, yBreak, fractureType, slopeScale);
    const { x, z } = getCrackXZ(theta, y);
    if (i < steps) {
      const nextTheta = ((i + 1) / steps) * Math.PI * 2;
      const ny = evalFractureSurfaceY(nextTheta, yBreak, fractureType, slopeScale);
      const npt = getCrackXZ(nextTheta, ny);
      linePts.push(x, y, z, npt.x, ny, npt.z);
    }
    const halfW = 0.0068;
    ribbonPos.push(x, y - halfW, z, x, y + halfW, z);
  }
  for (let i = 0; i < steps; i++) {
    const a = i * 2;
    const b = a + 1;
    const c = a + 3;
    const d = a + 2;
    ribbonIdx.push(a, b, d, b, c, d);
  }

  const lineGeo = new THREE.BufferGeometry();
  lineGeo.setAttribute('position', new THREE.Float32BufferAttribute(linePts, 3));
  const ribbonGeo = new THREE.BufferGeometry();
  ribbonGeo.setAttribute('position', new THREE.Float32BufferAttribute(ribbonPos, 3));
  ribbonGeo.setIndex(ribbonIdx);
  ribbonGeo.computeVertexNormals();
  disposables.push(lineGeo, ribbonGeo);

  crackGroup.add(new THREE.LineSegments(lineGeo, fissureMat));
  crackGroup.add(new THREE.Mesh(ribbonGeo, fractureEdgeMat));
  return crackGroup;
}

/**
 * Computes fragment transform offset + angulation strictly from supported displacement parameters.
 */
function applyFragmentDisplacement(
  distalGroup: THREE.Object3D,
  spec: ResolvedFracture,
  s: number,
  explodedFragments: boolean,
  fractureAnchorY: number
) {
  if (spec.displacementSupported) {
    const ang = spec.angulationRad || THREE.MathUtils.degToRad(15);
    switch (spec.displacementDirection) {
      case 'dorsal':
        distalGroup.position.set(s * -0.045, spec.fractureGapSupported ? 0.032 : -0.02, -0.095);
        distalGroup.rotation.x = -Math.abs(ang);
        distalGroup.rotation.z = s * 0.08;
        break;
      case 'volar':
        distalGroup.position.set(s * -0.03, spec.fractureGapSupported ? 0.03 : -0.02, 0.095);
        distalGroup.rotation.x = Math.abs(ang);
        distalGroup.rotation.z = s * 0.06;
        break;
      case 'radial':
      case 'lateral':
        distalGroup.position.set(s * -0.095, spec.fractureGapSupported ? 0.035 : -0.015, -0.02);
        distalGroup.rotation.z = s * Math.abs(ang);
        break;
      case 'ulnar':
      case 'medial':
        distalGroup.position.set(s * 0.095, spec.fractureGapSupported ? 0.035 : -0.015, -0.02);
        distalGroup.rotation.z = s * -Math.abs(ang);
        break;
      default:
        distalGroup.position.set(s * -0.04, spec.fractureGapSupported ? 0.055 : 0.025, -0.045);
        distalGroup.rotation.x = -Math.abs(ang) * 0.7;
        break;
    }
  } else if (spec.fractureGapSupported) {
    distalGroup.position.set(0, 0.038, 0);
  } else {
    // Non-displaced complete cortical break: aligned fragments with thin fracture cleft
    distalGroup.position.set(0, 0.008, 0);
  }

  if (explodedFragments) {
    distalGroup.position.y += 0.24;
    distalGroup.position.z -= 0.05;
    if (fractureAnchorY < 0) distalGroup.position.x += s * -0.04;
  }
}

/**
 * Generates irregular multi-faceted cortical wedge/butterfly fragments ONLY for comminuted fractures or fragmentCount >= 3.
 */
function buildComminutedWedgeFragments(
  centerX: number,
  centerY: number,
  centerZ: number,
  baseRadius: number,
  count: number,
  boneMat: THREE.Material,
  fractureEdgeMat: THREE.Material,
  disposables: BuiltOrganModel['disposables'],
  explodedFragments: boolean,
  boneTitle: string,
  fractureName: string
): THREE.Group[] {
  const shards: THREE.Group[] = [];
  const shardCount = Math.max(1, Math.min(3, count));
  for (let i = 0; i < shardCount; i++) {
    const angle = (i / shardCount) * Math.PI * 2 + 0.55;
    const shardGroup = new THREE.Group();
    const outerGeo = createOrganicDeformedGeometry(new THREE.IcosahedronGeometry(baseRadius * 0.42, 1), (v) => {
      v.x *= 1.18 + 0.14 * Math.sin(v.y * 12 + i);
      v.y *= 0.74 + 0.18 * Math.cos(v.x * 10);
      v.z *= 0.82;
    });
    const coreGeo = new THREE.IcosahedronGeometry(baseRadius * 0.30, 0);
    disposables.push(outerGeo, coreGeo);

    const outerMesh = new THREE.Mesh(outerGeo, boneMat);
    const coreMesh = new THREE.Mesh(coreGeo, fractureEdgeMat);
    coreMesh.position.set(-Math.cos(angle) * 0.015, 0, -Math.sin(angle) * 0.015);
    outerMesh.castShadow = true;
    outerMesh.receiveShadow = true;
    tagPart(
      outerMesh,
      `${boneTitle} — Comminuted Fragment ${i + 2}`,
      `Separated cortical wedge fragment associated with ${fractureName}.`,
      true
    );
    shardGroup.add(outerMesh, coreMesh);

    const radialDist = baseRadius * (explodedFragments ? 2.15 : 0.86);
    const explodeLift = explodedFragments ? (i - (shardCount - 1) / 2) * 0.10 : (i - 0.5) * 0.03;
    shardGroup.position.set(
      centerX + Math.cos(angle) * radialDist,
      centerY + explodeLift,
      centerZ + Math.sin(angle) * radialDist
    );
    shardGroup.rotation.set(0.45 * i, angle, 0.32 * (i + 1));
    shards.push(shardGroup);
  }
  return shards;
}

function buildBone(
  textures: ProceduralTextureSet,
  shellMats: BuiltOrganModel['shellMaterials'],
  internalMats: BuiltOrganModel['internalMaterials'],
  disposables: BuiltOrganModel['disposables'],
  clippingPlanes: THREE.Plane[],
  fractureSpecs: ResolvedFracture[] = [],
  explodedFragments = false
): { group: THREE.Group; anchors: BuiltOrganModel['labelAnchors']; reconstructedIds: Set<string>; summaryLabel: string | null } {
  const group = new THREE.Group();
  const reconstructedIds = new Set<string>();
  const extraAnchors: BuiltOrganModel['labelAnchors'] = [];

  const boneMat = createIvoryCorticalBoneMaterial(textures, clippingPlanes, true);
  const intactBoneMat = createIvoryCorticalBoneMaterial(textures, clippingPlanes, false);
  shellMats.push({ mat: boneMat, baseOpacity: 1 }, { mat: intactBoneMat, baseOpacity: 1 });
  disposables.push(boneMat, intactBoneMat);

  const marrowMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color('#a83226'),
    roughness: 0.78,
    bumpMap: textures.boneBump,
    bumpScale: 0.04,
    transparent: true,
    opacity: 0.85,
    clippingPlanes,
  });
  internalMats.push(marrowMat);
  disposables.push(marrowMat);

  const { fractureEdgeMat, cancellousCoreMat, fissureLineMat } = createFractureMaterials(
    textures,
    clippingPlanes,
    disposables
  );

  // Sculpted femur-like diaphysis profile with anatomical anterior bow and posterior linea aspera ridge
  const pts = [
    new THREE.Vector2(0.0, -1.45),
    new THREE.Vector2(0.38, -1.35),
    new THREE.Vector2(0.34, -1.08),
    new THREE.Vector2(0.19, -0.68),
    new THREE.Vector2(0.17, 0.0),
    new THREE.Vector2(0.19, 0.65),
    new THREE.Vector2(0.32, 0.96),
    new THREE.Vector2(0.28, 1.24),
    new THREE.Vector2(0.0, 1.32),
  ];

  const femurMod: CrossSectionModulator = (theta, y, r) => {
    const bowZ = Math.cos(y * 1.1) * 0.032; // natural anterior bow
    const aspera = Math.max(0, -Math.sin(theta)) * 0.025 * Math.exp(-y * y * 1.4); // posterior linea aspera
    return {
      rx: r * (0.98 + 0.04 * Math.cos(theta * 2)),
      rz: r * 0.94 + aspera,
      zOff: bowZ,
    };
  };

  const primarySpec = fractureSpecs[0];
  let summaryLabel: string | null = null;

  const addProximalHeadAndNeck = (parent: THREE.Object3D, neckSpec?: ResolvedFracture) => {
    const neckGeo = new THREE.CylinderGeometry(0.14, 0.17, 0.55, 22);
    const headGeo = createOrganicDeformedGeometry(new THREE.SphereGeometry(0.31, 30, 24), (v) => {
      v.x *= 1.03;
      v.y *= 0.98;
    });
    disposables.push(neckGeo, headGeo);

    if (neckSpec && neckSpec.affectedBone === 'femur_neck') {
      const proxPivot = new THREE.Group();
      const headGroup = new THREE.Group();
      const neckStub = new THREE.Mesh(
        new THREE.CylinderGeometry(0.15, 0.17, 0.25, 20),
        intactBoneMat
      );
      neckStub.position.set(-0.20, 1.11, 0);
      neckStub.rotation.z = 0.78;
      proxPivot.add(neckStub);
      disposables.push(neckStub.geometry);

      const capDisk = new THREE.Mesh(new THREE.CylinderGeometry(0.145, 0.145, 0.024, 20), fractureEdgeMat);
      capDisk.position.set(-0.30, 1.20, 0);
      capDisk.rotation.z = 0.78;
      disposables.push(capDisk.geometry);
      proxPivot.add(capDisk);

      const neckDistal = new THREE.Mesh(new THREE.CylinderGeometry(0.14, 0.15, 0.24, 20), intactBoneMat);
      neckDistal.position.set(-0.39, 1.27, 0);
      neckDistal.rotation.z = 0.78;
      const head = new THREE.Mesh(headGeo, intactBoneMat);
      head.position.set(-0.56, 1.38, 0);
      const fracRing = new THREE.Mesh(new THREE.CylinderGeometry(0.145, 0.145, 0.024, 20), fractureEdgeMat);
      fracRing.position.set(-0.31, 1.20, 0);
      fracRing.rotation.z = 0.78;
      disposables.push(neckDistal.geometry, fracRing.geometry);
      tagPart(head, 'Femoral Head Fracture Fragment', `${neckSpec.name} — ${neckSpec.locationDescription}`, true);
      headGroup.add(neckDistal, head, fracRing);

      if (neckSpec.displacementSupported) {
        headGroup.position.set(0.06, -0.09, -0.05);
        headGroup.rotation.z = -0.22;
      } else if (neckSpec.fractureGapSupported) {
        headGroup.position.set(-0.04, 0.04, 0);
      }
      if (explodedFragments) {
        headGroup.position.add(new THREE.Vector3(-0.22, 0.18, 0.04));
      }
      parent.add(proxPivot, headGroup);
      return;
    }

    const neck = new THREE.Mesh(neckGeo, intactBoneMat);
    neck.position.set(-0.28, 1.18, 0);
    neck.rotation.z = 0.78;
    neck.castShadow = true;
    const head = new THREE.Mesh(headGeo, intactBoneMat);
    head.position.set(-0.56, 1.38, 0);
    head.castShadow = true;
    tagPart(head, 'Articular Head', 'Proximal epiphysis forming the ball-and-socket joint.', true);
    parent.add(neck, head);
  };

  const addDistalCondyles = (parent: THREE.Object3D) => {
    const condGeo = createOrganicDeformedGeometry(new THREE.SphereGeometry(0.28, 26, 20), (v) => {
      v.x *= 0.88;
      v.y *= 0.94;
      v.z *= 1.18;
    });
    disposables.push(condGeo);
    const cLeft = new THREE.Mesh(condGeo, intactBoneMat);
    cLeft.position.set(-0.24, -1.32, 0.03);
    cLeft.castShadow = true;
    const cRight = new THREE.Mesh(condGeo, intactBoneMat);
    cRight.position.set(0.24, -1.32, 0.03);
    cRight.castShadow = true;
    parent.add(cLeft, cRight);
  };

  if (primarySpec) {
    reconstructedIds.add(primarySpec.findingId);
    summaryLabel = `${primarySpec.fractureType.replace(/_/g, ' ').toUpperCase()} · ${primarySpec.affectedBone.replace(/_/g, ' ')}`;

    if (primarySpec.affectedBone === 'femur_neck') {
      const shaft = buildCorticalSegmentMesh(
        pts,
        [1, 1],
        () => -1.45,
        () => 1.32,
        false,
        false,
        intactBoneMat,
        fractureEdgeMat,
        cancellousCoreMat,
        disposables,
        femurMod
      );
      tagPart(shaft, 'Femoral Shaft (Intact Distal)', 'Intact cortical diaphysis supporting femoral neck fracture.', true);
      group.add(shaft);
      addProximalHeadAndNeck(group, primarySpec);
      addDistalCondyles(group);
      extraAnchors.push({
        id: `abn-${primarySpec.findingId}`,
        label: primarySpec.name,
        position: new THREE.Vector3(-0.34, 1.24, 0.16),
        type: 'abnormality',
        severity: 'high',
        detail: `${primarySpec.locationDescription}`,
      });
    } else if (primarySpec.fractureType === 'hairline') {
      const yBreak =
        primarySpec.affectedBone === 'distal'
          ? -0.95
          : primarySpec.affectedBone === 'proximal'
          ? 0.85
          : THREE.MathUtils.clamp(primarySpec.coords.y, -1.05, 0.95);
      const shaft = buildCorticalSegmentMesh(
        pts,
        [1, 1],
        () => -1.45,
        () => 1.32,
        false,
        false,
        intactBoneMat,
        fractureEdgeMat,
        cancellousCoreMat,
        disposables,
        femurMod
      );
      tagPart(shaft, 'Cortical Diaphysis (Hairline Fissure)', `${primarySpec.name} — Aligned cortical fissure with no displacement.`, true);
      const crack = buildHairlineCrackOverlay(
        pts,
        [1, 1],
        yBreak,
        'hairline',
        fissureLineMat,
        fractureEdgeMat,
        disposables,
        1.0,
        femurMod
      );
      group.add(shaft, crack);
      addProximalHeadAndNeck(group);
      addDistalCondyles(group);
      extraAnchors.push({
        id: `abn-${primarySpec.findingId}`,
        label: `${primarySpec.name} (Hairline)`,
        position: new THREE.Vector3(0.24, yBreak, 0.20),
        type: 'abnormality',
        severity: 'moderate',
        detail: `${primarySpec.locationDescription}`,
      });
    } else {
      const yBreak =
        primarySpec.affectedBone === 'distal'
          ? -0.92
          : primarySpec.affectedBone === 'proximal'
          ? 0.82
          : THREE.MathUtils.clamp(primarySpec.coords.y, -0.85, 0.72);
      const lowerGroup = new THREE.Group();
      const lowerSeg = buildCorticalSegmentMesh(
        pts,
        [1, 1],
        () => -1.45,
        (th) => evalFractureSurfaceY(th, yBreak, primarySpec.fractureType, 1.0),
        false,
        true,
        boneMat,
        fractureEdgeMat,
        cancellousCoreMat,
        disposables,
        femurMod
      );
      lowerGroup.add(lowerSeg);
      addDistalCondyles(lowerGroup);
      tagPart(lowerSeg, 'Distal Bone Fragment', `Distal segment below ${primarySpec.fractureType.replace(/_/g, ' ')} fracture line.`, true);
      if (explodedFragments) {
        lowerGroup.position.y -= 0.14;
      }

      const upperGroup = new THREE.Group();
      const upperSeg = buildCorticalSegmentMesh(
        pts,
        [1, 1],
        (th) => evalFractureSurfaceY(th, yBreak, primarySpec.fractureType, 1.0),
        () => 1.32,
        true,
        false,
        boneMat,
        fractureEdgeMat,
        cancellousCoreMat,
        disposables,
        femurMod
      );
      upperGroup.add(upperSeg);
      addProximalHeadAndNeck(upperGroup);
      tagPart(upperSeg, 'Proximal Bone Fragment', `Proximal segment above ${primarySpec.fractureType.replace(/_/g, ' ')} fracture line.`, true);
      applyFragmentDisplacement(upperGroup, primarySpec, 1, explodedFragments, yBreak);

      group.add(lowerGroup, upperGroup);

      if (primarySpec.fractureType === 'comminuted' || primarySpec.fragmentCount >= 3) {
        const wedges = buildComminutedWedgeFragments(
          0,
          yBreak + (explodedFragments ? 0.05 : 0.01),
          0,
          0.19,
          primarySpec.fragmentCount - 2,
          intactBoneMat,
          fractureEdgeMat,
          disposables,
          explodedFragments,
          'Cortical Diaphysis',
          primarySpec.name
        );
        wedges.forEach((w) => group.add(w));
      }

      extraAnchors.push({
        id: `abn-${primarySpec.findingId}`,
        label: primarySpec.name,
        position: new THREE.Vector3(0.28, yBreak, 0.22),
        type: 'abnormality',
        severity: 'high',
        detail: `${primarySpec.locationDescription}`,
      });
    }
  } else {
    const shaft = buildCorticalSegmentMesh(
      pts,
      [1, 1],
      () => -1.45,
      () => 1.32,
      false,
      false,
      intactBoneMat,
      fractureEdgeMat,
      cancellousCoreMat,
      disposables,
      femurMod
    );
    tagPart(shaft, 'Cortical Diaphysis', 'Dense outer cortical bone shaft bearing mechanical loads.', true);
    group.add(shaft);
    addProximalHeadAndNeck(group);
    addDistalCondyles(group);
  }

  // Internal medullary canal
  const canalGeo = new THREE.CylinderGeometry(0.085, 0.085, 1.85, 16);
  disposables.push(canalGeo);
  const canal = new THREE.Mesh(canalGeo, marrowMat);
  tagPart(canal, 'Medullary Canal', 'Internal marrow cavity exposed when slicing through the cortex.');
  group.add(canal);

  return {
    group,
    reconstructedIds,
    summaryLabel,
    anchors: [
      { id: 'lbl-head', label: 'Articular Head', position: new THREE.Vector3(-0.68, 1.48, 0.2), type: 'organ' },
      { id: 'lbl-shaft', label: 'Cortical Shaft', position: new THREE.Vector3(0.35, 0.0, 0.22), type: 'organ' },
      { id: 'lbl-condyle', label: 'Distal Condyles', position: new THREE.Vector3(0.38, -1.32, 0.2), type: 'organ' },
      ...extraAnchors,
    ],
  };
}

function buildSculptedCarpalGeometry(name: string, rx: number, ry: number, rz: number): THREE.BufferGeometry {
  return createOrganicDeformedGeometry(new THREE.IcosahedronGeometry(1, 2), (v) => {
    v.x *= rx;
    v.y *= ry;
    v.z *= rz;
    if (name === 'Scaphoid') {
      // Curved boat-waisted contour + distal scaphoid tubercle
      v.y += Math.pow(v.x / rx, 2) * 0.025;
      v.x *= 1 - 0.16 * Math.exp(-Math.pow(v.x / (rx * 0.45), 2));
      if (v.z > 0 && v.y > 0) v.z += 0.024;
    } else if (name === 'Lunate') {
      // Semilunar distal articular concavity cradling capitate head
      if (v.y > 0) v.y -= Math.max(0, 0.032 - (v.x * v.x + v.z * v.z) * 1.4);
    } else if (name === 'Hamate') {
      // Distinct volar hook of hamate (hamulus)
      if (v.z > rz * 0.35 && v.y < 0) v.z += 0.055 * (1 - Math.abs(v.x) / (rx * 1.1));
    } else if (name === 'Capitate') {
      // Rounded proximal head narrowing slightly at waist
      if (v.y > 0) {
        v.x *= 0.85;
        v.z *= 0.90;
      }
    } else if (name === 'Triquetrum') {
      // Pyramidal medial taper
      if (v.x > 0) v.y *= 0.78;
    }
    // Subtle anatomical facet flatting anteriorly/posteriorly
    v.z *= 0.96;
  });
}

function buildWristForearm(
  textures: ProceduralTextureSet,
  shellMaterials: BuiltOrganModel['shellMaterials'],
  internalMaterials: BuiltOrganModel['internalMaterials'],
  disposables: Array<{ dispose: () => void }>,
  clippingPlanes: THREE.Plane[],
  wristSide: 'left' | 'right' = 'right',
  fractureSpecs: ResolvedFracture[] = [],
  explodedFragments = false
): { group: THREE.Group; anchors: BuiltOrganModel['labelAnchors']; reconstructedIds: Set<string>; summaryLabel: string | null } {
  const group = new THREE.Group();
  const reconstructedIds = new Set<string>();
  const extraAnchors: BuiltOrganModel['labelAnchors'] = [];
  // Explicit positive-determinant placement with outward normals (NO negative scale hack!):
  // Right wrist (palmar/anterior): Radius/thumb = -X (s = 1), Ulna/pinky = +X
  // Left wrist (palmar/anterior):  Radius/thumb = +X (s = -1), Ulna/pinky = -X
  const s = wristSide === 'left' ? -1 : 1;
  const sideTitle = wristSide === 'left' ? 'Left ' : 'Right ';

  const boneMat = createIvoryCorticalBoneMaterial(textures, clippingPlanes, true);
  const intactBoneMat = createIvoryCorticalBoneMaterial(textures, clippingPlanes, false);
  const trabecularMat = new THREE.MeshStandardMaterial({
    color: 0xa66a54,
    roughness: 0.90,
    metalness: 0.0,
    bumpMap: textures.boneBump,
    bumpScale: 0.048,
    clippingPlanes,
  });
  const cartilageMat = new THREE.MeshPhysicalMaterial({
    color: 0xd6e6ec,
    roughness: 0.34,
    metalness: 0.0,
    transparent: true,
    opacity: 0.68,
    clippingPlanes,
  });

  shellMaterials.push({ mat: boneMat, baseOpacity: 1 }, { mat: intactBoneMat, baseOpacity: 1 });
  internalMaterials.push(trabecularMat);
  disposables.push(boneMat, intactBoneMat, trabecularMat, cartilageMat);

  const { fractureEdgeMat, cancellousCoreMat, fissureLineMat } = createFractureMaterials(
    textures,
    clippingPlanes,
    disposables
  );

  const radiusSpec = fractureSpecs.find((f) => f.affectedBone === 'radius');
  const ulnaSpec = fractureSpecs.find((f) => f.affectedBone === 'ulna');
  const scaphoidSpec = fractureSpecs.find((f) => f.affectedBone === 'scaphoid');
  const carpalSpec = fractureSpecs.find((f) => f.affectedBone === 'carpal');
  const metacarpalSpec = fractureSpecs.find((f) => f.affectedBone === 'metacarpal');

  const summaryParts: string[] = [];

  // RADIUS (Lateral / thumb side): asymmetrical triangular metaphysis, volar pronator fossa, dorsal Lister's tubercle & integrated styloid
  const radiusProfile = [
    new THREE.Vector2(0.0, -1.55),
    new THREE.Vector2(0.155, -1.52),
    new THREE.Vector2(0.135, -1.05),
    new THREE.Vector2(0.155, -0.60),
    new THREE.Vector2(0.245, -0.30),
    new THREE.Vector2(0.315, -0.05),
    new THREE.Vector2(0.295, 0.12),
    new THREE.Vector2(0.0, 0.16),
  ];

  const radiusMod: CrossSectionModulator = (theta, y, baseRad) => {
    const c = Math.cos(theta);
    const sn = Math.sin(theta);
    const distWeight = THREE.MathUtils.smoothstep(y, -0.58, 0.14);
    const radialSide = Math.max(0, -s * c); // thumb side
    const ulnarSide = Math.max(0, s * c);   // sigmoid notch facing ulna
    const dorsalSide = Math.max(0, -sn);    // posterior aspect
    const volarSide = Math.max(0, sn);      // anterior palmar aspect

    // Dorsal Lister's tubercle ridge & integrated radial styloid flare
    const listerRidge = distWeight * dorsalSide * 0.048 * Math.exp(-Math.pow(c, 2) * 3.5);
    const styloidFlare = distWeight * radialSide * 0.088;
    const volarConcavity = distWeight * volarSide * -0.036;
    const sigmoidFlatten = distWeight * ulnarSide * -0.025;
    const grain = 0.006 * Math.sin(theta * 3 + y * 5);

    const rx = Math.max(0.014, baseRad * 1.06 + styloidFlare + sigmoidFlatten + grain);
    const rz = Math.max(0.014, baseRad * 0.72 + listerRidge + volarConcavity + grain * 0.6);
    const xOff = s * -0.035 * distWeight * radialSide;
    return { rx, rz, xOff };
  };

  const rStyloidGeo = createOrganicDeformedGeometry(new THREE.ConeGeometry(0.088, 0.24, 18), (v) => {
    v.x *= 0.85;
    v.z *= 0.68;
    v.x += -s * Math.max(0, v.y) * 0.18;
  });
  const cartGeo = new THREE.CylinderGeometry(0.27, 0.27, 0.04, 24);
  cartGeo.scale(1.04, 1, 0.64);
  disposables.push(rStyloidGeo, cartGeo);

  if (radiusSpec) {
    reconstructedIds.add(radiusSpec.findingId);
    summaryParts.push(`${radiusSpec.fractureType.replace(/_/g, ' ').toUpperCase()} Radius`);
    const descLower = radiusSpec.locationDescription.toLowerCase();
    const isStyloidOnly = descLower.includes('styloid');
    const isShaft = descLower.includes('shaft') || descLower.includes('mid') || descLower.includes('proximal');
    const yBreak = isStyloidOnly
      ? -0.02
      : isShaft
      ? THREE.MathUtils.clamp(radiusSpec.coords.y, -1.12, -0.58)
      : THREE.MathUtils.clamp(radiusSpec.coords.y, -0.40, -0.08);

    const radiusPivot = new THREE.Group();
    radiusPivot.position.set(s * -0.28, 0, 0);
    group.add(radiusPivot);

    const ringGeo = new THREE.TorusGeometry(0.32, 0.007, 8, 36);
    const ringMat = new THREE.MeshBasicMaterial({
      color: 0xef4444,
      transparent: true,
      opacity: 0.75,
      depthWrite: false,
    });
    const locatorRing = new THREE.Mesh(ringGeo, ringMat);
    locatorRing.position.set(0, yBreak, 0);
    locatorRing.rotation.x = Math.PI / 2;
    tagPart(locatorRing, `${radiusSpec.name}`, `${radiusSpec.locationDescription} — Secondary locator ring annotation.`);
    radiusPivot.add(locatorRing);
    disposables.push(ringGeo, ringMat);

    if (radiusSpec.fractureType === 'hairline') {
      const radius = buildCorticalSegmentMesh(
        radiusProfile,
        [1.06, 0.72],
        () => -1.55,
        () => 0.16,
        false,
        false,
        intactBoneMat,
        fractureEdgeMat,
        cancellousCoreMat,
        disposables,
        radiusMod
      );
      tagPart(
        radius,
        `${sideTitle}Distal Radius (Hairline Fracture)`,
        `${radiusSpec.name} — Aligned cortical fissure without displacement.`,
        true
      );
      const crack = buildHairlineCrackOverlay(
        radiusProfile,
        [1.06, 0.72],
        yBreak,
        'hairline',
        fissureLineMat,
        fractureEdgeMat,
        disposables,
        0.68,
        radiusMod
      );
      const rStyloid = new THREE.Mesh(rStyloidGeo, intactBoneMat);
      rStyloid.position.set(s * -0.26, 0.13, 0.0);
      rStyloid.rotation.z = s * 0.24;
      const rCart = new THREE.Mesh(cartGeo, cartilageMat);
      rCart.position.set(0, 0.15, 0);
      radiusPivot.add(radius, crack, rStyloid, rCart);
    } else {
      // Proximal Radius Shaft Fragment
      const proxPivot = new THREE.Group();
      const proxSeg = buildCorticalSegmentMesh(
        radiusProfile,
        [1.06, 0.72],
        () => -1.55,
        (th) => evalFractureSurfaceY(th, yBreak, radiusSpec.fractureType, 0.72),
        false,
        true,
        boneMat,
        fractureEdgeMat,
        cancellousCoreMat,
        disposables,
        radiusMod
      );
      tagPart(
        proxSeg,
        `${sideTitle}Radius — Proximal Fragment`,
        `Proximal radial shaft below the ${radiusSpec.fractureType.replace(/_/g, ' ')} fracture line.`,
        true
      );
      proxPivot.add(proxSeg);
      if (explodedFragments) {
        proxPivot.position.y -= 0.12;
      }
      radiusPivot.add(proxPivot);

      // Distal Radius Epiphyseal Fragment (carries integrated radial styloid & radiocarpal articular surface!)
      const distPivot = new THREE.Group();
      const distSeg = buildCorticalSegmentMesh(
        radiusProfile,
        [1.06, 0.72],
        (th) => evalFractureSurfaceY(th, yBreak, radiusSpec.fractureType, 0.72),
        () => 0.16,
        true,
        false,
        boneMat,
        fractureEdgeMat,
        cancellousCoreMat,
        disposables,
        radiusMod
      );
      tagPart(
        distSeg,
        `${sideTitle}Distal Radius — Fracture Fragment`,
        `${radiusSpec.name} (${radiusSpec.locationDescription})${
          radiusSpec.displacementSupported
            ? ` · ${radiusSpec.displacementDirection} displacement/tilt`
            : ' · aligned cortical split'
        }.`,
        true
      );
      distPivot.add(distSeg);

      const rStyloid = new THREE.Mesh(rStyloidGeo, intactBoneMat);
      rStyloid.position.set(s * -0.26, 0.13, 0.0);
      rStyloid.rotation.z = s * 0.24;
      rStyloid.castShadow = true;
      tagPart(rStyloid, `${sideTitle}Radial Styloid (Fracture Fragment)`, 'Displaced/injured with distal radial epiphysis.', true);
      distPivot.add(rStyloid);

      const rCart = new THREE.Mesh(cartGeo, cartilageMat);
      rCart.position.set(0, 0.15, 0);
      distPivot.add(rCart);

      // Intra-articular sagittal split extending cleanly across the radiocarpal joint surface
      if (radiusSpec.intraArticular) {
        const splitGeo = new THREE.BoxGeometry(0.022, 0.24, 0.44);
        disposables.push(splitGeo);
        const splitFissure = new THREE.Mesh(splitGeo, fractureEdgeMat);
        splitFissure.position.set(s * -0.04, 0.06, 0.0);
        splitFissure.rotation.z = s * 0.12;
        tagPart(
          splitFissure,
          'Intra-Articular Joint Split',
          'Fracture propagation extending directly into the radiocarpal articular surface.'
        );
        distPivot.add(splitFissure);

        if (explodedFragments) {
          rStyloid.position.x += s * -0.14;
          rStyloid.position.y += 0.08;
        }
      }

      applyFragmentDisplacement(distPivot, radiusSpec, s, explodedFragments, yBreak);
      radiusPivot.add(distPivot);

      if (radiusSpec.fractureType === 'comminuted' || radiusSpec.fragmentCount >= 3) {
        const wedges = buildComminutedWedgeFragments(
          0,
          yBreak + (explodedFragments ? 0.04 : 0.01),
          0,
          0.22,
          radiusSpec.fragmentCount - 2,
          intactBoneMat,
          fractureEdgeMat,
          disposables,
          explodedFragments,
          `${sideTitle}Distal Radius`,
          radiusSpec.name
        );
        wedges.forEach((w) => radiusPivot.add(w));
      }
    }

    // Internal trabecular bone core kept inside lower metaphysis (visible in slice view)
    const trabLen = Math.max(0.45, (yBreak + 1.50) * 0.85);
    const trabGeo = new THREE.CylinderGeometry(0.12, 0.085, trabLen, 18);
    disposables.push(trabGeo);
    const trab = new THREE.Mesh(trabGeo, trabecularMat);
    trab.position.set(0, -1.50 + trabLen / 2, 0);
    tagPart(trab, 'Trabecular Metaphysis', 'Cancellous bone network inside the distal radius exposed in cross-section.');
    radiusPivot.add(trab);

    extraAnchors.push({
      id: `abn-${radiusSpec.findingId}`,
      label: `${radiusSpec.name}`,
      position: new THREE.Vector3(s * -0.42, yBreak + (explodedFragments ? 0.12 : 0.04), 0.16),
      type: 'abnormality',
      severity: 'high',
      detail: `${radiusSpec.locationDescription} (${radiusSpec.fractureType.replace(/_/g, ' ')})`,
    });
  } else {
    const radius = buildCorticalSegmentMesh(
      radiusProfile,
      [1.06, 0.72],
      () => -1.55,
      () => 0.16,
      false,
      false,
      intactBoneMat,
      fractureEdgeMat,
      cancellousCoreMat,
      disposables,
      radiusMod
    );
    radius.position.set(s * -0.28, 0, 0);
    tagPart(radius, `${sideTitle}Distal Radius`, 'Primary weight-bearing forearm bone articulating with scaphoid and lunate.', true);
    group.add(radius);

    const rStyloid = new THREE.Mesh(rStyloidGeo, intactBoneMat);
    rStyloid.position.set(s * -0.54, 0.13, 0.0);
    rStyloid.rotation.z = s * 0.24;
    rStyloid.castShadow = true;
    tagPart(rStyloid, `${sideTitle}Radial Styloid`, 'Lateral bony projection of the distal radius stabilizing the wrist.');
    group.add(rStyloid);

    const trabGeo = new THREE.CylinderGeometry(0.14, 0.09, 1.38, 18);
    disposables.push(trabGeo);
    const trab = new THREE.Mesh(trabGeo, trabecularMat);
    trab.position.set(s * -0.28, -0.58, 0);
    tagPart(trab, 'Trabecular Metaphysis', 'Cancellous bone network inside the distal radius exposed in cross-section.');
    group.add(trab);

    const rCart = new THREE.Mesh(cartGeo, cartilageMat);
    rCart.position.set(s * -0.28, 0.15, 0);
    group.add(rCart);
  }

  // ULNA (Medial / pinky side): slender shaft with rounded distal head & integrated ulnar styloid
  const ulnaProfile = [
    new THREE.Vector2(0.0, -1.55),
    new THREE.Vector2(0.125, -1.52),
    new THREE.Vector2(0.105, -0.85),
    new THREE.Vector2(0.12, -0.32),
    new THREE.Vector2(0.175, -0.06),
    new THREE.Vector2(0.155, 0.08),
    new THREE.Vector2(0.0, 0.11),
  ];
  const uStyloidGeo = createOrganicDeformedGeometry(new THREE.ConeGeometry(0.052, 0.20, 14), (v) => {
    v.x *= 0.9;
    v.z *= 0.8;
  });
  disposables.push(uStyloidGeo);

  if (ulnaSpec) {
    reconstructedIds.add(ulnaSpec.findingId);
    summaryParts.push(`${ulnaSpec.fractureType.replace(/_/g, ' ').toUpperCase()} Ulna`);
    const descLower = ulnaSpec.locationDescription.toLowerCase();
    const isUlnarStyloid = descLower.includes('styloid');

    if (isUlnarStyloid) {
      const ulna = buildCorticalSegmentMesh(
        ulnaProfile,
        [1.0, 0.85],
        () => -1.55,
        () => 0.11,
        false,
        false,
        intactBoneMat,
        fractureEdgeMat,
        cancellousCoreMat,
        disposables
      );
      ulna.position.set(s * 0.32, 0.0, 0);
      tagPart(ulna, `${sideTitle}Distal Ulna`, 'Distal ulna showing styloid avulsion fracture bed.', true);

      const socketGeo = new THREE.CylinderGeometry(0.055, 0.055, 0.02, 16);
      disposables.push(socketGeo);
      const socket = new THREE.Mesh(socketGeo, fractureEdgeMat);
      socket.position.set(s * 0.42, 0.07, -0.02);
      socket.rotation.z = s * -0.18;

      const uStyloidPivot = new THREE.Group();
      const uStyloid = new THREE.Mesh(uStyloidGeo, intactBoneMat);
      const uTipCap = new THREE.Mesh(socketGeo, fractureEdgeMat);
      uTipCap.position.y = -0.095;
      uStyloidPivot.add(uStyloid, uTipCap);
      uStyloidPivot.position.set(
        s * (0.46 + (ulnaSpec.displacementSupported ? 0.06 : 0.01) + (explodedFragments ? 0.14 : 0)),
        0.18 + (ulnaSpec.displacementSupported ? 0.04 : 0.01) + (explodedFragments ? 0.14 : 0),
        -0.02
      );
      uStyloidPivot.rotation.z = s * (ulnaSpec.displacementSupported ? -0.45 : -0.18);
      tagPart(uStyloid, `${sideTitle}Ulnar Styloid Fragment`, `${ulnaSpec.name} — Separated ulnar styloid tip.`, true);
      group.add(ulna, socket, uStyloidPivot);

      extraAnchors.push({
        id: `abn-${ulnaSpec.findingId}`,
        label: ulnaSpec.name,
        position: new THREE.Vector3(s * 0.48, 0.16, 0.08),
        type: 'abnormality',
        severity: 'moderate',
        detail: ulnaSpec.locationDescription,
      });
    } else {
      const yBreak = descLower.includes('shaft') || descLower.includes('mid')
        ? THREE.MathUtils.clamp(ulnaSpec.coords.y, -1.10, -0.52)
        : THREE.MathUtils.clamp(ulnaSpec.coords.y, -0.35, -0.06);
      const ulnaPivot = new THREE.Group();
      ulnaPivot.position.set(s * 0.32, 0, 0);
      group.add(ulnaPivot);

      if (ulnaSpec.fractureType === 'hairline') {
        const ulna = buildCorticalSegmentMesh(
          ulnaProfile,
          [1.0, 0.85],
          () => -1.55,
          () => 0.11,
          false,
          false,
          intactBoneMat,
          fractureEdgeMat,
          cancellousCoreMat,
          disposables
        );
        const crack = buildHairlineCrackOverlay(
          ulnaProfile,
          [1.0, 0.85],
          yBreak,
          'hairline',
          fissureLineMat,
          fractureEdgeMat,
          disposables,
          0.55
        );
        const uStyloid = new THREE.Mesh(uStyloidGeo, intactBoneMat);
        uStyloid.position.set(s * 0.12, 0.15, -0.02);
        uStyloid.rotation.z = s * -0.18;
        ulnaPivot.add(ulna, crack, uStyloid);
      } else {
        const proxUlna = buildCorticalSegmentMesh(
          ulnaProfile,
          [1.0, 0.85],
          () => -1.55,
          (th) => evalFractureSurfaceY(th, yBreak, ulnaSpec.fractureType, 0.55),
          false,
          true,
          boneMat,
          fractureEdgeMat,
          cancellousCoreMat,
          disposables
        );
        const distPivot = new THREE.Group();
        const distUlna = buildCorticalSegmentMesh(
          ulnaProfile,
          [1.0, 0.85],
          (th) => evalFractureSurfaceY(th, yBreak, ulnaSpec.fractureType, 0.55),
          () => 0.11,
          true,
          false,
          boneMat,
          fractureEdgeMat,
          cancellousCoreMat,
          disposables
        );
        const uStyloid = new THREE.Mesh(uStyloidGeo, intactBoneMat);
        uStyloid.position.set(s * 0.12, 0.15, -0.02);
        uStyloid.rotation.z = s * -0.18;
        distPivot.add(distUlna, uStyloid);
        applyFragmentDisplacement(distPivot, ulnaSpec, s, explodedFragments, yBreak);
        if (explodedFragments) proxUlna.position.y -= 0.12;
        ulnaPivot.add(proxUlna, distPivot);
      }

      extraAnchors.push({
        id: `abn-${ulnaSpec.findingId}`,
        label: ulnaSpec.name,
        position: new THREE.Vector3(s * 0.44, yBreak, 0.14),
        type: 'abnormality',
        severity: 'high',
        detail: ulnaSpec.locationDescription,
      });
    }
  } else {
    const ulna = buildCorticalSegmentMesh(
      ulnaProfile,
      [1.0, 0.85],
      () => -1.55,
      () => 0.11,
      false,
      false,
      intactBoneMat,
      fractureEdgeMat,
      cancellousCoreMat,
      disposables
    );
    ulna.position.set(s * 0.32, 0.0, 0);
    tagPart(ulna, `${sideTitle}Distal Ulna`, 'Medial forearm bone forming the distal radioulnar pivot joint.', true);
    group.add(ulna);

    const uStyloid = new THREE.Mesh(uStyloidGeo, intactBoneMat);
    uStyloid.position.set(s * 0.44, 0.15, -0.02);
    uStyloid.rotation.z = s * -0.18;
    uStyloid.castShadow = true;
    tagPart(uStyloid, `${sideTitle}Ulnar Styloid`, 'Posteromedial tip of the distal ulna anchoring the TFCC.');
    group.add(uStyloid);
  }

  // 8 Sculpted Individual Carpal Bones (two anatomical rows, NO plain spheres!)
  const carpals: Array<[string, number, number, number, number, number, number, string]> = [
    ['Scaphoid', s * -0.36, 0.42, 0.03, 0.16, 0.11, 0.11, 'Boat-shaped radial carpal bone crossing both rows.'],
    ['Lunate', s * -0.04, 0.40, 0.0, 0.14, 0.11, 0.12, 'Crescent-shaped central proximal carpal bone.'],
    ['Triquetrum', s * 0.24, 0.42, -0.02, 0.12, 0.10, 0.11, 'Pyramidal medial carpal bone.'],
    ['Pisiform', s * 0.34, 0.44, 0.14, 0.08, 0.08, 0.08, 'Sesamoid carpal bone on the volar aspect of triquetrum.'],
    ['Trapezium', s * -0.44, 0.68, 0.05, 0.13, 0.11, 0.11, 'Articulates with the thumb (first metacarpal) saddle joint.'],
    ['Trapezoid', s * -0.22, 0.68, 0.01, 0.11, 0.10, 0.10, 'Wedge-shaped bone supporting the second metacarpal.'],
    ['Capitate', s * 0.02, 0.69, 0.0, 0.13, 0.15, 0.11, 'Largest central carpal bone articulating with MC3.'],
    ['Hamate', s * 0.28, 0.68, 0.0, 0.14, 0.13, 0.11, 'Medial distal carpal bone supporting MC4 and MC5.'],
  ];

  carpals.forEach(([name, x, y, z, rx, ry, rz, desc]) => {
    const isTargetScaphoid = name === 'Scaphoid' && scaphoidSpec;
    const isTargetCarpal =
      carpalSpec &&
      (carpalSpec.locationDescription.toLowerCase().includes(name.toLowerCase()) ||
        (name === 'Lunate' && !/scaphoid|triquetrum|hamate|capitate|trapez|pisiform/i.test(carpalSpec.locationDescription)));
    const activeSpec = isTargetScaphoid ? scaphoidSpec : isTargetCarpal ? carpalSpec : undefined;

    if (activeSpec) {
      reconstructedIds.add(activeSpec.findingId);
      summaryParts.push(`${activeSpec.fractureType.replace(/_/g, ' ').toUpperCase()} ${name}`);
      if (activeSpec.fractureType === 'hairline') {
        const cg = buildSculptedCarpalGeometry(name, rx, ry, rz);
        const crackPts: number[] = [];
        for (let i = 0; i < 36; i++) {
          const a0 = (i / 36) * Math.PI * 2;
          const a1 = ((i + 1) / 36) * Math.PI * 2;
          const jy0 = 0.009 * Math.sin(a0 * 5);
          const jy1 = 0.009 * Math.sin(a1 * 5);
          crackPts.push(
            Math.cos(a0) * rx * 0.96,
            jy0,
            Math.sin(a0) * rz * 0.96,
            Math.cos(a1) * rx * 0.96,
            jy1,
            Math.sin(a1) * rz * 0.96
          );
        }
        const crackGeo = new THREE.BufferGeometry();
        crackGeo.setAttribute('position', new THREE.Float32BufferAttribute(crackPts, 3));
        disposables.push(cg, crackGeo);
        const cm = new THREE.Mesh(cg, intactBoneMat);
        cm.position.set(x, y, z);
        cm.castShadow = true;
        const crackLine = new THREE.LineSegments(crackGeo, fissureLineMat);
        crackLine.position.set(x, y, z);
        crackLine.rotation.set(0.25, 0.2, 0.35 * s);
        tagPart(cm, `${sideTitle}${name} (Hairline Waist Fracture)`, activeSpec.locationDescription, true);
        group.add(cm, crackLine);
      } else {
        const carpalProfile = [
          new THREE.Vector2(0.0, -ry),
          new THREE.Vector2(rx * 0.88, -ry * 0.6),
          new THREE.Vector2(rx, 0),
          new THREE.Vector2(rx * 0.88, ry * 0.6),
          new THREE.Vector2(0.0, ry),
        ];
        const proxPole = buildCorticalSegmentMesh(
          carpalProfile,
          [1, rz / rx],
          () => -ry,
          (th) => evalFractureSurfaceY(th, 0, activeSpec.fractureType, 0.25),
          false,
          true,
          boneMat,
          fractureEdgeMat,
          cancellousCoreMat,
          disposables
        );
        proxPole.position.set(x, y, z);

        const distPole = buildCorticalSegmentMesh(
          carpalProfile,
          [1, rz / rx],
          (th) => evalFractureSurfaceY(th, 0, activeSpec.fractureType, 0.25),
          () => ry,
          true,
          false,
          boneMat,
          fractureEdgeMat,
          cancellousCoreMat,
          disposables
        );
        const gap = activeSpec.displacementSupported ? 0.032 : activeSpec.fractureGapSupported ? 0.022 : 0.006;
        const expOffset = explodedFragments ? 0.14 : 0;
        distPole.position.set(
          x + (activeSpec.displacementSupported ? s * -0.025 : 0),
          y + gap + expOffset,
          z + (activeSpec.displacementSupported ? -0.025 : 0)
        );
        if (activeSpec.displacementSupported) distPole.rotation.z = s * 0.18;
        tagPart(distPole, `${sideTitle}${name} Fracture Fragment`, `${activeSpec.name} — ${activeSpec.locationDescription}`, true);
        group.add(proxPole, distPole);
      }
      extraAnchors.push({
        id: `abn-${activeSpec.findingId}`,
        label: activeSpec.name,
        position: new THREE.Vector3(x, y + 0.08, z + 0.14),
        type: 'abnormality',
        severity: 'high',
        detail: activeSpec.locationDescription,
      });
    } else {
      const cg = buildSculptedCarpalGeometry(name, rx, ry, rz);
      disposables.push(cg);
      const cm = new THREE.Mesh(cg, intactBoneMat);
      cm.position.set(x, y, z);
      cm.castShadow = true;
      cm.receiveShadow = true;
      tagPart(cm, `${sideTitle}${name}`, desc, true);
      group.add(cm);
    }
  });

  // 5 Hourglass-Profiled Metacarpals + Proximal Phalangeal Bases (unmistakable hand orientation!)
  const metacarpals: Array<[string, number, number, number, number, number, number]> = [
    ['Metacarpal I (Thumb)', s * -0.68, 1.04, 0.14, s * 0.56, 0.58, 1],
    ['Metacarpal II (Index)', s * -0.28, 1.24, 0.02, s * 0.08, 0.86, 2],
    ['Metacarpal III (Middle)', s * 0.02, 1.30, 0.0, 0.0, 0.94, 3],
    ['Metacarpal IV (Ring)', s * 0.26, 1.22, -0.01, s * -0.06, 0.82, 4],
    ['Metacarpal V (Little)', s * 0.48, 1.12, -0.02, s * -0.14, 0.68, 5],
  ];

  let targetMcIdx = -1;
  if (metacarpalSpec) {
    const ld = metacarpalSpec.locationDescription.toLowerCase();
    if (/fifth|5th|mc\s*5|little|boxer/.test(ld)) targetMcIdx = 5;
    else if (/fourth|4th|mc\s*4|ring/.test(ld)) targetMcIdx = 4;
    else if (/third|3rd|mc\s*3|middle/.test(ld)) targetMcIdx = 3;
    else if (/second|2nd|mc\s*2|index/.test(ld)) targetMcIdx = 2;
    else if (/first|1st|mc\s*1|thumb|bennett|rolando/.test(ld)) targetMcIdx = 1;
    else targetMcIdx = 5; // Default fifth metacarpal if unspecified
  }

  metacarpals.forEach(([name, x, y, z, rotZ, len, mcNum]) => {
    const mcPts = [
      new THREE.Vector2(0.0, -len / 2),
      new THREE.Vector2(0.086, -len * 0.44),
      new THREE.Vector2(0.056, 0),
      new THREE.Vector2(0.072, len * 0.36),
      new THREE.Vector2(0.084, len * 0.46),
      new THREE.Vector2(0.0, len * 0.52),
    ];
    const headGeo = createOrganicDeformedGeometry(new THREE.SphereGeometry(0.078, 16, 12), (v) => {
      v.x *= 1.05;
      v.z *= 0.88;
    });
    const phalanxGeo = new THREE.CylinderGeometry(0.052, 0.068, len * 0.34, 14);
    disposables.push(headGeo, phalanxGeo);

    if (metacarpalSpec && mcNum === targetMcIdx) {
      reconstructedIds.add(metacarpalSpec.findingId);
      summaryParts.push(`${metacarpalSpec.fractureType.replace(/_/g, ' ').toUpperCase()} MC${mcNum}`);
      const mcGroup = new THREE.Group();
      mcGroup.position.set(x, y, z);
      mcGroup.rotation.z = rotZ;

      const yBreakMc = len * 0.14;
      if (metacarpalSpec.fractureType === 'hairline') {
        const m = buildCorticalSegmentMesh(
          mcPts,
          [1, 0.88],
          () => -len / 2,
          () => len * 0.52,
          false,
          false,
          intactBoneMat,
          fractureEdgeMat,
          cancellousCoreMat,
          disposables
        );
        const crack = buildHairlineCrackOverlay(
          mcPts,
          [1, 0.88],
          yBreakMc,
          'hairline',
          fissureLineMat,
          fractureEdgeMat,
          disposables,
          0.35
        );
        const h = new THREE.Mesh(headGeo, intactBoneMat);
        h.position.y = len * 0.50;
        const p = new THREE.Mesh(phalanxGeo, intactBoneMat);
        p.position.y = len * 0.74;
        tagPart(m, `${sideTitle}${name} (Hairline Fracture)`, metacarpalSpec.locationDescription, true);
        mcGroup.add(m, crack, h, p);
      } else {
        const baseMesh = buildCorticalSegmentMesh(
          mcPts,
          [1, 0.88],
          () => -len / 2,
          (th) => evalFractureSurfaceY(th, yBreakMc, metacarpalSpec.fractureType, 0.32),
          false,
          true,
          boneMat,
          fractureEdgeMat,
          cancellousCoreMat,
          disposables
        );

        const distPivot = new THREE.Group();
        const distMesh = buildCorticalSegmentMesh(
          mcPts,
          [1, 0.88],
          (th) => evalFractureSurfaceY(th, yBreakMc, metacarpalSpec.fractureType, 0.32),
          () => len * 0.52,
          true,
          false,
          boneMat,
          fractureEdgeMat,
          cancellousCoreMat,
          disposables
        );
        const h = new THREE.Mesh(headGeo, intactBoneMat);
        h.position.y = len * 0.50;
        const p = new THREE.Mesh(phalanxGeo, intactBoneMat);
        p.position.y = len * 0.74;
        distPivot.add(distMesh, h, p);

        if (metacarpalSpec.displacementSupported) {
          distPivot.rotation.x = 0.34;
          distPivot.position.z -= 0.03;
        }
        if (explodedFragments) {
          distPivot.position.y += 0.16;
        }
        tagPart(distMesh, `${sideTitle}${name} Fracture Fragment`, metacarpalSpec.locationDescription, true);
        mcGroup.add(baseMesh, distPivot);
      }
      group.add(mcGroup);
      extraAnchors.push({
        id: `abn-${metacarpalSpec.findingId}`,
        label: metacarpalSpec.name,
        position: new THREE.Vector3(x, y + 0.14, z + 0.14),
        type: 'abnormality',
        severity: 'high',
        detail: metacarpalSpec.locationDescription,
      });
    } else {
      const m = buildCorticalSegmentMesh(
        mcPts,
        [1, 0.88],
        () => -len / 2,
        () => len * 0.52,
        false,
        false,
        intactBoneMat,
        fractureEdgeMat,
        cancellousCoreMat,
        disposables
      );
      m.position.set(x, y, z);
      m.rotation.z = rotZ;
      tagPart(m, `${sideTitle}${name}`, 'Tubular hand bone connecting the carpal arch to proximal phalanges.', true);
      group.add(m);

      const h = new THREE.Mesh(headGeo, intactBoneMat);
      h.position.set(x - Math.sin(rotZ) * (len * 0.50), y + Math.cos(rotZ) * (len * 0.50), z);
      h.castShadow = true;
      group.add(h);

      const p = new THREE.Mesh(phalanxGeo, intactBoneMat);
      p.position.set(x - Math.sin(rotZ) * (len * 0.74), y + Math.cos(rotZ) * (len * 0.74), z);
      p.rotation.z = rotZ;
      p.castShadow = true;
      tagPart(p, `${sideTitle}Proximal Phalanx Base`, 'Articular base of proximal digit phalanx.', true);
      group.add(p);
    }
  });

  return {
    group,
    reconstructedIds,
    summaryLabel: summaryParts.length > 0 ? summaryParts.join(' · ') : null,
    anchors: [
      { id: 'lbl-radius', label: `${sideTitle}Distal Radius`, position: new THREE.Vector3(s * -0.62, -0.25, 0.2), type: 'organ' },
      { id: 'lbl-ulna', label: `${sideTitle}Distal Ulna`, position: new THREE.Vector3(s * 0.60, -0.22, 0.2), type: 'organ' },
      { id: 'lbl-carpals', label: 'Carpal Bones', position: new THREE.Vector3(s * 0.02, 0.56, 0.28), type: 'organ' },
      { id: 'lbl-mc', label: 'Metacarpals', position: new THREE.Vector3(s * 0.28, 1.32, 0.22), type: 'organ' },
      ...extraAnchors,
    ],
  };
}

function severityColor(sev: string): number {
  if (sev === 'high') return 0xef4444;
  if (sev === 'moderate') return 0xf59e0b;
  return 0xeab308;
}

function createPathologyMarkerGroup(
  ab: AbnormalityFinding,
  pos: THREE.Vector3,
  disposables: Array<{ dispose: () => void }>
): THREE.Group {
  const mGroup = new THREE.Group();
  mGroup.position.copy(pos);

  const markerType = ab.markerType || 'generic';
  const hex =
    markerType === 'kidney_stone'
      ? 0xfbbf24
      : markerType === 'lung_opacity'
      ? 0xf97316
      : severityColor(ab.severity);

  if (markerType === 'kidney_stone') {
    // Faceted crystalline calculus marker (illustrative 6 mm stone morphology)
    const stoneGeo = new THREE.DodecahedronGeometry(0.115, 0);
    const sPos = stoneGeo.attributes.position;
    for (let i = 0; i < sPos.count; i++) {
      const vx = sPos.getX(i);
      const vy = sPos.getY(i);
      const vz = sPos.getZ(i);
      const f = 0.88 + 0.24 * Math.abs(Math.sin(vx * 18 + vy * 11 + vz * 14));
      sPos.setXYZ(i, vx * f * 1.15, vy * f * 0.9, vz * f);
    }
    stoneGeo.computeVertexNormals();
    const stoneMat = new THREE.MeshStandardMaterial({
      color: 0xfde68a,
      emissive: 0xd97706,
      emissiveIntensity: 0.72,
      roughness: 0.32,
      metalness: 0.25,
      flatShading: true,
    });
    const stoneMesh = new THREE.Mesh(stoneGeo, stoneMat);
    stoneMesh.rotation.set(0.4, 0.7, 0.2);
    tagPart(
      stoneMesh,
      `${ab.name} (${ab.estimatedSize})`,
      `${ab.locationDescription} — ${ab.explanation}`
    );
    mGroup.add(stoneMesh);
    disposables.push(stoneGeo, stoneMat);
  } else if (markerType === 'lung_opacity') {
    // Soft translucent ground-glass opacity cluster
    const cloudMat = new THREE.MeshBasicMaterial({
      color: 0xf97316,
      transparent: true,
      opacity: 0.42,
      depthWrite: false,
    });
    const puffs: Array<[number, number, number, number]> = [
      [0, 0, 0, 0.19],
      [0.09, 0.05, 0.04, 0.14],
      [-0.08, -0.04, -0.03, 0.15],
      [0.03, -0.08, 0.06, 0.12],
    ];
    puffs.forEach(([px, py, pz, r], idx) => {
      const g = new THREE.SphereGeometry(r, 16, 12);
      const mesh = new THREE.Mesh(g, cloudMat);
      mesh.position.set(px, py, pz);
      if (idx === 0) {
        tagPart(mesh, `${ab.name} (${ab.estimatedSize})`, `${ab.locationDescription} — ${ab.explanation}`);
      }
      mGroup.add(mesh);
      disposables.push(g);
    });
    disposables.push(cloudMat);
  } else if (markerType === 'fracture') {
    // Jagged bone fissure wedge + thin secondary red circular locator ring annotation
    const fissureGeo = createOrganicDeformedGeometry(new THREE.OctahedronGeometry(0.085, 1), (v) => {
      v.x *= 1.65;
      v.y *= 0.32;
      v.z *= 0.75;
    });
    const fissureMat = new THREE.MeshStandardMaterial({
      color: 0xb8432e,
      emissive: 0x3b120b,
      emissiveIntensity: 0.06,
      roughness: 0.88,
    });
    const fissure = new THREE.Mesh(fissureGeo, fissureMat);
    tagPart(fissure, `${ab.name} (${ab.estimatedSize})`, `${ab.locationDescription} — ${ab.explanation}`);
    mGroup.add(fissure);

    const ringGeo = new THREE.TorusGeometry(0.16, 0.008, 8, 32);
    const ringMat = new THREE.MeshBasicMaterial({
      color: 0xef4444,
      transparent: true,
      opacity: 0.75,
      depthWrite: false,
    });
    const ring = new THREE.Mesh(ringGeo, ringMat);
    ring.rotation.x = Math.PI / 2;
    mGroup.add(ring);
    disposables.push(fissureGeo, fissureMat, ringGeo, ringMat);
    return mGroup;
  } else {
    // Irregular lobulated lesion / tumor marker
    const coreGeo = new THREE.IcosahedronGeometry(0.115, 1);
    const coreMat = new THREE.MeshStandardMaterial({
      color: hex,
      emissive: hex,
      emissiveIntensity: 0.9,
      roughness: 0.3,
      metalness: 0.12,
    });
    const core = new THREE.Mesh(coreGeo, coreMat);
    tagPart(core, `${ab.name} (${ab.estimatedSize})`, `${ab.locationDescription} — ${ab.explanation}`);
    mGroup.add(core);
    disposables.push(coreGeo, coreMat);
  }

  // Soft volumetric halo + locator ring used ONLY for non-fracture soft-tissue lesions / calculi
  const haloGeo = new THREE.SphereGeometry(0.24, 22, 16);
  const haloMat = new THREE.MeshBasicMaterial({
    color: hex,
    transparent: true,
    opacity: 0.24,
    depthWrite: false,
    depthTest: false,
  });
  const halo = new THREE.Mesh(haloGeo, haloMat);
  halo.renderOrder = 18;
  mGroup.add(halo);

  const ringGeo = new THREE.TorusGeometry(0.29, 0.015, 8, 32);
  const ringMat = new THREE.MeshBasicMaterial({
    color: hex,
    transparent: true,
    opacity: 0.94,
    depthTest: false,
  });
  const ring = new THREE.Mesh(ringGeo, ringMat);
  ring.rotation.x = Math.PI / 3;
  ring.renderOrder = 20;
  mGroup.add(ring);

  disposables.push(haloGeo, haloMat, ringGeo, ringMat);
  return mGroup;
}

/**
 * Converts a calibrated LPS millimeter mesh into Three.js viewer space while preserving:
 * - Exact isotropic millimeter aspect ratio (single uniform scale factor)
 * - Anatomical orientation: LPS (+X Left, +Y Posterior, +Z Superior) -> Three.js (+X Left, +Y Superior, +Z Anterior)
 *   Rotation around X by -90 deg (det = +1, outward winding preserved!).
 * - Exact lesionCenterMm coordinate mapping via the identical rigid transform.
 */
function buildUncertaintyOverlayGroup(
  anatomyRoot: THREE.Object3D,
  boundingRadius: number,
  clippingPlanes: THREE.Plane[],
  options: UncertaintyOverlayOptions | undefined,
  disposables: BuiltOrganModel['disposables']
): THREE.Group {
  const uGroup = new THREE.Group();
  uGroup.userData.layer = 'uncertainty';
  if (!options || !options.enabled) return uGroup;

  const alpha = THREE.MathUtils.clamp(options.opacity ?? 0.65, 0.1, 1.0);
  const res = options.result;
  const overallScore = res?.overallUncertaintyScore ?? null;

  // 1. Voxel / Slice / Boundary / Multi-scale Heatmap Plane when spatial grid exists
  const grid = res?.heatmapGrid;
  if (grid && grid.width > 0 && grid.height > 0 && grid.values.length === grid.width * grid.height) {
    const rgba = new Uint8Array(grid.width * grid.height * 4);
    for (let y = 0; y < grid.height; y++) {
      // Flip vertically so row 0 of image sits at top (+Y) in Three.js
      const srcY = grid.height - 1 - y;
      for (let x = 0; x < grid.width; x++) {
        const val = grid.values[srcY * grid.width + x];
        const [r, g, b, a] = uncertaintyToRgba(val, alpha * 0.68);
        const dstIdx = (y * grid.width + x) * 4;
        rgba[dstIdx] = r;
        rgba[dstIdx + 1] = g;
        rgba[dstIdx + 2] = b;
        rgba[dstIdx + 3] = a;
      }
    }
    const dataTex = new THREE.DataTexture(rgba, grid.width, grid.height, THREE.RGBAFormat);
    dataTex.magFilter = THREE.LinearFilter;
    dataTex.minFilter = THREE.LinearFilter;
    dataTex.needsUpdate = true;

    const span = Math.max(1.8, Math.min(3.4, boundingRadius * 1.38));
    const planeGeo = new THREE.PlaneGeometry(span, span);
    const planeMat = new THREE.MeshBasicMaterial({
      map: dataTex,
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
      clippingPlanes,
    });
    const planeMesh = new THREE.Mesh(planeGeo, planeMat);
    planeMesh.position.set(0, 0, 0.04);
    planeMesh.renderOrder = 12;
    planeMesh.userData.layer = 'uncertainty';
    uGroup.add(planeMesh);
    disposables.push(dataTex, planeGeo, planeMat);
  }

  // 2. Anatomical Surface Overlay Tint (works for ALL geometries including uploaded 3D meshes & Report-to-3D)
  const findingDetails = res?.findingUncertainties ?? [];
  const overallRgb = uncertaintyToRgba(overallScore, alpha * 0.42);
  const surfaceColor = new THREE.Color(overallRgb[0] / 255, overallRgb[1] / 255, overallRgb[2] / 255);

  const worldPos = new THREE.Vector3();
  const overlayMeshes: Array<{ mesh: THREE.Mesh; parent: THREE.Object3D }> = [];
  anatomyRoot.updateMatrixWorld(true);
  anatomyRoot.traverse((obj) => {
    const mesh = obj as THREE.Mesh;
    if (!mesh.isMesh || !mesh.geometry || !mesh.userData?.isShell) return;
    if (mesh.userData?.layer === 'markers' || mesh.userData?.layer === 'uncertainty') return;
    if (mesh.parent) overlayMeshes.push({ mesh, parent: mesh.parent });
  });

  // Cap surface overlay cloning to keep low-RAM laptops smooth
  overlayMeshes.slice(0, 24).forEach(({ mesh }) => {
    const cloneMat = new THREE.MeshBasicMaterial({
      color: surfaceColor,
      transparent: true,
      opacity: alpha * (grid && grid.mode !== 'unavailable' ? 0.22 : 0.36),
      depthWrite: false,
      polygonOffset: true,
      polygonOffsetFactor: -1,
      side: THREE.DoubleSide,
      clippingPlanes,
    });
    mesh.getWorldPosition(worldPos);
    const tintMesh = new THREE.Mesh(mesh.geometry, cloneMat);
    tintMesh.matrixAutoUpdate = false;
    tintMesh.matrix.copy(mesh.matrixWorld);
    tintMesh.renderOrder = 11;
    tintMesh.userData.layer = 'uncertainty';
    uGroup.add(tintMesh);
    disposables.push(cloneMat);
  });

  // 3. Regional Finding Uncertainty Halos & Calibration Bands (strictly Blue/Yellow/Red/Grey)
  findingDetails.forEach((fd) => {
    const coords = fd.normalizedCoords;
    if (!coords) return;
    const [r, g, b] = uncertaintyToRgba(fd.uncertaintyScore, 1.0);
    const bandColor = new THREE.Color(r / 255, g / 255, b / 255);

    const haloGeo = new THREE.SphereGeometry(0.28, 20, 14);
    const haloMat = new THREE.MeshBasicMaterial({
      color: bandColor,
      transparent: true,
      opacity: alpha * 0.34,
      depthWrite: false,
      clippingPlanes,
    });
    const halo = new THREE.Mesh(haloGeo, haloMat);
    halo.position.set(coords.x, coords.y, coords.z);
    halo.renderOrder = 14;
    tagPart(
      halo,
      `Uncertainty Region: ${fd.findingName}`,
      `${fd.band.toUpperCase()} (${fd.uncertaintyScore !== null ? fd.uncertaintyScore.toFixed(2) : 'UNKNOWN'}) · Calibration: ${fd.calibrationStatus}`
    );
    uGroup.add(halo);

    const contourGeo = new THREE.TorusGeometry(0.32, 0.011, 8, 36);
    const contourMat = new THREE.MeshBasicMaterial({
      color: bandColor,
      transparent: true,
      opacity: Math.min(0.95, alpha * 0.88),
      depthWrite: false,
      clippingPlanes,
    });
    const contour = new THREE.Mesh(contourGeo, contourMat);
    contour.position.set(coords.x, coords.y, coords.z);
    contour.rotation.x = Math.PI / 2.4;
    contour.renderOrder = 15;
    uGroup.add(contour);

    disposables.push(haloGeo, haloMat, contourGeo, contourMat);
  });

  return uGroup;
}

export function buildPatientSpecificMesh(
  payload: PatientMeshPayload,
  abnormalities: AbnormalityFinding[],
  showAbnormalities: boolean,
  clippingPlanes: THREE.Plane[],
  explodedFragments = false,
  textures?: ProceduralTextureSet,
  uncertaintyOverlay?: UncertaintyOverlayOptions
): BuiltOrganModel {
  const shellMaterials: BuiltOrganModel['shellMaterials'] = [];
  const internalMaterials: BuiltOrganModel['internalMaterials'] = [];
  const disposables: BuiltOrganModel['disposables'] = [];
  const root = new THREE.Group();
  const markerGroup = new THREE.Group();
  markerGroup.userData.layer = 'markers';

  const [cx, cy, cz] = payload.centroidMm;
  const minMm = payload.bboxMm.min;
  const maxMm = payload.bboxMm.max;
  const extentMm = Math.max(
    1e-3,
    maxMm[0] - minMm[0],
    maxMm[1] - minMm[1],
    maxMm[2] - minMm[2]
  );
  // Fit uniformly inside a 2.8-unit sphere WITHOUT distorting mm aspect ratios
  const uniformScale = 2.8 / extentMm;

  const isOsseous = /\b(bone|wrist|radius|ulna|femur|tibia|humerus|spine|carpal|metacarpal|skeleton|clavicle|pelvis)\b/i.test(
    payload.organLabel || ''
  );

  const isRas = payload.orientation === 'RAS';
  const toViewer = (xMm: number, yMm: number, zMm: number): [number, number, number] => {
    const dx = xMm - cx;
    const dy = yMm - cy;
    const dz = zMm - cz;
    if (isRas) {
      // RAS (+X Right, +Y Anterior, +Z Superior) -> Viewer (+X Left, +Y Superior, +Z Anterior)
      return [-dx * uniformScale, dz * uniformScale, dy * uniformScale];
    }
    // LPS (+X Left, +Y Posterior, +Z Superior) -> Viewer (+X Left, +Y Superior, +Z Anterior)
    // Pure +90/-90 rotation around X keeps determinant = +1
    return [dx * uniformScale, dz * uniformScale, -dy * uniformScale];
  };

  const buildSubMesh = (
    verts: number[],
    idxs: number[],
    normsSrc: number[] | undefined,
    colorHex: number,
    isBoneSurface: boolean,
    partName: string,
    partDescription: string,
    offsetVec?: THREE.Vector3
  ) => {
    const positions = new Float32Array(verts.length);
    for (let i = 0; i < verts.length; i += 3) {
      const [vx, vy, vz] = toViewer(verts[i], verts[i + 1], verts[i + 2]);
      positions[i] = vx;
      positions[i + 1] = vy;
      positions[i + 2] = vz;
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geo.setIndex(idxs);
    if (normsSrc && normsSrc.length === verts.length) {
      const norms = new Float32Array(normsSrc.length);
      for (let i = 0; i < normsSrc.length; i += 3) {
        const nx = normsSrc[i];
        const ny = normsSrc[i + 1];
        const nz = normsSrc[i + 2];
        if (isRas) {
          norms[i] = -nx;
          norms[i + 1] = nz;
          norms[i + 2] = ny;
        } else {
          norms[i] = nx;
          norms[i + 1] = nz;
          norms[i + 2] = -ny;
        }
      }
      geo.setAttribute('normal', new THREE.BufferAttribute(norms, 3));
    } else {
      geo.computeVertexNormals();
    }

    const shellMat = isBoneSurface
      ? new THREE.MeshStandardMaterial({
          color: colorHex,
          roughness: 0.80,
          metalness: 0.02,
          bumpMap: textures?.boneBump ?? null,
          bumpScale: textures?.boneBump ? 0.024 : 0,
          transparent: false,
          opacity: 1.0,
          side: THREE.DoubleSide,
          clippingPlanes,
          clipShadows: true,
        })
      : new THREE.MeshPhysicalMaterial({
          color: colorHex,
          roughness: 0.42,
          metalness: 0.05,
          clearcoat: 0.25,
          clearcoatRoughness: 0.4,
          transparent: true,
          opacity: 0.92,
          side: THREE.DoubleSide,
          clippingPlanes,
        });
    shellMaterials.push({ mat: shellMat, baseOpacity: isBoneSurface ? 1.0 : 0.92 });
    const mesh = new THREE.Mesh(geo, shellMat);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    if (offsetVec) {
      mesh.position.copy(offsetVec);
    }
    tagPart(mesh, partName, partDescription, true);
    root.add(mesh);
    disposables.push(geo, shellMat);
  };

  const fragments = payload.fragments && payload.fragments.length > 0 ? payload.fragments : null;
  if (fragments) {
    const treatAsBone = isOsseous || fragments.length > 1;
    fragments.forEach((frag, idx) => {
      const [fx, fy, fz] = toViewer(frag.centroidMm[0], frag.centroidMm[1], frag.centroidMm[2]);
      const dir = new THREE.Vector3(fx, fy, fz);
      if (dir.lengthSq() < 1e-5) {
        dir.set(idx === 0 ? 0 : idx % 2 === 1 ? -1 : 1, idx === 0 ? -0.3 : 0.7, 0.25);
      }
      dir.normalize();
      const offsetVec =
        explodedFragments && fragments.length > 1
          ? dir.multiplyScalar(frag.isFractureFragment ? 0.34 : 0.06)
          : new THREE.Vector3();
      const meshHex = treatAsBone
        ? frag.isFractureFragment
          ? 0xd67c5c
          : 0xebe2cf
        : frag.isFractureFragment
        ? 0xf97316
        : 0x38bdf8;
      buildSubMesh(
        frag.vertices,
        frag.indices,
        frag.normals,
        meshHex,
        treatAsBone,
        `${frag.label} (${payload.organLabel})`,
        `${frag.voxelCount.toLocaleString()} voxels · Centroid ${frag.centroidMm.map((n) => n.toFixed(1)).join(', ')} mm (${payload.orientation})`,
        offsetVec
      );
    });
  } else {
    buildSubMesh(
      payload.vertices,
      payload.indices,
      payload.normals,
      isOsseous ? 0xebe2cf : 0x38bdf8,
      isOsseous,
      `Patient-Specific ${payload.organLabel}`,
      `${payload.segmentationEngine} · ${payload.sliceCount} slices · Spacing ${payload.spacingMm.map((n) => n.toFixed(2)).join('×')} mm (${payload.orientation})`
    );
  }

  const labelAnchors: BuiltOrganModel['labelAnchors'] = [
    {
      id: 'patient-organ-origin',
      label: `${payload.organLabel} (Patient-Specific ${payload.orientation})`,
      position: new THREE.Vector3(0, ((maxMm[2] - cz) * uniformScale) + 0.18, 0),
      type: 'organ',
      detail: `${payload.voxelCount.toLocaleString()} voxels · ${payload.spacingMm.map((n) => n.toFixed(2)).join('×')} mm`,
    },
  ];

  const hasMultiFragments = Boolean(fragments && fragments.length > 1);
  if (showAbnormalities && payload.lesionCenterMm && abnormalities.length > 0 && !hasMultiFragments) {
    const [lx, ly, lz] = toViewer(
      payload.lesionCenterMm[0],
      payload.lesionCenterMm[1],
      payload.lesionCenterMm[2]
    );
    const lPos = new THREE.Vector3(lx, ly, lz);
    const ab = abnormalities[0];
    markerGroup.add(createPathologyMarkerGroup(ab, lPos, disposables));
    labelAnchors.push({
      id: `patient-abn-${ab.id}`,
      label: `${ab.name} (LPS Registered)`,
      position: lPos.clone().add(new THREE.Vector3(0, 0.25, 0.08)),
      type: 'abnormality',
      severity: ab.severity,
      detail: `${payload.lesionCenterMm.map((n) => n.toFixed(1)).join(', ')} mm`,
    });
  }

  root.add(markerGroup);
  const box = new THREE.Box3().setFromObject(root);
  const sphere = new THREE.Sphere();
  box.getBoundingSphere(sphere);

  const uncertaintyGroup = buildUncertaintyOverlayGroup(
    root,
    sphere.radius || 1.8,
    clippingPlanes,
    uncertaintyOverlay,
    disposables
  );
  root.add(uncertaintyGroup);

  return {
    group: root,
    shellMaterials,
    internalMaterials,
    disposables,
    markerGroup,
    uncertaintyGroup,
    boundingRadius: sphere.radius || 1.8,
    fractureMeta: {
      fractureCount: hasMultiFragments ? fragments!.length - 1 : 0,
      hasFragments: hasMultiFragments,
      summaryLabel: hasMultiFragments ? `${fragments!.length} Segmented Bone Components (${payload.orientation})` : null,
    },
    labelAnchors,
  };
}

export function buildAnatomicalOrgan(
  organKey: OrganKey,
  textures: ProceduralTextureSet,
  abnormalities: AbnormalityFinding[],
  showAbnormalities: boolean,
  clippingPlanes: THREE.Plane[],
  laterality?: string,
  patientMesh?: PatientMeshPayload | null,
  explodedFragments = false,
  uncertaintyOverlay?: UncertaintyOverlayOptions
): BuiltOrganModel {
  if (patientMesh && patientMesh.vertices.length >= 9 && patientMesh.indices.length >= 3) {
    return buildPatientSpecificMesh(
      patientMesh,
      abnormalities,
      showAbnormalities,
      clippingPlanes,
      explodedFragments,
      textures,
      uncertaintyOverlay
    );
  }

  const shellMaterials: BuiltOrganModel['shellMaterials'] = [];
  const internalMaterials: BuiltOrganModel['internalMaterials'] = [];
  const disposables: BuiltOrganModel['disposables'] = [];

  const wristSide: 'left' | 'right' = (laterality || '').toLowerCase() === 'left' ? 'left' : 'right';
  const fractureSpecs = resolveFractureSpecs(organKey, abnormalities, showAbnormalities);

  let built: {
    group: THREE.Group;
    anchors: BuiltOrganModel['labelAnchors'];
    reconstructedIds?: Set<string>;
    summaryLabel?: string | null;
  };
  switch (organKey) {
    case 'brain':
      built = buildBrain(textures, shellMaterials, internalMaterials, disposables, clippingPlanes);
      break;
    case 'heart':
      built = buildHeart(textures, shellMaterials, internalMaterials, disposables, clippingPlanes);
      break;
    case 'liver':
      built = buildLiver(textures, shellMaterials, internalMaterials, disposables, clippingPlanes);
      break;
    case 'kidney':
      built = buildKidneys(textures, shellMaterials, internalMaterials, disposables, clippingPlanes);
      break;
    case 'spine':
      built = buildSpine(textures, shellMaterials, internalMaterials, disposables, clippingPlanes);
      break;
    case 'bone':
      built = buildBone(
        textures,
        shellMaterials,
        internalMaterials,
        disposables,
        clippingPlanes,
        fractureSpecs,
        explodedFragments
      );
      break;
    case 'wrist':
      built = buildWristForearm(
        textures,
        shellMaterials,
        internalMaterials,
        disposables,
        clippingPlanes,
        wristSide,
        fractureSpecs,
        explodedFragments
      );
      break;
    case 'lungs':
    case 'unknown':
    default:
      built = buildLungs(textures, shellMaterials, internalMaterials, disposables, clippingPlanes);
      break;
  }

  const root = new THREE.Group();
  root.add(built.group);

  const markerGroup = new THREE.Group();
  markerGroup.userData.layer = 'markers';
  const labelAnchors = [...built.anchors];
  const reconstructedIds = built.reconstructedIds ?? new Set<string>();

  if (showAbnormalities && abnormalities.length > 0 && organKey !== 'unknown') {
    abnormalities
      .filter((ab) => ab.locationKnown !== false && !reconstructedIds.has(ab.id))
      .forEach((ab) => {
        // Canonical coordinates from server.ts match Three.js organ mesh centers 1:1
        const pos = new THREE.Vector3(
          ab.normalizedCoords.x,
          ab.normalizedCoords.y,
          ab.normalizedCoords.z
        );

        const mGroup = createPathologyMarkerGroup(ab, pos, disposables);
        markerGroup.add(mGroup);

        const sizeBadge =
          ab.estimatedSize && ab.estimatedSize !== 'UNKNOWN' && !ab.estimatedSize.toLowerCase().includes('requires')
            ? ` · ${ab.estimatedSize}`
            : '';

        labelAnchors.push({
          id: `abn-${ab.id}`,
          label: `${ab.name}${sizeBadge}`,
          position: pos.clone().add(new THREE.Vector3(0, 0.30, 0.12)),
          type: 'abnormality',
          severity: ab.severity,
          detail: `${ab.locationDescription} (${ab.evidenceStatus})`,
        });
      });
  }

  root.add(markerGroup);

  const box = new THREE.Box3().setFromObject(root);
  const sphere = new THREE.Sphere();
  box.getBoundingSphere(sphere);

  const uncertaintyGroup = buildUncertaintyOverlayGroup(
    root,
    sphere.radius || 2,
    clippingPlanes,
    uncertaintyOverlay,
    disposables
  );
  root.add(uncertaintyGroup);

  return {
    group: root,
    shellMaterials,
    internalMaterials,
    disposables,
    markerGroup,
    uncertaintyGroup,
    boundingRadius: sphere.radius || 2,
    fractureMeta: {
      fractureCount: reconstructedIds.size,
      hasFragments: reconstructedIds.size > 0,
      summaryLabel: built.summaryLabel || null,
    },
    labelAnchors,
  };
}
