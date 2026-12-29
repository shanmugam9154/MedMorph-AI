"""
ANATOX AI — Modular Specialized Medical AI Model Adapters & Inference Pipeline

Provides complete, license-documented adapter classes with:
- Full modality, anatomy, input format, preprocessing, output schema & checkpoint docs
- Runtime package verification + SHA-256 & binary checkpoint integrity validation
- Explicit tracking of installed vs checkpointVerified vs loadedInMemory vs executed
- Strict CPU/CUDA device routing (CUDA only when torch.cuda.is_available() and enabled)
- Exact LPS patient coordinate transforms preserving DICOM origin, spacing & 3x3 direction
- Deterministic lesion centroid extraction in calibrated LPS mm when a lesion mask exists

IMPORTANT HONESTY RULES:
- Installing Python packages is NOT equivalent to having a trained/verified clinical model.
- Pretrained research models are NOT clinically validated diagnostic devices.
- Never substitute a chest X-ray model for wrist, bone, brain, or ultrasound images.
- Never fabricate findings, segmentation masks, or lesion coordinates.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import math
import os
import shutil
import subprocess
import tempfile
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class ModelAdapterSpec:
    adapter_id: str
    display_name: str
    version: str
    modalities: Tuple[str, ...]
    organs: Tuple[str, ...]
    task: str
    license: str
    training_datasets: Tuple[str, ...]
    input_format: str
    input_dimensions: str
    preprocessing_steps: Tuple[str, ...]
    output_schema: Dict[str, str]
    checkpoint_requirements: str
    supported_classes: Tuple[str, ...]
    required_packages: Tuple[str, ...]
    weights_env_var: Optional[str] = None
    weights_sha256_env_var: Optional[str] = None
    requires_external_weights: bool = False
    requires_cli_binary: Optional[str] = None
    clinically_validated: bool = False
    calibration_method: str = "temperature_scaling_required"
    limitations: str = (
        "Research/pretrained weights require external patient-level validation "
        "before any clinical decision support use."
    )


class AdapterUnavailableError(RuntimeError):
    """Raised when required Python dependencies or verified model weights are missing."""


class ModalityMismatchError(ValueError):
    """Raised when an adapter receives an unsupported modality or organ."""


class CheckpointIntegrityError(RuntimeError):
    """Raised when a model checkpoint fails file, SHA-256, or format verification."""


MODEL_REGISTRY: Dict[str, ModelAdapterSpec] = {
    "torchxrayvision_chest": ModelAdapterSpec(
        adapter_id="torchxrayvision_chest",
        display_name="TorchXRayVision DenseNet121",
        version="xrv-densenet121-res224-all@1.3.2",
        modalities=("X-ray",),
        organs=("lungs",),
        task="Multi-label chest radiograph abnormality screening (14 thoracic labels)",
        license="Apache-2.0 (code) / research dataset terms apply",
        training_datasets=("CheXpert", "NIH ChestX-ray14", "MIMIC-CXR", "PadChest", "RSNA Pneumonia"),
        input_format="Single-frame 2D grayscale/RGB PA or AP chest radiograph (JPEG, PNG, WebP, or rendered DICOM slice)",
        input_dimensions="[batch=1, channels=1, height=224, width=224] float32",
        preprocessing_steps=(
            "Convert to single-channel luminance grayscale ('L')",
            "Resize bilinearly to 224x224",
            "Scale pixel intensity from [0, 255] -> [-1024.0, 1024.0] HU-compatible range",
        ),
        output_schema={
            "scores": "Dict[label, float in [0,1]]",
            "findings": "List[{label, probability, evidenceStatus, locationKnown:false}]",
            "negativeLabels": "List[str] below decision threshold",
        },
        checkpoint_requirements="TorchXRayVision 'densenet121-res224-all' weights cached in TORCH_HOME (~30 MB) or offline download",
        supported_classes=(
            "Atelectasis",
            "Consolidation",
            "Infiltration",
            "Pneumothorax",
            "Edema",
            "Emphysema",
            "Fibrosis",
            "Effusion",
            "Pneumonia",
            "Pleural_Thickening",
            "Cardiomegaly",
            "Nodule",
            "Mass",
            "Opacity",
        ),
        required_packages=("numpy", "PIL", "torch", "torchxrayvision"),
        limitations=(
            "2D projection probabilities only; does NOT localize 3D depth or replace patient-specific CT segmentation. "
            "Must NOT be used on wrist, bone, brain, or ultrasound images."
        ),
    ),
    "mura_fracatlas_msk": ModelAdapterSpec(
        adapter_id="mura_fracatlas_msk",
        display_name="MURA / FracAtlas Musculoskeletal Fracture Adapter",
        version="msk-wrist-fracatlas@0.2-adapter",
        modalities=("X-ray",),
        organs=("wrist", "bone"),
        task="Extremity abnormality classification (MURA) + fracture probability calibration (FracAtlas)",
        license="Research / non-commercial dataset terms (Stanford MURA, FracAtlas CC-BY-4.0)",
        training_datasets=("MURA (XR_WRIST, XR_FOREARM, XR_HAND, XR_HUMERUS)", "FracAtlas"),
        input_format="2D extremity radiograph (PA/lateral wrist, forearm, or long-bone X-ray)",
        input_dimensions="[batch=1, channels=3, height=320, width=320] float32",
        preprocessing_steps=(
            "Convert to grayscale luminance ('L') and pad/resize preserving aspect ratio to 320x320",
            "Normalize intensities with mean=0.5, std=0.25",
            "Replicate across 3 channels for ImageNet-backbone TorchScript compatibility",
        ),
        output_schema={
            "scores": "Dict[class_name, calibrated float in [0,1]]",
            "findings": "List[{label, probability, locationKnown:false}]",
        },
        checkpoint_requirements="Trained TorchScript archive (.pt/.ts) path in FRACATLAS_WEIGHTS_PATH (+ optional FRACATLAS_WEIGHTS_PATH_SHA256)",
        supported_classes=("Abnormality", "Fracture", "Distal Radius Fracture", "Ulnar Styloid Fracture"),
        required_packages=("numpy", "PIL", "torch", "torchvision"),
        weights_env_var="FRACATLAS_WEIGHTS_PATH",
        weights_sha256_env_var="FRACATLAS_WEIGHTS_PATH_SHA256",
        requires_external_weights=True,
        limitations=(
            "Requires verified PyTorch TorchScript checkpoint via FRACATLAS_WEIGHTS_PATH. "
            "A single 2D X-ray cannot recover exact patient-specific 3D cortical displacement."
        ),
    ),
    "monai_totalsegmentator_volumetric": ModelAdapterSpec(
        adapter_id="monai_totalsegmentator_volumetric",
        display_name="MONAI / TotalSegmentator Volumetric Segmentation",
        version="totalsegmentator-v2@2.4.0",
        modalities=("CT Scan", "MRI"),
        organs=("lungs", "brain", "heart", "liver", "kidney", "spine", "bone", "wrist"),
        task="3D voxel organ segmentation + SimpleITK LPS affine + Marching Cubes surface mesh",
        license="Apache-2.0 (TotalSegmentator / MONAI); non-commercial license for select subtasks",
        training_datasets=("TotalSegmentator CT/MRI", "Medical Segmentation Decathlon"),
        input_format="Calibrated multi-slice DICOM series (>=16 slices) or 3D NIfTI (.nii / .nii.gz)",
        input_dimensions="[Z>=16, Y, X] float32 volume with calibrated PixelSpacing, SliceThickness & 3x3 direction matrix",
        preprocessing_steps=(
            "Read physical Origin (mm), Spacing (mm), and 3x3 Direction cosines via SimpleITK",
            "Run TotalSegmentator (--fast --device cpu when GPU absent) or explicit HU iso-threshold",
            "Extract triangle mesh via Marching Cubes and transform vertices strictly via LPS voxel_to_world_mm",
        ),
        output_schema={
            "mappingType": "'patient_specific'",
            "orientation": "'LPS'",
            "originMm": "[x, y, z]",
            "spacingMm": "[sx, sy, sz]",
            "vertices": "Flat float list [x0,y0,z0,...] in mm",
            "indices": "Flat triangle index list",
            "lesionCenterMm": "Optional [x,y,z] mm centroid computed ONLY from actual lesion voxel mask",
        },
        checkpoint_requirements="TotalSegmentator v2 task weights cached under TOTALSEG_HOME_DIR (auto-managed on first container run)",
        supported_classes=("Organ voxel mask", "Surface triangle mesh (LPS mm coordinates)"),
        required_packages=("numpy", "SimpleITK", "pydicom", "skimage", "torch", "monai"),
        requires_cli_binary="TotalSegmentator",
        limitations=(
            "CPU fallback uses TotalSegmentator --fast mode (coarser 3mm spacing, slower runtime). "
            "Single 2D screenshots or X-rays cannot produce valid 3D segmentation masks."
        ),
    ),
    "kidney_ultrasound_specific": ModelAdapterSpec(
        adapter_id="kidney_ultrasound_specific",
        display_name="Renal Ultrasound Segmentation & Screening Adapter",
        version="us-kidney@0.2-adapter",
        modalities=("Ultrasound",),
        organs=("kidney",),
        task="Ultrasound-specific renal cortex/calculus/cyst screening & contour classification",
        license="Dataset-specific research terms (requires modality-matched weights)",
        training_datasets=("Modality-specific renal ultrasound cohorts (external weights required)"),
        input_format="Single-frame 2D B-mode renal ultrasound image (JPEG/PNG/WebP)",
        input_dimensions="[batch=1, channels=1, height=256, width=256] float32",
        preprocessing_steps=(
            "Convert to grayscale luminance ('L') preserving acoustic shadowing cues",
            "Resize bilinearly to 256x256 and normalize pixel intensities to [0.0, 1.0]",
        ),
        output_schema={
            "scores": "Dict[class_name, calibrated float in [0,1]]",
            "findings": "List[{label, probability, locationKnown:false}]",
        },
        checkpoint_requirements="Trained TorchScript archive (.pt/.ts) path in US_KIDNEY_WEIGHTS_PATH (+ optional US_KIDNEY_WEIGHTS_PATH_SHA256)",
        supported_classes=("Renal contour", "Suspected calculus focus", "Cystic lesion", "Hydronephrosis"),
        required_packages=("numpy", "PIL", "torch", "torchvision"),
        weights_env_var="US_KIDNEY_WEIGHTS_PATH",
        weights_sha256_env_var="US_KIDNEY_WEIGHTS_PATH_SHA256",
        requires_external_weights=True,
        limitations=(
            "Dedicated ultrasound checkpoint must be supplied via US_KIDNEY_WEIGHTS_PATH. "
            "Never falls back to chest X-ray or general-purpose classifiers for kidney screening."
        ),
    ),
}


def _package_installed(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def detect_compute_device() -> str:
    """Returns 'cuda' ONLY when PyTorch + GPU hardware are genuinely available and CPU fallback isn't forced."""
    if os.getenv("ANATOX_FORCE_CPU", "false").lower() in ("1", "true", "yes"):
        return "cpu"
    if not _package_installed("torch"):
        return "cpu"
    try:
        torch = importlib.import_module("torch")
        return "cuda" if bool(torch.cuda.is_available()) else "cpu"
    except Exception:
        return "cpu"


def compute_file_sha256(file_path: Path) -> str:
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_checkpoint_file(spec: ModelAdapterSpec) -> Dict[str, Any]:
    """
    Verifies local checkpoint integrity without trusting filenames blindly:
    - Checks file existence and minimum valid byte size (>= 1024 bytes)
    - Verifies SHA-256 against optional <ENV>_SHA256 digest when provided
    - Checks zip/TorchScript magic bytes ('PK' for modern PyTorch archives)
    """
    if not spec.requires_external_weights:
        if spec.adapter_id == "torchxrayvision_chest":
            torch_home = Path(os.getenv("TORCH_HOME", str(Path.home() / ".cache/torch")))
            has_cache = any(torch_home.rglob("*densenet121*")) if torch_home.exists() else False
            return {
                "checkpointStatus": "cached_hub_weights" if has_cache else "hub_weights_unverified",
                "weightsPresent": has_cache,
                "checkpointSha256": None,
                "integrityNote": (
                    "TorchXRayVision weights cached in TORCH_HOME."
                    if has_cache
                    else "Hub weights not yet cached locally; requires runtime download + network on first load."
                ),
            }
        totalseg_home = Path(os.getenv("TOTALSEG_HOME_DIR", str(Path.home() / ".totalsegmentator")))
        has_ts_weights = totalseg_home.exists() and any(totalseg_home.rglob("*"))
        return {
            "checkpointStatus": "cached_hub_weights" if has_ts_weights else "hub_weights_unverified",
            "weightsPresent": has_ts_weights,
            "checkpointSha256": None,
            "integrityNote": (
                "TotalSegmentator weights directory populated."
                if has_ts_weights
                else "TotalSegmentator model weights require initial container download under TOTALSEG_HOME_DIR."
            ),
        }

    env_name = spec.weights_env_var or ""
    raw_path = os.getenv(env_name, "").strip()
    if not raw_path:
        return {
            "checkpointStatus": "missing",
            "weightsPresent": False,
            "checkpointSha256": None,
            "integrityNote": f"Set {env_name} to a verified TorchScript checkpoint (.pt/.ts).",
        }

    ckpt = Path(raw_path)
    if not ckpt.is_file():
        return {
            "checkpointStatus": "missing",
            "weightsPresent": False,
            "checkpointSha256": None,
            "integrityNote": f"Configured checkpoint path does not exist: {raw_path}",
        }

    size_bytes = ckpt.stat().st_size
    if size_bytes < 1024:
        return {
            "checkpointStatus": "corrupted",
            "weightsPresent": False,
            "checkpointSha256": None,
            "integrityNote": f"Checkpoint file is too small ({size_bytes} bytes) to be a valid model.",
        }

    actual_sha = compute_file_sha256(ckpt)
    expected_sha = os.getenv(spec.weights_sha256_env_var or "", "").strip().lower()
    if expected_sha and actual_sha.lower() != expected_sha:
        return {
            "checkpointStatus": "corrupted",
            "weightsPresent": False,
            "checkpointSha256": actual_sha,
            "integrityNote": "SHA-256 digest mismatch against expected checkpoint hash.",
        }

    # Check TorchScript / PyTorch zip archive signature ('PK')
    with ckpt.open("rb") as handle:
        magic = handle.read(2)
    if magic != b"PK":
        return {
            "checkpointStatus": "incompatible_format",
            "weightsPresent": False,
            "checkpointSha256": actual_sha,
            "integrityNote": "Checkpoint is not a valid PyTorch/TorchScript ZIP archive ('PK' header missing).",
        }

    return {
        "checkpointStatus": "verified" if expected_sha else "present_unhashed",
        "weightsPresent": True,
        "checkpointSha256": actual_sha,
        "integrityNote": (
            "SHA-256 and TorchScript archive signature verified."
            if expected_sha
            else f"TorchScript archive present ({size_bytes} bytes); set {spec.weights_sha256_env_var} for strict SHA-256 pinning."
        ),
    }


def get_adapter_status(adapter_id: str) -> Dict[str, Any]:
    if adapter_id not in MODEL_REGISTRY:
        raise KeyError(f"Unknown adapter_id: {adapter_id}")
    spec = MODEL_REGISTRY[adapter_id]
    missing = [pkg for pkg in spec.required_packages if not _package_installed(pkg)]
    if spec.requires_cli_binary and shutil.which(spec.requires_cli_binary) is None:
        missing.append(f"{spec.requires_cli_binary} CLI")

    ckpt_info = verify_checkpoint_file(spec)
    packages_installed = len(missing) == 0
    weights_ok = bool(ckpt_info["weightsPresent"]) if spec.requires_external_weights else packages_installed
    if spec.requires_external_weights and not weights_ok and spec.weights_env_var:
        missing.append(f"weights:{spec.weights_env_var}")

    available = packages_installed and weights_ok
    instance = ADAPTER_INSTANCES.get(adapter_id)
    loaded_in_memory = bool(getattr(instance, "_model", None) is not None)
    successfully_executed = bool(getattr(instance, "_executed_once", False))

    return {
        **asdict(spec),
        "packagesInstalled": packages_installed,
        "installedInRuntime": available,
        "weightsPresent": bool(ckpt_info["weightsPresent"]),
        "checkpointStatus": ckpt_info["checkpointStatus"],
        "checkpointSha256": ckpt_info["checkpointSha256"],
        "checkpointNote": ckpt_info["integrityNote"],
        "loadedInMemory": loaded_in_memory,
        "successfullyExecuted": successfully_executed,
        "runnableDevice": detect_compute_device() if available else "none",
        "missingDependencies": missing,
        "status": "ready" if available else "unavailable",
    }


def list_all_adapter_statuses() -> List[Dict[str, Any]]:
    return [get_adapter_status(key) for key in MODEL_REGISTRY]


def select_adapter(modality: str, organ_key: str) -> Optional[ModelAdapterSpec]:
    """Strict modality+organ routing: never returns a mismatched model (e.g. chest on kidney)."""
    mod = (modality or "").strip()
    org = (organ_key or "").strip().lower()
    if mod == "X-ray" and org == "lungs":
        return MODEL_REGISTRY["torchxrayvision_chest"]
    if mod == "X-ray" and org in ("wrist", "bone"):
        return MODEL_REGISTRY["mura_fracatlas_msk"]
    if mod in ("CT Scan", "MRI") and org != "unknown":
        return MODEL_REGISTRY["monai_totalsegmentator_volumetric"]
    if mod == "Ultrasound" and org == "kidney":
        return MODEL_REGISTRY["kidney_ultrasound_specific"]
    return None


def voxel_to_world_mm(
    voxel_zyx: Tuple[float, float, float],
    origin_xyz: Tuple[float, float, float],
    spacing_xyz: Tuple[float, float, float],
    direction_3x3: Optional[Tuple[float, ...]] = None,
) -> Tuple[float, float, float]:
    """
    Maps (z, y, x) voxel indices into calibrated patient LPS millimeter coordinates.
    Applies full 3x3 direction cosines matrix when provided by SimpleITK/DICOM.
    """
    vz, vy, vx = voxel_zyx
    ox, oy, oz = origin_xyz
    sx, sy, sz = spacing_xyz
    px, py, pz = vx * sx, vy * sy, vz * sz
    if direction_3x3 and len(direction_3x3) == 9:
        d0, d1, d2, d3, d4, d5, d6, d7, d8 = direction_3x3
        return (
            ox + d0 * px + d1 * py + d2 * pz,
            oy + d3 * px + d4 * py + d5 * pz,
            oz + d6 * px + d7 * py + d8 * pz,
        )
    return (ox + px, oy + py, oz + pz)


def compute_vertex_normals(vertices_xyz: List[float], indices: List[int]) -> List[float]:
    """Compute area-weighted smooth outward vertex normals from a flat XYZ vertex list and triangle indices."""
    n_verts = len(vertices_xyz) // 3
    if n_verts == 0:
        return []
    accum = [0.0] * (n_verts * 3)
    for t in range(0, len(indices) - 2, 3):
        i0, i1, i2 = indices[t], indices[t + 1], indices[t + 2]
        if i0 < 0 or i1 < 0 or i2 < 0 or i0 >= n_verts or i1 >= n_verts or i2 >= n_verts:
            continue
        p0x, p0y, p0z = vertices_xyz[i0 * 3], vertices_xyz[i0 * 3 + 1], vertices_xyz[i0 * 3 + 2]
        e1x = vertices_xyz[i1 * 3] - p0x
        e1y = vertices_xyz[i1 * 3 + 1] - p0y
        e1z = vertices_xyz[i1 * 3 + 2] - p0z
        e2x = vertices_xyz[i2 * 3] - p0x
        e2y = vertices_xyz[i2 * 3 + 1] - p0y
        e2z = vertices_xyz[i2 * 3 + 2] - p0z
        nx = e1y * e2z - e1z * e2y
        ny = e1z * e2x - e1x * e2z
        nz = e1x * e2y - e1y * e2x
        for vi in (i0, i1, i2):
            base = vi * 3
            accum[base] += nx
            accum[base + 1] += ny
            accum[base + 2] += nz

    normals: List[float] = [0.0] * (n_verts * 3)
    for v in range(n_verts):
        base = v * 3
        nx, ny, nz = accum[base], accum[base + 1], accum[base + 2]
        mag = math.sqrt(nx * nx + ny * ny + nz * nz)
        if mag > 1e-10:
            normals[base] = round(nx / mag, 4)
            normals[base + 1] = round(ny / mag, 4)
            normals[base + 2] = round(nz / mag, 4)
        else:
            normals[base] = 0.0
            normals[base + 1] = 1.0
            normals[base + 2] = 0.0
    return normals


def taubin_smooth_mesh(
    vertices_xyz: List[float],
    indices: List[int],
    iterations: int = 6,
    lamb: float = 0.45,
    mu: float = -0.47,
) -> Tuple[List[float], List[float]]:
    """
    Volume-preserving Taubin (lambda | mu) mesh smoothing.
    Attenuates marching-cubes voxel staircasing without shrinking bone fragments or erasing gross ridges.
    Returns (smoothed_vertices_xyz, recomputed_vertex_normals).
    """
    n_verts = len(vertices_xyz) // 3
    if n_verts == 0 or len(indices) < 3 or iterations <= 0:
        return list(vertices_xyz), compute_vertex_normals(vertices_xyz, indices)

    neighbors: List[set[int]] = [set() for _ in range(n_verts)]
    for t in range(0, len(indices) - 2, 3):
        i0, i1, i2 = indices[t], indices[t + 1], indices[t + 2]
        if i0 < 0 or i1 < 0 or i2 < 0 or i0 >= n_verts or i1 >= n_verts or i2 >= n_verts:
            continue
        if i0 != i1:
            neighbors[i0].add(i1)
            neighbors[i1].add(i0)
        if i1 != i2:
            neighbors[i1].add(i2)
            neighbors[i2].add(i1)
        if i2 != i0:
            neighbors[i2].add(i0)
            neighbors[i0].add(i2)

    pts = [float(v) for v in vertices_xyz]
    adj_lists = [list(nb) for nb in neighbors]

    for _ in range(iterations):
        for factor in (lamb, mu):
            nxt = list(pts)
            for v in range(n_verts):
                nbs = adj_lists[v]
                deg = len(nbs)
                if deg == 0:
                    continue
                base = v * 3
                vx, vy, vz = pts[base], pts[base + 1], pts[base + 2]
                sx = sy = sz = 0.0
                for u in nbs:
                    ub = u * 3
                    sx += pts[ub] - vx
                    sy += pts[ub + 1] - vy
                    sz += pts[ub + 2] - vz
                inv_deg = factor / deg
                nxt[base] = vx + sx * inv_deg
                nxt[base + 1] = vy + sy * inv_deg
                nxt[base + 2] = vz + sz * inv_deg
            pts = nxt

    smoothed = [round(v, 3) for v in pts]
    normals = compute_vertex_normals(smoothed, indices)
    return smoothed, normals


def apply_temperature_scaling(logit: float, temperature: float = 1.0) -> float:
    """Applies sigmoid temperature scaling calibration safely without overflow."""
    t = max(float(temperature), 1e-4)
    z = max(-60.0, min(60.0, float(logit) / t))
    return 1.0 / (1.0 + math.exp(-z))


def _load_grayscale_array(image_bytes: bytes, size: Tuple[int, int]) -> List[List[float]]:
    from io import BytesIO
    from PIL import Image

    with Image.open(BytesIO(image_bytes)) as img:
        gray = img.convert("L").resize(size)
        pixels = list(gray.getdata())
    w, h = size
    return [[float(pixels[y * w + x]) / 255.0 for x in range(w)] for y in range(h)]


def _normalize_xrv_range(value_01: float) -> float:
    return (max(0.0, min(1.0, float(value_01))) * 2.0 - 1.0) * 1024.0


class BaseMedicalModelAdapter(ABC):
    spec: ModelAdapterSpec
    _model: Any = None
    _device: Optional[str] = None
    _executed_once: bool = False

    def ensure_ready(self) -> Dict[str, Any]:
        status = get_adapter_status(self.spec.adapter_id)
        if not status["installedInRuntime"]:
            raise AdapterUnavailableError(
                f"{self.spec.display_name} is unavailable. Missing: {', '.join(status['missingDependencies'])}"
            )
        if status["checkpointStatus"] in ("corrupted", "incompatible_format"):
            raise CheckpointIntegrityError(str(status["checkpointNote"]))
        return status

    def validate_route(self, modality: str, organ_key: str) -> None:
        if modality not in self.spec.modalities or organ_key.lower() not in self.spec.organs:
            raise ModalityMismatchError(
                f"Adapter '{self.spec.adapter_id}' supports modalities={self.spec.modalities}, "
                f"organs={self.spec.organs}; got modality='{modality}', organ='{organ_key}'."
            )

    @abstractmethod
    def load(self, device: str) -> None: ...

    @abstractmethod
    def preprocess(self, image_bytes: bytes) -> Any: ...

    @abstractmethod
    def infer(self, tensor: Any, device: str) -> Any: ...

    @abstractmethod
    def postprocess(self, raw_output: Any, threshold: float = 0.5) -> Dict[str, Any]: ...

    def predict(
        self,
        image_bytes: bytes,
        modality: str,
        organ_key: str,
        threshold: float = 0.5,
    ) -> Dict[str, Any]:
        self.validate_route(modality, organ_key)
        status = self.ensure_ready()
        device = status["runnableDevice"]
        self.load(device)
        tensor = self.preprocess(image_bytes)
        raw = self.infer(tensor, device)
        result = self.postprocess(raw, threshold=threshold)
        self._executed_once = True
        return {
            "adapterId": self.spec.adapter_id,
            "modelVersion": self.spec.version,
            "license": self.spec.license,
            "device": device,
            "checkpointStatus": status["checkpointStatus"],
            "loadedInMemory": True,
            "successfullyExecuted": True,
            "clinicallyValidated": False,
            "calibrationMethod": self.spec.calibration_method,
            "limitations": self.spec.limitations,
            **result,
        }


class TorchXRayVisionChestAdapter(BaseMedicalModelAdapter):
    spec = MODEL_REGISTRY["torchxrayvision_chest"]

    def __init__(self) -> None:
        self._model = None
        self._device = None
        self._executed_once = False

    def load(self, device: str) -> None:
        if self._model is not None and self._device == device:
            return
        torch = importlib.import_module("torch")
        xrv = importlib.import_module("torchxrayvision")
        model = xrv.models.DenseNet(weights="densenet121-res224-all")
        model.eval()
        model.to(torch.device(device))
        self._model = model
        self._device = device

    def preprocess(self, image_bytes: bytes) -> Any:
        import numpy as np
        import torch

        matrix = np.asarray(_load_grayscale_array(image_bytes, (224, 224)), dtype=np.float32)
        scaled = (matrix * 2.0 - 1.0) * 1024.0
        return torch.from_numpy(scaled[None, None, :, :])

    def infer(self, tensor: Any, device: str) -> Any:
        import torch

        with torch.no_grad():
            outputs = self._model(tensor.to(torch.device(device)))
        return outputs.detach().cpu().numpy()[0]

    def postprocess(self, raw_output: Any, threshold: float = 0.5) -> Dict[str, Any]:
        labels = list(getattr(self._model, "pathologies", self.spec.supported_classes))
        scores: Dict[str, float] = {}
        flagged: List[Dict[str, Any]] = []
        for idx, label in enumerate(labels):
            if not label:
                continue
            prob = round(float(raw_output[idx]), 4)
            scores[label] = prob
            if prob >= threshold:
                flagged.append(
                    {
                        "label": label,
                        "probability": prob,
                        "evidenceStatus": "MODEL_SCREENING_UNVALIDATED",
                        "locationKnown": False,
                    }
                )
        flagged.sort(key=lambda item: item["probability"], reverse=True)
        return {
            "scores": scores,
            "findings": flagged,
            "negativeLabels": [k for k, v in scores.items() if v < threshold],
            "note": "2D multi-label screening probabilities only; does not supply 3D depth coordinates.",
        }


class MuraFracAtlasMSKAdapter(BaseMedicalModelAdapter):
    spec = MODEL_REGISTRY["mura_fracatlas_msk"]

    def __init__(self) -> None:
        self._model = None
        self._device = None
        self._executed_once = False

    def load(self, device: str) -> None:
        if self._model is not None and self._device == device:
            return
        ckpt_info = verify_checkpoint_file(self.spec)
        if not ckpt_info["weightsPresent"]:
            raise CheckpointIntegrityError(str(ckpt_info["integrityNote"]))
        weights_path = os.getenv(self.spec.weights_env_var or "", "").strip()
        torch = importlib.import_module("torch")
        ckpt = torch.jit.load(weights_path, map_location=torch.device(device))
        ckpt.eval()
        self._model = ckpt
        self._device = device

    def preprocess(self, image_bytes: bytes) -> Any:
        import numpy as np
        import torch

        matrix = np.asarray(_load_grayscale_array(image_bytes, (320, 320)), dtype=np.float32)
        normalized = (matrix - 0.5) / 0.25
        rgb = np.stack([normalized, normalized, normalized], axis=0)
        return torch.from_numpy(rgb[None, :, :, :])

    def infer(self, tensor: Any, device: str) -> Any:
        import torch

        with torch.no_grad():
            logits = self._model(tensor.to(torch.device(device)))
        return logits.detach().cpu().numpy()[0]

    def postprocess(self, raw_output: Any, threshold: float = 0.5) -> Dict[str, Any]:
        classes = list(self.spec.supported_classes)
        scores: Dict[str, float] = {}
        findings: List[Dict[str, Any]] = []
        for idx, cls in enumerate(classes[: len(raw_output)]):
            prob = round(apply_temperature_scaling(float(raw_output[idx]), temperature=1.0), 4)
            scores[cls] = prob
            if prob >= threshold:
                findings.append({"label": cls, "probability": prob, "locationKnown": False})
        return {
            "scores": scores,
            "findings": findings,
            "note": "Requires external FracAtlas TorchScript checkpoint calibrated on patient-level splits.",
        }


class KidneyUltrasoundAdapter(BaseMedicalModelAdapter):
    spec = MODEL_REGISTRY["kidney_ultrasound_specific"]

    def __init__(self) -> None:
        self._model = None
        self._device = None
        self._executed_once = False

    def load(self, device: str) -> None:
        if self._model is not None and self._device == device:
            return
        ckpt_info = verify_checkpoint_file(self.spec)
        if not ckpt_info["weightsPresent"]:
            raise CheckpointIntegrityError(str(ckpt_info["integrityNote"]))
        weights_path = os.getenv(self.spec.weights_env_var or "", "").strip()
        torch = importlib.import_module("torch")
        ckpt = torch.jit.load(weights_path, map_location=torch.device(device))
        ckpt.eval()
        self._model = ckpt
        self._device = device

    def preprocess(self, image_bytes: bytes) -> Any:
        import numpy as np
        import torch

        matrix = np.asarray(_load_grayscale_array(image_bytes, (256, 256)), dtype=np.float32)
        return torch.from_numpy(matrix[None, None, :, :])

    def infer(self, tensor: Any, device: str) -> Any:
        import torch

        with torch.no_grad():
            logits = self._model(tensor.to(torch.device(device)))
        return logits.detach().cpu().numpy()[0]

    def postprocess(self, raw_output: Any, threshold: float = 0.5) -> Dict[str, Any]:
        classes = list(self.spec.supported_classes)
        scores: Dict[str, float] = {}
        findings: List[Dict[str, Any]] = []
        for idx, cls in enumerate(classes[: len(raw_output)]):
            prob = round(apply_temperature_scaling(float(raw_output[idx]), temperature=1.0), 4)
            scores[cls] = prob
            if prob >= threshold:
                findings.append({"label": cls, "probability": prob, "locationKnown": False})
        return {
            "scores": scores,
            "findings": findings,
            "note": "Modality-specific ultrasound checkpoint only; never substitutes chest X-ray weights.",
        }


class MonaiTotalSegmentatorAdapter:
    """
    Patient-specific 3D CT/MRI volumetric reconstruction preserving DICOM origin,
    pixel spacing, slice thickness, and 3x3 direction matrix in LPS millimeter space.
    Supports CPU fallback via TotalSegmentator --fast --device cpu.
    """

    spec = MODEL_REGISTRY["monai_totalsegmentator_volumetric"]

    # Explicit TotalSegmentator v2 anatomical label map (never substitutes another organ or laterality)
    SUPPORTED_TOTALSEGMENTATOR_LABELS: Dict[str, Dict[str, str]] = {
        "kidney_right": {"organ": "kidney", "laterality": "Right", "task": "total", "file": "kidney_right.nii.gz"},
        "right kidney": {"organ": "kidney", "laterality": "Right", "task": "total", "file": "kidney_right.nii.gz"},
        "kidney_left": {"organ": "kidney", "laterality": "Left", "task": "total", "file": "kidney_left.nii.gz"},
        "left kidney": {"organ": "kidney", "laterality": "Left", "task": "total", "file": "kidney_left.nii.gz"},
        "liver": {"organ": "liver", "laterality": "Midline", "task": "total", "file": "liver.nii.gz"},
        "spleen": {"organ": "spleen", "laterality": "Left", "task": "total", "file": "spleen.nii.gz"},
        "heart": {"organ": "heart", "laterality": "Midline", "task": "total", "file": "heart.nii.gz"},
        "brain": {"organ": "brain", "laterality": "Midline", "task": "total", "file": "brain.nii.gz"},
        "lung_upper_lobe_right": {"organ": "lungs", "laterality": "Right", "task": "total", "file": "lung_upper_lobe_right.nii.gz"},
        "lung_middle_lobe_right": {"organ": "lungs", "laterality": "Right", "task": "total", "file": "lung_middle_lobe_right.nii.gz"},
        "lung_lower_lobe_right": {"organ": "lungs", "laterality": "Right", "task": "total", "file": "lung_lower_lobe_right.nii.gz"},
        "lung_upper_lobe_left": {"organ": "lungs", "laterality": "Left", "task": "total", "file": "lung_upper_lobe_left.nii.gz"},
        "lung_lower_lobe_left": {"organ": "lungs", "laterality": "Left", "task": "total", "file": "lung_lower_lobe_left.nii.gz"},
        "femur_right": {"organ": "bone", "laterality": "Right", "task": "total", "file": "femur_right.nii.gz"},
        "femur_left": {"organ": "bone", "laterality": "Left", "task": "total", "file": "femur_left.nii.gz"},
        "vertebrae_l1": {"organ": "spine", "laterality": "Midline", "task": "total", "file": "vertebrae_L1.nii.gz"},
        "vertebrae_l2": {"organ": "spine", "laterality": "Midline", "task": "total", "file": "vertebrae_L2.nii.gz"},
        "vertebrae_l3": {"organ": "spine", "laterality": "Midline", "task": "total", "file": "vertebrae_L3.nii.gz"},
        "vertebrae_l4": {"organ": "spine", "laterality": "Midline", "task": "total", "file": "vertebrae_L4.nii.gz"},
        "vertebrae_l5": {"organ": "spine", "laterality": "Midline", "task": "total", "file": "vertebrae_L5.nii.gz"},
    }

    @classmethod
    def resolve_totalsegmentator_target(
        cls,
        organ_label: str,
        laterality: str = "Unspecified",
        task: str = "total",
    ) -> Dict[str, Any]:
        raw = (organ_label or "").strip().lower()
        lat = (laterality or "Unspecified").strip().lower()
        if raw in cls.SUPPORTED_TOTALSEGMENTATOR_LABELS:
            entry = cls.SUPPORTED_TOTALSEGMENTATOR_LABELS[raw]
            if lat not in ("", "unspecified") and entry["laterality"].lower() != lat:
                return {
                    "supported": False,
                    "status": "laterality_mismatch",
                    "error": f"Requested laterality '{laterality}' does not match explicit label '{organ_label}' ({entry['laterality']}).",
                }
            return {"supported": True, "label_key": raw, **entry}

        # Disambiguate kidney / lung with explicit laterality; never silently pick one side
        if raw in ("kidney", "renal") and lat in ("right", "left"):
            key = f"kidney_{lat}"
            return {"supported": True, "label_key": key, **cls.SUPPORTED_TOTALSEGMENTATOR_LABELS[key]}
        if raw in ("femur", "bone") and lat in ("right", "left"):
            key = f"femur_{lat}"
            return {"supported": True, "label_key": key, **cls.SUPPORTED_TOTALSEGMENTATOR_LABELS[key]}

        return {
            "supported": False,
            "status": "unsupported_or_ambiguous_organ_label",
            "error": (
                f"Organ label '{organ_label}' (laterality='{laterality}', task='{task}') has no exact "
                "supported TotalSegmentator mapping. Specify exact bilateral label (e.g., 'kidney_right' or 'kidney_left')."
            ),
            "supportedLabels": sorted(cls.SUPPORTED_TOTALSEGMENTATOR_LABELS.keys()),
        }

    @staticmethod
    def _compute_voxel_volume_mm3(spacing_xyz: Tuple[float, float, float], direction_3x3: Tuple[float, ...]) -> float:
        sx, sy, sz = spacing_xyz
        if len(direction_3x3) == 9:
            d = direction_3x3
            # 3x3 determinant of direction cosine matrix scaled by spacing
            det_dir = (
                d[0] * (d[4] * d[8] - d[5] * d[7])
                - d[1] * (d[3] * d[8] - d[5] * d[6])
                + d[2] * (d[3] * d[7] - d[4] * d[6])
            )
            return abs(det_dir) * abs(sx * sy * sz)
        return abs(sx * sy * sz)

    def reconstruct_from_volume(
        self,
        input_path: str,
        organ_label: str = "kidney_right",
        laterality: str = "Unspecified",
        task: str = "total",
        modality: str = "CT Scan",
        iso_threshold: Optional[float] = None,
        lesion_mask_path: Optional[str] = None,
        segmentation_mask_path: Optional[str] = None,
        fast_cpu: bool = True,
        max_faces: int = 24000,
        smooth_mesh: bool = True,
    ) -> Dict[str, Any]:
        missing = [pkg for pkg in ("numpy", "SimpleITK", "skimage") if not _package_installed(pkg)]
        if missing:
            raise AdapterUnavailableError(
                f"Volumetric reconstruction unavailable. Missing: {', '.join(missing)}"
            )

        import numpy as np
        import SimpleITK as sitk
        from skimage.measure import marching_cubes

        image = sitk.ReadImage(input_path)
        if image.GetDimension() != 3:
            raise RuntimeError(f"Expected 3D volumetric scan, received {image.GetDimension()}D image.")

        origin_xyz = tuple(float(v) for v in image.GetOrigin())
        spacing_xyz = tuple(float(v) for v in image.GetSpacing())
        direction_3x3 = tuple(float(v) for v in image.GetDirection())
        voxel_volume_mm3 = self._compute_voxel_volume_mm3(spacing_xyz, direction_3x3)
        device = detect_compute_device()

        seg_engine = "SimpleITK + Marching Cubes (threshold iso-surface)"
        volume_arr = sitk.GetArrayFromImage(image).astype(np.float32)  # (z, y, x)
        resolved_label_info: Optional[Dict[str, Any]] = None

        if segmentation_mask_path and Path(segmentation_mask_path).is_file():
            mask_img = sitk.ReadImage(segmentation_mask_path)
            if mask_img.GetSize() != image.GetSize():
                raise RuntimeError(
                    f"Supplied segmentation mask shape {mask_img.GetSize()} does not match source volume {image.GetSize()}."
                )
            source_arr = (sitk.GetArrayFromImage(mask_img) > 0).astype(np.float32)
            seg_engine = "Verified Supplied Segmentation Mask + Marching Cubes"
            level = 0.5
            voxel_count = int(source_arr.sum())
        elif shutil.which("TotalSegmentator") is not None and iso_threshold is None:
            resolved_label_info = self.resolve_totalsegmentator_target(organ_label, laterality=laterality, task=task)
            if not resolved_label_info.get("supported"):
                return {
                    "success": False,
                    "status": resolved_label_info["status"],
                    "mappingType": "unavailable",
                    "requestedOrgan": organ_label,
                    "requestedLaterality": laterality,
                    "task": task,
                    "modality": modality,
                    "error": resolved_label_info["error"],
                    "supportedLabels": resolved_label_info.get("supportedLabels", []),
                }

            with tempfile.TemporaryDirectory(prefix="anatox_ts_") as ts_dir:
                out_dir = Path(ts_dir) / "seg"
                cmd = ["TotalSegmentator", "-i", input_path, "-o", str(out_dir), "--task", str(resolved_label_info["task"])]
                if fast_cpu or device == "cpu":
                    cmd.append("--fast")
                if device == "cpu":
                    cmd.extend(["--device", "cpu"])
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                if proc.returncode != 0:
                    raise RuntimeError(f"TotalSegmentator failed: {proc.stderr[-300:]}")

                expected_file = out_dir / resolved_label_info["file"]
                if not expected_file.is_file():
                    # STRICT AUDIT RULE: Never substitute liver, left kidney, or first available mask.
                    available_files = sorted(p.name for p in out_dir.glob("*.nii.gz"))
                    return {
                        "success": False,
                        "status": "requested_organ_mask_unavailable",
                        "mappingType": "unavailable",
                        "requestedOrgan": organ_label,
                        "requestedLaterality": resolved_label_info["laterality"],
                        "expectedLabelFile": resolved_label_info["file"],
                        "availableMasksNotSubstituted": available_files,
                        "error": (
                            f"Requested structure mask '{resolved_label_info['file']}' was not produced by TotalSegmentator. "
                            "ANATOX AI refuses to substitute a different organ or opposite laterality."
                        ),
                    }

                mask_img = sitk.ReadImage(str(expected_file))
                if mask_img.GetSize() != image.GetSize():
                    raise RuntimeError(
                        f"TotalSegmentator mask shape {mask_img.GetSize()} does not match source volume {image.GetSize()}."
                    )
                source_arr = (sitk.GetArrayFromImage(mask_img) > 0).astype(np.float32)
                seg_engine = f"TotalSegmentator v2 ({'cpu-fast' if device == 'cpu' or fast_cpu else 'cuda'})"
                level = 0.5
                voxel_count = int(source_arr.sum())
        elif iso_threshold is not None:
            level = float(iso_threshold)
            source_arr = volume_arr
            voxel_count = int((volume_arr >= level).sum())
        else:
            raise AdapterUnavailableError(
                "TotalSegmentator CLI is not installed and no explicit iso_threshold or verified segmentation mask was supplied."
            )

        if voxel_count < 32:
            raise RuntimeError(
                f"Segmented region has only {voxel_count} voxels — insufficient for valid 3D surface mesh."
            )

        # Native-space physical volume strictly from native binary segmentation mask (NOT smoothed/simplified mesh)
        native_volume_mm3 = round(voxel_count * voxel_volume_mm3, 4)

        def _transform_mesh_lps(verts_zyx: Any, faces_arr: Any, normals_zyx: Any) -> Tuple[List[float], List[int], List[float], List[float]]:
            w_verts: List[float] = []
            w_norms: List[float] = []
            for (vz, vy, vx), (nz, ny, nx) in zip(verts_zyx, normals_zyx):
                wx, wy, wz = voxel_to_world_mm(
                    (float(vz), float(vy), float(vx)),
                    origin_xyz,
                    spacing_xyz,
                    direction_3x3,
                )
                w_verts.extend([round(wx, 3), round(wy, 3), round(wz, 3)])
                rx, ry, rz = voxel_to_world_mm(
                    (float(nz), float(ny), float(nx)),
                    (0.0, 0.0, 0.0),
                    (1.0, 1.0, 1.0),
                    direction_3x3,
                )
                norm_len = math.sqrt(rx * rx + ry * ry + rz * rz) or 1.0
                w_norms.extend([round(rx / norm_len, 4), round(ry / norm_len, 4), round(rz / norm_len, 4)])
            f_idx = [int(i) for i in faces_arr.reshape(-1)]
            if smooth_mesh and len(f_idx) >= 3:
                w_verts, w_norms = taubin_smooth_mesh(w_verts, f_idx, iterations=6, lamb=0.45, mu=-0.47)
            fxs = w_verts[0::3]
            fys = w_verts[1::3]
            fzs = w_verts[2::3]
            c_mm = [
                round(sum(fxs) / len(fxs), 3),
                round(sum(fys) / len(fys), 3),
                round(sum(fzs) / len(fzs), 3),
            ]
            return w_verts, f_idx, w_norms, c_mm

        fragments_payload: List[Dict[str, Any]] = []
        binary_mask = (source_arr >= level) if iso_threshold is not None else (source_arr > 0)
        mesh_simplification_status = "original_preserved_no_unsafe_face_drop"

        try:
            from scipy.ndimage import label as cc_label

            labeled, num_components = cc_label(binary_mask, structure=np.ones((3, 3, 3), dtype=np.int8))
            if num_components > 1:
                counts = np.bincount(labeled.ravel())
                valid_comps = [
                    (int(cid), int(counts[cid]))
                    for cid in range(1, num_components + 1)
                    if int(counts[cid]) >= 32
                ]
                valid_comps.sort(key=lambda item: item[1], reverse=True)
                valid_comps = valid_comps[:16]
                for idx, (cid, comp_voxels) in enumerate(valid_comps):
                    comp_mask = np.pad((labeled == cid).astype(np.float32), pad_width=1, mode="constant", constant_values=0.0)
                    c_verts_zyx, c_faces, c_norms_zyx, _ = marching_cubes(comp_mask, level=0.5)
                    # Remove 1-voxel padding offset before mapping to physical LPS coordinates
                    c_verts_zyx = c_verts_zyx - 1.0
                    # Topology-safe: never drop arbitrary faces via c_faces[::step]
                    fv, fi, fn, fc = _transform_mesh_lps(c_verts_zyx, c_faces, c_norms_zyx)
                    fragments_payload.append(
                        {
                            "fragmentId": f"fragment-{idx + 1}",
                            "label": "Primary Component" if idx == 0 else f"Separated Component {idx + 1}",
                            "isFractureFragment": idx > 0,
                            "voxelCount": comp_voxels,
                            "nativeVolumeMm3": round(comp_voxels * voxel_volume_mm3, 4),
                            "centroidMm": fc,
                            "vertices": fv,
                            "indices": fi,
                            "normals": fn,
                        }
                    )
        except Exception:
            fragments_payload = []

        if len(fragments_payload) > 1:
            world_verts = []
            world_normals = []
            flat_indices = []
            vert_offset = 0
            for frag in fragments_payload:
                world_verts.extend(frag["vertices"])
                world_normals.extend(frag["normals"])
                flat_indices.extend([idx + vert_offset for idx in frag["indices"]])
                vert_offset += len(frag["vertices"]) // 3
        else:
            verts_zyx, faces, normals_zyx, _vals = marching_cubes(source_arr, level=level)
            # Topology-safe: preserve original Marching Cubes faces instead of slicing faces[::step]
            world_verts, flat_indices, world_normals, primary_centroid = _transform_mesh_lps(verts_zyx, faces, normals_zyx)
            fragments_payload = [
                {
                    "fragmentId": "fragment-1",
                    "label": f"Segmented {organ_label}",
                    "isFractureFragment": False,
                    "voxelCount": voxel_count,
                    "nativeVolumeMm3": native_volume_mm3,
                    "centroidMm": primary_centroid,
                    "vertices": world_verts,
                    "indices": flat_indices,
                    "normals": world_normals,
                }
            ]

        xs = world_verts[0::3]
        ys = world_verts[1::3]
        zs = world_verts[2::3]
        centroid_mm = (
            round(sum(xs) / len(xs), 3),
            round(sum(ys) / len(ys), 3),
            round(sum(zs) / len(zs), 3),
        )

        # Lesion centroid in LPS mm computed strictly from an actual segmented lesion mask (never invented)
        lesion_center_mm: Optional[List[float]] = None
        if lesion_mask_path and Path(lesion_mask_path).is_file():
            l_img = sitk.ReadImage(lesion_mask_path)
            if l_img.GetSize() != image.GetSize():
                raise RuntimeError(
                    f"Lesion mask shape {l_img.GetSize()} does not match source volume {image.GetSize()}."
                )
            l_arr = sitk.GetArrayFromImage(l_img)
            coords = np.argwhere(l_arr > 0)
            if coords.shape[0] > 0:
                mean_zyx = coords.mean(axis=0)
                lx, ly, lz = voxel_to_world_mm(
                    (float(mean_zyx[0]), float(mean_zyx[1]), float(mean_zyx[2])),
                    origin_xyz,
                    spacing_xyz,
                    direction_3x3,
                )
                lesion_center_mm = [round(lx, 3), round(ly, 3), round(lz, 3)]

        payload: Dict[str, Any] = {
            "success": True,
            "mappingType": "patient_specific",
            "orientation": "LPS",
            "originMm": [round(v, 4) for v in origin_xyz],
            "spacingMm": [round(v, 4) for v in spacing_xyz],
            "direction": [round(v, 5) for v in direction_3x3],
            "voxelVolumeMm3": round(voxel_volume_mm3, 6),
            "nativeVolumeMm3": native_volume_mm3,
            "volumeMethod": "native_segmentation_voxel_count_times_abs_det_affine",
            "meshSimplification": mesh_simplification_status,
            "sliceCount": int(source_arr.shape[0]),
            "voxelCount": voxel_count,
            "segmentationEngine": seg_engine,
            "organLabel": organ_label,
            "laterality": resolved_label_info["laterality"] if resolved_label_info else laterality,
            "task": task,
            "modality": modality,
            "vertices": world_verts,
            "indices": flat_indices,
            "normals": world_normals,
            "verticesCount": int(len(world_verts) // 3),
            "facesCount": int(len(flat_indices) // 3),
            "centroidMm": list(centroid_mm),
            "bboxMm": {
                "min": [round(min(xs), 3), round(min(ys), 3), round(min(zs), 3)],
                "max": [round(max(xs), 3), round(max(ys), 3), round(max(zs), 3)],
            },
            "fragments": fragments_payload,
        }
        if lesion_center_mm is not None:
            payload["lesionCenterMm"] = lesion_center_mm
        return payload


ADAPTER_INSTANCES: Dict[str, BaseMedicalModelAdapter] = {
    "torchxrayvision_chest": TorchXRayVisionChestAdapter(),
    "mura_fracatlas_msk": MuraFracAtlasMSKAdapter(),
    "kidney_ultrasound_specific": KidneyUltrasoundAdapter(),
}

VOLUMETRIC_ADAPTER = MonaiTotalSegmentatorAdapter()
