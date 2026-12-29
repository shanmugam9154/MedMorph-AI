"""
ANATOX AI — Production Companion Python 3.11 FastAPI Backend

Provides:
- Report OCR (PyMuPDF + pytesseract) & Gemini structured extraction (Pipeline A)
- Medical image validation & visual screening (Pipeline B)
- Specialized medical AI adapter registry & inference endpoint (CPU fallback supported)
- Multi-slice DICOM series / NIfTI parsing via pydicom + SimpleITK
- Patient-specific 3D volumetric reconstruction (TotalSegmentator + Marching Cubes)
  preserving exact LPS origin, spacing, direction matrix, and mesh normals
- Optional PostgreSQL persistence via SQLAlchemy (DATABASE_URL)

All uploads are processed in ephemeral temporary directories and deleted automatically.
No patient-identifying DICOM tags are persisted or logged.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import shutil
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

load_dotenv()

START_TIME = time.monotonic()

INVALID_INPUT_MESSAGE = (
    "Invalid input: Please upload a medical image."
)

DISCLAIMER = (
    "ANATOX AI is an educational medical imaging visualization tool, not a "
    "clinically validated diagnostic device. Always consult a qualified radiologist."
)

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_SERIES_BYTES = 150 * 1024 * 1024
ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv("ALLOWED_ORIGINS", "http://localhost:3000").split(",")
    if origin.strip()
]

# Optional imports detected cleanly without failing startup
try:
    import numpy as np  # type: ignore
except ImportError:
    np = None

try:
    import pydicom  # type: ignore
except ImportError:
    pydicom = None

try:
    import SimpleITK as sitk  # type: ignore
except ImportError:
    sitk = None

try:
    from skimage.measure import marching_cubes  # type: ignore
except ImportError:
    marching_cubes = None

try:
    import fitz  # PyMuPDF  # type: ignore
except ImportError:
    fitz = None

try:
    import pytesseract  # type: ignore
    from PIL import Image  # type: ignore
except ImportError:
    pytesseract = None
    Image = None

try:
    from google import genai  # type: ignore
except ImportError:
    genai = None

from db_models import AnalysisRecord, get_session_factory
from model_adapters import (
    ADAPTER_INSTANCES,
    AdapterUnavailableError,
    CheckpointIntegrityError,
    MODEL_REGISTRY,
    ModalityMismatchError,
    VOLUMETRIC_ADAPTER,
    detect_compute_device,
    list_all_adapter_statuses,
)
from egasi import (
    ALGORITHM_REGISTRY,
    REGISTRY_VERSION,
    get_registry_summary,
    get_algorithm_spec,
    migrate_algorithm_id,
    ModalityModelRouter,
)
from egasi.fusion import (
    CrossAttentionModule,
    check_cross_attention_availability,
    MattesRegistrationEngine,
    check_mattes_registration_availability,
    AnatomicalKnowledgeGraph,
    RuleBasedEvidenceFusionEngine,
    ContradictionDetectionEngine,
)
from egasi.uncertainty import MonteCarloDropoutEngine, run_uncertainty_pipeline
from egasi.spatial import (
    KDTreeNearestNeighbor,
    compute_euclidean_distance_between_masks,
    compute_signed_distance_field_metrics,
    build_spatial_relationship_graph,
)
from egasi.longitudinal import (
    LongitudinalRegistrationEngine,
    ANTsSyNRegistrationEngine,
    match_longitudinal_findings,
    compute_hausdorff_distance,
    compute_voxel_volume_comparison,
)
from egasi.provenance import (
    extract_clinical_entities,
    map_anatomical_ontology,
    map_finding_to_landmark,
    build_provenance_record,
)

SessionFactory = get_session_factory()

app = FastAPI(
    title="ANATOX AI 2.0 Backend",
    version="2.0.0",
    description="Optional companion FastAPI service for EGASI (A01-A40), specialized medical AI inference, and calibrated 3D volumetric reconstruction.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization", "X-Service-Token"],
)


def verify_service_token(authorization: Optional[str] = None, x_service_token: Optional[str] = None) -> None:
    """Optional shared-secret protection when BACKEND_SERVICE_TOKEN is configured."""
    expected = os.getenv("BACKEND_SERVICE_TOKEN", "").strip()
    if not expected:
        return
    provided = (x_service_token or "").strip()
    if not provided and authorization and authorization.lower().startswith("bearer "):
        provided = authorization[7:].strip()
    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing backend service token.")


def sanitize_filename(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]", "_", Path(name or "upload").name)
    return cleaned[:120] or "upload"


def get_gemini_client():
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "MY_GEMINI_API_KEY":
        raise HTTPException(
            status_code=503,
            detail="GEMINI_API_KEY is not configured in environment variables.",
        )
    if genai is None:
        raise HTTPException(
            status_code=503,
            detail="google-genai package is not installed.",
        )
    return genai.Client(api_key=api_key)


def persist_record(payload: dict[str, Any], file_label: str) -> Optional[str]:
    if SessionFactory is None:
        return None
    record_id = f"anx-{uuid.uuid4().hex[:12]}"
    try:
        with SessionFactory() as session:
            rec = AnalysisRecord(
                id=record_id,
                pipeline=str(payload.get("pipeline", "REPORT-TO-3D")),
                input_type=str(payload.get("inputType", "unknown")),
                file_label=sanitize_filename(file_label),
                modality=str(payload.get("modality", "Medical Report")),
                organ_key=str(payload.get("organKey", "unknown")),
                overall_status=str(payload.get("overallStatus", "inconclusive")),
                extraction_confidence=payload.get("extractionConfidence"),
                detection_confidence=payload.get("detectionConfidence"),
                summary_json=payload,
                disclaimer=DISCLAIMER,
            )
            session.add(rec)
            session.commit()
        return record_id
    except Exception:
        return None


class ReportExtractRequest(BaseModel):
    fileName: str = Field(default="medical-report", max_length=160)
    mimeType: str = Field(default="text/plain", max_length=80)
    rawText: Optional[str] = Field(default=None, max_length=40000)
    fileBase64: Optional[str] = None


class VisualizationRequest(BaseModel):
    organKey: str = "kidney"
    pipeline: str = "REPORT-TO-3D"
    abnormalities: list[dict[str, Any]] = Field(default_factory=list)


@app.get("/api/health")
def health() -> dict[str, Any]:
    adapters = list_all_adapter_statuses()
    return {
        "ok": True,
        "version": "2.0.0",
        "backend": "python-fastapi",
        "uptimeSeconds": round(time.monotonic() - START_TIME, 1),
        "computeDevice": detect_compute_device(),
        "geminiConfigured": bool(os.getenv("GEMINI_API_KEY")),
        "numpyAvailable": np is not None,
        "pydicomAvailable": pydicom is not None,
        "simpleItkAvailable": sitk is not None,
        "marchingCubesAvailable": marching_cubes is not None,
        "ocrAvailable": bool(fitz is not None and pytesseract is not None),
        "postgresConfigured": SessionFactory is not None,
        "totalSegmentatorAvailable": shutil.which("TotalSegmentator") is not None,
        "specializedModelsTotal": len(adapters),
        "specializedModelsReady": sum(1 for m in adapters if m["installedInRuntime"]),
        "clinicallyValidated": False,
        "evaluationPipeline": "evaluation.py",
    }


@app.get("/api/models")
@app.get("/api/models/capabilities")
def list_models() -> dict[str, Any]:
    adapters = list_all_adapter_statuses()
    return {
        "success": True,
        "runtime": "python-fastapi",
        "computeDevice": detect_compute_device(),
        "clinicallyValidated": False,
        "note": (
            "Specialized medical models are strictly routed by modality and organ. "
            "No model is labeled operational unless its packages and required weights are present. "
            "No model is clinically validated for autonomous diagnosis."
        ),
        "adapters": adapters,
    }


@app.post("/api/models/{adapter_id}/infer")
async def infer_specialized_model(
    adapter_id: str,
    file: UploadFile = File(...),
    modality: str = Form(...),
    organ_key: str = Form(...),
    threshold: float = Form(default=0.5),
) -> JSONResponse:
    if adapter_id not in MODEL_REGISTRY:
        raise HTTPException(status_code=404, detail=f"Unknown model adapter '{adapter_id}'.")
    if adapter_id == "monai_totalsegmentator_volumetric":
        return JSONResponse(
            status_code=400,
            content={
                "success": False,
                "error": "Use POST /api/segmentation for multi-slice CT/MRI volumetric reconstruction.",
            },
        )
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds 25 MB limit.")
    safe_threshold = max(0.05, min(0.95, float(threshold)))
    adapter = ADAPTER_INSTANCES[adapter_id]
    try:
        output = adapter.predict(
            image_bytes=data,
            modality=modality,
            organ_key=organ_key,
            threshold=safe_threshold,
        )
        return JSONResponse(status_code=200, content={"success": True, **output})
    except ModalityMismatchError as exc:
        return JSONResponse(
            status_code=400,
            content={"success": False, "status": "modality_mismatch", "error": str(exc)},
        )
    except AdapterUnavailableError as exc:
        return JSONResponse(
            status_code=501,
            content={"success": False, "status": "unavailable", "error": str(exc)},
        )
    except CheckpointIntegrityError as exc:
        return JSONResponse(
            status_code=501,
            content={"success": False, "status": "checkpoint_invalid", "error": str(exc)},
        )
    except Exception as exc:
        return JSONResponse(
            status_code=500,
            content={"success": False, "status": "inference_error", "error": str(exc)[:300]},
        )


@app.post("/api/upload")
async def upload_ephemeral(file: UploadFile = File(...)) -> dict[str, Any]:
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds 25 MB limit.")
    safe_name = sanitize_filename(file.filename or "upload")
    return {
        "success": True,
        "status": "accepted_ephemeral",
        "uploadId": f"tmp-{uuid.uuid4().hex[:10]}",
        "fileName": safe_name,
        "sizeBytes": len(data),
        "storagePolicy": "Ephemeral memory processing only; no public URLs created.",
    }


@app.post("/api/validate")
async def validate_input(file: UploadFile = File(...)) -> dict[str, Any]:
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds 25 MB limit.")
    mime = (file.content_type or "").lower()
    if mime not in {"image/jpeg", "image/jpg", "image/png", "image/webp", "application/pdf", "application/dicom"}:
        return {
            "success": True,
            "valid": False,
            "message": INVALID_INPUT_MESSAGE,
            "reason": f"Unsupported content type: {mime or 'unknown'}",
        }
    return {
        "success": True,
        "valid": True,
        "fileName": sanitize_filename(file.filename or "input"),
        "mimeType": mime,
        "note": "Basic MIME gate passed. Run /api/report/extract or /api/image/analyze for semantic AI validation.",
    }


def extract_text_locally(file_bytes: bytes, mime_type: str) -> str:
    text_parts: List[str] = []
    if mime_type == "application/pdf" and fitz is not None:
        with fitz.open(stream=file_bytes, filetype="pdf") as doc:
            for page in doc:
                page_txt = page.get_text("text").strip()
                if page_txt:
                    text_parts.append(page_txt)
    elif mime_type.startswith("image/") and pytesseract is not None and Image is not None:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=True) as tmp:
            tmp.write(file_bytes)
            tmp.flush()
            img = Image.open(tmp.name)
            text_parts.append(pytesseract.image_to_string(img))
    return "\n\n".join(text_parts).strip()


@app.post("/api/report/extract")
def report_extract(req: ReportExtractRequest) -> dict[str, Any]:
    extracted_text = (req.rawText or "").strip()

    if not extracted_text and req.fileBase64:
        try:
            raw_bytes = base64.b64decode(req.fileBase64, validate=False)
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Malformed base64 payload.") from exc
        if len(raw_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Decoded file exceeds 25 MB limit.")
        extracted_text = extract_text_locally(raw_bytes, req.mimeType.lower())

    if not extracted_text:
        raise HTTPException(
            status_code=400,
            detail="No readable report text found. Provide rawText or install PyMuPDF/pytesseract.",
        )

    client = get_gemini_client()
    prompt = (
        "Extract structured clinical findings as JSON with keys: "
        "isValidMedicalReport (bool), organKey, modality, overallStatus, "
        "suspectedCondition, positiveFindings (array with finding, laterality, location, "
        "size, depth, volume, evidence, pageRef, severity), negativeFindings (array), "
        "missingInformation (array), extractionConfidence (0-100). "
        "CRITICAL: preserve negations strictly in negativeFindings, never invent missing "
        "measurements (use 'UNKNOWN'), quote exact verbatim evidence, and de-identify PII.\n\n"
        f"SOURCE TEXT:\n{extracted_text[:28000]}"
    )

    response = client.models.generate_content(
        model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        contents=prompt,
        config={"response_mime_type": "application/json"},
    )
    try:
        parsed = json.loads(response.text or "{}")
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=502, detail="Invalid JSON from Gemini model.") from exc

    if not parsed.get("isValidMedicalReport"):
        return {
            "valid": False,
            "rejectionMessage": INVALID_INPUT_MESSAGE,
            "detectedSubject": "Non-medical document",
            "reason": "Input did not match a clinical or radiology report.",
            "confidence": int(parsed.get("extractionConfidence") or 0),
            "analyzedAt": datetime.now(timezone.utc).isoformat(),
        }

    result = {
        "valid": True,
        "pipeline": "REPORT-TO-3D",
        "inputType": req.mimeType,
        "modality": parsed.get("modality", "Medical Report"),
        "organKey": parsed.get("organKey", "unknown"),
        "overallStatus": parsed.get("overallStatus", "documented_finding"),
        "suspectedCondition": parsed.get("suspectedCondition", "Documented finding"),
        "positiveFindings": parsed.get("positiveFindings", []),
        "negativeFindings": parsed.get("negativeFindings", []),
        "missingInformation": parsed.get("missingInformation", []),
        "extractionConfidence": int(parsed.get("extractionConfidence") or 0),
        "detectionConfidence": None,
        "disclaimer": DISCLAIMER,
        "analyzedAt": datetime.now(timezone.utc).isoformat(),
    }
    record_id = persist_record(result, req.fileName)
    if record_id:
        result["id"] = record_id
    return result


@app.post("/api/image/analyze")
async def analyze_image(
    file: UploadFile = File(...),
    source: str = Form(default="upload"),
) -> dict[str, Any]:
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds 25 MB limit.")
    mime = (file.content_type or "image/jpeg").lower()
    if mime not in {"image/jpeg", "image/jpg", "image/png", "image/webp"}:
        raise HTTPException(status_code=400, detail="Unsupported image format.")

    client = get_gemini_client()
    response = client.models.generate_content(
        model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        contents=[
            {
                "role": "user",
                "parts": [
                    {
                        "text": (
                            "Validate if this is a genuine medical scan (X-ray, CT, MRI, Ultrasound). "
                            "Strictly reject selfies, animals, nature, food, and random objects. "
                            "Respond in JSON with isValidMedicalImage (bool), modality, organKey, "
                            "suspectedCondition, findingsSummary, negativeFindings (array), "
                            "confidence (0-100)."
                        )
                    },
                    {"inline_data": {"mime_type": mime, "data": base64.b64encode(data).decode("ascii")}},
                ],
            }
        ],
        config={"response_mime_type": "application/json"},
    )
    parsed = json.loads(response.text or "{}")
    if not parsed.get("isValidMedicalImage"):
        return {
            "valid": False,
            "rejectionMessage": INVALID_INPUT_MESSAGE,
            "reason": "Uploaded image is not a recognized medical scan.",
        }

    result = {
        "valid": True,
        "pipeline": "SCAN-TO-3D",
        "inputType": f"{source}:{mime}",
        "modality": parsed.get("modality", "Other Medical"),
        "organKey": parsed.get("organKey", "unknown"),
        "overallStatus": "possible_finding",
        "suspectedCondition": parsed.get("suspectedCondition", "Visual screening observation"),
        "findingsSummary": parsed.get("findingsSummary", ""),
        "negativeFindings": parsed.get("negativeFindings", []),
        "detectionConfidence": int(parsed.get("confidence") or 0),
        "disclaimer": DISCLAIMER,
        "analyzedAt": datetime.now(timezone.utc).isoformat(),
    }
    record_id = persist_record(result, file.filename or "scan.jpg")
    if record_id:
        result["id"] = record_id
    return result


@app.post("/api/dicom/process")
async def process_dicom_series(
    files: list[UploadFile] = File(...),
    iso_threshold: Optional[float] = Form(default=None),
) -> dict[str, Any]:
    if pydicom is None:
        raise HTTPException(status_code=501, detail="pydicom is not installed on this server.")
    if not files:
        raise HTTPException(status_code=400, detail="Upload at least one .dcm slice.")

    tmp_dir = tempfile.mkdtemp(prefix="anatox_dcm_")
    try:
        saved_paths: list[str] = []
        total_bytes = 0
        for idx, upload in enumerate(files[:256]):
            chunk = await upload.read()
            total_bytes += len(chunk)
            if total_bytes > MAX_SERIES_BYTES:
                raise HTTPException(status_code=413, detail="Series exceeds 150 MB limit.")
            safe_name = f"{idx:04d}_{sanitize_filename(upload.filename or 'slice.dcm')}"
            dest = os.path.join(tmp_dir, safe_name)
            with open(dest, "wb") as out:
                out.write(chunk)
            saved_paths.append(dest)

        headers = []
        for p in saved_paths:
            ds = pydicom.dcmread(p, stop_before_pixels=True, force=True)
            headers.append(
                {
                    "path": p,
                    "modality": str(getattr(ds, "Modality", "Unknown")),
                    "bodyPart": str(getattr(ds, "BodyPartExamined", "Unspecified")),
                    "rows": int(getattr(ds, "Rows", 0) or 0),
                    "cols": int(getattr(ds, "Columns", 0) or 0),
                    "instanceNumber": int(getattr(ds, "InstanceNumber", 0) or 0),
                    "sliceLocation": float(getattr(ds, "SliceLocation", 0.0) or 0.0),
                    "pixelSpacing": str(getattr(ds, "PixelSpacing", "")),
                    "sliceThickness": str(getattr(ds, "SliceThickness", "")),
                }
            )
        headers.sort(key=lambda h: (h["sliceLocation"], h["instanceNumber"]))
        first = headers[0]
        reconstruction_ready = (
            len(headers) >= 16 and bool(first["pixelSpacing"]) and bool(first["sliceThickness"])
        )

        mesh_payload: Optional[dict[str, Any]] = None
        if reconstruction_ready and iso_threshold is not None and sitk is not None and marching_cubes is not None and np is not None:
            reader = sitk.ImageSeriesReader()
            reader.SetFileNames([h["path"] for h in headers])
            image = reader.Execute()
            nifti_path = os.path.join(tmp_dir, "series.nii.gz")
            sitk.WriteImage(image, nifti_path)
            mesh_payload = VOLUMETRIC_ADAPTER.reconstruct_from_volume(
                input_path=nifti_path,
                organ_label=first["bodyPart"] or "volume",
                iso_threshold=iso_threshold,
            )

        return {
            "success": True,
            "sliceCount": len(headers),
            "modality": first["modality"],
            "bodyPartExamined": first["bodyPart"],
            "rows": first["rows"],
            "columns": first["cols"],
            "pixelSpacing": first["pixelSpacing"] or "UNKNOWN",
            "sliceThickness": first["sliceThickness"] or "UNKNOWN",
            "reconstructionReady": reconstruction_ready,
            "patientMesh": mesh_payload,
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@app.post("/api/segmentation")
async def run_segmentation(
    file: Optional[UploadFile] = File(default=None),
    lesion_mask: Optional[UploadFile] = File(default=None),
    segmentation_mask: Optional[UploadFile] = File(default=None),
    organ_label: str = Form(default="kidney_right"),
    laterality: str = Form(default="Unspecified"),
    task: str = Form(default="total"),
    modality: str = Form(default="CT Scan"),
    iso_threshold: Optional[float] = Form(default=None),
    fast_cpu: bool = Form(default=True),
    authorization: Optional[str] = Header(default=None),
    x_service_token: Optional[str] = Header(default=None),
) -> JSONResponse:
    """
    Runs patient-specific 3D CT/MRI volumetric reconstruction when a NIfTI (.nii / .nii.gz)
    file and required libraries/CLI or supplied segmentation mask are provided.
    Never substitutes a missing organ mask with another organ.
    """
    verify_service_token(authorization, x_service_token)
    has_core = sitk is not None and marching_cubes is not None and np is not None
    has_ts = shutil.which("TotalSegmentator") is not None

    if not has_core or (not has_ts and iso_threshold is None and segmentation_mask is None):
        missing = []
        if np is None:
            missing.append("numpy")
        if sitk is None:
            missing.append("SimpleITK")
        if marching_cubes is None:
            missing.append("scikit-image")
        if not has_ts and segmentation_mask is None:
            missing.append("TotalSegmentator CLI")
        return JSONResponse(
            status_code=501,
            content={
                "success": False,
                "status": "unavailable",
                "available": False,
                "missingDependencies": missing,
                "message": (
                    "Volumetric segmentation requires SimpleITK, scikit-image, numpy, and either "
                    "TotalSegmentator CLI, a verified segmentation_mask, or an explicit iso_threshold. No patient-specific mesh was fabricated."
                ),
            },
        )

    if file is None:
        return JSONResponse(
            status_code=400,
            content={
                "success": False,
                "status": "missing_volume",
                "error": "Upload a calibrated NIfTI volume (.nii or .nii.gz) to reconstruct a patient-specific 3D mesh.",
            },
        )

    safe_name = sanitize_filename(file.filename or "volume.nii.gz")
    if not (safe_name.endswith(".nii") or safe_name.endswith(".nii.gz")):
        return JSONResponse(
            status_code=400,
            content={
                "success": False,
                "status": "unsupported_volume_format",
                "error": "Only calibrated NIfTI (.nii / .nii.gz) volumes are supported here; use /api/dicom/process for DICOM series.",
            },
        )

    data = await file.read()
    if len(data) > MAX_SERIES_BYTES:
        return JSONResponse(status_code=413, content={"success": False, "error": "Volume exceeds 150 MB limit."})

    with tempfile.TemporaryDirectory(prefix="anatox_seg_") as tmp_dir:
        dest = os.path.join(tmp_dir, safe_name)
        with open(dest, "wb") as out:
            out.write(data)
        mask_dest: Optional[str] = None
        if lesion_mask is not None:
            safe_mask = sanitize_filename(lesion_mask.filename or "lesion_mask.nii.gz")
            if safe_mask.endswith(".nii") or safe_mask.endswith(".nii.gz"):
                mask_bytes = await lesion_mask.read()
                if len(mask_bytes) <= MAX_SERIES_BYTES:
                    mask_dest = os.path.join(tmp_dir, f"lesion_{safe_mask}")
                    with open(mask_dest, "wb") as mout:
                        mout.write(mask_bytes)
        seg_mask_dest: Optional[str] = None
        if segmentation_mask is not None:
            safe_sm = sanitize_filename(segmentation_mask.filename or "seg_mask.nii.gz")
            if safe_sm.endswith(".nii") or safe_sm.endswith(".nii.gz"):
                sm_bytes = await segmentation_mask.read()
                if len(sm_bytes) <= MAX_SERIES_BYTES:
                    seg_mask_dest = os.path.join(tmp_dir, f"seg_{safe_sm}")
                    with open(seg_mask_dest, "wb") as sout:
                        sout.write(sm_bytes)
        try:
            mesh_payload = VOLUMETRIC_ADAPTER.reconstruct_from_volume(
                input_path=dest,
                organ_label=organ_label,
                laterality=laterality,
                task=task,
                modality=modality,
                iso_threshold=iso_threshold,
                lesion_mask_path=mask_dest,
                segmentation_mask_path=seg_mask_dest,
                fast_cpu=fast_cpu,
            )
            if not mesh_payload.get("success", True):
                return JSONResponse(status_code=422, content=mesh_payload)
            return JSONResponse(
                status_code=200,
                content={
                    "success": True,
                    "status": "completed",
                    "mappingType": "patient_specific",
                    "patientMesh": mesh_payload,
                },
            )
        except AdapterUnavailableError as exc:
            return JSONResponse(
                status_code=501,
                content={"success": False, "status": "unavailable", "error": str(exc)},
            )
        except Exception as exc:
            return JSONResponse(
                status_code=422,
                content={"success": False, "status": "reconstruction_failed", "error": str(exc)[:300]},
            )


@app.post("/api/visualization/generate")
def generate_visualization(req: VisualizationRequest) -> dict[str, Any]:
    return {
        "success": True,
        "sceneSpec": {
            "organKey": req.organKey,
            "pipeline": req.pipeline,
            "reconstructionType": "illustrative_anatomical_reference",
            "markersCount": len(req.abnormalities),
        },
    }


@app.get("/api/history")
def list_history() -> dict[str, Any]:
    if SessionFactory is None:
        return {
            "success": True,
            "storageMode": "unconfigured",
            "records": [],
            "note": "Set DATABASE_URL to enable PostgreSQL history persistence.",
        }
    with SessionFactory() as session:
        rows = (
            session.query(AnalysisRecord)
            .order_by(AnalysisRecord.created_at.desc())
            .limit(50)
            .all()
        )
        return {
            "success": True,
            "storageMode": "postgresql",
            "records": [
                {
                    "id": r.id,
                    "pipeline": r.pipeline,
                    "fileName": r.file_label,
                    "modality": r.modality,
                    "organKey": r.organ_key,
                    "overallStatus": r.overall_status,
                    "createdAt": r.created_at.isoformat(),
                }
                for r in rows
            ],
        }


@app.get("/api/analysis/{analysis_id}")
def get_analysis(analysis_id: str) -> dict[str, Any]:
    if SessionFactory is None:
        raise HTTPException(status_code=404, detail="PostgreSQL DATABASE_URL is not configured.")
    with SessionFactory() as session:
        row = session.query(AnalysisRecord).filter(AnalysisRecord.id == analysis_id).first()
        if not row:
            raise HTTPException(status_code=404, detail="Analysis record not found.")
        return {
            "id": row.id,
            "pipeline": row.pipeline,
            "fileName": row.file_label,
            "modality": row.modality,
            "organKey": row.organ_key,
            "result": row.summary_json,
            "createdAt": row.created_at.isoformat(),
        }


@app.get("/api/egasi/registry")
def egasi_registry() -> dict[str, Any]:
    return {"success": True, **get_registry_summary()}


@app.get("/api/egasi/registry/{algorithm_id}")
def egasi_algorithm(algorithm_id: str) -> dict[str, Any]:
    spec = get_algorithm_spec(algorithm_id)
    if not spec:
        raise HTTPException(status_code=404, detail=f"Algorithm ID {algorithm_id} not found in registry.")
    return {"success": True, "algorithm": spec}


# ==============================================================================
# EGASI Phase 2: Intelligent Multimodal Fusion Endpoints (A01 - A05)
# ==============================================================================

EGASI_FUSION_ENGINE = RuleBasedEvidenceFusionEngine()
EGASI_CONTRADICTION_ENGINE = ContradictionDetectionEngine()
EGASI_MATTES_ENGINE = MattesRegistrationEngine()
EGASI_KNOWLEDGE_GRAPHS: dict[str, AnatomicalKnowledgeGraph] = {}
EGASI_CASE_CONFLICTS: dict[str, list[dict[str, Any]]] = {}


class FusionAnalyzeRequest(BaseModel):
    caseId: str = Field(..., description="Pseudonymous case identifier")
    sources: list[dict[str, Any]] = Field(default_factory=list, description="Array of medical sources")


class FusionRegisterRequest(BaseModel):
    fixedModality: str
    movingModality: str
    fixedRegion: str = ""
    movingRegion: str = ""
    fixedCaseId: Optional[str] = None
    movingCaseId: Optional[str] = None
    transformType: str = "rigid"
    isSegmentationMask: bool = False


class ConflictReviewRequest(BaseModel):
    decision: str = Field(..., description="'acknowledged' or 'resolved'")
    reviewerNote: str = ""


class SpatialAnalyzeRequest(BaseModel):
    calibrated: bool = False
    coordinateSystem: str = "LPS"
    nearThresholdMm: float = 10.0
    structures: list[dict[str, Any]] = Field(default_factory=list)
    maskA: Optional[list[list[list[int]]]] = None
    maskB: Optional[list[list[list[int]]]] = None
    spacingXyzMm: list[float] = Field(default_factory=lambda: [1.0, 1.0, 1.0])


class LongitudinalCompareRequest(BaseModel):
    previousFindings: list[dict[str, Any]] = Field(default_factory=list)
    currentFindings: list[dict[str, Any]] = Field(default_factory=list)
    maxDistanceMm: float = 25.0
    previousVoxelCount: Optional[int] = None
    currentVoxelCount: Optional[int] = None
    previousAffine4x4: Optional[list[float]] = None
    currentAffine4x4: Optional[list[float]] = None
    timeIntervalDays: Optional[float] = None
    surfaceA: Optional[list[list[float]]] = None
    surfaceB: Optional[list[list[float]]] = None
    calibrated: bool = False


class ProvenanceExtractRequest(BaseModel):
    rawText: str = Field(..., max_length=40000)
    sourceId: str = "report-1"
    caseId: str = "case-1"
    studyId: Optional[str] = None
    pageRef: Optional[str] = None


@app.get("/api/egasi/fusion/capabilities")
def egasi_fusion_capabilities() -> dict[str, Any]:
    return {
        "success": True,
        "registryVersion": REGISTRY_VERSION,
        "engine": "Intelligent Multimodal Fusion (EGASI Engine 1)",
        "capabilities": {
            "A01_cross_attention": check_cross_attention_availability(),
            "A02_mattes_registration": check_mattes_registration_availability(),
            "A03_knowledge_graph": {"status": "available", "storage": "in_memory_typed_graph"},
            "A04_rule_based_fusion": {"status": "available", "engine": "deterministic_compatibility_matcher"},
            "A05_contradiction_detection": {"status": "available", "categories": ["laterality", "assertion", "region", "measurement", "temporal"]},
        },
    }


@app.post("/api/egasi/fusion/analyze")
def egasi_fusion_analyze(req: FusionAnalyzeRequest) -> dict[str, Any]:
    case_id = req.caseId
    sources = req.sources
    fusion_result = EGASI_FUSION_ENGINE.fuse_sources(case_id, sources)
    if not fusion_result.get("success"):
        return JSONResponse(status_code=400, content=fusion_result)

    conflicts = EGASI_CONTRADICTION_ENGINE.detect_conflicts(case_id, sources)
    EGASI_CASE_CONFLICTS[case_id] = conflicts

    kg = EGASI_KNOWLEDGE_GRAPHS.setdefault(case_id, AnatomicalKnowledgeGraph(case_id))
    for s in sources:
        sid = s.get("source_id", "src")
        for f in s.get("findings", []):
            kg.populate_from_finding(
                finding_id=f.get("id", "f1"),
                name=f.get("name", "Finding"),
                organ=f.get("organKey") or f.get("organ", "unknown"),
                laterality=f.get("laterality", "Unspecified"),
                region=f.get("locationDescription") or f.get("regionHint", "Anatomical Region"),
                evidence_text=f.get("evidenceQuote") or f.get("visualCue", ""),
                source_id=sid,
                measurement=f.get("estimatedSize"),
            )

    for conf in conflicts:
        r_f = conf.get("related_findings", [])
        if len(r_f) >= 2 and r_f[0] and r_f[1]:
            kg.add_edge(f"finding:{r_f[0]}", f"finding:{r_f[1]}", "CONTRADICTS", {"reason": conf.get("explanation", "")})

    return {
        "success": True,
        "registryVersion": REGISTRY_VERSION,
        "case_id": case_id,
        "fusion": fusion_result,
        "conflicts": conflicts,
        "conflict_count": len(conflicts),
        "knowledge_graph_summary": {
            "node_count": len(kg.nodes),
            "edge_count": len(kg.edges),
        },
    }


@app.post("/api/egasi/fusion/register")
def egasi_fusion_register(req: FusionRegisterRequest) -> JSONResponse:
    result = EGASI_MATTES_ENGINE.register_volumes(
        fixed_modality=req.fixedModality,
        moving_modality=req.movingModality,
        fixed_region=req.fixedRegion,
        moving_region=req.movingRegion,
        fixed_case_id=req.fixedCaseId,
        moving_case_id=req.movingCaseId,
        transform_type=req.transformType,
        is_segmentation_mask=req.isSegmentationMask,
    )
    if not result.get("success"):
        return JSONResponse(status_code=422, content=result)
    return JSONResponse(status_code=200, content={"success": True, **result})


@app.get("/api/egasi/knowledge-graph/{case_id}")
def egasi_get_knowledge_graph(case_id: str) -> dict[str, Any]:
    kg = EGASI_KNOWLEDGE_GRAPHS.get(case_id)
    if not kg:
        return {"success": True, "case_id": case_id, "node_count": 0, "edge_count": 0, "nodes": [], "edges": []}
    return {"success": True, **kg.to_dict()}


@app.get("/api/egasi/conflicts/{case_id}")
def egasi_get_conflicts(case_id: str) -> dict[str, Any]:
    return {"success": True, "case_id": case_id, "conflicts": EGASI_CASE_CONFLICTS.get(case_id, [])}


@app.post("/api/egasi/conflicts/{conflict_id}/review")
def egasi_review_conflict(conflict_id: str, req: ConflictReviewRequest) -> dict[str, Any]:
    review_res = EGASI_CONTRADICTION_ENGINE.record_review(
        conflict_id=conflict_id,
        decision=req.decision,
        reviewer_note=req.reviewerNote,
    )
    return {"success": True, **review_res}


# ==============================================================================
# EGASI Engine 3 (A11 - A15): Spatial Relationship Analysis
# ==============================================================================
@app.post("/api/egasi/spatial/analyze")
def egasi_spatial_analyze(req: SpatialAnalyzeRequest) -> dict[str, Any]:
    spacing = (
        float(req.spacingXyzMm[0]) if len(req.spacingXyzMm) > 0 else 1.0,
        float(req.spacingXyzMm[1]) if len(req.spacingXyzMm) > 1 else 1.0,
        float(req.spacingXyzMm[2]) if len(req.spacingXyzMm) > 2 else 1.0,
    )
    out: dict[str, Any] = {
        "success": True,
        "registryVersion": REGISTRY_VERSION,
        "calibrated": req.calibrated,
    }
    if req.maskA is not None and req.maskB is not None:
        out["A11_edt"] = compute_euclidean_distance_between_masks(
            req.maskA, req.maskB, spacing_xyz_mm=spacing, calibrated=req.calibrated, coordinate_system=req.coordinateSystem
        )
        out["A13_sdf"] = compute_signed_distance_field_metrics(
            req.maskA, req.maskB, spacing_xyz_mm=spacing, calibrated=req.calibrated, coordinate_system=req.coordinateSystem
        )
    if req.structures:
        out["A15_graph"] = build_spatial_relationship_graph(
            req.structures, near_threshold_mm=req.nearThresholdMm, calibrated=req.calibrated, coordinate_system=req.coordinateSystem
        )
    return out


# ==============================================================================
# EGASI Engine 4 (A16 - A20): Longitudinal 3D Tracking
# ==============================================================================
@app.post("/api/egasi/longitudinal/compare")
def egasi_longitudinal_compare(req: LongitudinalCompareRequest) -> dict[str, Any]:
    out: dict[str, Any] = {
        "success": True,
        "registryVersion": REGISTRY_VERSION,
        "A17_ants_availability": ANTsSyNRegistrationEngine.check_availability(),
    }
    if req.previousFindings or req.currentFindings:
        out["A18_hungarian"] = match_longitudinal_findings(
            req.previousFindings, req.currentFindings, max_distance_mm=req.maxDistanceMm
        )
    if req.surfaceA is not None and req.surfaceB is not None:
        pts_a = [(float(p[0]), float(p[1]), float(p[2])) for p in req.surfaceA if len(p) == 3]
        pts_b = [(float(p[0]), float(p[1]), float(p[2])) for p in req.surfaceB if len(p) == 3]
        out["A19_hausdorff"] = compute_hausdorff_distance(pts_a, pts_b, calibrated=req.calibrated)
    if req.previousVoxelCount is not None and req.currentVoxelCount is not None and req.previousAffine4x4 is not None:
        out["A20_volumetry"] = compute_voxel_volume_comparison(
            previous_voxel_count=req.previousVoxelCount,
            current_voxel_count=req.currentVoxelCount,
            previous_affine_4x4=req.previousAffine4x4,
            current_affine_4x4=req.currentAffine4x4,
            time_interval_days=req.timeIntervalDays,
        )
    return out


# ==============================================================================
# EGASI Engine 5 (A21 - A25): Evidence-Linked 3D Anatomy
# ==============================================================================
@app.post("/api/egasi/provenance/extract")
def egasi_provenance_extract(req: ProvenanceExtractRequest) -> dict[str, Any]:
    ner_res = extract_clinical_entities(req.rawText)
    provenance_records = []
    landmarks = []
    for ent in ner_res["entities"]:
        lm = map_finding_to_landmark(
            organ_key=ent["organ_key"],
            laterality=ent["laterality"],
            region=ent["anatomical_region"],
            assertion_status=ent["assertion_status"],
            has_scan_geometry=False,
        )
        landmarks.append({"entity_id": ent["entity_id"], **lm})
        provenance_records.append(
            build_provenance_record(
                finding_id=ent["entity_id"],
                source_id=req.sourceId,
                case_id=req.caseId,
                study_id=req.studyId,
                evidence_passage=ent["source_evidence"],
                char_start=ent["char_start"],
                char_end=ent["char_end"],
                page_ref=req.pageRef,
                algorithm_id="A21",
                measurement_method="documented_report_text" if ent["measurement_value"] is not None else "none",
                source_is_report_only=True,
            )
        )
    return {
        "success": True,
        "registryVersion": REGISTRY_VERSION,
        "A21_ner": ner_res,
        "A24_landmarks": landmarks,
        "A25_provenance": provenance_records,
    }


# ==============================================================================
# EGASI Uncertainty & Validation Endpoints (A06 - A10, A26 - A40)
# ==============================================================================

EGASI_UNCERTAINTY_CACHE: dict[str, dict[str, Any]] = {}


class UncertaintyAnalyzeRequest(BaseModel):
    caseId: str = Field(..., description="Pseudonymous case identifier")
    selectedAlgorithm: str = Field(default="A10")
    registryVersion: Optional[str] = None
    modality: str = Field(default="Other Medical")
    organKey: str = Field(default="unknown")
    sourceType: str = Field(default="upload")
    findings: list[dict[str, Any]] = Field(default_factory=list)
    probabilityPasses: Optional[list[Any]] = None
    ensembleMembers: Optional[list[Any]] = None
    ttaPredictions: Optional[list[Any]] = None
    spatialProbGrid: Optional[list[Optional[float]]] = None
    gridWidth: int = 0
    gridHeight: int = 0
    calibrationProbs: Optional[list[float]] = None
    calibrationLabels: Optional[list[int]] = None
    calibrationScores: Optional[list[float]] = None
    explicitEvidenceCounts: Optional[list[list[float]]] = None
    explicitCrossModalEstimates: Optional[list[dict[str, Any]]] = None
    explicitClassProbs: Optional[dict[str, float]] = None
    imageStats: Optional[dict[str, float]] = None
    referenceMean: Optional[dict[str, float]] = None
    referenceStd: Optional[dict[str, float]] = None
    hasVolumetric3d: bool = False
    conflicts: list[dict[str, Any]] = Field(default_factory=list)


@app.get("/api/egasi/uncertainty/capabilities")
def egasi_uncertainty_capabilities() -> dict[str, Any]:
    mc_status = MonteCarloDropoutEngine.check_availability()
    target_ids = [f"A{i:02d}" for i in range(6, 11)] + [f"A{i:02d}" for i in range(26, 41)]
    algs = {
        aid: {
            "algorithmId": aid,
            "name": ALGORITHM_REGISTRY[aid]["name"],
            "engine": ALGORITHM_REGISTRY[aid]["engine"],
            "availability": ALGORITHM_REGISTRY[aid]["runtime_availability"],
            "limitations": ALGORITHM_REGISTRY[aid]["known_limitations"],
        }
        for aid in target_ids
        if aid in ALGORITHM_REGISTRY
    }
    return {
        "success": True,
        "registryVersion": REGISTRY_VERSION,
        "runtime": "python-fastapi",
        "monteCarloLiveCnn": mc_status,
        "algorithms": algs,
    }


@app.post("/api/egasi/uncertainty/analyze")
def egasi_uncertainty_analyze(req: UncertaintyAnalyzeRequest) -> dict[str, Any]:
    resolved_alg = migrate_algorithm_id(req.selectedAlgorithm, req.registryVersion)
    # Content-based SHA-256 cache key (never relies solely on caseId or finding count)
    payload_bytes = json.dumps(req.model_dump(), sort_keys=True, default=str).encode("utf-8")
    cache_key = hashlib.sha256(payload_bytes).hexdigest()
    if cache_key in EGASI_UNCERTAINTY_CACHE:
        return EGASI_UNCERTAINTY_CACHE[cache_key]

    result = run_uncertainty_pipeline(
        case_id=req.caseId,
        selected_algorithm=resolved_alg,
        modality=req.modality,
        organ_key=req.organKey,
        source_type=req.sourceType,
        findings=req.findings,
        probability_passes=req.probabilityPasses,
        ensemble_members=req.ensembleMembers,
        tta_predictions=req.ttaPredictions,
        spatial_prob_grid=req.spatialProbGrid,
        grid_width=req.gridWidth,
        grid_height=req.gridHeight,
        calibration_probs=req.calibrationProbs,
        calibration_labels=req.calibrationLabels,
        calibration_scores=req.calibrationScores,
        explicit_evidence_counts=req.explicitEvidenceCounts,
        explicit_cross_modal_estimates=req.explicitCrossModalEstimates,
        explicit_class_probs=req.explicitClassProbs,
        image_stats=req.imageStats,
        reference_mean=req.referenceMean,
        reference_std=req.referenceStd,
        has_volumetric_3d=req.hasVolumetric3d,
        conflicts=req.conflicts,
    )
    result["analyzedAt"] = datetime.now(timezone.utc).isoformat()
    if len(EGASI_UNCERTAINTY_CACHE) >= 24:
        oldest = next(iter(EGASI_UNCERTAINTY_CACHE))
        EGASI_UNCERTAINTY_CACHE.pop(oldest, None)
    EGASI_UNCERTAINTY_CACHE[cache_key] = result
    return result




