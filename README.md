# ANATOX AI 2.0 — See Beyond the Scan

**Team:** CUATR1S  
**Architecture:** EGASI v2.0.0 (Evidence-Guided Anatomical Spatial Intelligence)

ANATOX AI transforms medical reports, 2D medical images, and calibrated volumetric studies (DICOM series / NIfTI) into interactive, evidence-linked 3D anatomical visualizations while honestly reporting runtime availability, limitations, and uncertainty.

> **Important Disclosure:** ANATOX AI is an educational, research, and clinical decision-support prototype. It is **not** a certified medical device and is **not** clinically validated for diagnosis or treatment decisions.

## Independent Operations
1. **Report-to-3D:** Extracts documented/negated/suspected findings from medical reports and maps illustrative anatomical references without inventing slice references or mm depth.
2. **Image-to-3D:** Supports multimodal vision screening (with optional specialized Python model routing via `/api/models/:adapterId/infer`) and explicitly flags uncalibrated 2D projections.
3. **Original-Scan-to-3D:** Routes calibrated DICOM/NIfTI volumes to `/api/segmentation` (Python FastAPI + MONAI / TotalSegmentator) using explicit organ/laterality/task validation — never silently substituting organs or fabricating masks.

## Running Locally
```bash
npm install
npm run dev
```

### Optional Python FastAPI Backend
To enable SimpleITK registration (A02/A16), MONAI/TotalSegmentator volumetric reconstruction, or trained medical model adapters, run `/backend-fastapi` (or build `backend-fastapi/Dockerfile` with `INSTALL_ML=false` default for lightweight CPU/4 GB RAM laptops) and set `FASTAPI_BACKEND_URL` and optional `BACKEND_SERVICE_TOKEN` in your `.env`.

See `ARCHITECTURE.md`, `TESTING.md`, and `DEMO_GUIDE.md` for details.
