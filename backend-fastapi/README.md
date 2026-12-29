# ANATOX AI — Production Companion Python 3.11 FastAPI Backend

Provides specialized medical AI inference adapters, calibrated CT/MRI volumetric reconstruction (`SimpleITK` + `TotalSegmentator` + `Marching Cubes`), OCR, and optional PostgreSQL persistence outside the Node.js sandbox.

## 1. Docker Compose (Recommended — CPU Fallback Default)

```bash
cd backend-fastapi
docker compose up --build
```

- Default build installs `torch==2.5.1` / `torchvision==0.20.1` **CPU wheels** plus `monai`, `TotalSegmentator`, `torchxrayvision`, `SimpleITK`, `pydicom`, and `scikit-image`.
- For NVIDIA CUDA 12.1 hosts: pass `TORCH_INDEX=cu121` and uncomment the GPU `deploy.resources` block in `docker-compose.yml`.
- Connect the ANATOX AI Node.js frontend by setting:
  ```bash
  export FASTAPI_BACKEND_URL="http://localhost:8000"
  ```

## 2. Local Python 3.11 Virtual Environment

```bash
cd backend-fastapi
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# CPU ML stack (optional):
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1 torchvision==0.20.1
pip install -r requirements-ml.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```

## 3. Endpoints

| Method | Path | Behavior |
| --- | --- | --- |
| `GET` | `/api/health` | Runtime status, compute device (`cpu`/`cuda`), installed libs, model readiness counts |
| `GET` | `/api/models` | License-documented 4-adapter registry (`ready` vs `unavailable`, missing deps & weights) |
| `POST` | `/api/models/{adapter_id}/infer` | Strict modality+organ inference (returns `501` if packages/weights absent, `400` on mismatch) |
| `POST` | `/api/segmentation` | NIfTI (`.nii`/`.nii.gz`) → TotalSegmentator or explicit threshold Marching Cubes mesh in LPS mm |
| `POST` | `/api/dicom/process` | Multi-slice `.dcm` header parsing, de-identification, optional Marching Cubes `patientMesh` |
| `POST` | `/api/report/extract` | Pipeline A: PyMuPDF / Tesseract OCR + Gemini structured extraction |
| `POST` | `/api/image/analyze` | Pipeline B: Gemini Vision screening |
| `GET` | `/api/history` | De-identified PostgreSQL history (when `DATABASE_URL` is configured) |

## 4. Tests & Validation

```bash
python3 backend-fastapi/test_backend_logic.py
python3 backend-fastapi/run_validation.py --self-test
```

See `DATASET_GUIDE.md` for properly licensed external medical validation cohorts (`CheXpert`, `NIH ChestX-ray14`, `MURA`, `FracAtlas`, `TotalSegmentator`, `KiTS23`).
