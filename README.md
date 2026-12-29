# ANATOX AI — See Beyond the Scan

**AI-powered medical visualization and evidence-guided 3D anatomical intelligence**

**Team CUATR1S | NEXITH '26 | HealthTech / AI & ML**

## Overview

ANATOX AI is a research and educational medical visualization prototype that converts information from conventional medical reports and medical images into interactive 3D anatomical representations. It combines AI-based clinical information extraction, medical image screening, anatomical mapping and evidence-linked visualization to help users understand documented findings and their spatial context.

Unlike a conventional static report, ANATOX AI lets users explore anatomy from multiple perspectives, inspect illustrative abnormality markers and compare findings over time. Its optional Python backend supports advanced volumetric medical imaging workflows.

## Problem statement

- Traditional 2D reports and medical images can be difficult for non-specialists to interpret.
- Static images provide limited intuitive understanding of anatomical relationships.
- AI-generated medical explanations can introduce unsupported measurements or findings.

ANATOX AI addresses these challenges by linking visualizations to source evidence and distinguishing documented, uncertain and unavailable information.

## Key features

| Feature | Description |
| --- | --- |
| Report-to-3D | Extracts structured findings from PDF reports, report images or pasted clinical text and maps them to reference anatomy. |
| Medical image analysis | Screens supported medical images, including X-rays and scan images, using server-side Gemini integration. |
| Camera capture | Captures an image and submits it through the same medical image validation workflow. |
| Input validation | Screens unsupported and non-medical inputs before generating findings. |
| Interactive 3D anatomy | Three.js reference organs with rotation, zoom, clipping planes and illustrative pathology markers. |
| Ten-panel visualization studio | Multiple anatomical perspectives, focused views and cross-sections. |
| Anatomical comparison | Compare reference anatomy, screened findings and historical analyses. |
| DICOM processing | Parses DICOM metadata and checks volumetric geometry and reconstruction readiness. |
| Evidence and uncertainty | Preserves source evidence, laterality, negation and unknown measurements; includes uncertainty analysis interfaces. |
| EGASI multimodal fusion | Combines structured evidence and exposes fusion, conflict review and registration capabilities. |
| Analysis history | Browser-local history, historical comparison and JSON export. |
| Optional scan reconstruction | External FastAPI service for supported volumetric CT/MRI processing, segmentation and mesh generation. |

## EGASI architecture

**Evidence-Guided Anatomical Spatial Intelligence (EGASI)** is the project's intelligence framework. It defines five engines:

1. Multimodal evidence fusion
2. Uncertainty mapping
3. Spatial analysis
4. Longitudinal tracking
5. Evidence provenance and traceability

The Python algorithm registry contains 25 algorithm specifications (A01–A25). Fusion and uncertainty modules have dedicated source files and API routes. Registry entries, proposed engines and capability declarations do not establish that every algorithm is fully implemented or clinically validated.

## System workflow

```mermaid
flowchart TD
    A[Medical report, image or camera capture] --> B[Input validation]
    B --> C[Clinical extraction or image screening]
    C --> D[Structured findings and evidence]
    D --> E[Anatomical mapping]
    E --> F[Interactive reference 3D visualization]
    G[Supported volumetric CT or MRI] --> H[Optional FastAPI processing and segmentation]
    H --> I[Scan-derived mesh when supported]
    I --> F
    F --> J[Comparison, insights and history]
```

A single 2D image or written report cannot establish exact patient-specific 3D lesion geometry. Report-based and single-image outputs are illustrative; scan-derived reconstructions require suitable volumetric input and supported processing.

## Technology stack

| Layer | Technology |
| --- | --- |
| Frontend | React, TypeScript, Vite, Tailwind CSS, Lucide |
| Main backend | Node.js, Express |
| AI | Google Gemini API, structured clinical outputs |
| 3D graphics | Three.js, WebGL |
| Medical image processing | dicom-parser, pydicom, SimpleITK, OpenCV |
| Optional Python service | FastAPI, NumPy, SciPy, scikit-image |
| Optional segmentation / inference | PyTorch, MONAI, TotalSegmentator, model-specific adapters |
| OCR and PDF tools (Python) | PyMuPDF, Tesseract via pytesseract |
| Storage | Browser localStorage; optional PostgreSQL through Python backend |
| Testing | TypeScript type checking, Python backend tests, Playwright configuration |

## Run locally (Windows)

Prerequisites: a compatible Node.js release (Node 22.12+ is a reasonable starting point for the Vite toolchain), npm, and a Gemini API key for live AI analysis. The separate Python service is not required to start the web interface.

1. Extract the project ZIP and open its root folder in VS Code. Open a terminal in the folder containing `package.json`.

2. Install dependencies:

   ```powershell
   npm install
   ```

3. Create the environment file:

   ```powershell
   Copy-Item .env.example .env
   ```

   Edit `.env` and set your own key:

   ```env
   GEMINI_API_KEY=your_gemini_api_key
   PORT=3000
   ```

   The server reads environment variables using dotenv. Never commit real API keys or upload them publicly. Obtain a key from Google AI Studio: https://aistudio.google.com/apikey

4. Start the application:

   ```powershell
   npm run dev
   ```

5. Open http://localhost:3000 in your browser. Check http://localhost:3000/api/health for backend configuration status.

## Optional Python backend

The `backend-fastapi/` directory contains the advanced imaging service. Use Python 3.11 and a machine with adequate resources.

In a separate PowerShell terminal:

```powershell
cd backend-fastapi
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Configure the Node project's root `.env` with:

```env
FASTAPI_BACKEND_URL=http://127.0.0.1:8000
```

Restart the Node server. Python health endpoint: http://127.0.0.1:8000/api/health. Configure the Gemini key separately for the Python service if using its AI endpoints. Tesseract OCR requires the native Tesseract executable in addition to its Python wrapper.

Heavy ML dependencies and compatible model weights must be installed separately using the backend documentation. Check `/api/models` for model readiness. For low-memory systems, use the main web application and avoid running the heavy segmentation stack locally.

**Archive note:** the supplied Docker Compose file references a Dockerfile that is not present in this ZIP. Use the virtual-environment approach above unless the Dockerfile is restored.

## Project structure

```text
project-root/
├── src/
│   ├── components/          # Dashboard, upload, viewer, results and history
│   ├── three/               # Anatomical models and textures
│   ├── types/               # Medical data contracts
│   ├── utils/               # DICOM, NIfTI, fusion and uncertainty helpers
│   └── App.tsx
├── backend-fastapi/
│   ├── egasi/               # Algorithm registry and intelligence modules
│   ├── main.py              # FastAPI service
│   ├── model_adapters.py
│   ├── requirements.txt
│   ├── requirements-ml.txt
│   └── test_backend_logic.py
├── tests/e2e/
├── scripts/
├── server.ts                # Express API and Vite integration
├── package.json
├── .env.example
└── README.md
```

## Useful commands

| Command | Purpose |
| --- | --- |
| `npm run dev` | Start the development application |
| `npm run lint` | Run TypeScript checks |
| `npm run build` | Build the frontend and bundled Node server |
| `npm start` | Start the bundled server after building |
| `npm run test:e2e:install` | Install Playwright and Chromium |
| `npm run test:e2e` | Run browser tests after setup |
| `python backend-fastapi/test_backend_logic.py` | Run backend tests with Python dependencies installed |

## SDG alignment

- **SDG 3 — Good Health and Well-being:** supports clearer communication and understanding of medical information in a research setting.
- **SDG 9 — Industry, Innovation and Infrastructure:** explores AI-assisted medical imaging and interactive visualization.

## Future scope

- Expand supported medical modalities and specialized model coverage.
- Complete and independently evaluate the proposed EGASI engines.
- Validate segmentation, spatial measurements and uncertainty using appropriately licensed, de-identified datasets.
- Add stronger authentication, audit controls, secure storage and clinician review workflows before any real-world clinical deployment.

## Team CUATR1S

- J Shanmugam
- J R Lalithsaivardhan
- Darga Vishnu Vardhan
- M Ravi Teja

## Medical disclaimer

ANATOX AI is an educational and research hackathon prototype, not an autonomous diagnostic system, medical device or substitute for a qualified radiologist or physician. AI results may be incomplete or incorrect; absence of a supported finding does not establish that a scan is normal. Use synthetic or appropriately de-identified research data only. No clinical accuracy, regulatory clearance or privacy compliance certification is claimed.

## Project status

This README describes the source archive `medmorph-ai (2).zip`, whose current interface is branded ANATOX AI. Features and commands were inspected from the archive, not verified by running the complete system. Optional model and backend capabilities depend on configuration, dependencies, weights and validation. No project license is assumed because no license file was found in the archive.
