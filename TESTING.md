# Testing & Verification Guide

## Verified in Sandbox Runtime
1. **Python stdlib unit & regression suite (`backend-fastapi/test_backend_logic.py`)**:
   ```bash
   python3 -m py_compile backend-fastapi/main.py backend-fastapi/model_adapters.py backend-fastapi/egasi/__init__.py backend-fastapi/egasi/registry.py backend-fastapi/egasi/fusion/mattes_mi.py backend-fastapi/egasi/uncertainty/__init__.py backend-fastapi/egasi/uncertainty/probabilistic.py backend-fastapi/egasi/uncertainty/spatial_multimodal.py backend-fastapi/egasi/uncertainty/validation_xai.py backend-fastapi/egasi/spatial/__init__.py backend-fastapi/egasi/longitudinal/__init__.py backend-fastapi/egasi/provenance/__init__.py
   python3 backend-fastapi/test_backend_logic.py
   ```
   Covers adapter honesty, checkpoint SHA-256 verification, modality routing, Taubin smoothing, 40-algorithm registry v2.0.0 & migration map, honest Mattes MI failure when SimpleITK/volumes absent, uncertainty non-fabrication (A06–A10, A26–A40), Engine 3 math (A11–A15), Engine 4 matching/HD/volumetry (A18–A20), and Engine 5 NegEx/ontology/provenance (A21–A25).
2. **TypeScript / Vite build & lint**:
   ```bash
   npm run build
   npm run lint
   ```

## Not Executed in This Sandbox (Requires Optional Packages / Weights)
The following require installing optional external dependencies (`SimpleITK`, `scipy`, `numpy`, `torch`, `monai`, `TotalSegmentator`, `antspyx`, `pydicom`, `scikit-image`) and/or trained clinical weights and real de-identified external datasets:
- Live 3D SimpleITK Mattes MI registration (A02 / A16) on real CT/MRI volumes
- Live ANTs SyN deformable registration (A17)
- Live MONAI / TotalSegmentator organ segmentation & Marching Cubes extraction
- Live PyTorch CNN inference / MC Dropout / Deep Ensembles / TTA (A06 / A07 / A09)
- External clinical dataset validation (AUROC, ECE, conformal exchangeability)
