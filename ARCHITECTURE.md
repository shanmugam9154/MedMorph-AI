# EGASI Architecture v2.0.0 (Canonical 40-Algorithm Registry)

ANATOX AI uses **Registry Version `2.0.0`** (`src/utils/egasiRegistry.ts` and `backend-fastapi/egasi/registry.py`) containing all **40 algorithms (`A01–A40`)**.

Legacy `v1.0.0` uncertainty IDs `A11–A25` were migrated without removing functionality to **`A26–A40`** via `migrateAlgorithmId()` / `LEGACY_V1_TO_V2_ALGORITHM_MAP`.

## Engine Mapping
- **Engine 1 (`A01–A05`) — Intelligent Multimodal Fusion:** Cross-Attention (weights required), Mattes MI Registration (SimpleITK required — returns `success=false` when unavailable), Anatomical Knowledge Graph, Rule-Based Evidence Fusion, Contradiction Detection.
- **Engine 2 (`A06–A10`) — 3D Uncertainty Mapping:** MC Dropout, Deep Ensembles, Shannon Entropy, Test-Time Augmentation, Voxel-Wise Uncertainty Heatmap (never renders 2D luminance as probability).
- **Engine 3 (`A11–A15`) — Anatomical Spatial Relationship Analysis:** Euclidean Distance Transform, KD-Tree Nearest Neighbor, Signed Distance Field (`<0` inside / `=0` boundary / `>0` outside), Bounding Volume Hierarchy (AABB overlap vs Möller–Trumbore triangle intersection), Graph-Based Spatial Analysis (`calibrated=false` blocks mm distances).
- **Engine 4 (`A16–A20`) — Longitudinal 3D Tracking:** Rigid/Affine Registration (reuses A02), ANTs SyN (optional dependency), Hungarian Matching (strict organ/laterality/name gating), Hausdorff Distance (symmetric HD/HD95), Voxel-Based Volumetry (`|det(affine)| * voxels`, `percentage_change=null` when baseline=0).
- **Engine 5 (`A21–A25`) — Evidence-Linked 3D Anatomy:** Rule-Based Clinical NER, Scope-Aware NegEx/ConText, Internal Anatomical Ontology (no invented SNOMED/FMA codes), Landmark Mapping (suppresses negated/historical/hypothetical), Provenance Graph (no fake slice refs on report-only inputs).
- **Additional Techniques (`A26–A40`) — Uncertainty & Validation:** Migrated Bayesian (explicit counts only), Aleatoric, Epistemic, Predictive Variance, Calibration, Multi-Scale, Boundary, Region-Wise (qualitative states when probabilities absent), Cross-Modal Fusion (explicit measured variances only), Segmentation Refinement, Active Learning, OOD Detection (no hardcoded medical baseline stats), Conformal Prediction (requires calibration scores + verified exchangeability), Evidence Fusion (nullable `evidenceWeight`), Explainable AI (non-severity notice).
