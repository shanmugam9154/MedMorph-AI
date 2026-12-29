# ANATOX AI — Properly Licensed Dataset Validation Guide

Do **not** confuse software tests, technical model checks, or synthetic pipeline runs with clinical validation. ANATOX AI strictly separates four evidence tiers:

1. **Software Tests**: Unit tests (`test_backend_logic.py`), leakage guards, and metric smoke tests (`--self-test`).
2. **Technical Model Performance**: Adapter preprocessing, checkpoint integrity (SHA-256 + TorchScript check), and CPU/CUDA execution latency.
3. **External Dataset Performance**: Leak-free patient-level evaluation on properly licensed annotated cohorts (`manifest.csv`).
4. **Clinical Validation**: Radiologist-adjudicated multi-center prospective/retrospective reader study (`NOT_CONDUCTED` until published clinical trial evidence exists).

## Recommended Datasets & Licensing

| Domain | Dataset | License / Access | Task |
| --- | --- | --- | --- |
| Chest X-ray | **CheXpert** (Stanford ML) | Research / data use agreement | Multi-label pathology classification |
| Chest X-ray | **NIH ChestX-ray14** | Public research release | 14 thorax findings + bounding boxes |
| Musculoskeletal / Wrist | **Stanford MURA** | Research / non-commercial registration | Upper-extremity abnormality screening |
| Bone Fracture | **FracAtlas** | CC-BY-4.0 | Radiograph fracture classification & localization |
| CT/MRI Segmentation | **TotalSegmentator** | CC-BY-4.0 (dataset) / Apache-2.0 (code) | Multi-organ volumetric masks |
| Renal CT Segmentation | **KiTS23** | CC-BY-NC-SA 4.0 | Kidney & renal tumor voxel segmentation |

## Manifest Format (`manifest.csv`)

Every row **must** include a de-identified `patient_id` so multiple views or slices from the same patient never cross `train`/`val`/`test` splits. Optional `subgroup`, `dice`, and `iou` columns enable subgroup stratification and segmentation evaluation:

```csv
patient_id,split,modality,organ,ground_truth,pred_prob,dice,iou,subgroup
PT-0001,train,X-ray,lungs,1,0.91,,,adult_female
PT-0002,val,X-ray,lungs,0,0.12,,,adult_male
PT-0003,test,X-ray,lungs,1,0.87,0.84,0.72,senior_female
PT-0004,test,X-ray,lungs,0,0.19,,,adult_male
```

## Running Validation

```bash
# Tier 1 — Synthetic pipeline smoke check ONLY (do not report as medical accuracy)
python3 backend-fastapi/run_validation.py --self-test

# Tier 3 — External licensed manifest evaluation (enforces zero patient leakage)
python3 backend-fastapi/run_validation.py \
  --manifest data/chexpert_manifest.csv \
  --threshold 0.5 \
  --out validation-results/chexpert-report.json
```

Outputs include TP/TN/FP/FN, **AUROC + Hanley-McNeil 95% CI**, sensitivity & specificity with **Wilson 95% CI**, precision, recall, F1, Brier score, ECE, mean Dice, mean IoU, and automatic subgroup breakdowns (`byModalityOrgan` and `byCohortSubgroup`).
