"""
ANATOX AI — Patient-Level Medical Dataset Validation Runner

Evaluates binary/multi-label model predictions and optional volumetric masks from
a manifest CSV/JSON against ground-truth patient annotations while enforcing:
- Strict 4-tier evidence separation (Software Tests vs Technical vs External Dataset vs Clinical Validation)
- Zero patient overlap across train/val/test splits (leakage guard)
- Separate reporting of positive & negative counts
- Sensitivity & specificity with Wilson 95% confidence intervals
- AUROC with Hanley-McNeil 95% confidence interval
- Subgroup stratification (modality, organ, and optional demographic/site subgroup column)
- Brier score & Expected Calibration Error (ECE)
- Dice & IoU mask overlap when provided

Usage:
    python3 run_validation.py --manifest data/manifest.csv --out validation-report.json
    python3 run_validation.py --self-test   # SYNTHETIC software pipeline check ONLY (NOT clinical!)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

from evaluation import (
    dice_coefficient,
    evaluate_classification,
    iou_score,
    verify_no_patient_leakage,
)


def wilson_ci(successes: int, total: int, z: float = 1.959964) -> Tuple[float, float]:
    """Computes Wilson score 95% confidence interval for a binomial proportion."""
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return (round(max(0.0, center - margin), 4), round(min(1.0, center + margin), 4))


def load_manifest_rows(path: Path) -> List[Dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Manifest not found: {path}")
    if path.suffix.lower() == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            raise ValueError("JSON manifest must be a list of record objects.")
        return [{k: str(v) for k, v in row.items()} for row in raw]
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _summarize_slice(rows: List[Dict[str, str]], threshold: float) -> Dict[str, Any]:
    y_true = [int(r["ground_truth"]) for r in rows]
    y_prob = [float(r["pred_prob"]) for r in rows]
    cls_report = evaluate_classification(y_true=y_true, y_prob=y_prob, threshold=threshold)
    positives = cls_report.tp + cls_report.fn
    negatives = cls_report.tn + cls_report.fp
    sens_ci = wilson_ci(cls_report.tp, positives)
    spec_ci = wilson_ci(cls_report.tn, negatives)

    dice_scores: List[float] = []
    iou_scores: List[float] = []
    for row in rows:
        d_val = row.get("dice", "").strip()
        i_val = row.get("iou", "").strip()
        if d_val:
            dice_scores.append(float(d_val))
        if i_val:
            iou_scores.append(float(i_val))

    return {
        "counts": {
            "total": len(rows),
            "uniquePatients": len({r["patient_id"].strip() for r in rows}),
            "positives": positives,
            "negatives": negatives,
        },
        "classification": {
            "tp": cls_report.tp,
            "tn": cls_report.tn,
            "fp": cls_report.fp,
            "fn": cls_report.fn,
            "sensitivity": cls_report.sensitivity,
            "sensitivity95CI": list(sens_ci),
            "specificity": cls_report.specificity,
            "specificity95CI": list(spec_ci),
            "precision": cls_report.precision,
            "recall": cls_report.recall,
            "f1Score": cls_report.f1_score,
            "auroc": cls_report.auroc,
            "auroc95CI": list(cls_report.auroc_ci95) if cls_report.auroc_ci95 else None,
            "brierScore": cls_report.brier_score,
            "ece": cls_report.ece,
        },
        "segmentation": {
            "samplesWithMasks": len(dice_scores),
            "meanDice": round(sum(dice_scores) / len(dice_scores), 4) if dice_scores else None,
            "meanIoU": round(sum(iou_scores) / len(iou_scores), 4) if iou_scores else None,
        },
    }


def evaluate_manifest_rows(
    rows: List[Dict[str, str]],
    threshold: float = 0.5,
    dataset_label: str = "external_dataset",
    is_synthetic_software_test: bool = False,
) -> Dict[str, Any]:
    required = {"patient_id", "split", "modality", "organ", "ground_truth", "pred_prob"}
    if not rows:
        raise ValueError("Manifest contains zero rows.")
    missing_cols = required - set(rows[0].keys())
    if missing_cols:
        raise ValueError(f"Manifest missing required columns: {sorted(missing_cols)}")

    splits: Dict[str, List[str]] = {"train": [], "val": [], "test": []}
    for row in rows:
        sp = row["split"].strip().lower()
        if sp not in splits:
            raise ValueError(f"Invalid split '{sp}' for patient '{row['patient_id']}'. Expected train/val/test.")
        splits[sp].append(row["patient_id"].strip())

    # Strict patient-level leakage guard — raises ValueError if any patient appears in >1 split
    leakage_summary = verify_no_patient_leakage(
        train_patient_ids=splits["train"],
        val_patient_ids=splits["val"],
        test_patient_ids=splits["test"],
    )

    test_rows = [r for r in rows if r["split"].strip().lower() == "test"]
    if not test_rows:
        raise ValueError("Manifest contains zero rows in the independent 'test' split.")

    overall = _summarize_slice(test_rows, threshold=threshold)

    # Subgroup analysis by modality/organ and optional subgroup column
    by_modality_organ: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    by_custom_subgroup: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in test_rows:
        key = f"{row['modality'].strip()}::{row['organ'].strip().lower()}"
        by_modality_organ[key].append(row)
        sg = (row.get("subgroup") or "").strip()
        if sg:
            by_custom_subgroup[sg].append(row)

    subgroups: Dict[str, Any] = {
        "byModalityOrgan": {k: _summarize_slice(v, threshold) for k, v in sorted(by_modality_organ.items())},
        "byCohortSubgroup": {k: _summarize_slice(v, threshold) for k, v in sorted(by_custom_subgroup.items())},
    }

    return {
        "datasetLabel": dataset_label,
        "validationType": "SYNTHETIC_SOFTWARE_TEST_ONLY" if is_synthetic_software_test else "EXTERNAL_MANIFEST_EVALUATION",
        "clinicallyValidated": False,
        "evidenceTiers": {
            "1_softwareTests": "PASSED (synthetic metric pipeline verification only)" if is_synthetic_software_test else "Evaluated externally",
            "2_technicalModelPerformance": "Unavailable unless paired with live checkpoint weights on real images",
            "3_externalDatasetPerformance": "NOT_RUN (synthetic manifest)" if is_synthetic_software_test else f"Computed on external manifest '{dataset_label}'",
            "4_clinicalValidation": {
                "status": "NOT_CONDUCTED",
                "clinicallyValidated": False,
                "suitableForIndependentDiagnosis": False,
                "requirement": "Prospective/retrospective multi-center radiologist-adjudicated reader study required.",
            },
        },
        "threshold": threshold,
        "leakageCheck": "passed",
        "splitCounts": leakage_summary,
        "testSampleCounts": overall["counts"],
        "classification": overall["classification"],
        "segmentation": overall["segmentation"],
        "subgroups": subgroups,
    }


def _run_synthetic_self_test() -> Dict[str, Any]:
    rows = [
        {"patient_id": "SYN-P01", "split": "train", "modality": "X-ray", "organ": "lungs", "ground_truth": "1", "pred_prob": "0.92", "subgroup": "adult"},
        {"patient_id": "SYN-P02", "split": "val", "modality": "X-ray", "organ": "lungs", "ground_truth": "0", "pred_prob": "0.14", "subgroup": "adult"},
        {"patient_id": "SYN-P03", "split": "test", "modality": "X-ray", "organ": "lungs", "ground_truth": "1", "pred_prob": "0.88", "dice": "0.86", "iou": "0.75", "subgroup": "adult"},
        {"patient_id": "SYN-P04", "split": "test", "modality": "X-ray", "organ": "lungs", "ground_truth": "1", "pred_prob": "0.79", "dice": "0.82", "iou": "0.69", "subgroup": "senior"},
        {"patient_id": "SYN-P05", "split": "test", "modality": "X-ray", "organ": "lungs", "ground_truth": "0", "pred_prob": "0.18", "subgroup": "adult"},
        {"patient_id": "SYN-P06", "split": "test", "modality": "X-ray", "organ": "lungs", "ground_truth": "0", "pred_prob": "0.61", "subgroup": "senior"},
    ]
    report = evaluate_manifest_rows(
        rows,
        threshold=0.5,
        dataset_label="synthetic-pipeline-smoke-test",
        is_synthetic_software_test=True,
    )
    assert report["classification"]["tp"] == 2
    assert report["classification"]["tn"] == 1
    assert report["classification"]["fp"] == 1
    assert report["classification"]["fn"] == 0
    assert report["classification"]["auroc"] == 1.0
    assert report["segmentation"]["meanDice"] == 0.84
    assert "adult" in report["subgroups"]["byCohortSubgroup"]
    assert round(dice_coefficient([1, 1, 0, 0], [1, 0, 1, 0]), 4) == 0.5
    assert round(iou_score([1, 1, 0, 0], [1, 0, 1, 0]), 4) == 0.3333
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="ANATOX AI patient-level validation runner")
    parser.add_argument("--manifest", type=Path, help="Path to CSV/JSON evaluation manifest")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--out", type=Path, help="Optional JSON report destination")
    parser.add_argument("--self-test", action="store_true", help="Run synthetic software smoke test ONLY")
    args = parser.parse_args()

    if args.self_test:
        report = _run_synthetic_self_test()
    elif args.manifest:
        rows = load_manifest_rows(args.manifest)
        report = evaluate_manifest_rows(rows, threshold=args.threshold, dataset_label=args.manifest.stem)
    else:
        parser.error("Provide --manifest <path> or --self-test.")
        return 2

    payload = json.dumps(report, indent=2)
    if args.out:
        args.out.write_text(payload, encoding="utf-8")
    print(payload)
    return 0


if __name__ == "__main__":
    sys.exit(main())
