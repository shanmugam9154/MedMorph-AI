"""
ANATOX AI — Patient-Level Leak-Free Medical AI Evaluation Suite

Pure Python standard-library metrics (no external install required) so evaluation
checks run reproducibly in any Python 3.11+ environment.

Evaluates:
- Binary classification: sensitivity (recall), specificity, precision, F1 score, AUROC + 95% CI
- Segmentation: Dice coefficient, Intersection-over-Union (IoU)
- Probability calibration: Brier score, Expected Calibration Error (ECE)
- Patient-level split guard: raises ValueError if any patient_id appears across splits
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple


@dataclass(frozen=True)
class ClassificationReport:
    tp: int
    tn: int
    fp: int
    fn: int
    sensitivity: float
    specificity: float
    precision: float
    recall: float
    f1_score: float
    auroc: Optional[float]
    auroc_ci95: Optional[Tuple[float, float]]
    brier_score: float
    ece: float


def _safe_div(num: float, den: float) -> float:
    return num / den if den > 0 else 0.0


def compute_auroc_with_ci(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    z: float = 1.959964,
) -> Tuple[Optional[float], Optional[Tuple[float, float]]]:
    """
    Computes exact AUROC using average-rank Mann-Whitney U statistic (handles ties)
    and Hanley-McNeil (1982) 95% confidence interval.
    Returns (None, None) if either positive or negative class has zero samples.
    """
    n_pos = sum(1 for y in y_true if y == 1)
    n_neg = sum(1 for y in y_true if y == 0)
    if n_pos == 0 or n_neg == 0:
        return None, None

    paired = sorted(zip(y_prob, y_true), key=lambda pair: pair[0])
    # Assign 1-based average ranks on ties
    n = len(paired)
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and paired[j][0] == paired[i][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[k] = avg_rank
        i = j

    rank_sum_pos = sum(ranks[idx] for idx, (_, yt) in enumerate(paired) if yt == 1)
    u_pos = rank_sum_pos - (n_pos * (n_pos + 1)) / 2.0
    auc = max(0.0, min(1.0, u_pos / (n_pos * n_neg)))

    # Hanley-McNeil variance approximation
    q1 = auc / (2.0 - auc) if (2.0 - auc) > 0 else 0.0
    q2 = (2.0 * auc * auc) / (1.0 + auc) if (1.0 + auc) > 0 else 0.0
    var = (
        auc * (1.0 - auc)
        + (n_pos - 1) * (q1 - auc * auc)
        + (n_neg - 1) * (q2 - auc * auc)
    ) / (n_pos * n_neg)
    se = math.sqrt(max(0.0, var))
    ci_low = round(max(0.0, auc - z * se), 4)
    ci_high = round(min(1.0, auc + z * se), 4)
    return round(auc, 4), (ci_low, ci_high)


def evaluate_classification(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    threshold: float = 0.5,
    num_bins: int = 10,
) -> ClassificationReport:
    if len(y_true) != len(y_prob) or len(y_true) == 0:
        raise ValueError("y_true and y_prob must be non-empty sequences of equal length.")

    tp = tn = fp = fn = 0
    brier_sum = 0.0
    bins: List[List[Tuple[int, float]]] = [[] for _ in range(num_bins)]

    for yt, yp in zip(y_true, y_prob):
        if yt not in (0, 1):
            raise ValueError(f"Labels must be binary (0 or 1), got {yt}.")
        p = max(0.0, min(1.0, float(yp)))
        pred = 1 if p >= threshold else 0
        if yt == 1 and pred == 1:
            tp += 1
        elif yt == 0 and pred == 0:
            tn += 1
        elif yt == 0 and pred == 1:
            fp += 1
        else:
            fn += 1
        brier_sum += (p - yt) ** 2
        bin_idx = min(num_bins - 1, int(p * num_bins))
        bins[bin_idx].append((yt, p))

    n = len(y_true)
    sensitivity = _safe_div(tp, tp + fn)
    specificity = _safe_div(tn, tn + fp)
    precision = _safe_div(tp, tp + fp)
    f1 = _safe_div(2 * precision * sensitivity, precision + sensitivity)
    auroc, auroc_ci = compute_auroc_with_ci(y_true, y_prob)

    ece = 0.0
    for bucket in bins:
        if not bucket:
            continue
        acc = sum(y for y, _ in bucket) / len(bucket)
        conf = sum(p for _, p in bucket) / len(bucket)
        ece += (len(bucket) / n) * abs(acc - conf)

    return ClassificationReport(
        tp=tp,
        tn=tn,
        fp=fp,
        fn=fn,
        sensitivity=round(sensitivity, 4),
        specificity=round(specificity, 4),
        precision=round(precision, 4),
        recall=round(sensitivity, 4),
        f1_score=round(f1, 4),
        auroc=auroc,
        auroc_ci95=auroc_ci,
        brier_score=round(brier_sum / n, 4),
        ece=round(ece, 4),
    )


def dice_coefficient(mask_true: Sequence[int], mask_pred: Sequence[int]) -> float:
    if len(mask_true) != len(mask_pred) or len(mask_true) == 0:
        raise ValueError("Masks must be non-empty flat binary sequences of equal length.")
    inter = sum(1 for a, b in zip(mask_true, mask_pred) if a and b)
    total = sum(1 for a in mask_true if a) + sum(1 for b in mask_pred if b)
    return 1.0 if total == 0 else round((2.0 * inter) / total, 4)


def iou_score(mask_true: Sequence[int], mask_pred: Sequence[int]) -> float:
    if len(mask_true) != len(mask_pred) or len(mask_true) == 0:
        raise ValueError("Masks must be non-empty flat binary sequences of equal length.")
    inter = sum(1 for a, b in zip(mask_true, mask_pred) if a and b)
    union = sum(1 for a, b in zip(mask_true, mask_pred) if a or b)
    return 1.0 if union == 0 else round(inter / union, 4)


def verify_no_patient_leakage(
    train_patient_ids: Iterable[str],
    val_patient_ids: Iterable[str],
    test_patient_ids: Iterable[str],
) -> Dict[str, int]:
    tr: Set[str] = set(train_patient_ids)
    va: Set[str] = set(val_patient_ids)
    te: Set[str] = set(test_patient_ids)
    overlaps = {
        "train_val": tr & va,
        "train_test": tr & te,
        "val_test": va & te,
    }
    for name, overlap in overlaps.items():
        if overlap:
            raise ValueError(f"Patient-level data leakage detected in {name}: {sorted(overlap)[:5]}")
    return {"train_patients": len(tr), "val_patients": len(va), "test_patients": len(te)}


def _self_test() -> None:
    report = evaluate_classification([1, 1, 0, 0], [0.9, 0.7, 0.2, 0.1])
    assert report.sensitivity == 1.0 and report.specificity == 1.0 and report.auroc == 1.0, report
    assert math.isclose(dice_coefficient([1, 1, 0, 0], [1, 0, 1, 0]), 0.5)
    assert math.isclose(iou_score([1, 1, 0, 0], [1, 0, 1, 0]), 0.3333)
    counts = verify_no_patient_leakage(["p1", "p2"], ["p3"], ["p4"])
    assert counts == {"train_patients": 2, "val_patients": 1, "test_patients": 1}
    try:
        verify_no_patient_leakage(["p1"], ["p1"], ["p2"])
        raise AssertionError("Leakage check failed to raise!")
    except ValueError:
        pass
    print("EVAL_SELF_TEST_OK", report, counts)


if __name__ == "__main__":
    _self_test()
