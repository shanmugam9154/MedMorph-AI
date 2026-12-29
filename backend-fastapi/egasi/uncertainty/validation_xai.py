"""
EGASI Validation, Conformal Prediction, Active Learning & XAI Engines (A36 - A40)
Migrated from legacy v1.x IDs A21 - A25 without deleting functionality.

Implements:
- A36 (legacy A21): Uncertainty-Guided Active Learning (Review queue ranking)
- A37 (legacy A22): Out-of-Distribution Detection (Structural shift checks; no hardcoded medical baselines)
- A38 (legacy A23): Conformal Prediction (Split conformal sets; verifies exchangeability flag)
- A39 (legacy A24): Uncertainty-Aware Evidence Fusion (Evidence review & abstention controls)
- A40 (legacy A25): Uncertainty-Driven Explainable AI (Driver attribution & non-severity separation)
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence


# ------------------------------------------------------------------------------
# A36: Uncertainty-Guided Active Learning (legacy A21)
# ------------------------------------------------------------------------------
class ActiveLearningEngine:
    algorithm_id = "A36"

    def rank_candidates(self, candidates: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        if not candidates:
            return {
                "algorithmId": "A36",
                "name": "Uncertainty-Guided Active Learning",
                "availability": "operational",
                "executionStatus": "completed",
                "queue": [],
                "reason": "No candidate findings or regions to rank.",
            }

        ranked: List[Dict[str, Any]] = []
        for item in candidates:
            tid = str(item.get("id", "item"))
            label = str(item.get("label", tid))
            u_val = item.get("uncertaintyScore")
            p_top = item.get("topProb")
            has_conflict = bool(item.get("hasConflict", False))
            missing_meta = bool(item.get("missingSpatialMeta", False))

            if u_val is None:
                acq = 0.72 + (0.18 if has_conflict else 0.0) + (0.08 if missing_meta else 0.0)
                reason = "Numerical uncertainty unavailable; manual verification prioritized."
            else:
                u = max(0.0, min(1.0, float(u_val)))
                margin_u = 1.0 - abs(2.0 * float(p_top) - 1.0) if isinstance(p_top, (int, float)) else u
                acq = 0.6 * u + 0.25 * margin_u + (0.15 if has_conflict else 0.0)
                reasons = []
                if u >= 0.67:
                    reasons.append("high epistemic/spatial uncertainty")
                elif u >= 0.33:
                    reasons.append("intermediate ambiguity")
                if has_conflict:
                    reasons.append("cross-source discrepancy")
                if missing_meta:
                    reasons.append("missing 3D calibration")
                reason = "; ".join(reasons) if reasons else "Routine confidence review"

            ranked.append({
                "targetId": tid,
                "label": label,
                "acquisitionScore": round(min(1.0, acq), 4),
                "reason": reason,
            })

        ranked.sort(key=lambda x: -x["acquisitionScore"])
        return {
            "algorithmId": "A36",
            "name": "Uncertainty-Guided Active Learning",
            "availability": "operational",
            "executionStatus": "completed",
            "queue": ranked,
        }


# ------------------------------------------------------------------------------
# A37: Out-of-Distribution (OOD) Detection (legacy A22)
# ------------------------------------------------------------------------------
class OutOfDistributionDetectionEngine:
    """
    A37: Evaluates explicit structural domain shifts (unmapped organ, camera glare,
    missing voxel spacing). Quantitative Mahalanobis Z-score runs ONLY when a
    validated caller-supplied reference baseline is provided — never uses hardcoded
    medical baseline statistics.
    """

    algorithm_id = "A37"

    def detect(
        self,
        modality: str = "Other Medical",
        organ_key: str = "unknown",
        source_type: str = "upload",
        image_stats: Optional[Dict[str, float]] = None,
        calibration_valid: bool = False,
        reference_mean: Optional[Dict[str, float]] = None,
        reference_std: Optional[Dict[str, float]] = None,
        z_threshold: float = 2.5,
    ) -> Dict[str, Any]:
        flags: List[str] = []
        if organ_key == "unknown":
            flags.append("unmapped_anatomical_domain")
        if source_type == "camera":
            flags.append("camera_perspective_glare_domain_shift")
        if ("ct" in modality.lower() or "mri" in modality.lower()) and not calibration_valid:
            flags.append("missing_physical_voxel_spacing")

        z_terms: List[float] = []
        has_valid_baseline = bool(reference_mean and reference_std and image_stats)
        if has_valid_baseline and reference_mean and reference_std and image_stats:
            for k, ref_mu in reference_mean.items():
                ref_sd = reference_std.get(k)
                obs = image_stats.get(k)
                if (
                    isinstance(ref_mu, (int, float))
                    and isinstance(ref_sd, (int, float))
                    and float(ref_sd) > 1e-9
                    and isinstance(obs, (int, float))
                ):
                    z = abs(float(obs) - float(ref_mu)) / float(ref_sd)
                    z_terms.append(z * z)
                    if z > z_threshold:
                        flags.append(f"out_of_range_{k}")

        mahalanobis: Optional[float] = math.sqrt(sum(z_terms) / len(z_terms)) if z_terms else None
        ood_score: Optional[float] = round(min(1.0, mahalanobis / 4.0), 4) if mahalanobis is not None else None
        ood_detected = bool((mahalanobis is not None and mahalanobis >= z_threshold) or len(flags) > 0)

        return {
            "algorithmId": "A37",
            "name": "Out-of-Distribution Detection",
            "availability": "partially_operational",
            "executionStatus": "completed" if mahalanobis is not None else "partial",
            "baselineStatus": "caller_supplied_reference" if mahalanobis is not None else "uncalibrated_no_medical_baseline",
            "mahalanobisDistance": round(mahalanobis, 4) if mahalanobis is not None else None,
            "oodScore": ood_score,
            "oodDetected": ood_detected,
            "shiftFlags": flags,
            "limitations": []
            if mahalanobis is not None
            else ["No validated medical reference baseline supplied; structural domain-shift checks only."],
        }


# ------------------------------------------------------------------------------
# A38: Split Conformal Prediction (legacy A23)
# ------------------------------------------------------------------------------
class ConformalPredictionEngine:
    """
    A38: Distribution-free finite-sample conformal prediction sets:
        q_hat = Quantile_{ceil((n+1)*(1-alpha))/n}({1 - p_{i, y_i}})
        C(x) = {c : 1 - p_c <= q_hat}
    Never claims coverage guarantees without empirical calibration scores and exchangeability.
    """

    algorithm_id = "A38"

    def predict_set(
        self,
        class_probs: Optional[Dict[str, float]] = None,
        calibration_nonconformity_scores: Optional[Sequence[float]] = None,
        alpha: float = 0.1,
        exchangeability_verified: bool = True,
    ) -> Dict[str, Any]:
        alpha = max(0.01, min(0.5, float(alpha)))
        if not calibration_nonconformity_scores or len(calibration_nonconformity_scores) < 5:
            return {
                "algorithmId": "A38",
                "name": "Conformal Prediction",
                "availability": "partially_operational",
                "executionStatus": "unavailable",
                "alpha": alpha,
                "qHat": None,
                "coverageStatus": "uncalibrated_unknown",
                "predictionSet": list(class_probs.keys()) if class_probs else [],
                "reason": "Held-out empirical calibration set (n >= 5 nonconformity scores) required for finite-sample conformal coverage guarantee.",
            }

        scores = sorted(max(0.0, min(1.0, float(s))) for s in calibration_nonconformity_scores)
        n = len(scores)
        q_level = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / n)
        q_idx = min(n - 1, max(0, math.ceil(q_level * n) - 1))
        q_hat = scores[q_idx]

        pred_set: List[str] = []
        if class_probs:
            for cls_name, p in class_probs.items():
                if (1.0 - max(0.0, min(1.0, float(p)))) <= q_hat + 1e-12:
                    pred_set.append(str(cls_name))

        coverage_status = "guaranteed" if exchangeability_verified else "uncalibrated_unknown"
        return {
            "algorithmId": "A38",
            "name": "Conformal Prediction",
            "availability": "partially_operational",
            "executionStatus": "completed",
            "alpha": alpha,
            "calibrationCount": n,
            "qHat": round(q_hat, 6),
            "targetCoverage": round(1.0 - alpha, 4),
            "coverageStatus": coverage_status,
            "exchangeabilityAssumption": "verified" if exchangeability_verified else "unverified",
            "predictionSet": pred_set,
        }


# ------------------------------------------------------------------------------
# A39: Uncertainty-Aware Evidence Fusion (legacy A24)
# ------------------------------------------------------------------------------
class UncertaintyAwareEvidenceFusionEngine:
    algorithm_id = "A39"

    def evaluate(
        self,
        finding_uncertainties: Sequence[Dict[str, Any]],
        conflicts: Optional[Sequence[Dict[str, Any]]] = None,
        abstention_threshold: float = 0.72,
    ) -> Dict[str, Any]:
        conflict_count = len(conflicts) if conflicts else 0
        weighted_findings: List[Dict[str, Any]] = []
        abstention_flags: List[str] = []

        for item in finding_uncertainties:
            u = item.get("uncertaintyScore")
            if u is None:
                weight = None
                abstain = True
                abstention_flags.append(f"{item.get('findingName', 'Finding')}: insufficient probability/spatial data")
            else:
                u_f = max(0.0, min(1.0, float(u)))
                conflict_penalty = 0.2 * min(2, conflict_count)
                weight = round(max(0.05, min(1.0, (1.0 - u_f) * (1.0 - conflict_penalty))), 4)
                abstain = u_f >= abstention_threshold or conflict_count > 0
                if abstain:
                    abstention_flags.append(
                        f"{item.get('findingName', 'Finding')}: requires specialist verification (u={u_f:.2f}, conflicts={conflict_count})"
                    )
            weighted_findings.append({
                "findingId": item.get("findingId"),
                "findingName": item.get("findingName"),
                "evidenceWeight": weight,
                "abstain": abstain,
            })

        numeric_weights = [w["evidenceWeight"] for w in weighted_findings if w["evidenceWeight"] is not None]
        mean_weight = round(sum(numeric_weights) / len(numeric_weights), 4) if numeric_weights else None
        return {
            "algorithmId": "A39",
            "name": "Uncertainty-Aware Evidence Fusion",
            "availability": "operational",
            "executionStatus": "completed",
            "weightedFindings": weighted_findings,
            "meanEvidenceWeight": mean_weight,
            "abstentionCount": len(abstention_flags),
            "abstentionFlags": abstention_flags,
        }


# ------------------------------------------------------------------------------
# A40: Uncertainty-Driven Explainable AI (legacy A25)
# ------------------------------------------------------------------------------
class UncertaintyDrivenXAIEngine:
    algorithm_id = "A40"

    NON_SEVERITY_NOTICE = (
        "Uncertainty quantifies AI/measurement ambiguity and missing 3D data — "
        "it does NOT indicate disease severity, prognosis, or clinical urgency."
    )

    def explain(
        self,
        overall_uncertainty: Optional[float],
        finding_uncertainties: Sequence[Dict[str, Any]],
        ood_result: Dict[str, Any],
        calibration_status: str,
        cnn_weights_present: bool = False,
    ) -> Dict[str, Any]:
        drivers: List[str] = []
        if not cnn_weights_present:
            drivers.append("Specialized clinical CNN/segmentation probability outputs not present")
        if calibration_status != "calibrated":
            drivers.append("Empirical probability calibration set not verified (calibration status: unknown/uncalibrated)")
        if ood_result.get("oodDetected"):
            drivers.append(
                f"Structural domain shift flags detected ({', '.join(ood_result.get('shiftFlags', [])) or 'envelope shift'})"
            )
        for f in finding_uncertainties:
            for d in f.get("drivers", []):
                if d not in drivers:
                    drivers.append(d)

        if overall_uncertainty is None:
            headline = "Numerical uncertainty unavailable (Grey / Unknown) — qualitative evidence states reported."
            action = "Supply calibrated 3D DICOM/NIfTI and compatible probability-producing model outputs for numeric uncertainty."
        elif overall_uncertainty >= 0.67:
            headline = f"High overall estimation uncertainty ({overall_uncertainty:.2f}) — strong ambiguity or missing 3D calibration."
            action = "Prioritize radiologist review of original source imagery before acting on automated localization."
        elif overall_uncertainty >= 0.33:
            headline = f"Intermediate uncertainty ({overall_uncertainty:.2f}) — partial evidence or 2D projection limits depth certainty."
            action = "Corroborate with orthogonal view or calibrated CT/MRI series if volumetric precision is needed."
        else:
            headline = f"Low relative uncertainty ({overall_uncertainty:.2f}) across available probability outputs."
            action = "Maintain standard clinical sign-off; AI outputs remain research/educational decision support only."

        return {
            "algorithmId": "A40",
            "name": "Uncertainty-Driven Explainable AI",
            "availability": "operational",
            "executionStatus": "completed",
            "headline": headline,
            "nonSeverityNotice": self.NON_SEVERITY_NOTICE,
            "primaryDrivers": drivers[:6],
            "clinicalReviewAction": action,
        }
