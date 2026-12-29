"""
EGASI Uncertainty Mapping (A06 - A10) & Additional Uncertainty/Validation Techniques (A26 - A40).
Registry Version: 2.0.0

Strictly avoids treating normalized pixel brightness as medical AI probability,
avoids synthesizing Dirichlet counts or modality variances, and returns qualitative
evidence states when genuine probability tensors are absent.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence

from .probabilistic import (
    AleatoricUncertaintyEngine,
    BayesianUncertaintyEngine,
    DeepEnsemblesEngine,
    EpistemicUncertaintyEngine,
    MonteCarloDropoutEngine,
    PredictiveVarianceEngine,
    ShannonEntropyEngine,
    TestTimeAugmentationEngine,
    UncertaintyCalibrationEngine,
)
from .spatial_multimodal import (
    AnatomicalRegionUncertaintyEngine,
    BoundaryUncertaintyEngine,
    CrossModalUncertaintyFusionEngine,
    MultiScaleUncertaintyEngine,
    UncertaintySegmentationRefinementEngine,
    VoxelUncertaintyHeatmapEngine,
    uncertainty_to_band,
    uncertainty_to_rgba,
)
from .validation_xai import (
    ActiveLearningEngine,
    ConformalPredictionEngine,
    OutOfDistributionDetectionEngine,
    UncertaintyAwareEvidenceFusionEngine,
    UncertaintyDrivenXAIEngine,
)


def run_uncertainty_pipeline(
    case_id: str,
    selected_algorithm: str = "A10",
    modality: str = "Other Medical",
    organ_key: str = "unknown",
    source_type: str = "upload",
    findings: Optional[Sequence[Dict[str, Any]]] = None,
    probability_passes: Optional[Sequence[Sequence[Sequence[float] | float]]] = None,
    ensemble_members: Optional[Sequence[Sequence[Sequence[float] | float]]] = None,
    tta_predictions: Optional[Sequence[Sequence[Sequence[float] | float]]] = None,
    spatial_prob_grid: Optional[Sequence[Optional[float]]] = None,
    grid_width: int = 0,
    grid_height: int = 0,
    calibration_probs: Optional[Sequence[float]] = None,
    calibration_labels: Optional[Sequence[int]] = None,
    calibration_scores: Optional[Sequence[float]] = None,
    explicit_evidence_counts: Optional[Sequence[Sequence[float]]] = None,
    explicit_cross_modal_estimates: Optional[Sequence[Dict[str, Any]]] = None,
    explicit_class_probs: Optional[Dict[str, float]] = None,
    image_stats: Optional[Dict[str, float]] = None,
    reference_mean: Optional[Dict[str, float]] = None,
    reference_std: Optional[Dict[str, float]] = None,
    has_volumetric_3d: bool = False,
    conflicts: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Sequentially executes A06-A10 and A26-A40 in CPU-safe mode for a 4 GB RAM environment.
    Never fabricates probability distributions, Dirichlet counts, modality variances, or
    diagnostic conclusions.
    """
    findings = list(findings or [])
    alg_results: Dict[str, Dict[str, Any]] = {}

    def _timed(alg_id: str, name: str, engine_name: str, fn) -> Dict[str, Any]:
        t0 = time.monotonic()
        res = fn()
        res.setdefault("algorithmId", alg_id)
        res.setdefault("name", name)
        res["engine"] = engine_name
        res["durationMs"] = round((time.monotonic() - t0) * 1000.0, 3)
        res.setdefault("limitations", [])
        alg_results[alg_id] = res
        return res

    # Engine 2: A06 - A10
    mc_engine = MonteCarloDropoutEngine()
    a06 = _timed(
        "A06", "Monte Carlo Dropout", "3D Uncertainty Mapping",
        lambda: mc_engine.estimate_from_passes(probability_passes),
    )

    ens_engine = DeepEnsemblesEngine()
    a07 = _timed(
        "A07", "Deep Ensembles", "3D Uncertainty Mapping",
        lambda: ens_engine.estimate_from_ensemble(ensemble_members),
    )

    ent_engine = ShannonEntropyEngine()
    prob_samples_for_ent = None
    if spatial_prob_grid:
        prob_samples_for_ent = [float(p) for p in spatial_prob_grid if p is not None]
    elif probability_passes and len(probability_passes) >= 1:
        prob_samples_for_ent = probability_passes[0]
    a08 = _timed(
        "A08", "Shannon Entropy", "3D Uncertainty Mapping",
        lambda: ent_engine.compute(prob_samples_for_ent),
    )

    tta_engine = TestTimeAugmentationEngine()
    a09 = _timed(
        "A09", "Test-Time Augmentation", "3D Uncertainty Mapping",
        lambda: tta_engine.estimate_from_augmentations(tta_predictions),
    )

    # Additional Uncertainty Techniques: A26 - A30
    bayes_engine = BayesianUncertaintyEngine()
    _timed(
        "A26", "Bayesian Uncertainty Estimation", "Additional Uncertainty & Validation Techniques",
        lambda: bayes_engine.estimate_dirichlet_posterior(explicit_evidence_counts or []),
    )

    al_engine = AleatoricUncertaintyEngine()
    a27 = _timed(
        "A27", "Aleatoric Uncertainty Estimation", "Additional Uncertainty & Validation Techniques",
        lambda: al_engine.estimate(passes=probability_passes, single_distributions=prob_samples_for_ent),
    )

    ep_engine = EpistemicUncertaintyEngine()
    a28 = _timed(
        "A28", "Epistemic Uncertainty Estimation", "Additional Uncertainty & Validation Techniques",
        lambda: ep_engine.estimate(passes=probability_passes or ensemble_members),
    )

    pv_engine = PredictiveVarianceEngine()
    _timed(
        "A29", "Predictive Variance Mapping", "Additional Uncertainty & Validation Techniques",
        lambda: pv_engine.map_variance(passes=probability_passes or ensemble_members),
    )

    cal_engine = UncertaintyCalibrationEngine()
    a30 = _timed(
        "A30", "Uncertainty Calibration Analysis", "Additional Uncertainty & Validation Techniques",
        lambda: cal_engine.analyze(calibration_probs, calibration_labels),
    )
    cal_status = str(a30.get("calibrationStatus", "unknown"))

    # A32: Boundary Uncertainty Detection (requires genuine probability grid)
    bnd_engine = BoundaryUncertaintyEngine()
    a32 = _timed(
        "A32", "Boundary Uncertainty Detection", "Additional Uncertainty & Validation Techniques",
        lambda: bnd_engine.detect(spatial_prob_grid, grid_width, grid_height),
    )

    base_u_grid: Optional[List[Optional[float]]] = None
    heatmap_mode = "unavailable"
    if selected_algorithm in ("A32", "A17") and a32.get("executionStatus") == "completed":
        base_u_grid = a32["boundaryGrid"]
        heatmap_mode = "boundary_band"
    elif spatial_prob_grid and grid_width > 0 and grid_height > 0:
        from .probabilistic import _expand_binary_if_scalar, _shannon_entropy

        base_u_grid = [
            None if p is None else round(_shannon_entropy(_expand_binary_if_scalar(float(p)), normalized=True), 4)
            for p in spatial_prob_grid
        ]
        heatmap_mode = "voxel_slice" if has_volumetric_3d else "surface_projection"

    # A31: Multi-Scale Uncertainty Analysis
    ms_engine = MultiScaleUncertaintyEngine()
    a31 = _timed(
        "A31", "Multi-Scale Uncertainty Analysis", "Additional Uncertainty & Validation Techniques",
        lambda: ms_engine.analyze(base_u_grid, grid_width, grid_height),
    )
    if selected_algorithm in ("A31", "A16") and a31.get("executionStatus") == "completed":
        base_u_grid = a31["multiscaleGrid"]
        heatmap_mode = "multiscale"

    # A10: Voxel-Wise Uncertainty Heatmap (Engine 2)
    hm_engine = VoxelUncertaintyHeatmapEngine()
    a10 = _timed(
        "A10", "Voxel-Wise Uncertainty Heatmap", "3D Uncertainty Mapping",
        lambda: hm_engine.build_heatmap(base_u_grid, grid_width, grid_height, mode=heatmap_mode),
    )

    has_prob_u = bool(a08.get("meanEntropy") is not None or a06.get("meanUncertainty") is not None or a07.get("meanUncertainty") is not None)
    mean_prob_u = a08.get("meanEntropy") if a08.get("meanEntropy") is not None else (a06.get("meanUncertainty") or a07.get("meanUncertainty"))

    # A33: Anatomical Region-Wise Uncertainty (qualitative states when probability data missing)
    reg_engine = AnatomicalRegionUncertaintyEngine()
    a33 = _timed(
        "A33", "Anatomical Region-Wise Uncertainty", "Additional Uncertainty & Validation Techniques",
        lambda: reg_engine.aggregate(
            findings,
            modality=modality,
            has_volumetric_3d=has_volumetric_3d,
            calibration_status=cal_status,
            probability_uncertainty_available=has_prob_u,
            mean_probability_uncertainty=mean_prob_u,
            has_conflicts=bool(conflicts),
        ),
    )

    # A34: Cross-Modal Uncertainty Fusion (requires explicit measured variances; never guesses by modality)
    cm_engine = CrossModalUncertaintyFusionEngine()
    _timed(
        "A34", "Cross-Modal Uncertainty Fusion", "Additional Uncertainty & Validation Techniques",
        lambda: cm_engine.fuse(explicit_cross_modal_estimates),
    )

    # A35: Uncertainty-Aware Segmentation Refinement
    ref_engine = UncertaintySegmentationRefinementEngine()
    clean_probs = [0.0 if p is None else float(p) for p in spatial_prob_grid] if spatial_prob_grid else None
    _timed(
        "A35", "Uncertainty-Aware Segmentation Refinement", "Additional Uncertainty & Validation Techniques",
        lambda: ref_engine.refine(clean_probs, base_u_grid),
    )

    # A37: Out-of-Distribution Detection (no hardcoded medical baselines)
    ood_engine = OutOfDistributionDetectionEngine()
    a37 = _timed(
        "A37", "Out-of-Distribution Detection", "Additional Uncertainty & Validation Techniques",
        lambda: ood_engine.detect(
            modality=modality,
            organ_key=organ_key,
            source_type=source_type,
            image_stats=image_stats,
            calibration_valid=has_volumetric_3d,
            reference_mean=reference_mean,
            reference_std=reference_std,
        ),
    )

    # A38: Conformal Prediction (requires explicit class probs & held-out calibration scores)
    cp_engine = ConformalPredictionEngine()
    a38 = _timed(
        "A38", "Conformal Prediction", "Additional Uncertainty & Validation Techniques",
        lambda: cp_engine.predict_set(explicit_class_probs, calibration_scores),
    )

    # Build finding-level details
    finding_details: List[Dict[str, Any]] = []
    reg_by_id = {r["findingId"]: r for r in a33.get("regions", [])}
    for idx, f in enumerate(findings):
        fid = str(f.get("id", f"finding-{idx+1}"))
        reg = reg_by_id.get(fid, {})
        u_score = reg.get("uncertaintyScore")
        qual_state = reg.get("qualitativeState", "Unknown")
        finding_details.append({
            "findingId": fid,
            "findingName": f.get("name", f"Finding {idx+1}"),
            "region": reg.get("region", f.get("locationDescription", "Unspecified")),
            "normalizedCoords": f.get("normalizedCoords", {"x": 0.0, "y": 0.0, "z": 0.0}),
            "qualitativeState": qual_state,
            "uncertaintyScore": u_score,
            "band": reg.get("band", uncertainty_to_band(u_score)),
            "aleatoricScore": a27.get("meanAleatoric"),
            "epistemicScore": a28.get("meanEpistemic"),
            "entropyScore": a08.get("meanEntropy"),
            "boundaryScore": a32.get("meanBoundaryUncertainty"),
            "calibrationStatus": cal_status,
            "evidenceWeight": None,
            "drivers": reg.get("drivers", []),
            "explanation": (
                f"Region uncertainty {u_score:.2f} ({reg.get('band', 'unknown')}) from genuine probability outputs."
                if isinstance(u_score, (int, float))
                else f"Qualitative state: {qual_state}. Numerical uncertainty unavailable (missing probability tensor)."
            ),
        })

    # A39: Uncertainty-Aware Evidence Fusion
    ev_engine = UncertaintyAwareEvidenceFusionEngine()
    a39 = _timed(
        "A39", "Uncertainty-Aware Evidence Fusion", "Additional Uncertainty & Validation Techniques",
        lambda: ev_engine.evaluate(finding_details, conflicts=conflicts),
    )
    weight_map = {w["findingId"]: w["evidenceWeight"] for w in a39.get("weightedFindings", [])}
    for fd in finding_details:
        if fd["findingId"] in weight_map:
            fd["evidenceWeight"] = weight_map[fd["findingId"]]

    # A36: Active Learning Queue
    al_queue_engine = ActiveLearningEngine()
    a36 = _timed(
        "A36", "Uncertainty-Guided Active Learning", "Additional Uncertainty & Validation Techniques",
        lambda: al_queue_engine.rank_candidates([
            {
                "id": fd["findingId"],
                "label": f"{fd['findingName']} ({fd['region']})",
                "uncertaintyScore": fd["uncertaintyScore"],
                "hasConflict": bool(conflicts),
                "missingSpatialMeta": not has_volumetric_3d,
            }
            for fd in finding_details
        ]),
    )

    overall_u: Optional[float] = None
    if a33.get("meanRegionUncertainty") is not None:
        overall_u = float(a33["meanRegionUncertainty"])
    elif a10["heatmapGrid"]["meanUncertainty"] is not None:
        overall_u = float(a10["heatmapGrid"]["meanUncertainty"])

    # A40: Uncertainty-Driven Explainable AI
    xai_engine = UncertaintyDrivenXAIEngine()
    a40 = _timed(
        "A40", "Uncertainty-Driven Explainable AI", "Additional Uncertainty & Validation Techniques",
        lambda: xai_engine.explain(
            overall_uncertainty=overall_u,
            finding_uncertainties=finding_details,
            ood_result=a37,
            calibration_status=cal_status,
            cnn_weights_present=bool(probability_passes or ensemble_members),
        ),
    )

    return {
        "success": True,
        "registryVersion": "2.0.0",
        "caseId": case_id,
        "selectedAlgorithm": selected_algorithm,
        "overallUncertaintyScore": overall_u,
        "overallBand": uncertainty_to_band(overall_u),
        "calibrationStatus": cal_status,
        "oodDetected": bool(a37.get("oodDetected")),
        "oodScore": a37.get("oodScore"),
        "algorithms": alg_results,
        "findingUncertainties": finding_details,
        "heatmapGrid": a10["heatmapGrid"],
        "activeLearningQueue": a36.get("queue", []),
        "conformalSet": {
            "alpha": a38.get("alpha", 0.1),
            "qHat": a38.get("qHat"),
            "coverageStatus": a38.get("coverageStatus", "uncalibrated_unknown"),
            "predictionSet": a38.get("predictionSet", []),
        },
        "xaiSummary": {
            "headline": a40.get("headline", ""),
            "nonSeverityNotice": a40.get("nonSeverityNotice", ""),
            "primaryDrivers": a40.get("primaryDrivers", []),
            "clinicalReviewAction": a40.get("clinicalReviewAction", ""),
        },
    }


__all__ = [
    "MonteCarloDropoutEngine",
    "DeepEnsemblesEngine",
    "ShannonEntropyEngine",
    "TestTimeAugmentationEngine",
    "BayesianUncertaintyEngine",
    "AleatoricUncertaintyEngine",
    "EpistemicUncertaintyEngine",
    "PredictiveVarianceEngine",
    "UncertaintyCalibrationEngine",
    "VoxelUncertaintyHeatmapEngine",
    "MultiScaleUncertaintyEngine",
    "BoundaryUncertaintyEngine",
    "AnatomicalRegionUncertaintyEngine",
    "CrossModalUncertaintyFusionEngine",
    "UncertaintySegmentationRefinementEngine",
    "ActiveLearningEngine",
    "OutOfDistributionDetectionEngine",
    "ConformalPredictionEngine",
    "UncertaintyAwareEvidenceFusionEngine",
    "UncertaintyDrivenXAIEngine",
    "uncertainty_to_band",
    "uncertainty_to_rgba",
    "run_uncertainty_pipeline",
]
