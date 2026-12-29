"""
EGASI Spatial, Anatomical & Multimodal Uncertainty Engines (A10, A31 - A35)

Implements:
- A10: Voxel-Wise Uncertainty Heatmap (Blue -> Yellow -> Red -> Grey RGBA/scalar mapping)
- A31: Multi-Scale Uncertainty Analysis (legacy A16)
- A32: Boundary Uncertainty Detection (legacy A17)
- A33: Anatomical Region-Wise Uncertainty (legacy A18; qualitative evidence states when probabilities absent)
- A34: Cross-Modal Uncertainty Fusion (legacy A19; requires explicit measured variances)
- A35: Uncertainty-Aware Segmentation Refinement (legacy A20)
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple


def uncertainty_to_band(value: Optional[float]) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "unknown"
    v = max(0.0, min(1.0, float(value)))
    if v < 0.33:
        return "low"
    if v < 0.67:
        return "intermediate"
    return "high"


def uncertainty_to_rgba(value: Optional[float], alpha: float = 0.85) -> Tuple[int, int, int, int]:
    """
    Standardized EGASI color ramp:
    - None / NaN -> Grey (128, 128, 128)
    - Low [0.0, 0.33) -> Blue (#2563eb) to Cyan (#38bdf8)
    - Intermediate [0.33, 0.67) -> Yellow (#facc15)
    - High [0.67, 1.0] -> Orange-Red to Red (#ef4444)
    """
    a = max(0, min(255, int(round(alpha * 255))))
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return (128, 128, 128, a)
    v = max(0.0, min(1.0, float(value)))
    if v < 0.33:
        t = v / 0.33
        r = int(round(37 + t * (56 - 37)))
        g = int(round(99 + t * (189 - 99)))
        b = int(round(235 + t * (248 - 235)))
        return (r, g, b, a)
    if v < 0.67:
        t = (v - 0.33) / 0.34
        r = int(round(56 + t * (250 - 56)))
        g = int(round(189 + t * (204 - 189)))
        b = int(round(248 + t * (21 - 248)))
        return (r, g, b, a)
    t = (v - 0.67) / 0.33
    r = int(round(250 + t * (239 - 250)))
    g = int(round(204 + t * (68 - 204)))
    b = int(round(21 + t * (68 - 21)))
    return (r, g, b, a)


# ------------------------------------------------------------------------------
# A10: Voxel-Wise Uncertainty Heatmap
# ------------------------------------------------------------------------------
class VoxelUncertaintyHeatmapEngine:
    """A10: Normalizes 2D slice or 3D volume uncertainty fields into Blue/Yellow/Red/Grey heatmaps."""

    algorithm_id = "A10"

    def build_heatmap(
        self,
        values: Optional[Sequence[Optional[float]]],
        width: int,
        height: int,
        mode: str = "voxel_slice",
    ) -> Dict[str, Any]:
        if not values or width <= 0 or height <= 0 or len(values) != width * height:
            return {
                "algorithmId": "A10",
                "name": "Voxel-Wise Uncertainty Heatmap",
                "availability": "operational",
                "executionStatus": "unavailable",
                "heatmapGrid": {
                    "width": 0,
                    "height": 0,
                    "values": [],
                    "mode": "unavailable",
                    "meanUncertainty": None,
                    "maxUncertainty": None,
                    "unknownFraction": 1.0,
                },
                "reason": "Valid 2D/3D spatial uncertainty grid required.",
            }

        clamped: List[Optional[float]] = []
        known_vals: List[float] = []
        band_counts = {"low": 0, "intermediate": 0, "high": 0, "unknown": 0}
        for raw in values:
            if raw is None or (isinstance(raw, float) and math.isnan(raw)):
                clamped.append(None)
                band_counts["unknown"] += 1
            else:
                v = round(max(0.0, min(1.0, float(raw))), 4)
                clamped.append(v)
                known_vals.append(v)
                band_counts[uncertainty_to_band(v)] += 1

        total = len(clamped)
        unknown_frac = band_counts["unknown"] / max(1, total)
        mean_u = round(sum(known_vals) / len(known_vals), 6) if known_vals else None
        max_u = round(max(known_vals), 6) if known_vals else None

        return {
            "algorithmId": "A10",
            "name": "Voxel-Wise Uncertainty Heatmap",
            "availability": "operational",
            "executionStatus": "completed",
            "heatmapGrid": {
                "width": width,
                "height": height,
                "values": clamped,
                "mode": mode if known_vals else "unavailable",
                "meanUncertainty": mean_u,
                "maxUncertainty": max_u,
                "unknownFraction": round(unknown_frac, 4),
            },
            "bandCounts": band_counts,
        }


# ------------------------------------------------------------------------------
# A31: Multi-Scale Uncertainty Analysis (legacy A16)
# ------------------------------------------------------------------------------
class MultiScaleUncertaintyEngine:
    """
    A31: Evaluates spatial uncertainty across 1x, 2x, and 4x pyramid scales using box pooling
    and measures local vs. coarse-scale discrepancy.
    """

    algorithm_id = "A31"

    @staticmethod
    def _downsample_grid(grid: Sequence[Optional[float]], w: int, h: int, factor: int) -> Tuple[List[Optional[float]], int, int]:
        nw = max(1, w // factor)
        nh = max(1, h // factor)
        out: List[Optional[float]] = []
        for ny in range(nh):
            for nx in range(nw):
                vals: List[float] = []
                for dy in range(factor):
                    for dx in range(factor):
                        sy = min(h - 1, ny * factor + dy)
                        sx = min(w - 1, nx * factor + dx)
                        v = grid[sy * w + sx]
                        if v is not None:
                            vals.append(float(v))
                out.append(sum(vals) / len(vals) if vals else None)
        return out, nw, nh

    def analyze(
        self,
        grid: Optional[Sequence[Optional[float]]],
        width: int,
        height: int,
    ) -> Dict[str, Any]:
        if not grid or width < 4 or height < 4 or len(grid) != width * height:
            return {
                "algorithmId": "A31",
                "name": "Multi-Scale Uncertainty Analysis",
                "availability": "partially_operational",
                "executionStatus": "unavailable",
                "scales": {},
                "scaleDiscrepancy": None,
                "reason": "Model-derived spatial probability/uncertainty grid >= 4x4 required; raw image luminance is not accepted.",
            }

        s1 = [v for v in grid if v is not None]
        g2, w2, h2 = self._downsample_grid(grid, width, height, 2)
        g4, w4, h4 = self._downsample_grid(grid, width, height, 4)

        s2 = [v for v in g2 if v is not None]
        s4 = [v for v in g4 if v is not None]
        if not s1:
            return {
                "algorithmId": "A31",
                "name": "Multi-Scale Uncertainty Analysis",
                "availability": "partially_operational",
                "executionStatus": "unavailable",
                "scales": {},
                "scaleDiscrepancy": None,
                "reason": "Grid contains only unknown/unavailable entries.",
            }

        diffs: List[float] = []
        for y in range(height):
            for x in range(width):
                v1 = grid[y * width + x]
                cx = min(w4 - 1, x // 4)
                cy = min(h4 - 1, y // 4)
                v4 = g4[cy * w4 + cx]
                if v1 is not None and v4 is not None:
                    diffs.append(abs(v1 - v4))

        disc = sum(diffs) / len(diffs) if diffs else 0.0
        multiscale_grid: List[Optional[float]] = []
        for y in range(height):
            for x in range(width):
                v1 = grid[y * width + x]
                v2 = g2[min(h2 - 1, y // 2) * w2 + min(w2 - 1, x // 2)]
                v4 = g4[min(h4 - 1, y // 4) * w4 + min(w4 - 1, x // 4)]
                if v1 is None:
                    multiscale_grid.append(None)
                else:
                    parts = [p for p in (v1, v2, v4) if p is not None]
                    weights = [0.5, 0.3, 0.2][: len(parts)]
                    w_sum = sum(weights)
                    multiscale_grid.append(round(sum(p * wt for p, wt in zip(parts, weights)) / w_sum, 4))

        return {
            "algorithmId": "A31",
            "name": "Multi-Scale Uncertainty Analysis",
            "availability": "partially_operational",
            "executionStatus": "completed",
            "scales": {
                "scale_1x_fine": {"dims": [width, height], "mean": round(sum(s1) / len(s1), 6)},
                "scale_2x_mid": {"dims": [w2, h2], "mean": round(sum(s2) / len(s2), 6) if s2 else None},
                "scale_4x_coarse": {"dims": [w4, h4], "mean": round(sum(s4) / len(s4), 6) if s4 else None},
            },
            "scaleDiscrepancy": round(disc, 6),
            "multiscaleGrid": multiscale_grid,
        }


# ------------------------------------------------------------------------------
# A32: Boundary Uncertainty Detection (legacy A17)
# ------------------------------------------------------------------------------
class BoundaryUncertaintyEngine:
    """
    A32: Detects contour/boundary transition ambiguity on a genuine segmentation
    probability grid using central-difference gradients |grad p| weighted by
    contour proximity 1 - |2p - 1|.
    """

    algorithm_id = "A32"

    def detect(
        self,
        prob_grid: Optional[Sequence[Optional[float]]],
        width: int,
        height: int,
    ) -> Dict[str, Any]:
        if not prob_grid or width < 3 or height < 3 or len(prob_grid) != width * height:
            return {
                "algorithmId": "A32",
                "name": "Boundary Uncertainty Detection",
                "availability": "partially_operational",
                "executionStatus": "unavailable",
                "boundaryGrid": [],
                "meanBoundaryUncertainty": None,
                "boundaryFraction": None,
                "reason": "Genuine 2D/3D segmentation probability grid (>= 3x3) required; raw image intensity is not probability.",
            }

        boundary_grid: List[Optional[float]] = [None] * (width * height)
        valid_vals: List[float] = []
        high_boundary_count = 0

        for y in range(height):
            ym = max(0, y - 1)
            yp = min(height - 1, y + 1)
            for x in range(width):
                xm = max(0, x - 1)
                xp = min(width - 1, x + 1)
                c = prob_grid[y * width + x]
                l_v = prob_grid[y * width + xm]
                r_v = prob_grid[y * width + xp]
                u_v = prob_grid[ym * width + x]
                d_v = prob_grid[yp * width + x]
                if None in (c, l_v, r_v, u_v, d_v):
                    continue
                gx = 0.5 * (float(r_v) - float(l_v))
                gy = 0.5 * (float(d_v) - float(u_v))
                grad_mag = min(1.0, math.sqrt(gx * gx + gy * gy) * 2.2)
                contour_prox = 1.0 - abs(2.0 * max(0.0, min(1.0, float(c))) - 1.0)
                score = round(min(1.0, 0.65 * grad_mag + 0.35 * contour_prox * (0.35 + grad_mag)), 4)
                boundary_grid[y * width + x] = score
                valid_vals.append(score)
                if score >= 0.45:
                    high_boundary_count += 1

        if not valid_vals:
            return {
                "algorithmId": "A32",
                "name": "Boundary Uncertainty Detection",
                "availability": "partially_operational",
                "executionStatus": "unavailable",
                "boundaryGrid": [],
                "meanBoundaryUncertainty": None,
            }

        return {
            "algorithmId": "A32",
            "name": "Boundary Uncertainty Detection",
            "availability": "partially_operational",
            "executionStatus": "completed",
            "boundaryGrid": boundary_grid,
            "meanBoundaryUncertainty": round(sum(valid_vals) / len(valid_vals), 6),
            "maxBoundaryUncertainty": round(max(valid_vals), 6),
            "boundaryFraction": round(high_boundary_count / len(valid_vals), 4),
        }


# ------------------------------------------------------------------------------
# A33: Anatomical Region-Wise Uncertainty (legacy A18)
# ------------------------------------------------------------------------------
class AnatomicalRegionUncertaintyEngine:
    """
    A33: Reports qualitative evidence states for report/uncalibrated inputs
    (Documented, Suspected, Negated, Conflicting, Approximate location, Unknown, Unsupported).
    Only emits numeric uncertainty scores when genuine probability-derived uncertainty is supplied.
    """

    algorithm_id = "A33"

    def aggregate(
        self,
        findings: Sequence[Dict[str, Any]],
        modality: str = "Other Medical",
        has_volumetric_3d: bool = False,
        calibration_status: str = "unknown",
        probability_uncertainty_available: bool = False,
        mean_probability_uncertainty: Optional[float] = None,
        has_conflicts: bool = False,
    ) -> Dict[str, Any]:
        if not findings:
            return {
                "algorithmId": "A33",
                "name": "Anatomical Region-Wise Uncertainty",
                "availability": "operational",
                "executionStatus": "completed",
                "regions": [],
                "meanRegionUncertainty": None,
                "reason": "No target anatomical abnormalities documented in active case.",
            }

        regions: List[Dict[str, Any]] = []
        for idx, f in enumerate(findings):
            region_name = str(f.get("locationDescription") or f.get("regionHint") or "Unspecified region")
            loc_known = f.get("locationKnown", True) is not False
            assertion = str(f.get("assertionStatus") or f.get("assertion_status") or "").lower()
            ev_status = str(f.get("evidenceStatus") or "").upper()
            is_uncertain_lang = bool(f.get("isUncertain", False))
            drivers: List[str] = []

            # Qualitative evidence state (never fabricates numeric probability from text/modality)
            if has_conflicts:
                qual_state = "Conflicting"
                drivers.append("cross_source_conflict")
            elif assertion == "negated":
                qual_state = "Negated"
                drivers.append("negated_in_source")
            elif ev_status == "UNSUPPORTED" or assertion == "unsupported":
                qual_state = "Unsupported"
                drivers.append("unsupported_by_source_evidence")
            elif is_uncertain_lang or assertion == "suspected":
                qual_state = "Suspected"
                drivers.append("hedged_or_suspected_wording")
            elif not loc_known:
                qual_state = "Unknown"
                drivers.append("location_unspecified")
            elif ev_status == "CONFIRMED IN SOURCE" and has_volumetric_3d:
                qual_state = "Documented"
            elif ev_status == "CONFIRMED IN SOURCE":
                qual_state = "Approximate location"
                drivers.append("illustrative_reference_only_no_3d_segmentation")
            else:
                qual_state = "Unknown"

            if not has_volumetric_3d:
                drivers.append("no_calibrated_3d_volume")
            if calibration_status != "calibrated":
                drivers.append("uncalibrated_no_ground_truth")

            # Strict audit rule: numerical uncertainty is None unless genuine probability data was computed
            u_score: Optional[float] = None
            if probability_uncertainty_available and mean_probability_uncertainty is not None:
                u_score = round(max(0.0, min(1.0, float(mean_probability_uncertainty))), 4)
            else:
                drivers.append("numerical_uncertainty_unavailable_no_probability_tensor")

            regions.append({
                "findingId": f.get("id", f"finding-{idx+1}"),
                "findingName": f.get("name", "Finding"),
                "region": region_name,
                "qualitativeState": qual_state,
                "uncertaintyScore": u_score,
                "band": uncertainty_to_band(u_score),
                "drivers": drivers,
            })

        known_scores = [r["uncertaintyScore"] for r in regions if r["uncertaintyScore"] is not None]
        return {
            "algorithmId": "A33",
            "name": "Anatomical Region-Wise Uncertainty",
            "availability": "operational",
            "executionStatus": "completed",
            "mode": "probability_backed" if known_scores else "qualitative_evidence_only",
            "regions": regions,
            "meanRegionUncertainty": round(sum(known_scores) / len(known_scores), 4) if known_scores else None,
        }


# ------------------------------------------------------------------------------
# A34: Cross-Modal Uncertainty Fusion (legacy A19)
# ------------------------------------------------------------------------------
class CrossModalUncertaintyFusionEngine:
    """
    A34: Combines explicit per-source probability estimates and measured variances via
    inverse-variance weighting. Never accepts invented modality-based variances.
    """

    algorithm_id = "A34"

    def fuse(
        self,
        source_estimates: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        valid_items = [
            item for item in (source_estimates or [])
            if isinstance(item.get("mean"), (int, float)) and isinstance(item.get("variance"), (int, float)) and float(item["variance"]) > 0
        ]
        if not valid_items:
            return {
                "algorithmId": "A34",
                "name": "Cross-Modal Uncertainty Fusion",
                "availability": "partially_operational",
                "executionStatus": "unavailable",
                "fusedMean": None,
                "fusedUncertainty": None,
                "reason": "Explicit per-modality mean and positive measured variance required; arbitrary modality variances are never substituted.",
            }

        weights: List[float] = []
        means: List[float] = []
        modalities: List[str] = []
        for item in valid_items:
            mu = max(0.0, min(1.0, float(item["mean"])))
            var = max(1e-6, float(item["variance"]))
            weights.append(1.0 / var)
            means.append(mu)
            modalities.append(str(item.get("modality", "Unknown")))

        w_sum = sum(weights)
        fused_mu = sum(w * m for w, m in zip(weights, means)) / w_sum
        base_var = 1.0 / w_sum
        disagreement = sum(w * ((m - fused_mu) ** 2) for w, m in zip(weights, means)) / w_sum
        total_var = base_var + disagreement
        fused_u = min(1.0, math.sqrt(total_var) * 1.6)

        return {
            "algorithmId": "A34",
            "name": "Cross-Modal Uncertainty Fusion",
            "availability": "partially_operational",
            "executionStatus": "completed",
            "modalitiesCount": len(valid_items),
            "modalities": modalities,
            "fusedMean": round(fused_mu, 6),
            "inverseVarianceFusedVar": round(base_var, 6),
            "crossModalDisagreementVar": round(disagreement, 6),
            "fusedUncertainty": round(fused_u, 6),
            "band": uncertainty_to_band(fused_u),
        }


# ------------------------------------------------------------------------------
# A35: Uncertainty-Aware Segmentation Refinement (legacy A20)
# ------------------------------------------------------------------------------
class UncertaintySegmentationRefinementEngine:
    """
    A35: Confidence-filters soft probability masks using an uncertainty threshold tau_u.
    Retains only voxels where p >= p_thresh AND u <= tau_u; flags high-uncertainty voxels
    instead of fabricating anatomical masks.
    """

    algorithm_id = "A35"

    def refine(
        self,
        probabilities: Optional[Sequence[float]],
        uncertainties: Optional[Sequence[Optional[float]]],
        prob_threshold: float = 0.5,
        uncertainty_threshold: float = 0.55,
    ) -> Dict[str, Any]:
        if (
            not probabilities
            or not uncertainties
            or len(probabilities) != len(uncertainties)
        ):
            return {
                "algorithmId": "A35",
                "name": "Uncertainty-Aware Segmentation Refinement",
                "availability": "partially_operational",
                "executionStatus": "unavailable",
                "refinedMask": [],
                "flaggedUncertainCount": 0,
                "reason": "Paired probability mask and spatial uncertainty array required for refinement.",
            }

        refined: List[int] = []
        raw_positive = 0
        retained_positive = 0
        flagged_uncertain = 0

        for p_raw, u_raw in zip(probabilities, uncertainties):
            p = float(p_raw)
            is_pos = p >= prob_threshold
            if is_pos:
                raw_positive += 1
            if u_raw is None or float(u_raw) > uncertainty_threshold:
                if is_pos:
                    flagged_uncertain += 1
                refined.append(0)
            else:
                if is_pos:
                    retained_positive += 1
                    refined.append(1)
                else:
                    refined.append(0)

        retention_rate = (retained_positive / raw_positive) if raw_positive > 0 else 1.0
        return {
            "algorithmId": "A35",
            "name": "Uncertainty-Aware Segmentation Refinement",
            "availability": "partially_operational",
            "executionStatus": "completed",
            "rawPositiveCount": raw_positive,
            "retainedPositiveCount": retained_positive,
            "flaggedUncertainCount": flagged_uncertain,
            "retentionRate": round(retention_rate, 4),
            "refinedMask": refined,
        }
