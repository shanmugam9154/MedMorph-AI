"""
A02 - Mattes Mutual Information Volumetric Registration
Evaluates statistical mutual information and computes rigid/affine spatial alignment
between compatible 3D medical volumes via SimpleITK.

Audit Correction:
- Never returns success=True with an identity transform or synthetic histogram
  when SimpleITK is unavailable or real volume files are missing.
- Synthetic discrete histogram evaluation is isolated strictly to
  `compute_discrete_mutual_information()` for deterministic unit testing.
"""

from __future__ import annotations

import math
import os
import time
from typing import Any, Dict, List, Optional

try:
    import SimpleITK as sitk
    HAS_SITK = True
except ImportError:
    sitk = None
    HAS_SITK = False


def check_mattes_registration_availability() -> Dict[str, Any]:
    return {
        "algorithm_id": "A02",
        "name": "Mattes Mutual Information",
        "has_simpleitk": HAS_SITK,
        "supported_modalities": ["CT to CT", "MRI to MRI", "CT to MRI"],
        "disallowed_pairs": [
            "2D X-ray to 3D CT",
            "2D X-ray to 3D MRI",
            "Mismatched anatomical regions",
            "Mismatched case IDs",
        ],
        "status": "available" if HAS_SITK else "unavailable_missing_dependency",
        "execution_environment": "Python Backend (SimpleITK Required)",
    }


def compute_discrete_mutual_information(hist_2d: List[List[float]]) -> float:
    """Computes Shannon mutual information from a supplied 2D joint histogram (unit-test helper)."""
    if not hist_2d or not hist_2d[0]:
        return 0.0
    total = sum(sum(row) for row in hist_2d)
    if total <= 0.0:
        return 0.0
    p_xy = [[cell / total for cell in row] for row in hist_2d]
    p_x = [sum(row) for row in p_xy]
    p_y = [sum(p_xy[r][c] for r in range(len(p_xy))) for c in range(len(p_xy[0]))]

    mi = 0.0
    for r in range(len(p_xy)):
        for c in range(len(p_xy[0])):
            if p_xy[r][c] > 1e-12:
                denom = p_x[r] * p_y[c]
                if denom > 1e-12:
                    mi += p_xy[r][c] * math.log(p_xy[r][c] / denom, 2)
    return max(0.0, mi)


class MattesRegistrationEngine:
    """
    Executes rigid or affine 3D registration using SimpleITK Mattes Mutual Information.
    Preserves patient physical coordinates (LPS mm) and direction cosines.
    Fails honestly (success=False) whenever SimpleITK or real compatible volumes are absent.
    """

    def __init__(self, numberOfHistogramBins: int = 50, samplingPercentage: float = 0.20):
        self.numberOfHistogramBins = numberOfHistogramBins
        self.samplingPercentage = samplingPercentage

    def register_volumes(
        self,
        fixed_modality: str,
        moving_modality: str,
        fixed_region: str = "",
        moving_region: str = "",
        fixed_volume_path: Optional[str] = None,
        moving_volume_path: Optional[str] = None,
        fixed_case_id: Optional[str] = None,
        moving_case_id: Optional[str] = None,
        transform_type: str = "rigid",
        is_segmentation_mask: bool = False,
        number_of_iterations: int = 100,
    ) -> Dict[str, Any]:
        start_time = time.monotonic()
        warnings: List[str] = []

        # 1. Validate modality compatibility
        fix_mod = (fixed_modality or "").strip().lower()
        mov_mod = (moving_modality or "").strip().lower()
        if "x-ray" in fix_mod or "x-ray" in mov_mod or "xray" in fix_mod or "xray" in mov_mod:
            return {
                "algorithm_id": "A02",
                "status": "incompatible_modality_pair",
                "code": "MODALITY_MISMATCH_2D_3D",
                "success": False,
                "error": "Mattes Mutual Information volumetric registration cannot register a 2D planar projection (X-ray) with a 3D volume.",
                "dependent_comparisons_enabled": False,
                "duration_ms": round((time.monotonic() - start_time) * 1000, 2),
            }

        # 2. Validate case relationship when supplied
        if fixed_case_id and moving_case_id and fixed_case_id != moving_case_id:
            return {
                "algorithm_id": "A02",
                "status": "case_mismatch",
                "code": "CASE_ID_MISMATCH",
                "success": False,
                "error": f"Cannot register volumes from different cases ({fixed_case_id} vs {moving_case_id}).",
                "dependent_comparisons_enabled": False,
                "duration_ms": round((time.monotonic() - start_time) * 1000, 2),
            }

        # 3. Validate anatomical region compatibility
        fix_reg = (fixed_region or "").lower().strip()
        mov_reg = (moving_region or "").lower().strip()
        if fix_reg and mov_reg and fix_reg != mov_reg:
            warnings.append(
                f"Anatomical region mismatch: fixed={fix_reg}, moving={mov_reg}. Registration may not be clinically meaningful."
            )

        # 4. Require SimpleITK dependency
        if not HAS_SITK:
            return {
                "algorithm_id": "A02",
                "status": "unavailable_missing_dependency",
                "code": "SIMPLEITK_NOT_INSTALLED",
                "success": False,
                "error": "SimpleITK is not installed. Real volumetric registration cannot execute; dependent physical comparisons are disabled.",
                "dependent_comparisons_enabled": False,
                "warnings": warnings,
                "duration_ms": round((time.monotonic() - start_time) * 1000, 2),
            }

        # 5. Require existing fixed and moving volume files
        if not fixed_volume_path or not moving_volume_path:
            return {
                "algorithm_id": "A02",
                "status": "unavailable_missing_volumes",
                "code": "MISSING_SOURCE_VOLUMES",
                "success": False,
                "error": "Both fixed and moving 3D volume files are required for Mattes Mutual Information registration.",
                "dependent_comparisons_enabled": False,
                "warnings": warnings,
                "duration_ms": round((time.monotonic() - start_time) * 1000, 2),
            }

        if not os.path.isfile(fixed_volume_path) or not os.path.isfile(moving_volume_path):
            return {
                "algorithm_id": "A02",
                "status": "failed_volume_not_found",
                "code": "VOLUME_FILE_NOT_FOUND",
                "success": False,
                "error": "One or both source volume file paths do not exist on disk.",
                "dependent_comparisons_enabled": False,
                "warnings": warnings,
                "duration_ms": round((time.monotonic() - start_time) * 1000, 2),
            }

        # 6. Execute genuine SimpleITK multi-resolution registration
        try:
            fixed_img = sitk.ReadImage(fixed_volume_path, sitk.sitkFloat32)
            moving_img = sitk.ReadImage(moving_volume_path, sitk.sitkFloat32)

            if fixed_img.GetDimension() != 3 or moving_img.GetDimension() != 3:
                return {
                    "algorithm_id": "A02",
                    "status": "incompatible_dimension",
                    "code": "NON_3D_VOLUME",
                    "success": False,
                    "error": f"Expected 3D volumes; got fixed={fixed_img.GetDimension()}D, moving={moving_img.GetDimension()}D.",
                    "dependent_comparisons_enabled": False,
                    "warnings": warnings,
                    "duration_ms": round((time.monotonic() - start_time) * 1000, 2),
                }

            tx_kind = (transform_type or "rigid").strip().lower()
            base_tx = sitk.AffineTransform(3) if tx_kind == "affine" else sitk.Euler3DTransform()

            initial_transform = sitk.CenteredTransformInitializer(
                fixed_img,
                moving_img,
                base_tx,
                sitk.CenteredTransformInitializerFilter.GEOMETRY,
            )

            reg = sitk.ImageRegistrationMethod()
            reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=self.numberOfHistogramBins)
            reg.SetMetricSamplingPercentage(percentage=self.samplingPercentage)
            reg.SetMetricSamplingStrategy(reg.RANDOM)
            reg.SetInterpolator(sitk.sitkNearestNeighbor if is_segmentation_mask else sitk.sitkLinear)
            reg.SetOptimizerAsRegularStepGradientDescent(
                learningRate=2.0,
                minStep=0.005,
                numberOfIterations=max(10, int(number_of_iterations)),
            )
            reg.SetOptimizerScalesFromPhysicalShift()
            reg.SetShrinkFactorsPerLevel(shrinkFactors=[4, 2, 1])
            reg.SetSmoothingSigmasPerLevel(smoothingSigmas=[2, 1, 0])
            reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
            reg.SetInitialTransform(initial_transform, inPlace=False)

            final_transform = reg.Execute(fixed_img, moving_img)
            metric_val = float(reg.GetMetricValue())
            stop_condition = reg.GetOptimizerStopConditionDescription()
            iterations = int(reg.GetOptimizerIteration())
            duration = round((time.monotonic() - start_time) * 1000, 2)

            if not math.isfinite(metric_val):
                return {
                    "algorithm_id": "A02",
                    "status": "registration_failed_non_finite_metric",
                    "code": "NON_FINITE_METRIC",
                    "success": False,
                    "error": "Optimizer produced non-finite mutual information metric.",
                    "optimizer_stop_condition": stop_condition,
                    "dependent_comparisons_enabled": False,
                    "warnings": warnings,
                    "duration_ms": duration,
                }

            params_out: Dict[str, Any] = {
                "transform_type": tx_kind,
                "raw_parameters": [round(float(p), 6) for p in final_transform.GetParameters()],
                "fixed_parameters": [round(float(p), 6) for p in final_transform.GetFixedParameters()],
            }
            if tx_kind != "affine":
                euler = sitk.Euler3DTransform(final_transform)
                params_out["translation_mm"] = [round(v, 4) for v in euler.GetTranslation()]
                params_out["rotation_deg"] = [
                    round(math.degrees(v), 4)
                    for v in (euler.GetAngleX(), euler.GetAngleY(), euler.GetAngleZ())
                ]
                params_out["center_lps_mm"] = [round(v, 4) for v in euler.GetCenter()]
            else:
                aff = sitk.AffineTransform(final_transform)
                params_out["matrix"] = [round(float(v), 6) for v in aff.GetMatrix()]
                params_out["translation_mm"] = [round(float(v), 4) for v in aff.GetTranslation()]
                params_out["center_lps_mm"] = [round(float(v), 4) for v in aff.GetCenter()]

            quality_warnings = list(warnings)
            if iterations >= number_of_iterations:
                quality_warnings.append("Optimizer reached iteration limit; verify alignment quality visually before comparison.")

            return {
                "algorithm_id": "A02",
                "status": "aligned",
                "success": True,
                "coordinate_system": "LPS",
                "metric": "Mattes Mutual Information",
                "final_metric_value": round(metric_val, 6),
                "optimizer_iterations": iterations,
                "optimizer_stop_condition": stop_condition,
                "parameters": params_out,
                "interpolator": "NearestNeighbor" if is_segmentation_mask else "Linear",
                "dependent_comparisons_enabled": True,
                "warnings": quality_warnings,
                "duration_ms": duration,
            }
        except Exception as exc:
            return {
                "algorithm_id": "A02",
                "status": "registration_failed",
                "code": "SIMPLEITK_EXECUTION_ERROR",
                "success": False,
                "error": f"SimpleITK registration failed: {exc}",
                "dependent_comparisons_enabled": False,
                "warnings": warnings,
                "duration_ms": round((time.monotonic() - start_time) * 1000, 2),
            }
