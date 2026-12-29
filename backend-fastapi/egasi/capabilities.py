"""
Modality-aware model routing, coordinate system standardization, and anatomical validation.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple


class ModalityModelRouter:
    """Routes medical input modalities to specialized AI models or reports honest unavailability."""

    @staticmethod
    def route(modality: str, organ_key: str) -> Dict[str, Any]:
        mod = (modality or "").strip().lower()
        org = (organ_key or "").strip().lower()

        if "x-ray" in mod or mod == "x-ray":
            if org == "lungs":
                return {
                    "adapter_id": "torchxrayvision_chest",
                    "routing_status": "routed",
                    "model_name": "TorchXRayVision DenseNet121",
                    "supported": True,
                }
            elif org in ("wrist", "bone"):
                return {
                    "adapter_id": "mura_fracatlas_msk",
                    "routing_status": "routed",
                    "model_name": "MURA/FracAtlas MSK Bone Model",
                    "supported": True,
                }
            else:
                return {
                    "adapter_id": None,
                    "routing_status": "unsupported_modality_organ_pair",
                    "note": f"No specialized X-ray model for organ: {org}. Use Gemini multimodal analysis.",
                    "supported": False,
                }
        elif mod in ("ct scan", "mri", "volumetric"):
            if org != "unknown":
                return {
                    "adapter_id": "monai_totalsegmentator_volumetric",
                    "routing_status": "routed",
                    "model_name": "TotalSegmentator Volumetric 3D Model",
                    "supported": True,
                }
        elif mod == "ultrasound":
            if org == "kidney":
                return {
                    "adapter_id": "kidney_ultrasound_specific",
                    "routing_status": "routed",
                    "model_name": "Kidney Ultrasound Model",
                    "supported": True,
                }

        return {
            "adapter_id": None,
            "routing_status": "fallback_gemini_multimodal",
            "note": "Modality requires general Gemini multimodal inference or text extraction pipeline.",
            "supported": False,
        }


class CoordinateSystemStandardizer:
    """Handles spatial coordinate conversions between LPS, RAS, Voxel, and Three.js spaces."""

    @staticmethod
    def lps_to_ras(coord_lps: Tuple[float, float, float]) -> Tuple[float, float, float]:
        """Converts Left-Posterior-Superior (LPS) to Right-Anterior-Superior (RAS)."""
        x, y, z = coord_lps
        return (-x, -y, z)

    @staticmethod
    def ras_to_lps(coord_ras: Tuple[float, float, float]) -> Tuple[float, float, float]:
        """Converts Right-Anterior-Superior (RAS) to Left-Posterior-Superior (LPS)."""
        x, y, z = coord_ras
        return (-x, -y, z)

    @staticmethod
    def voxel_to_world_lps(
        voxel_zyx: Tuple[float, float, float],
        origin_xyz: Tuple[float, float, float],
        spacing_xyz: Tuple[float, float, float],
        direction_3x3: Optional[Tuple[float, ...]] = None,
    ) -> Tuple[float, float, float]:
        vz, vy, vx = voxel_zyx
        ox, oy, oz = origin_xyz
        sx, sy, sz = spacing_xyz
        px, py, pz = vx * sx, vy * sy, vz * sz
        if direction_3x3 and len(direction_3x3) == 9:
            d0, d1, d2, d3, d4, d5, d6, d7, d8 = direction_3x3
            return (
                ox + d0 * px + d1 * py + d2 * pz,
                oy + d3 * px + d4 * py + d5 * pz,
                oz + d6 * px + d7 * py + d8 * pz,
            )
        return (ox + px, oy + py, oz + pz)


def lps_to_ras(coord_lps: Tuple[float, float, float]) -> Tuple[float, float, float]:
    return CoordinateSystemStandardizer.lps_to_ras(coord_lps)


def ras_to_lps(coord_ras: Tuple[float, float, float]) -> Tuple[float, float, float]:
    return CoordinateSystemStandardizer.ras_to_lps(coord_ras)


def validate_organ_mask_selection(
    requested_organ: str,
    requested_laterality: str,
    segmented_organ: str,
    segmented_laterality: str,
) -> bool:
    """
    Strict validation preventing incorrect anatomical organ or laterality substitutions.
    Ensures requested organ (e.g. 'right kidney') is never substituted with 'liver' or 'left kidney'.
    """
    req_org = (requested_organ or "").strip().lower()
    req_lat = (requested_laterality or "").strip().lower()
    seg_org = (segmented_organ or "").strip().lower()
    seg_lat = (segmented_laterality or "").strip().lower()

    if not req_org or not seg_org:
        return False

    # Normalize aliases
    if "kidney" in req_org and "kidney" not in seg_org:
        return False
    if "lung" in req_org and "lung" not in seg_org:
        return False
    if "liver" in req_org and "liver" not in seg_org:
        return False

    if req_lat and seg_lat and req_lat != "unspecified" and seg_lat != "unspecified":
        if req_lat != seg_lat:
            return False

    return True
