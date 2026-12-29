"""
EGASI Engine 4: Longitudinal 3D Tracking (A16 - A20)

Implements:
- A16: Rigid and Affine Registration (reuses corrected A02 SimpleITK MattesRegistrationEngine)
- A17: ANTs SyN (optional ANTsPy deformable registration; gracefully unavailable if absent)
- A18: Hungarian Algorithm (scipy.optimize.linear_sum_assignment or exact Kuhn-Munkres)
- A19: Hausdorff Distance (symmetric HD and HD95 on aligned physical surfaces)
- A20: Voxel-Based Volumetry (|det(affine)| * voxel_count in native space)

Measured volume differences alone do not establish clinical progression or resolution.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..fusion.mattes_mi import MattesRegistrationEngine
from ..spatial import KDTreeNearestNeighbor, Point3D

try:
    from scipy.optimize import linear_sum_assignment as scipy_lsa  # type: ignore
    HAS_SCIPY_LSA = True
except ImportError:
    scipy_lsa = None
    HAS_SCIPY_LSA = False

try:
    import ants  # type: ignore
    HAS_ANTS = True
except ImportError:
    ants = None
    HAS_ANTS = False


# ------------------------------------------------------------------------------
# A16: Rigid and Affine Registration (reuses A02 MattesRegistrationEngine)
# ------------------------------------------------------------------------------
class LongitudinalRegistrationEngine:
    algorithm_id = "A16"

    def __init__(self) -> None:
        self._mattes = MattesRegistrationEngine()

    def register_study_pair(
        self,
        fixed_modality: str,
        moving_modality: str,
        fixed_region: str = "",
        moving_region: str = "",
        fixed_volume_path: Optional[str] = None,
        moving_volume_path: Optional[str] = None,
        fixed_case_id: Optional[str] = None,
        moving_case_id: Optional[str] = None,
        mode: str = "rigid",
    ) -> Dict[str, Any]:
        tx_mode = "affine" if (mode or "").lower() == "affine" else "rigid"
        result = self._mattes.register_volumes(
            fixed_modality=fixed_modality,
            moving_modality=moving_modality,
            fixed_region=fixed_region,
            moving_region=moving_region,
            fixed_volume_path=fixed_volume_path,
            moving_volume_path=moving_volume_path,
            fixed_case_id=fixed_case_id,
            moving_case_id=moving_case_id,
            transform_type=tx_mode,
        )
        return {
            **result,
            "algorithm_id": "A16",
            "reused_service": "A02",
            "transform_mode": tx_mode,
        }


# ------------------------------------------------------------------------------
# A17: ANTs SyN Optional Deformable Registration
# ------------------------------------------------------------------------------
class ANTsSyNRegistrationEngine:
    algorithm_id = "A17"

    @staticmethod
    def check_availability() -> Dict[str, Any]:
        return {
            "algorithm_id": "A17",
            "name": "ANTs SyN",
            "has_antspy": HAS_ANTS,
            "status": "available" if HAS_ANTS else "unavailable_optional_dependency",
            "note": "Optional deformable registration; rigid/affine (A16) remains available without ANTsPy.",
        }

    def register(
        self,
        fixed_volume_path: Optional[str] = None,
        moving_volume_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not HAS_ANTS:
            return {
                "algorithm_id": "A17",
                "status": "unavailable_optional_dependency",
                "success": False,
                "error": "ANTsPy is not installed. Use A16 rigid/affine registration or install antspyx.",
                "native_volume_warning": "Never calculate original lesion volumes from deformed comparison masks.",
            }
        if not fixed_volume_path or not moving_volume_path:
            return {
                "algorithm_id": "A17",
                "status": "unavailable_missing_volumes",
                "success": False,
                "error": "Compatible fixed and moving 3D volumes are required for ANTs SyN.",
            }
        try:
            fixed = ants.image_read(fixed_volume_path)
            moving = ants.image_read(moving_volume_path)
            reg = ants.registration(fixed=fixed, moving=moving, type_of_transform="SyN")
            return {
                "algorithm_id": "A17",
                "status": "aligned",
                "success": True,
                "forward_transforms": list(reg.get("fwdtransforms", [])),
                "inverse_transforms": list(reg.get("invtransforms", [])),
                "native_volume_warning": "Original lesion volumes must be measured in native space, not from deformed masks.",
            }
        except Exception as exc:
            return {
                "algorithm_id": "A17",
                "status": "registration_failed",
                "success": False,
                "error": f"ANTs SyN registration failed: {exc}",
            }


# ------------------------------------------------------------------------------
# A18: Hungarian Algorithm (Kuhn-Munkres) with strict compatibility gating
# ------------------------------------------------------------------------------
def _hungarian_pure_python(cost: List[List[float]]) -> List[Tuple[int, int]]:
    """Exact minimum-cost bipartite matching (Kuhn-Munkres O(n^3))."""
    n_rows = len(cost)
    n_cols = len(cost[0]) if n_rows > 0 else 0
    if n_rows == 0 or n_cols == 0:
        return []
    transposed = n_rows > n_cols
    mat = [list(row) for row in cost] if not transposed else [[cost[r][c] for r in range(n_rows)] for c in range(n_cols)]
    n = len(mat)
    m = len(mat[0])
    u = [0.0] * (n + 1)
    v = [0.0] * (m + 1)
    p = [0] * (m + 1)
    way = [0] * (m + 1)
    inf = 1e18

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [inf] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = inf
            j1 = 0
            for j in range(1, m + 1):
                if not used[j]:
                    cur = mat[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(0, m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    pairs: List[Tuple[int, int]] = []
    for j in range(1, m + 1):
        if p[j] > 0:
            r, c = p[j] - 1, j - 1
            pairs.append((c, r) if transposed else (r, c))
    return pairs


def match_longitudinal_findings(
    previous_findings: Sequence[Dict[str, Any]],
    current_findings: Sequence[Dict[str, Any]],
    max_distance_mm: float = 25.0,
) -> Dict[str, Any]:
    """
    A18: Matches previous and current abnormalities with strict compatibility gating
    (organ, laterality, pathology, region, registered centroid distance).
    Allows unrelated findings to remain unmatched and flags ambiguous matches.
    """
    prev_list = list(previous_findings)
    curr_list = list(current_findings)
    if not prev_list or not curr_list:
        return {
            "algorithm_id": "A18",
            "status": "completed",
            "success": True,
            "backend": "scipy_linear_sum_assignment" if HAS_SCIPY_LSA else "python_kuhn_munkres",
            "matched": [],
            "unmatched_previous": [str(f.get("id", i)) for i, f in enumerate(prev_list)],
            "unmatched_current": [str(f.get("id", j)) for j, f in enumerate(curr_list)],
            "ambiguous_matches": [],
        }

    large_penalty = 1e6
    cost_matrix: List[List[float]] = []
    valid_matrix: List[List[bool]] = []
    dist_matrix: List[List[Optional[float]]] = []

    for pf in prev_list:
        row_cost: List[float] = []
        row_valid: List[bool] = []
        row_dist: List[Optional[float]] = []
        p_org = str(pf.get("organ") or pf.get("organKey") or "").lower().strip()
        p_lat = str(pf.get("laterality") or "unspecified").lower().strip()
        p_path = str(pf.get("pathology") or pf.get("name") or "").lower().strip()
        p_pos = pf.get("centroid_mm")
        for cf in curr_list:
            c_org = str(cf.get("organ") or cf.get("organKey") or "").lower().strip()
            c_lat = str(cf.get("laterality") or "unspecified").lower().strip()
            c_path = str(cf.get("pathology") or cf.get("name") or "").lower().strip()
            c_pos = cf.get("centroid_mm")

            compatible = True
            if p_org and c_org and p_org != c_org:
                compatible = False
            if p_lat != "unspecified" and c_lat != "unspecified" and p_lat != c_lat:
                compatible = False
            if p_path and c_path and p_path != c_path:
                # Allow match only if token overlap exists
                p_toks = set(p_path.split())
                c_toks = set(c_path.split())
                if not (p_toks & c_toks):
                    compatible = False

            d_mm: Optional[float] = None
            if (
                isinstance(p_pos, (list, tuple)) and len(p_pos) == 3
                and isinstance(c_pos, (list, tuple)) and len(c_pos) == 3
            ):
                d_mm = math.sqrt(sum((float(p_pos[k]) - float(c_pos[k])) ** 2 for k in range(3)))
                if d_mm > max_distance_mm:
                    compatible = False

            row_dist.append(d_mm)
            row_valid.append(compatible)
            if not compatible:
                row_cost.append(large_penalty)
            else:
                row_cost.append(d_mm if d_mm is not None else 1.0)
        cost_matrix.append(row_cost)
        valid_matrix.append(row_valid)
        dist_matrix.append(row_dist)

    if HAS_SCIPY_LSA:
        r_ind, c_ind = scipy_lsa(cost_matrix)
        raw_pairs = list(zip((int(r) for r in r_ind), (int(c) for c in c_ind)))
    else:
        raw_pairs = _hungarian_pure_python(cost_matrix)

    matched: List[Dict[str, Any]] = []
    matched_prev = set()
    matched_curr = set()
    ambiguous: List[Dict[str, Any]] = []

    for r, c in raw_pairs:
        if not valid_matrix[r][c]:
            continue
        matched_prev.add(r)
        matched_curr.add(c)
        alt_candidates = sum(1 for j in range(len(curr_list)) if j != c and valid_matrix[r][j])
        is_ambig = alt_candidates > 0
        entry = {
            "previous_id": str(prev_list[r].get("id", r)),
            "current_id": str(curr_list[c].get("id", c)),
            "distance_mm": round(dist_matrix[r][c], 4) if dist_matrix[r][c] is not None else None,
            "review_required": is_ambig,
            "ambiguity_reason": "multiple_compatible_candidates" if is_ambig else None,
        }
        matched.append(entry)
        if is_ambig:
            ambiguous.append(entry)

    return {
        "algorithm_id": "A18",
        "status": "completed",
        "success": True,
        "backend": "scipy_linear_sum_assignment" if HAS_SCIPY_LSA else "python_kuhn_munkres",
        "matched": matched,
        "unmatched_previous": [str(prev_list[i].get("id", i)) for i in range(len(prev_list)) if i not in matched_prev],
        "unmatched_current": [str(curr_list[j].get("id", j)) for j in range(len(curr_list)) if j not in matched_curr],
        "ambiguous_matches": ambiguous,
        "note": "Unmatched previous findings must not be interpreted as resolved disease without radiologist confirmation.",
    }


# ------------------------------------------------------------------------------
# A19: Symmetric Hausdorff Distance & HD95
# ------------------------------------------------------------------------------
def compute_hausdorff_distance(
    surface_a: Sequence[Point3D],
    surface_b: Sequence[Point3D],
    calibrated: bool = True,
    coordinate_system: str = "LPS",
) -> Dict[str, Any]:
    """A19: Computes symmetric Hausdorff distance and 95th percentile Hausdorff distance (HD95)."""
    if not calibrated:
        return {
            "algorithm_id": "A19",
            "status": "unavailable_uncalibrated_geometry",
            "success": False,
            "error": "Spatially aligned calibrated surfaces are required for physical Hausdorff distance.",
        }
    if not surface_a or not surface_b:
        return {
            "algorithm_id": "A19",
            "status": "empty_surface",
            "success": False,
            "error": "Cannot compute Hausdorff distance on empty surface point sets.",
        }

    tree_b = KDTreeNearestNeighbor(surface_b)
    d_ab = [float(tree_b.query(pa)[0] or 0.0) for pa in surface_a]
    tree_a = KDTreeNearestNeighbor(surface_a)
    d_ba = [float(tree_a.query(pb)[0] or 0.0) for pb in surface_b]
    all_d = sorted(d_ab + d_ba)
    hd = max(max(d_ab), max(d_ba))
    p95_idx = min(len(all_d) - 1, max(0, math.ceil(0.95 * len(all_d)) - 1))
    hd95 = all_d[p95_idx]

    return {
        "algorithm_id": "A19",
        "status": "completed",
        "success": True,
        "units": "mm",
        "coordinate_system": coordinate_system,
        "hausdorff_distance_mm": round(hd, 4),
        "hd95_mm": round(hd95, 4),
        "directed_a_to_b_mm": round(max(d_ab), 4),
        "directed_b_to_a_mm": round(max(d_ba), 4),
    }


# ------------------------------------------------------------------------------
# A20: Voxel-Based Volumetry
# ------------------------------------------------------------------------------
def determinant_4x4(matrix_flat: Sequence[float]) -> float:
    """Computes determinant of the upper-left 3x3 linear part of a row-major 4x4 affine matrix."""
    if len(matrix_flat) != 16:
        raise ValueError("Expected 16 values for a 4x4 affine matrix.")
    a, b, c = float(matrix_flat[0]), float(matrix_flat[1]), float(matrix_flat[2])
    d, e, f = float(matrix_flat[4]), float(matrix_flat[5]), float(matrix_flat[6])
    g, h, i = float(matrix_flat[8]), float(matrix_flat[9]), float(matrix_flat[10])
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


def compute_voxel_volume_comparison(
    previous_voxel_count: int,
    current_voxel_count: int,
    previous_affine_4x4: Sequence[float],
    current_affine_4x4: Optional[Sequence[float]] = None,
    time_interval_days: Optional[float] = None,
) -> Dict[str, Any]:
    """
    A20: Native-space voxel-based volumetry.
    Voxel volume = |det(spatial affine)|.
    Structure volume = segmented voxel count * voxel volume.
    """
    prev_v_vol = abs(determinant_4x4(previous_affine_4x4))
    curr_aff = current_affine_4x4 if current_affine_4x4 is not None else previous_affine_4x4
    curr_v_vol = abs(determinant_4x4(curr_aff))

    prev_vol = max(0, int(previous_voxel_count)) * prev_v_vol
    curr_vol = max(0, int(current_voxel_count)) * curr_v_vol
    abs_change = curr_vol - prev_vol
    pct_change: Optional[float] = round((abs_change / prev_vol) * 100.0, 4) if prev_vol > 0.0 else None

    return {
        "algorithm_id": "A20",
        "status": "completed",
        "success": True,
        "units": "mm^3",
        "previous_voxel_volume_mm3": round(prev_v_vol, 6),
        "current_voxel_volume_mm3": round(curr_v_vol, 6),
        "previous_volume_mm3": round(prev_vol, 4),
        "current_volume_mm3": round(curr_vol, 4),
        "absolute_change_mm3": round(abs_change, 4),
        "percentage_change": pct_change,
        "time_interval_days": time_interval_days,
        "method": "native_space_voxel_count_times_abs_det_affine",
        "note": "Measured volume change alone does not establish clinical disease progression or regression.",
    }


__all__ = [
    "LongitudinalRegistrationEngine",
    "ANTsSyNRegistrationEngine",
    "match_longitudinal_findings",
    "compute_hausdorff_distance",
    "determinant_4x4",
    "compute_voxel_volume_comparison",
]
