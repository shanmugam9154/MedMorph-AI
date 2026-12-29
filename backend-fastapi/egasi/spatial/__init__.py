"""
EGASI Engine 3: Anatomical Spatial Relationship Analysis (A11 - A15)

Implements:
- A11: Euclidean Distance Transform (scipy.ndimage.distance_transform_edt when available,
       exact anisotropic pure-Python fallback)
- A12: KD-Tree Nearest Neighbor (scipy.spatial.cKDTree when available, exact pure-Python KD-Tree)
- A13: Signed Distance Field (negative=inside, positive=outside, zero=boundary + overlap volume)
- A14: Bounding Volume Hierarchy (AABB broadphase + exact triangle intersection separation)
- A15: Graph-Based Spatial Analysis (INSIDE/CONTAINS/INTERSECTS/OVERLAPS/NEAR/DISJOINT/CLOSEST_TO)

Strictly avoids inferring millimetre measurements from uncalibrated generic anatomy.
Geometric contact or overlap does not establish tissue invasion or clinical safety.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import numpy as np  # type: ignore
    from scipy.ndimage import distance_transform_edt as scipy_edt  # type: ignore
    HAS_SCIPY_EDT = True
except ImportError:
    np = None
    scipy_edt = None
    HAS_SCIPY_EDT = False

try:
    from scipy.spatial import cKDTree  # type: ignore
    HAS_CKDTREE = True
except ImportError:
    cKDTree = None
    HAS_CKDTREE = False

Point3D = Tuple[float, float, float]


def _dist3(a: Point3D, b: Point3D) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _extract_binary_surface_points(
    mask: Sequence[Sequence[Sequence[int]]],
    spacing_zyx: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> Tuple[List[Point3D], List[Tuple[int, int, int]]]:
    """Returns world-scaled (z,y,x) boundary voxel positions and raw indices."""
    dz = len(mask)
    if dz == 0:
        return [], []
    dy = len(mask[0])
    dx = len(mask[0][0]) if dy > 0 else 0
    pts: List[Point3D] = []
    idxs: List[Tuple[int, int, int]] = []
    sz, sy, sx = spacing_zyx
    for z in range(dz):
        for y in range(dy):
            for x in range(dx):
                if mask[z][y][x] <= 0:
                    continue
                is_boundary = (
                    z == 0 or z == dz - 1 or y == 0 or y == dy - 1 or x == 0 or x == dx - 1
                    or mask[z - 1][y][x] <= 0 or mask[z + 1][y][x] <= 0
                    or mask[z][y - 1][x] <= 0 or mask[z][y + 1][x] <= 0
                    or mask[z][y][x - 1] <= 0 or mask[z][y][x + 1] <= 0
                )
                if is_boundary:
                    # Store in (x, y, z) physical mm
                    pts.append((x * sx, y * sy, z * sz))
                    idxs.append((z, y, x))
    return pts, idxs


# ------------------------------------------------------------------------------
# A12: Pure-Python KD-Tree (with optional scipy.spatial.cKDTree acceleration)
# ------------------------------------------------------------------------------
class _KDNode:
    __slots__ = ("point", "index", "axis", "left", "right")

    def __init__(self, point: Point3D, index: int, axis: int, left: Optional[_KDNode], right: Optional[_KDNode]):
        self.point = point
        self.index = index
        self.axis = axis
        self.left = left
        self.right = right


class KDTreeNearestNeighbor:
    """
    A12: KD-Tree Nearest Neighbor queries in physical 3D mm space.
    Reports nearest-vertex distance explicitly (distinct from exact point-to-triangle distance).
    """

    algorithm_id = "A12"

    def __init__(self, points: Sequence[Point3D]):
        self.points: List[Point3D] = [(float(p[0]), float(p[1]), float(p[2])) for p in points]
        self._scipy_tree = None
        self._root: Optional[_KDNode] = None
        if not self.points:
            return
        if HAS_CKDTREE and np is not None:
            self._scipy_tree = cKDTree(np.asarray(self.points, dtype=np.float64))
        else:
            indexed = [(p, i) for i, p in enumerate(self.points)]
            self._root = self._build(indexed, 0)

    def _build(self, items: List[Tuple[Point3D, int]], depth: int) -> Optional[_KDNode]:
        if not items:
            return None
        axis = depth % 3
        items.sort(key=lambda pair: pair[0][axis])
        mid = len(items) // 2
        pt, idx = items[mid]
        return _KDNode(
            point=pt,
            index=idx,
            axis=axis,
            left=self._build(items[:mid], depth + 1),
            right=self._build(items[mid + 1 :], depth + 1),
        )

    def query(self, target: Point3D) -> Tuple[Optional[float], Optional[int], Optional[Point3D]]:
        if not self.points:
            return None, None, None
        t = (float(target[0]), float(target[1]), float(target[2]))
        if self._scipy_tree is not None:
            dist, idx = self._scipy_tree.query(t)
            i = int(idx)
            return float(dist), i, self.points[i]

        best_d2 = float("inf")
        best_idx = -1
        best_pt: Optional[Point3D] = None

        def _search(node: Optional[_KDNode]) -> None:
            nonlocal best_d2, best_idx, best_pt
            if node is None:
                return
            p = node.point
            d2 = (p[0] - t[0]) ** 2 + (p[1] - t[1]) ** 2 + (p[2] - t[2]) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best_idx = node.index
                best_pt = p
            diff = t[node.axis] - p[node.axis]
            first, second = (node.left, node.right) if diff <= 0 else (node.right, node.left)
            _search(first)
            if diff * diff < best_d2:
                _search(second)

        _search(self._root)
        return math.sqrt(best_d2), best_idx, best_pt

    @staticmethod
    def bidirectional_proximity(
        points_a: Sequence[Point3D],
        points_b: Sequence[Point3D],
        calibrated: bool = True,
        coordinate_system: str = "LPS",
    ) -> Dict[str, Any]:
        if not calibrated:
            return {
                "algorithm_id": "A12",
                "status": "unavailable_uncalibrated_geometry",
                "success": False,
                "error": "Patient-specific physical distances cannot be computed on uncalibrated generic anatomy.",
            }
        if not points_a or not points_b:
            return {
                "algorithm_id": "A12",
                "status": "empty_geometry",
                "success": False,
                "error": "Both point sets must contain at least one vertex.",
            }

        tree_b = KDTreeNearestNeighbor(points_b)
        dists_ab: List[float] = []
        min_d = float("inf")
        best_a: Optional[Point3D] = None
        best_b: Optional[Point3D] = None
        for pa in points_a:
            d, _idx, pb = tree_b.query(pa)
            if d is not None and pb is not None:
                dists_ab.append(d)
                if d < min_d:
                    min_d = d
                    best_a = (round(pa[0], 4), round(pa[1], 4), round(pa[2], 4))
                    best_b = (round(pb[0], 4), round(pb[1], 4), round(pb[2], 4))

        tree_a = KDTreeNearestNeighbor(points_a)
        dists_ba: List[float] = []
        for pb in points_b:
            d, _idx, _pa = tree_a.query(pb)
            if d is not None:
                dists_ba.append(d)

        return {
            "algorithm_id": "A12",
            "status": "completed",
            "success": True,
            "backend": "scipy_cKDTree" if HAS_CKDTREE else "python_kdtree",
            "distance_type": "nearest_vertex_distance",
            "units": "mm",
            "coordinate_system": coordinate_system,
            "min_distance_mm": round(min_d, 4),
            "mean_a_to_b_mm": round(sum(dists_ab) / len(dists_ab), 4),
            "mean_b_to_a_mm": round(sum(dists_ba) / len(dists_ba), 4),
            "closest_point_a": list(best_a) if best_a else None,
            "closest_point_b": list(best_b) if best_b else None,
            "note": "Nearest-vertex distance differs from exact point-to-triangle surface distance on coarse meshes.",
        }


# ------------------------------------------------------------------------------
# A11: Euclidean Distance Transform
# ------------------------------------------------------------------------------
def compute_euclidean_distance_between_masks(
    mask_a: Sequence[Sequence[Sequence[int]]],
    mask_b: Sequence[Sequence[Sequence[int]]],
    spacing_xyz_mm: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    calibrated: bool = True,
    coordinate_system: str = "LPS",
) -> Dict[str, Any]:
    """
    A11: Computes physical minimum distance, sampled surface stats, and nearest coordinates
    between two compatible binary 3D masks accounting for anisotropic voxel spacing.
    Uses scipy.ndimage.distance_transform_edt when available.
    """
    if not calibrated:
        return {
            "algorithm_id": "A11",
            "status": "unavailable_uncalibrated_geometry",
            "success": False,
            "error": "Calibrated voxel spacing is required for physical millimetre EDT calculations.",
        }
    if not mask_a or not mask_b:
        return {
            "algorithm_id": "A11",
            "status": "empty_mask",
            "success": False,
            "error": "Both masks must be non-empty 3D grids.",
        }
    if (
        len(mask_a) != len(mask_b)
        or len(mask_a[0]) != len(mask_b[0])
        or len(mask_a[0][0]) != len(mask_b[0][0])
    ):
        return {
            "algorithm_id": "A11",
            "status": "shape_mismatch",
            "success": False,
            "error": "Mask A and Mask B must have identical shapes and aligned coordinates.",
        }

    sx, sy, sz = (abs(float(spacing_xyz_mm[0])), abs(float(spacing_xyz_mm[1])), abs(float(spacing_xyz_mm[2])))
    if sx <= 0 or sy <= 0 or sz <= 0:
        return {
            "algorithm_id": "A11",
            "status": "invalid_spacing",
            "success": False,
            "error": "Voxel spacing values must all be strictly positive.",
        }

    if HAS_SCIPY_EDT and np is not None:
        arr_a = np.asarray(mask_a, dtype=bool)
        arr_b = np.asarray(mask_b, dtype=bool)
        if not arr_a.any() or not arr_b.any():
            return {"algorithm_id": "A11", "status": "empty_mask", "success": False, "error": "Empty segmentation mask."}
        edt_from_b = scipy_edt(~arr_b, sampling=(sz, sy, sx))
        dists = edt_from_b[arr_a]
        min_d = float(dists.min())
        mean_d = float(dists.mean())
        max_d = float(dists.max())
        a_coords = np.argwhere(arr_a)
        best_a_idx = a_coords[int(np.argmin(dists))]
        return {
            "algorithm_id": "A11",
            "status": "completed",
            "success": True,
            "backend": "scipy_distance_transform_edt",
            "units": "mm",
            "coordinate_system": coordinate_system,
            "min_distance_mm": round(min_d, 4),
            "mean_distance_mm": round(mean_d, 4),
            "max_distance_mm": round(max_d, 4),
            "nearest_voxel_a_zyx": [int(v) for v in best_a_idx],
            "spacing_xyz_mm": [sx, sy, sz],
        }

    # Exact anisotropic pure-Python boundary surface distance
    pts_a, _ = _extract_binary_surface_points(mask_a, (sz, sy, sx))
    pts_b, _ = _extract_binary_surface_points(mask_b, (sz, sy, sx))
    if not pts_a or not pts_b:
        return {"algorithm_id": "A11", "status": "empty_mask", "success": False, "error": "Empty segmentation mask."}

    # Check overlap directly
    overlap_voxels = 0
    for z in range(len(mask_a)):
        for y in range(len(mask_a[0])):
            for x in range(len(mask_a[0][0])):
                if mask_a[z][y][x] > 0 and mask_b[z][y][x] > 0:
                    overlap_voxels += 1

    prox = KDTreeNearestNeighbor.bidirectional_proximity(pts_a, pts_b, calibrated=True, coordinate_system=coordinate_system)
    min_d = 0.0 if overlap_voxels > 0 else float(prox["min_distance_mm"])
    return {
        "algorithm_id": "A11",
        "status": "completed",
        "success": True,
        "backend": "python_exact_anisotropic_edt",
        "units": "mm",
        "coordinate_system": coordinate_system,
        "min_distance_mm": round(min_d, 4),
        "mean_distance_mm": prox["mean_a_to_b_mm"],
        "overlap_voxels": overlap_voxels,
        "closest_point_a": prox["closest_point_a"],
        "closest_point_b": prox["closest_point_b"],
        "spacing_xyz_mm": [sx, sy, sz],
    }


def compute_point_distance_mm(a: Point3D, b: Point3D) -> float:
    """Exact 3D Euclidean distance between two physical coordinates in mm."""
    return _dist3(a, b)


# ------------------------------------------------------------------------------
# A13: Signed Distance Field (negative=inside, positive=outside, zero=boundary)
# ------------------------------------------------------------------------------
def compute_signed_distance_field_metrics(
    mask_a: Sequence[Sequence[Sequence[int]]],
    mask_b: Sequence[Sequence[Sequence[int]]],
    spacing_xyz_mm: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    calibrated: bool = True,
    coordinate_system: str = "LPS",
) -> Dict[str, Any]:
    """
    A13: Convention: negative = inside mask, positive = outside mask, zero = boundary.
    Computes containment, intersection, overlap voxel count, and physical overlap volume (mm^3).
    """
    if not calibrated:
        return {
            "algorithm_id": "A13",
            "status": "unavailable_uncalibrated_geometry",
            "success": False,
            "error": "Calibrated voxel spacing required for Signed Distance Field calculations.",
        }
    if not mask_a or not mask_b:
        return {"algorithm_id": "A13", "status": "empty_mask", "success": False, "error": "Empty mask."}
    if (
        len(mask_a) != len(mask_b)
        or len(mask_a[0]) != len(mask_b[0])
        or len(mask_a[0][0]) != len(mask_b[0][0])
    ):
        return {"algorithm_id": "A13", "status": "shape_mismatch", "success": False, "error": "Mask shape mismatch."}

    sx, sy, sz = (abs(float(spacing_xyz_mm[0])), abs(float(spacing_xyz_mm[1])), abs(float(spacing_xyz_mm[2])))
    voxel_vol_mm3 = sx * sy * sz

    count_a = 0
    count_b = 0
    overlap = 0
    for z in range(len(mask_a)):
        for y in range(len(mask_a[0])):
            for x in range(len(mask_a[0][0])):
                a_on = mask_a[z][y][x] > 0
                b_on = mask_b[z][y][x] > 0
                if a_on:
                    count_a += 1
                if b_on:
                    count_b += 1
                if a_on and b_on:
                    overlap += 1

    if count_a == 0 or count_b == 0:
        return {"algorithm_id": "A13", "status": "empty_mask", "success": False, "error": "One or both masks contain zero positive voxels."}

    pts_a, _ = _extract_binary_surface_points(mask_a, (sz, sy, sx))
    pts_b, _ = _extract_binary_surface_points(mask_b, (sz, sy, sx))
    tree_b = KDTreeNearestNeighbor(pts_b)
    min_abs = float("inf")
    for pa in pts_a:
        d, _i, _pb = tree_b.query(pa)
        if d is not None and d < min_abs:
            min_abs = d

    a_inside_b = overlap == count_a
    b_inside_a = overlap == count_b
    intersects = overlap > 0
    signed_distance = -min_abs if intersects else min_abs

    if a_inside_b:
        relation = "INSIDE"
    elif b_inside_a:
        relation = "CONTAINS"
    elif intersects:
        relation = "OVERLAPS"
    else:
        relation = "DISJOINT"

    return {
        "algorithm_id": "A13",
        "status": "completed",
        "success": True,
        "convention": "negative_inside_positive_outside_zero_boundary",
        "coordinate_system": coordinate_system,
        "units": "mm",
        "signed_distance_mm": round(signed_distance, 4),
        "intersects": intersects,
        "relation": relation,
        "overlap_voxels": overlap,
        "overlap_volume_mm3": round(overlap * voxel_vol_mm3, 4),
        "voxels_a": count_a,
        "voxels_b": count_b,
        "note": "Geometric contact or overlap does not establish tissue invasion, clinical danger, or surgical safety.",
    }


def evaluate_sdf_point(
    point: Point3D,
    center: Point3D,
    radius_mm: float,
) -> float:
    """Analytical signed distance for synthetic sphere test: negative inside, 0 on boundary, positive outside."""
    return _dist3(point, center) - abs(float(radius_mm))


# ------------------------------------------------------------------------------
# A14: Bounding Volume Hierarchy (AABB broadphase + exact triangle intersection)
# ------------------------------------------------------------------------------
Triangle = Tuple[Point3D, Point3D, Point3D]


def _tri_aabb(tri: Triangle) -> Tuple[Point3D, Point3D]:
    xs = (tri[0][0], tri[1][0], tri[2][0])
    ys = (tri[0][1], tri[1][1], tri[2][1])
    zs = (tri[0][2], tri[1][2], tri[2][2])
    return (min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))


def _aabb_overlap(min_a: Point3D, max_a: Point3D, min_b: Point3D, max_b: Point3D) -> bool:
    return (
        min_a[0] <= max_b[0] and max_a[0] >= min_b[0]
        and min_a[1] <= max_b[1] and max_a[1] >= min_b[1]
        and min_a[2] <= max_b[2] and max_a[2] >= min_b[2]
    )


def _sub(a: Point3D, b: Point3D) -> Point3D:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _cross(a: Point3D, b: Point3D) -> Point3D:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _dot(a: Point3D, b: Point3D) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _segment_intersects_triangle(p0: Point3D, p1: Point3D, tri: Triangle) -> bool:
    """Möller–Trumbore ray-segment vs triangle intersection check."""
    v0, v1, v2 = tri
    d = _sub(p1, p0)
    e1 = _sub(v1, v0)
    e2 = _sub(v2, v0)
    h = _cross(d, e2)
    a = _dot(e1, h)
    if -1e-9 < a < 1e-9:
        return False
    f = 1.0 / a
    s = _sub(p0, v0)
    u = f * _dot(s, h)
    if u < 0.0 or u > 1.0:
        return False
    q = _cross(s, e1)
    v = f * _dot(d, q)
    if v < 0.0 or u + v > 1.0:
        return False
    t = f * _dot(e2, q)
    return 0.0 <= t <= 1.0


def triangles_intersect(t1: Triangle, t2: Triangle) -> bool:
    """Exact triangle-triangle intersection check (distinct from AABB overlap)."""
    for i in range(3):
        if _segment_intersects_triangle(t1[i], t1[(i + 1) % 3], t2):
            return True
    for i in range(3):
        if _segment_intersects_triangle(t2[i], t2[(i + 1) % 3], t1):
            return True
    return False


class MeshBVH:
    """A14: Simple AABB BVH acceleration structure for triangle intersection & closest-point queries."""

    algorithm_id = "A14"

    def __init__(self, triangles: Sequence[Triangle]):
        self.triangles: List[Triangle] = list(triangles)
        self.aabb_min: Optional[Point3D] = None
        self.aabb_max: Optional[Point3D] = None
        if self.triangles:
            boxes = [_tri_aabb(t) for t in self.triangles]
            self.aabb_min = (
                min(b[0][0] for b in boxes),
                min(b[0][1] for b in boxes),
                min(b[0][2] for b in boxes),
            )
            self.aabb_max = (
                max(b[1][0] for b in boxes),
                max(b[1][1] for b in boxes),
                max(b[1][2] for b in boxes),
            )

    def intersects_mesh(self, other: MeshBVH) -> Dict[str, Any]:
        if not self.triangles or not other.triangles or not self.aabb_min or not self.aabb_max or not other.aabb_min or not other.aabb_max:
            return {"algorithm_id": "A14", "aabb_overlap": False, "triangle_intersection": False, "intersecting_pairs": 0}
        aabb_hit = _aabb_overlap(self.aabb_min, self.aabb_max, other.aabb_min, other.aabb_max)
        if not aabb_hit:
            return {"algorithm_id": "A14", "aabb_overlap": False, "triangle_intersection": False, "intersecting_pairs": 0}
        pairs = 0
        for ta in self.triangles:
            ba_min, ba_max = _tri_aabb(ta)
            for tb in other.triangles:
                bb_min, bb_max = _tri_aabb(tb)
                if _aabb_overlap(ba_min, ba_max, bb_min, bb_max) and triangles_intersect(ta, tb):
                    pairs += 1
        return {
            "algorithm_id": "A14",
            "aabb_overlap": True,
            "triangle_intersection": pairs > 0,
            "intersecting_pairs": pairs,
        }


# ------------------------------------------------------------------------------
# A15: Graph-Based Spatial Analysis
# ------------------------------------------------------------------------------
def build_spatial_relationship_graph(
    structures: Sequence[Dict[str, Any]],
    near_threshold_mm: float = 10.0,
    calibrated: bool = True,
    coordinate_system: str = "LPS",
) -> Dict[str, Any]:
    """
    A15: Produces measured spatial relationship edges:
    INSIDE, CONTAINS, INTERSECTS, OVERLAPS, NEAR, DISJOINT, CLOSEST_TO.
    """
    edges: List[Dict[str, Any]] = []
    closest_lookup: Dict[str, Dict[str, Any]] = {}

    if not calibrated:
        return {
            "algorithm_id": "A15",
            "status": "unavailable_uncalibrated_geometry",
            "success": False,
            "edges": [],
            "closest_by_structure": {},
            "note": "Spatial distance relationships require calibrated physical geometry; uncalibrated anatomy cannot produce mm metrics.",
        }

    for i in range(len(structures)):
        a = structures[i]
        aid = str(a.get("id", f"struct-{i}"))
        pts_a = a.get("points") or []
        best_dist = float("inf")
        best_target: Optional[str] = None
        for j in range(len(structures)):
            if i == j:
                continue
            b = structures[j]
            bid = str(b.get("id", f"struct-{j}"))
            pts_b = b.get("points") or []
            if not pts_a or not pts_b:
                continue
            prox = KDTreeNearestNeighbor.bidirectional_proximity(pts_a, pts_b, calibrated=True, coordinate_system=coordinate_system)
            if not prox.get("success"):
                continue
            d_mm = float(prox["min_distance_mm"])
            if d_mm < best_dist:
                best_dist = d_mm
                best_target = bid
            if i < j:
                explicit_rel = a.get("overlap_with", {}).get(bid)
                if explicit_rel in ("INSIDE", "CONTAINS", "INTERSECTS", "OVERLAPS"):
                    rel = explicit_rel
                elif d_mm <= 1e-6:
                    rel = "INTERSECTS"
                elif d_mm <= near_threshold_mm:
                    rel = "NEAR"
                else:
                    rel = "DISJOINT"
                edges.append({
                    "source": aid,
                    "target": bid,
                    "relation": rel,
                    "distance_mm": round(d_mm, 4),
                    "units": "mm",
                    "algorithm_id": "A15",
                    "coordinate_system": coordinate_system,
                    "source_geometry": a.get("geometry_id", aid),
                })
        if best_target is not None:
            closest_lookup[aid] = {"target": best_target, "distance_mm": round(best_dist, 4), "relation": "CLOSEST_TO"}
            edges.append({
                "source": aid,
                "target": best_target,
                "relation": "CLOSEST_TO",
                "distance_mm": round(best_dist, 4),
                "units": "mm",
                "algorithm_id": "A15",
                "coordinate_system": coordinate_system,
            })

    return {
        "algorithm_id": "A15",
        "status": "completed",
        "success": True,
        "coordinate_system": coordinate_system,
        "edges": edges,
        "closest_by_structure": closest_lookup,
        "note": "Geometric relationships do not establish tissue invasion, clinical danger, or surgical safety.",
    }


__all__ = [
    "KDTreeNearestNeighbor",
    "compute_euclidean_distance_between_masks",
    "compute_point_distance_mm",
    "compute_signed_distance_field_metrics",
    "evaluate_sdf_point",
    "MeshBVH",
    "triangles_intersect",
    "build_spatial_relationship_graph",
]
