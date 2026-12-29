"""
A04 - Rule-Based Evidence Fusion
Deterministic multimodal evidence fusion that combines findings across multiple medical sources
(Report, Image, Volumetric Scan) using explicit anatomical compatibility rules and unit normalization.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from .knowledge_graph import normalize_organ_name


def parse_normalized_measurement_mm(size_str: Optional[str]) -> Optional[float]:
    """Normalizes measurement strings (e.g. '0.6 cm', '6 mm', '24.5 mm') to millimeters."""
    if not size_str or size_str == "UNKNOWN":
        return None
    raw = size_str.lower().strip()
    match = re.search(r"([\d\.]+)\s*(mm|cm)", raw)
    if not match:
        return None
    val = float(match.group(1))
    unit = match.group(2)
    if unit == "cm":
        return round(val * 10.0, 2)
    return round(val, 2)


def is_compatible_region(reg_a: str, reg_b: str) -> bool:
    """Checks whether two anatomical region strings are compatible without conflating distinct regions."""
    a = (reg_a or "").lower().strip()
    b = (reg_b or "").lower().strip()
    if not a or not b or a == "unspecified" or b == "unspecified":
        return True
    if a == b:
        return True

    # Critical distinction: lower pole vs upper pole must NOT be merged!
    if ("lower" in a and "upper" in b) or ("upper" in a and "lower" in b):
        return False
    if ("distal" in a and "proximal" in b) or ("proximal" in a and "distal" in b):
        return False

    # Check sub-string overlap
    return a in b or b in a


def are_findings_corroborating(f_a: Dict[str, Any], f_b: Dict[str, Any]) -> bool:
    """Determines whether two findings from different sources corroborate the same pathology."""
    org_a = normalize_organ_name(f_a.get("organKey") or f_a.get("organ", ""))
    org_b = normalize_organ_name(f_b.get("organKey") or f_b.get("organ", ""))
    if org_a != org_b:
        return False

    lat_a = (f_a.get("laterality") or "unspecified").lower()
    lat_b = (f_b.get("laterality") or "unspecified").lower()
    if lat_a != "unspecified" and lat_b != "unspecified" and lat_a != lat_b:
        return False

    reg_a = f_a.get("regionHint") or f_a.get("locationDescription") or ""
    reg_b = f_b.get("regionHint") or f_b.get("locationDescription") or ""
    if not is_compatible_region(reg_a, reg_b):
        return False

    path_a = (f_a.get("name") or f_a.get("markerType") or "").lower()
    path_b = (f_b.get("name") or f_b.get("markerType") or "").lower()

    if path_a == path_b:
        return True

    # Clinical synonym clusters
    synonym_clusters = [
        {"calculus", "stone", "nephrolithiasis", "urolithiasis", "calcification"},
        {"fracture", "break"},
        {"lesion", "mass", "nodule", "neoplasm"},
        {"opacity", "consolidation", "infiltrate"},
        {"effusion", "fluid"},
    ]

    for cluster in synonym_clusters:
        has_a = any(term in path_a for term in cluster)
        has_b = any(term in path_b for term in cluster)
        if has_a and has_b:
            return True

    return False


class RuleBasedEvidenceFusionEngine:
    """Executes deterministic multi-source clinical evidence fusion."""

    def fuse_sources(
        self,
        case_id: str,
        sources: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        sources: list of dicts, each with:
          - source_id: str
          - case_id: str (must match!)
          - modality: str
          - study_id: Optional[str]
          - acquisition_date: Optional[str]
          - findings: List[Dict[str, Any]]
        """
        # 1. Validate case compatibility
        for s in sources:
            s_case = s.get("case_id") or case_id
            if s_case != case_id:
                return {
                    "algorithm_id": "A04",
                    "status": "rejected_incompatible_cases",
                    "success": False,
                    "error": f"Sources belong to different pseudonymous cases ('{s_case}' vs '{case_id}'). Fusion rejected for patient safety.",
                    "fused_findings": [],
                }

        if not sources:
            return {
                "algorithm_id": "A04",
                "status": "empty_sources",
                "success": True,
                "fused_findings": [],
            }

        if len(sources) == 1:
            # Single source pass-through
            single_s = sources[0]
            fused = []
            for f in single_s.get("findings", []):
                fused.append({
                    "fused_id": f"fused-{f.get('id', '1')}",
                    "name": f.get("name", "Finding"),
                    "organKey": normalize_organ_name(f.get("organKey") or f.get("organ", "")),
                    "laterality": f.get("laterality", "Unspecified"),
                    "locationDescription": f.get("locationDescription", ""),
                    "evidenceRelationship": "Single-source finding",
                    "contributing_source_ids": [single_s.get("source_id", "source-1")],
                    "contributing_modalities": [single_s.get("modality", "Unknown")],
                    "original_evidence": [f.get("evidenceQuote") or f.get("visualCue") or ""],
                    "documented_sizes": [f.get("estimatedSize", "UNKNOWN")],
                    "normalized_size_mm": parse_normalized_measurement_mm(f.get("estimatedSize")),
                    "depth": f.get("depth", "UNKNOWN"),
                    "volume": f.get("volume", "UNKNOWN"),
                    "assertion_status": "present" if f.get("evidenceStatus") != "UNKNOWN" else "unknown",
                    "normalizedCoords": f.get("normalizedCoords", {"x": 0, "y": 0, "z": 0}),
                    "fractureDetails": f.get("fractureDetails"),
                })
            return {
                "algorithm_id": "A04",
                "status": "fused_single_source",
                "success": True,
                "case_id": case_id,
                "fused_findings": fused,
                "fusion_method": "A04 - Rule-Based Evidence Fusion (Single-Source Retained)",
            }

        # Multi-source fusion clustering
        all_findings_pool: List[Tuple[str, str, Dict[str, Any]]] = []
        for s in sources:
            sid = s.get("source_id", "src")
            mod = s.get("modality", "Unknown")
            for f in s.get("findings", []):
                all_findings_pool.append((sid, mod, f))

        visited = set()
        fused_list: List[Dict[str, Any]] = []

        for i, (sid_a, mod_a, f_a) in enumerate(all_findings_pool):
            if i in visited:
                continue
            cluster = [(sid_a, mod_a, f_a)]
            visited.add(i)

            for j, (sid_b, mod_b, f_b) in enumerate(all_findings_pool):
                if j in visited:
                    continue
                if are_findings_corroborating(f_a, f_b):
                    cluster.append((sid_b, mod_b, f_b))
                    visited.add(j)

            # Build canonical fused finding from cluster
            c_sources = list({c[0] for c in cluster})
            c_modalities = list({c[1] for c in cluster})
            c_evidence = [c[2].get("evidenceQuote") or c[2].get("visualCue") or "" for c in cluster if c[2].get("evidenceQuote") or c[2].get("visualCue")]
            c_sizes = [c[2].get("estimatedSize") for c in cluster if c[2].get("estimatedSize") and c[2].get("estimatedSize") != "UNKNOWN"]
            norm_sizes = [parse_normalized_measurement_mm(s) for s in c_sizes if parse_normalized_measurement_mm(s) is not None]

            # Coordinate selection: prefer image/scan coordinate over text
            coords = cluster[0][2].get("normalizedCoords", {"x": 0, "y": 0, "z": 0})
            for c in cluster:
                if c[1] in ("X-ray", "CT Scan", "MRI", "Ultrasound") and c[2].get("locationKnown"):
                    coords = c[2].get("normalizedCoords", coords)
                    break

            ev_rel = "Corroborated" if len(cluster) > 1 else "Single-source finding"

            fused_list.append({
                "fused_id": f"fused-finding-{len(fused_list) + 1}",
                "name": cluster[0][2].get("name", "Clinical Finding"),
                "organKey": normalize_organ_name(cluster[0][2].get("organKey") or cluster[0][2].get("organ", "")),
                "laterality": cluster[0][2].get("laterality", "Unspecified"),
                "locationDescription": cluster[0][2].get("locationDescription", ""),
                "evidenceRelationship": ev_rel,
                "contributing_source_ids": c_sources,
                "contributing_modalities": c_modalities,
                "original_evidence": c_evidence,
                "documented_sizes": c_sizes or ["UNKNOWN"],
                "normalized_size_mm": norm_sizes[0] if norm_sizes else None,
                "depth": cluster[0][2].get("depth", "UNKNOWN"),
                "volume": cluster[0][2].get("volume", "UNKNOWN"),
                "assertion_status": "present",
                "normalizedCoords": coords,
                "fractureDetails": cluster[0][2].get("fractureDetails"),
            })

        return {
            "algorithm_id": "A04",
            "status": "fused_multimodal",
            "success": True,
            "case_id": case_id,
            "fused_findings": fused_list,
            "fusion_method": "A04 - Rule-Based Evidence Fusion (Deterministic)",
            "contributing_sources_count": len(sources),
        }
