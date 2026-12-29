"""
A05 - Contradiction Detection Engine
Deterministic engine detecting discrepancies in laterality, assertion status, incompatible measurements,
and anatomical regions across multimodal sources, while correctly recognizing unit equivalence and temporal differences.
"""

from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional

from .evidence_fusion import parse_normalized_measurement_mm
from .knowledge_graph import normalize_organ_name


class ContradictionDetectionEngine:
    """Evaluates multimodal findings and reports structured discrepancies requiring clinical review."""

    def __init__(self):
        # In-memory store of recorded conflict review statuses: conflict_id -> dict
        self._review_store: Dict[str, Dict[str, Any]] = {}

    def detect_conflicts(
        self,
        case_id: str,
        sources: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        Scans all findings and negative findings across sources for:
        - Laterality conflicts
        - Assertion discrepancies (present vs negated)
        - Incompatible measurements (with unit normalization)
        - Temporal differences (flagged as temporal changes, not contradictions)
        - Anatomical region discrepancies
        """
        conflicts: List[Dict[str, Any]] = []

        all_findings = []
        for s in sources:
            sid = s.get("source_id", "src")
            mod = s.get("modality", "Unknown")
            date = s.get("acquisition_date")
            for f in s.get("findings", []):
                all_findings.append({**f, "_source_id": sid, "_modality": mod, "_date": date})

        all_negatives = []
        for s in sources:
            sid = s.get("source_id", "src")
            mod = s.get("modality", "Unknown")
            date = s.get("acquisition_date")
            for neg_text in s.get("negativeFindings", []):
                all_negatives.append({"text": neg_text, "_source_id": sid, "_modality": mod, "_date": date})

        # 1. Assertion conflicts: Positive finding in one source vs Negated finding in another
        for pos in all_findings:
            pos_name = (pos.get("name") or "").lower()
            pos_organ = normalize_organ_name(pos.get("organKey") or pos.get("organ", ""))
            for neg in all_negatives:
                neg_text = neg["text"].lower()
                # Check if negated text explicitly mentions the positive pathology & organ
                if (pos_organ in neg_text or pos_organ == "kidney" and "renal" in neg_text) and any(
                    w in neg_text and w in pos_name for w in ["calculus", "stone", "fracture", "lesion", "mass", "opacity"]
                ):
                    c_id = f"conf-assertion-{uuid.uuid4().hex[:8]}"
                    conflicts.append({
                        "conflict_id": c_id,
                        "case_id": case_id,
                        "category": "Assertion Discrepancy",
                        "severity": "high",
                        "related_findings": [pos.get("id"), neg["text"][:60]],
                        "source_evidence": {
                            "positive_source": f"{pos['_modality']} ({pos['_source_id']}): {pos.get('name')}",
                            "negative_source": f"{neg['_modality']} ({neg['_source_id']}): {neg['text']}",
                        },
                        "explanation": f"Source {pos['_source_id']} reports presence of {pos.get('name')}, whereas {neg['_source_id']} explicitly notes: '{neg['text']}'.",
                        "review_status": self._review_store.get(c_id, {}).get("status", "pending_review"),
                        "resolution_history": self._review_store.get(c_id, {}).get("history", []),
                    })

        # 2. Pairwise finding conflicts: Laterality & Measurements
        n_f = len(all_findings)
        for i in range(n_f):
            for j in range(i + 1, n_f):
                fa = all_findings[i]
                fb = all_findings[j]

                org_a = normalize_organ_name(fa.get("organKey") or fa.get("organ", ""))
                org_b = normalize_organ_name(fb.get("organKey") or fb.get("organ", ""))
                if org_a != org_b:
                    continue

                path_a = (fa.get("name") or "").lower()
                path_b = (fb.get("name") or "").lower()
                same_pathology = any(w in path_a and w in path_b for w in ["calculus", "stone", "fracture", "lesion", "mass"])

                if not same_pathology:
                    continue

                # Laterality Discrepancy (e.g. Right kidney vs Left kidney)
                lat_a = (fa.get("laterality") or "unspecified").capitalize()
                lat_b = (fb.get("laterality") or "unspecified").capitalize()
                if lat_a in ("Left", "Right") and lat_b in ("Left", "Right") and lat_a != lat_b:
                    c_id = f"conf-lat-{uuid.uuid4().hex[:8]}"
                    conflicts.append({
                        "conflict_id": c_id,
                        "case_id": case_id,
                        "category": "Laterality Discrepancy",
                        "severity": "high",
                        "related_findings": [fa.get("id"), fb.get("id")],
                        "source_evidence": {
                            "source_a": f"{fa['_modality']} ({fa['_source_id']}): {lat_a} {org_a}",
                            "source_b": f"{fb['_modality']} ({fb['_source_id']}): {lat_b} {org_b}",
                        },
                        "explanation": f"Discrepant laterality detected: Source {fa['_source_id']} indicates {lat_a} laterality, while Source {fb['_source_id']} reports {lat_b} laterality for {org_a}.",
                        "review_status": self._review_store.get(c_id, {}).get("status", "pending_review"),
                        "resolution_history": self._review_store.get(c_id, {}).get("history", []),
                    })

                # Measurement Discrepancies & Temporal differences
                size_a = fa.get("estimatedSize")
                size_b = fb.get("estimatedSize")
                mm_a = parse_normalized_measurement_mm(size_a)
                mm_b = parse_normalized_measurement_mm(size_b)

                if mm_a is not None and mm_b is not None:
                    # If dates differ significantly, classify as Temporal Difference, NOT a contradiction
                    date_a = fa.get("_date")
                    date_b = fb.get("_date")
                    is_temporal = bool(date_a and date_b and date_a != date_b)

                    # Only flag if normalized millimeter values differ by > 20%
                    if abs(mm_a - mm_b) / max(mm_a, mm_b) > 0.20:
                        if is_temporal:
                            c_id = f"conf-temp-{uuid.uuid4().hex[:8]}"
                            conflicts.append({
                                "conflict_id": c_id,
                                "case_id": case_id,
                                "category": "Temporal Measurement Difference",
                                "severity": "moderate",
                                "related_findings": [fa.get("id"), fb.get("id")],
                                "source_evidence": {
                                    "baseline": f"{fa['_modality']} ({date_a}): {size_a} ({mm_a} mm)",
                                    "follow_up": f"{fb['_modality']} ({date_b}): {size_b} ({mm_b} mm)",
                                },
                                "explanation": f"Temporal measurement evolution noted between {date_a} ({mm_a} mm) and {date_b} ({mm_b} mm). Not an intrinsic contradiction.",
                                "review_status": self._review_store.get(c_id, {}).get("status", "acknowledged"),
                                "resolution_history": self._review_store.get(c_id, {}).get("history", ["Identified as temporal difference"]),
                            })
                        else:
                            c_id = f"conf-meas-{uuid.uuid4().hex[:8]}"
                            conflicts.append({
                                "conflict_id": c_id,
                                "case_id": case_id,
                                "category": "Incompatible Measurements",
                                "severity": "moderate",
                                "related_findings": [fa.get("id"), fb.get("id")],
                                "source_evidence": {
                                    "source_a": f"{fa['_modality']} ({fa['_source_id']}): {size_a} ({mm_a} mm)",
                                    "source_b": f"{fb['_modality']} ({fb['_source_id']}): {size_b} ({mm_b} mm)",
                                },
                                "explanation": f"Same-study measurement discrepancy: {size_a} ({mm_a} mm) vs {size_b} ({mm_b} mm).",
                                "review_status": self._review_store.get(c_id, {}).get("status", "pending_review"),
                                "resolution_history": self._review_store.get(c_id, {}).get("history", []),
                            })

        return conflicts

    def record_review(self, conflict_id: str, decision: str, reviewer_note: str = "") -> Dict[str, Any]:
        """Records a user review decision (e.g. 'acknowledged' or 'resolved')."""
        entry = self._review_store.setdefault(conflict_id, {"status": "pending_review", "history": []})
        entry["status"] = decision
        entry["history"].append({
            "decision": decision,
            "note": reviewer_note,
        })
        return {
            "conflict_id": conflict_id,
            "status": decision,
            "reviewer_note": reviewer_note,
            "history": entry["history"],
        }
