"""
EGASI Engine 5: Evidence-Linked 3D Anatomy (A21 - A25)

Implements:
- A21: Clinical Named Entity Recognition (explicitly labelled rule-based extractor with char offsets)
- A22: NegEx / ConText (scope-aware negation, uncertainty, historical, hypothetical, experiencer)
- A23: Anatomical Ontology Mapping (curated internal ontology; zero invented external codes)
- A24: Landmark-Based Spatial Mapping (illustrative vs scan-derived; unknown stays null)
- A25: Provenance Graph Mapping (full finding-to-evidence-to-3D object link records)
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

# ------------------------------------------------------------------------------
# A23: Curated Internal Anatomical Ontology (never invents SNOMED/FMA/RadLex IDs)
# ------------------------------------------------------------------------------
ANATOMICAL_ONTOLOGY: Dict[str, Dict[str, Any]] = {
    "kidney": {
        "canonical_id": "anatox:organ:kidney",
        "parent_id": "anatox:system:urinary",
        "aliases": ["kidney", "renal", "kidneys"],
        "subregions": ["upper pole", "mid pole", "interpolar", "lower pole", "renal pelvis", "cortex", "calyx"],
        "laterality_allowed": True,
        "segmentation_labels": {"Right": "kidney_right", "Left": "kidney_left"},
    },
    "lungs": {
        "canonical_id": "anatox:organ:lungs",
        "parent_id": "anatox:system:respiratory",
        "aliases": ["lung", "lungs", "pulmonary"],
        "subregions": ["upper lobe", "middle lobe", "lower lobe", "apex", "hilum", "pleural base"],
        "laterality_allowed": True,
        "segmentation_labels": {
            "Right": "lung_upper_lobe_right",
            "Left": "lung_upper_lobe_left",
        },
    },
    "liver": {
        "canonical_id": "anatox:organ:liver",
        "parent_id": "anatox:system:hepatobiliary",
        "aliases": ["liver", "hepatic"],
        "subregions": ["right lobe", "left lobe", "caudate lobe", "hilum"],
        "laterality_allowed": False,
        "segmentation_labels": {"Midline": "liver"},
    },
    "brain": {
        "canonical_id": "anatox:organ:brain",
        "parent_id": "anatox:system:nervous",
        "aliases": ["brain", "cerebral", "intracranial"],
        "subregions": ["frontal lobe", "parietal lobe", "temporal lobe", "occipital lobe", "cerebellum", "brainstem"],
        "laterality_allowed": True,
        "segmentation_labels": {"Midline": "brain"},
    },
    "heart": {
        "canonical_id": "anatox:organ:heart",
        "parent_id": "anatox:system:cardiovascular",
        "aliases": ["heart", "cardiac", "myocardial"],
        "subregions": ["left ventricle", "right ventricle", "left atrium", "right atrium", "aorta"],
        "laterality_allowed": False,
        "segmentation_labels": {"Midline": "heart"},
    },
    "spine": {
        "canonical_id": "anatox:organ:spine",
        "parent_id": "anatox:system:musculoskeletal",
        "aliases": ["spine", "vertebral", "vertebra", "lumbar", "cervical", "thoracic"],
        "subregions": ["l1", "l2", "l3", "l4", "l5", "disc space"],
        "laterality_allowed": False,
        "segmentation_labels": {"Midline": "vertebrae_L1"},
    },
    "wrist": {
        "canonical_id": "anatox:organ:wrist",
        "parent_id": "anatox:system:musculoskeletal",
        "aliases": ["wrist", "distal radius", "carpal", "scaphoid", "ulnar styloid"],
        "subregions": ["distal radius", "distal ulna", "scaphoid", "carpal"],
        "laterality_allowed": True,
        "segmentation_labels": {},
    },
    "bone": {
        "canonical_id": "anatox:organ:bone",
        "parent_id": "anatox:system:musculoskeletal",
        "aliases": ["bone", "femur", "tibia", "humerus", "osseous", "fracture"],
        "subregions": ["proximal", "shaft", "distal", "neck"],
        "laterality_allowed": True,
        "segmentation_labels": {"Right": "femur_right", "Left": "femur_left"},
    },
}


def map_anatomical_ontology(mention: str, laterality: str = "Unspecified") -> Dict[str, Any]:
    """A23: Maps an anatomical mention onto ANATOX internal canonical ontology without inventing external codes."""
    text = (mention or "").strip().lower()
    lat = (laterality or "Unspecified").strip().capitalize()
    for organ_key, entry in ANATOMICAL_ONTOLOGY.items():
        if text == organ_key or any(alias in text for alias in entry["aliases"]):
            matched_sub = next((sr for sr in entry["subregions"] if sr in text), None)
            seg_label = entry["segmentation_labels"].get(lat) if entry["segmentation_labels"] else None
            return {
                "algorithm_id": "A23",
                "mapped": True,
                "organ_key": organ_key,
                "canonical_id": entry["canonical_id"],
                "parent_id": entry["parent_id"],
                "subregion": matched_sub,
                "laterality": lat,
                "segmentation_label": seg_label,
                "external_ontology_id": None,  # Never invented
            }
    return {
        "algorithm_id": "A23",
        "mapped": False,
        "organ_key": "unknown",
        "canonical_id": None,
        "parent_id": None,
        "subregion": None,
        "laterality": lat,
        "segmentation_label": None,
        "external_ontology_id": None,
    }


# ------------------------------------------------------------------------------
# A22: Scope-Aware NegEx / ConText Processor
# ------------------------------------------------------------------------------
_TERMINATORS = re.compile(r"\b(?:but|however|although|yet|except|aside from|whereas)\b|[.;]", re.IGNORECASE)
_PRE_NEGATION = re.compile(r"\b(?:no|no evidence of|without|negative for|absence of|free of|denies|rules out|ruled out)\b", re.IGNORECASE)
_POST_NEGATION = re.compile(r"\b(?:is absent|are absent|was excluded|were excluded|not seen|not identified|not demonstrated)\b", re.IGNORECASE)
_UNCERTAINTY = re.compile(r"\b(?:possible|possibly|probable|probably|suspected|suspect|equivocal|questionable|cannot exclude|may represent|likely)\b", re.IGNORECASE)
_HISTORICAL = re.compile(r"\b(?:previous history of|history of|prior|previous|old|chronic|known|remote)\b", re.IGNORECASE)
_HYPOTHETICAL = re.compile(r"\b(?:if|should|would|risk of|rule out|evaluate for)\b", re.IGNORECASE)
_EXPERIENCER = re.compile(r"\b(?:family history of|mother|father|sister|brother)\b", re.IGNORECASE)


def classify_assertion_context(text: str, span_start: int, span_end: int) -> Dict[str, Any]:
    """
    A22: Scope-aware NegEx / ConText classification around a finding span.
    Stops scope cleanly at termination phrases or punctuation boundaries.
    """
    # Isolate clause left & right around the entity span
    left_raw = text[:span_start]
    right_raw = text[span_end:]

    left_terms = list(_TERMINATORS.finditer(left_raw))
    clause_left = left_raw[left_terms[-1].end() :] if left_terms else left_raw

    right_term = _TERMINATORS.search(right_raw)
    clause_right = right_raw[: right_term.start()] if right_term else right_raw

    pre_window = clause_left[-65:]
    post_window = clause_right[:50]

    experiencer = "family" if _EXPERIENCER.search(pre_window) else "patient"

    if _PRE_NEGATION.search(pre_window):
        match = _PRE_NEGATION.search(pre_window)
        return {
            "algorithm_id": "A22",
            "assertion_status": "negated",
            "trigger": match.group(0) if match else "negation",
            "scope": "pre_negation",
            "experiencer": experiencer,
            "allows_positive_overlay": False,
        }
    if _POST_NEGATION.search(post_window):
        match = _POST_NEGATION.search(post_window)
        return {
            "algorithm_id": "A22",
            "assertion_status": "negated",
            "trigger": match.group(0) if match else "post_negation",
            "scope": "post_negation",
            "experiencer": experiencer,
            "allows_positive_overlay": False,
        }
    if _HISTORICAL.search(pre_window):
        match = _HISTORICAL.search(pre_window)
        return {
            "algorithm_id": "A22",
            "assertion_status": "historical",
            "trigger": match.group(0) if match else "historical",
            "scope": "pre_context",
            "experiencer": experiencer,
            "allows_positive_overlay": False,
        }
    if _HYPOTHETICAL.search(pre_window):
        match = _HYPOTHETICAL.search(pre_window)
        return {
            "algorithm_id": "A22",
            "assertion_status": "hypothetical",
            "trigger": match.group(0) if match else "hypothetical",
            "scope": "pre_context",
            "experiencer": experiencer,
            "allows_positive_overlay": False,
        }
    if _UNCERTAINTY.search(pre_window):
        match = _UNCERTAINTY.search(pre_window)
        return {
            "algorithm_id": "A22",
            "assertion_status": "suspected",
            "trigger": match.group(0) if match else "uncertainty",
            "scope": "pre_context",
            "experiencer": experiencer,
            "allows_positive_overlay": True,
        }

    return {
        "algorithm_id": "A22",
        "assertion_status": "present",
        "trigger": None,
        "scope": "default_affirmative",
        "experiencer": experiencer,
        "allows_positive_overlay": experiencer == "patient",
    }


# ------------------------------------------------------------------------------
# A21: Rule-Based Clinical NER with exact character offsets
# ------------------------------------------------------------------------------
_PATHOLOGY_PATTERN = re.compile(
    r"\b(?:renal\s+calculus|kidney\s+stone|calculus|calculi|nodule|opacity|consolidation|effusion|fracture|lesion|mass|cyst|edema|pneumothorax|cardiomegaly|stenosis)\b",
    re.IGNORECASE,
)
_MEASUREMENT_PATTERN = re.compile(r"\b(\d+(?:\.\d+)?)\s*(mm|cm|mL|ml|cc)\b", re.IGNORECASE)
_LATERALITY_PATTERN = re.compile(r"\b(bilateral|right|left|midline)\b", re.IGNORECASE)
_REGION_PATTERN = re.compile(
    r"\b(upper\s+pole|lower\s+pole|mid\s+pole|interpolar|upper\s+lobe|middle\s+lobe|lower\s+lobe|distal\s+radius|scaphoid|renal\s+pelvis|cortex)\b",
    re.IGNORECASE,
)


def extract_clinical_entities(text: str) -> Dict[str, Any]:
    """
    A21: Deterministic rule-based clinical entity extractor returning exact source character offsets.
    Explicitly labelled as rule-based terminology extraction (not trained neural NER weights).
    """
    src = text or ""
    entities: List[Dict[str, Any]] = []

    for idx, match in enumerate(_PATHOLOGY_PATTERN.finditer(src)):
        start, end = match.start(), match.end()
        ctx = classify_assertion_context(src, start, end)

        # Search local sentence clause for organ, laterality, region, measurement
        clause_start = max(0, src.rfind(".", 0, start) + 1)
        next_dot = src.find(".", end)
        clause_end = len(src) if next_dot == -1 else next_dot
        clause = src[clause_start:clause_end]

        lat_m = _LATERALITY_PATTERN.search(clause)
        laterality = lat_m.group(1).capitalize() if lat_m else "Unspecified"

        reg_m = _REGION_PATTERN.search(clause)
        region = reg_m.group(1).lower() if reg_m else "unspecified"

        meas_m = _MEASUREMENT_PATTERN.search(clause)
        measurement_val = float(meas_m.group(1)) if meas_m else None
        measurement_unit = meas_m.group(2) if meas_m else None

        ont = map_anatomical_ontology(clause, laterality=laterality)
        entities.append({
            "entity_id": f"ent-{idx + 1}",
            "pathology": match.group(0).lower(),
            "organ_key": ont["organ_key"],
            "canonical_organ_id": ont["canonical_id"],
            "laterality": laterality,
            "anatomical_region": region if region != "unspecified" else (ont["subregion"] or "unspecified"),
            "assertion_status": ctx["assertion_status"],
            "allows_positive_overlay": ctx["allows_positive_overlay"],
            "experiencer": ctx["experiencer"],
            "measurement_value": measurement_val,
            "measurement_unit": measurement_unit,
            "depth": None,   # Never fabricated
            "volume": None,  # Never fabricated
            "source_evidence": clause.strip(),
            "char_start": start,
            "char_end": end,
            "extraction_method": "rule_based_terminology_and_negex",
        })

    return {
        "algorithm_id": "A21",
        "method": "rule_based_terminology_and_negex",
        "trained_ner_weights_used": False,
        "entity_count": len(entities),
        "entities": entities,
    }


# ------------------------------------------------------------------------------
# A24: Landmark-Based Spatial Mapping
# ------------------------------------------------------------------------------
_ILLUSTRATIVE_LANDMARKS: Dict[str, Dict[str, Tuple[float, float, float]]] = {
    "kidney": {
        "upper pole": (0.0, 0.55, 0.0),
        "mid pole": (0.0, 0.0, 0.05),
        "interpolar": (0.0, 0.0, 0.05),
        "lower pole": (0.0, -0.55, 0.0),
        "renal pelvis": (-0.25, 0.0, 0.0),
    },
    "lungs": {
        "upper lobe": (0.0, 0.5, 0.0),
        "middle lobe": (0.15, 0.0, 0.1),
        "lower lobe": (0.0, -0.45, 0.0),
    },
}


def map_finding_to_landmark(
    organ_key: str,
    laterality: str,
    region: str,
    assertion_status: str = "present",
    has_scan_geometry: bool = False,
    scan_centroid_mm: Optional[Tuple[float, float, float]] = None,
) -> Dict[str, Any]:
    """
    A24: Maps verified finding onto illustrative landmark or scan-derived geometry.
    Negated/historical/hypothetical findings never emit active positive pathology markers.
    Unknown location remains None.
    """
    if assertion_status in ("negated", "historical", "hypothetical", "unsupported"):
        return {
            "algorithm_id": "A24",
            "active_marker": False,
            "mapping_mode": "suppressed_by_context",
            "coordinates": None,
            "physical_units": None,
            "reason": f"Finding suppressed because assertion_status='{assertion_status}'.",
        }

    if has_scan_geometry and scan_centroid_mm is not None:
        return {
            "algorithm_id": "A24",
            "active_marker": True,
            "mapping_mode": "scan_derived_geometry",
            "coordinates": [round(float(v), 3) for v in scan_centroid_mm],
            "physical_units": "mm",
            "laterality": laterality,
        }

    org = (organ_key or "unknown").lower()
    reg = (region or "unspecified").lower()
    table = _ILLUSTRATIVE_LANDMARKS.get(org, {})
    base = next((coords for key, coords in table.items() if key in reg), None)
    if base is None:
        return {
            "algorithm_id": "A24",
            "active_marker": False,
            "mapping_mode": "unknown_location",
            "coordinates": None,
            "physical_units": None,
            "reason": "Specific anatomical landmark unknown; no fabricated lesion coordinates generated.",
        }

    x, y, z = base
    if laterality.lower() == "right":
        x = -abs(x) if x != 0 else -0.35
    elif laterality.lower() == "left":
        x = abs(x) if x != 0 else 0.35

    return {
        "algorithm_id": "A24",
        "active_marker": True,
        "mapping_mode": "illustrative_anatomical_region",
        "coordinates": [round(x, 3), round(y, 3), round(z, 3)],
        "physical_units": None,  # Never fabricate mm on illustrative anatomy
        "laterality": laterality,
    }


# ------------------------------------------------------------------------------
# A25: Provenance Graph Mapping
# ------------------------------------------------------------------------------
def build_provenance_record(
    finding_id: str,
    source_id: str,
    case_id: str,
    study_id: Optional[str] = None,
    evidence_passage: str = "",
    char_start: Optional[int] = None,
    char_end: Optional[int] = None,
    page_ref: Optional[str] = None,
    image_ref: Optional[str] = None,
    scan_slice_ref: Optional[int] = None,
    segmentation_id: Optional[str] = None,
    mesh_object_id: Optional[str] = None,
    algorithm_id: str = "A25",
    model_id: Optional[str] = None,
    transformation_history: Optional[Sequence[str]] = None,
    measurement_method: str = "none",
    review_status: str = "pending_review",
    source_is_report_only: bool = False,
) -> Dict[str, Any]:
    """A25: Creates a strict provenance link without inventing slice refs for report-only inputs."""
    safe_slice_ref = None if source_is_report_only else scan_slice_ref
    return {
        "algorithm_id": "A25",
        "finding_id": finding_id,
        "source_id": source_id,
        "case_id": case_id,
        "study_id": study_id,
        "evidence_passage": evidence_passage,
        "char_start": char_start,
        "char_end": char_end,
        "page_ref": page_ref,
        "image_ref": image_ref,
        "scan_slice_ref": safe_slice_ref,
        "segmentation_id": segmentation_id,
        "mesh_object_id": mesh_object_id,
        "executed_algorithm_id": algorithm_id,
        "model_id": model_id,
        "transformation_history": list(transformation_history or []),
        "measurement_method": measurement_method,
        "review_status": review_status,
    }


__all__ = [
    "ANATOMICAL_ONTOLOGY",
    "map_anatomical_ontology",
    "classify_assertion_context",
    "extract_clinical_entities",
    "map_finding_to_landmark",
    "build_provenance_record",
]
