"""
EGASI Intelligent Multimodal Fusion Package (Engine 1)
Integrates:
- A01: Cross-Attention Fusion
- A02: Mattes Mutual Information Volumetric Registration
- A03: Anatomical Knowledge Graph
- A04: Rule-Based Evidence Fusion
- A05: Contradiction Detection
"""

from __future__ import annotations

from .cross_attention import CrossAttentionModule, check_cross_attention_availability
from .mattes_mi import MattesRegistrationEngine, check_mattes_registration_availability, compute_discrete_mutual_information
from .knowledge_graph import AnatomicalKnowledgeGraph, normalize_organ_name
from .evidence_fusion import RuleBasedEvidenceFusionEngine, parse_normalized_measurement_mm
from .contradiction_detection import ContradictionDetectionEngine

__all__ = [
    "CrossAttentionModule",
    "check_cross_attention_availability",
    "MattesRegistrationEngine",
    "check_mattes_registration_availability",
    "compute_discrete_mutual_information",
    "AnatomicalKnowledgeGraph",
    "normalize_organ_name",
    "RuleBasedEvidenceFusionEngine",
    "parse_normalized_measurement_mm",
    "ContradictionDetectionEngine",
]
