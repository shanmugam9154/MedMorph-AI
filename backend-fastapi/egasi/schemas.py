"""
Shared Medical Data Model Schemas for EGASI engines.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class MedicalSource:
    source_id: str
    source_type: str  # e.g., "DICOM", "NIfTI", "Image", "Report"
    modality: str  # e.g., "X-ray", "CT Scan", "MRI", "Ultrasound", "Medical Report"
    study_id: Optional[str] = None
    pseudonymous_case_id: Optional[str] = None
    acquisition_date: Optional[str] = None
    source_metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ClinicalFinding:
    finding_id: str
    organ: str
    laterality: str  # "Left", "Right", "Bilateral", "Midline", "Unspecified"
    anatomical_region: str
    pathology: str
    assertion_status: str  # "present", "suspected", "negated", "historical", "unknown", "unsupported"
    documented_measurements: Dict[str, Any] = field(default_factory=dict)
    source_evidence: str = ""
    evidence_references: List[str] = field(default_factory=list)


@dataclass
class SpatialGeometry:
    geometry_id: str
    associated_structure: str
    mesh_reference: Optional[str] = None
    segmentation_mask_reference: Optional[str] = None
    coordinate_system: str = "LPS"  # "LPS", "RAS", "Voxel", "ThreeJS"
    affine_transformation: List[float] = field(default_factory=lambda: [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1])
    physical_units: str = "mm"
    voxel_spacing: List[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])


@dataclass
class UncertaintyInformation:
    uncertainty_type: str  # e.g., "Monte Carlo Dropout", "Ensemble Variance", "Bounding Box"
    evidence_completeness: float  # 0.0 to 1.0
    prediction_uncertainty: Optional[float] = None
    spatial_uncertainty_reference: Optional[str] = None
    calibration_status: str = "uncalibrated"


@dataclass
class AlgorithmResult:
    algorithm_id: str  # e.g., "A01"
    input_references: List[str] = field(default_factory=list)
    output_references: List[str] = field(default_factory=list)
    execution_status: str = "pending"  # "pending", "executed", "failed", "unavailable"
    model_information: Dict[str, Any] = field(default_factory=dict)
    processing_duration_ms: float = 0.0
    warnings: List[str] = field(default_factory=list)
    limitations: List[str] = field(default_factory=list)


@dataclass
class EvidenceProvenance:
    source_identifier: str
    original_report_text_reference: Optional[str] = None
    page_or_image_reference: Optional[str] = None
    scan_slice_reference: Optional[int] = None
    segmentation_label: Optional[str] = None
    related_finding: Optional[str] = None
    related_3d_object: Optional[str] = None
    transformation_history: List[str] = field(default_factory=list)
