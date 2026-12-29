"""
A03 - Anatomical Knowledge Graph
Lightweight, typed graph representing medical cases, anatomical structures, clinical findings,
evidence provenance, and 3D visualization objects without requiring an external graph database.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Set

ORGAN_ALIASES: Dict[str, str] = {
    "renal": "kidney",
    "kidneys": "kidney",
    "hepatic": "liver",
    "pulmonary": "lungs",
    "lung": "lungs",
    "cerebral": "brain",
    "cardiac": "heart",
    "vertebral": "spine",
    "cervical spine": "spine",
    "lumbar spine": "spine",
    "wrist": "wrist",
    "distal radius": "wrist",
    "carpal": "wrist",
    "femur": "bone",
    "long bone": "bone",
}


def normalize_organ_name(name: str) -> str:
    cleaned = (name or "").strip().lower()
    return ORGAN_ALIASES.get(cleaned, cleaned)


class AnatomicalKnowledgeGraph:
    """In-memory typed property graph for clinical findings, evidence, and 3D objects."""

    def __init__(self, case_id: str):
        self.case_id = case_id
        # nodes: id -> { "type": str, "properties": dict }
        self.nodes: Dict[str, Dict[str, Any]] = {}
        # edges: list of { "source": str, "target": str, "relation": str, "properties": dict }
        self.edges: List[Dict[str, Any]] = []

        # Add root Case node
        self.add_node(case_id, "Case", {"case_id": case_id})

    def add_node(self, node_id: str, node_type: str, properties: Optional[Dict[str, Any]] = None) -> None:
        self.nodes[node_id] = {
            "id": node_id,
            "type": node_type,
            "properties": properties or {},
        }

    def add_edge(self, source_id: str, target_id: str, relation: str, properties: Optional[Dict[str, Any]] = None) -> None:
        if source_id not in self.nodes:
            self.add_node(source_id, "Unknown", {})
        if target_id not in self.nodes:
            self.add_node(target_id, "Unknown", {})

        edge = {
            "source": source_id,
            "target": target_id,
            "relation": relation,
            "properties": properties or {},
        }
        self.edges.append(edge)

    def populate_from_finding(
        self,
        finding_id: str,
        name: str,
        organ: str,
        laterality: str,
        region: str,
        evidence_text: str,
        source_id: str,
        measurement: Optional[str] = None,
        mesh_id: Optional[str] = None,
    ) -> None:
        canon_organ = normalize_organ_name(organ)
        organ_node_id = f"organ:{canon_organ}"
        region_node_id = f"region:{canon_organ}:{region.lower()}"
        finding_node_id = f"finding:{finding_id}"
        source_node_id = f"source:{source_id}"

        self.add_node(source_node_id, "MedicalSource", {"source_id": source_id})
        self.add_edge(self.case_id, source_node_id, "CONTAINS_SOURCE")

        self.add_node(organ_node_id, "Organ", {"name": canon_organ})
        self.add_node(region_node_id, "AnatomicalRegion", {"name": region, "organ": canon_organ})
        self.add_edge(region_node_id, organ_node_id, "PART_OF")

        self.add_node(
            finding_node_id,
            "PathologicalFinding",
            {
                "finding_id": finding_id,
                "name": name,
                "laterality": laterality,
                "organ": canon_organ,
                "region": region,
            },
        )
        self.add_edge(finding_node_id, region_node_id, "LOCATED_IN")
        self.add_edge(finding_node_id, source_node_id, "OBSERVED_IN")

        if evidence_text:
            ev_id = f"evidence:{finding_id}"
            self.add_node(ev_id, "EvidenceReference", {"text": evidence_text})
            self.add_edge(finding_node_id, ev_id, "SUPPORTED_BY")

        if measurement and measurement != "UNKNOWN":
            meas_id = f"measurement:{finding_id}"
            self.add_node(meas_id, "DocumentedMeasurement", {"value": measurement})
            self.add_edge(finding_node_id, meas_id, "MEASURED_IN")

        if mesh_id:
            mesh_node_id = f"mesh:{mesh_id}"
            self.add_node(mesh_node_id, "3DMesh", {"mesh_id": mesh_id, "organ": canon_organ})
            self.add_edge(finding_node_id, mesh_node_id, "REPRESENTED_BY")

    def query_findings_by_organ(self, organ: str) -> List[Dict[str, Any]]:
        canon_organ = normalize_organ_name(organ)
        results = []
        for n_id, node in self.nodes.items():
            if node["type"] == "PathologicalFinding":
                if normalize_organ_name(node["properties"].get("organ", "")) == canon_organ:
                    results.append(node)
        return results

    def query_evidence_for_finding(self, finding_id: str) -> List[str]:
        target_f = f"finding:{finding_id}" if not finding_id.startswith("finding:") else finding_id
        evidences: List[str] = []
        for edge in self.edges:
            if edge["source"] == target_f and edge["relation"] == "SUPPORTED_BY":
                target_node = self.nodes.get(edge["target"])
                if target_node and "text" in target_node["properties"]:
                    evidences.append(target_node["properties"]["text"])
        return evidences

    def query_conflicting_findings(self) -> List[Dict[str, Any]]:
        conflicts = []
        for edge in self.edges:
            if edge["relation"] == "CONTRADICTS":
                conflicts.append({
                    "finding_a": edge["source"],
                    "finding_b": edge["target"],
                    "reason": edge["properties"].get("reason", "Unspecified discrepancy"),
                })
        return conflicts

    def to_dict(self) -> Dict[str, Any]:
        return {
            "algorithm_id": "A03",
            "case_id": self.case_id,
            "node_count": len(self.nodes),
            "edge_count": len(self.edges),
            "nodes": list(self.nodes.values()),
            "edges": self.edges,
        }
