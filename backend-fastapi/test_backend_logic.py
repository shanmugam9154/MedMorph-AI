"""
ANATOX AI — Pure Python 3.11 Unit Tests for Medical AI Adapters, Checkpoint Integrity & Evaluation Pipeline

Runnable directly with stdlib python3 (no pip/pytest required):
    python3 backend-fastapi/test_backend_logic.py
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import model_adapters as ma
import run_validation as rv
from evaluation import compute_auroc_with_ci, verify_no_patient_leakage


class ModelAdapterLogicTests(unittest.TestCase):
    def test_registry_lists_four_honest_adapters(self) -> None:
        statuses = ma.list_all_adapter_statuses()
        self.assertEqual(len(statuses), 4)
        ids = {s["adapter_id"] for s in statuses}
        self.assertEqual(
            ids,
            {
                "torchxrayvision_chest",
                "mura_fracatlas_msk",
                "monai_totalsegmentator_volumetric",
                "kidney_ultrasound_specific",
            },
        )
        for status in statuses:
            self.assertFalse(status["clinically_validated"])
            self.assertFalse(status["packagesInstalled"])
            self.assertFalse(status["installedInRuntime"])
            self.assertFalse(status["loadedInMemory"])
            self.assertFalse(status["successfullyExecuted"])
            self.assertEqual(status["status"], "unavailable")
            self.assertIn("input_dimensions", status)
            self.assertIn("preprocessing_steps", status)
            self.assertIn("output_schema", status)
            self.assertIn("checkpoint_requirements", status)

    def test_checkpoint_integrity_verification(self) -> None:
        spec = ma.MODEL_REGISTRY["mura_fracatlas_msk"]
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            # Write non-ZIP invalid bytes (<1KB too)
            tmp.write(b"not-a-checkpoint")
            bad_path = tmp.name
        try:
            os.environ["FRACATLAS_WEIGHTS_PATH"] = bad_path
            res_small = ma.verify_checkpoint_file(spec)
            self.assertEqual(res_small["checkpointStatus"], "corrupted")
            self.assertFalse(res_small["weightsPresent"])

            # Write >=1KB non-PK bytes -> incompatible_format
            Path(bad_path).write_bytes(b"XX" + b"\x00" * 2048)
            res_fmt = ma.verify_checkpoint_file(spec)
            self.assertEqual(res_fmt["checkpointStatus"], "incompatible_format")
            self.assertFalse(res_fmt["weightsPresent"])

            # Write >=1KB PK archive + matching SHA-256 -> verified
            payload = b"PK\x03\x04" + b"anatox" * 400
            Path(bad_path).write_bytes(payload)
            digest = ma.compute_file_sha256(Path(bad_path))
            os.environ["FRACATLAS_WEIGHTS_PATH_SHA256"] = digest
            res_ok = ma.verify_checkpoint_file(spec)
            self.assertEqual(res_ok["checkpointStatus"], "verified")
            self.assertTrue(res_ok["weightsPresent"])

            # Wrong SHA-256 -> corrupted
            os.environ["FRACATLAS_WEIGHTS_PATH_SHA256"] = "0" * 64
            res_bad_hash = ma.verify_checkpoint_file(spec)
            self.assertEqual(res_bad_hash["checkpointStatus"], "corrupted")
            self.assertFalse(res_bad_hash["weightsPresent"])
        finally:
            os.environ.pop("FRACATLAS_WEIGHTS_PATH", None)
            os.environ.pop("FRACATLAS_WEIGHTS_PATH_SHA256", None)
            Path(bad_path).unlink(missing_ok=True)

    def test_strict_modality_and_organ_routing(self) -> None:
        self.assertEqual(ma.select_adapter("X-ray", "lungs").adapter_id, "torchxrayvision_chest")
        self.assertEqual(ma.select_adapter("X-ray", "wrist").adapter_id, "mura_fracatlas_msk")
        self.assertEqual(ma.select_adapter("X-ray", "bone").adapter_id, "mura_fracatlas_msk")
        self.assertEqual(ma.select_adapter("CT Scan", "kidney").adapter_id, "monai_totalsegmentator_volumetric")
        self.assertEqual(ma.select_adapter("MRI", "brain").adapter_id, "monai_totalsegmentator_volumetric")
        self.assertEqual(ma.select_adapter("Ultrasound", "kidney").adapter_id, "kidney_ultrasound_specific")
        self.assertIsNone(ma.select_adapter("Ultrasound", "lungs"))
        self.assertIsNone(ma.select_adapter("X-ray", "kidney"))
        self.assertIsNone(ma.select_adapter("CT Scan", "unknown"))

    def test_adapter_rejects_mismatch_and_unavailable_runtime(self) -> None:
        chest = ma.ADAPTER_INSTANCES["torchxrayvision_chest"]
        with self.assertRaises(ma.ModalityMismatchError):
            chest.predict(b"fake", modality="Ultrasound", organ_key="kidney")
        with self.assertRaises(ma.AdapterUnavailableError):
            chest.predict(b"fake", modality="X-ray", organ_key="lungs")

        msk = ma.ADAPTER_INSTANCES["mura_fracatlas_msk"]
        with self.assertRaises(ma.AdapterUnavailableError):
            msk.predict(b"fake", modality="X-ray", organ_key="wrist")

        kidney = ma.ADAPTER_INSTANCES["kidney_ultrasound_specific"]
        with self.assertRaises(ma.AdapterUnavailableError):
            kidney.predict(b"fake", modality="Ultrasound", organ_key="kidney")

    def test_voxel_to_world_mm_with_direction_matrix(self) -> None:
        pt = ma.voxel_to_world_mm((2, 3, 4), (10.0, 20.0, 30.0), (0.5, 0.5, 2.0))
        self.assertEqual(pt, (12.0, 21.5, 34.0))

        rot_z = (0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)
        pt_rot = ma.voxel_to_world_mm((1, 4, 2), (10.0, 20.0, 30.0), (1.0, 2.0, 3.0), rot_z)
        self.assertEqual(pt_rot, (2.0, 22.0, 33.0))

    def test_calibration_and_xrv_scaling_stability(self) -> None:
        self.assertAlmostEqual(ma.apply_temperature_scaling(0.0, 1.0), 0.5, places=6)
        self.assertGreater(ma.apply_temperature_scaling(1000.0, 1.0), 0.9999)
        self.assertLess(ma.apply_temperature_scaling(-1000.0, 1.0), 0.0001)
        self.assertEqual(ma._normalize_xrv_range(0.0), -1024.0)
        self.assertEqual(ma._normalize_xrv_range(0.5), 0.0)
        self.assertEqual(ma._normalize_xrv_range(1.0), 1024.0)

    def test_taubin_smoothing_preserves_volume_and_reduces_jaggedness(self) -> None:
        import math

        # Build a watertight icosphere-like subdivided octahedron with alternating voxel-staircase jitter
        verts: list[float] = []
        indices: list[int] = []
        rings = 8
        sectors = 16
        verts.extend([0.0, 10.0, 0.0])  # top pole
        for r in range(1, rings):
            phi = math.pi * r / rings
            for s in range(sectors):
                theta = 2.0 * math.pi * s / sectors
                jitter = 0.65 if ((r + s) % 2 == 0) else -0.65
                rad = 10.0 + jitter
                verts.extend([
                    rad * math.sin(phi) * math.cos(theta),
                    rad * math.cos(phi),
                    rad * math.sin(phi) * math.sin(theta),
                ])
        verts.extend([0.0, -10.0, 0.0])  # bottom pole
        bottom_idx = len(verts) // 3 - 1

        for s in range(sectors):
            ns = (s + 1) % sectors
            indices.extend([0, 1 + ns, 1 + s])
        for r in range(rings - 2):
            row0 = 1 + r * sectors
            row1 = 1 + (r + 1) * sectors
            for s in range(sectors):
                ns = (s + 1) % sectors
                indices.extend([row0 + s, row0 + ns, row1 + ns])
                indices.extend([row0 + s, row1 + ns, row1 + s])
        last_row = 1 + (rings - 2) * sectors
        for s in range(sectors):
            ns = (s + 1) % sectors
            indices.extend([last_row + s, last_row + ns, bottom_idx])

        radii_before = [
            math.sqrt(verts[i] ** 2 + verts[i + 1] ** 2 + verts[i + 2] ** 2)
            for i in range(0, len(verts), 3)
        ]
        mean_before = sum(radii_before) / len(radii_before)
        std_before = math.sqrt(sum((r - mean_before) ** 2 for r in radii_before) / len(radii_before))

        smoothed, normals = ma.taubin_smooth_mesh(verts, indices, iterations=8, lamb=0.45, mu=-0.47)
        self.assertEqual(len(smoothed), len(verts))
        self.assertEqual(len(normals), len(verts))

        radii_after = [
            math.sqrt(smoothed[i] ** 2 + smoothed[i + 1] ** 2 + smoothed[i + 2] ** 2)
            for i in range(0, len(smoothed), 3)
        ]
        mean_after = sum(radii_after) / len(radii_after)
        std_after = math.sqrt(sum((r - mean_after) ** 2 for r in radii_after) / len(radii_after))

        # Roughness variance strictly drops while volume/mean radius stays within 2% (no Laplacian collapse)
        self.assertLess(std_after, std_before * 0.5)
        self.assertLess(abs(mean_after - mean_before) / mean_before, 0.02)

        # Normals are valid unit vectors
        for i in range(0, len(normals), 3):
            mag = math.sqrt(normals[i] ** 2 + normals[i + 1] ** 2 + normals[i + 2] ** 2)
            self.assertAlmostEqual(mag, 1.0, places=2)

        # Empty input safe fallback
        empty_v, empty_n = ma.taubin_smooth_mesh([], [])
        self.assertEqual(empty_v, [])
        self.assertEqual(empty_n, [])


class ValidationPipelineTests(unittest.TestCase):
    def test_patient_leakage_guard_raises(self) -> None:
        with self.assertRaises(ValueError):
            verify_no_patient_leakage(["P1", "P2"], ["P3"], ["P2", "P4"])

    def test_auroc_and_hanley_mcneil_ci(self) -> None:
        auc, ci = compute_auroc_with_ci([1, 1, 0, 0], [0.95, 0.80, 0.30, 0.10])
        self.assertEqual(auc, 1.0)
        self.assertIsNotNone(ci)
        self.assertEqual(ci[1], 1.0)

        # Single-class boundary returns (None, None) rather than crashing
        auc_none, ci_none = compute_auroc_with_ci([1, 1], [0.9, 0.8])
        self.assertIsNone(auc_none)
        self.assertIsNone(ci_none)

    def test_synthetic_manifest_runner_reports_honest_tiers(self) -> None:
        report = rv._run_synthetic_self_test()
        self.assertEqual(report["validationType"], "SYNTHETIC_SOFTWARE_TEST_ONLY")
        self.assertFalse(report["clinicallyValidated"])
        self.assertEqual(report["evidenceTiers"]["4_clinicalValidation"]["status"], "NOT_CONDUCTED")
        self.assertEqual(report["leakageCheck"], "passed")
        self.assertEqual(report["classification"]["auroc"], 1.0)
        self.assertIn("adult", report["subgroups"]["byCohortSubgroup"])


class EGASIFoundationTests(unittest.TestCase):
    def test_all_40_algorithms_registered_and_migrated(self) -> None:
        from egasi import ALGORITHM_REGISTRY, REGISTRY_VERSION, LEGACY_ID_MIGRATION_V1_TO_V2, migrate_algorithm_id
        self.assertEqual(REGISTRY_VERSION, "2.0.0")
        self.assertEqual(len(ALGORITHM_REGISTRY), 40)
        for i in range(1, 41):
            alg_id = f"A{i:02d}"
            self.assertIn(alg_id, ALGORITHM_REGISTRY)
            spec = ALGORITHM_REGISTRY[alg_id]
            self.assertEqual(spec["algorithm_id"], alg_id)
            self.assertIn("engine", spec)
            self.assertIn("status", spec)
            self.assertIn("source_implemented", spec)
            self.assertIn("external_dataset_tested", spec)
        # Canonical A11-A25 engines restored
        self.assertEqual(ALGORITHM_REGISTRY["A11"]["engine_id"], "E3")
        self.assertEqual(ALGORITHM_REGISTRY["A16"]["engine_id"], "E4")
        self.assertEqual(ALGORITHM_REGISTRY["A21"]["engine_id"], "E5")
        # Legacy A11-A25 migrated cleanly to A26-A40
        self.assertEqual(len(LEGACY_ID_MIGRATION_V1_TO_V2), 15)
        self.assertEqual(migrate_algorithm_id("A11", "1.0.0"), "A26")
        self.assertEqual(migrate_algorithm_id("A18", "1.0.0"), "A33")
        self.assertEqual(migrate_algorithm_id("A25", "1.0.0"), "A40")
        self.assertEqual(migrate_algorithm_id("A11", "2.0.0"), "A11")

    def test_coordinate_standardizer_lps_ras(self) -> None:
        from egasi import lps_to_ras
        lps = (10.0, 20.0, 30.0)
        ras = lps_to_ras(lps)
        self.assertEqual(ras, (-10.0, -20.0, 30.0))

    def test_strict_organ_mask_validation(self) -> None:
        from egasi import validate_organ_mask_selection
        self.assertTrue(validate_organ_mask_selection("right kidney", "Right", "right kidney", "Right"))
        self.assertFalse(validate_organ_mask_selection("right kidney", "Right", "liver", "Right"))
        self.assertFalse(validate_organ_mask_selection("right kidney", "Right", "left kidney", "Left"))

    def test_modality_model_router(self) -> None:
        from egasi import ModalityModelRouter
        route_chest = ModalityModelRouter.route("X-ray", "lungs")
        self.assertEqual(route_chest["adapter_id"], "torchxrayvision_chest")
        self.assertTrue(route_chest["supported"])

        route_unsupported = ModalityModelRouter.route("Ultrasound", "lungs")
        self.assertFalse(route_unsupported["supported"])


class EGASIMultimodalFusionTests(unittest.TestCase):
    def setUp(self) -> None:
        from egasi.fusion import (
            CrossAttentionModule,
            MattesRegistrationEngine,
            AnatomicalKnowledgeGraph,
            RuleBasedEvidenceFusionEngine,
            ContradictionDetectionEngine,
            parse_normalized_measurement_mm,
            check_cross_attention_availability,
        )
        self.fusion_engine = RuleBasedEvidenceFusionEngine()
        self.conflict_engine = ContradictionDetectionEngine()
        self.mattes_engine = MattesRegistrationEngine()
        self.parse_size = parse_normalized_measurement_mm
        self.cross_attn_check = check_cross_attention_availability

    def test_case_1_corroborating_sources(self) -> None:
        """Case 1: Report + CT Scan agree on 6 mm right kidney calculus."""
        sources = [
            {
                "source_id": "src-rep",
                "case_id": "CASE-101",
                "modality": "Medical Report",
                "findings": [
                    {
                        "id": "f1",
                        "name": "Renal Calculus",
                        "organKey": "kidney",
                        "laterality": "Right",
                        "locationDescription": "Right kidney lower pole",
                        "regionHint": "Lower pole",
                        "estimatedSize": "6 mm",
                        "evidenceQuote": "Right kidney lower pole shows a 6 mm calculus.",
                    }
                ],
            },
            {
                "source_id": "src-ct",
                "case_id": "CASE-101",
                "modality": "CT Scan",
                "findings": [
                    {
                        "id": "f2",
                        "name": "Kidney Stone",
                        "organKey": "kidney",
                        "laterality": "Right",
                        "locationDescription": "Lower pole of right kidney",
                        "regionHint": "Lower pole",
                        "estimatedSize": "6 mm",
                        "evidenceQuote": "Dense 6 mm calcification in lower pole.",
                    }
                ],
            },
        ]
        res = self.fusion_engine.fuse_sources("CASE-101", sources)
        self.assertTrue(res["success"])
        self.assertEqual(len(res["fused_findings"]), 1)
        fused = res["fused_findings"][0]
        self.assertEqual(fused["evidenceRelationship"], "Corroborated")
        self.assertEqual(set(fused["contributing_source_ids"]), {"src-rep", "src-ct"})
        self.assertEqual(fused["normalized_size_mm"], 6.0)

    def test_case_2_laterality_discrepancy(self) -> None:
        """Case 2: Source 1 reports Right kidney, Source 2 reports Left kidney."""
        sources = [
            {
                "source_id": "src-1",
                "case_id": "CASE-102",
                "modality": "CT Scan",
                "findings": [
                    {
                        "id": "f1",
                        "name": "Renal Calculus",
                        "organKey": "kidney",
                        "laterality": "Right",
                        "locationDescription": "Right kidney",
                    }
                ],
            },
            {
                "source_id": "src-2",
                "case_id": "CASE-102",
                "modality": "Ultrasound",
                "findings": [
                    {
                        "id": "f2",
                        "name": "Renal Calculus",
                        "organKey": "kidney",
                        "laterality": "Left",
                        "locationDescription": "Left kidney",
                    }
                ],
            },
        ]
        conflicts = self.conflict_engine.detect_conflicts("CASE-102", sources)
        lat_conflicts = [c for c in conflicts if c["category"] == "Laterality Discrepancy"]
        self.assertEqual(len(lat_conflicts), 1)
        self.assertEqual(lat_conflicts[0]["severity"], "high")

    def test_case_3_unit_normalization_equality(self) -> None:
        """Case 3: 0.6 cm in report vs 6 mm in scan -> normalized to 6.0 mm, no conflict."""
        self.assertEqual(self.parse_size("0.6 cm"), 6.0)
        self.assertEqual(self.parse_size("6 mm"), 6.0)
        self.assertEqual(self.parse_size("24.5 mm"), 24.5)
        self.assertEqual(self.parse_size("2.45 cm"), 24.5)

        sources = [
            {
                "source_id": "src-1",
                "case_id": "CASE-103",
                "modality": "Medical Report",
                "findings": [
                    {"id": "f1", "name": "Calculus", "organKey": "kidney", "estimatedSize": "0.6 cm"}
                ],
            },
            {
                "source_id": "src-2",
                "case_id": "CASE-103",
                "modality": "CT Scan",
                "findings": [
                    {"id": "f2", "name": "Calculus", "organKey": "kidney", "estimatedSize": "6 mm"}
                ],
            },
        ]
        conflicts = self.conflict_engine.detect_conflicts("CASE-103", sources)
        meas_conflicts = [c for c in conflicts if c["category"] == "Incompatible Measurements"]
        self.assertEqual(len(meas_conflicts), 0)

    def test_case_4_assertion_discrepancy_negation(self) -> None:
        """Case 4: Positive finding vs Explicit negative finding."""
        sources = [
            {
                "source_id": "src-1",
                "case_id": "CASE-104",
                "modality": "Ultrasound",
                "findings": [
                    {"id": "f1", "name": "Renal Calculus", "organKey": "kidney", "laterality": "Right"}
                ],
            },
            {
                "source_id": "src-2",
                "case_id": "CASE-104",
                "modality": "Medical Report",
                "findings": [],
                "negativeFindings": ["No renal calculus or acute nephrolithiasis demonstrated."],
            },
        ]
        conflicts = self.conflict_engine.detect_conflicts("CASE-104", sources)
        assert_conflicts = [c for c in conflicts if c["category"] == "Assertion Discrepancy"]
        self.assertEqual(len(assert_conflicts), 1)
        self.assertEqual(assert_conflicts[0]["severity"], "high")

    def test_case_5_incompatible_cases_rejected(self) -> None:
        """Case 5: Sources with conflicting case IDs are rejected for patient safety."""
        sources = [
            {"source_id": "s1", "case_id": "PATIENT-A", "findings": []},
            {"source_id": "s2", "case_id": "PATIENT-B", "findings": []},
        ]
        res = self.fusion_engine.fuse_sources("PATIENT-A", sources)
        self.assertFalse(res["success"])
        self.assertIn("rejected", res["error"].lower())

    def test_case_6_missing_information_preserved(self) -> None:
        """Case 6: Missing depth and volume are preserved as UNKNOWN, never fabricated."""
        sources = [
            {
                "source_id": "s1",
                "case_id": "CASE-106",
                "modality": "X-ray",
                "findings": [
                    {
                        "id": "f1",
                        "name": "Distal Radius Fracture",
                        "organKey": "wrist",
                        "estimatedSize": "14 mm",
                        "depth": "UNKNOWN",
                        "volume": "UNKNOWN",
                    }
                ],
            }
        ]
        res = self.fusion_engine.fuse_sources("CASE-106", sources)
        self.assertTrue(res["success"])
        fused = res["fused_findings"][0]
        self.assertEqual(fused["depth"], "UNKNOWN")
        self.assertEqual(fused["volume"], "UNKNOWN")

    def test_case_7_temporal_difference_not_contradiction(self) -> None:
        """Case 7: Differences across study dates flagged as temporal evolution, not error."""
        sources = [
            {
                "source_id": "src-baseline",
                "case_id": "CASE-107",
                "modality": "CT Scan",
                "acquisition_date": "2025-01-10",
                "findings": [
                    {"id": "f1", "name": "Calculus", "organKey": "kidney", "estimatedSize": "6 mm"}
                ],
            },
            {
                "source_id": "src-followup",
                "case_id": "CASE-107",
                "modality": "CT Scan",
                "acquisition_date": "2025-08-15",
                "findings": [
                    {"id": "f2", "name": "Calculus", "organKey": "kidney", "estimatedSize": "9 mm"}
                ],
            },
        ]
        conflicts = self.conflict_engine.detect_conflicts("CASE-107", sources)
        temporal = [c for c in conflicts if c["category"] == "Temporal Measurement Difference"]
        self.assertEqual(len(temporal), 1)
        self.assertEqual(temporal[0]["severity"], "moderate")
        self.assertEqual(temporal[0]["review_status"], "acknowledged")

    def test_case_8_knowledge_graph_structure(self) -> None:
        """Case 8: Knowledge Graph encodes PART_OF, LOCATED_IN, SUPPORTED_BY relations."""
        from egasi.fusion import AnatomicalKnowledgeGraph
        kg = AnatomicalKnowledgeGraph("CASE-108")
        kg.populate_from_finding(
            finding_id="f1",
            name="Lower Pole Renal Calculus",
            organ="renal",  # Organ alias
            laterality="Right",
            region="lower pole",
            evidence_text="6 mm non-obstructing calculus in lower calyx",
            source_id="src-1",
        )
        kg_dict = kg.to_dict()
        relations = {e["relation"] for e in kg_dict["edges"]}
        self.assertIn("PART_OF", relations)
        self.assertIn("LOCATED_IN", relations)
        self.assertIn("SUPPORTED_BY", relations)

        # Alias resolution: 'renal' maps to 'kidney'
        findings = kg.query_findings_by_organ("kidney")
        self.assertEqual(len(findings), 1)

    def test_case_9_mattes_registration_and_xray_rejection(self) -> None:
        """Case 9: 2D X-ray to 3D CT rejected; missing SimpleITK/volumes honestly returns success=False."""
        # 2D to 3D rejection
        rej = self.mattes_engine.register_volumes(fixed_modality="X-ray", moving_modality="CT Scan")
        self.assertFalse(rej["success"])
        self.assertEqual(rej["code"], "MODALITY_MISMATCH_2D_3D")

        # Without SimpleITK or real 3D volume paths -> MUST NOT fabricate success=True identity registration
        vol = self.mattes_engine.register_volumes(fixed_modality="CT Scan", moving_modality="MRI")
        self.assertFalse(vol["success"])
        self.assertFalse(vol.get("dependent_comparisons_enabled", True))
        self.assertIn(
            vol["status"],
            {"unavailable_missing_dependency", "unavailable_missing_volumes", "unavailable_missing_backend"},
        )

    def test_case_10_cross_attention_shape_and_transparency(self) -> None:
        """Case 10: Cross-attention runs stable tensor calculation & reports weights required."""
        from egasi.fusion import CrossAttentionModule
        avail = self.cross_attn_check()
        self.assertEqual(avail["status"], "model_weights_required")
        self.assertIn("clinical weights", avail["reason"].lower())

        ca = CrossAttentionModule(d_model=32, n_heads=4)
        queries = [[0.1] * 32, [0.2] * 32]
        keys = [[0.1] * 32, [0.3] * 32, [0.4] * 32]
        values = keys
        out = ca.forward(queries, keys, values)
        self.assertEqual(len(out), 2)
        self.assertEqual(len(out[0]), 32)

    def test_case_11_offline_execution_budget(self) -> None:
        """Case 11: All fusion algorithms execute under 200ms on CPU without GPU or paid APIs."""
        import time
        start = time.monotonic()
        sources = [
            {
                "source_id": "s1",
                "case_id": "CASE-111",
                "modality": "CT",
                "findings": [{"id": "f1", "name": "Calculus", "organKey": "kidney", "estimatedSize": "6 mm"}],
            }
        ]
        self.fusion_engine.fuse_sources("CASE-111", sources)
        self.conflict_engine.detect_conflicts("CASE-111", sources)
        elapsed_ms = (time.monotonic() - start) * 1000
        self.assertLess(elapsed_ms, 200.0)

    def test_case_12_strict_anatomical_poles_not_merged(self) -> None:
        """Case 12: Lower pole vs Upper pole renal calculi remain separate findings."""
        sources = [
            {
                "source_id": "src-1",
                "case_id": "CASE-112",
                "modality": "CT Scan",
                "findings": [
                    {
                        "id": "f-lower",
                        "name": "Renal Calculus",
                        "organKey": "kidney",
                        "laterality": "Right",
                        "regionHint": "lower pole of the right kidney",
                        "locationDescription": "lower pole",
                    },
                    {
                        "id": "f-upper",
                        "name": "Renal Calculus",
                        "organKey": "kidney",
                        "laterality": "Right",
                        "regionHint": "upper pole of the right kidney",
                        "locationDescription": "upper pole",
                    },
                ],
            }
        ]
        res = self.fusion_engine.fuse_sources("CASE-112", sources)
        self.assertTrue(res["success"])
        # Strict boundary preserved: 2 separate findings, NOT merged!
        self.assertEqual(len(res["fused_findings"]), 2)


class EGASIUncertaintyPhase3Tests(unittest.TestCase):
    def test_shannon_entropy_math_a08(self) -> None:
        from egasi.uncertainty import ShannonEntropyEngine
        eng = ShannonEntropyEngine()
        # Deterministic certainty -> entropy ~ 0
        det = eng.compute([1.0, 0.0])
        self.assertEqual(det["executionStatus"], "completed")
        self.assertAlmostEqual(det["meanEntropy"], 0.0, places=4)
        # Uniform binary -> normalized entropy ~ 1
        uni = eng.compute([0.5])
        self.assertAlmostEqual(uni["meanEntropy"], 1.0, places=4)
        # Missing -> unavailable (never fabricated)
        miss = eng.compute(None)
        self.assertEqual(miss["executionStatus"], "unavailable")

    def test_mc_dropout_and_ensembles_no_fabrication_a06_a07_a09_a12_a13_a14(self) -> None:
        from egasi.uncertainty import (
            MonteCarloDropoutEngine,
            DeepEnsemblesEngine,
            TestTimeAugmentationEngine,
            AleatoricUncertaintyEngine,
            EpistemicUncertaintyEngine,
            PredictiveVarianceEngine,
        )
        # Without stochastic passes -> strictly unavailable
        self.assertEqual(MonteCarloDropoutEngine().estimate_from_passes(None)["executionStatus"], "unavailable")
        self.assertEqual(DeepEnsemblesEngine().estimate_from_ensemble(None)["executionStatus"], "unavailable")
        self.assertEqual(TestTimeAugmentationEngine().estimate_from_augmentations(None)["executionStatus"], "unavailable")
        self.assertEqual(EpistemicUncertaintyEngine().estimate(None)["executionStatus"], "unavailable")
        self.assertEqual(PredictiveVarianceEngine().map_variance(None)["executionStatus"], "unavailable")

        # With genuine 3-pass disagreement over 2 points
        passes = [
            [0.85, 0.15],
            [0.45, 0.80],
            [0.65, 0.50],
        ]
        mc = MonteCarloDropoutEngine().estimate_from_passes(passes)
        self.assertEqual(mc["executionStatus"], "completed")
        self.assertGreater(mc["meanVariance"], 0.01)
        self.assertTrue(all(v >= 0.0 for v in mc["epistemicMI"]))

        ens = DeepEnsemblesEngine().estimate_from_ensemble(passes)
        self.assertEqual(ens["executionStatus"], "completed")
        self.assertGreater(ens["meanVariance"], 0.01)

        tta = TestTimeAugmentationEngine().estimate_from_augmentations(passes)
        self.assertEqual(tta["executionStatus"], "completed")

        al = AleatoricUncertaintyEngine().estimate(passes=passes)
        self.assertEqual(al["executionStatus"], "completed")
        ep = EpistemicUncertaintyEngine().estimate(passes=passes)
        self.assertEqual(ep["executionStatus"], "completed")
        pv = PredictiveVarianceEngine().map_variance(passes=passes)
        self.assertEqual(pv["executionStatus"], "completed")

    def test_calibration_and_conformal_a15_a23(self) -> None:
        from egasi.uncertainty import UncertaintyCalibrationEngine, ConformalPredictionEngine
        cal_eng = UncertaintyCalibrationEngine()
        # Missing ground-truth labels -> unknown (honest!)
        miss_cal = cal_eng.analyze([0.9, 0.2], None)
        self.assertEqual(miss_cal["calibrationStatus"], "unknown")
        self.assertEqual(miss_cal["executionStatus"], "unavailable")

        # Paired well-calibrated data (ECE <= 0.08) -> calibrated
        ok_cal = cal_eng.analyze([0.98, 0.96, 0.02, 0.04], [1, 1, 0, 0])
        self.assertEqual(ok_cal["executionStatus"], "completed")
        self.assertEqual(ok_cal["calibrationStatus"], "calibrated")
        self.assertLessEqual(ok_cal["ece"], 0.08)

        # Overconfident uncalibrated data -> uncalibrated
        bad_cal = cal_eng.analyze([0.95, 0.95, 0.95, 0.95], [1, 0, 0, 0])
        self.assertEqual(bad_cal["calibrationStatus"], "uncalibrated")
        self.assertGreater(bad_cal["ece"], 0.08)

        cp = ConformalPredictionEngine()
        miss_cp = cp.predict_set({"Calculus": 0.9}, calibration_nonconformity_scores=None)
        self.assertEqual(miss_cp["coverageStatus"], "uncalibrated_unknown")
        # Even with calibration scores, unverified exchangeability must NOT claim guaranteed coverage
        unex_cp = cp.predict_set(
            {"Calculus": 0.92, "Normal": 0.08},
            calibration_nonconformity_scores=[0.05, 0.12, 0.18, 0.25, 0.40],
            alpha=0.1,
            exchangeability_verified=False,
        )
        self.assertEqual(unex_cp["coverageStatus"], "uncalibrated_unknown")
        ok_cp = cp.predict_set(
            {"Calculus": 0.92, "Normal": 0.08},
            calibration_nonconformity_scores=[0.05, 0.12, 0.18, 0.25, 0.40],
            alpha=0.1,
            exchangeability_verified=True,
        )
        self.assertEqual(ok_cp["coverageStatus"], "guaranteed")
        self.assertIn("Calculus", ok_cp["predictionSet"])

    def test_spatial_rgba_boundary_multiscale_a10_a16_a17_a20(self) -> None:
        from egasi.uncertainty import (
            uncertainty_to_band,
            uncertainty_to_rgba,
            BoundaryUncertaintyEngine,
            MultiScaleUncertaintyEngine,
            VoxelUncertaintyHeatmapEngine,
            UncertaintySegmentationRefinementEngine,
        )
        # Standardized Blue/Yellow/Red/Grey color encoding
        self.assertEqual(uncertainty_to_band(0.15), "low")
        self.assertEqual(uncertainty_to_band(0.50), "intermediate")
        self.assertEqual(uncertainty_to_band(0.85), "high")
        self.assertEqual(uncertainty_to_band(None), "unknown")

        blue = uncertainty_to_rgba(0.1)
        red = uncertainty_to_rgba(0.9)
        grey = uncertainty_to_rgba(None)
        self.assertGreater(blue[2], blue[0])
        self.assertGreater(red[0], red[2])
        self.assertEqual(grey[:3], (128, 128, 128))

        grid_4x4 = [
            0.05, 0.10, 0.85, 0.90,
            0.05, 0.20, 0.80, 0.95,
            0.10, 0.25, 0.75, 0.90,
            0.10, 0.15, 0.85, 0.95,
        ]
        bnd = BoundaryUncertaintyEngine().detect(grid_4x4, 4, 4)
        self.assertEqual(bnd["executionStatus"], "completed")
        self.assertEqual(len(bnd["boundaryGrid"]), 16)

        ms = MultiScaleUncertaintyEngine().analyze(grid_4x4, 4, 4)
        self.assertEqual(ms["executionStatus"], "completed")
        self.assertEqual(len(ms["multiscaleGrid"]), 16)

        hm = VoxelUncertaintyHeatmapEngine().build_heatmap(ms["multiscaleGrid"], 4, 4, mode="multiscale")
        self.assertEqual(hm["executionStatus"], "completed")
        self.assertEqual(hm["heatmapGrid"]["mode"], "multiscale")

        ref = UncertaintySegmentationRefinementEngine().refine(grid_4x4, bnd["boundaryGrid"])
        self.assertEqual(ref["executionStatus"], "completed")

    def test_full_sequential_pipeline_a06_to_a10_and_a26_to_a40_budget_and_honesty(self) -> None:
        import time
        from egasi.uncertainty import run_uncertainty_pipeline

        t0 = time.monotonic()
        grid = [((i % 4) / 3.0) * 0.85 + 0.05 for i in range(16)]
        res = run_uncertainty_pipeline(
            case_id="CASE-U-1",
            selected_algorithm="A10",
            modality="X-ray",
            organ_key="wrist",
            source_type="upload",
            findings=[
                {
                    "id": "f1",
                    "name": "Distal Radius Fracture",
                    "confidence": 72,
                    "locationDescription": "Distal metaphysis of the radius",
                    "locationKnown": True,
                    "estimatedSize": "14 mm",
                    "depth": "Not measurable from 2D projection",
                    "volume": "UNKNOWN",
                    "normalizedCoords": {"x": -0.24, "y": -0.1, "z": 0.04},
                }
            ],
            spatial_prob_grid=grid,
            grid_width=4,
            grid_height=4,
            has_volumetric_3d=False,
        )
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        self.assertTrue(res["success"])
        self.assertEqual(res.get("registryVersion"), "2.0.0")
        self.assertLess(elapsed_ms, 200.0)
        self.assertEqual(len(res["algorithms"]), 20)
        expected_ids = [f"A{n:02d}" for n in range(6, 11)] + [f"A{n:02d}" for n in range(26, 41)]
        for alg_id in expected_ids:
            self.assertIn(alg_id, res["algorithms"])
        # Non-severity guarantee
        self.assertIn("not indicate disease severity", res["xaiSummary"]["nonSeverityNotice"].lower())
        # Without paired labels, calibration must honestly stay unknown
        self.assertEqual(res["calibrationStatus"], "unknown")
        # Live CNN stochastic/ensemble passes absent -> honestly unavailable
        self.assertEqual(res["algorithms"]["A06"]["executionStatus"], "unavailable")
        self.assertEqual(res["algorithms"]["A07"]["executionStatus"], "unavailable")
        # A26 Bayesian, A34 Cross-Modal, A38 Conformal MUST NOT fabricate inputs from Gemini confidence
        self.assertEqual(res["algorithms"]["A26"]["executionStatus"], "unavailable")
        self.assertEqual(res["algorithms"]["A34"]["executionStatus"], "unavailable")
        self.assertEqual(res["algorithms"]["A38"]["executionStatus"], "unavailable")


class EGASIV2AcceptanceCriteriaTests(unittest.TestCase):
    def test_report_only_uncertainty_stays_qualitative_and_unavailable(self) -> None:
        from egasi.uncertainty import run_uncertainty_pipeline
        res = run_uncertainty_pipeline(
            case_id="CASE-REP-ONLY",
            selected_algorithm="A10",
            modality="Medical Report",
            organ_key="kidney",
            source_type="report",
            findings=[
                {
                    "id": "f-rep-1",
                    "name": "Renal Calculus",
                    "confidence": 85,
                    "evidenceStatus": "CONFIRMED IN SOURCE",
                    "locationKnown": True,
                }
            ],
            spatial_prob_grid=None,
            has_volumetric_3d=False,
        )
        self.assertEqual(res["heatmapGrid"]["mode"], "unavailable")
        self.assertIsNone(res["overallUncertaintyScore"])
        fd = res["findingUncertainties"][0]
        self.assertIsNone(fd["uncertaintyScore"])
        self.assertIsNone(fd["evidenceWeight"])
        self.assertIn(fd["qualitativeState"], {"Documented", "Approximate location"})

    def test_ood_has_no_hardcoded_medical_baseline_a37(self) -> None:
        from egasi.uncertainty import OutOfDistributionDetectionEngine
        eng = OutOfDistributionDetectionEngine()
        res = eng.detect(
            modality="CT Scan",
            organ_key="kidney",
            image_stats={"intensity_mean": 0.42, "intensity_std": 0.22, "aspect_ratio": 1.0},
            calibration_valid=True,
        )
        self.assertEqual(res["baselineStatus"], "uncalibrated_no_medical_baseline")
        self.assertIsNone(res["oodScore"])

    def test_cross_modal_fusion_rejects_assumed_modality_variance_a34(self) -> None:
        from egasi.uncertainty import CrossModalUncertaintyFusionEngine
        eng = CrossModalUncertaintyFusionEngine()
        res = eng.fuse([{"modality": "CT Scan", "mean": 0.7}])  # missing variance!
        self.assertEqual(res["executionStatus"], "unavailable")

    def test_totalsegmentator_explicit_mapping_refuses_substitution(self) -> None:
        res_ok = ma.MonaiTotalSegmentatorAdapter.resolve_totalsegmentator_target("kidney", "Right", "total")
        self.assertTrue(res_ok["supported"])
        self.assertEqual(res_ok["file"], "kidney_right.nii.gz")

        res_bad = ma.MonaiTotalSegmentatorAdapter.resolve_totalsegmentator_target("kidney", "Midline", "total")
        self.assertFalse(res_bad["supported"])

    def test_engine3_edt_3_4_5_distance_a11(self) -> None:
        from egasi.spatial import compute_point_distance_mm
        d = compute_point_distance_mm((0.0, 0.0, 0.0), (3.0, 4.0, 0.0))
        self.assertAlmostEqual(d, 5.0, places=6)

    def test_engine3_kdtree_nearest_neighbor_a12(self) -> None:
        from egasi.spatial import KDTreeNearestNeighbor
        tree = KDTreeNearestNeighbor([(0.0, 0.0, 0.0), (10.0, 0.0, 0.0), (3.0, 4.0, 0.0)])
        dist, idx, nearest = tree.query((3.0, 4.1, 0.0))
        self.assertEqual(idx, 2)
        self.assertEqual(nearest, (3.0, 4.0, 0.0))
        self.assertAlmostEqual(dist, 0.1, places=5)

    def test_engine3_sdf_sign_convention_a13(self) -> None:
        from egasi.spatial import evaluate_sdf_point
        center = (0.0, 0.0, 0.0)
        self.assertLess(evaluate_sdf_point((0.0, 0.0, 0.0), center, 5.0), 0.0)
        self.assertAlmostEqual(evaluate_sdf_point((5.0, 0.0, 0.0), center, 5.0), 0.0, places=6)
        self.assertGreater(evaluate_sdf_point((8.0, 0.0, 0.0), center, 5.0), 0.0)

    def test_engine3_bvh_separates_aabb_vs_triangle_intersection_a14(self) -> None:
        from egasi.spatial import MeshBVH
        # Two non-intersecting triangles whose AABBs overlap
        t1 = ((0.0, 0.0, 0.0), (10.0, 0.0, 0.0), (0.0, 10.0, 0.0))
        t2 = ((8.0, 8.0, 0.0), (10.0, 8.0, 0.0), (8.0, 10.0, 0.0))
        bvh1 = MeshBVH([t1])
        bvh2 = MeshBVH([t2])
        res_disjoint = bvh1.intersects_mesh(bvh2)
        self.assertTrue(res_disjoint["aabb_overlap"])
        self.assertFalse(res_disjoint["triangle_intersection"])

        # Crossing triangle
        t3 = ((2.0, 2.0, -5.0), (2.0, 2.0, 5.0), (4.0, 2.0, 0.0))
        res_hit = bvh1.intersects_mesh(MeshBVH([t3]))
        self.assertTrue(res_hit["triangle_intersection"])

    def test_engine3_spatial_graph_blocks_uncalibrated_mm_a15(self) -> None:
        from egasi.spatial import build_spatial_relationship_graph
        structs = [
            {"id": "s1", "points": [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)]},
            {"id": "s2", "points": [(4.0, 4.0, 0.0), (5.0, 4.0, 0.0)]},
        ]
        uncal = build_spatial_relationship_graph(structs, calibrated=False)
        self.assertFalse(uncal["success"])
        self.assertEqual(uncal["status"], "unavailable_uncalibrated_geometry")
        self.assertEqual(uncal["edges"], [])

        cal = build_spatial_relationship_graph(structs, calibrated=True)
        self.assertTrue(cal["success"])
        self.assertGreater(len(cal["edges"]), 0)
        self.assertEqual(cal["edges"][0]["relation"], "NEAR")
        self.assertAlmostEqual(cal["edges"][0]["distance_mm"], 5.0, places=4)

    def test_engine4_hungarian_leaves_unrelated_unmatched_a18(self) -> None:
        from egasi.longitudinal import match_longitudinal_findings
        res = match_longitudinal_findings(
            previous_findings=[
                {"id": "p1", "name": "Calculus", "organKey": "kidney", "laterality": "Right", "centroid_mm": (0.0, 0.0, 0.0)},
                {"id": "p2", "name": "Nodule", "organKey": "lungs", "laterality": "Left", "centroid_mm": (10.0, 10.0, 10.0)},
            ],
            current_findings=[
                {"id": "c1", "name": "Calculus", "organKey": "kidney", "laterality": "Right", "centroid_mm": (1.0, 0.0, 0.0)},
                {"id": "c2", "name": "Calculus", "organKey": "kidney", "laterality": "Left", "centroid_mm": (1.0, 0.0, 0.0)},
            ],
            max_distance_mm=15.0,
        )
        self.assertEqual(len(res["matched"]), 1)
        self.assertEqual(res["matched"][0]["previous_id"], "p1")
        self.assertEqual(res["matched"][0]["current_id"], "c1")
        self.assertEqual(len(res["unmatched_previous"]), 1)
        self.assertEqual(len(res["unmatched_current"]), 1)

    def test_engine4_hausdorff_distance_a19(self) -> None:
        from egasi.longitudinal import compute_hausdorff_distance
        surf_a = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)]
        surf_b = [(0.0, 3.0, 0.0), (1.0, 3.0, 0.0)]
        hd = compute_hausdorff_distance(surf_a, surf_b, calibrated=True)
        self.assertTrue(hd["success"])
        self.assertAlmostEqual(hd["hausdorff_distance_mm"], 3.0, places=5)

    def test_engine4_voxel_volumetry_exact_math_a20(self) -> None:
        from egasi.longitudinal import compute_voxel_volume_comparison
        # Affine diag(2, 1, 1, 1) -> |det| = 2.0 mm^3 per voxel
        affine_2mm3 = [
            2.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ]
        # 100 voxels * 2 mm^3 = 200 mm^3; 125 voxels * 2 mm^3 = 250 mm^3 -> +25%
        res = compute_voxel_volume_comparison(100, 125, affine_2mm3)
        self.assertAlmostEqual(res["previous_volume_mm3"], 200.0, places=6)
        self.assertAlmostEqual(res["current_volume_mm3"], 250.0, places=6)
        self.assertAlmostEqual(res["absolute_change_mm3"], 50.0, places=6)
        self.assertAlmostEqual(res["percentage_change"], 25.0, places=4)

        # Baseline 0 -> percentage_change MUST be None (no division by zero!)
        zero_base = compute_voxel_volume_comparison(0, 50, affine_2mm3)
        self.assertIsNone(zero_base["percentage_change"])

    def test_engine5_negex_blocks_negated_findings_a21_a22(self) -> None:
        from egasi.provenance import classify_assertion_context, map_finding_to_landmark
        text = "No evidence of acute fracture or pneumothorax."
        start = text.index("fracture")
        ctx = classify_assertion_context(text, start, start + len("fracture"))
        self.assertEqual(ctx["assertion_status"], "negated")
        self.assertFalse(ctx["allows_positive_overlay"])

        lm = map_finding_to_landmark(
            organ_key="wrist",
            laterality="Left",
            region="distal radius",
            assertion_status="negated",
        )
        self.assertFalse(lm["active_marker"])

    def test_engine5_ontology_and_provenance_no_fake_slice_a23_a25(self) -> None:
        from egasi.provenance import map_anatomical_ontology, build_provenance_record
        ont = map_anatomical_ontology("right kidney", laterality="Right")
        self.assertTrue(ont["mapped"])
        self.assertIsNotNone(ont["canonical_id"])
        self.assertIsNone(ont["external_ontology_id"])

        prov = build_provenance_record(
            finding_id="f1",
            source_id="rep1",
            case_id="C1",
            evidence_passage="6 mm right renal calculus",
            scan_slice_ref=42,
            source_is_report_only=True,
        )
        self.assertIsNone(prov["scan_slice_ref"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
