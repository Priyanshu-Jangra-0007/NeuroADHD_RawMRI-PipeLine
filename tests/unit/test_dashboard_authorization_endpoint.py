"""Unit tests for Dashboard Research Authorization endpoint."""
from __future__ import annotations

import json
from pathlib import Path
import unittest

from scripts.serve_dashboard import DashboardApplication


class TestDashboardAuthorizationEndpoint(unittest.TestCase):
    """Test dashboard authorization endpoint payload and lock invariants."""

    def setUp(self):
        self.app = DashboardApplication()

    def test_authorization_status_locked_invariants(self):
        """Dashboard authorization status must return fail-closed locked governance state."""
        status = self.app.authorization_status()

        self.assertEqual(status["execution_policy"], "STRICTLY_SYNTHETIC_ONLY")
        self.assertEqual(status["authorization_status"], "NOT_AUTHORIZED")
        self.assertFalse(status["real_data_authorized"])
        self.assertEqual(status["badge"], "REAL DATA PROCESSING LOCKED")
        self.assertEqual(status["dataset_id"], "sub-01")
        self.assertEqual(status["dataset_authorization_status"], "PENDING")
        self.assertEqual(status["signature_status"], "MISSING_SIGNATURE")
        self.assertEqual(status["approval_reference_status"], "PENDING_APPROVAL_REFERENCE")
        self.assertIsNone(status["institutional_approval_reference"])
        self.assertEqual(status["expiry_status"], "NO_EXPIRY_DATE")
        self.assertEqual(status["pending_items_count"], 23)
        self.assertEqual(status["total_items_count"], 23)
        self.assertIsInstance(status["blockers"], list)
        self.assertGreater(len(status["blockers"]), 0)
        self.assertTrue(any("pending formal approval" in b for b in status["blockers"]))

    def test_pipeline_verification_endpoint(self):
        """Dashboard verification endpoint must return verified status for synthetic pipeline while real data remains locked."""
        status = self.app.pipeline_verification_status()
        has_failed = any(
            s.get("status") == "FAILED"
            or str(s.get("status", "")).startswith(("FAILED_", "REJECTED_"))
            for s in status["stages"]
        )
        expected_verified = sum(
            1
            for s in status["stages"]
            if s.get("status") not in ("NOT_RUN", "FAILED")
            and not str(s.get("status", "")).startswith(("FAILED_", "REJECTED_"))
        )
        if has_failed:
            expected_status, expected_badge = "FAILED", "SYNTHETIC PIPELINE FAILED"
        elif expected_verified == 0:
            expected_status, expected_badge = "NOT_RUN", "SYNTHETIC PIPELINE NOT_RUN"
        elif expected_verified < 23:
            expected_status, expected_badge = "PARTIAL", "SYNTHETIC PIPELINE PARTIAL"
        else:
            expected_status, expected_badge = "VERIFIED", "SYNTHETIC PIPELINE VERIFIED"
        self.assertEqual(status["status"], expected_status)
        self.assertEqual(status["badge"], expected_badge)
        self.assertEqual(status["slice_timing_badge"], "SLICE-TIMING CORRECTION VERIFIED — SYNTHETIC ONLY")
        self.assertEqual(
            status["susceptibility_distortion_badge"],
            "SUSCEPTIBILITY DISTORTION CORRECTION VERIFIED — SYNTHETIC ONLY",
        )
        self.assertEqual(status["stages_total"], 23)
        self.assertEqual(status["stages_verified"], expected_verified)
        self.assertFalse(status["safety_gate"]["real_data_authorized"])
        self.assertEqual(status["safety_gate"]["execution_policy"], "STRICTLY_SYNTHETIC_ONLY")
        self.assertEqual(status["safety_gate"]["authorization_status"], "NOT_AUTHORIZED")
        self.assertIn("LOCKED", status["safety_gate"]["real_scan_pipeline_status"])
        self.assertEqual(len(status["stages"]), 23)
        self.assertIn("Motion Parameter Estimation", status["stages"][1]["name"])
        self.assertIn("Slice-Timing Correction", status["stages"][2]["name"])
        self.assertIn("Susceptibility Distortion Correction", status["stages"][3]["name"])
        self.assertIn("Defacing", status["stages"][6]["name"])
        self.assertIn("defacing", status)
        self.assertIn("defacing_badge", status)
        self.assertIn("slice_timing", status)
        self.assertEqual(status["slice_timing"]["badge"], "SLICE-TIMING CORRECTION VERIFIED — SYNTHETIC ONLY")
        self.assertIn("NOT_AUTHORIZED", status["slice_timing"]["real_data_authorization_status"])
        self.assertIn("susceptibility_distortion", status)
        self.assertIn("NOT_AUTHORIZED", status["susceptibility_distortion"]["real_data_authorization_status"])
        self.assertEqual(status["parcellation"]["rois"], 200)
        self.assertEqual(status["parcellation"]["edges"], 19900)

    def test_authorization_readiness_endpoint_no_secrets(self):
        """Step 8 readiness payload must show pending statuses and never leak secrets or signatures."""
        status = self.app.authorization_status()
        self.assertIn("evidence_readiness", status)
        readiness = self.app.authorization_readiness_status()
        self.assertEqual(readiness["overall_authorization_state"], "NOT_AUTHORIZED")
        self.assertEqual(readiness["readiness_state"], "PENDING_EVIDENCE")
        self.assertEqual(readiness["display_readiness_state"], "PENDING")
        self.assertEqual(readiness["iec_evidence_status"], "PENDING")
        self.assertEqual(readiness["dataset_dua_status"], "PENDING")
        self.assertEqual(readiness["institutional_authorization_status"], "PENDING")
        self.assertEqual(readiness["privacy_infosec_status"], "PENDING")
        self.assertFalse(readiness["real_data_authorized"])
        self.assertFalse(readiness["readiness_permits_execution"])
        serialized = json.dumps(readiness)
        self.assertNotIn("cryptographic_signature", serialized)
        self.assertNotIn("NEUROADHD_HMAC_KEY", serialized)


if __name__ == "__main__":
    unittest.main()
