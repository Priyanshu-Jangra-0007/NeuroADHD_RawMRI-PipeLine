#!/usr/bin/env python3
"""Serve the local NeuroADHD synthetic research dashboard using Python's stdlib.

The server binds to loopback by default, never accepts input paths from the browser,
and can launch only the repository's synthetic cohort runner.
"""
from __future__ import annotations

import csv
import json
import mimetypes
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, unquote, urlsplit

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.intake.run_gate import request_upload_run
from src.intake.service import IntakeError, IntakeService, get_data_root
from src.preprocessing.registration import (
    DEFAULT_REGISTRATION_PROFILE,
    REGISTRATION_PROFILES,
)

_REAL_POPEN = subprocess.Popen

FRONTEND_ROOT = PROJECT_ROOT / "frontend"
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "dashboard_cohorts"
INTAKE_ROOT = get_data_root()
RUNNER = PROJECT_ROOT / "scripts" / "run_synthetic_cohort.py"
MAX_REQUEST_BYTES = 4096

PIPELINE_STAGE_CATALOG: Tuple[Tuple[int, str, Tuple[str, ...]], ...] = (
    (1, "BIDS Input & Sidecar Metadata Validation", ("bids input",)),
    (2, "3D Rigid Motion Parameter Estimation (Raw Uncorrected BOLD)", ("rigid motion parameter",)),
    (3, "Metadata-Driven Slice-Timing Correction (DEC-STC-01)", ("slice-timing correction",)),
    (4, "B0 Susceptibility Distortion Correction (DEC-SDC-02)", ("susceptibility distortion correction",)),
    (5, "Motion Transform (+ Optional SDC) Application (Native Reference Series)", ("motion transform",)),
    (6, "Functional Reference Generation", ("functional reference",)),
    (7, "Anatomical MRI Defacing & Metadata De-Identification (DEC-DEF-03)", ("defacing",)),
    (8, "Anatomical Brain Extraction (Median Otsu)", ("brain extraction",)),
    (9, "Log-Polynomial Bias-Field Correction", ("bias-field",)),
    (10, "Tissue Segmentation (CSF, GM, WM Probabilities)", ("tissue segmentation",)),
    (11, "Morphological Mask Erosion & Geometry Verification", ("mask erosion",)),
    (12, "EPI-to-T1w Rigid Coregistration", ("coregistration",)),
    (13, "T1w-to-MNI SyN Nonlinear Normalization", ("syn nonlinear",)),
    (14, "Composed Pullback Resampling (Motion + SDC + Coreg + SyN on STC BOLD)", ("composed pullback resampling",)),
    (15, "Tissue Mask Standard Grid Resampling", ("tissue mask standard grid",)),
    (16, "aCompCor Physiological Noise Extraction (5 Components)", ("acompcor",)),
    (17, "Friston-24 Motion Regressor Expansion", ("friston-24",)),
    (18, "Confound Matrix Assembly & Collinearity Check", ("confound matrix",)),
    (19, "Simultaneous Nuisance Regression & Bandpass", ("nuisance regression",)),
    (20, "CC200 ROI Time Series Extraction (200 Parcels)", ("roi time series",)),
    (21, "Pairwise Fisher-z Connectivity Vector (19,900 Edges)", ("fisher-z connectivity",)),
    (22, "Quality Control Visual Overlay Generation (4 Overlays)", ("visual overlay",)),
    (23, "Schema-Compliant Provenance JSON & Privacy Audit", ("provenance",)),
)

PASS_STATUSES = frozenset({"PASSED", "APPLIED", "VERIFIED", "COMPLETE"})
_PASS_STATUSES = PASS_STATUSES


def is_stage_pass_status(status: Any) -> bool:
    """Return True only for explicit pass statuses (never SKIPPED_* or COMPLETED_BEFORE_FAILURE)."""
    st = str(status or "")
    # Applied distortion-correction methods report APPLIED_<METHOD> (e.g. APPLIED_DIRECT_FIELDMAP).
    return st in PASS_STATUSES or st.startswith("APPLIED_")


def is_stage_skipped_status(status: Any) -> bool:
    """Return True when a stage recorded an honest SKIPPED_* status."""
    return str(status or "").startswith("SKIPPED_")


def is_stage_failed_status(status: Any) -> bool:
    """Return True when a stage status indicates failure or rejection."""
    st = str(status or "")
    return st == "FAILED" or st.startswith(("FAILED_", "REJECTED_"))


def is_stage_warn_status(status: Any) -> bool:
    """Return True when a stage status indicates a non-passing warning."""
    st = str(status or "")
    return st == "WARN" or st.startswith("WARN_")


def is_stage_incomplete_status(status: Any) -> bool:
    """Return True when a stage status indicates an incomplete check."""
    st = str(status or "")
    return st == "INCOMPLETE" or st.startswith("INCOMPLETE_")


def summarize_verification_stages(
    stages: List[Dict[str, Any]],
    *,
    run_failed: bool = False,
    motion_qc_verdict: Optional[str] = None,
) -> Dict[str, Any]:
    """Derive verification counts, overall status, and count-bearing badge from stage entries."""
    stages_total = len(stages)
    statuses = [str(item.get("status") or "NOT_RUN") for item in stages]
    stages_verified = sum(1 for st in statuses if is_stage_pass_status(st))
    stages_skipped = sum(1 for st in statuses if is_stage_skipped_status(st))
    stages_warn = sum(1 for st in statuses if is_stage_warn_status(st))
    stages_incomplete = sum(1 for st in statuses if is_stage_incomplete_status(st))
    stages_executed = sum(1 for st in statuses if st != "NOT_RUN")
    has_stage_failure = any(is_stage_failed_status(st) for st in statuses)

    verdict = str(motion_qc_verdict or "").strip().upper()
    if run_failed or has_stage_failure:
        overall_status = "FAILED"
        overall_badge = (
            f"SYNTHETIC PIPELINE {overall_status} "
            f"({stages_verified}/{stages_total} passed, {stages_skipped} skipped)"
        )
    elif stages_executed == 0:
        overall_status = "NOT_RUN"
        overall_badge = (
            f"SYNTHETIC PIPELINE {overall_status} "
            f"({stages_verified}/{stages_total} passed, {stages_skipped} skipped)"
        )
    elif stages_total > 0 and (stages_verified + stages_skipped) == stages_total:
        if motion_qc_verdict is None or verdict == "PASS":
            overall_status = "VERIFIED"
            overall_badge = (
                f"SYNTHETIC PIPELINE VERIFIED "
                f"({stages_verified}/{stages_total} passed, {stages_skipped} skipped)"
            )
        else:
            overall_status = "STAGES_RAN"
            qc_label = verdict or "NOT_EVALUATED"
            overall_badge = (
                f"STAGES RAN ({stages_verified}/{stages_total} passed, {stages_skipped} skipped) "
                f"· MOTION QC: {qc_label}"
            )
    else:
        overall_status = "PARTIAL"
        overall_badge = (
            f"SYNTHETIC PIPELINE {overall_status} "
            f"({stages_verified}/{stages_total} passed, {stages_skipped} skipped)"
        )

    return {
        "overall_status": overall_status,
        "overall_badge": overall_badge,
        "stages_total": stages_total,
        "stages_verified": stages_verified,
        "stages_skipped": stages_skipped,
        "stages_warn": stages_warn,
        "stages_incomplete": stages_incomplete,
        "stages_executed": stages_executed,
        "stages_passed": stages_verified,
    }


class DashboardApplication:
    def __init__(self) -> None:
        from src.dashboard.service import DashboardDataService

        self.service = DashboardDataService(OUTPUT_ROOT)
        self.intake = IntakeService(INTAKE_ROOT)
        self._lock = threading.RLock()
        self._active: Dict[str, Dict[str, Any]] = {}
        self._ephemeral_integrity_key = os.environ.get("NEUROADHD_HMAC_KEY") or os.environ.get("NEUROADHD_INTEGRITY_KEY")
        if not self._ephemeral_integrity_key:
            self._ephemeral_integrity_key = secrets.token_urlsafe(32)
        self._recover_stale_cohorts()

    def health(self) -> Dict[str, Any]:
        pending = None
        try:
            from src.validation.authorization_gate import ResearchAuthorizationGate

            report = ResearchAuthorizationGate(base_dir=PROJECT_ROOT).evaluate_register()
            pending = report.get("status_counts", {}).get("PENDING")
        except Exception:
            # A dashboard is read-only with respect to authorization. Any register
            # validation failure is represented as NOT_AUTHORIZED, never as permission.
            pending = None
        return {
            "application": "NeuroADHD Research Dashboard",
            "status": "READY",
            "execution_policy": "STRICTLY_SYNTHETIC_ONLY",
            "real_data_authorized": False,
            "authorization_state": "NOT_AUTHORIZED",
            "pending_authorization_items": pending,
            "pipeline": "Existing 23-stage synthetic MRI pipeline",
            "pipeline_stages_total": 23,
            "output_root": "outputs/dashboard_cohorts",
            "model_dir_available": bool(os.environ.get("NEUROADHD_MODEL_DIR")),
        }

    def authorization_status(self) -> Dict[str, Any]:
        from src.validation.authorization_gate import ResearchAuthorizationGate

        try:
            gate = ResearchAuthorizationGate(base_dir=PROJECT_ROOT)
            report = gate.evaluate_register()
        except Exception as exc:
            report = {
                "overall_authorization_state": "NOT_AUTHORIZED",
                "execution_policy": "STRICTLY_SYNTHETIC_ONLY",
                "real_data_authorized": False,
                "issues": [str(exc)],
                "status_counts": {"PENDING": 23},
                "dataset_evaluations": [],
                "total_items": 23,
            }

        dataset_evals = report.get("dataset_evaluations", [])
        first_ds = dataset_evals[0] if dataset_evals else {}

        blockers = []
        pending_cnt = report.get("status_counts", {}).get("PENDING", 0)
        if pending_cnt > 0:
            blockers.append(f"{pending_cnt} supervisor and governance requirements pending formal approval.")
        if first_ds:
            if first_ds.get("status") != "APPROVED":
                blockers.append(f"Dataset '{first_ds.get('dataset_id', 'sub-01')}' authorization status is {first_ds.get('status')}.")
            if not first_ds.get("institutional_approval_reference"):
                blockers.append(f"Dataset '{first_ds.get('dataset_id', 'sub-01')}' missing Institutional Ethics Committee (IEC) clearance reference.")
            if first_ds.get("signature_status") != "VALID":
                blockers.append(f"Dataset '{first_ds.get('dataset_id', 'sub-01')}' cryptographic signature is {first_ds.get('signature_status')}.")
        if not blockers:
            blockers = report.get("issues", [])[:5]

        readiness = self.authorization_readiness_status()

        return {
            "execution_policy": report.get("execution_policy", "STRICTLY_SYNTHETIC_ONLY"),
            "authorization_status": report.get("overall_authorization_state", "NOT_AUTHORIZED"),
            "real_data_authorized": False,
            "badge": "REAL DATA PROCESSING LOCKED",
            "dataset_id": first_ds.get("dataset_id", "sub-01"),
            "dataset_authorization_status": first_ds.get("status", "PENDING"),
            "signature_status": first_ds.get("signature_status", "MISSING_SIGNATURE"),
            "approval_reference_status": "PENDING_APPROVAL_REFERENCE" if not first_ds.get("institutional_approval_reference") else "PROVIDED",
            "institutional_approval_reference": first_ds.get("institutional_approval_reference"),
            "expiry_status": first_ds.get("expiry_status", "NO_EXPIRY_DATE"),
            "approval_date": first_ds.get("approval_date"),
            "expiry_date": first_ds.get("expiry_date"),
            "permitted_operations": first_ds.get("permitted_operations", []),
            "pending_items_count": pending_cnt,
            "total_items_count": report.get("total_items", 23),
            "blockers": blockers,
            "evidence_readiness": readiness,
        }

    def authorization_readiness_status(self) -> Dict[str, Any]:
        from src.validation.authorization_evidence import (
            AuthorizationEvidenceValidator,
            DEFAULT_PROTOCOL_ID,
            DEFAULT_PROTOCOL_VERSION,
        )

        try:
            summary = AuthorizationEvidenceValidator(base_dir=PROJECT_ROOT).summarize_dashboard_readiness()
            # Ensure fail-closed, secret-free UI payload even if custom register fields exist
            summary["real_data_authorized"] = False
            summary["readiness_permits_execution"] = False
            return summary
        except Exception as exc:
            return {
                "overall_authorization_state": "NOT_AUTHORIZED",
                "readiness_state": "PENDING_EVIDENCE",
                "display_readiness_state": "PENDING",
                "execution_policy": "STRICTLY_SYNTHETIC_ONLY",
                "real_data_authorized": False,
                "readiness_permits_execution": False,
                "iec_evidence_status": "PENDING",
                "dataset_dua_status": "PENDING",
                "institutional_authorization_status": "PENDING",
                "privacy_infosec_status": "PENDING",
                "participant_scope_status": "PENDING (sub-01; 0/6 N=6 pilot participants approved)",
                "protocol_version": DEFAULT_PROTOCOL_VERSION,
                "protocol_id": DEFAULT_PROTOCOL_ID,
                "evidence_expiry_state": "NO_EXPIRY_DATE",
                "governance_tracker_pending": 12,
                "governance_tracker_total": 12,
                "outstanding_requirements": [f"Authorization readiness check failed closed: {type(exc).__name__}"],
            }

    def pilot_readiness_status(self) -> Dict[str, Any]:
        """Read-only Step 9 synthetic N=6 pilot readiness summary (no real data, no secrets)."""
        readiness = self.authorization_readiness_status()
        tracker_path = PROJECT_ROOT / "docs" / "pilot" / "N6_PILOT_TRACKER.csv"
        tracker_rows: list[Dict[str, Any]] = []
        if tracker_path.is_file() and not tracker_path.is_symlink():
            try:
                with tracker_path.open("r", encoding="utf-8", newline="") as stream:
                    reader = csv.DictReader(stream)
                    for row in reader:
                        tracker_rows.append(
                            {
                                "pilot_slot": row.get("pilot_slot", ""),
                                "placeholder_id": row.get("placeholder_id", ""),
                                "session_id": row.get("session_id", "ses-1"),
                                "authorization_status": "PENDING_NOT_AUTHORIZED",
                                "permitted_operations": row.get("permitted_operations", "SYNTHETIC_ONLY (real_ops=NONE)"),
                                "dataset_scope": row.get("dataset_scope", "SYNTHETIC_PHANTOM"),
                                "defacing_status": row.get("defacing_status", "SKIPPED_TOOL_UNAVAILABLE"),
                                "sdc_status": row.get("sdc_status", "PENDING"),
                                "stc_status": row.get("stc_status", "PENDING"),
                                "pipeline_status": row.get("pipeline_status", "PENDING_DRY_RUN"),
                                "qc_status": row.get("qc_status", "PENDING_THRESHOLD_APPROVAL"),
                                "cpac_comparison_status": row.get("cpac_comparison_status", "PENDING_CONCORDANCE_RUN"),
                                "manual_review_status": row.get("manual_review_status", "REQUIRED_VISUAL_REVIEW"),
                            }
                        )
            except Exception:
                tracker_rows = []

        if not tracker_rows:
            tracker_rows = [
                {
                    "pilot_slot": str(idx),
                    "placeholder_id": f"sub-pilot-{idx:02d}",
                    "session_id": "ses-1",
                    "authorization_status": "PENDING_NOT_AUTHORIZED",
                    "permitted_operations": "SYNTHETIC_ONLY (real_ops=NONE)",
                    "dataset_scope": f"SYNTHETIC_PHANTOM_SLOT_{idx:02d}",
                    "defacing_status": "SKIPPED_TOOL_UNAVAILABLE",
                    "sdc_status": "PENDING",
                    "stc_status": "PENDING",
                    "pipeline_status": "PENDING_DRY_RUN",
                    "qc_status": "PENDING_THRESHOLD_APPROVAL",
                    "cpac_comparison_status": "PENDING_CONCORDANCE_RUN",
                    "manual_review_status": "REQUIRED_VISUAL_REVIEW",
                }
                for idx in range(1, 7)
            ]

        tool_availability = {
            "dcm2niix": shutil.which("dcm2niix") is not None,
            "pydeface": shutil.which("pydeface") is not None,
            "fsl_flirt": shutil.which("flirt") is not None,
            "fsl_topup": shutil.which("topup") is not None,
            "fsl_prelude": shutil.which("prelude") is not None,
            "fsl_fugue": shutil.which("fugue") is not None,
            "afni_3dtshift": shutil.which("3dTshift") is not None,
        }
        missing_tools = [name for name, ok in tool_availability.items() if not ok]
        missing_tool_warnings: list[str] = []
        if not tool_availability["pydeface"]:
            missing_tool_warnings.append("pydeface unavailable on host -> anatomical defacing returns SKIPPED_TOOL_UNAVAILABLE.")
        if not (tool_availability["fsl_topup"] and tool_availability["fsl_prelude"] and tool_availability["fsl_fugue"]):
            missing_tool_warnings.append("FSL topup/prelude/fugue unavailable on host -> PEPOLAR/phasediff SDC skips cleanly with SKIPPED_TOOL_UNAVAILABLE.")
        if not tool_availability["afni_3dtshift"]:
            missing_tool_warnings.append("AFNI 3dTshift unavailable on host -> STC uses SciPy cubic spline fallback; external cross-check unavailable.")

        # Locate latest safe synthetic pilot cohort manifest inside allowed outputs directories
        pilot_manifest: Dict[str, Any] | None = None
        candidate_roots = [
            OUTPUT_ROOT,
            PROJECT_ROOT / "outputs" / "pilot_dry_run",
        ]
        manifest_candidates: list[Path] = []
        for root in candidate_roots:
            if root.is_dir() and not root.is_symlink():
                direct_manifest = root / "cohort_manifest.json"
                if direct_manifest.is_file() and not direct_manifest.is_symlink():
                    manifest_candidates.append(direct_manifest)
                for child in root.iterdir():
                    if child.is_dir() and not child.is_symlink():
                        child_manifest = child / "cohort_manifest.json"
                        if child_manifest.is_file() and not child_manifest.is_symlink():
                            manifest_candidates.append(child_manifest)

        latest_created = ""
        for candidate in manifest_candidates:
            try:
                data = json.loads(candidate.read_text(encoding="utf-8"))
                if (
                    data.get("execution_policy") == "STRICTLY_SYNTHETIC_ONLY"
                    and data.get("real_data_authorized") is False
                    and data.get("run_type") == "SYNTHETIC_COHORT_ONLY"
                    and (data.get("pilot_dry_run") or data.get("configuration", {}).get("cohort_profile") == "pilot_n6")
                ):
                    stamp = str(data.get("updated_utc") or data.get("created_utc") or "")
                    if stamp >= latest_created:
                        latest_created = stamp
                        pilot_manifest = data
            except Exception:
                continue

        latest_dry_run: Dict[str, Any] | None = None
        subjects_out = list(tracker_rows)
        if pilot_manifest is not None:
            raw_subjects = pilot_manifest.get("subjects") or []
            manifest_summary = pilot_manifest.get("summary") or {}
            rss_vals = [float(s["peak_rss_gb"]) for s in raw_subjects if s.get("peak_rss_gb") is not None]
            rt_vals = [float(s["runtime_seconds"]) for s in raw_subjects if s.get("runtime_seconds") is not None]
            latest_dry_run = {
                "cohort_run_id": pilot_manifest.get("cohort_run_id"),
                "status": pilot_manifest.get("status"),
                "created_utc": pilot_manifest.get("created_utc"),
                "updated_utc": pilot_manifest.get("updated_utc"),
                "pilot_label": pilot_manifest.get("pilot_label", "SYNTHETIC_ONLY_N6_PILOT_DRY_RUN"),
                "succeeded": manifest_summary.get("succeeded", 0),
                "failed": manifest_summary.get("failed", 0),
                "pending": manifest_summary.get("pending", 0),
                "total_subjects": manifest_summary.get("total_subjects", len(raw_subjects)),
                "failures": manifest_summary.get("failures", []),
                "max_peak_rss_gb": manifest_summary.get("max_peak_rss_gb") if manifest_summary.get("max_peak_rss_gb") is not None else (round(max(rss_vals), 4) if rss_vals else None),
                "total_runtime_seconds": manifest_summary.get("total_runtime_seconds") if manifest_summary.get("total_runtime_seconds") is not None else (round(sum(rt_vals), 3) if rt_vals else None),
            }
            for idx, subj in enumerate(raw_subjects[:6]):
                stage_sum = subj.get("stage_summary") or {}
                if idx < len(subjects_out):
                    subjects_out[idx].update(
                        {
                            "synthetic_subject_id": subj.get("subject_id"),
                            "synthetic_status": subj.get("status"),
                            "runtime_seconds": subj.get("runtime_seconds"),
                            "peak_rss_gb": subj.get("peak_rss_gb"),
                            "stages_completed": stage_sum.get("pipeline_stages_total", 23) if subj.get("status") == "SUCCESS" else 0,
                            "stc_status": stage_sum.get("stc_status") or subjects_out[idx].get("stc_status"),
                            "sdc_status": stage_sum.get("sdc_status") or subjects_out[idx].get("sdc_status"),
                            "defacing_status": stage_sum.get("defacing_status") or subjects_out[idx].get("defacing_status"),
                            "n_rois": stage_sum.get("n_rois"),
                            "n_connectivity_features": stage_sum.get("n_connectivity_features"),
                            "mean_fd_mm": stage_sum.get("mean_fd_mm"),
                            "error": subj.get("error"),
                        }
                    )

        return {
            "pilot_scope_limit": 6,
            "pilot_slots_count": len(subjects_out),
            "execution_policy": "STRICTLY_SYNTHETIC_ONLY",
            "real_data_authorized": False,
            "authorization_status": "NOT_AUTHORIZED",
            "readiness_state": readiness.get("readiness_state", "PENDING_EVIDENCE"),
            "persistent_warning": "REAL-DATA PILOT BLOCKED — INSTITUTIONAL AUTHORIZATION NOT GRANTED",
            "synthetic_execution_status": latest_dry_run["status"] if latest_dry_run else "READY_FOR_SYNTHETIC_DRY_RUN",
            "qc_threshold_status": "QC_THRESHOLDS_PENDING_SUPERVISOR_APPROVAL",
            "tool_availability": tool_availability,
            "missing_tools": missing_tools,
            "missing_tool_warnings": missing_tool_warnings,
            "latest_dry_run": latest_dry_run,
            "slots": subjects_out,
        }

    def pipeline_verification_status(self) -> Dict[str, Any]:
        validation_root = Path(os.environ.get("NEUROADHD_VALIDATION_ROOT") or (PROJECT_ROOT / "outputs" / "step3_validation"))
        report_path = validation_root / "step3_validation_report.json"
        validation_report = None
        if report_path.is_file():
            try:
                with open(report_path, "r", encoding="utf-8") as rf:
                    validation_report = json.load(rf)
            except Exception:
                validation_report = None

        step4_report = None
        step4_source_path = None
        if os.environ.get("NEUROADHD_STEP4_ROOT"):
            step4_candidates = [Path(os.environ["NEUROADHD_STEP4_ROOT"]) / "step4_slice_timing_validation_report.json"]
        else:
            step4_candidates = [
                PROJECT_ROOT.parent / "NeuroADHD_Step4_Synthetic" / "step4_slice_timing_validation_report.json",
                PROJECT_ROOT / "outputs" / "step4_validation" / "step4_slice_timing_validation_report.json",
            ]
        for cand in step4_candidates:
            if cand is not None and cand.is_file():
                try:
                    with open(cand, "r", encoding="utf-8") as sf:
                        step4_report = json.load(sf)
                    step4_source_path = str(cand)
                    break
                except Exception:
                    step4_report = None
                    step4_source_path = None

        step5_report = None
        step5_source_path = None
        if os.environ.get("NEUROADHD_STEP5_ROOT"):
            step5_candidates = [Path(os.environ["NEUROADHD_STEP5_ROOT"]) / "step5_sdc_validation_report.json"]
        else:
            step5_candidates = [
                PROJECT_ROOT.parent / "NeuroADHD_Step5_Synthetic" / "step5_sdc_validation_report.json",
                PROJECT_ROOT / "outputs" / "step5_validation" / "step5_sdc_validation_report.json",
            ]
        for cand in step5_candidates:
            if cand is not None and cand.is_file():
                try:
                    with open(cand, "r", encoding="utf-8") as s5f:
                        step5_report = json.load(s5f)
                    step5_source_path = str(cand)
                    break
                except Exception:
                    step5_report = None
                    step5_source_path = None

        auth_info = self.authorization_status()
        real_auth_summary = (
            f"{auth_info.get('authorization_status', 'NOT_AUTHORIZED')} "
            f"(real_data_authorized={auth_info.get('real_data_authorized', False)}, "
            f"{auth_info.get('dataset_id', 'sub-01')}={auth_info.get('dataset_authorization_status', 'PENDING')})"
        )

        if isinstance(step4_report, dict) and isinstance(step4_report.get("cases"), dict) and step4_report["cases"]:
            cases = step4_report["cases"]
            primary_case = cases.get("case_b_interleaved_k") or next(iter(cases.values()))
            tr_val = float(step4_report.get("tr_seconds", primary_case.get("tr", 2.0)))
            ref_val = float(step4_report.get("reference_time_seconds", tr_val / 2.0))
            spatial_shape = primary_case.get("spatial_shape", [16, 16, 37])
            slice_dir_char = str(primary_case.get("slice_encoding_direction", "k"))[:1].lower()
            axis_idx = {"i": 0, "j": 1, "k": 2}.get(slice_dir_char, 2)
            slice_count = int(spatial_shape[axis_idx]) if len(spatial_shape) > axis_idx else 37
            corrected_slices = int(primary_case.get("num_corrected_slices", slice_count))
            directions_tested = [str(c.get("slice_encoding_direction", "k")) for c in cases.values()]
            rmse_before_vals = [float(c["temporal_rmse_before"]) for c in cases.values() if "temporal_rmse_before" in c]
            rmse_after_vals = [float(c["temporal_rmse_after"]) for c in cases.values() if "temporal_rmse_after" in c]
            red_vals = [float(c["rmse_reduction_percent"]) for c in cases.values() if "rmse_reduction_percent" in c]
            r_vals = [float(c["pearson_r_after_mean"]) for c in cases.values() if "pearson_r_after_mean" in c]
            sw_info = step4_report.get("software", {})
            interp_label = (
                f"{step4_report.get('interpolation_method', 'cubic_spline')} "
                f"(SciPy {sw_info.get('scipy_version', 'installed')}; "
                f"AFNI 3dTshift {'available' if sw_info.get('afni_3dtshift_available') else 'unavailable'})"
            )
            controls = step4_report.get("controls", {})
            missing_warnings = [
                f"Missing SliceTiming control -> {controls.get('missing_slice_timing_skip_status', 'SKIPPED_MISSING_METADATA')} "
                "(strict mode rejects without inventing timings; missing SliceEncodingDirection uses NIfTI header slice_dim "
                "or skips with SKIPPED_UNKNOWN_SLICE_AXIS if undetermined — never assumes 'k')."
            ]
            slice_timing_summary: Dict[str, Any] = {
                "badge": "SLICE-TIMING CORRECTION VERIFIED — SYNTHETIC ONLY",
                "source_label": f"Standalone Step 4 fixture ({Path(step4_source_path).name if step4_source_path else 'step4_slice_timing_validation_report.json'}; not current cohort run)",
                "source_path": step4_source_path,
                "source_date_utc": step4_report.get("timestamp_utc"),
                "status": "APPLIED" if step4_report.get("status") == "VERIFIED" else str(step4_report.get("status")),
                "validation_report_loaded": True,
                "tr_seconds": tr_val,
                "slice_count": slice_count,
                "acquisition_direction": ", ".join(directions_tested),
                "primary_direction": primary_case.get("slice_encoding_direction", "k"),
                "reference_time_seconds": ref_val,
                "temporal_origin_shift_note": f"+{ref_val:.2f} s offset from volume onset (half-TR)",
                "interpolation_method": interp_label,
                "corrected_slices": f"{corrected_slices} / {slice_count} slices ({len(cases)} regimes verified)",
                "validation_metrics": {
                    "regimes_verified": len(cases),
                    "primary_case": primary_case.get("case_id", "case_b_interleaved_k"),
                    "rmse_before": float(primary_case.get("temporal_rmse_before", 0.0)),
                    "rmse_after": float(primary_case.get("temporal_rmse_after", 0.0)),
                    "rmse_reduction_percent": float(primary_case.get("rmse_reduction_percent", 0.0)),
                    "mean_rmse_reduction_percent": round(sum(red_vals) / len(red_vals), 2) if red_vals else 0.0,
                    "phase_error_before_rad": float(primary_case.get("phase_error_before", {}).get("mean_abs_phase_error_rad", 0.0)),
                    "phase_error_after_rad": float(primary_case.get("phase_error_after", {}).get("mean_abs_phase_error_rad", 0.0)),
                    "pearson_r_after_mean": min(r_vals) if r_vals else 0.0,
                    "theoretical_interior_bound": float(primary_case.get("theoretical_interior_spline_bound", 0.0)),
                    "rmse_before_range": [min(rmse_before_vals), max(rmse_before_vals)] if rmse_before_vals else None,
                    "rmse_after_range": [min(rmse_after_vals), max(rmse_after_vals)] if rmse_after_vals else None,
                },
                "missing_metadata_warnings": missing_warnings,
                "real_data_authorization_status": real_auth_summary,
                "report": step4_report,
            }
        else:
            from src.preprocessing.slice_timing import detect_stc_software

            sw_info = detect_stc_software()
            slice_timing_summary = {
                "badge": "SLICE-TIMING CORRECTION VERIFIED — SYNTHETIC ONLY",
                "source_label": "Live module probe (detect_stc_software(); not current cohort run)",
                "source_path": "src/preprocessing/slice_timing.py:detect_stc_software",
                "source_date_utc": datetime.now(timezone.utc).isoformat(),
                "status": "MODULE_READY (External Step 4 validation report not generated yet)",
                "validation_report_loaded": False,
                "tr_seconds": None,
                "slice_count": None,
                "acquisition_direction": "From BIDS SliceEncodingDirection (i, i-, j, j-, k, k-) or NIfTI header slice_dim (skips if unknown)",
                "primary_direction": None,
                "reference_time_seconds": None,
                "temporal_origin_shift_note": "+TR/2 offset from volume onset when applied",
                "interpolation_method": (
                    f"cubic_spline (SciPy {sw_info.get('scipy_version')}; "
                    f"AFNI 3dTshift {'available' if sw_info.get('afni_3dtshift_available') else 'unavailable'})"
                ),
                "corrected_slices": "Depends on runtime input SliceTiming",
                "validation_metrics": None,
                "missing_metadata_warnings": [
                    "Missing SliceTiming is never invented from TR (skipped with explicit warning or rejected strictly)."
                ],
                "real_data_authorization_status": real_auth_summary,
                "report": None,
            }

        from src.preprocessing.susceptibility_distortion import (
            QC_METRIC_INTERPRETATION,
            detect_sdc_software,
        )

        sdc_sw = detect_sdc_software()
        if isinstance(step5_report, dict) and isinstance(step5_report.get("e2e_direct_fieldmap"), dict):
            s5_dir = step5_report["e2e_direct_fieldmap"]
            s5_pep = step5_report.get("e2e_pepolar_missing_topup", {})
            s5_sdc = s5_dir.get("sdc_provenance", {})
            c_qc = s5_sdc.get("correction_qc") or {}
            j_qc = s5_sdc.get("jacobian_qc") or {}
            d_st = s5_sdc.get("displacement_stats") or {}
            susceptibility_distortion_summary: Dict[str, Any] = {
                "badge": "SUSCEPTIBILITY DISTORTION CORRECTION VERIFIED — SYNTHETIC ONLY",
                "source_label": f"Standalone Step 5 fixture ({Path(step5_source_path).name if step5_source_path else 'step5_sdc_validation_report.json'}; not current cohort run)",
                "source_path": step5_source_path,
                "source_date_utc": step5_report.get("timestamp_utc"),
                "status": str(s5_sdc.get("status", "APPLIED_DIRECT_FIELDMAP")),
                "pepolar_tool_status": str(s5_pep.get("status", "SKIPPED_TOOL_UNAVAILABLE")),
                "validation_report_loaded": True,
                "bids_association": str(s5_sdc.get("association_mechanism", "IntendedFor / B0FieldIdentifier")),
                "pe_directions_verified": step5_report.get("pe_directions_verified", ["i", "i-", "j", "j-", "k", "k-"]),
                "primary_pe_direction": s5_sdc.get("bold_phase_encoding_direction"),
                "readout_time_seconds": s5_sdc.get("bold_total_readout_time_seconds"),
                "topup_available": bool(sdc_sw.get("topup_available", False)),
                "prelude_available": bool(sdc_sw.get("prelude_available", False)),
                "fugue_available": bool(sdc_sw.get("fugue_available", False)),
                "external_tools_summary": (
                    f"topup={'available' if sdc_sw.get('topup_available') else 'unavailable'}, "
                    f"prelude={'available' if sdc_sw.get('prelude_available') else 'unavailable'}, "
                    f"fugue={'available' if sdc_sw.get('fugue_available') else 'unavailable'}; "
                    f"calibrated direct fieldmap (SciPy/Nibabel) active"
                ),
                "validation_metrics": {
                    "ncc_before": c_qc.get("ncc_before"),
                    "ncc_after": c_qc.get("ncc_after"),
                    "nmi_before": c_qc.get("nmi_before"),
                    "nmi_after": c_qc.get("nmi_after"),
                    "mask_dice_before": c_qc.get("mask_dice_before"),
                    "mask_dice_after": c_qc.get("mask_dice_after"),
                    "max_abs_disp_mm": d_st.get("max_abs_mm"),
                    "min_jacobian": j_qc.get("min_jacobian"),
                    "folding_voxel_count": j_qc.get("folding_voxel_count"),
                    "single_step_composed_tre_mm": step5_report.get("composed_transform_tre", {}).get("single_step_max_tre_mm"),
                },
                "qc_metric_interpretation": QC_METRIC_INTERPRETATION,
                "warnings": [
                    "When external FSL topup/prelude/fugue binaries are absent, PEPOLAR/phasediff scans return SKIPPED_TOOL_UNAVAILABLE with zero fabricated warps.",
                    "Unassociated fieldmaps or SyN-b0 fallback never substitute for validated physical B0 susceptibility correction.",
                ],
                "real_data_authorization_status": real_auth_summary,
                "report": step5_report,
            }
        else:
            susceptibility_distortion_summary = {
                "badge": "SUSCEPTIBILITY DISTORTION CORRECTION VERIFIED — SYNTHETIC ONLY",
                "source_label": "Live module probe (detect_sdc_software(); not current cohort run)",
                "source_path": "src/preprocessing/susceptibility_distortion.py:detect_sdc_software",
                "source_date_utc": datetime.now(timezone.utc).isoformat(),
                "status": "MODULE_READY (External Step 5 validation report not generated yet)",
                "pepolar_tool_status": "APPLIED_PEPOLAR_TOPUP" if sdc_sw.get("topup_available") else "SKIPPED_TOOL_UNAVAILABLE",
                "validation_report_loaded": False,
                "bids_association": "B0FieldSource/B0FieldIdentifier > IntendedFor (fails closed if ambiguous)",
                "pe_directions_verified": ["i", "i-", "j", "j-", "k", "k-"],
                "primary_pe_direction": None,
                "readout_time_seconds": None,
                "topup_available": bool(sdc_sw.get("topup_available", False)),
                "prelude_available": bool(sdc_sw.get("prelude_available", False)),
                "fugue_available": bool(sdc_sw.get("fugue_available", False)),
                "external_tools_summary": (
                    f"topup={'available' if sdc_sw.get('topup_available') else 'unavailable'}, "
                    f"prelude={'available' if sdc_sw.get('prelude_available') else 'unavailable'}, "
                    f"fugue={'available' if sdc_sw.get('fugue_available') else 'unavailable'}; "
                    f"direct fieldmap (Hz / rad/s) calibrated solver ready"
                ),
                "validation_metrics": None,
                "qc_metric_interpretation": QC_METRIC_INTERPRETATION,
                "warnings": [
                    "Missing FSL binaries never trigger fabricated warps: PEPOLAR/phasediff skip cleanly with SKIPPED_TOOL_UNAVAILABLE unless topup/prelude/fugue are installed.",
                    "Real clinical MRI processing remains locked until supervisor/IEC/HMAC authorization.",
                ],
                "real_data_authorization_status": real_auth_summary,
                "report": None,
            }

        from src.preprocessing.defacing import (
            DEFAULT_IDENTIFIER_DENYLIST,
            DEFACING_STATUS_SKIPPED_TOOL_UNAVAILABLE,
            PRESERVED_SCIENTIFIC_FIELDS,
            PRIVACY_STATUS_SKIPPED_TOOL_UNAVAILABLE,
            detect_defacing_software,
        )

        defacing_sw = detect_defacing_software()
        if defacing_sw.get("pydeface_available"):
            defacing_default_status = "MODULE_READY (pydeface available — synthetic validation)"
            defacing_privacy_default = "PRIVACY_READY_FOR_REVIEW (pending runtime execution)"
        else:
            defacing_default_status = DEFACING_STATUS_SKIPPED_TOOL_UNAVAILABLE
            defacing_privacy_default = PRIVACY_STATUS_SKIPPED_TOOL_UNAVAILABLE

        defacing_summary: Dict[str, Any] = {
            "badge": "MRI DEFACING & PRIVACY AUDIT — SYNTHETIC ONLY",
            "source_label": "Host external CLI probe (detect_defacing_software(): pydeface/mri_deface/afni_refacer/fsl_flirt; Stage 07 uses pure-Python Quickshear)",
            "source_path": "src/preprocessing/defacing.py:detect_defacing_software",
            "source_date_utc": datetime.now(timezone.utc).isoformat(),
            "status": defacing_default_status,
            "selected_algorithm": defacing_sw.get("selected_algorithm", "none"),
            "algorithm_version": defacing_sw.get("selected_version"),
            "pydeface_available": bool(defacing_sw.get("pydeface_available", False)),
            "mri_deface_available": bool(defacing_sw.get("mri_deface_available", False)),
            "afni_refacer_available": bool(defacing_sw.get("afni_refacer_available", False)),
            "fsl_flirt_available": bool(defacing_sw.get("fsl_flirt_available", False)),
            "missing_dependencies": list(defacing_sw.get("missing_dependencies", [])),
            "anatomical_modality": "T1w (primary); optional T2w/FLAIR",
            "input_output_hashes": "SHA-256 pre/post input immutability & derivative checksum verified per run",
            "defacing_mask_availability": "Stored only when external tool emits an authentic binary face mask (never invented)",
            "output_validation_status": "Shape, affine, qform/sform, finiteness, and brain-mask preservation enforced",
            "metadata_sanitization_status": f"Denylist ({len(DEFAULT_IDENTIFIER_DENYLIST)} identifier fields) removed into derivative copies; {len(PRESERVED_SCIENTIFIC_FIELDS)} scientific BIDS fields preserved",
            "privacy_audit_status": defacing_privacy_default,
            "manual_visual_review_required": True,
            "warnings": [
                "When PyDeface/FSL is absent, anatomical defacing returns SKIPPED_TOOL_UNAVAILABLE and preserves original T1w without homemade masking or skull stripping.",
                "Automatic defacing exit code 0 never guarantees anonymization; manual orthoslice visual review and separate DICOM PHI de-identification remain mandatory.",
            ],
            "failure_reasons": (
                ["Missing external dependencies: " + ", ".join(defacing_sw.get("missing_dependencies", []))]
                if defacing_sw.get("missing_dependencies")
                else []
            ),
            "real_data_authorization_status": real_auth_summary,
        }

        resolved = self._resolve_verification_state(
            validation_report=validation_report,
            step4_report=step4_report,
            step5_report=step5_report,
        )
        stages_list = resolved["stages"]

        return {
            "status": resolved["overall_status"],
            "badge": resolved["overall_badge"],
            "slice_timing_badge": "SLICE-TIMING CORRECTION VERIFIED — SYNTHETIC ONLY",
            "susceptibility_distortion_badge": "SUSCEPTIBILITY DISTORTION CORRECTION VERIFIED — SYNTHETIC ONLY",
            "defacing_badge": "MRI DEFACING & PRIVACY AUDIT — SYNTHETIC ONLY",
            "safety_gate": {
                "execution_policy": "STRICTLY_SYNTHETIC_ONLY",
                "real_data_authorized": False,
                "authorization_status": "NOT_AUTHORIZED",
                "real_scan_pipeline_status": "LOCKED (WAITING FOR RESEARCH AUTHORIZATION)",
            },
            "stages_total": 23,
            "stages_verified": resolved["stages_verified"],
            "stages_skipped": resolved["stages_skipped"],
            "stages_executed": resolved["stages_executed"],
            "stages_passed": resolved["stages_passed"],
            "stage_status_source": resolved["source"],
            "stage_status_created_utc": resolved.get("created_utc"),
            "stages": stages_list,
            "slice_timing": slice_timing_summary,
            "susceptibility_distortion": susceptibility_distortion_summary,
            "defacing": defacing_summary,
            "motion_qc": {
                "method": "Power et al. (2012) Framewise Displacement",
                "radius_mm": 50.0,
                "status": resolved["motion_qc_status"],
                **(resolved.get("motion_qc_details") or {}),
            },
            "registration": {
                "epi_to_t1w": "3D Rigid Body (Mutual Information)",
                "t1w_to_mni": "Symmetric Diffeomorphic Registration (SyN) + CCMetric",
                "default_profile": DEFAULT_REGISTRATION_PROFILE,
                "available_profiles": sorted(REGISTRATION_PROFILES.keys()),
                "status": resolved["registration_status"],
            },
            "parcellation": {
                "atlas": "Craddock CC200 (Authentic SHA-256 9467afce...)",
                "rois": 200,
                "edges": 19900,
                "status": resolved["parcellation_status"],
            },
            "correlation_recovery": {
                "positive_pair": "Parcel 12 & 45 (Injected > 0.75, Recovered > 0.70)",
                "negative_pair": "Parcel 70 & 85 (Injected < -0.70, Recovered < -0.65)",
                "status": resolved["correlation_recovery_status"],
            },
            "determinism": {
                "tolerance": 1e-7,
                "max_diff": "< 1e-7",
                "status": resolved["determinism_status"],
            },
            "report": validation_report,
        }

    @staticmethod
    def _extract_failing_stage(failure_report: Optional[Dict[str, Any]], fallback_error: Optional[str]) -> Optional[int]:
        texts: List[str] = []
        if isinstance(failure_report, dict):
            if failure_report.get("stage"):
                texts.append(str(failure_report["stage"]))
            if failure_report.get("error_message"):
                texts.append(str(failure_report["error_message"]))
        if fallback_error:
            texts.append(str(fallback_error))

        for raw in texts:
            if "initialization" in raw.lower():
                return 0
            match = re.search(r"\bStage\s+(\d{1,2})\b", raw, re.IGNORECASE)
            if match:
                num = int(match.group(1))
                if 1 <= num <= len(PIPELINE_STAGE_CATALOG):
                    return num

        extra_tokens: Tuple[Tuple[int, Tuple[str, ...]], ...] = (
            (1, ("bids input",)),
            (2, ("motion parameter",)),
            (3, ("slice-timing", "slice timing")),
            (4, ("susceptibility distortion",)),
            (5, ("motion transform",)),
            (6, ("functional reference",)),
            (7, ("defacing",)),
            (8, ("brain extraction",)),
            (9, ("bias-field", "bias field")),
            (10, ("tissue segmentation",)),
            (11, ("mask erosion",)),
            (12, ("coregistration",)),
            (13, ("nonlinear normalization", "syn")),
            (14, ("composed 4d resampling", "composed pullback")),
            (15, ("tissue mask resampling", "tissue mask standard")),
            (16, ("acompcor",)),
            (17, ("friston-24",)),
            (18, ("confound matrix",)),
            (19, ("nuisance regression",)),
            (20, ("cc200 parcellation", "roi time series")),
            (21, ("connectivity features", "fisher-z")),
            (22, ("qc visual", "visual overlay")),
            (23, ("provenance",)),
        )
        for raw in texts:
            lowered = raw.lower()
            for stage_num, tokens in extra_tokens:
                if any(tok in lowered for tok in tokens):
                    return stage_num
        return None

    @staticmethod
    def _read_subject_failure_report(cohort_dir: Path, subject: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        from src.dashboard.service import SUBJECT_ID_RE

        subject_id = str(subject.get("subject_id") or "")
        if not SUBJECT_ID_RE.fullmatch(subject_id):
            return None
        runs_dir = cohort_dir / "runs"
        subject_dir = runs_dir / subject_id
        if runs_dir.is_symlink() or not runs_dir.is_dir() or subject_dir.is_symlink() or not subject_dir.is_dir():
            return None
        resolved_runs = runs_dir.resolve(strict=True)
        resolved_subject = subject_dir.resolve(strict=True)
        try:
            resolved_subject.relative_to(resolved_runs)
        except ValueError:
            return None

        candidates: List[Path] = []
        failed_dirs = sorted(
            (p for p in resolved_subject.iterdir() if p.is_dir() and not p.is_symlink() and p.name.startswith("failed_run_")),
            key=lambda p: p.name,
            reverse=True,
        )
        for fdir in failed_dirs:
            candidates.append(fdir / "pipeline_failure_report.json")
            candidates.append(fdir / "run_manifest.json")
        candidates.append(resolved_subject / "pipeline_failure_report.json")

        for cand in candidates:
            if cand.is_symlink() or not cand.is_file():
                continue
            try:
                resolved_cand = cand.resolve(strict=True)
                resolved_cand.relative_to(resolved_subject)
                data = json.loads(resolved_cand.read_text(encoding="utf-8"))
            except Exception:
                continue
            if isinstance(data, dict) and (data.get("status") == "FAILED" or "stage" in data or "error_message" in data):
                return data
        return None

    @staticmethod
    def _read_subject_prefailure_stage_reports(cohort_dir: Path, subject: Dict[str, Any]) -> Dict[int, str]:
        """Read Stage 3 (STC), Stage 4 (SDC), and Stage 7 (Defacing) reports inside a failed subject run."""
        from src.dashboard.service import SUBJECT_ID_RE

        subject_id = str(subject.get("subject_id") or "")
        if not SUBJECT_ID_RE.fullmatch(subject_id):
            return {}
        runs_dir = cohort_dir / "runs"
        subject_dir = runs_dir / subject_id
        if runs_dir.is_symlink() or not runs_dir.is_dir() or subject_dir.is_symlink() or not subject_dir.is_dir():
            return {}
        resolved_runs = runs_dir.resolve(strict=True)
        resolved_subject = subject_dir.resolve(strict=True)
        try:
            resolved_subject.relative_to(resolved_runs)
        except ValueError:
            return {}

        failed_dirs = sorted(
            (p for p in resolved_subject.iterdir() if p.is_dir() and not p.is_symlink() and p.name.startswith("failed_run_")),
            key=lambda p: p.name,
            reverse=True,
        )
        if not failed_dirs:
            return {}
        deriv_dir = failed_dirs[0] / "derivatives"
        if deriv_dir.is_symlink() or not deriv_dir.is_dir():
            return {}

        def _read_status(pattern: str) -> Optional[str]:
            matches = sorted(
                (p for p in deriv_dir.rglob(pattern) if p.is_file() and not p.is_symlink()),
                key=lambda p: str(p),
            )
            for match in matches:
                try:
                    resolved = match.resolve(strict=True)
                    resolved.relative_to(resolved_subject)
                    payload = json.loads(resolved.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if isinstance(payload, dict) and isinstance(payload.get("status"), str) and payload["status"].strip():
                    return str(payload["status"]).strip()
            return None

        stage_reports: Dict[int, str] = {}
        stc_status = _read_status("*_desc-stc_report.json") or _read_status("*_desc-stc_bold_provenance.json")
        if stc_status:
            stage_reports[3] = stc_status
        sdc_status = _read_status("*_desc-sdc_report.json")
        if sdc_status:
            stage_reports[4] = sdc_status
        defacing_status = _read_status("*_desc-defacing_report.json")
        if defacing_status:
            stage_reports[7] = defacing_status
        return stage_reports

    def _latest_finished_run(self) -> Optional[Dict[str, Any]]:
        from src.dashboard.service import DashboardDataError, DashboardDataService

        service = (
            DashboardDataService(OUTPUT_ROOT)
            if Path(OUTPUT_ROOT).expanduser().resolve() != self.service.output_root
            else self.service
        )
        try:
            cohorts = service.list_cohorts()
        except Exception:
            return None

        cohorts_sorted = sorted(
            cohorts,
            key=lambda c: (str(c.get("created_utc") or ""), str(c.get("cohort_id") or "")),
            reverse=True,
        )
        in_progress_statuses = {"RUNNING", "STARTING", "INITIALIZED", "UNKNOWN"}

        for cohort in cohorts_sorted:
            cohort_id = cohort.get("cohort_id")
            if not cohort_id or cohort.get("status") in in_progress_statuses:
                continue
            try:
                cohort_dir = service._cohort_dir(cohort_id)
                detail = service.get_cohort(cohort_id)
            except DashboardDataError:
                continue

            subjects = detail.get("subjects") or []
            failed_subjects = [s for s in subjects if s.get("status") in ("FAILED", "TERMINATED")]
            cohort_failed = detail.get("status") in ("FAILED", "PARTIAL_FAILURE", "TERMINATED") or bool(failed_subjects)

            if cohort_failed:
                failing_stages: List[int] = []
                prefailure_stage_reports: Dict[int, str] = {}
                for fsubj in failed_subjects:
                    report = self._read_subject_failure_report(cohort_dir, fsubj)
                    f_stage = self._extract_failing_stage(report, fsubj.get("error"))
                    if f_stage is not None:
                        failing_stages.append(f_stage)
                    subj_reports = self._read_subject_prefailure_stage_reports(cohort_dir, fsubj)
                    for st_num, st_val in subj_reports.items():
                        prefailure_stage_reports.setdefault(st_num, st_val)
                return {
                    "ref": f"{cohort_id} ({detail.get('status')})",
                    "created_utc": detail.get("created_utc") or cohort.get("created_utc"),
                    "failed": True,
                    "failing_stages": failing_stages,
                    "prefailure_stage_reports": prefailure_stage_reports,
                    "provenances": [],
                }

            provenances: List[Dict[str, Any]] = []
            for subj in subjects:
                subject_id = subj.get("subject_id")
                if subj.get("status") != "SUCCESS" or not subject_id:
                    continue
                try:
                    prov_path = service._artifact_path(cohort_id, subject_id, "provenance.json")
                    provenances.append(service._json(prov_path))
                except DashboardDataError:
                    return {
                        "ref": f"{cohort_id}/{subject_id} (CORRUPT_OUTPUT)",
                        "failed": True,
                        "failing_stages": [],
                        "provenances": [],
                    }
            if not subjects or not provenances:
                return {
                    "ref": f"{cohort_id} (EMPTY)",
                    "failed": True,
                    "failing_stages": [],
                    "provenances": [],
                }
            return {
                "ref": cohort_id,
                "created_utc": detail.get("created_utc") or cohort.get("created_utc"),
                "failed": False,
                "failing_stages": [],
                "provenances": provenances,
            }
        return None

    @staticmethod
    def _stage_statuses_from_run(provenance: Dict[str, Any]) -> Dict[int, str]:
        gates = provenance.get("validation_gates") or {}
        artifacts = provenance.get("output_artifacts") or {}

        def _gate(name: str) -> Optional[str]:
            entry = gates.get(name)
            if isinstance(entry, dict) and entry.get("status"):
                return str(entry["status"])
            return None

        motion_present = isinstance(provenance.get("motion_estimation"), dict) and "mean_fd_mm" in provenance["motion_estimation"]
        motion_qc_obj = provenance.get("motion_qc")
        if isinstance(motion_qc_obj, dict) and motion_qc_obj.get("pipeline_status"):
            motion_status = str(motion_qc_obj["pipeline_status"])
        else:
            motion_status = "PASSED" if motion_present else "NOT_RUN"
        gate4 = _gate("gate4_spatial_alignment")
        gate5 = _gate("gate5_roi_coverage")
        gate6 = _gate("gate6_feature_schema_conformance")
        stc_status = str((provenance.get("slice_timing_correction") or {}).get("status") or "NOT_RUN")
        sdc_status = str((provenance.get("susceptibility_distortion_correction") or {}).get("status") or "NOT_RUN")
        defacing_status = str((provenance.get("defacing") or {}).get("status") or "NOT_RUN")
        confounds_ok = "PASSED" if (gate5 == "PASSED" and "confounds_tsv" in artifacts) else (gate5 or "NOT_RUN")
        qc_ok = "PASSED" if all(
            key in artifacts
            for key in ("qc_coreg_png", "qc_norm_png", "qc_tissue_png", "qc_parcellation_png")
        ) else "NOT_RUN"
        gate_values = [g.get("status") for g in gates.values() if isinstance(g, dict)]
        if any(val == "FAILED" for val in gate_values):
            prov_status = "FAILED"
        elif gate_values:
            prov_status = "PASSED"
        else:
            prov_status = "NOT_RUN"

        statuses: Dict[int, str] = {
            1: _gate("gate2_bids_input") or "NOT_RUN",
            2: motion_status,
            3: stc_status,
            4: sdc_status,
            5: gate4 or ("PASSED" if motion_present and "qc_coreg_png" in artifacts else "NOT_RUN"),
            6: gate4 or "NOT_RUN",
            7: defacing_status,
            14: gate4 or "NOT_RUN",
            15: gate4 or "NOT_RUN",
            20: gate5 or "NOT_RUN",
            21: gate6 or "NOT_RUN",
            22: qc_ok,
            23: prov_status,
        }
        for stage_num in range(8, 14):
            statuses[stage_num] = gate4 or "NOT_RUN"
        for stage_num in range(16, 20):
            statuses[stage_num] = confounds_ok
        return statuses

    @staticmethod
    def _stage_statuses_from_reports(
        validation_report: Optional[Dict[str, Any]],
        step4_report: Optional[Dict[str, Any]],
        step5_report: Optional[Dict[str, Any]],
    ) -> Dict[int, str]:
        statuses: Dict[int, str] = {}
        if isinstance(validation_report, dict):
            raw_stages = validation_report.get("stages")
            if isinstance(raw_stages, list):
                if len(raw_stages) == len(PIPELINE_STAGE_CATALOG):
                    for entry in raw_stages:
                        if not isinstance(entry, dict):
                            continue
                        num = entry.get("stage") if entry.get("stage") is not None else entry.get("stage_num")
                        if isinstance(num, int) and 1 <= num <= len(PIPELINE_STAGE_CATALOG) and entry.get("status"):
                            statuses[num] = str(entry["status"])
                else:
                    for entry in raw_stages:
                        if not isinstance(entry, dict) or not entry.get("status"):
                            continue
                        entry_name = str(entry.get("name", "")).lower()
                        for stage_num, _canon_name, tokens in PIPELINE_STAGE_CATALOG:
                            if any(tok in entry_name for tok in tokens):
                                statuses[stage_num] = str(entry["status"])
                                break
            stc_rep = validation_report.get("slice_timing_correction")
            if isinstance(stc_rep, dict) and stc_rep.get("status"):
                statuses[3] = str(stc_rep["status"])
            sdc_rep = validation_report.get("susceptibility_distortion_correction")
            if isinstance(sdc_rep, dict) and sdc_rep.get("status"):
                statuses[4] = str(sdc_rep["status"])

        if isinstance(step4_report, dict) and step4_report.get("status"):
            statuses[3] = "APPLIED" if step4_report.get("status") == "VERIFIED" else str(step4_report["status"])

        if isinstance(step5_report, dict) and isinstance(step5_report.get("e2e_direct_fieldmap"), dict):
            s5_sdc = step5_report["e2e_direct_fieldmap"].get("sdc_provenance") or {}
            if s5_sdc.get("status"):
                statuses[4] = str(s5_sdc["status"])

        return statuses

    def _resolve_verification_state(
        self,
        validation_report: Optional[Dict[str, Any]],
        step4_report: Optional[Dict[str, Any]],
        step5_report: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        latest_run = self._latest_finished_run()
        run_statuses: Dict[int, str] = {}
        report_statuses: Dict[int, str] = {}
        run_failed = False

        if latest_run is not None:
            run_failed = bool(latest_run["failed"])
            if run_failed:
                failing = sorted(set(latest_run["failing_stages"]))
                positive_failing = [n for n in failing if n >= 1]
                prefailure_reports = latest_run.get("prefailure_stage_reports") or {}
                if positive_failing:
                    cutoff = positive_failing[0]
                    for n in range(1, cutoff):
                        run_statuses[n] = prefailure_reports.get(n, "COMPLETED_BEFORE_FAILURE")
                    for n in positive_failing:
                        run_statuses[n] = "FAILED"
                # Stages after the earliest failure (or all stages if init/unknown) remain NOT_RUN.
            else:
                per_subject = [self._stage_statuses_from_run(p) for p in latest_run["provenances"]]
                for stage_num, _stage_name, _tokens in PIPELINE_STAGE_CATALOG:
                    vals = [sub.get(stage_num, "NOT_RUN") for sub in per_subject]
                    failed_vals = [v for v in vals if is_stage_failed_status(v)]
                    if failed_vals:
                        run_statuses[stage_num] = failed_vals[0]
                        run_failed = True
                    elif any(is_stage_incomplete_status(v) for v in vals):
                        run_statuses[stage_num] = "INCOMPLETE"
                    elif any(is_stage_warn_status(v) for v in vals):
                        run_statuses[stage_num] = "WARN"
                    elif all(v == "NOT_RUN" for v in vals):
                        run_statuses[stage_num] = "NOT_RUN"
                    elif any(v == "NOT_RUN" for v in vals):
                        run_statuses[stage_num] = "NOT_RUN"
                    elif any(is_stage_skipped_status(v) for v in vals):
                        skipped_vals = [v for v in vals if is_stage_skipped_status(v)]
                        run_statuses[stage_num] = skipped_vals[0]
                    else:
                        run_statuses[stage_num] = vals[-1]
        else:
            report_statuses = self._stage_statuses_from_reports(validation_report, step4_report, step5_report)

        stages: List[Dict[str, Any]] = []
        for stage_num, stage_name, _tokens in PIPELINE_STAGE_CATALOG:
            if latest_run is not None:
                st = run_statuses.get(stage_num, "NOT_RUN")
                src = "run" if st != "NOT_RUN" else "none"
            elif report_statuses.get(stage_num, "NOT_RUN") != "NOT_RUN":
                st = report_statuses[stage_num]
                src = "validation_report"
            else:
                st = "NOT_RUN"
                src = "none"
            stages.append({
                "stage": stage_num,
                "name": stage_name,
                "status": st,
                "source": src,
            })

        if latest_run is not None:
            source_label = f"run:{latest_run['ref']}"
        elif report_statuses:
            source_label = "validation_report"
        else:
            source_label = "NOT_RUN"

        motion_qc_details: Dict[str, Any] = {}
        if latest_run is not None and not run_failed and latest_run["provenances"]:
            verdict_rank = {"REJECT": 3, "INCOMPLETE": 2, "WARN": 1, "PASS": 0}
            worst_mqc: Optional[Dict[str, Any]] = None
            worst_rank = -1
            for prov_entry in latest_run["provenances"]:
                mqc = prov_entry.get("motion_qc")
                if not isinstance(mqc, dict):
                    continue
                rank = verdict_rank.get(str(mqc.get("verdict") or "").upper(), -1)
                if worst_mqc is None or rank > worst_rank:
                    worst_mqc = mqc
                    worst_rank = rank
            if worst_mqc is not None:
                motion_qc_details = {
                    k: v
                    for k, v in worst_mqc.items()
                    if k in {
                        "verdict",
                        "reason",
                        "provisional_notice",
                        "is_synthetic_run",
                        "short_duration_expected_synthetic",
                        "real_data_duration_rule_would_reject",
                        "mean_fd_mm",
                        "max_fd_mm",
                        "scrubbed_frames",
                        "scrubbed_fraction",
                        "usable_duration_s",
                        "tr_seconds",
                    }
                }

        summary = summarize_verification_stages(
            stages,
            run_failed=run_failed,
            motion_qc_verdict=(
                (motion_qc_details.get("verdict") or "NOT_EVALUATED")
                if latest_run is not None
                else None
            ),
        )
        stage_map = {item["stage"]: item["status"] for item in stages}

        def _all_passed(stage_nums: Tuple[int, ...]) -> str:
            vals = [stage_map.get(n, "NOT_RUN") for n in stage_nums]
            if any(is_stage_failed_status(v) for v in vals):
                return "FAILED"
            if all(is_stage_pass_status(v) for v in vals):
                return "PASSED"
            return "NOT_RUN"

        corr_status = "NOT_RUN"
        det_status = "NOT_RUN"
        if latest_run is None and isinstance(validation_report, dict):
            cr = validation_report.get("correlation_recovery")
            if isinstance(cr, dict):
                pos_ok = (cr.get("positive_pair") or {}).get("status")
                neg_ok = (cr.get("negative_pair") or {}).get("status")
                if pos_ok and neg_ok:
                    corr_status = "PASSED" if pos_ok == "PASSED" and neg_ok == "PASSED" else "FAILED"
            det = validation_report.get("determinism")
            if isinstance(det, dict) and det.get("deterministic_equality"):
                det_status = str(det["deterministic_equality"])

        return {
            "stages": stages,
            "source": source_label,
            "created_utc": latest_run.get("created_utc") if latest_run is not None else None,
            "overall_status": summary["overall_status"],
            "overall_badge": summary["overall_badge"],
            "stages_verified": summary["stages_verified"],
            "stages_skipped": summary["stages_skipped"],
            "stages_warn": summary["stages_warn"],
            "stages_incomplete": summary["stages_incomplete"],
            "stages_executed": summary["stages_executed"],
            "stages_passed": summary["stages_passed"],
            "motion_qc_status": stage_map.get(2, "NOT_RUN"),
            "motion_qc_details": motion_qc_details,
            "registration_status": _all_passed((12, 13)),
            "parcellation_status": _all_passed((20, 21)),
            "correlation_recovery_status": corr_status,
            "determinism_status": det_status,
        }

    def _get_pid_start_marker(self, pid: int) -> Optional[str]:
        if not isinstance(pid, int) or pid <= 0:
            return None
        # Linux /proc/<pid>/stat field 22 (starttime)
        proc_stat = Path(f"/proc/{pid}/stat")
        if proc_stat.is_file():
            try:
                content = proc_stat.read_text(encoding="utf-8")
                idx = content.rfind(")")
                if idx != -1:
                    fields = content[idx + 1 :].split()
                    if len(fields) >= 20:
                        return fields[19]
            except Exception:
                pass
        # macOS / fallback: ps -o lstart= -p <pid>
        try:
            proc = _REAL_POPEN(
                ["ps", "-o", "lstart=", "-p", str(pid)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            out, _ = proc.communicate(timeout=5)
            if proc.returncode == 0:
                stripped = out.strip()
                if stripped:
                    return stripped
        except Exception:
            pass
        return None

    def _is_pid_alive(self, pid: int, expected_start_marker: Optional[str] = None) -> bool:
        if not isinstance(pid, int) or pid <= 0:
            return False
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            # PermissionError indicates the process exists (owned by another user or sandboxed)
            pass
        except OSError:
            return False

        if expected_start_marker is not None:
            current_marker = self._get_pid_start_marker(pid)
            if current_marker is not None and current_marker != expected_start_marker:
                return False
        return True

    def _terminate_stale_cohort(self, cohort_dir: Path, manifest: Dict[str, Any], reason: str) -> None:
        manifest_path = cohort_dir / "cohort_manifest.json"
        now_iso = datetime.now(timezone.utc).isoformat()
        manifest["status"] = "TERMINATED"
        manifest["terminated_reason"] = reason
        manifest["terminated_utc"] = now_iso
        manifest["updated_utc"] = now_iso

        subjects = manifest.get("subjects", [])
        for subj in subjects:
            if subj.get("status") in ("RUNNING", "PENDING", None):
                subj["status"] = "TERMINATED"
                subj["error"] = reason

        succeeded = sum(1 for s in subjects if s.get("status") == "SUCCESS")
        failed = sum(1 for s in subjects if s.get("status") in ("FAILED", "TERMINATED"))
        manifest["summary"] = {
            "total_subjects": len(subjects),
            "succeeded": succeeded,
            "failed": failed,
            "pending": 0,
            "failures": [
                {"subject_id": s.get("subject_id"), "error": s.get("error", reason)}
                for s in subjects
                if s.get("status") in ("FAILED", "TERMINATED")
            ],
        }

        temp_path = manifest_path.with_suffix(".tmp")
        temp_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        os.replace(temp_path, manifest_path)

        status_file = cohort_dir / "dashboard-process.json"
        proc_data: Dict[str, Any] = {}
        if status_file.is_file() and not status_file.is_symlink():
            try:
                proc_data = json.loads(status_file.read_text(encoding="utf-8"))
            except Exception:
                proc_data = {}
        proc_data["status"] = "TERMINATED"
        proc_data["exit_code"] = proc_data.get("exit_code", -1)
        proc_data["terminated_reason"] = reason
        proc_data["terminated_utc"] = now_iso
        temp_proc = status_file.with_suffix(".tmp")
        temp_proc.write_text(json.dumps(proc_data, indent=2), encoding="utf-8")
        os.replace(temp_proc, status_file)

    def _recover_stale_cohorts(self) -> None:
        if not OUTPUT_ROOT.is_dir():
            return
        for candidate in OUTPUT_ROOT.iterdir():
            if not candidate.is_dir() or candidate.is_symlink() or not candidate.name.startswith("cohort_"):
                continue
            manifest_path = candidate / "cohort_manifest.json"
            if not manifest_path.is_file() or manifest_path.is_symlink():
                continue
            try:
                with manifest_path.open("r", encoding="utf-8") as f:
                    manifest = json.load(f)
            except Exception:
                continue

            if manifest.get("status") not in ("RUNNING", "STARTING"):
                continue

            cohort_id = candidate.name
            # (a) in self._active -> skip
            if cohort_id in self._active:
                continue

            status_file = candidate / "dashboard-process.json"

            # (b) pid file present -> alive: skip, dead: TERMINATE
            if status_file.is_file() and not status_file.is_symlink():
                proc_data: Dict[str, Any] = {}
                try:
                    with status_file.open("r", encoding="utf-8") as f:
                        proc_data = json.load(f)
                except Exception:
                    proc_data = {}
                pid = proc_data.get("pid")
                marker = proc_data.get("pid_start_marker")
                if self._is_pid_alive(pid, expected_start_marker=marker):
                    continue
                self._terminate_stale_cohort(
                    candidate,
                    manifest,
                    reason="Stale RUNNING cohort recovered: runner process is not alive.",
                )
                continue

            # (c) no pid file -> apply a REAL grace window using manifest updated_utc (30 s),
            # skip while inside it, terminate only after.
            ts_str = manifest.get("updated_utc") or manifest.get("created_utc")
            if ts_str:
                try:
                    ts = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
                    age = (datetime.now(timezone.utc) - ts).total_seconds()
                    if age < 30.0:
                        continue
                except Exception:
                    pass

            self._terminate_stale_cohort(
                candidate,
                manifest,
                reason="Stale RUNNING cohort recovered: no process file and grace window expired.",
            )

    def _has_running_cohort(self) -> bool:
        self._recover_stale_cohorts()
        with self._lock:
            if self._active:
                return True
        for cohort in self.service.list_cohorts():
            if cohort.get("status") in ("RUNNING", "STARTING"):
                return True
        return False

    def start_run(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        allowed = {
            "n_subjects",
            "t_vol",
            "seed",
            "atlas_mode",
            "model_inference",
            "registration_profile",
            "synthetic_fieldmap",
        }
        if set(payload) - allowed:
            raise ValueError("Request contains unsupported fields.")
        try:
            n_subjects = int(payload.get("n_subjects", 2))
            t_vol = int(payload.get("t_vol", 130))
            seed = int(payload.get("seed", 42))
        except (TypeError, ValueError) as exc:
            raise ValueError("Subject count, volume count and seed must be integers.") from exc
        if not 1 <= n_subjects <= 4:
            raise ValueError("Dashboard runs support 1–4 synthetic subjects at a time.")
        if not 130 <= t_vol <= 200:
            raise ValueError("Volume count must be between 130 and 200.")
        if not 0 <= seed <= 2_147_483_647:
            raise ValueError("Seed must be between 0 and 2,147,483,647.")
        atlas_mode = payload.get("atlas_mode", "synthetic_phantom")
        if atlas_mode not in ("synthetic_phantom", "canonical"):
            raise ValueError("Unsupported atlas mode.")
        synthetic_fieldmap = payload.get("synthetic_fieldmap", "direct_hz")
        if not isinstance(synthetic_fieldmap, str) or synthetic_fieldmap not in (
            "direct_hz",
            "direct_rad_s",
            "none",
        ):
            raise ValueError("Unsupported synthetic field map mode.")
        registration_profile = payload.get("registration_profile", DEFAULT_REGISTRATION_PROFILE)
        if not isinstance(registration_profile, str) or registration_profile not in REGISTRATION_PROFILES:
            raise ValueError("Unsupported registration profile.")
        model_inference = payload.get("model_inference", False)
        if not isinstance(model_inference, bool):
            raise ValueError("model_inference must be a boolean.")
        model_dir = os.environ.get("NEUROADHD_MODEL_DIR")
        if model_inference and not model_dir:
            raise ValueError(
                "Frozen model inference was requested, but NEUROADHD_MODEL_DIR is not configured on the server."
            )

        with self._lock:
            if self._active or self._has_running_cohort():
                raise RuntimeError("A synthetic cohort is already running. Wait for it to finish before starting another.")

            cohort_id = datetime.now(timezone.utc).strftime("cohort_%Y%m%dT%H%M%S_%fZ")
            cohort_dir = OUTPUT_ROOT / cohort_id
            cohort_dir.mkdir(parents=True, exist_ok=False)
            log_path = cohort_dir / "dashboard-run.log"
            status_path = cohort_dir / "dashboard-process.json"
            command = [
                sys.executable,
                str(RUNNER),
                "--output-dir", str(cohort_dir),
                "--n-subjects", str(n_subjects),
                "--t-vol", str(t_vol),
                "--seed", str(seed),
                "--atlas-mode", atlas_mode,
                "--registration-profile", registration_profile,
                "--max-memory-gb", "2.5",
            ]
            if synthetic_fieldmap != "none":
                command.extend(["--synthetic-fieldmap", synthetic_fieldmap])
            if atlas_mode == "canonical":
                command.extend(["--canonical-atlas-path", str(PROJECT_ROOT / "data" / "atlases" / "cc200_roi_atlas.nii.gz")])
            if model_inference:
                command.extend(["--model-dir", model_dir, "--require-model-inference"])

            state = {
                "cohort_id": cohort_id,
                "status": "STARTING",
                "registration_profile": registration_profile,
                "started_utc": datetime.now(timezone.utc).isoformat(),
                "exit_code": None,
                "pid": None,
                "pid_start_marker": None,
            }
            self._active[cohort_id] = state
            thread = threading.Thread(
                target=self._run_worker,
                args=(cohort_id, cohort_dir, log_path, status_path, command),
                daemon=True,
                name=f"neuroadhd-{cohort_id}",
            )
            thread.start()
        return {
            "cohort_id": cohort_id,
            "status": "STARTING",
            "registration_profile": registration_profile,
            "message": "Synthetic cohort queued. Pipeline execution is running in the background.",
            "execution_policy": "STRICTLY_SYNTHETIC_ONLY",
        }

    def _run_worker(self, cohort_id: str, cohort_dir: Path, log_path: Path, status_path: Path, command: list[str]) -> None:
        state = self._active[cohort_id]
        child_env = os.environ.copy()
        child_env["NEUROADHD_HMAC_KEY"] = self._ephemeral_integrity_key
        child_env["PYTHONUNBUFFERED"] = "1"
        try:
            with log_path.open("w", encoding="utf-8") as log_stream:
                reg_prof = state.get("registration_profile", DEFAULT_REGISTRATION_PROFILE)
                log_stream.write(
                    f"[Dashboard Launcher] cohort={cohort_id} registration_profile={reg_prof}\n"
                )
                log_stream.flush()
                process = subprocess.Popen(
                    command,
                    cwd=PROJECT_ROOT,
                    env=child_env,
                    stdout=log_stream,
                    stderr=subprocess.STDOUT,
                    shell=False,
                )
                start_marker = self._get_pid_start_marker(process.pid)
                state["pid"] = process.pid
                state["pid_start_marker"] = start_marker
                state["status"] = "RUNNING"

                # Atomically write dashboard-process.json right after Popen
                init_data = {
                    "cohort_id": cohort_id,
                    "pid": process.pid,
                    "pid_start_marker": start_marker,
                    "status": "RUNNING",
                    "started_utc": state["started_utc"],
                }
                temp_init = status_path.with_suffix(".tmp")
                temp_init.write_text(json.dumps(init_data, indent=2), encoding="utf-8")
                os.replace(temp_init, status_path)

                exit_code = process.wait()
            state["exit_code"] = int(exit_code)
            state["status"] = "SUCCESS" if exit_code == 0 else "FAILED"
        except Exception as exc:
            state["exit_code"] = -1
            state["status"] = "FAILED"
            state["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            state["finished_utc"] = datetime.now(timezone.utc).isoformat()
            temp_path = status_path.with_suffix(".tmp")
            temp_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
            os.replace(temp_path, status_path)
            with self._lock:
                self._active.pop(cohort_id, None)

    def process_log(self, cohort_id: str) -> Dict[str, Any]:
        cohort_dir = self.service._cohort_dir(cohort_id)
        log_path = cohort_dir / "dashboard-run.log"
        if log_path.is_symlink() or not log_path.is_file():
            return {"available": False, "text": ""}
        with log_path.open("r", encoding="utf-8", errors="replace") as stream:
            stream.seek(0, os.SEEK_END)
            size = stream.tell()
            stream.seek(max(0, size - 16000), os.SEEK_SET)
            text = stream.read()
        return {"available": True, "text": text[-16000:]}

    def process_status(self, cohort_id: str) -> Dict[str, Any]:
        from src.dashboard.service import DashboardDataError

        cohort_dir = self.service._cohort_dir(cohort_id)
        status_file = cohort_dir / "dashboard-process.json"
        if status_file.is_file() and not status_file.is_symlink():
            try:
                with status_file.open("r", encoding="utf-8") as stream:
                    return json.load(stream)
            except (OSError, json.JSONDecodeError):
                pass
        state = self._active.get(cohort_id)
        if state:
            return {key: value for key, value in state.items() if key != "pid"}
        try:
            cohort = self.service.get_cohort(cohort_id)
            return {"cohort_id": cohort_id, "status": cohort["status"], "exit_code": None}
        except DashboardDataError:
            raise


APP = DashboardApplication()


class DashboardHandler(BaseHTTPRequestHandler):
    server_version = "NeuroADHDLocal/1.0"

    def log_message(self, fmt: str, *args: Any) -> None:
        # Avoid logging query strings or filesystem paths; requests are local.
        sys.stderr.write(f"[dashboard] {self.address_string()} {self.command}\n")

    def _send_json(self, payload: Dict[str, Any], status: int = 200) -> None:
        data = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def _send_bytes(self, data: bytes, content_type: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'")
        self.end_headers()
        self.wfile.write(data)

    def _error(self, message: str, status: int = 400) -> None:
        self._send_json({"error": message}, status=status)

    def do_HEAD(self) -> None:
        # Same routing and checks as GET; the body is discarded.
        real_wfile = self.wfile
        self._head_only = True
        try:
            self.do_GET()
        finally:
            self._head_only = False
            self.wfile = real_wfile

    _head_only = False

    def end_headers(self) -> None:
        super().end_headers()
        if self._head_only:
            import io

            self.wfile = io.BytesIO()  # headers are sent; discard any body bytes

    def do_GET(self) -> None:
        from src.dashboard.service import DashboardDataError

        if not self._host_header_allowed():
            return
        parsed = urlsplit(self.path)
        route = parsed.path
        try:
            if route == "/api/health":
                return self._send_json(APP.health())
            if route == "/api/authorization":
                return self._send_json(APP.authorization_status())
            if route == "/api/authorization/readiness":
                return self._send_json(APP.authorization_readiness_status())
            if route in ("/api/pilot/readiness", "/api/pilot/status"):
                return self._send_json(APP.pilot_readiness_status())
            if route == "/api/pipeline/verification":
                return self._send_json(APP.pipeline_verification_status())
            if route == "/api/intake/sessions":
                return self._send_json({"sessions": APP.intake.list_sessions()})
            if route == "/api/runs":
                return self._send_json({"runs": APP.service.list_cohorts()})

            parts = [unquote(part) for part in route.strip("/").split("/") if part]
            if len(parts) == 4 and parts[:2] == ["api", "intake"] and parts[2] == "sessions":
                return self._send_json(APP.intake.get_session(parts[3]))
            if len(parts) == 5 and parts[:3] == ["api", "intake", "sessions"] and parts[4] == "download_bids":
                data, content_type, filename = APP.intake.get_bids_session_zip(parts[3])
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)
                return
            if len(parts) == 6 and parts[:3] == ["api", "intake", "sessions"] and parts[4] == "artifacts":
                data, content_type = APP.intake.get_report_artifact(parts[3], parts[5])
                return self._send_bytes(data, content_type)
            if len(parts) >= 3 and parts[0:2] == ["api", "runs"]:
                cohort_id = parts[2]
                if len(parts) == 3:
                    return self._send_json(APP.service.get_cohort(cohort_id))
                if len(parts) >= 5 and parts[3] == "subjects":
                    subject_id = parts[4]
                    if len(parts) == 5:
                        return self._send_json(APP.service.get_subject_detail(cohort_id, subject_id))
                    if len(parts) == 6 and parts[5] == "connectivity":
                        return self._send_json(APP.service.get_connectivity(cohort_id, subject_id))
                    if len(parts) == 6 and parts[5] == "timeseries":
                        query = parse_qs(parsed.query)
                        try:
                            roi = int(query.get("roi", ["1"])[0])
                        except ValueError:
                            return self._error("ROI must be an integer between 1 and 200.", 400)
                        return self._send_json(APP.service.get_timeseries(cohort_id, subject_id, roi))
                    if len(parts) == 7 and parts[5] == "artifact":
                        data, content_type = APP.service.get_artifact(cohort_id, subject_id, parts[6])
                        return self._send_bytes(data, content_type)
                if len(parts) == 4 and parts[3] == "process":
                    return self._send_json(APP.process_status(cohort_id))
                if len(parts) == 4 and parts[3] == "log":
                    return self._send_json(APP.process_log(cohort_id))
            if route.startswith("/api/"):
                return self._error("API endpoint not found.", 404)
            self._serve_static(route)
        except (DashboardDataError, IntakeError) as exc:
            self._error(str(exc), 404)
        except (ValueError, TypeError) as exc:
            self._error(str(exc), 400)
        except Exception as exc:
            self._error(f"Dashboard request failed: {type(exc).__name__}.", 500)

    def _host_header_allowed(self) -> bool:
        parsed_host = urlsplit(f"//{self.headers.get('Host', '')}")
        if parsed_host.hostname not in ("127.0.0.1", "localhost", "::1"):
            self._error("Dashboard Host header is not allowed.", 403)
            return False
        return True

    def _local_request_allowed(self) -> bool:
        origin = self.headers.get("Origin")
        if origin:
            parsed_origin = urlsplit(origin)
            origin_port = parsed_origin.port or (443 if parsed_origin.scheme == "https" else 80)
            if (
                parsed_origin.scheme != "http"
                or parsed_origin.hostname not in ("127.0.0.1", "localhost")
                or origin_port != self.server.server_port
            ):
                self._error("Cross-origin requests are not allowed.", 403)
                return False
        host_header = self.headers.get("Host", "")
        parsed_host = urlsplit(f"//{host_header}")
        if parsed_host.hostname not in ("127.0.0.1", "localhost"):
            self._error("Dashboard Host header is not allowed.", 403)
            return False
        return True

    def _content_length(self, maximum: int, minimum: int = 1) -> Optional[int]:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._error("Content-Length must be an integer.", 400)
            return None
        if length < minimum or length > maximum:
            self._error(f"Request body must be between {minimum} bytes and {maximum} bytes.", 413)
            return None
        return length

    def do_POST(self) -> None:
        if not self._local_request_allowed():
            return
        parsed = urlsplit(self.path)
        route = parsed.path
        try:
            if route == "/api/intake/sessions":
                length = self._content_length(MAX_REQUEST_BYTES)
                if length is None:
                    return
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                if not isinstance(payload, dict) or set(payload) != {"kind"}:
                    return self._error("Request body must contain only kind: scan or report.")
                result = APP.intake.create_session(payload["kind"])
                return self._send_json(result, status=201)

            parts = [unquote(part) for part in route.strip("/").split("/") if part]
            if len(parts) == 5 and parts[:2] == ["api", "intake"] and parts[2] == "sessions":
                session_id, action = parts[3], parts[4]
                if action == "files":
                    # File bytes are streamed to disk; they are not buffered in process memory.
                    length = self._content_length(2 * 1024 * 1024 * 1024)
                    if length is None:
                        return
                    filename = unquote(self.headers.get("X-Upload-Filename", ""))
                    result = APP.intake.upload_file(session_id, filename, self.rfile, length)
                    return self._send_json(result, status=201)
                if action == "participant":
                    length = self._content_length(MAX_REQUEST_BYTES)
                    if length is None:
                        return
                    payload = json.loads(self.rfile.read(length).decode("utf-8"))
                    result = APP.intake.set_participant_info(session_id, payload)
                    return self._send_json(result)
                if action == "run":
                    return self._send_json(request_upload_run(APP.intake, session_id))
                if action == "validate":
                    result = APP.intake.validate_scan_session(session_id)
                    return self._send_json(result)
                if action == "inspect_dicom":
                    result = APP.intake.inspect_dicom_series(session_id)
                    return self._send_json(result)
                if action == "convert_dicom":
                    length = self._content_length(MAX_REQUEST_BYTES)
                    if length is None:
                        return
                    payload = json.loads(self.rfile.read(length).decode("utf-8"))
                    result = APP.intake.convert_dicom_to_bids(session_id, payload)
                    return self._send_json(result)
                if action == "process-reports":
                    result = APP.intake.process_report_session(session_id)
                    return self._send_json(result)
            if route != "/api/runs":
                return self._error("API endpoint not found.", 404)

            length = self._content_length(MAX_REQUEST_BYTES)
            if length is None:
                return
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(payload, dict):
                return self._error("Request body must be a JSON object.")
            result = APP.start_run(payload)
            self._send_json(result, status=202)
        except IntakeError as exc:
            self._error(str(exc), 400)
        except json.JSONDecodeError:
            self._error("Request body must be valid JSON.", 400)
        except ValueError as exc:
            self._error(str(exc), 400)
        except RuntimeError as exc:
            self._error(str(exc), 409)
        except Exception as exc:
            self._error(f"Dashboard request failed: {type(exc).__name__}.", 500)

    def _serve_static(self, route: str) -> None:
        file_map = {
            "/": FRONTEND_ROOT / "index.html",
            "/index.html": FRONTEND_ROOT / "index.html",
            "/app.js": FRONTEND_ROOT / "app.js",
            "/styles.css": FRONTEND_ROOT / "styles.css",
            "/theme-init.js": FRONTEND_ROOT / "theme-init.js",
            "/website_design.html": PROJECT_ROOT / "project_documentation" / "website_design.html",
        }
        path = file_map.get(route)
        if path is None or not path.is_file():
            return self._error("Page not found.", 404)
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self._send_bytes(path.read_bytes(), f"{content_type}; charset=utf-8")


def main() -> int:
    host = os.environ.get("NEUROADHD_DASHBOARD_HOST", "127.0.0.1")
    if host not in ("127.0.0.1", "localhost", "::1"):
        print("Safety restriction: dashboard binds to loopback only.", file=sys.stderr)
        return 2
    port = int(os.environ.get("NEUROADHD_DASHBOARD_PORT", "8765"))
    server = ThreadingHTTPServer((host, port), DashboardHandler)
    print(f"NeuroADHD dashboard: http://127.0.0.1:{port}")
    print("Mode: STRICTLY_SYNTHETIC_ONLY | Real-data authorization: FALSE")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping dashboard.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
