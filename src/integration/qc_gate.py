"""QC gate for frozen model inference (Step 8, gating part only).

Inference is also refused for degenerate scans (see ``check_degenerate_scan``).

Inference runs only when motion QC ``pipeline_status`` is ``PASSED`` or ``WARN``.
Any other or missing status blocks it. Scrubbed frames are not yet censored from
the feature vector.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping

import numpy as np

from src.integration.model_verifier import check_degenerate_scan, run_frozen_inference

INFERENCE_ALLOWED_STATUSES = ("PASSED", "WARN")
BLOCKED_STATUS = "BLOCKED_MOTION_QC"
BLOCKED_DEGENERATE_STATUS = "BLOCKED_DEGENERATE_SCAN"

_QC_FIELDS = (
    "verdict",
    "pipeline_status",
    "reason",
    "mean_fd_mm",
    "max_fd_mm",
    "scrubbed_frames",
    "total_frames",
    "scrubbed_fraction",
    "usable_duration_s",
    "is_synthetic_run",
    "short_duration_expected_synthetic",
    "real_data_duration_rule_would_reject",
    "provisional_notice",
)


def _is_allowed(report: Mapping[str, Any]) -> bool:
    if report.get("pipeline_status") not in INFERENCE_ALLOWED_STATUSES:
        return False
    verdict = report.get("verdict")
    if verdict in ("PASS", "WARN"):
        return True
    # A REJECT verdict may proceed only for the expected short synthetic run.
    return (
        verdict == "REJECT"
        and report.get("is_synthetic_run") is True
        and report.get("short_duration_expected_synthetic") is True
    )


def run_qc_gated_inference(
    motion_qc_report: Mapping[str, Any],
    z_vector: np.ndarray,
    pipeline: Any,
    model: Any,
) -> Dict[str, Any]:
    """Run frozen inference if motion QC allows it, and attach the QC result either way.

    A blocked result carries no class or probability, and the model is not called.
    """
    report = motion_qc_report or {}
    motion_qc = {key: report.get(key) for key in _QC_FIELDS}

    if not _is_allowed(report):
        return {
            "status": BLOCKED_STATUS,
            "evaluation_mode": "SYNTHETIC_DEMONSTRATION_ONLY",
            "diagnostic_disclaimer": "SYNTHETIC_DEMONSTRATION_ONLY: Not approved or validated for clinical diagnostic use.",
            "predicted_class": None,
            "class_label": None,
            "adhd_probability": None,
            "control_probability": None,
            "block_reason": report.get("reason") or "Motion QC result is missing or unrecognised.",
            "motion_qc": motion_qc,
        }

    degenerate = check_degenerate_scan(z_vector)
    if degenerate:
        return {
            "status": BLOCKED_DEGENERATE_STATUS,
            "evaluation_mode": "SYNTHETIC_DEMONSTRATION_ONLY",
            "diagnostic_disclaimer": "SYNTHETIC_DEMONSTRATION_ONLY: Not approved or validated for clinical diagnostic use.",
            "predicted_class": None,
            "class_label": None,
            "adhd_probability": None,
            "control_probability": None,
            "block_reason": degenerate,
            "motion_qc": motion_qc,
        }

    result = run_frozen_inference(z_vector, pipeline, model)
    result["motion_qc"] = motion_qc
    return result
