"""A distortion-correction stage that was applied (APPLIED_<METHOD>) must count as passed."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_synthetic_cohort import build_parser  # noqa: E402
from scripts.serve_dashboard import is_stage_pass_status, summarize_verification_stages  # noqa: E402


def test_applied_method_statuses_are_pass_but_skips_are_not() -> None:
    for status in ("APPLIED", "APPLIED_DIRECT_FIELDMAP", "APPLIED_PEPOLAR_TOPUP", "APPLIED_PHASEDIFF"):
        assert is_stage_pass_status(status)
    for status in ("SKIPPED_NO_ASSOCIATED_FIELDMAP", "WARN", "FAILED", "NOT_RUN", "", None):
        assert not is_stage_pass_status(status)


def test_summary_counts_applied_direct_fieldmap_as_verified() -> None:
    stages = [{"stage": i, "status": "PASSED"} for i in range(1, 24)]
    stages[3]["status"] = "APPLIED_DIRECT_FIELDMAP"
    summary = summarize_verification_stages(stages)
    assert summary["overall_status"] == "VERIFIED"
    assert summary["stages_verified"] == 23
    assert summary["stages_skipped"] == 0


def test_synthetic_fieldmap_flag_is_opt_in_and_restricted() -> None:
    parser = build_parser()
    assert parser.parse_args([]).synthetic_fieldmap is None
    assert parser.parse_args(["--synthetic-fieldmap", "direct_hz"]).synthetic_fieldmap == "direct_hz"
