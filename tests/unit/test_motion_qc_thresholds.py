"""Tests for Step 3: Motion QC thresholds, verdicts, reports, and dashboard integration."""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
from unittest import mock

import nibabel as nib
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from scripts import serve_dashboard
from src.preprocessing.motion import (
    compute_framewise_displacement,
    estimate_motion_parameters,
)
from src.preprocessing.motion_qc import (
    PROVISIONAL_NOTICE,
    MotionQCConfig,
    compute_noise_floor_fd_contribution,
    evaluate_motion_qc,
    format_motion_qc_summary_html,
    format_motion_qc_summary_text,
    write_motion_qc_reports,
)


def _params_for_constant_step_fd(n_frames: int, step_trans_x: float) -> np.ndarray:
    """Build (n_frames, 6) params where frame 0 has FD=0 and each frame t>=1 has FD=step_trans_x."""
    params = np.zeros((n_frames, 6), dtype=np.float64)
    for t in range(1, n_frames):
        params[t, 0] = params[t - 1, 0] + step_trans_x
    return params


def _params_with_target_mean_and_scrub(
    n_frames: int,
    *,
    scrub_frames: int,
    scrub_fd: float,
    target_mean_fd: float,
) -> np.ndarray:
    """Build (n_frames, 6) params with exact scrubbed frame count and exact mean FD."""
    assert 0 <= scrub_frames <= n_frames - 1
    non_scrub_nonzero = (n_frames - 1) - scrub_frames
    total_fd = target_mean_fd * n_frames
    if non_scrub_nonzero == 0:
        raise ValueError("Need at least one non-scrubbed frame > 0 to adjust mean FD")
    rem_fd = total_fd - scrub_frames * scrub_fd
    assert rem_fd >= 0.0, f"Cannot achieve target_mean_fd={target_mean_fd} with scrub_frames={scrub_frames}, scrub_fd={scrub_fd}"
    base_step = rem_fd / non_scrub_nonzero
    params = np.zeros((n_frames, 6), dtype=np.float64)
    for t in range(1, n_frames):
        step = scrub_fd if t <= scrub_frames else base_step
        params[t, 0] = params[t - 1, 0] + step
    return params


def test_fd_hand_computed_and_reuses_existing_function() -> None:
    params = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.1, -0.2, 0.0, 1.0, 0.0, 0.0],
            [0.1, 0.0, 0.3, 1.0, -0.5, 0.0],
        ],
        dtype=np.float64,
    )
    expected_r50 = np.array(
        [
            0.0,
            0.1 + 0.2 + 50.0 * math.radians(1.0),
            0.2 + 0.3 + 50.0 * math.radians(0.5),
        ],
        dtype=np.float64,
    )
    existing_fd = compute_framewise_displacement(params, radius_mm=50.0)
    np.testing.assert_allclose(existing_fd, expected_r50, rtol=0, atol=1e-12)

    report_r50 = evaluate_motion_qc(params, tr_seconds=2.0)
    np.testing.assert_allclose(report_r50["per_frame_fd_mm"], existing_fd, rtol=0, atol=1e-12)

    cfg_r60 = MotionQCConfig(head_radius_mm=60.0)
    existing_r60 = compute_framewise_displacement(params, radius_mm=60.0)
    report_r60 = evaluate_motion_qc(params, tr_seconds=2.0, config=cfg_r60)
    np.testing.assert_allclose(report_r60["per_frame_fd_mm"], existing_r60, rtol=0, atol=1e-12)
    assert report_r60["per_frame_fd_mm"][1] == pytest.approx(0.1 + 0.2 + 60.0 * math.radians(1.0))


def test_verdict_branches_and_severity_precedence() -> None:
    # PASS: 150 frames * 2.0s = 300s >= 240s, mean FD <= 0.2, scrub <= 10%
    pass_params = _params_for_constant_step_fd(150, 0.1)
    res_pass = evaluate_motion_qc(pass_params, tr_seconds=2.0)
    assert res_pass["verdict"] == "PASS"
    assert res_pass["pipeline_status"] == "PASSED"

    # WARN via mean FD in (0.2, 0.5]
    warn_fd_params = _params_for_constant_step_fd(150, 0.35)
    res_warn_fd = evaluate_motion_qc(warn_fd_params, tr_seconds=2.0)
    assert res_warn_fd["verdict"] == "WARN"
    assert res_warn_fd["pipeline_status"] == "WARN"

    # WARN via scrubbed fraction in (10%, 25%] while mean FD <= 0.2
    warn_scrub_params = _params_with_target_mean_and_scrub(
        150, scrub_frames=20, scrub_fd=0.6, target_mean_fd=0.15
    )
    res_warn_scrub = evaluate_motion_qc(warn_scrub_params, tr_seconds=2.0)
    assert res_warn_scrub["verdict"] == "WARN"
    assert res_warn_scrub["pipeline_status"] == "WARN"
    assert res_warn_scrub["scrubbed_frames"] == 20

    # REJECT via mean FD > 0.5 (with scrub=0 using custom scrub_fd_mm=2.0)
    reject_fd_params = _params_for_constant_step_fd(150, 0.6)
    res_rej_fd = evaluate_motion_qc(
        reject_fd_params, tr_seconds=2.0, config=MotionQCConfig(scrub_fd_mm=2.0)
    )
    assert res_rej_fd["verdict"] == "REJECT"
    assert res_rej_fd["pipeline_status"] == "REJECTED_MOTION"

    # REJECT via scrubbed fraction > 25% while mean FD <= 0.5 and usable duration >= 240s
    rej_scrub_params = _params_with_target_mean_and_scrub(
        160, scrub_frames=45, scrub_fd=0.6, target_mean_fd=0.3
    )
    res_rej_scrub = evaluate_motion_qc(rej_scrub_params, tr_seconds=2.5)
    assert res_rej_scrub["usable_duration_s"] >= 240.0
    assert res_rej_scrub["verdict"] == "REJECT"
    assert res_rej_scrub["pipeline_status"] == "REJECTED_MOTION"

    # REJECT via usable duration < 240 s even when mean FD <= 0.2 and scrub == 0
    short_params = _params_for_constant_step_fd(100, 0.05)
    res_short = evaluate_motion_qc(short_params, tr_seconds=2.0)
    assert res_short["usable_duration_s"] == pytest.approx(200.0)
    assert res_short["verdict"] == "REJECT"
    assert res_short["pipeline_status"] == "REJECTED_MOTION"

    # Most severe wins: WARN mean FD + REJECT usable duration -> REJECT
    warn_plus_short = _params_for_constant_step_fd(100, 0.3)
    res_sev = evaluate_motion_qc(warn_plus_short, tr_seconds=2.0)
    assert res_sev["verdict"] == "REJECT"
    assert res_sev["pipeline_status"] == "REJECTED_MOTION"

    # Selectable scrub_fd_mm=0.2
    cfg_02 = MotionQCConfig(scrub_fd_mm=0.2)
    params_03 = _params_for_constant_step_fd(150, 0.3)
    res_02 = evaluate_motion_qc(params_03, tr_seconds=2.0, config=cfg_02)
    assert res_02["scrubbed_frames"] == 149
    assert res_02["verdict"] == "REJECT"


def test_exact_boundary_values() -> None:
    # mean FD == 0.2 (exact: 96 frames * 0.25 / 120 = 0.2) -> PASS; > 0.2 -> WARN
    p_02 = np.zeros((120, 6), dtype=np.float64)
    for t in range(1, 97):
        p_02[t, 0] = p_02[t - 1, 0] + 0.25
    for t in range(97, 120):
        p_02[t, 0] = p_02[t - 1, 0]
    assert evaluate_motion_qc(p_02, tr_seconds=2.0)["verdict"] == "PASS"
    p_gt_02 = _params_with_target_mean_and_scrub(150, scrub_frames=0, scrub_fd=0.5, target_mean_fd=0.2001)
    assert evaluate_motion_qc(p_gt_02, tr_seconds=2.0)["verdict"] == "WARN"

    # mean FD == 0.5 (exact: 96 frames * 0.625 / 120 = 0.5) -> WARN; > 0.5 -> REJECT (isolate mean FD using scrub_fd_mm=1.0)
    cfg_iso = MotionQCConfig(scrub_fd_mm=1.0)
    p_05 = np.zeros((120, 6), dtype=np.float64)
    for t in range(1, 97):
        p_05[t, 0] = p_05[t - 1, 0] + 0.625
    for t in range(97, 120):
        p_05[t, 0] = p_05[t - 1, 0]
    assert evaluate_motion_qc(p_05, tr_seconds=2.0, config=cfg_iso)["verdict"] == "WARN"
    p_gt_05 = _params_with_target_mean_and_scrub(150, scrub_frames=0, scrub_fd=1.0, target_mean_fd=0.5001)
    assert evaluate_motion_qc(p_gt_05, tr_seconds=2.0, config=cfg_iso)["verdict"] == "REJECT"

    # scrubbed fraction == 10% (12/120) -> PASS; > 10% (13/120) -> WARN
    p_s10 = _params_with_target_mean_and_scrub(120, scrub_frames=12, scrub_fd=0.6, target_mean_fd=0.15)
    assert evaluate_motion_qc(p_s10, tr_seconds=2.5)["verdict"] == "PASS"
    p_s11 = _params_with_target_mean_and_scrub(120, scrub_frames=13, scrub_fd=0.6, target_mean_fd=0.15)
    assert evaluate_motion_qc(p_s11, tr_seconds=2.5)["verdict"] == "WARN"

    # scrubbed fraction == 25% (30/120) -> WARN; > 25% (31/120) -> REJECT
    p_s25 = _params_with_target_mean_and_scrub(120, scrub_frames=30, scrub_fd=0.6, target_mean_fd=0.25)
    assert evaluate_motion_qc(p_s25, tr_seconds=3.0)["verdict"] == "WARN"
    p_s26 = _params_with_target_mean_and_scrub(120, scrub_frames=31, scrub_fd=0.6, target_mean_fd=0.25)
    assert evaluate_motion_qc(p_s26, tr_seconds=3.0)["verdict"] == "REJECT"

    # usable duration == 240.0 s (120 * 2.0) -> PASS; 239.9 s -> REJECT
    p_dur = _params_for_constant_step_fd(120, 0.05)
    assert evaluate_motion_qc(p_dur, tr_seconds=2.0)["verdict"] == "PASS"
    assert evaluate_motion_qc(p_dur, tr_seconds=239.9 / 120.0)["verdict"] == "REJECT"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"head_radius_mm": 0.0},
        {"head_radius_mm": -50.0},
        {"head_radius_mm": float("nan")},
        {"scrub_fd_mm": 0.0},
        {"pass_mean_fd_mm": 0.5, "warn_mean_fd_mm": 0.5},
        {"pass_mean_fd_mm": 0.6, "warn_mean_fd_mm": 0.5},
        {"pass_scrub_fraction": 0.25, "warn_scrub_fraction": 0.25},
        {"pass_scrub_fraction": 0.30, "warn_scrub_fraction": 0.25},
        {"warn_scrub_fraction": 1.1},
        {"min_usable_duration_s": -10.0},
        {"min_usable_duration_s": float("inf")},
    ],
)
def test_invalid_motion_qc_config_raises(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        MotionQCConfig(**kwargs)


@pytest.mark.parametrize("bad_tr", [None, 0.0, -2.0, float("nan"), float("inf")])
def test_missing_or_invalid_tr_returns_incomplete_when_no_motion_reject(bad_tr: object) -> None:
    params = _params_for_constant_step_fd(150, 0.05)
    res = evaluate_motion_qc(params, tr_seconds=bad_tr)  # type: ignore[arg-type]
    assert res["verdict"] == "INCOMPLETE"
    assert res["pipeline_status"] == "INCOMPLETE"
    assert res["usable_duration_s"] is None
    assert "TR" in res["reason"]


@pytest.mark.parametrize("bad_tr", [None, 0.0, -2.0, float("nan"), float("inf")])
def test_missing_or_invalid_tr_still_rejects_on_fd_or_scrub_failure(bad_tr: object) -> None:
    high_fd_params = _params_for_constant_step_fd(150, 0.6)
    res_fd = evaluate_motion_qc(high_fd_params, tr_seconds=bad_tr)  # type: ignore[arg-type]
    assert res_fd["verdict"] == "REJECT"
    assert res_fd["pipeline_status"] == "REJECTED_MOTION"
    assert res_fd["usable_duration_s"] is None
    assert "TR" in res_fd["reason"]

    high_scrub_params = _params_with_target_mean_and_scrub(
        120, scrub_frames=35, scrub_fd=0.6, target_mean_fd=0.3
    )
    res_scrub = evaluate_motion_qc(high_scrub_params, tr_seconds=bad_tr)  # type: ignore[arg-type]
    assert res_scrub["verdict"] == "REJECT"
    assert res_scrub["pipeline_status"] == "REJECTED_MOTION"
    assert "TR" in res_scrub["reason"]


def test_synthetic_short_duration_flag_vs_real_data_240s_rule() -> None:
    short_clean_params = _params_for_constant_step_fd(60, 0.05)
    # Real-data mode (default): 120 s < 240 s -> REJECTED_MOTION
    res_real = evaluate_motion_qc(short_clean_params, tr_seconds=2.0, is_synthetic=False)
    assert res_real["verdict"] == "REJECT"
    assert res_real["pipeline_status"] == "REJECTED_MOTION"
    assert res_real["short_duration_expected_synthetic"] is False
    assert res_real["real_data_duration_rule_would_reject"] is True

    # Synthetic mode with clean motion: verdict remains REJECT with real_data_duration_rule_would_reject=True,
    # and only dashboard pipeline_status is softened to PASSED (or WARN if FD/scrub warns)
    res_syn = evaluate_motion_qc(short_clean_params, tr_seconds=2.0, is_synthetic=True)
    assert res_syn["verdict"] == "REJECT"
    assert res_syn["pipeline_status"] == "PASSED"
    assert res_syn["is_synthetic_run"] is True
    assert res_syn["short_duration_expected_synthetic"] is True
    assert res_syn["real_data_duration_rule_would_reject"] is True
    syn_txt = format_motion_qc_summary_text(res_syn)
    assert "verdict remains REJECT" in syn_txt
    assert "only dashboard pipeline_status is softened" in syn_txt

    short_warn_params = _params_for_constant_step_fd(60, 0.3)
    res_syn_warn = evaluate_motion_qc(short_warn_params, tr_seconds=2.0, is_synthetic=True)
    assert res_syn_warn["verdict"] == "REJECT"
    assert res_syn_warn["pipeline_status"] == "WARN"
    assert res_syn_warn["short_duration_expected_synthetic"] is True
    assert res_syn_warn["real_data_duration_rule_would_reject"] is True

    # Synthetic mode with excessive motion still rejects
    short_high_fd = _params_for_constant_step_fd(60, 0.6)
    res_syn_bad = evaluate_motion_qc(short_high_fd, tr_seconds=2.0, is_synthetic=True)
    assert res_syn_bad["verdict"] == "REJECT"
    assert res_syn_bad["pipeline_status"] == "REJECTED_MOTION"


def test_identical_volumes_noise_floor_and_measured_report() -> None:
    nf = compute_noise_floor_fd_contribution(50.0)
    assert nf["measured_identical_volume_max_rot_deg"] == pytest.approx(0.2896, abs=1e-6)
    assert nf["measured_identical_volume_max_trans_mm"] == pytest.approx(0.0454, abs=1e-6)
    assert nf["measured_identical_volume_fd_mm"] == pytest.approx(0.0, abs=1e-12)
    assert nf["real_scanner_noise_floor_known"] is False

    shape = (32, 36, 28)
    zz, yy, xx = np.ogrid[: shape[0], : shape[1], : shape[2]]
    vol = np.zeros(shape, dtype=np.float32)
    vol[((zz - 14.0) / 7.0) ** 2 + ((yy - 17.0) / 9.0) ** 2 + ((xx - 13.0) / 6.0) ** 2 <= 1.0] = 100.0
    vol[((zz - 18.0) / 3.0) ** 2 + ((yy - 12.0) / 3.5) ** 2 + ((xx - 17.0) / 2.5) ** 2 <= 1.0] = 180.0
    vol = gaussian_filter(vol, sigma=1.0).astype(np.float32)
    data4d = np.repeat(vol[..., None], 6, axis=3)
    img = nib.Nifti1Image(data4d, np.diag([3.0, 3.0, 3.0, 1.0]))

    _, params, fd = estimate_motion_parameters(img)
    qc = evaluate_motion_qc(params, tr_seconds=2.0)
    # Measured FD on identical volumes is 0.0 mm (deterministic optimizer across identical frames)
    assert float(np.max(fd)) == pytest.approx(0.0, abs=1e-12)
    assert qc["max_fd_mm"] == pytest.approx(0.0, abs=1e-12)


def test_motion_qc_report_files_and_required_fields(tmp_path: Path) -> None:
    params = _params_for_constant_step_fd(150, 0.1)
    report = evaluate_motion_qc(params, tr_seconds=2.0)
    paths = write_motion_qc_reports(report, tmp_path)

    json_payload = json.loads(paths["motion_qc_report_json"].read_text(encoding="utf-8"))
    for key in (
        "per_frame_fd_mm",
        "mean_fd_mm",
        "max_fd_mm",
        "scrubbed_frames",
        "scrubbed_fraction",
        "usable_duration_s",
        "thresholds",
        "verdict",
        "reason",
        "provisional_notice",
        "noise_floor_limitation",
        "is_synthetic_run",
        "short_duration_expected_synthetic",
    ):
        assert key in json_payload
    assert json_payload["provisional_notice"] == PROVISIONAL_NOTICE

    txt = paths["motion_qc_summary_txt"].read_text(encoding="utf-8")
    assert PROVISIONAL_NOTICE in txt
    assert "0.2896 deg" in txt
    assert "0.045 mm" in txt
    assert "0.0 mm" in txt
    assert "real scanner noise is unknown" in txt
    assert "TODO(Step 8)" in txt
    assert format_motion_qc_summary_text(report) == txt
    html_out = format_motion_qc_summary_html(report)
    assert PROVISIONAL_NOTICE in html_out
    assert "Motion QC Summary (PASS)" in html_out


def test_dashboard_status_integration_for_warn_incomplete_and_reject() -> None:
    def _stages_with_stage2(st2: str) -> list[dict]:
        return [
            {
                "stage": n,
                "name": f"Stage {n}",
                "status": st2 if n == 2 else ("SKIPPED_TOOL_UNAVAILABLE" if n == 7 else "PASSED"),
                "source": "run",
            }
            for n in range(1, 24)
        ]

    s_warn = serve_dashboard.summarize_verification_stages(_stages_with_stage2("WARN"))
    assert s_warn["overall_status"] == "PARTIAL"
    assert s_warn["stages_verified"] == 21
    assert s_warn["stages_skipped"] == 1
    assert s_warn["stages_warn"] == 1

    s_inc = serve_dashboard.summarize_verification_stages(_stages_with_stage2("INCOMPLETE"))
    assert s_inc["overall_status"] == "PARTIAL"
    assert s_inc["stages_verified"] == 21
    assert s_inc["stages_skipped"] == 1
    assert s_inc["stages_incomplete"] == 1

    s_rej = serve_dashboard.summarize_verification_stages(_stages_with_stage2("REJECTED_MOTION"))
    assert s_rej["overall_status"] == "FAILED"
    assert s_rej["stages_verified"] == 21
    assert s_rej["stages_skipped"] == 1

    # Provenance Stage 2 integration
    prov_warn = {
        "motion_estimation": {"mean_fd_mm": 0.3},
        "motion_qc": {"pipeline_status": "WARN"},
        "slice_timing_correction": {"status": "APPLIED"},
        "susceptibility_distortion_correction": {"status": "SKIPPED_NO_ASSOCIATED_FIELDMAP"},
        "defacing": {"status": "SKIPPED_TOOL_UNAVAILABLE"},
        "validation_gates": {
            "gate2_bids_input": {"status": "PASSED"},
            "gate4_spatial_alignment": {"status": "PASSED"},
            "gate5_roi_coverage": {"status": "PASSED"},
            "gate6_feature_schema_conformance": {"status": "PASSED"},
        },
        "output_artifacts": {
            "confounds_tsv": "confounds.tsv",
            "qc_coreg_png": "a.png",
            "qc_norm_png": "b.png",
            "qc_tissue_png": "c.png",
            "qc_parcellation_png": "d.png",
        },
    }
    stage_map = serve_dashboard.DashboardApplication._stage_statuses_from_run(prov_warn)
    assert stage_map[2] == "WARN"

    # Frontend JS UI integration for WARN, INCOMPLETE, and REJECTED_MOTION
    app_js = Path(__file__).resolve().parents[2] / "frontend" / "app.js"
    node_script = r"""
const assert = require("assert");
const path = require("path");
function makeEl() { return { textContent: "", innerHTML: "", className: "", classList: { add() {}, remove() {}, toggle() {}, contains() { return false; } }, style: {}, disabled: false, value: "", options: [], children: [], appendChild() {}, addEventListener() {}, querySelectorAll() { return []; }, setAttribute() {} }; }
const els = new Proxy({}, { get(t, p) { if (!t[p]) t[p] = makeEl(); return t[p]; } });
global.document = { getElementById: (id) => els[id], createElement: () => makeEl(), querySelectorAll: () => [], addEventListener: () => {} };
global.window = { devicePixelRatio: 1 };
let mode = "warn";
const payloads = {
  warn: {
    status: "PARTIAL",
    badge: "SYNTHETIC PIPELINE PARTIAL (21/23 passed, 1 skipped)",
    stages_total: 23, stages_verified: 21, stages_skipped: 1, stages_passed: 21,
    stage_status_source: "run:cohort_warn",
    stages: [
      { stage: 1, name: "BIDS", status: "PASSED", source: "run" },
      { stage: 2, name: "Motion", status: "WARN", source: "run" },
      { stage: 7, name: "Defacing", status: "SKIPPED_TOOL_UNAVAILABLE", source: "run" },
    ],
    parcellation: { atlas: "Craddock CC200", rois: 200, edges: 19900, status: "PASSED" },
  },
  incomplete: {
    status: "PARTIAL",
    badge: "SYNTHETIC PIPELINE PARTIAL (21/23 passed, 1 skipped)",
    stages_total: 23, stages_verified: 21, stages_skipped: 1, stages_passed: 21,
    stage_status_source: "run:cohort_inc",
    stages: [
      { stage: 2, name: "Motion", status: "INCOMPLETE", source: "run" },
      { stage: 7, name: "Defacing", status: "SKIPPED_TOOL_UNAVAILABLE", source: "run" },
    ],
    parcellation: { atlas: "Craddock CC200", rois: 200, edges: 19900, status: "PASSED" },
  },
  rejected: {
    status: "FAILED",
    badge: "SYNTHETIC PIPELINE FAILED (21/23 passed, 1 skipped)",
    stages_total: 23, stages_verified: 21, stages_skipped: 1, stages_passed: 21,
    stage_status_source: "run:cohort_rej",
    stages: [
      { stage: 2, name: "Motion", status: "REJECTED_MOTION", source: "run" },
    ],
    parcellation: { atlas: "Craddock CC200", rois: 200, edges: 19900, status: "PASSED" },
  },
};
global.fetch = async (url) => {
  if (url === "/api/pipeline/verification") {
    return { ok: true, status: 200, headers: { get: () => "application/json" }, json: async () => payloads[mode] };
  }
  return { ok: true, status: 200, headers: { get: () => "application/json" }, json: async () => ({}) };
};
const app = require(path.resolve(process.argv[1]));
(async () => {
  await app.refreshPipelineVerification();
  assert.ok(els.verifBadgeTop.textContent.includes("PARTIAL (21/23 passed, 1 skipped)"));
  assert.ok(els.stageListWrap.innerHTML.includes("stage-item warn"));
  assert.ok(els.stageListWrap.innerHTML.includes("stage-item skipped"));

  mode = "incomplete";
  await app.refreshPipelineVerification();
  assert.ok(els.verifBadgeTop.textContent.includes("PARTIAL (21/23 passed, 1 skipped)"));
  assert.ok(els.stageListWrap.innerHTML.includes("stage-item incomplete"));

  mode = "rejected";
  await app.refreshPipelineVerification();
  assert.ok(els.verifBadgeTop.textContent.includes("FAILED (21/23 passed, 1 skipped)"));
  assert.ok(els.stageListWrap.innerHTML.includes("stage-item failed"));
})();
"""
    proc = subprocess.run(["node", "-e", node_script, str(app_js)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Node UI motion QC test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
