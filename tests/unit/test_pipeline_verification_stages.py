"""Tests ensuring /api/pipeline/verification derives status, badge, stages_verified, and failures accurately."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import threading
import urllib.request
from pathlib import Path
from unittest import mock

import scripts.serve_dashboard as serve_dashboard


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _write_subject_success(
    run_dir: Path,
    subject_id: str,
    *,
    gate5_status: str = "PASSED",
    stc_status: str = "SKIPPED_MISSING_METADATA",
    sdc_status: str = "SKIPPED_NO_ASSOCIATED_FIELDMAP",
    defacing_status: str = "SKIPPED_TOOL_UNAVAILABLE",
    motion_qc_verdict: str = "PASS",
) -> dict:
    run_dir.mkdir(parents=True, exist_ok=True)
    provenance = {
        "timestamp_utc": "2026-12-09T00:00:00+00:00",
        "subject_id": subject_id,
        "pipeline_stages_total": 23,
        "motion_estimation": {"mean_fd_mm": 0.12, "max_fd_mm": 0.25},
        "motion_qc": {
            "verdict": motion_qc_verdict,
            "pipeline_status": "PASSED",
            "reason": f"{motion_qc_verdict}: synthetic fixture",
        },
        "slice_timing_correction": {"status": stc_status},
        "susceptibility_distortion_correction": {"status": sdc_status},
        "defacing": {"status": defacing_status},
        "validation_gates": {
            "gate1_resources": {"status": "PASSED"},
            "gate2_bids_input": {"status": "PASSED"},
            "gate3_atlas_grid": {"status": "PASSED"},
            "gate4_spatial_alignment": {"status": "PASSED"},
            "gate5_roi_coverage": {"status": gate5_status},
            "gate6_feature_schema_conformance": {"status": "PASSED"},
        },
        "output_artifacts": {
            "confounds_tsv": "confounds.tsv",
            "qc_coreg_png": "qc_registration_epi_to_t1w.png",
            "qc_norm_png": "qc_registration_t1w_to_mni.png",
            "qc_tissue_png": "qc_tissue_masks.png",
            "qc_parcellation_png": "qc_parcellation_cc200.png",
            "provenance_json": "provenance.json",
        },
    }
    prov_bytes = json.dumps(provenance, indent=2).encode("utf-8")
    (run_dir / "provenance.json").write_bytes(prov_bytes)

    output_manifest = {
        "status": "SUCCESS",
        "subject_id": subject_id,
        "artifacts": {
            "provenance_json": {
                "filename": "provenance.json",
                "sha256": _sha256_bytes(prov_bytes),
            }
        },
    }
    manifest_bytes = json.dumps(output_manifest, indent=2).encode("utf-8")
    (run_dir / "output_manifest.json").write_bytes(manifest_bytes)
    return {
        "subject_id": subject_id,
        "status": "SUCCESS",
        "run_output_dir": str(run_dir),
        "output_manifest_sha256": _sha256_bytes(manifest_bytes),
    }


def _write_synthetic_cohort_run(
    output_root: Path,
    *,
    cohort_id: str = "cohort_20261209T000000_test",
    created_utc: str = "2026-12-09T00:00:00+00:00",
    subject_id: str = "sub-synthetic001",
    gate5_status: str = "PASSED",
    stc_status: str = "SKIPPED_MISSING_METADATA",
    sdc_status: str = "SKIPPED_NO_ASSOCIATED_FIELDMAP",
    defacing_status: str = "SKIPPED_TOOL_UNAVAILABLE",
    motion_qc_verdict: str = "PASS",
) -> None:
    cohort_dir = output_root / cohort_id
    run_dir = cohort_dir / "runs" / subject_id / "run_01"
    subj_entry = _write_subject_success(
        run_dir,
        subject_id,
        gate5_status=gate5_status,
        stc_status=stc_status,
        sdc_status=sdc_status,
        defacing_status=defacing_status,
        motion_qc_verdict=motion_qc_verdict,
    )
    cohort_manifest = {
        "cohort_run_id": cohort_id,
        "execution_policy": "STRICTLY_SYNTHETIC_ONLY",
        "real_data_authorized": False,
        "run_type": "SYNTHETIC_COHORT_ONLY",
        "status": "SUCCESS",
        "created_utc": created_utc,
        "updated_utc": created_utc,
        "summary": {"total_subjects": 1, "succeeded": 1, "failed": 0, "pending": 0},
        "subjects": [subj_entry],
    }
    (cohort_dir / "cohort_manifest.json").write_text(json.dumps(cohort_manifest, indent=2), encoding="utf-8")


def _write_failed_subject(
    cohort_dir: Path,
    subject_id: str,
    *,
    stage_label: str = "Stage 12: Coregistration",
    error_message: str = "Synthetic registration failure",
    write_report: bool = True,
) -> dict:
    failed_dir = cohort_dir / "runs" / subject_id / "failed_run_20261209_020000"
    failed_dir.mkdir(parents=True, exist_ok=True)
    if write_report:
        failure_report = {
            "status": "FAILED",
            "stage": stage_label,
            "error_type": "RuntimeError",
            "error_message": error_message,
            "timestamp_utc": "2026-12-09T02:00:00+00:00",
        }
        (failed_dir / "pipeline_failure_report.json").write_text(
            json.dumps(failure_report, indent=2),
            encoding="utf-8",
        )
    return {
        "subject_id": subject_id,
        "status": "FAILED",
        "run_output_dir": None,
        "output_manifest_sha256": None,
        "error": f"RuntimeError: {error_message}",
    }


def _empty_validation_env(tmp_path: Path) -> dict[str, str]:
    return {
        "NEUROADHD_VALIDATION_ROOT": str(tmp_path / "missing_step3"),
        "NEUROADHD_STEP4_ROOT": str(tmp_path / "missing_step4"),
        "NEUROADHD_STEP5_ROOT": str(tmp_path / "missing_step5"),
    }


def test_no_runs_at_all_reports_not_run_and_zero_verified(tmp_path: Path) -> None:
    empty_cohorts = tmp_path / "empty_cohorts"
    empty_cohorts.mkdir()

    with mock.patch.object(serve_dashboard, "OUTPUT_ROOT", empty_cohorts), mock.patch.dict(
        os.environ, _empty_validation_env(tmp_path), clear=False
    ):
        app = serve_dashboard.DashboardApplication()
        payload = app.pipeline_verification_status()

        assert payload["status"] == "NOT_RUN"
        assert payload["badge"] == "SYNTHETIC PIPELINE NOT_RUN (0/23 passed, 0 skipped)"
        assert payload["stages_total"] == 23
        assert payload["stages_verified"] == 0
        assert payload["stages_executed"] == 0
        assert payload["stages_passed"] == 0
        assert payload["stage_status_source"] == "NOT_RUN"
        assert len(payload["stages"]) == 23
        for stage in payload["stages"]:
            assert stage["status"] == "NOT_RUN", f"Expected NOT_RUN for stage {stage}, got {stage['status']}"
            assert stage["source"] == "none"

        assert payload["motion_qc"]["status"] == "NOT_RUN"
        assert payload["registration"]["status"] == "NOT_RUN"
        assert payload["parcellation"]["status"] == "NOT_RUN"
        assert payload["correlation_recovery"]["status"] == "NOT_RUN"
        assert payload["determinism"]["status"] == "NOT_RUN"

        with mock.patch.object(serve_dashboard, "APP", app):
            httpd = serve_dashboard.ThreadingHTTPServer(("127.0.0.1", 0), serve_dashboard.DashboardHandler)
            port = httpd.server_address[1]
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            try:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/pipeline/verification",
                    headers={"Host": f"127.0.0.1:{port}"},
                )
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                with opener.open(req, timeout=5) as resp:
                    http_payload = json.loads(resp.read().decode("utf-8"))
                assert http_payload["status"] == "NOT_RUN"
                assert http_payload["badge"] == "SYNTHETIC PIPELINE NOT_RUN (0/23 passed, 0 skipped)"
                assert http_payload["stages_verified"] == 0
                assert all(s["status"] == "NOT_RUN" for s in http_payload["stages"])
            finally:
                httpd.shutdown()
                httpd.server_close()


def test_newest_run_failed_hides_older_success_and_marks_unreached_not_run(tmp_path: Path) -> None:
    cohorts_root = tmp_path / "cohorts"
    cohorts_root.mkdir()

    # Older cohort succeeded cleanly
    _write_synthetic_cohort_run(
        cohorts_root,
        cohort_id="cohort_20261209T010000_old",
        created_utc="2026-12-09T01:00:00+00:00",
    )

    # Even write a Step 3 validation report to confirm unreached stages are NEVER backfilled from it
    val_dir = tmp_path / "step3_val"
    val_dir.mkdir()
    (val_dir / "step3_validation_report.json").write_text(
        json.dumps(
            {
                "status": "VERIFIED",
                "correlation_recovery": {
                    "positive_pair": {"recovered_pearson_r": 0.95, "status": "PASSED"},
                    "negative_pair": {"recovered_pearson_r": -0.92, "status": "PASSED"},
                },
                "determinism": {"deterministic_equality": "PASSED"},
                "stages": [{"stage_num": i, "name": f"Stage {i}", "status": "PASSED"} for i in range(1, 23)],
            }
        ),
        encoding="utf-8",
    )

    # Newer cohort FAILED at Stage 12
    newer_dir = cohorts_root / "cohort_20261209T020000_new"
    newer_dir.mkdir(parents=True, exist_ok=True)
    failed_entry = _write_failed_subject(
        newer_dir,
        "sub-synthetic001",
        stage_label="Stage 12: Coregistration",
        error_message="Coregistration converged poorly",
    )
    (newer_dir / "cohort_manifest.json").write_text(
        json.dumps(
            {
                "cohort_run_id": "cohort_20261209T020000_new",
                "execution_policy": "STRICTLY_SYNTHETIC_ONLY",
                "real_data_authorized": False,
                "run_type": "SYNTHETIC_COHORT_ONLY",
                "status": "FAILED",
                "created_utc": "2026-12-09T02:00:00+00:00",
                "updated_utc": "2026-12-09T02:00:05+00:00",
                "summary": {"total_subjects": 1, "succeeded": 0, "failed": 1, "pending": 0},
                "subjects": [failed_entry],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    env = {
        "NEUROADHD_VALIDATION_ROOT": str(val_dir),
        "NEUROADHD_STEP4_ROOT": str(tmp_path / "missing_step4"),
        "NEUROADHD_STEP5_ROOT": str(tmp_path / "missing_step5"),
    }
    with mock.patch.object(serve_dashboard, "OUTPUT_ROOT", cohorts_root), mock.patch.dict(
        os.environ, env, clear=False
    ):
        payload = serve_dashboard.DashboardApplication().pipeline_verification_status()

    by_stage = {item["stage"]: item for item in payload["stages"]}
    assert payload["status"] == "FAILED"
    assert payload["badge"] == "SYNTHETIC PIPELINE FAILED (0/23 passed, 0 skipped)"
    assert payload["stages_verified"] == 0
    assert "cohort_20261209T020000_new" in payload["stage_status_source"]

    for n in range(1, 12):
        assert by_stage[n]["status"] == "COMPLETED_BEFORE_FAILURE"
        assert by_stage[n]["source"] == "run"
    assert by_stage[12]["status"] == "FAILED"
    assert by_stage[12]["source"] == "run"
    for n in range(13, 24):
        assert by_stage[n]["status"] == "NOT_RUN", f"Stage {n} after failure must be NOT_RUN"
        assert by_stage[n]["source"] == "none"

    assert payload["motion_qc"]["status"] == "COMPLETED_BEFORE_FAILURE"
    assert payload["registration"]["status"] == "FAILED"
    assert payload["parcellation"]["status"] == "NOT_RUN"
    assert payload["correlation_recovery"]["status"] == "NOT_RUN"
    assert payload["determinism"]["status"] == "NOT_RUN"


def test_one_failed_subject_among_several_reports_failed(tmp_path: Path) -> None:
    cohorts_root = tmp_path / "cohorts"
    cohort_dir = cohorts_root / "cohort_20261209T030000_multi"
    cohort_dir.mkdir(parents=True, exist_ok=True)

    sub1 = _write_subject_success(cohort_dir / "runs" / "sub-synthetic001" / "run_01", "sub-synthetic001")
    sub2 = _write_failed_subject(
        cohort_dir,
        "sub-synthetic002",
        stage_label="Stage 8: Anatomical Brain Extraction",
        error_message="Synthetic brain extraction failure",
    )
    sub3 = {
        "subject_id": "sub-synthetic003",
        "status": "PENDING",
        "run_output_dir": None,
        "output_manifest_sha256": None,
        "error": None,
    }
    (cohort_dir / "cohort_manifest.json").write_text(
        json.dumps(
            {
                "cohort_run_id": "cohort_20261209T030000_multi",
                "execution_policy": "STRICTLY_SYNTHETIC_ONLY",
                "real_data_authorized": False,
                "run_type": "SYNTHETIC_COHORT_ONLY",
                "status": "PARTIAL_FAILURE",
                "created_utc": "2026-12-09T03:00:00+00:00",
                "updated_utc": "2026-12-09T03:00:10+00:00",
                "summary": {"total_subjects": 3, "succeeded": 1, "failed": 1, "pending": 1},
                "subjects": [sub1, sub2, sub3],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    with mock.patch.object(serve_dashboard, "OUTPUT_ROOT", cohorts_root), mock.patch.dict(
        os.environ, _empty_validation_env(tmp_path), clear=False
    ):
        payload = serve_dashboard.DashboardApplication().pipeline_verification_status()

    by_stage = {item["stage"]: item for item in payload["stages"]}
    assert payload["status"] == "FAILED"
    assert payload["badge"] == "SYNTHETIC PIPELINE FAILED (0/23 passed, 0 skipped)"
    assert payload["stages_verified"] == 0
    assert by_stage[7]["status"] == "COMPLETED_BEFORE_FAILURE"
    assert by_stage[8]["status"] == "FAILED"
    for n in range(9, 24):
        assert by_stage[n]["status"] == "NOT_RUN"
    assert payload["parcellation"]["status"] == "NOT_RUN"


def test_newest_run_success_derives_verified_status_and_skips_honestly(tmp_path: Path) -> None:
    cohorts_root = tmp_path / "cohorts"
    cohorts_root.mkdir()
    _write_synthetic_cohort_run(cohorts_root)

    with mock.patch.object(serve_dashboard, "OUTPUT_ROOT", cohorts_root), mock.patch.dict(
        os.environ, _empty_validation_env(tmp_path), clear=False
    ):
        payload = serve_dashboard.DashboardApplication().pipeline_verification_status()

    by_stage = {item["stage"]: item for item in payload["stages"]}
    assert payload["status"] == "VERIFIED"
    assert payload["badge"] == "SYNTHETIC PIPELINE VERIFIED (20/23 passed, 3 skipped)"
    assert payload["stages_verified"] == 20
    assert payload["stages_skipped"] == 3
    assert payload["stages_executed"] == 23
    assert payload["stages_passed"] == 20
    assert by_stage[3]["status"] == "SKIPPED_MISSING_METADATA"
    assert by_stage[4]["status"] == "SKIPPED_NO_ASSOCIATED_FIELDMAP"
    assert by_stage[7]["status"] == "SKIPPED_TOOL_UNAVAILABLE"
    assert payload["motion_qc"]["status"] == "PASSED"
    assert payload["registration"]["status"] == "PASSED"
    assert payload["parcellation"]["status"] == "PASSED"


def test_validation_report_without_run_derives_partial_when_defacing_not_run(tmp_path: Path) -> None:
    empty_cohorts = tmp_path / "empty_cohorts"
    empty_cohorts.mkdir()
    val_dir = tmp_path / "step3_val"
    val_dir.mkdir()
    report = {
        "status": "VERIFIED",
        "slice_timing_correction": {"status": "APPLIED"},
        "susceptibility_distortion_correction": {"status": "SKIPPED_NO_ASSOCIATED_FIELDMAP"},
        "correlation_recovery": {
            "positive_pair": {"recovered_pearson_r": 0.95, "status": "PASSED"},
            "negative_pair": {"recovered_pearson_r": -0.92, "status": "PASSED"},
        },
        "determinism": {"deterministic_equality": "PASSED"},
        "stages": [
            {"stage_num": 1, "name": "BIDS Input & Sidecar Metadata Validation", "status": "PASSED"},
            {"stage_num": 2, "name": "3D Rigid Motion Parameter Estimation (Raw Uncorrected BOLD)", "status": "PASSED"},
            {"stage_num": 3, "name": "Metadata-Driven Slice-Timing Correction (DEC-STC-01)", "status": "PASSED"},
            {"stage_num": 4, "name": "B0 Susceptibility Distortion Correction (DEC-SDC-02)", "status": "PASSED"},
            {"stage_num": 5, "name": "Motion Transform (+ Optional SDC) Application", "status": "PASSED"},
            {"stage_num": 6, "name": "Functional Reference Generation", "status": "PASSED"},
            {"stage_num": 7, "name": "Anatomical Brain Extraction (Median Otsu)", "status": "PASSED"},
            {"stage_num": 8, "name": "Log-Polynomial Bias-Field Correction", "status": "PASSED"},
            {"stage_num": 9, "name": "Tissue Segmentation (CSF, GM, WM)", "status": "PASSED"},
            {"stage_num": 10, "name": "Morphological Tissue Mask Erosion", "status": "PASSED"},
            {"stage_num": 11, "name": "EPI-to-T1w 3D Rigid Coregistration", "status": "PASSED"},
            {"stage_num": 12, "name": "T1w-to-MNI SyN Nonlinear Normalization", "status": "PASSED"},
            {"stage_num": 13, "name": "Composed Pullback Resampling", "status": "PASSED"},
            {"stage_num": 14, "name": "Tissue Mask Standard Grid Resampling", "status": "PASSED"},
            {"stage_num": 15, "name": "aCompCor Physiological Noise Extraction", "status": "PASSED"},
            {"stage_num": 16, "name": "Friston-24 Motion Regressor Expansion", "status": "PASSED"},
            {"stage_num": 17, "name": "Confound Matrix Assembly & Collinearity Check", "status": "PASSED"},
            {"stage_num": 18, "name": "Simultaneous Nuisance Regression & Bandpass", "status": "PASSED"},
            {"stage_num": 19, "name": "CC200 ROI Time Series Extraction", "status": "PASSED"},
            {"stage_num": 20, "name": "Pairwise Fisher-z Connectivity Calculation", "status": "PASSED"},
            {"stage_num": 21, "name": "Quality Control Visual Overlay Generation", "status": "PASSED"},
            {"stage_num": 22, "name": "Schema-Compliant Provenance Generation", "status": "PASSED"},
        ],
    }
    (val_dir / "step3_validation_report.json").write_text(json.dumps(report), encoding="utf-8")

    env = {
        "NEUROADHD_VALIDATION_ROOT": str(val_dir),
        "NEUROADHD_STEP4_ROOT": str(tmp_path / "missing_step4"),
        "NEUROADHD_STEP5_ROOT": str(tmp_path / "missing_step5"),
    }
    with mock.patch.object(serve_dashboard, "OUTPUT_ROOT", empty_cohorts), mock.patch.dict(
        os.environ, env, clear=False
    ):
        payload = serve_dashboard.DashboardApplication().pipeline_verification_status()

    by_stage = {item["stage"]: item for item in payload["stages"]}
    assert payload["status"] == "PARTIAL"
    assert payload["badge"] == "SYNTHETIC PIPELINE PARTIAL (21/23 passed, 1 skipped)"
    assert payload["stages_verified"] == 21
    assert by_stage[7]["status"] == "NOT_RUN"
    assert by_stage[8]["status"] == "PASSED"
    assert by_stage[23]["status"] == "PASSED"


def test_dashboard_ui_displays_not_run_failed_and_verified_statuses() -> None:
    app_js = Path(__file__).resolve().parents[2] / "frontend" / "app.js"
    node_script = r"""
const assert = require("assert");
const path = require("path");

function makeEl(id) {
  return {
    id,
    textContent: "",
    innerHTML: "",
    className: "",
    value: "",
    disabled: false,
    options: [],
    classList: { add() {}, remove() {}, toggle() {}, contains: () => false },
    addEventListener() {},
    appendChild() {},
    replaceChildren() {},
    querySelectorAll: () => [],
    querySelector: () => null,
    getAttribute: () => null,
    getContext: () => ({ scale() {}, clearRect() {}, fillRect() {}, strokeRect() {}, fillText() {}, beginPath() {}, moveTo() {}, lineTo() {}, stroke() {} }),
  };
}

const els = {};
for (const id of [
  "verificationBadge", "verifBadgeTop", "verifPipelineStatus",
  "verifRealDataStatus", "verifAtlasStatus", "verifFeaturesStatus",
  "kpiAtlasFeatures", "kpiAtlasDesc", "stageListWrap",
  "verifCorrPos", "verifCorrNeg", "roiSelect",
]) {
  els[id] = makeEl(id);
}

global.document = {
  readyState: "complete",
  getElementById: (id) => els[id] || null,
  querySelectorAll: () => [],
  querySelector: () => null,
  createElement: () => makeEl("x"),
  addEventListener() {},
};
global.window = { devicePixelRatio: 1 };

let mode = "not_run";
global.fetch = async (url) => {
  if (url === "/api/pipeline/verification") {
    let payload;
    if (mode === "not_run") {
      payload = {
        status: "NOT_RUN",
        badge: "SYNTHETIC PIPELINE NOT_RUN (0/23 passed, 0 skipped)",
        stages_total: 23,
        stages_verified: 0,
        stages_executed: 0,
        stages_passed: 0,
        stage_status_source: "NOT_RUN",
        stages: [
          { stage: 1, name: "BIDS Input", status: "NOT_RUN", source: "none" },
          { stage: 2, name: "Motion", status: "NOT_RUN", source: "none" },
        ],
        parcellation: { atlas: "Craddock CC200", rois: 200, edges: 19900, status: "NOT_RUN" },
        correlation_recovery: { status: "NOT_RUN" },
        report: null,
      };
    } else if (mode === "failed") {
      payload = {
        status: "FAILED",
        badge: "SYNTHETIC PIPELINE FAILED (1/23 passed, 0 skipped)",
        stages_total: 23,
        stages_verified: 1,
        stages_executed: 2,
        stages_passed: 1,
        stage_status_source: "run:cohort_fail (FAILED)",
        stages: [
          { stage: 1, name: "BIDS Input", status: "PASSED", source: "run" },
          { stage: 2, name: "Motion", status: "FAILED", source: "run" },
          { stage: 3, name: "STC", status: "NOT_RUN", source: "none" },
        ],
        parcellation: { atlas: "Craddock CC200", rois: 200, edges: 19900, status: "NOT_RUN" },
        correlation_recovery: { status: "NOT_RUN" },
        report: null,
      };
    } else {
      payload = {
        status: "VERIFIED",
        badge: "SYNTHETIC PIPELINE VERIFIED (22/23 passed, 1 skipped)",
        stages_total: 23,
        stages_verified: 22,
        stages_skipped: 1,
        stages_executed: 23,
        stages_passed: 22,
        stage_status_source: "run:cohort_ok",
        motion_qc: { status: "PASSED", verdict: "PASS" },
        stages: [
          { stage: 1, name: "BIDS Input", status: "PASSED", source: "run" },
          { stage: 3, name: "STC", status: "SKIPPED_MISSING_METADATA", source: "run" },
        ],
        parcellation: { atlas: "Craddock CC200", rois: 200, edges: 19900, status: "PASSED" },
        correlation_recovery: { status: "NOT_RUN" },
        report: null,
      };
    }
    return {
      ok: true,
      status: 200,
      headers: { get: () => "application/json" },
      json: async () => payload,
    };
  }
  return { ok: true, status: 200, headers: { get: () => "application/json" }, json: async () => ({}) };
};

const app = require(path.resolve(process.argv[1]));

(async () => {
  await app.refreshPipelineVerification();
  assert.strictEqual(els.verificationBadge.textContent, "SYNTHETIC PIPELINE NOT_RUN (0/23 passed, 0 skipped)");
  assert.strictEqual(els.verifBadgeTop.textContent, "NOT_RUN (0/23 passed, 0 skipped)");
  assert.strictEqual(els.verifBadgeTop.className, "panel-badge badge-amber");
  assert.ok(els.verifPipelineStatus.textContent.includes("NOT_RUN (0/23 passed, 0 skipped)"));
  assert.strictEqual(els.verifCorrPos.textContent, "NOT_RUN");
  assert.strictEqual(els.verifCorrNeg.textContent, "NOT_RUN");
  assert.ok(els.stageListWrap.innerHTML.includes("stage-item not-run"));

  mode = "failed";
  await app.refreshPipelineVerification();
  assert.strictEqual(els.verificationBadge.textContent, "SYNTHETIC PIPELINE FAILED (1/23 passed, 0 skipped)");
  assert.strictEqual(els.verifBadgeTop.textContent, "FAILED (1/23 passed, 0 skipped)");
  assert.strictEqual(els.verifBadgeTop.className, "panel-badge badge-red");
  assert.ok(els.stageListWrap.innerHTML.includes("stage-item failed"));
  assert.ok(els.stageListWrap.innerHTML.includes("stage-item not-run"));

  mode = "verified";
  await app.refreshPipelineVerification();
  assert.strictEqual(els.verificationBadge.textContent, "SYNTHETIC PIPELINE VERIFIED (22/23 passed, 1 skipped)");
  assert.strictEqual(els.verifBadgeTop.textContent, "VERIFIED (22/23 passed, 1 skipped)");
  assert.strictEqual(els.verifBadgeTop.className, "panel-badge badge-green");
  assert.ok(els.stageListWrap.innerHTML.includes("stage-item completed"));
  assert.ok(els.stageListWrap.innerHTML.includes("stage-item skipped"));
})();
"""
    proc = subprocess.run(["node", "-e", node_script, str(app_js)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Node UI verification test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_real_runner_forced_stage8_failure_reports_honest_prefailure_statuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real cohort failure at Stage 8 surfaces STC/SDC/Defacing reports and COMPLETED_BEFORE_FAILURE."""
    from scripts.run_synthetic_cohort import run_synthetic_cohort

    monkeypatch.setenv("NEUROADHD_HMAC_KEY", "test_hmac_key")
    cohorts_root = tmp_path / "cohorts"
    cohort_dir = cohorts_root / "cohort_20261209T060000_stage8fail"
    cohort_dir.mkdir(parents=True)

    with mock.patch("scripts.run_poc_v2.extract_anatomical_brain", side_effect=RuntimeError("forced stage 8 failure")):
        cohort_res = run_synthetic_cohort(
            cohort_dir,
            n_subjects=1,
            t_vol=50,
            seed=42,
            atlas_mode="synthetic_phantom",
            registration_profile="fast",
        )
    assert cohort_res["status"] == "FAILED"

    with mock.patch.object(serve_dashboard, "OUTPUT_ROOT", cohorts_root), mock.patch.dict(
        os.environ, _empty_validation_env(tmp_path), clear=False
    ):
        payload = serve_dashboard.DashboardApplication().pipeline_verification_status()

    by_stage = {item["stage"]: item for item in payload["stages"]}
    assert payload["status"] == "FAILED"
    assert "(2/23 passed, 1 skipped)" in payload["badge"]
    assert payload["stages_verified"] == 2
    assert payload["stages_passed"] == 2
    assert payload["stages_skipped"] == 1

    # Stage 3 applied STC report, Stage 4 skipped SDC report, Stage 7 Quickshear defacing report
    assert by_stage[3]["status"] == "APPLIED"
    assert by_stage[4]["status"] == "SKIPPED_NO_ASSOCIATED_FIELDMAP"
    assert by_stage[7]["status"] == "APPLIED"

    # Earlier stages without per-stage reports do not claim PASSED
    for n in (1, 2, 5, 6):
        assert by_stage[n]["status"] == "COMPLETED_BEFORE_FAILURE"

    assert by_stage[8]["status"] == "FAILED"
    for n in range(9, 24):
        assert by_stage[n]["status"] == "NOT_RUN"


def test_dashboard_ui_never_reports_23_of_23_when_stages_skipped_and_styles_prefailure() -> None:
    """Dashboard JS renders stages_skipped, distinct CSS classes, and never shows 23/23 when skips exist."""
    app_js = Path(__file__).resolve().parents[2] / "frontend" / "app.js"
    styles_css = Path(__file__).resolve().parents[2] / "frontend" / "styles.css"
    css_text = styles_css.read_text(encoding="utf-8")
    assert ".stage-item.completed-before-failure" in css_text
    assert ".stage-item.skipped" in css_text
    assert ".stage-item.completed" in css_text

    node_script = r"""
const assert = require("assert");
const path = require("path");
function makeEl() { return { textContent: "", innerHTML: "", className: "", classList: { add() {}, remove() {}, toggle() {}, contains() { return false; } }, style: {}, disabled: false, value: "", options: [], children: [], appendChild() {}, addEventListener() {}, querySelectorAll() { return []; }, setAttribute() {} }; }
const els = new Proxy({}, { get(t, p) { if (!t[p]) t[p] = makeEl(); return t[p]; } });
global.document = {
  getElementById: (id) => els[id],
  createElement: () => makeEl(),
  querySelectorAll: () => [],
  addEventListener: () => {},
};
global.window = { devicePixelRatio: 1 };
let mode = "skipped_verified";
const PASS_STATUSES = new Set(["PASSED", "APPLIED", "VERIFIED", "COMPLETE"]);
function makeStages(overrides) {
  const list = [];
  for (let i = 1; i <= 23; i++) {
    list.push({ stage: i, name: `Stage ${i}`, status: overrides[i] || "PASSED", source: "run" });
  }
  return list;
}
function assertStageCountInvariant(payload) {
  const passed = payload.stages.filter((s) => PASS_STATUSES.has(s.status)).length;
  const skipped = payload.stages.filter((s) => String(s.status).startsWith("SKIPPED_")).length;
  const other = payload.stages.filter((s) => s.status === "NOT_RUN" || s.status === "COMPLETED_BEFORE_FAILURE" || String(s.status).startsWith("FAILED") || String(s.status).startsWith("REJECTED_")).length;
  assert.strictEqual(passed, payload.stages_verified);
  assert.strictEqual(skipped, payload.stages_skipped);
  assert.strictEqual(passed + skipped + other, 23);
  assert.strictEqual(payload.stages_total, 23);
}
const payloads = {
  skipped_verified: {
    status: "VERIFIED",
    badge: "SYNTHETIC PIPELINE VERIFIED (20/23 passed, 3 skipped)",
    stages_total: 23,
    stages_verified: 20,
    stages_skipped: 3,
    stages_passed: 20,
    stage_status_source: "run:cohort_ok",
    motion_qc: { status: "PASSED", verdict: "PASS" },
    stages: makeStages({ 3: "SKIPPED_MISSING_METADATA", 4: "SKIPPED_NO_ASSOCIATED_FIELDMAP", 7: "SKIPPED_TOOL_UNAVAILABLE" }),
    parcellation: { atlas: "Craddock CC200", rois: 200, edges: 19900, status: "PASSED" },
  },
  failed_prefailure: {
    status: "FAILED",
    badge: "SYNTHETIC PIPELINE FAILED (1/23 passed, 2 skipped)",
    stages_total: 23,
    stages_verified: 1,
    stages_skipped: 2,
    stages_passed: 1,
    stage_status_source: "run:cohort_fail (FAILED)",
    stages: makeStages({
      1: "COMPLETED_BEFORE_FAILURE",
      2: "COMPLETED_BEFORE_FAILURE",
      3: "APPLIED",
      4: "SKIPPED_NO_ASSOCIATED_FIELDMAP",
      5: "COMPLETED_BEFORE_FAILURE",
      6: "COMPLETED_BEFORE_FAILURE",
      7: "SKIPPED_TOOL_UNAVAILABLE",
      8: "FAILED",
      9: "NOT_RUN", 10: "NOT_RUN", 11: "NOT_RUN", 12: "NOT_RUN", 13: "NOT_RUN",
      14: "NOT_RUN", 15: "NOT_RUN", 16: "NOT_RUN", 17: "NOT_RUN", 18: "NOT_RUN",
      19: "NOT_RUN", 20: "NOT_RUN", 21: "NOT_RUN", 22: "NOT_RUN", 23: "NOT_RUN",
    }),
    parcellation: { atlas: "Craddock CC200", rois: 200, edges: 19900, status: "NOT_RUN" },
  },
};
global.fetch = async (url) => {
  if (url === "/api/pipeline/verification") {
    const payload = payloads[mode];
    assertStageCountInvariant(payload);
    return { ok: true, status: 200, headers: { get: () => "application/json" }, json: async () => payload };
  }
  return { ok: true, status: 200, headers: { get: () => "application/json" }, json: async () => ({}) };
};
const app = require(path.resolve(process.argv[1]));
(async () => {
  await app.refreshPipelineVerification();
  assert.ok(!els.verificationBadge.textContent.includes("23/23"));
  assert.ok(!els.verifBadgeTop.textContent.includes("23/23"));
  assert.ok(!els.verifPipelineStatus.textContent.includes("23/23"));
  assert.ok(els.verifBadgeTop.textContent.includes("20/23 passed, 3 skipped"));
  assert.ok(els.verifPipelineStatus.textContent.includes("20/23 passed, 3 skipped"));
  assert.ok(els.stageListWrap.innerHTML.includes("stage-item completed"));
  assert.ok(els.stageListWrap.innerHTML.includes("stage-item skipped"));

  mode = "failed_prefailure";
  await app.refreshPipelineVerification();
  assert.ok(!els.verificationBadge.textContent.includes("23/23"));
  assert.ok(!els.verifBadgeTop.textContent.includes("23/23"));
  assert.ok(!els.verifPipelineStatus.textContent.includes("23/23"));
  assert.ok(els.stageListWrap.innerHTML.includes("stage-item completed-before-failure"));
  assert.ok(els.stageListWrap.innerHTML.includes("stage-item completed"));
  assert.ok(els.stageListWrap.innerHTML.includes("stage-item skipped"));
  assert.ok(els.stageListWrap.innerHTML.includes("stage-item failed"));
  assert.ok(els.stageListWrap.innerHTML.includes("stage-item not-run"));
})();
"""
    proc = subprocess.run(["node", "-e", node_script, str(app_js)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Node UI skipped/prefailure test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_verification_heading_respects_motion_qc_verdict(tmp_path: Path) -> None:
    """REJECT shows amber STAGES RAN heading; PASS shows VERIFIED; skipped+PASS preserves skipped count."""
    # Case 1: 23/23 stages passed with Motion QC PASS -> VERIFIED
    cohorts_pass = tmp_path / "cohorts_pass"
    cohorts_pass.mkdir()
    _write_synthetic_cohort_run(
        cohorts_pass,
        cohort_id="cohort_pass_all",
        stc_status="APPLIED",
        sdc_status="APPLIED_DIRECT_FIELDMAP",
        defacing_status="APPLIED",
        motion_qc_verdict="PASS",
    )
    with mock.patch.object(serve_dashboard, "OUTPUT_ROOT", cohorts_pass), mock.patch.dict(
        os.environ, _empty_validation_env(tmp_path), clear=False
    ):
        payload_pass = serve_dashboard.DashboardApplication().pipeline_verification_status()
    assert payload_pass["status"] == "VERIFIED"
    assert payload_pass["badge"] == "SYNTHETIC PIPELINE VERIFIED (23/23 passed, 0 skipped)"

    # Case 2: 20/23 passed, 3 skipped with Motion QC PASS -> VERIFIED with skipped count preserved
    cohorts_skip_pass = tmp_path / "cohorts_skip_pass"
    cohorts_skip_pass.mkdir()
    _write_synthetic_cohort_run(
        cohorts_skip_pass,
        cohort_id="cohort_skip_pass",
        motion_qc_verdict="PASS",
    )
    with mock.patch.object(serve_dashboard, "OUTPUT_ROOT", cohorts_skip_pass), mock.patch.dict(
        os.environ, _empty_validation_env(tmp_path), clear=False
    ):
        payload_skip_pass = serve_dashboard.DashboardApplication().pipeline_verification_status()
    assert payload_skip_pass["status"] == "VERIFIED"
    assert payload_skip_pass["badge"] == "SYNTHETIC PIPELINE VERIFIED (20/23 passed, 3 skipped)"

    # Case 3: 23/23 stages passed with Motion QC REJECT -> STAGES_RAN amber heading, not VERIFIED
    cohorts_reject = tmp_path / "cohorts_reject"
    cohorts_reject.mkdir()
    _write_synthetic_cohort_run(
        cohorts_reject,
        cohort_id="cohort_reject_all",
        stc_status="APPLIED",
        sdc_status="APPLIED_DIRECT_FIELDMAP",
        defacing_status="APPLIED",
        motion_qc_verdict="REJECT",
    )
    with mock.patch.object(serve_dashboard, "OUTPUT_ROOT", cohorts_reject), mock.patch.dict(
        os.environ, _empty_validation_env(tmp_path), clear=False
    ):
        payload_reject = serve_dashboard.DashboardApplication().pipeline_verification_status()
    assert payload_reject["status"] == "STAGES_RAN"
    assert payload_reject["badge"] == "STAGES RAN (23/23 passed, 0 skipped) · MOTION QC: REJECT"
    assert payload_reject["motion_qc"]["verdict"] == "REJECT"
    assert payload_reject["stages_passed"] == 23

