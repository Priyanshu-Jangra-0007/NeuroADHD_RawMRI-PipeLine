"""Tests ensuring /api/pipeline/verification never hardcodes PASSED without a run or validation report."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import threading
import urllib.request
from pathlib import Path
from unittest import mock

import pytest

import scripts.serve_dashboard as serve_dashboard


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _write_synthetic_cohort_run(
    output_root: Path,
    *,
    cohort_id: str = "cohort_20261209T000000_test",
    subject_id: str = "sub-synthetic001",
    gate5_status: str = "PASSED",
    stc_status: str = "SKIPPED_MISSING_METADATA",
    sdc_status: str = "SKIPPED_NO_ASSOCIATED_FIELDMAP",
    defacing_status: str = "SKIPPED_TOOL_UNAVAILABLE",
) -> None:
    cohort_dir = output_root / cohort_id
    run_dir = cohort_dir / "runs" / subject_id / "run_01"
    run_dir.mkdir(parents=True, exist_ok=True)

    provenance = {
        "timestamp_utc": "2026-12-09T00:00:00+00:00",
        "subject_id": subject_id,
        "pipeline_stages_total": 23,
        "motion_estimation": {"mean_fd_mm": 0.12, "max_fd_mm": 0.25},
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

    cohort_manifest = {
        "cohort_run_id": cohort_id,
        "execution_policy": "STRICTLY_SYNTHETIC_ONLY",
        "real_data_authorized": False,
        "run_type": "SYNTHETIC_COHORT_ONLY",
        "status": "SUCCESS",
        "created_utc": "2026-12-09T00:00:00+00:00",
        "updated_utc": "2026-12-09T00:00:05+00:00",
        "summary": {"total_subjects": 1, "succeeded": 1, "failed": 0, "pending": 0},
        "subjects": [
            {
                "subject_id": subject_id,
                "status": "SUCCESS",
                "run_output_dir": str(run_dir),
                "output_manifest_sha256": _sha256_bytes(manifest_bytes),
            }
        ],
    }
    (cohort_dir / "cohort_manifest.json").write_text(json.dumps(cohort_manifest, indent=2), encoding="utf-8")


def test_pipeline_verification_reports_not_run_without_run_or_reports(tmp_path: Path) -> None:
    empty_cohorts = tmp_path / "empty_cohorts"
    empty_cohorts.mkdir()
    empty_env = {
        "NEUROADHD_VALIDATION_ROOT": str(tmp_path / "missing_step3"),
        "NEUROADHD_STEP4_ROOT": str(tmp_path / "missing_step4"),
        "NEUROADHD_STEP5_ROOT": str(tmp_path / "missing_step5"),
    }

    with mock.patch.object(serve_dashboard, "OUTPUT_ROOT", empty_cohorts), mock.patch.dict(
        os.environ, empty_env, clear=False
    ):
        app = serve_dashboard.DashboardApplication()
        payload = app.pipeline_verification_status()

        assert payload["stages_total"] == 23
        assert len(payload["stages"]) == 23
        assert payload["stages_executed"] == 0
        assert payload["stages_passed"] == 0
        assert payload["stage_status_source"] == "NOT_RUN"
        for stage in payload["stages"]:
            assert stage["status"] == "NOT_RUN", f"Expected NOT_RUN for stage {stage}, got {stage['status']}"
            assert stage["source"] == "none"

        assert payload["motion_qc"]["status"] == "NOT_RUN"
        assert payload["registration"]["status"] == "NOT_RUN"
        assert payload["parcellation"]["status"] == "NOT_RUN"
        assert payload["correlation_recovery"]["status"] == "NOT_RUN"
        assert payload["determinism"]["status"] == "NOT_RUN"

        # Verify over HTTP /api/pipeline/verification too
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
                assert all(s["status"] == "NOT_RUN" for s in http_payload["stages"])
                assert http_payload["stages_executed"] == 0
            finally:
                httpd.shutdown()
                httpd.server_close()


def test_pipeline_verification_reports_statuses_from_actual_run(tmp_path: Path) -> None:
    cohorts_root = tmp_path / "cohorts"
    cohorts_root.mkdir()
    _write_synthetic_cohort_run(cohorts_root)

    empty_env = {
        "NEUROADHD_VALIDATION_ROOT": str(tmp_path / "missing_step3"),
        "NEUROADHD_STEP4_ROOT": str(tmp_path / "missing_step4"),
        "NEUROADHD_STEP5_ROOT": str(tmp_path / "missing_step5"),
    }
    with mock.patch.object(serve_dashboard, "OUTPUT_ROOT", cohorts_root), mock.patch.dict(
        os.environ, empty_env, clear=False
    ):
        app = serve_dashboard.DashboardApplication()
        payload = app.pipeline_verification_status()

    by_stage = {item["stage"]: item for item in payload["stages"]}
    assert payload["stage_status_source"] == "run:cohort_20261209T000000_test/sub-synthetic001"
    assert payload["stages_executed"] == 23
    assert payload["stages_passed"] == 20
    assert by_stage[1]["status"] == "PASSED"
    assert by_stage[2]["status"] == "PASSED"
    assert by_stage[3]["status"] == "SKIPPED_MISSING_METADATA"
    assert by_stage[4]["status"] == "SKIPPED_NO_ASSOCIATED_FIELDMAP"
    assert by_stage[7]["status"] == "SKIPPED_TOOL_UNAVAILABLE"
    assert by_stage[20]["status"] == "PASSED"
    assert by_stage[21]["status"] == "PASSED"
    assert by_stage[22]["status"] == "PASSED"
    assert by_stage[23]["status"] == "PASSED"
    assert all(item["source"] == "run" for item in payload["stages"])
    assert payload["motion_qc"]["status"] == "PASSED"
    assert payload["registration"]["status"] == "PASSED"
    assert payload["parcellation"]["status"] == "PASSED"


def test_pipeline_verification_reflects_failed_gate_from_run(tmp_path: Path) -> None:
    cohorts_root = tmp_path / "cohorts"
    cohorts_root.mkdir()
    _write_synthetic_cohort_run(cohorts_root, gate5_status="FAILED")

    empty_env = {
        "NEUROADHD_VALIDATION_ROOT": str(tmp_path / "missing_step3"),
        "NEUROADHD_STEP4_ROOT": str(tmp_path / "missing_step4"),
        "NEUROADHD_STEP5_ROOT": str(tmp_path / "missing_step5"),
    }
    with mock.patch.object(serve_dashboard, "OUTPUT_ROOT", cohorts_root), mock.patch.dict(
        os.environ, empty_env, clear=False
    ):
        payload = serve_dashboard.DashboardApplication().pipeline_verification_status()

    by_stage = {item["stage"]: item for item in payload["stages"]}
    assert by_stage[20]["status"] == "FAILED"
    assert by_stage[23]["status"] == "FAILED"
    assert payload["parcellation"]["status"] == "FAILED"


def test_pipeline_verification_reports_statuses_from_validation_report(tmp_path: Path) -> None:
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
    assert payload["stage_status_source"] == "validation_report"
    assert by_stage[3]["status"] == "APPLIED"
    assert by_stage[4]["status"] == "SKIPPED_NO_ASSOCIATED_FIELDMAP"
    assert by_stage[7]["status"] == "NOT_RUN"
    assert by_stage[7]["source"] == "none"
    assert by_stage[8]["status"] == "PASSED"
    assert by_stage[23]["status"] == "PASSED"
    assert payload["stages_executed"] == 22
    assert payload["stages_passed"] == 21
    assert payload["correlation_recovery"]["status"] == "PASSED"
    assert payload["determinism"]["status"] == "PASSED"


def test_dashboard_ui_displays_not_run_and_executed_stages() -> None:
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
    const payload = mode === "not_run"
      ? {
          status: "VERIFIED",
          badge: "SYNTHETIC PIPELINE VERIFIED",
          stages_total: 23,
          stages_verified: 23,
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
        }
      : {
          status: "VERIFIED",
          badge: "SYNTHETIC PIPELINE VERIFIED",
          stages_total: 23,
          stages_verified: 23,
          stages_executed: 2,
          stages_passed: 1,
          stage_status_source: "run:cohort_1/sub-synthetic001",
          stages: [
            { stage: 1, name: "BIDS Input", status: "PASSED", source: "run" },
            { stage: 3, name: "STC", status: "SKIPPED_MISSING_METADATA", source: "run" },
            { stage: 7, name: "Defacing", status: "NOT_RUN", source: "none" },
          ],
          parcellation: { atlas: "Craddock CC200", rois: 200, edges: 19900, status: "PASSED" },
          correlation_recovery: { status: "NOT_RUN" },
          report: null,
        };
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
  assert.ok(els.verifBadgeTop.textContent.includes("NOT_RUN"));
  assert.strictEqual(els.verifBadgeTop.className, "panel-badge badge-amber");
  assert.ok(els.verifPipelineStatus.textContent.includes("NOT_RUN"));
  assert.ok(els.verificationBadge.textContent.includes("NOT_RUN"));
  assert.strictEqual(els.verifCorrPos.textContent, "NOT_RUN");
  assert.strictEqual(els.verifCorrNeg.textContent, "NOT_RUN");
  assert.ok(els.stageListWrap.innerHTML.includes("stage-item not-run"));
  assert.ok(!els.stageListWrap.innerHTML.includes("stage-item completed"));

  mode = "run";
  await app.refreshPipelineVerification();
  assert.ok(els.verifBadgeTop.textContent.includes("1/23 PASSED"));
  assert.strictEqual(els.verifBadgeTop.className, "panel-badge badge-green");
  assert.ok(els.stageListWrap.innerHTML.includes("stage-item completed"));
  assert.ok(els.stageListWrap.innerHTML.includes("stage-item skipped"));
  assert.ok(els.stageListWrap.innerHTML.includes("stage-item not-run"));
})();
"""
    proc = subprocess.run(["node", "-e", node_script, str(app_js)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Node UI verification test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
