"""Tests for verification panel motion QC verdict and Previous run date display."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
from unittest import mock

from scripts import serve_dashboard


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_verification_endpoint_exposes_created_utc_and_motion_qc_without_model_prediction(
    tmp_path: Path,
) -> None:
    cohorts_root = tmp_path / "cohorts"
    cohort_dir = cohorts_root / "cohort_fieldmap_demo"
    run_dir = cohort_dir / "runs" / "sub-synthetic001" / "run_01"
    run_dir.mkdir(parents=True, exist_ok=True)

    prov = {
        "motion_estimation": {"mean_fd_mm": 0.0731},
        "motion_qc": {
            "verdict": "REJECT",
            "pipeline_status": "PASSED",
            "reason": "REJECT: usable duration 120.00 s < 240.00 s (expected short synthetic duration)",
            "provisional_notice": "PROVISIONAL thresholds - not validated on real data",
            "is_synthetic_run": True,
            "short_duration_expected_synthetic": True,
            "real_data_duration_rule_would_reject": True,
            "mean_fd_mm": 0.0731,
            "max_fd_mm": 0.2674,
            "scrubbed_frames": 0,
            "scrubbed_fraction": 0.0,
            "usable_duration_s": 120.0,
            "tr_seconds": 2.0,
        },
        "slice_timing_correction": {"status": "APPLIED"},
        "susceptibility_distortion_correction": {"status": "APPLIED_DIRECT_FIELDMAP"},
        "defacing": {"status": "APPLIED"},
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
    prov_bytes = json.dumps(prov).encode("utf-8")
    (run_dir / "provenance.json").write_bytes(prov_bytes)
    manifest_bytes = json.dumps(
        {
            "status": "SUCCESS",
            "subject_id": "sub-synthetic001",
            "artifacts": {"provenance_json": {"filename": "provenance.json", "sha256": _sha256_bytes(prov_bytes)}},
        }
    ).encode("utf-8")
    (run_dir / "output_manifest.json").write_bytes(manifest_bytes)
    (cohort_dir / "cohort_manifest.json").write_text(
        json.dumps(
            {
                "cohort_run_id": "cohort_fieldmap_demo",
                "execution_policy": "STRICTLY_SYNTHETIC_ONLY",
                "real_data_authorized": False,
                "run_type": "SYNTHETIC_COHORT_ONLY",
                "status": "SUCCESS",
                "created_utc": "2026-12-14T13:57:06+00:00",
                "updated_utc": "2026-12-14T13:59:00+00:00",
                "summary": {"total_subjects": 1, "succeeded": 1, "failed": 0, "pending": 0},
                "subjects": [
                    {
                        "subject_id": "sub-synthetic001",
                        "status": "SUCCESS",
                        "run_output_dir": str(run_dir),
                        "output_manifest_sha256": _sha256_bytes(manifest_bytes),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    env = {
        "NEUROADHD_VALIDATION_ROOT": str(tmp_path / "missing_step3"),
        "NEUROADHD_STEP4_ROOT": str(tmp_path / "missing_step4"),
        "NEUROADHD_STEP5_ROOT": str(tmp_path / "missing_step5"),
    }
    with mock.patch.object(serve_dashboard, "OUTPUT_ROOT", cohorts_root), mock.patch.dict(
        os.environ, env, clear=False
    ):
        payload = serve_dashboard.DashboardApplication().pipeline_verification_status()

    assert payload["stages_verified"] == 23
    assert payload["stage_status_source"] == "run:cohort_fieldmap_demo"
    assert payload["stage_status_created_utc"] == "2026-12-14T13:57:06+00:00"
    assert payload["motion_qc"]["verdict"] == "REJECT"
    assert "usable duration 120.00 s < 240.00 s" in payload["motion_qc"]["reason"]


def test_verification_endpoint_multi_subject_mixed_skipped_and_failed_stages(
    tmp_path: Path,
) -> None:
    cohorts_root = tmp_path / "cohorts"

    def _build_cohort(cohort_id: str, subj1_sdc: str, subj1_gate4: str, subj2_sdc: str, subj2_gate4: str) -> None:
        cohort_dir = cohorts_root / cohort_id

        def _write_subj(subj_id: str, sdc_status: str, gate4_status: str) -> dict:
            run_dir = cohort_dir / "runs" / subj_id / "run_01"
            run_dir.mkdir(parents=True, exist_ok=True)
            prov = {
                "motion_estimation": {"mean_fd_mm": 0.08},
                "motion_qc": {"verdict": "PASS", "pipeline_status": "PASSED", "reason": "PASS"},
                "slice_timing_correction": {"status": "APPLIED"},
                "susceptibility_distortion_correction": {"status": sdc_status},
                "defacing": {"status": "APPLIED"},
                "validation_gates": {
                    "gate2_bids_input": {"status": "PASSED"},
                    "gate4_spatial_alignment": {"status": gate4_status},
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
            prov_bytes = json.dumps(prov).encode("utf-8")
            (run_dir / "provenance.json").write_bytes(prov_bytes)
            manifest_bytes = json.dumps(
                {
                    "status": "SUCCESS",
                    "subject_id": subj_id,
                    "artifacts": {"provenance_json": {"filename": "provenance.json", "sha256": _sha256_bytes(prov_bytes)}},
                }
            ).encode("utf-8")
            (run_dir / "output_manifest.json").write_bytes(manifest_bytes)
            return {
                "subject_id": subj_id,
                "status": "SUCCESS",
                "run_output_dir": str(run_dir),
                "output_manifest_sha256": _sha256_bytes(manifest_bytes),
            }

        sub1 = _write_subj("sub-synthetic001", subj1_sdc, subj1_gate4)
        sub2 = _write_subj("sub-synthetic002", subj2_sdc, subj2_gate4)
        (cohort_dir / "cohort_manifest.json").write_text(
            json.dumps(
                {
                    "cohort_run_id": cohort_id,
                    "execution_policy": "STRICTLY_SYNTHETIC_ONLY",
                    "real_data_authorized": False,
                    "run_type": "SYNTHETIC_COHORT_ONLY",
                    "status": "SUCCESS",
                    "created_utc": "2026-12-14T14:10:00+00:00",
                    "updated_utc": "2026-12-14T14:12:00+00:00",
                    "summary": {"total_subjects": 2, "succeeded": 2, "failed": 0, "pending": 0},
                    "subjects": [sub1, sub2],
                }
            ),
            encoding="utf-8",
        )

    env = {
        "NEUROADHD_VALIDATION_ROOT": str(tmp_path / "missing_step3"),
        "NEUROADHD_STEP4_ROOT": str(tmp_path / "missing_step4"),
        "NEUROADHD_STEP5_ROOT": str(tmp_path / "missing_step5"),
    }

    # Case 1: Subject 1 SKIPPED Stage 4, Subject 2 APPLIED Stage 4 -> Stage 4 must show SKIPPED
    _build_cohort("cohort_01_mixed_skip", "SKIPPED_NO_ASSOCIATED_FIELDMAP", "PASSED", "APPLIED_DIRECT_FIELDMAP", "PASSED")
    with mock.patch.object(serve_dashboard, "OUTPUT_ROOT", cohorts_root), mock.patch.dict(
        os.environ, env, clear=False
    ):
        payload_skip = serve_dashboard.DashboardApplication().pipeline_verification_status()
    by_stage_skip = {s["stage"]: s["status"] for s in payload_skip["stages"]}
    assert by_stage_skip[4] == "SKIPPED_NO_ASSOCIATED_FIELDMAP"
    assert payload_skip["stages_verified"] == 22
    assert payload_skip["stages_skipped"] == 1
    assert payload_skip["status"] == "VERIFIED"

    # Case 2: Subject 1 FAILED gate4 (affects Stage 14/etc.), Subject 2 PASSED -> overall FAILED
    _build_cohort("cohort_02_mixed_fail", "APPLIED_DIRECT_FIELDMAP", "FAILED", "APPLIED_DIRECT_FIELDMAP", "PASSED")
    with mock.patch.object(serve_dashboard, "OUTPUT_ROOT", cohorts_root), mock.patch.dict(
        os.environ, env, clear=False
    ):
        payload_fail = serve_dashboard.DashboardApplication().pipeline_verification_status()
    by_stage_fail = {s["stage"]: s["status"] for s in payload_fail["stages"]}
    assert by_stage_fail[14] == "FAILED"
    assert payload_fail["status"] == "FAILED"


def test_verification_endpoint_multi_subject_mixed_pass_and_reject_shows_reject(
    tmp_path: Path,
) -> None:
    cohorts_root = tmp_path / "cohorts"
    cohort_dir = cohorts_root / "cohort_mixed_mqc"

    def _write_subj(subj_id: str, verdict: str, reason: str) -> dict:
        run_dir = cohort_dir / "runs" / subj_id / "run_01"
        run_dir.mkdir(parents=True, exist_ok=True)
        prov = {
            "motion_estimation": {"mean_fd_mm": 0.08},
            "motion_qc": {
                "verdict": verdict,
                "pipeline_status": "PASSED",
                "reason": reason,
                "usable_duration_s": 120.0 if verdict == "REJECT" else 300.0,
            },
            "slice_timing_correction": {"status": "APPLIED"},
            "susceptibility_distortion_correction": {"status": "APPLIED_DIRECT_FIELDMAP"},
            "defacing": {"status": "APPLIED"},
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
        prov_bytes = json.dumps(prov).encode("utf-8")
        (run_dir / "provenance.json").write_bytes(prov_bytes)
        manifest_bytes = json.dumps(
            {
                "status": "SUCCESS",
                "subject_id": subj_id,
                "artifacts": {"provenance_json": {"filename": "provenance.json", "sha256": _sha256_bytes(prov_bytes)}},
            }
        ).encode("utf-8")
        (run_dir / "output_manifest.json").write_bytes(manifest_bytes)
        return {
            "subject_id": subj_id,
            "status": "SUCCESS",
            "run_output_dir": str(run_dir),
            "output_manifest_sha256": _sha256_bytes(manifest_bytes),
        }

    sub1 = _write_subj("sub-synthetic001", "REJECT", "REJECT: usable duration 120.00 s < 240.00 s")
    sub2 = _write_subj("sub-synthetic002", "PASS", "PASS: all motion QC thresholds satisfied")

    (cohort_dir / "cohort_manifest.json").write_text(
        json.dumps(
            {
                "cohort_run_id": "cohort_mixed_mqc",
                "execution_policy": "STRICTLY_SYNTHETIC_ONLY",
                "real_data_authorized": False,
                "run_type": "SYNTHETIC_COHORT_ONLY",
                "status": "SUCCESS",
                "created_utc": "2026-12-14T14:00:00+00:00",
                "updated_utc": "2026-12-14T14:02:00+00:00",
                "summary": {"total_subjects": 2, "succeeded": 2, "failed": 0, "pending": 0},
                "subjects": [sub1, sub2],
            }
        ),
        encoding="utf-8",
    )

    env = {
        "NEUROADHD_VALIDATION_ROOT": str(tmp_path / "missing_step3"),
        "NEUROADHD_STEP4_ROOT": str(tmp_path / "missing_step4"),
        "NEUROADHD_STEP5_ROOT": str(tmp_path / "missing_step5"),
    }
    with mock.patch.object(serve_dashboard, "OUTPUT_ROOT", cohorts_root), mock.patch.dict(
        os.environ, env, clear=False
    ):
        payload = serve_dashboard.DashboardApplication().pipeline_verification_status()

    assert payload["motion_qc"]["verdict"] == "REJECT"
    assert "usable duration 120.00 s < 240.00 s" in payload["motion_qc"]["reason"]


def test_verification_endpoint_multi_subject_mixed_skipped_and_failed_stages(
    tmp_path: Path,
) -> None:
    cohorts_root = tmp_path / "cohorts"

    def _build_cohort(cohort_id: str, subj1_sdc: str, subj1_gate4: str, subj2_sdc: str, subj2_gate4: str) -> None:
        cohort_dir = cohorts_root / cohort_id

        def _write_subj(subj_id: str, sdc_status: str, gate4_status: str) -> dict:
            run_dir = cohort_dir / "runs" / subj_id / "run_01"
            run_dir.mkdir(parents=True, exist_ok=True)
            prov = {
                "motion_estimation": {"mean_fd_mm": 0.08},
                "motion_qc": {"verdict": "PASS", "pipeline_status": "PASSED", "reason": "PASS"},
                "slice_timing_correction": {"status": "APPLIED"},
                "susceptibility_distortion_correction": {"status": sdc_status},
                "defacing": {"status": "APPLIED"},
                "validation_gates": {
                    "gate2_bids_input": {"status": "PASSED"},
                    "gate4_spatial_alignment": {"status": gate4_status},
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
            prov_bytes = json.dumps(prov).encode("utf-8")
            (run_dir / "provenance.json").write_bytes(prov_bytes)
            manifest_bytes = json.dumps(
                {
                    "status": "SUCCESS",
                    "subject_id": subj_id,
                    "artifacts": {"provenance_json": {"filename": "provenance.json", "sha256": _sha256_bytes(prov_bytes)}},
                }
            ).encode("utf-8")
            (run_dir / "output_manifest.json").write_bytes(manifest_bytes)
            return {
                "subject_id": subj_id,
                "status": "SUCCESS",
                "run_output_dir": str(run_dir),
                "output_manifest_sha256": _sha256_bytes(manifest_bytes),
            }

        sub1 = _write_subj("sub-synthetic001", subj1_sdc, subj1_gate4)
        sub2 = _write_subj("sub-synthetic002", subj2_sdc, subj2_gate4)
        (cohort_dir / "cohort_manifest.json").write_text(
            json.dumps(
                {
                    "cohort_run_id": cohort_id,
                    "execution_policy": "STRICTLY_SYNTHETIC_ONLY",
                    "real_data_authorized": False,
                    "run_type": "SYNTHETIC_COHORT_ONLY",
                    "status": "SUCCESS",
                    "created_utc": "2026-12-14T14:10:00+00:00",
                    "updated_utc": "2026-12-14T14:12:00+00:00",
                    "summary": {"total_subjects": 2, "succeeded": 2, "failed": 0, "pending": 0},
                    "subjects": [sub1, sub2],
                }
            ),
            encoding="utf-8",
        )

    env = {
        "NEUROADHD_VALIDATION_ROOT": str(tmp_path / "missing_step3"),
        "NEUROADHD_STEP4_ROOT": str(tmp_path / "missing_step4"),
        "NEUROADHD_STEP5_ROOT": str(tmp_path / "missing_step5"),
    }

    # Case 1: Subject 1 SKIPPED Stage 4, Subject 2 APPLIED Stage 4 -> Stage 4 must show SKIPPED
    _build_cohort("cohort_01_mixed_skip", "SKIPPED_NO_ASSOCIATED_FIELDMAP", "PASSED", "APPLIED_DIRECT_FIELDMAP", "PASSED")
    with mock.patch.object(serve_dashboard, "OUTPUT_ROOT", cohorts_root), mock.patch.dict(
        os.environ, env, clear=False
    ):
        payload_skip = serve_dashboard.DashboardApplication().pipeline_verification_status()
    by_stage_skip = {s["stage"]: s["status"] for s in payload_skip["stages"]}
    assert by_stage_skip[4] == "SKIPPED_NO_ASSOCIATED_FIELDMAP"
    assert payload_skip["stages_verified"] == 22
    assert payload_skip["stages_skipped"] == 1
    assert payload_skip["status"] == "VERIFIED"

    # Case 2: Subject 1 FAILED gate4 (affects Stage 14/etc.), Subject 2 PASSED -> overall FAILED
    _build_cohort("cohort_02_mixed_fail", "APPLIED_DIRECT_FIELDMAP", "FAILED", "APPLIED_DIRECT_FIELDMAP", "PASSED")
    with mock.patch.object(serve_dashboard, "OUTPUT_ROOT", cohorts_root), mock.patch.dict(
        os.environ, env, clear=False
    ):
        payload_fail = serve_dashboard.DashboardApplication().pipeline_verification_status()
    by_stage_fail = {s["stage"]: s["status"] for s in payload_fail["stages"]}
    assert by_stage_fail[14] == "FAILED"
    assert payload_fail["status"] == "FAILED"


def test_dashboard_ui_shows_motion_qc_reject_and_previous_run_date_without_model_prediction() -> None:
    root = Path(__file__).resolve().parents[2]
    index_html = (root / "frontend" / "index.html").read_text(encoding="utf-8")
    assert 'id="verifMotionQcBadge"' in index_html
    assert 'id="verifRunMeta"' in index_html

    app_js = root / "frontend" / "app.js"
    node_script = r"""
const assert = require("assert");
const path = require("path");
function makeEl() {
  return {
    textContent: "",
    innerHTML: "",
    className: "",
    classList: { add() {}, remove() {}, toggle() {}, contains() { return false; } },
    style: {},
    disabled: false,
    value: "",
    options: [],
    children: [],
    appendChild() {},
    addEventListener() {},
    querySelectorAll() { return []; },
    setAttribute() {},
  };
}
const els = new Proxy({}, { get(t, p) { if (!t[p]) t[p] = makeEl(); return t[p]; } });
global.document = {
  getElementById: (id) => els[id],
  createElement: () => makeEl(),
  querySelectorAll: () => [],
  addEventListener: () => {},
};
global.window = { devicePixelRatio: 1 };

let mode = "saved_reject";
const payloads = {
  saved_reject: {
    status: "STAGES_RAN",
    badge: "STAGES RAN (23/23 passed, 0 skipped) · MOTION QC: REJECT",
    stages_total: 23,
    stages_verified: 23,
    stages_skipped: 0,
    stages_passed: 23,
    stage_status_source: "run:cohort_fieldmap_demo",
    stage_status_created_utc: "2026-12-14T13:57:06+00:00",
    stages: [{ stage: 1, name: "BIDS", status: "PASSED", source: "run" }],
    motion_qc: {
      status: "PASSED",
      verdict: "REJECT",
      reason: "REJECT: usable duration 120.00 s < 240.00 s",
    },
    parcellation: { atlas: "Craddock CC200", rois: 200, edges: 19900, status: "PASSED" },
  },
  not_run: {
    status: "NOT_RUN",
    badge: "SYNTHETIC PIPELINE NOT_RUN (0/23 passed, 0 skipped)",
    stages_total: 23,
    stages_verified: 0,
    stages_skipped: 0,
    stages_passed: 0,
    stage_status_source: "NOT_RUN",
    stage_status_created_utc: null,
    stages: [{ stage: 1, name: "BIDS", status: "NOT_RUN", source: "none" }],
    motion_qc: { status: "NOT_RUN" },
    parcellation: { atlas: "Craddock CC200", rois: 200, edges: 19900, status: "NOT_RUN" },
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
  assert.strictEqual(els.verifBadgeTop.textContent, "STAGES RAN (23/23 passed, 0 skipped) · MOTION QC: REJECT");
  assert.strictEqual(els.verifBadgeTop.className, "panel-badge badge-amber");
  assert.strictEqual(els.verificationBadge.textContent, "STAGES RAN (23/23 passed, 0 skipped) · MOTION QC: REJECT");
  assert.strictEqual(els.verificationBadge.className, "auth-locked-badge");
  assert.strictEqual(els.verifMotionQcBadge.textContent, "Motion QC: REJECT");
  assert.ok(els.verifMotionQcBadge.className.includes("badge-red"));
  assert.ok(els.verifRunMeta.className.includes("is-reject"));
  assert.ok(els.verifRunMeta.innerHTML.includes("Previous run"));
  assert.ok(els.verifRunMeta.innerHTML.includes("2026"));
  assert.ok(els.verifRunMeta.innerHTML.includes("usable duration 120.00 s &lt; 240.00 s"));
  assert.ok(els.verifPipelineStatus.textContent.includes("Previous run"));
  assert.ok(els.verifPipelineStatus.textContent.includes("Motion QC: REJECT"));

  mode = "not_run";
  await app.refreshPipelineVerification();
  assert.ok(els.verifMotionQcBadge.className.includes("is-hidden"));
  assert.ok(els.verifRunMeta.className.includes("is-hidden"));
  assert.ok(!els.verifPipelineStatus.textContent.includes("Previous run"));
})();
"""
    proc = subprocess.run(["node", "-e", node_script, str(app_js)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Node UI test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
