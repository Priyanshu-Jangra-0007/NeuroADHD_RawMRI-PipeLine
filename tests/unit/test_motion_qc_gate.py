"""Motion QC gate on frozen model inference (synthetic only, stand-in model)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import scripts.run_poc_v2 as poc
import src.integration.model_verifier as model_verifier
from src.integration.qc_gate import BLOCKED_STATUS, run_qc_gated_inference
from src.preprocessing.motion_qc import evaluate_motion_qc


class _Pipeline:
    def __init__(self) -> None:
        self.calls = 0

    def transform(self, x: np.ndarray) -> np.ndarray:
        self.calls += 1
        return x[:, :100]


class _Model:
    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return np.array([[0.7, 0.3]])

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.array([0])


def _params(n_frames: int, step_mm: float) -> np.ndarray:
    params = np.zeros((n_frames, 6))
    params[:, 0] = np.arange(n_frames) * step_mm
    return params


def _gate(report):
    pipeline = _Pipeline()
    return run_qc_gated_inference(report, np.zeros(19900), pipeline, _Model()), pipeline


@pytest.mark.parametrize(
    "n_frames,step,tr,synthetic,verdict,status",
    [
        (150, 0.0, 2.0, False, "PASS", "PASSED"),
        (150, 0.3, 2.0, False, "WARN", "WARN"),
        (60, 0.0, 2.0, True, "REJECT", "PASSED"),
        (60, 0.3, 2.0, True, "REJECT", "WARN"),
    ],
)
def test_allowed_outcomes_predict_and_carry_qc(n_frames, step, tr, synthetic, verdict, status):
    report = evaluate_motion_qc(_params(n_frames, step), tr_seconds=tr, is_synthetic=synthetic)
    result, pipeline = _gate(report)
    assert pipeline.calls == 1
    assert result["status"] == "SUCCESS"
    assert result["control_probability"] == 0.7
    assert result["motion_qc"]["verdict"] == verdict
    assert result["motion_qc"]["pipeline_status"] == status
    assert result["motion_qc"]["provisional_notice"]


@pytest.mark.parametrize(
    "n_frames,step,tr,synthetic",
    [
        (150, 0.6, 2.0, False),  # high motion
        (60, 0.6, 2.0, True),  # high motion is never softened for synthetic runs
        (60, 0.0, 2.0, False),  # short real-mode run
        (150, 0.0, None, False),  # TR missing -> INCOMPLETE
        (150, 0.0, None, True),
    ],
)
def test_blocked_outcomes_never_call_model(n_frames, step, tr, synthetic):
    report = evaluate_motion_qc(_params(n_frames, step), tr_seconds=tr, is_synthetic=synthetic)
    result, pipeline = _gate(report)
    assert pipeline.calls == 0
    assert result["status"] == BLOCKED_STATUS
    assert result["adhd_probability"] is None
    assert result["control_probability"] is None
    assert result["class_label"] is None
    assert result["block_reason"]


@pytest.mark.parametrize(
    "report",
    [
        None,
        {},
        {"verdict": "PASS", "pipeline_status": "SOMETHING_NEW"},
        {"verdict": "REJECT", "pipeline_status": "PASSED", "is_synthetic_run": False},
    ],
)
def test_missing_or_inconsistent_report_fails_closed(report):
    result, pipeline = _gate(report)
    assert pipeline.calls == 0
    assert result["status"] == BLOCKED_STATUS


@pytest.mark.parametrize("atlas_mode", ["canonical", "synthetic_phantom"])
def test_pipeline_writes_gated_prediction(tmp_path: Path, monkeypatch, atlas_mode):
    """Full synthetic runs with unmodified motion QC.

    Both phantoms are static and only short (duration verdict softened for synthetic runs),
    so both pass the motion gate and predict. Blocking on real motion is covered by the
    direct gate tests above.
    """
    pipeline = _Pipeline()
    monkeypatch.setattr(model_verifier, "verify_and_load_frozen_model", lambda _dir: (pipeline, _Model()))
    atlas = None
    if atlas_mode == "canonical":
        atlas = Path(__file__).resolve().parents[2] / "data" / "atlases" / "cc200_roi_atlas.nii.gz"

    inputs = poc.generate_synthetic_phantom_session(
        tmp_path / "inputs",
        subject_id="sub-gate",
        session_id="ses-1",
        t_vol=60,
        seed=42,
        canonical_atlas_path=atlas,
    )
    result = poc.run_poc_v2_pipeline(
        bold_path=inputs["bold_nii"],
        bold_json_path=inputs["bold_json"],
        t1w_path=inputs["t1w_nii"],
        atlas_path=inputs["cc200_atlas"],
        template_path=inputs["mni_template"],
        output_dir=tmp_path / "out",
        subject_id="sub-gate",
        manifest_path=inputs.get("synthetic_manifest"),
        atlas_mode=atlas_mode,
        model_dir=tmp_path / "stand_in_model",
        require_model_inference=True,
        registration_profile="fast",
    )

    out_dir = Path(result["output_dir"])
    prediction = json.loads((out_dir / "model_prediction.json").read_text(encoding="utf-8"))
    manifest = json.loads((out_dir / "output_manifest.json").read_text(encoding="utf-8"))
    assert result["status"] == "SUCCESS"
    assert "model_prediction" in manifest["artifacts"]
    assert prediction["motion_qc"]["verdict"] == "REJECT"
    assert prediction["status"] == "SUCCESS"
    assert prediction["motion_qc"]["short_duration_expected_synthetic"] is True
    assert pipeline.calls == 1


def test_frontend_shows_blocked_and_qc_details():
    import shutil
    import subprocess

    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not available")
    app_js = Path(__file__).resolve().parents[2] / "frontend" / "app.js"
    script = """
const assert = require("assert");
const els = {};
global.document = {
  getElementById: (id) => (els[id] ||= { textContent: "", innerHTML: "" }),
  addEventListener: () => {},
  querySelectorAll: () => [],
};
const app = require(process.argv[1]);
const qc = { verdict: "REJECT", pipeline_status: "REJECTED_MOTION", mean_fd_mm: 0.6,
             scrubbed_frames: 149, total_frames: 150, provisional_notice: "PROVISIONAL" };
app.renderModel({ status: "BLOCKED_MOTION_QC", block_reason: "<b>high motion</b>",
                  adhd_probability: null, control_probability: null, motion_qc: qc });
assert.strictEqual(els.probAdhd.textContent, "Blocked");
assert.strictEqual(els.probCtrl.textContent, "Blocked");
assert.ok(els.modelOutput.innerHTML.includes("&lt;b&gt;high motion"));
assert.ok(els.modelOutput.innerHTML.includes("REJECTED_MOTION"));
app.renderModel({ status: "BLOCKED_DEGENERATE_SCAN", block_reason: "<i>degenerate</i>",
                  adhd_probability: null, control_probability: null, motion_qc: qc });
assert.strictEqual(els.probAdhd.textContent, "Blocked");
assert.ok(els.modelOutput.innerHTML.includes("&lt;i&gt;degenerate"));
app.renderModel({ status: "SUCCESS", adhd_probability: 0.3, control_probability: 0.7,
                  motion_qc: { ...qc, verdict: "WARN", pipeline_status: "WARN" } });
assert.strictEqual(els.probAdhd.textContent, "30.0%");
assert.ok(els.modelOutput.innerHTML.includes("Motion QC verdict: WARN"));
"""
    done = subprocess.run([node, "-e", script, str(app_js)], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
