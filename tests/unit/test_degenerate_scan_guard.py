"""Degenerate-scan guard: broken scans must be refused, not scored (mirrors the NEUROADHD model repo)."""
from __future__ import annotations

import numpy as np
import pytest

from src.features.connectivity import compute_connectivity_vector
from src.integration.model_verifier import check_degenerate_scan, run_frozen_inference
from src.integration.qc_gate import BLOCKED_DEGENERATE_STATUS, run_qc_gated_inference

PASS_QC = {"verdict": "PASS", "pipeline_status": "PASSED"}


class _CountingModel:
    def __init__(self):
        self.calls = 0

    def transform(self, x):
        self.calls += 1
        return np.zeros((1, 100))

    def predict_proba(self, x):
        self.calls += 1
        return np.array([[0.5, 0.5]])

    def predict(self, x):
        self.calls += 1
        return np.array([0])


def _realistic(T=120, seed=0):
    rng = np.random.RandomState(seed)
    nets = rng.randn(T, 8)
    return nets @ (rng.randn(8, 200) * 0.5) + rng.randn(T, 200)


def _degenerate(kind, T=120, seed=0):
    rng = np.random.RandomState(seed)
    common = rng.randn(T, 1)
    if kind == "common_signal":
        return common @ np.ones((1, 200)) * (1 + rng.rand(1, 200))  # rank-1, |r| = 1 everywhere
    if kind == "drift":
        return np.linspace(0, 1, T)[:, None] * (1 + rng.rand(1, 200)) + 1e-9 * rng.randn(T, 200)
    raise AssertionError(kind)


def test_realistic_scan_is_accepted():
    z, _ = compute_connectivity_vector(_realistic())
    assert check_degenerate_scan(z) is None


@pytest.mark.parametrize("kind", ["common_signal", "drift"])
def test_degenerate_scans_are_flagged(kind):
    z, _ = compute_connectivity_vector(_degenerate(kind))
    assert "degenerate" in check_degenerate_scan(z)


@pytest.mark.parametrize("kind", ["common_signal", "drift"])
def test_run_frozen_inference_refuses_degenerate_scans(kind):
    z, _ = compute_connectivity_vector(_degenerate(kind))
    model = _CountingModel()
    with pytest.raises(ValueError, match="degenerate"):
        run_frozen_inference(z, model, model)
    assert model.calls == 0


@pytest.mark.parametrize("kind", ["common_signal", "drift"])
def test_gate_blocks_degenerate_scans_without_calling_model(kind):
    z, _ = compute_connectivity_vector(_degenerate(kind))
    model = _CountingModel()
    result = run_qc_gated_inference(PASS_QC, z, model, model)
    assert model.calls == 0
    assert result["status"] == BLOCKED_DEGENERATE_STATUS
    assert result["adhd_probability"] is None and result["control_probability"] is None
    assert result["class_label"] is None
    assert "degenerate" in result["block_reason"]


def test_gate_still_runs_model_for_realistic_scan():
    z, _ = compute_connectivity_vector(_realistic())
    model = _CountingModel()
    result = run_qc_gated_inference(PASS_QC, z, model, model)
    assert result["status"] == "SUCCESS"
    assert model.calls > 0


def test_motion_qc_block_takes_precedence_over_degenerate_check():
    from src.integration.qc_gate import BLOCKED_STATUS

    z, _ = compute_connectivity_vector(_degenerate("common_signal"))
    model = _CountingModel()
    result = run_qc_gated_inference({"verdict": "REJECT", "pipeline_status": "REJECTED_MOTION"}, z, model, model)
    assert result["status"] == BLOCKED_STATUS
    assert model.calls == 0
