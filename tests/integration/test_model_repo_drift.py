"""Drift test between this pipeline and the NEUROADHD model repo.

The two repos each carry their own copy of the Fisher-z feature code. They must agree exactly, or the
frozen model would silently score features in a different order or scale.

Set ``NEUROADHD_MODEL_REPO`` to a checkout of https://github.com/Priyanshu-Jangra-0007/NEUROADHD to run
this. Without it the tests skip locally; CI always sets it (see .github/workflows/ci.yml).
Set ``NEUROADHD_MODEL_DIR`` as well to also compare end-to-end scores.

The model repo is loaded in a subprocess because both repos use a top-level ``src`` package.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features.connectivity import FISHER_EPSILON, N_ROIS, compute_connectivity_vector, get_feature_names
from src.integration import model_verifier as pipeline_verifier

MODEL_REPO = os.environ.get("NEUROADHD_MODEL_REPO")
pytestmark = pytest.mark.skipif(
    not MODEL_REPO or not (Path(MODEL_REPO or "") / "NeuroADHD" / "src" / "inference" / "predict_subject.py").is_file(),
    reason="NEUROADHD_MODEL_REPO is not set to a NEUROADHD model repo checkout",
)

_CHILD = textwrap.dedent(
    """
    import json, sys
    import numpy as np
    repo, csv_path, model_dir, out_npy = sys.argv[1:5]
    sys.path.insert(0, repo + "/NeuroADHD")
    sys.path.insert(0, repo)
    from src.inference import predict_subject as ps
    from src.features import extract_cc200_connectivity as ex
    tbr, _ = ex.load_roi_timeseries(csv_path)
    np.save(out_npy, ps.extract_connectivity_vector(tbr))
    out = {
        "N_ROIS": ex.N_ROIS,
        "FISHER_EPSILON": ex.FISHER_EPSILON,
        "MIN_TIMEPOINTS": ps.MIN_TIMEPOINTS,
        "MAX_SATURATED_EDGE_FRACTION": ps.MAX_SATURATED_EDGE_FRACTION,
        "MAX_MEDIAN_ABS_CORR": ps.MAX_MEDIAN_ABS_CORR,
    }
    if model_dir:
        r = ps.predict_single_subject(csv_path, model_dir + "/final_preprocessing_pipeline.joblib",
                                      model_dir + "/final_model.joblib")
        out["adhd_probability"] = r["prediction"]["adhd_probability"]
    print("RESULT" + json.dumps(out))
    """
)


def _write_roi_csv(path: Path, T: int, seed: int) -> None:
    rng = np.random.RandomState(seed)
    x = rng.randn(T, 8) @ (rng.randn(8, N_ROIS) * 0.5) + rng.randn(T, N_ROIS)
    df = pd.DataFrame(x.T, columns=[str(i) for i in range(T)])
    df.insert(0, "node/volume", range(1, N_ROIS + 1))
    df.to_csv(path, index=False, float_format="%.9f")  # same layout/precision the pipeline writes


def _run_model_repo(csv_path: Path, out_npy: Path, with_model: bool) -> dict:
    model_dir = os.environ.get("NEUROADHD_MODEL_DIR", "") if with_model else ""
    proc = subprocess.run(
        [sys.executable, "-c", _CHILD, str(MODEL_REPO), str(csv_path), model_dir, str(out_npy)],
        capture_output=True, text=True, timeout=300, cwd=str(Path(MODEL_REPO)),
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    line = next(ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT"))
    return json.loads(line[len("RESULT"):])


def test_constants_match_model_repo(tmp_path):
    csv = tmp_path / "roi.csv"
    _write_roi_csv(csv, 80, 1)
    consts = _run_model_repo(csv, tmp_path / "z.npy", with_model=False)
    assert consts["N_ROIS"] == N_ROIS
    assert consts["FISHER_EPSILON"] == FISHER_EPSILON
    assert consts["MAX_SATURATED_EDGE_FRACTION"] == pipeline_verifier.MAX_SATURATED_EDGE_FRACTION
    assert consts["MAX_MEDIAN_ABS_CORR"] == pipeline_verifier.MAX_MEDIAN_ABS_CORR


@pytest.mark.parametrize("T,seed", [(60, 0), (120, 1), (176, 2)])
def test_features_are_bit_identical_to_model_repo(tmp_path, T, seed):
    csv = tmp_path / "roi.csv"
    _write_roi_csv(csv, T, seed)
    _run_model_repo(csv, tmp_path / "z_model.npy", with_model=False)
    z_model = np.load(tmp_path / "z_model.npy")

    # Read the CSV the same way the pipeline's consumers do: ROI id column, then timepoints.
    values = pd.read_csv(csv).iloc[:, 1:].to_numpy(dtype=np.float64)
    z_pipe, names = compute_connectivity_vector(values.T)

    assert names == get_feature_names()
    assert z_model.shape == z_pipe.shape == (19900,)
    assert np.array_equal(z_model, z_pipe), f"max |diff| = {np.max(np.abs(z_model - z_pipe))}"


def test_scores_match_model_repo_when_model_is_mounted(tmp_path):
    model_dir = os.environ.get("NEUROADHD_MODEL_DIR")
    if not model_dir:
        pytest.skip("NEUROADHD_MODEL_DIR is not set")
    pipe, clf = pipeline_verifier.verify_and_load_frozen_model(model_dir)
    for T, seed in [(60, 3), (120, 4)]:
        csv = tmp_path / f"roi_{T}.csv"
        _write_roi_csv(csv, T, seed)
        theirs = _run_model_repo(csv, tmp_path / f"z_{T}.npy", with_model=True)
        values = pd.read_csv(csv).iloc[:, 1:].to_numpy(dtype=np.float64)
        z_pipe, _ = compute_connectivity_vector(values.T)
        mine = pipeline_verifier.run_frozen_inference(z_pipe, pipe, clf)["adhd_probability"]
        assert mine == theirs["adhd_probability"]


def test_both_repos_reject_the_same_degenerate_scan(tmp_path):
    rng = np.random.RandomState(5)
    common = rng.randn(100, 1)
    x = common @ (1 + rng.rand(1, N_ROIS))  # one shared signal: every |r| is ~1
    df = pd.DataFrame(x.T, columns=[str(i) for i in range(100)])
    df.insert(0, "node/volume", range(1, N_ROIS + 1))
    csv = tmp_path / "degenerate.csv"
    df.to_csv(csv, index=False, float_format="%.9f")

    proc = subprocess.run(
        [sys.executable, "-c", _CHILD, str(MODEL_REPO), str(csv), "", str(tmp_path / "z.npy")],
        capture_output=True, text=True, timeout=300, cwd=str(Path(MODEL_REPO)),
    )
    assert proc.returncode != 0 and "degenerate" in proc.stderr

    z_pipe, _ = compute_connectivity_vector(pd.read_csv(csv).iloc[:, 1:].to_numpy(dtype=np.float64).T)
    assert pipeline_verifier.check_degenerate_scan(z_pipe) is not None
