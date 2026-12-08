"""Synthetic-only unit tests for scripts/compare_19900_vectors.py."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from compare_19900_vectors import (  # noqa: E402
    EXPECTED_EDGES,
    compare_cross_subject_pairs,
    compare_subject_pair,
    generate_synthetic_cohort,
    roi_timeseries_to_19900,
    run_comparison,
    validate_vector,
)


def test_synthetic_within_vs_cross_subject():
    sids, va, vb = generate_synthetic_cohort(n_subjects=6, seed=42, noise_sd=0.05)
    res = run_comparison(sids, va, vb)
    assert res["n_subjects"] == 6
    assert res["expected_edges"] == EXPECTED_EDGES
    assert res["within_subject_summary"]["pearson_r_mean"] > 0.90
    assert res["within_subject_summary"]["pearson_r_mean"] > res["cross_subject_summary"]["pearson_r_mean"] + 0.50
    assert res["cross_subject_summary"]["n_pairs"] == 30


def test_roi_timeseries_to_19900_synthetic(tmp_path: Path):
    rng = np.random.default_rng(7)
    t_len = 60
    data = rng.normal(size=(200, t_len))
    cols = {"node/volume": np.arange(1, 201)}
    for t in range(t_len):
        cols[str(t)] = data[:, t]
    csv_path = tmp_path / "roi_CC200.csv"
    pd.DataFrame(cols).to_csv(csv_path, index=False)

    vec = roi_timeseries_to_19900(csv_path)
    assert vec.shape == (EXPECTED_EDGES,)
    assert np.all(np.isfinite(vec))


def test_validate_vector_rejects_wrong_length():
    with pytest.raises(ValueError):
        validate_vector(np.zeros(17955), "wrong_len")


def test_compare_cross_subject_requires_two():
    v = np.zeros(EXPECTED_EDGES)
    with pytest.raises(ValueError):
        compare_cross_subject_pairs([v], [v])
    m = compare_subject_pair(v + np.arange(EXPECTED_EDGES), v + np.arange(EXPECTED_EDGES))
    assert m["pearson_r"] == pytest.approx(1.0)
    assert m["mad"] == pytest.approx(0.0)
