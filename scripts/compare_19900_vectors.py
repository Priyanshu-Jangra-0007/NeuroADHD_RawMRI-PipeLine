#!/usr/bin/env python3
"""Compare 19,900-edge Fisher-z CC200 connectivity vectors and frozen model predictions.

Ready for post-approval dual-pipeline evaluation; includes --synthetic-demo for
label-free, synthetic-only verification without loading any real participant MRI.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd

EXPECTED_EDGES = 19_900
N_ROIS = 200
FISHER_EPS = 1e-7


def roi_timeseries_to_19900(roi_csv: Path) -> np.ndarray:
    """Convert a 200-ROI x (1+T) roi_CC200.csv into 19,900 Fisher-z upper-triangle edges."""
    df = pd.read_csv(roi_csv)
    if df.shape[0] != N_ROIS or df.shape[1] < 3:
        raise ValueError(f"Expected (200, >=3) in {roi_csv}, got {df.shape}")
    roi_ids = pd.to_numeric(df.iloc[:, 0], errors="coerce").to_numpy()
    if not np.array_equal(roi_ids, np.arange(1, N_ROIS + 1)):
        raise ValueError(f"ROI IDs in {roi_csv} are not strictly 1..200")
    ts = df.iloc[:, 1:].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64).T
    if not np.all(np.isfinite(ts)):
        raise ValueError(f"Non-finite values in {roi_csv}")
    corr = np.corrcoef(ts, rowvar=False)
    corr = (corr + corr.T) / 2.0
    np.fill_diagonal(corr, 1.0)
    tri_i, tri_j = np.triu_indices(N_ROIS, k=1)
    r_edges = np.clip(corr[tri_i, tri_j], -1.0 + FISHER_EPS, 1.0 - FISHER_EPS)
    return np.arctanh(r_edges).astype(np.float64)


def validate_vector(vec: np.ndarray, name: str = "vector") -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float64).ravel()
    if arr.shape != (EXPECTED_EDGES,):
        raise ValueError(f"{name}: expected shape ({EXPECTED_EDGES},), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name}: contains non-finite values")
    return arr


def compare_subject_pair(vec_a: np.ndarray, vec_b: np.ndarray) -> Dict[str, float]:
    """Compute Pearson correlation, MAD, and RMSE between two 19,900-edge vectors."""
    a = validate_vector(vec_a, "vec_a")
    b = validate_vector(vec_b, "vec_b")
    r = float(np.corrcoef(a, b)[0, 1])
    diff = a - b
    return {
        "pearson_r": r,
        "mad": float(np.mean(np.abs(diff))),
        "rmse": float(np.sqrt(np.mean(diff ** 2))),
    }


def compare_cross_subject_pairs(
    vecs_a: Sequence[np.ndarray],
    vecs_b: Sequence[np.ndarray],
) -> Dict[str, float]:
    """Compare different subjects (i != j) across two feature sets as a null baseline."""
    if len(vecs_a) != len(vecs_b) or len(vecs_a) < 2:
        raise ValueError("Need at least 2 matched subjects to compute cross-subject pairs")
    rs: List[float] = []
    mads: List[float] = []
    for i in range(len(vecs_a)):
        for j in range(len(vecs_b)):
            if i == j:
                continue
            m = compare_subject_pair(vecs_a[i], vecs_b[j])
            rs.append(m["pearson_r"])
            mads.append(m["mad"])
    return {
        "n_pairs": len(rs),
        "pearson_r_mean": float(np.mean(rs)),
        "pearson_r_std": float(np.std(rs)),
        "pearson_r_min": float(np.min(rs)),
        "pearson_r_max": float(np.max(rs)),
        "mad_mean": float(np.mean(mads)),
    }


def predict_with_frozen_model(
    vec: np.ndarray,
    preproc_path: Path,
    model_path: Path,
) -> Dict[str, float]:
    """Run read-only inference with frozen preprocessing pipeline + RandomForest."""
    arr = validate_vector(vec, "vec").reshape(1, EXPECTED_EDGES)
    preproc = joblib.load(preproc_path)
    model = joblib.load(model_path)
    x_sel = preproc.transform(arr)
    prob_adhd = float(model.predict_proba(x_sel)[0, 1])
    pred = int(model.predict(x_sel)[0])
    return {"prob_adhd": prob_adhd, "pred_class": pred}


def generate_synthetic_cohort(
    n_subjects: int = 6,
    seed: int = 42,
    noise_sd: float = 0.08,
) -> Tuple[List[str], List[np.ndarray], List[np.ndarray]]:
    """Generate purely synthetic matched 19,900-edge cohorts for testing."""
    rng = np.random.default_rng(seed)
    shared_bg = rng.normal(0.0, 0.15, size=EXPECTED_EDGES)
    sids: List[str] = []
    vecs_a: List[np.ndarray] = []
    vecs_b: List[np.ndarray] = []
    for i in range(n_subjects):
        sids.append(f"sub-syn{i+1:03d}")
        subj_sig = rng.normal(0.0, 0.25, size=EXPECTED_EDGES)
        va = shared_bg + subj_sig + rng.normal(0.0, noise_sd * 0.5, size=EXPECTED_EDGES)
        vb = shared_bg + subj_sig + rng.normal(0.0, noise_sd, size=EXPECTED_EDGES)
        vecs_a.append(va)
        vecs_b.append(vb)
    return sids, vecs_a, vecs_b


def run_comparison(
    subject_ids: Sequence[str],
    vecs_a: Sequence[np.ndarray],
    vecs_b: Sequence[np.ndarray],
    preproc_path: Optional[Path] = None,
    model_path: Optional[Path] = None,
) -> dict:
    per_subject = []
    for sid, va, vb in zip(subject_ids, vecs_a, vecs_b):
        row: dict = {"subject_id": sid, **compare_subject_pair(va, vb)}
        if preproc_path is not None and model_path is not None:
            row["pred_a"] = predict_with_frozen_model(va, preproc_path, model_path)
            row["pred_b"] = predict_with_frozen_model(vb, preproc_path, model_path)
        per_subject.append(row)

    within_r = [r["pearson_r"] for r in per_subject]
    within_mad = [r["mad"] for r in per_subject]
    cross = compare_cross_subject_pairs(vecs_a, vecs_b)
    return {
        "n_subjects": len(subject_ids),
        "expected_edges": EXPECTED_EDGES,
        "within_subject_summary": {
            "pearson_r_mean": float(np.mean(within_r)),
            "pearson_r_min": float(np.min(within_r)),
            "pearson_r_max": float(np.max(within_r)),
            "mad_mean": float(np.mean(within_mad)),
        },
        "cross_subject_summary": cross,
        "per_subject": per_subject,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare 19,900-edge Fisher-z CC200 vectors.")
    parser.add_argument("--synthetic-demo", action="store_true", help="Run on purely synthetic vectors.")
    parser.add_argument("--n-subjects", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--preproc", type=Path, default=None)
    parser.add_argument("--model", type=Path, default=None)
    args = parser.parse_args()

    if not args.synthetic_demo:
        raise SystemExit("Pass --synthetic-demo for synthetic verification (real-data mode requires authorization).")

    sids, va, vb = generate_synthetic_cohort(n_subjects=args.n_subjects, seed=args.seed)
    res = run_comparison(sids, va, vb, preproc_path=args.preproc, model_path=args.model)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
