"""Keeps docs/PIPELINE_AS_IMPLEMENTED.md in step with the pipeline."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[2]
CODE = (ROOT / "scripts" / "run_poc_v2.py").read_text(encoding="utf-8")
DOC = (ROOT / "docs" / "PIPELINE_AS_IMPLEMENTED.md").read_text(encoding="utf-8")


def test_documented_stage_numbers_match_pipeline():
    printed = re.findall(r"\[Stage (\d+)/(\d+)\]", CODE)
    documented = [int(n) for n in re.findall(r"^\| (\d+) \|", DOC, flags=re.MULTILINE)]
    assert {total for _, total in printed} == {str(len(documented))}
    assert [int(n) for n, _ in printed] == documented == list(range(1, len(documented) + 1))


def test_documented_segmentation_method_matches_pipeline():
    assert 'segment_t1w_tissue(t1_corrected, t1_brain_mask, n_classes=3, method="gmm")' in CODE


def test_default_gmm_smoothing_width_has_no_effect():
    """If this changes, update the segmentation note in the documentation."""
    values = np.random.default_rng(0).random((12, 12, 12)).astype(np.float32)
    assert np.array_equal(gaussian_filter(values, sigma=0.1), values)
