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


def test_no_stale_stage_counts_in_code_and_current_docs():
    """Scripts, tests and the top-level docs must not describe an old stage count.

    Historical reports under docs/ and the README changelog are excluded; they carry a
    correction note pointing at PIPELINE_AS_IMPLEMENTED.md.
    """
    total = len(re.findall(r"^\| (\d+) \|", DOC, flags=re.MULTILINE))
    stale = re.compile(r"\b(19|20|21|22)[- ]stages?\b")
    files = [ROOT / "DEPLOYMENT.md", Path(__file__)]
    files += sorted((ROOT / "scripts").glob("*.py")) + sorted((ROOT / "src").rglob("*.py"))
    files += sorted((ROOT / "tests").rglob("*.py"))
    offenders = []
    for path in files:
        if path == Path(__file__):
            continue
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if stale.search(line):
                offenders.append(f"{path.relative_to(ROOT)}:{lineno}: {line.strip()[:100]}")
    assert total == 23
    assert not offenders, "Stale stage counts found:\n" + "\n".join(offenders)
