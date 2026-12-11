"""Tests for the template registration check, on a small generated volume."""

import nibabel as nib
import numpy as np
from scipy.ndimage import gaussian_filter

from scripts.check_template_registration import make_moved_copy, run_registration_check


def _phantom(shape=(48, 56, 48)):
    affine = np.diag([4.0, 4.0, 4.0, 1.0])
    grid = np.indices(shape).astype(float)
    centre = (np.array(shape) - 1) / 2
    radius = sum(((grid[i] - centre[i]) / a) ** 2 for i, a in enumerate((18, 22, 18)))
    mask = radius <= 1
    texture = gaussian_filter(np.random.default_rng(1).standard_normal(shape), 2)
    texture /= texture.std()
    data = np.where(mask, 100 + 30 * texture + 40 * (radius < 0.4), 0).astype(np.float32)
    return nib.Nifti1Image(data, affine), nib.Nifti1Image(mask.astype(np.uint8), affine)


def test_moved_copy_is_repeatable_and_different():
    template, _ = _phantom()
    data = np.asanyarray(template.dataobj)
    first = make_moved_copy(data, template.affine)(data, order=1)
    second = make_moved_copy(data, template.affine)(data, order=1)
    assert np.array_equal(first, second)
    assert not np.allclose(first, data, atol=1.0)


def test_registration_improves_overlap_and_correlation():
    template, mask = _phantom()
    result = run_registration_check(template, mask, "full")
    assert result["dice_after"] > result["dice_before"]
    assert result["correlation_after"] > result["correlation_before"]
