"""The approved-template option for synthetic runs, using generated files only."""

import copy
import hashlib
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from scripts.run_poc_v2 import generate_synthetic_phantom_session
from src.preprocessing.registration import register_t1w_to_mni, t1w_map_for_target_grid
from src.validation.template_resources import (
    copy_approved_brain_template,
    describe_template,
    load_template_manifest,
)


def _fake_source(directory: Path):
    manifest = copy.deepcopy(load_template_manifest())
    manifest["expected_grid"] = {"shape": [4, 5, 6], "voxel_size_mm": [2.0, 2.0, 2.0]}
    for entry in manifest["files"]:
        path = directory / entry["filename"]
        nib.save(nib.Nifti1Image(np.ones((4, 5, 6), np.float32), np.diag([2.0, 2.0, 2.0, 1.0])), str(path))
        payload = path.read_bytes()
        entry.update(
            size_bytes=len(payload),
            md5=hashlib.md5(payload, usedforsecurity=False).hexdigest(),
            sha256=hashlib.sha256(payload).hexdigest(),
        )
    return manifest


def test_verified_template_is_copied_and_identified(tmp_path):
    source, destination = tmp_path / "source", tmp_path / "destination"
    source.mkdir()
    destination.mkdir()
    manifest = _fake_source(source)
    copied = copy_approved_brain_template(source, destination, manifest)
    assert copied.parent == destination
    assert describe_template(copied, manifest)["approved_template_id"] == "MNI152NLin6Asym"


def test_unverified_template_is_refused(tmp_path):
    with pytest.raises(ValueError, match="failed verification"):
        copy_approved_brain_template(tmp_path, tmp_path)


def test_other_template_is_not_reported_as_approved(tmp_path):
    path = tmp_path / "other.nii.gz"
    nib.save(nib.Nifti1Image(np.ones((3, 3, 3), np.float32), np.eye(4)), str(path))
    assert describe_template(path)["approved_template_id"] is None


def test_template_option_requires_canonical_atlas(tmp_path):
    with pytest.raises(ValueError, match="canonical CC200 atlas"):
        generate_synthetic_phantom_session(tmp_path, approved_template_dir=tmp_path)


def test_mask_map_outputs_on_a_different_target_grid():
    shape = (32, 36, 32)
    affine = np.diag([4.0, 4.0, 4.0, 1.0])
    grid = np.indices(shape).astype(float)
    centre = (np.array(shape) - 1) / 2
    radius = sum(((grid[i] - centre[i]) / a) ** 2 for i, a in enumerate((11, 13, 11)))
    texture = gaussian_filter(np.random.default_rng(1).standard_normal(shape), 2)
    data = np.where(radius <= 1, 100 + 200 * texture, 0).astype(np.float32)
    template = nib.Nifti1Image(data, affine)
    moving = nib.Nifti1Image(np.roll(data, 2, axis=0), affine)
    matrix, syn_map = register_t1w_to_mni(moving, template, registration_profile="fast")

    assert t1w_map_for_target_grid(syn_map, matrix, shape, affine) is syn_map

    target_shape = (22, 25, 22)
    target_affine = np.diag([6.0, 6.0, 6.0, 1.0])
    mask_map = t1w_map_for_target_grid(syn_map, matrix, target_shape, target_affine)
    image = np.asanyarray(moving.dataobj)
    expected = syn_map.transform(image, out_shape=target_shape, out_grid2world=target_affine)
    actual = mask_map.transform(image, out_shape=target_shape, out_grid2world=target_affine)
    assert actual.shape == target_shape
    np.testing.assert_allclose(actual, expected, atol=1e-2)
