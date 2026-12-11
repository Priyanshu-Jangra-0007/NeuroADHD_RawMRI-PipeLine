"""Tests for the approved brain template record. Uses generated files only."""

import copy
import hashlib
from pathlib import Path

import nibabel as nib
import numpy as np

from src.validation.template_resources import load_template_manifest, verify_templates

ROOT = Path(__file__).resolve().parents[2]


def _fake_manifest(directory: Path, shape=(4, 5, 6), zoom=2.0):
    path = directory / "fake_template.nii.gz"
    nib.save(nib.Nifti1Image(np.ones(shape, np.float32), np.diag([zoom, zoom, zoom, 1.0])), str(path))
    payload = path.read_bytes()
    manifest = copy.deepcopy(load_template_manifest())
    manifest["expected_grid"] = {"shape": [4, 5, 6], "voxel_size_mm": [2.0, 2.0, 2.0]}
    manifest["files"] = [{
        "role": "brain_mask",
        "filename": path.name,
        "size_bytes": len(payload),
        "md5": hashlib.md5(payload, usedforsecurity=False).hexdigest(),
    }]
    return path, manifest


def test_recorded_choice_does_not_overclaim():
    choice = load_template_manifest()["choice"]
    assert choice["template_id"] == "MNI152NLin6Asym"
    assert choice["status"] == "APPROVED_PROVISIONAL"
    assert choice["parity_with_historical_run"] == "UNCONFIRMED"
    assert choice["supervisor_approval_recorded"] is False
    assert choice["used_by_pipeline_by_default"] is False


def test_recorded_atlas_checksum_matches_repository_atlas():
    grid = load_template_manifest()["functional_grid"]
    actual = hashlib.sha256((ROOT / grid["atlas_path"]).read_bytes()).hexdigest()
    assert actual == grid["atlas_sha256"]


def test_matching_file_is_ok(tmp_path):
    _, manifest = _fake_manifest(tmp_path)
    report = verify_templates(tmp_path, manifest)
    assert report["all_ok"] is True
    assert report["files"][0]["status"] == "OK"


def test_missing_files_are_reported(tmp_path):
    report = verify_templates(tmp_path)
    assert report["all_ok"] is False
    assert {item["status"] for item in report["files"]} == {"MISSING"}


def test_changed_file_is_rejected(tmp_path):
    path, manifest = _fake_manifest(tmp_path)
    path.write_bytes(path.read_bytes() + b"x")
    assert verify_templates(tmp_path, manifest)["files"][0]["status"] == "CHECKSUM_MISMATCH"


def test_wrong_grid_is_rejected(tmp_path):
    _, manifest = _fake_manifest(tmp_path, zoom=3.0)
    assert verify_templates(tmp_path, manifest)["files"][0]["status"] == "GRID_MISMATCH"


def test_recorded_files_have_sha256():
    assert all(len(entry["sha256"]) == 64 for entry in load_template_manifest()["files"])


def test_wrong_sha256_is_rejected(tmp_path):
    _, manifest = _fake_manifest(tmp_path)
    manifest["files"][0]["sha256"] = "0" * 64
    assert verify_templates(tmp_path, manifest)["files"][0]["status"] == "CHECKSUM_MISMATCH"
