"""Run gate for converted DICOM sessions, with a stand-in converter and generated files only."""

import json
import subprocess
from pathlib import Path
from unittest import mock

import nibabel as nib
import numpy as np
import pytest

from src.intake.run_gate import (
    BLOCKED_AUTHORIZATION,
    BLOCKED_EXECUTION_DISABLED,
    COMPLETED,
    NOT_VALIDATED,
    request_upload_run,
)
from src.intake.service import IntakeService


def _fake_dcm2niix(args, **kwargs):
    if "-o" in args:
        out = Path(args[args.index("-o") + 1])
        prefix = args[args.index("-f") + 1]
        shape = (6, 6, 6, 60) if prefix.endswith("_bold") else (6, 6, 6)
        nib.save(nib.Nifti1Image(np.ones(shape, np.float32), np.eye(4)), str(out / f"{prefix}.nii.gz"))
        (out / f"{prefix}.json").write_text(json.dumps({"RepetitionTime": 2.0}), encoding="utf-8")
    return subprocess.CompletedProcess(args, 0, stdout="v1.0", stderr="")


def _allow_test_conversion(dataset_id, operation):
    """Test-only conversion approval; the run itself still goes through the run gate."""
    return {
        "is_valid": True,
        "dataset_id": dataset_id,
        "status": "APPROVED",
        "signature_status": "VALID",
        "expiry_status": "VALID_PERIOD",
        "permitted_operations": [operation],
        "issues": [],
    }


def _converted_session(tmp_path, bold_series=("2",), task="rest"):
    intake = IntakeService(root=tmp_path / "data", authorization_checker=_allow_test_conversion)
    session_id = intake.create_session("scan")["session_id"]
    payload = b"\0" * 128 + b"DICM" + b"synthetic"
    source = tmp_path / "image.dcm"
    source.write_bytes(payload)
    with source.open("rb") as stream:
        intake.upload_file(session_id, "image.dcm", stream, len(payload))
    spec = {
        "subject_id": "sub-synthetic001",
        "t1w_series": "1",
        "bold_series": [{"series_id": s, "run": i + 1 if len(bold_series) > 1 else None, "task": task}
                        for i, s in enumerate(bold_series)],
    }
    with mock.patch("src.intake.service.shutil.which", return_value="/usr/bin/dcm2niix"), \
            mock.patch("src.intake.service.subprocess.run", side_effect=_fake_dcm2niix):
        intake.convert_dicom_to_bids(session_id, spec)
    return intake, session_id


def _approve(dataset_id):
    return {"real_data_authorized": True}


def test_real_register_still_blocks_converted_session(tmp_path):
    intake, session_id = _converted_session(tmp_path)
    assert request_upload_run(intake, session_id)["status"] == BLOCKED_AUTHORIZATION


def test_default_executor_still_refuses(tmp_path):
    intake, session_id = _converted_session(tmp_path)
    result = request_upload_run(intake, session_id, authorization_check=_approve)
    assert result["status"] == BLOCKED_EXECUTION_DISABLED


def test_executor_receives_converted_files(tmp_path):
    intake, session_id = _converted_session(tmp_path)
    jobs = []

    def executor(job):
        jobs.append(job)
        return {"output_dir": str(tmp_path / "out")}

    (tmp_path / "out").mkdir()
    intake.validate_scan_session(session_id)  # re-validating raw DICOM must not hide the conversion
    result = request_upload_run(intake, session_id, authorization_check=_approve, executor=executor)
    assert result["status"] == COMPLETED
    assert jobs[0]["bold_path"].name == "sub-synthetic001_task-rest_bold.nii.gz"
    assert jobs[0]["t1w_path"].name == "sub-synthetic001_T1w.nii.gz"
    assert jobs[0]["bold_json_path"].is_file()
    assert result["report"]["acquisition_metadata"]


@pytest.mark.parametrize(
    "bold_series, task, tamper, message",
    [
        (("2",), "rest", True, "changed after conversion"),
        (("2", "3"), "rest", False, "exactly one"),
        (("2",), "memory", False, "resting-state"),
    ],
)
def test_unsuitable_conversion_is_not_run(tmp_path, bold_series, task, tamper, message):
    intake, session_id = _converted_session(tmp_path, bold_series, task)
    if tamper:
        next(intake.bids_dir.rglob("*_T1w.nii.gz")).write_bytes(b"changed")

    def executor(job):
        raise AssertionError("executor must not be called")

    result = request_upload_run(intake, session_id, authorization_check=_approve, executor=executor)
    assert result["status"] == NOT_VALIDATED
    assert message in result["reason"]


def test_each_series_is_converted_and_recorded_once(tmp_path):
    intake, session_id = _converted_session(tmp_path)
    records = intake.get_session(session_id)["dicom_conversion"]["converted_files"]
    assert sorted(r["type"] for r in records) == ["BOLD_JSON", "BOLD_NIFTI", "T1w_JSON", "T1w_NIFTI"]
