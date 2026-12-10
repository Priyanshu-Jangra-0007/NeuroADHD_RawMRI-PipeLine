"""Step 6 acquisition metadata and participant record (synthetic inputs only)."""
from __future__ import annotations

import io
import json
import shutil
import subprocess
from pathlib import Path

import jsonschema
import nibabel as nib
import numpy as np
import pytest

from src.intake.metadata import extract_acquisition_metadata, validate_participant_info
from src.intake.service import IntakeError, IntakeService

FULL = {
    "RepetitionTime": 2.0,
    "TaskName": "rest",
    "EchoTime": 0.03,
    "SliceTiming": [0.0, 0.5, 1.0, 1.5],
    "SliceEncodingDirection": "k",
    "PhaseEncodingDirection": "j-",
    "TotalReadoutTime": 0.05,
    "Manufacturer": "Synthetic",
    "ManufacturersModelName": "Phantom",
    "MagneticFieldStrength": 3.0,
}


def _image(shape=(8, 8, 4, 50)) -> nib.Nifti1Image:
    return nib.Nifti1Image(np.zeros(shape, dtype=np.float32), np.diag([3.0, 3.0, 4.0, 1.0]))


def test_complete_sidecar_and_header():
    result = extract_acquisition_metadata(FULL, _image())
    assert result["missing"] == [] and result["invalid"] == []
    assert result["fields"]["EchoTime"] == {
        "status": "PRESENT", "required": False, "value": 0.03, "source": "bids_json"
    }
    assert result["header"] == {
        "voxel_size_mm": [3.0, 3.0, 4.0], "orientation": "RAS", "source": "nifti_header"
    }


def test_missing_values_are_never_filled_in():
    image = _image()
    image.header.set_zooms((3.0, 3.0, 4.0, 2.0))  # header TR must not be used
    result = extract_acquisition_metadata({}, image)
    assert result["required_missing_or_invalid"] == ["RepetitionTime"]
    for entry in result["fields"].values():
        assert entry["status"] == "MISSING"
        assert entry["value"] is None and entry["source"] is None
        assert entry["effect"]


@pytest.mark.parametrize(
    "name,value",
    [
        ("RepetitionTime", 2000),
        ("RepetitionTime", True),
        ("EchoTime", "0.03"),
        ("SliceTiming", [0.0, float("nan")]),
        ("PhaseEncodingDirection", "AP"),
        ("TotalReadoutTime", -0.1),
    ],
)
def test_invalid_values_are_flagged(name, value):
    result = extract_acquisition_metadata({**FULL, name: value})
    assert result["invalid"] == [name]
    assert result["fields"][name]["value"] is None


def test_participant_record_is_not_a_model_input():
    record = validate_participant_info({"age_years": 11, "sex": "female", "site": " Lab A "})
    assert record["age_years"] == 11.0 and record["site"] == "Lab A" and record["scanner"] is None
    assert record["used_as_model_input"] is False


@pytest.mark.parametrize(
    "payload",
    [
        {"age_years": -1},
        {"age_years": "11"},
        {"sex": "F"},
        {"site": ""},
        {"scanner": "x" * 101},
        {"mean_fd_mm": 0.01},
        {"motion": 0},
        ["not", "an", "object"],
    ],
)
def test_participant_record_rejects_bad_input(payload):
    with pytest.raises(ValueError):
        validate_participant_info(payload)


def _upload(service: IntakeService, session_id: str, name: str, data: bytes) -> None:
    service.upload_file(session_id, name, io.BytesIO(data), len(data))


def _scan_session(tmp_path: Path, sidecar: dict):
    service = IntakeService(root=tmp_path / "intake")
    session_id = service.create_session("scan")["session_id"]
    for name, shape in (("sub-01_task-rest_bold.nii.gz", (8, 8, 4, 50)), ("sub-01_T1w.nii.gz", (8, 8, 4))):
        path = tmp_path / name
        nib.save(_image(shape), str(path))
        _upload(service, session_id, name, path.read_bytes())
    _upload(service, session_id, "sub-01_task-rest_bold.json", json.dumps(sidecar).encode("utf-8"))
    return service, session_id


def test_intake_reports_metadata_and_keeps_participant_record(tmp_path: Path):
    service, session_id = _scan_session(tmp_path, {"RepetitionTime": 2.0, "TaskName": "rest"})
    service.set_participant_info(session_id, {"age_years": 12, "sex": "male"})
    findings = service.validate_scan_session(session_id)["validation"]
    assert findings["status"] == "VALIDATED_WAITING_FOR_RESEARCH_AUTHORIZATION"
    assert "SliceTiming" in findings["acquisition_metadata"]["missing"]
    assert findings["processing_enabled"] is False
    manifest = service._read_manifest(service._session_dir(session_id))
    assert manifest["participant_info"]["age_years"] == 12.0


def test_intake_without_tr_stops_and_explains(tmp_path: Path):
    service, session_id = _scan_session(tmp_path, {"TaskName": "rest"})
    findings = service.validate_scan_session(session_id)["validation"]
    assert findings["status"] == "VALIDATION_FAILED"
    assert findings["acquisition_metadata"]["required_missing_or_invalid"] == ["RepetitionTime"]
    with pytest.raises(IntakeError):
        service.set_participant_info(session_id, {"head_motion_mm": 0.0})


def test_provenance_schema_accepts_extracted_metadata():
    root = Path(__file__).resolve().parents[2]
    schema = json.loads((root / "configs" / "provenance_schema.json").read_text(encoding="utf-8"))
    jsonschema.validate(extract_acquisition_metadata(FULL, _image()), schema["properties"]["acquisition_metadata"])


def test_frontend_reads_only_filled_fields_and_summarises_missing():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not available")
    app_js = Path(__file__).resolve().parents[2] / "frontend" / "app.js"
    script = """
const assert = require("assert");
const els = { participantAge: { value: "11" }, participantSex: { value: "" },
              participantSite: { value: "  " }, participantScanner: { value: "Phantom" } };
global.document = { getElementById: (id) => els[id] || null, addEventListener: () => {}, querySelectorAll: () => [] };
const app = require(process.argv[1]);
assert.deepStrictEqual(app.readParticipantInfo(), { age_years: 11, scanner: "Phantom" });
const text = app.metadataSummary({ missing: ["EchoTime"], invalid: [], required_missing_or_invalid: ["RepetitionTime"] });
assert.ok(text.includes("EchoTime"));
assert.ok(text.includes("cannot continue without: RepetitionTime"));
assert.strictEqual(app.metadataSummary(undefined), "");
"""
    done = subprocess.run([node, "-e", script, str(app_js)], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
