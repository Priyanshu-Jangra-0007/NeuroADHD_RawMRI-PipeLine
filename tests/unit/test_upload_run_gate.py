"""Step 7 gated upload-to-pipeline path (synthetic data only)."""
from __future__ import annotations

import io
import json
import shutil
import subprocess
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

import scripts.run_poc_v2 as poc
from src.intake.run_gate import REPORT_NAME, request_upload_run
from src.intake.service import IntakeService

ROOT = Path(__file__).resolve().parents[2]
REGISTER = ROOT / "configs" / "research_authorization_register.json"
APPROVE = lambda _dataset: {"real_data_authorized": True}  # test-only authorization


def _upload(service, session_id, path: Path) -> None:
    data = path.read_bytes()
    service.upload_file(session_id, path.name, io.BytesIO(data), len(data))


def _session(tmp_path: Path, files):
    service = IntakeService(root=tmp_path / "intake")
    session_id = service.create_session("scan")["session_id"]
    for path in files:
        _upload(service, session_id, path)
    return service, session_id


def _tiny_files(tmp_path: Path, subject="sub-01"):
    paths = []
    for name, shape in ((f"{subject}_task-rest_bold.nii.gz", (8, 8, 4, 50)), (f"{subject}_T1w.nii.gz", (8, 8, 4))):
        path = tmp_path / name
        nib.save(nib.Nifti1Image(np.zeros(shape, dtype=np.float32), np.eye(4)), str(path))
        paths.append(path)
    sidecar = tmp_path / f"{subject}_task-rest_bold.json"
    sidecar.write_text(json.dumps({"RepetitionTime": 2.0, "TaskName": "rest"}), encoding="utf-8")
    return paths + [sidecar]


def _never(_job):
    raise AssertionError("executor must not run")


def test_real_register_blocks_and_is_not_modified(tmp_path: Path):
    before = REGISTER.read_bytes()
    service, session_id = _session(tmp_path, _tiny_files(tmp_path))
    result = request_upload_run(service, session_id, executor=_never)
    assert result["status"] == "BLOCKED_AUTHORIZATION"
    assert result["dataset_id"] == "sub-01"
    assert REGISTER.read_bytes() == before
    manifest = service._read_manifest(service._session_dir(session_id))
    assert manifest["processing_started"] is False
    assert manifest["run_requests"][-1]["status"] == "BLOCKED_AUTHORIZATION"


def _raise(_dataset):
    raise RuntimeError("gate unavailable")


@pytest.mark.parametrize(
    "check",
    [lambda _d: None, lambda _d: True, lambda _d: {"real_data_authorized": "yes"}, _raise],
)
def test_anything_but_explicit_approval_blocks(tmp_path: Path, check):
    service, session_id = _session(tmp_path, _tiny_files(tmp_path))
    result = request_upload_run(service, session_id, authorization_check=check, executor=_never)
    assert result["status"] == "BLOCKED_AUTHORIZATION"


def test_approval_alone_does_not_enable_execution(tmp_path: Path):
    service, session_id = _session(tmp_path, _tiny_files(tmp_path))
    result = request_upload_run(service, session_id, authorization_check=APPROVE)
    assert result["status"] == "BLOCKED_EXECUTION_DISABLED"
    assert not (service._session_dir(session_id) / "runs").exists()


def test_invalid_upload_never_reaches_the_gate(tmp_path: Path):
    service, session_id = _session(tmp_path, _tiny_files(tmp_path)[:2])  # no JSON sidecar
    result = request_upload_run(service, session_id, authorization_check=_raise, executor=_never)
    assert result["status"] == "NOT_VALIDATED"


def test_synthetic_upload_runs_pipeline_and_carries_participant_record(tmp_path: Path, monkeypatch):
    """Allowed path: test-only approval and a test executor that signs the staged synthetic files."""
    monkeypatch.delenv("NEUROADHD_MODEL_DIR", raising=False)
    inputs = poc.generate_synthetic_phantom_session(
        tmp_path / "inputs", subject_id="sub-synthupload", session_id="ses-1", t_vol=60, seed=42
    )
    service, session_id = _session(
        tmp_path, [Path(inputs[k]) for k in ("bold_nii", "bold_json", "t1w_nii")]
    )
    service.set_participant_info(session_id, {"age_years": 10, "sex": "male", "site": "Synthetic"})

    def synthetic_executor(job):
        paths = {
            "bold_nii": job["bold_path"],
            "bold_json": job["bold_json_path"],
            "t1w_nii": job["t1w_path"],
            "mni_template": Path(inputs["mni_template"]),
            "cc200_atlas": Path(inputs["cc200_atlas"]),
        }
        files = {
            key: {"filename": p.name, "resolved_path": str(p.resolve()), "sha256": poc.compute_sha256(p)}
            for key, p in paths.items()
        }
        magic = "NEUROADHD_SYNTHETIC_DATASET_V2"
        manifest = tmp_path / "synthetic_manifest.json"
        manifest.write_text(json.dumps({
            "manifest_magic": magic,
            "subject_id": job["dataset_id"],
            "files": files,
            "integrity_hmac": poc.compute_manifest_hmac(magic, job["dataset_id"], files),
        }), encoding="utf-8")
        return poc.run_poc_v2_pipeline(
            bold_path=paths["bold_nii"],
            bold_json_path=paths["bold_json"],
            t1w_path=paths["t1w_nii"],
            atlas_path=paths["cc200_atlas"],
            template_path=paths["mni_template"],
            output_dir=job["output_dir"],
            subject_id=job["dataset_id"],
            manifest_path=manifest,
            registration_profile="fast",
        )

    result = request_upload_run(service, session_id, authorization_check=APPROVE, executor=synthetic_executor)
    assert result["status"] == "COMPLETED", result["reason"]
    report = json.loads((service._session_dir(session_id) / REPORT_NAME).read_text(encoding="utf-8"))
    assert report["participant_info"]["age_years"] == 10.0
    assert report["participant_info"]["used_as_model_input"] is False
    assert report["motion_qc"]["verdict"] == "REJECT"
    assert report["model_prediction"] is None
    provenance = Path(report["output_dir"]) / "provenance.json"
    assert "participant_info" not in provenance.read_text(encoding="utf-8")


def test_frontend_describes_outcomes():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not available")
    script = """
const assert = require("assert");
global.document = { getElementById: () => null, addEventListener: () => {}, querySelectorAll: () => [] };
const app = require(process.argv[1]);
assert.ok(app.describeUploadRun({ status: "BLOCKED_AUTHORIZATION", reason: "R" }).startsWith("Blocked: research"));
assert.ok(app.describeUploadRun({ status: "BLOCKED_EXECUTION_DISABLED" }).includes("disabled"));
assert.strictEqual(app.describeUploadRun({}), "Not run.");
"""
    done = subprocess.run(
        [node, "-e", script, str(ROOT / "frontend" / "app.js")], capture_output=True, text=True, timeout=60
    )
    assert done.returncode == 0, done.stderr
