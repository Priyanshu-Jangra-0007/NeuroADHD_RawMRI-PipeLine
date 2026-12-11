"""Gated path from a validated upload to the preprocessing pipeline (Step 7).

Two independent locks must both open:

1. the research authorization register must approve ``preprocessing`` for the
   dataset named by the uploaded BOLD file's BIDS subject, and
2. an executor must be supplied. The default executor refuses, because Phase A
   safety policy disables real-scan processing. Nothing here changes that policy.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from src.validation.authorization_gate import ResearchAuthorizationGate

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VALIDATED = "VALIDATED_WAITING_FOR_RESEARCH_AUTHORIZATION"

NOT_VALIDATED = "NOT_VALIDATED"
BLOCKED_AUTHORIZATION = "BLOCKED_AUTHORIZATION"
BLOCKED_EXECUTION_DISABLED = "BLOCKED_EXECUTION_DISABLED"
COMPLETED = "COMPLETED"
FAILED = "FAILED"

REPORT_NAME = "upload_run_report.json"


class ExecutionDisabledError(RuntimeError):
    """Raised by an executor that is not permitted to process the upload."""


def register_authorization_check(dataset_id: str) -> Dict[str, Any]:
    """Check the real authorization register. Raises when not authorized."""
    return ResearchAuthorizationGate(base_dir=PROJECT_ROOT).check_execution_allowed(
        requested_mode="real", dataset_id=dataset_id, requested_operation="preprocessing"
    )


def disabled_executor(job: Dict[str, Any]) -> Dict[str, Any]:
    raise ExecutionDisabledError(
        "Real-scan preprocessing is disabled by Phase A safety policy. Authorization alone does not enable it."
    )


def _redact(text: Any) -> str:
    return re.sub(r"[0-9a-fA-F]{32,}", "[REDACTED_HEX]", str(text))


def request_upload_run(
    intake: Any,
    session_id: str,
    authorization_check: Optional[Callable[[str], Any]] = None,
    executor: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Run a validated upload through the pipeline if, and only if, both locks open."""
    check = authorization_check or register_authorization_check
    run = executor or disabled_executor

    # Re-validate so that staged file hashes are checked again before any use.
    # A converted DICOM session is checked on its BIDS output, not on the raw DICOM files.
    findings = intake.converted_scan_findings(session_id)
    if findings is None:
        findings = intake.validate_scan_session(session_id)["validation"]
    session_dir = intake._session_dir(session_id)

    def finish(status: str, reason: str, dataset_id: Optional[str] = None, **extra: Any) -> Dict[str, Any]:
        manifest = intake._read_manifest(session_dir)
        manifest.setdefault("run_requests", []).append({
            "requested_utc": datetime.now(timezone.utc).isoformat(),
            "dataset_id": dataset_id,
            "status": status,
            "reason": reason,
        })
        manifest["processing_started"] = bool(manifest.get("processing_started")) or status in (COMPLETED, FAILED)
        intake._save_manifest(session_dir, manifest)
        return {"session_id": session_id, "status": status, "reason": reason, "dataset_id": dataset_id, **extra}

    if findings.get("status") != VALIDATED:
        problems = findings.get("errors") or findings.get("missing") or [findings.get("status")]
        return finish(NOT_VALIDATED, "Upload has not passed validation: " + "; ".join(map(str, problems)))

    def staged_path(info: Dict[str, Any]) -> Path:
        return Path(info["path"]) if "path" in info else session_dir / info["relative_path"]

    bold_path = staged_path(findings["bold"])
    match = re.match(r"^(sub-[A-Za-z0-9]+)_", bold_path.name)
    if not match:
        return finish(NOT_VALIDATED, "BOLD filename does not start with a BIDS subject identifier.")
    dataset_id = match.group(1)

    try:
        decision = check(dataset_id)
        authorized = isinstance(decision, dict) and decision.get("real_data_authorized") is True
        reason = "Authorization check did not approve this dataset."
    except Exception as exc:  # fail closed on any gate error
        authorized = False
        reason = _redact(exc)
    if not authorized:
        return finish(BLOCKED_AUTHORIZATION, reason, dataset_id)

    participant = intake._read_manifest(session_dir).get("participant_info")
    job = {
        "dataset_id": dataset_id,
        "bold_path": bold_path,
        "bold_json_path": bold_path.with_name(bold_path.name.split(".nii")[0] + ".json"),
        "t1w_path": staged_path(findings["t1w"]),
        "output_dir": session_dir / "runs",
    }
    try:
        result = run(job)
    except ExecutionDisabledError as exc:
        return finish(BLOCKED_EXECUTION_DISABLED, str(exc), dataset_id)
    except Exception as exc:
        return finish(FAILED, _redact(f"{type(exc).__name__}: {exc}"), dataset_id)

    output_dir = Path(result["output_dir"])
    prediction_path = output_dir / "model_prediction.json"
    report = {
        "session_id": session_id,
        "dataset_id": dataset_id,
        "participant_info": participant,
        "acquisition_metadata": findings.get("acquisition_metadata"),
        "motion_qc": (result.get("provenance") or {}).get("motion_qc"),
        "model_prediction": (
            json.loads(prediction_path.read_text(encoding="utf-8")) if prediction_path.is_file() else None
        ),
        "output_dir": str(output_dir),
        "disclaimer": "Research output only. Not for clinical diagnosis.",
    }
    (session_dir / REPORT_NAME).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return finish(COMPLETED, "Pipeline run completed.", dataset_id, report=report)
