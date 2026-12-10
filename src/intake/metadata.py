"""Acquisition metadata extraction and participant record validation (Step 6).

Values come only from the BIDS JSON sidecar or the NIfTI header. A missing value is
reported as missing and never filled in. Participant details are record-only and are
not model inputs. Head motion is computed by the pipeline and is never accepted here.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, Mapping, Optional

PRESENT = "PRESENT"
MISSING = "MISSING"
INVALID = "INVALID"

SEX_VALUES = ("female", "male", "other", "unknown")
PARTICIPANT_FIELDS = ("age_years", "sex", "site", "scanner")
_MAX_TEXT = 100


def _number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def _in_range(low: float, high: float) -> Callable[[Any], bool]:
    return lambda v: _number(v) is not None and low < _number(v) < high


def _direction(value: Any) -> bool:
    return isinstance(value, str) and value in ("i", "i-", "j", "j-", "k", "k-")


def _text(value: Any) -> bool:
    return isinstance(value, str) and 0 < len(value.strip()) <= _MAX_TEXT and value.isprintable()


def _slice_timing(value: Any) -> bool:
    if not isinstance(value, list) or not value:
        return False
    return all(_number(v) is not None and _number(v) >= 0.0 for v in value)


# name -> (validator, required, effect when missing or invalid)
_SIDECAR_FIELDS = {
    "RepetitionTime": (
        lambda v: _number(v) is not None and 0.5 <= _number(v) <= 5.0,
        True,
        "Processing stops. TR is never guessed or taken from the NIfTI header.",
    ),
    "EchoTime": (_in_range(0.0, 1.0), False, "Recorded as unknown. Never guessed."),
    "SliceTiming": (_slice_timing, False, "Slice-timing correction is skipped."),
    "SliceEncodingDirection": (_direction, False, "Slice axis must come from the NIfTI header."),
    "PhaseEncodingDirection": (_direction, False, "Distortion correction cannot use this scan's metadata."),
    "TotalReadoutTime": (_in_range(0.0, 1.0), False, "Distortion correction may be skipped."),
    "Manufacturer": (_text, False, "Scanner maker is not recorded."),
    "ManufacturersModelName": (_text, False, "Scanner model is not recorded."),
    "MagneticFieldStrength": (_in_range(0.0, 20.0), False, "Field strength is not recorded."),
}


def extract_acquisition_metadata(sidecar: Any, bold_image: Any = None) -> Dict[str, Any]:
    """Report every expected acquisition field with its value, source and status."""
    source = sidecar if isinstance(sidecar, Mapping) else {}
    fields: Dict[str, Dict[str, Any]] = {}
    for name, (is_valid, required, effect) in _SIDECAR_FIELDS.items():
        raw = source.get(name)
        status = MISSING if raw is None else (PRESENT if is_valid(raw) else INVALID)
        entry: Dict[str, Any] = {
            "status": status,
            "required": required,
            "value": raw if status == PRESENT else None,
            "source": "bids_json" if status == PRESENT else None,
        }
        if status != PRESENT:
            entry["effect"] = effect
        fields[name] = entry

    header: Dict[str, Any] = {}
    if bold_image is not None:
        import nibabel as nib

        zooms = [float(z) for z in bold_image.header.get_zooms()[:3]]
        header = {
            "voxel_size_mm": [round(z, 4) for z in zooms],
            "orientation": "".join(str(c) for c in nib.aff2axcodes(bold_image.affine)),
            "source": "nifti_header",
        }

    return {
        "fields": fields,
        "header": header,
        "missing": [n for n, f in fields.items() if f["status"] == MISSING],
        "invalid": [n for n, f in fields.items() if f["status"] == INVALID],
        "required_missing_or_invalid": [
            n for n, f in fields.items() if f["required"] and f["status"] != PRESENT
        ],
    }


def validate_participant_info(payload: Any) -> Dict[str, Any]:
    """Validate optional user-entered participant details. Raises ValueError."""
    if not isinstance(payload, Mapping):
        raise ValueError("Participant details must be a JSON object.")
    unknown = sorted(set(payload) - set(PARTICIPANT_FIELDS))
    if unknown:
        raise ValueError(
            "Unsupported participant fields: " + ", ".join(unknown)
            + ". Allowed: " + ", ".join(PARTICIPANT_FIELDS) + "."
        )

    record: Dict[str, Any] = {name: None for name in PARTICIPANT_FIELDS}
    age = payload.get("age_years")
    if age is not None:
        if not _in_range(0.0, 120.0)(age):
            raise ValueError("age_years must be a number between 0 and 120.")
        record["age_years"] = float(age)
    sex = payload.get("sex")
    if sex is not None:
        if sex not in SEX_VALUES:
            raise ValueError("sex must be one of: " + ", ".join(SEX_VALUES) + ".")
        record["sex"] = sex
    for name in ("site", "scanner"):
        value = payload.get(name)
        if value is not None:
            if not _text(value):
                raise ValueError(f"{name} must be 1-{_MAX_TEXT} printable characters.")
            record[name] = value.strip()

    record["source"] = "user_entered"
    record["used_as_model_input"] = False
    return record
