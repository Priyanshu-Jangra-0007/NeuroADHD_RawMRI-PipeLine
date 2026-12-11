"""Check local copies of the approved brain template against the recorded manifest.

The template images are not stored in this repository. configs/template_resources.json
records which files were approved; this module only reads and compares them.
"""

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any, Dict, Optional, Union

import nibabel as nib
import numpy as np

DEFAULT_MANIFEST_PATH = Path(__file__).resolve().parents[2] / "configs" / "template_resources.json"


def load_template_manifest(path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    with open(path or DEFAULT_MANIFEST_PATH, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _digest(path: Path, algorithm: str) -> str:
    # MD5 is what the template source publishes; it detects wrong or damaged files only.
    digest = hashlib.new(algorithm, usedforsecurity=False)
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check_file(path: Path, entry: Dict[str, Any], grid: Dict[str, Any]) -> Dict[str, Any]:
    result: Dict[str, Any] = {"role": entry["role"], "filename": entry["filename"]}
    if not path.is_file():
        return {**result, "status": "MISSING"}
    if path.stat().st_size != entry["size_bytes"] or _digest(path, "md5") != entry["md5"]:
        return {**result, "status": "CHECKSUM_MISMATCH"}
    if "sha256" in entry and _digest(path, "sha256") != entry["sha256"]:
        return {**result, "status": "CHECKSUM_MISMATCH"}
    image = nib.load(str(path))
    if list(image.shape) != grid["shape"] or not np.allclose(
        image.header.get_zooms()[:3], grid["voxel_size_mm"], atol=1e-3
    ):
        return {**result, "status": "GRID_MISMATCH"}
    return {**result, "status": "OK", "sha256": _digest(path, "sha256")}


def verify_templates(
    directory: Union[str, Path], manifest: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    manifest = manifest or load_template_manifest()
    files = [
        _check_file(Path(directory) / entry["filename"], entry, manifest["expected_grid"])
        for entry in manifest["files"]
    ]
    return {
        "template_id": manifest["choice"]["template_id"],
        "all_ok": bool(files) and all(item["status"] == "OK" for item in files),
        "files": files,
    }


def _brain_template_entry(manifest: Dict[str, Any]) -> Dict[str, Any]:
    return next(e for e in manifest["files"] if e["role"] == "anatomical_brain_template")


def copy_approved_brain_template(
    source_dir: Union[str, Path],
    destination_dir: Union[str, Path],
    manifest: Optional[Dict[str, Any]] = None,
) -> Path:
    """Copy the approved brain template, only after every recorded file verifies."""
    manifest = manifest or load_template_manifest()
    report = verify_templates(source_dir, manifest)
    if not report["all_ok"]:
        problems = ", ".join(f"{f['filename']}: {f['status']}" for f in report["files"] if f["status"] != "OK")
        raise ValueError(f"Approved template files failed verification ({problems}).")
    name = _brain_template_entry(manifest)["filename"]
    destination = Path(destination_dir) / name
    shutil.copyfile(Path(source_dir) / name, destination)
    return destination


def describe_template(path: Union[str, Path], manifest: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Record which template a run used and whether it is the approved brain template."""
    manifest = manifest or load_template_manifest()
    sha256 = _digest(Path(path), "sha256")
    approved = sha256 == _brain_template_entry(manifest).get("sha256")
    return {
        "filename": Path(path).name,
        "sha256": sha256,
        "approved_template_id": manifest["choice"]["template_id"] if approved else None,
    }
