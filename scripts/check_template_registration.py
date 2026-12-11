#!/usr/bin/env python3
"""Check that T1w-to-MNI registration can recover a known distortion of the approved template.

The "subject" is the public brain template itself, moved and bent by a known amount, so no
subject data is involved. This shows that the registration code works with these files. It
does not show accuracy on real brains, whose anatomy differs from the template.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.preprocessing.registration import (  # noqa: E402
    REGISTRATION_PROFILES,
    check_process_memory_gb,
    compute_spatial_dice,
    register_t1w_to_mni,
)
from src.validation.template_resources import load_template_manifest, verify_templates  # noqa: E402

# PROVISIONAL pass limits for this self-registration check, not validated acceptance criteria.
MIN_DICE = 0.95
MIN_CORRELATION = 0.90


def make_moved_copy(data: np.ndarray, affine: np.ndarray, seed: int = 42):
    """Return a sampler that applies one known rotation, scale, shift and smooth bend."""
    rng = np.random.default_rng(seed)
    voxel_mm = np.linalg.norm(affine[:3, :3], axis=0)

    angle = np.deg2rad(6.0)
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]]
    )
    matrix = rotation @ np.diag([1.06, 0.95, 1.03])
    shift = np.array([5.0, -6.0, 4.0]) / voxel_mm

    grid = np.indices(data.shape).astype(np.float64)
    centre = (np.array(data.shape) - 1) / 2.0
    coords = np.tensordot(matrix, grid - centre[:, None, None, None], axes=1)
    coords += (centre + shift)[:, None, None, None]
    for axis in range(3):
        bend = gaussian_filter(rng.standard_normal(data.shape), sigma=12.0 / voxel_mm[axis])
        coords[axis] += bend * (3.0 / voxel_mm[axis]) / np.abs(bend).max()

    def sample(volume: np.ndarray, order: int) -> np.ndarray:
        return map_coordinates(volume, coords, order=order, mode="constant", cval=0.0)

    return sample


def _correlation(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    return float(np.corrcoef(a[mask], b[mask])[0, 1])


def run_registration_check(
    template: nib.Nifti1Image, mask: nib.Nifti1Image, profile: str
) -> dict:
    template_data = np.asanyarray(template.dataobj, dtype=np.float32)
    mask_data = np.asanyarray(mask.dataobj) > 0
    sample = make_moved_copy(template_data, template.affine)
    moved = sample(template_data, order=3).astype(np.float32)
    moved_mask = sample(mask_data.astype(np.float32), order=0) > 0.5

    schedule = REGISTRATION_PROFILES[profile]
    started = time.time()
    _, mapping = register_t1w_to_mni(
        nib.Nifti1Image(moved, template.affine),
        template,
        affine_level_iters=list(schedule["t1w_to_mni_affine_level_iters"]),
        syn_level_iters=list(schedule["t1w_to_mni_syn_level_iters"]),
    )
    seconds = time.time() - started

    recovered = mapping.transform(moved)
    recovered_mask = mapping.transform(moved_mask.astype(np.float32), interpolation="nearest") > 0.5
    result = {
        "profile": profile,
        "dice_before": round(float(compute_spatial_dice(mask_data, moved_mask)), 4),
        "dice_after": round(float(compute_spatial_dice(mask_data, recovered_mask)), 4),
        "correlation_before": round(_correlation(template_data, moved, mask_data), 4),
        "correlation_after": round(_correlation(template_data, recovered, mask_data), 4),
        "registration_seconds": round(seconds, 1),
        "peak_memory_gb": round(check_process_memory_gb(), 2),
    }
    result["passed"] = bool(
        result["dice_after"] >= MIN_DICE and result["correlation_after"] >= MIN_CORRELATION
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", default="data/templates", help="folder holding the template files")
    parser.add_argument("--profile", default="full", choices=sorted(REGISTRATION_PROFILES))
    args = parser.parse_args()

    if not verify_templates(args.dir)["all_ok"]:
        print("Template files are missing or wrong. Run scripts/verify_templates.py first.")
        return 2
    names = {item["role"]: item["filename"] for item in load_template_manifest()["files"]}
    result = run_registration_check(
        nib.load(str(Path(args.dir) / names["anatomical_brain_template"])),
        nib.load(str(Path(args.dir) / names["brain_mask"])),
        args.profile,
    )
    result["pass_limits_provisional"] = {"dice": MIN_DICE, "correlation": MIN_CORRELATION}
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
