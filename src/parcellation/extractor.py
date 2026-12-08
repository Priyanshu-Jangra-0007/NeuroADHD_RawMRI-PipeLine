"""Craddock 200 (CC200) ROI time series extraction and validation."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import nibabel as nib
import numpy as np
import pandas as pd
from nilearn.maskers import NiftiLabelsMasker

# Canonical CC200 reference constants
CANONICAL_CC200_SHA256 = "9467afce23ad7197fbbc8c96aadc8c0c2e36d4938445e3c1570a5deac489c650"
CANONICAL_CC200_SHAPE = (63, 75, 61)
CANONICAL_CC200_ZOOMS = (3.0, 3.0, 3.0)
CANONICAL_CC200_AFFINE = np.array(
    [
        [-3.0, 0.0, 0.0, 93.0],
        [0.0, 3.0, 0.0, -129.0],
        [0.0, 0.0, 3.0, -72.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)


def verify_canonical_cc200_atlas(
    atlas_path: Union[str, Path],
) -> Dict[str, Any]:
    """Perform rigorous identity and geometric verification of the CC200 atlas file.

    Validates:
    - File existence.
    - Exact SHA-256 cryptographic hash (9467afce23ad7197fbbc8c96aadc8c0c2e36d4938445e3c1570a5deac489c650).
    - Exact 3D grid dimensions (63, 75, 61).
    - Voxel zooms (3.0, 3.0, 3.0) mm.
    - Reference affine matrix.
    - Exactly 200 non-zero contiguous integer labels 1..200.

    Parameters
    ----------
    atlas_path : Union[str, Path]
        Path to the CC200 NIfTI atlas file.

    Returns
    -------
    Dict[str, Any]
        Metadata dictionary confirming atlas verification with details.

    Raises
    ------
    FileNotFoundError
        If atlas file is missing.
    ValueError
        If any checksum, geometry, affine, or label requirement is violated.
    """
    path = Path(atlas_path)
    if not path.is_file():
        raise FileNotFoundError(f"Canonical CC200 atlas file not found at: {path}")

    # 1. Cryptographic SHA-256 Checksum Verification
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    actual_sha256 = hasher.hexdigest()

    if actual_sha256 != CANONICAL_CC200_SHA256:
        raise ValueError(
            f"CC200 atlas SHA-256 mismatch: expected {CANONICAL_CC200_SHA256}, got {actual_sha256}. "
            "Atlas file integrity verification failed; file is corrupt or unauthorized."
        )

    # 2. Geometric Verification
    atlas_img = nib.load(str(path))
    if atlas_img.shape[:3] != CANONICAL_CC200_SHAPE:
        raise ValueError(
            f"CC200 atlas shape mismatch: expected {CANONICAL_CC200_SHAPE}, got {atlas_img.shape[:3]}."
        )

    zooms = tuple(np.round(atlas_img.header.get_zooms()[:3], 1))
    if zooms != CANONICAL_CC200_ZOOMS:
        raise ValueError(
            f"CC200 atlas voxel zoom mismatch: expected {CANONICAL_CC200_ZOOMS}, got {zooms}."
        )

    if not np.allclose(atlas_img.affine, CANONICAL_CC200_AFFINE, atol=1e-3):
        raise ValueError(
            f"CC200 atlas affine mismatch. Expected:\n{CANONICAL_CC200_AFFINE}\nGot:\n{atlas_img.affine}"
        )

    # 3. Label Completeness Verification
    atlas_data = np.asanyarray(atlas_img.dataobj, dtype=np.int32)
    unique_labels = np.unique(atlas_data[atlas_data > 0])
    if len(unique_labels) != 200:
        raise ValueError(
            f"CC200 atlas must contain exactly 200 non-zero ROIs, found {len(unique_labels)}."
        )
    if not np.array_equal(unique_labels, np.arange(1, 201)):
        raise ValueError(
            "CC200 atlas labels are not contiguous integers from 1 to 200."
        )

    return {
        "verified": True,
        "sha256": actual_sha256,
        "shape": atlas_img.shape[:3],
        "zooms": zooms,
        "n_rois": 200,
        "atlas_path": str(path.resolve()),
        "affine": atlas_img.affine,
    }


def resolve_censor_volumes(
    censor_volumes: Optional[Sequence[int]],
    t_vol: int,
    min_retained: int = 50,
) -> Tuple[List[int], List[int]]:
    """Validate explicitly configured volume censoring indices and compute kept frame indices.

    When ``censor_volumes`` is None, no volumes are removed and all ``t_vol`` frames
    ``[0, ..., t_vol - 1]`` are preserved without silent cropping or padding.
    """
    if t_vol < min_retained:
        raise ValueError(f"Insufficient BOLD timepoints: {t_vol} (minimum required: {min_retained})")

    if censor_volumes is None:
        return [], list(range(t_vol))

    if isinstance(censor_volumes, (str, bytes)):
        raise ValueError("censor_volumes must be a sequence of integer volume indices, not a string.")

    censored_set = set()
    for raw_idx in censor_volumes:
        if isinstance(raw_idx, bool) or not isinstance(raw_idx, (int, np.integer)):
            raise ValueError(
                f"Invalid censor volume index {raw_idx!r}: expected non-boolean integer in [0, {t_vol - 1}]."
            )
        idx = int(raw_idx)
        if idx < 0 or idx >= t_vol:
            raise ValueError(
                f"Censor volume index {idx} is out of bounds for scan length T={t_vol}."
            )
        censored_set.add(idx)

    censored_sorted = sorted(censored_set)
    kept_indices = [i for i in range(t_vol) if i not in censored_set]
    if len(kept_indices) < min_retained:
        raise ValueError(
            f"Insufficient BOLD timepoints remaining after configured volume censoring: "
            f"{len(kept_indices)} kept out of {t_vol} (minimum required: {min_retained})."
        )
    return censored_sorted, kept_indices


def _validate_cc200_atlas_labels(atlas_img: nib.Nifti1Image) -> None:
    """Require atlas labels to contain integer background 0 and exact ROIs 1..200."""
    atlas_raw = np.asanyarray(atlas_img.dataobj)
    if not np.issubdtype(atlas_raw.dtype, np.integer):
        if not np.all(np.isfinite(atlas_raw)) or not np.all(atlas_raw == np.floor(atlas_raw)):
            raise ValueError(
                "CC200 atlas contains non-finite or non-integer voxel labels; "
                "expected background 0 and exact integer ROI labels 1..200."
            )
    atlas_data = atlas_raw.astype(np.int64, copy=False)
    if np.any(atlas_data < 0):
        raise ValueError(
            f"CC200 atlas contains negative label(s) (min={int(atlas_data.min())}); "
            "expected background 0 and exact integer ROI labels 1..200."
        )
    unique_labels = np.unique(atlas_data[atlas_data != 0])
    if len(unique_labels) != 200:
        raise ValueError(f"Expected exactly 200 ROIs from CC200 atlas, found {len(unique_labels)}")
    expected_labels = np.arange(1, 201, dtype=np.int64)
    if not np.array_equal(unique_labels, expected_labels):
        missing_labels = np.setdiff1d(expected_labels, unique_labels)
        unexpected_labels = np.setdiff1d(unique_labels, expected_labels)
        raise ValueError(
            "CC200 atlas labels must be exact integers 1..200; "
            f"missing={missing_labels[:10].tolist()}, unexpected={unexpected_labels[:10].tolist()}."
        )


def _validate_masker_labels_order(masker: NiftiLabelsMasker) -> None:
    """Verify NiftiLabelsMasker extracted ROIs 1..200 in exact ascending order."""
    raw_labels = getattr(masker, "labels_", None)
    if raw_labels is None:
        raise ValueError("NiftiLabelsMasker did not expose labels_ after fit_transform.")

    parsed_labels: List[int] = []
    for raw_lbl in raw_labels:
        if isinstance(raw_lbl, bool):
            raise ValueError(f"Invalid boolean label {raw_lbl!r} in masker.labels_.")
        if isinstance(raw_lbl, (int, np.integer)):
            parsed_labels.append(int(raw_lbl))
        else:
            try:
                float_lbl = float(raw_lbl)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid non-numeric label {raw_lbl!r} in masker.labels_.") from exc
            if not np.isfinite(float_lbl) or not float_lbl.is_integer():
                raise ValueError(f"Non-integer label {raw_lbl!r} in masker.labels_.")
            parsed_labels.append(int(float_lbl))

    expected_roi_order = list(range(1, 201))
    # Nilearn >=0.10 includes background_label (0) first when background voxels exist in labels_img
    if parsed_labels != [0, *expected_roi_order] and parsed_labels != expected_roi_order:
        raise ValueError(
            "NiftiLabelsMasker labels_ order mismatch: expected [0, 1..200] or [1..200], "
            f"got length={len(parsed_labels)} head={parsed_labels[:10]} tail={parsed_labels[-5:]}."
        )


def extract_cc200_timeseries(
    cleaned_bold_img: nib.Nifti1Image,
    atlas_img: nib.Nifti1Image,
    censor_volumes: Optional[Sequence[int]] = None,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Extract mean BOLD time series across 200 CC200 parcels and validate against historical schema.

    Parameters
    ----------
    cleaned_bold_img : nib.Nifti1Image
        Cleaned, bandpass-filtered 4D functional scan in MNI152 space.
    atlas_img : nib.Nifti1Image
        Authentic CC200 atlas image containing integer labels 1..200.
    censor_volumes : Optional[Sequence[int]]
        Optional 0-based volume indices to drop after continuous-TR temporal cleaning.
        When None (default), all T volumes are preserved without silent cropping.

    Returns
    -------
    Tuple[pd.DataFrame, np.ndarray]
        - Formatted DataFrame matching roi_CC200.csv: 200 rows x (1 + T_retained) columns,
          where column 0 is ``'node/volume'`` (ROI IDs 1..200, NOT a timepoint) and the
          remaining ``T_retained`` columns contain the kept 0-based volume timepoints.
        - NumPy array of shape (T_retained, 200) containing aligned ROI time series.
    """
    if cleaned_bold_img.ndim != 4:
        raise ValueError(
            f"Expected 4D cleaned BOLD image, got {cleaned_bold_img.ndim}D image of shape {cleaned_bold_img.shape}"
        )

    # Validate spatial dimensions and affine alignment between cleaned BOLD and CC200 atlas
    bold_shape = cleaned_bold_img.shape[:3]
    atlas_shape = atlas_img.shape[:3]
    if bold_shape != atlas_shape:
        raise ValueError(
            f"Spatial dimension mismatch between cleaned BOLD {bold_shape} and CC200 atlas {atlas_shape}"
        )
    if not np.allclose(cleaned_bold_img.affine, atlas_img.affine, atol=1e-4):
        raise ValueError(
            "Affine mismatch between cleaned BOLD image and CC200 atlas. "
            "Cleaned BOLD data must be resampled to the exact CC200 reference grid before extraction."
        )

    # Validate CC200 atlas labels upfront to fail closed on incomplete, negative, fractional, or shifted labels
    _validate_cc200_atlas_labels(atlas_img)

    t_input = int(cleaned_bold_img.shape[3])
    censored_sorted, kept_indices = resolve_censor_volumes(censor_volumes, t_input, min_retained=50)

    # Use nilearn NiftiLabelsMasker for spatial mean extraction per label
    # Setting resampling_target=None ensures unexpected geometry mismatches raise an error
    # instead of silently triggering internal interpolation
    masker = NiftiLabelsMasker(
        labels_img=atlas_img,
        background_label=0,
        standardize=None,
        detrend=False,
        resampling_target=None,
        verbose=0,
    )

    # signals_all shape: (T_input, N_ROIs)
    signals_all = masker.fit_transform(cleaned_bold_img)
    t_vol, n_rois = signals_all.shape

    if t_vol != t_input:
        raise ValueError(
            f"Unexpected timepoint count mismatch from NiftiLabelsMasker: extracted {t_vol} != input {t_input}"
        )
    if n_rois != 200:
        raise ValueError(f"Expected exactly 200 ROIs from CC200 atlas, extracted {n_rois}")
    _validate_masker_labels_order(masker)

    if censored_sorted:
        signals = np.asarray(signals_all[kept_indices, :], dtype=signals_all.dtype)
        time_columns = [str(i) for i in kept_indices]
    else:
        signals = signals_all
        time_columns = [str(i) for i in range(t_input)]

    t_retained = int(signals.shape[0])
    if t_retained < 50:
        raise ValueError(f"Insufficient BOLD timepoints extracted: {t_retained} (minimum required: 50)")
    if not np.isfinite(signals).all():
        raise ValueError("Extracted CC200 ROI time series contain non-finite (NaN/Inf) values.")

    # Validate signal variance across all 200 ROIs
    stds = np.std(signals, axis=0, ddof=0)
    constant_rois = int(np.count_nonzero(stds == 0.0))
    if constant_rois > 0:
        raise ValueError(
            f"Extraction produced {constant_rois} constant (zero-variance) ROI signals. "
            "Pearson correlations are undefined; scan must be rejected."
        )

    # Format to match exact historical C-PAC roi_CC200.csv layout:
    # 200 rows, column 0 is 'node/volume' with integer labels 1..200 (identifier column, not a timepoint),
    # remaining T_retained columns are kept volume indices (e.g. '0', '1', ..., 'T-1')
    roi_by_time = signals.T  # shape: (200, T_retained)
    df = pd.DataFrame(roi_by_time, columns=time_columns)
    df.insert(0, "node/volume", np.arange(1, 201))

    return df, signals
