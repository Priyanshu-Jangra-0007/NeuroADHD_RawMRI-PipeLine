"""The static synthetic phantom must not produce spurious motion (regression for ~2 mm mean FD)."""
import nibabel as nib
import numpy as np

from scripts.run_poc_v2 import generate_synthetic_phantom_session
from src.preprocessing.motion import estimate_motion_parameters


def test_default_phantom_has_negligible_estimated_motion(tmp_path):
    paths = generate_synthetic_phantom_session(tmp_path, t_vol=50, seed=42)
    img = nib.load(str(paths["bold_nii"]))
    _, params, fd = estimate_motion_parameters(img)
    assert np.abs(params[:, 3:]).max() < 0.5, "static phantom should show <0.5 deg rotation"
    assert float(np.mean(fd)) < 0.2, "mean FD of a static phantom must be below the 0.2 mm PASS threshold"
