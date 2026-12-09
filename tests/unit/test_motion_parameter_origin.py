"""Tests verifying centred rigid motion estimation and volume-centre translation reporting."""
from __future__ import annotations

from unittest import mock

import nibabel as nib
import numpy as np
from scipy.spatial.transform import Rotation

from dipy.align.imaffine import AffineMap

from src.preprocessing.motion import apply_motion_transforms, estimate_motion_parameters

# Observed cross-origin spread after centring affreg.optimize is 0.0 mm / 0.0 deg;
# 1e-6 guards IEEE-754 floating-point differences without loosening beyond machine precision.
CROSS_ORIGIN_TRANS_TOL_MM = 1e-6
CROSS_ORIGIN_ANGLE_TOL_DEG = 1e-6
CROSS_ORIGIN_FD_TOL_MM = 1e-6


def _affine_with_world_centre(
    shape: tuple[int, int, int],
    voxel_size: float,
    world_centre: tuple[float, float, float],
) -> np.ndarray:
    affine = np.diag([voxel_size, voxel_size, voxel_size, 1.0]).astype(np.float64)
    voxel_centre = (np.asarray(shape, dtype=np.float64) - 1.0) / 2.0
    affine[:3, 3] = np.asarray(world_centre, dtype=np.float64) - voxel_size * voxel_centre
    return affine


def _make_rotated_ellipsoid_4d(
    shape: tuple[int, int, int],
    voxel_size: float,
    world_centre: tuple[float, float, float],
    rotations_deg: list[tuple[float, float, float]],
    translations_mm: list[tuple[float, float, float]],
) -> nib.Nifti1Image:
    """Create a 4D asymmetric synthetic phantom with known rigid motion around its volume centre."""
    affine = _affine_with_world_centre(shape, voxel_size, world_centre)
    c = (affine @ np.array([*((np.asarray(shape, dtype=np.float64) - 1.0) / 2.0), 1.0]))[:3]
    ii, jj, kk = np.indices(shape, dtype=np.float64)
    inv_aff = np.linalg.inv(affine)

    vols = []
    for rot_deg, trans_mm in zip(rotations_deg, translations_mm):
        r_mat = Rotation.from_euler("xyz", rot_deg, degrees=True).as_matrix()
        m_world = np.eye(4, dtype=np.float64)
        m_world[:3, :3] = r_mat
        m_world[:3, 3] = c - r_mat @ c + np.asarray(trans_mm, dtype=np.float64)
        m_vox = inv_aff @ m_world @ affine

        si = m_vox[0, 0] * ii + m_vox[0, 1] * jj + m_vox[0, 2] * kk + m_vox[0, 3]
        sj = m_vox[1, 0] * ii + m_vox[1, 1] * jj + m_vox[1, 2] * kk + m_vox[1, 3]
        sk = m_vox[2, 0] * ii + m_vox[2, 1] * jj + m_vox[2, 2] * kk + m_vox[2, 3]

        wx = affine[0, 0] * si + affine[0, 3] - c[0]
        wy = affine[1, 1] * sj + affine[1, 3] - c[1]
        wz = affine[2, 2] * sk + affine[2, 3] - c[2]
        vol = (
            100.0 * np.exp(-((wx / 16.0) ** 2 + (wy / 12.0) ** 2 + (wz / 10.0) ** 2))
            + 40.0 * np.exp(-(((wx - 6.0) / 5.0) ** 2 + ((wy + 4.0) / 4.0) ** 2 + ((wz - 3.0) / 4.0) ** 2))
        )
        vols.append(vol.astype(np.float32))

    return nib.Nifti1Image(np.stack(vols, axis=-1), affine)


def test_pure_rotation_about_volume_centre_gives_near_zero_translation() -> None:
    """A 1-degree rotation about volume centres at (0,0,0), (45,45,30), and (100,100,50) mm gives ~0 translation and FD ~0.873 mm."""
    shape = (24, 24, 18)
    voxel_size = 3.0
    rot_z_1deg = Rotation.from_euler("xyz", [0.0, 0.0, 1.0], degrees=True).as_matrix()
    centres = [(0.0, 0.0, 0.0), (45.0, 45.0, 30.0), (100.0, 100.0, 50.0)]

    for world_centre in centres:
        affine = _affine_with_world_centre(shape, voxel_size, world_centre)
        c = (affine @ np.array([*((np.asarray(shape, dtype=np.float64) - 1.0) / 2.0), 1.0]))[:3]
        np.testing.assert_allclose(c, world_centre, atol=1e-10)

        t_to_c = np.eye(4, dtype=np.float64)
        t_to_c[:3, 3] = -c
        centered_affine = t_to_c @ affine

        m_c_rot = np.eye(4, dtype=np.float64)
        m_c_rot[:3, :3] = rot_z_1deg

        expected_m_world = np.eye(4, dtype=np.float64)
        expected_m_world[:3, :3] = rot_z_1deg
        expected_m_world[:3, 3] = c - rot_z_1deg @ c

        img = nib.Nifti1Image(np.ones((*shape, 2), dtype=np.float32), affine)
        vol_transforms_c = [
            AffineMap(np.eye(4, dtype=np.float64), domain_grid2world=centered_affine, codomain_grid2world=centered_affine),
            AffineMap(m_c_rot, domain_grid2world=centered_affine, codomain_grid2world=centered_affine),
        ]

        with mock.patch("src.preprocessing.motion.transform_centers_of_mass") as mock_com, mock.patch(
            "src.preprocessing.motion.AffineRegistration"
        ) as mock_affreg:
            mock_com.return_value = vol_transforms_c[0]
            mock_affreg.return_value.optimize.side_effect = vol_transforms_c
            transforms, motion_params, fd = estimate_motion_parameters(img)

            # Confirm DIPY optimization received T(-c) @ affine
            call_kwargs = mock_affreg.return_value.optimize.call_args.kwargs
            np.testing.assert_allclose(call_kwargs["static_grid2world"], centered_affine, atol=1e-12)
            np.testing.assert_allclose(call_kwargs["moving_grid2world"], centered_affine, atol=1e-12)

        # Transforms returned for resampling remain in the original world frame via T(c) @ M_c @ T(-c)
        np.testing.assert_allclose(transforms[1].affine, expected_m_world, atol=1e-12)
        np.testing.assert_allclose(transforms[1].domain_grid2world, affine, atol=1e-12)
        np.testing.assert_allclose(motion_params[1, :3], np.zeros(3), atol=1e-12)
        np.testing.assert_allclose(motion_params[1, 3:6], [0.0, 0.0, 1.0], atol=1e-6)
        assert abs(fd[1] - 50.0 * np.deg2rad(1.0)) < 1e-4, f"Unexpected FD={fd[1]} for centre={world_centre}"


def test_real_estimate_motion_parameters_pure_rotation_and_origin_invariance() -> None:
    """Running real estimate_motion_parameters() on an asymmetric synthetic volume is invariant to world origin."""
    shape = (24, 24, 20)
    voxel_size = 3.0
    rotations = [(0.0, 0.0, 0.0), (0.0, 0.0, 1.5), (-1.0, 0.8, 0.5)]
    translations = [(0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.6, -0.4, 0.3)]
    centres = [(0.0, 0.0, 0.0), (45.0, 45.0, 30.0), (100.0, 100.0, 50.0), (45.3, -12.7, 31.9)]

    results = []
    for world_centre in centres:
        bold_img = _make_rotated_ellipsoid_4d(shape, voxel_size, world_centre, rotations, translations)
        transforms, params, fd = estimate_motion_parameters(bold_img)
        results.append((params, fd, transforms))

        diff_pure_rot = params[1, :3] - params[0, :3]
        assert np.linalg.norm(diff_pure_rot) < 0.05, (
            f"Pure rotation about volume centre at {world_centre} yielded false translation {diff_pure_rot}"
        )

    base_params, base_fd, _ = results[0]
    for idx, world_centre in enumerate(centres[1:], start=1):
        comp_params, comp_fd, _ = results[idx]
        np.testing.assert_allclose(
            comp_params[:, :3],
            base_params[:, :3],
            atol=CROSS_ORIGIN_TRANS_TOL_MM,
            err_msg=f"Origin shift changed translation params at {world_centre}",
        )
        np.testing.assert_allclose(
            comp_params[:, 3:],
            base_params[:, 3:],
            atol=CROSS_ORIGIN_ANGLE_TOL_DEG,
            err_msg=f"Origin shift changed rotation angles at {world_centre}",
        )
        np.testing.assert_allclose(
            comp_fd,
            base_fd,
            atol=CROSS_ORIGIN_FD_TOL_MM,
            err_msg=f"Origin shift changed FD at {world_centre}",
        )


def test_real_estimate_motion_parameters_pure_rotation_same_angles_and_translations_across_origins() -> None:
    """The same pure 1-degree rotation at (0,0,0), (45,45,30), (100,100,50) mm gives identical angles and translations."""
    shape = (24, 24, 20)
    voxel_size = 3.0
    rotations = [(0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, 0.0)]
    translations = [(0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)]
    centres = [(0.0, 0.0, 0.0), (45.0, 45.0, 30.0), (100.0, 100.0, 50.0)]

    runs = []
    for world_centre in centres:
        bold_img = _make_rotated_ellipsoid_4d(shape, voxel_size, world_centre, rotations, translations)
        _, params, fd = estimate_motion_parameters(bold_img)
        runs.append((params, fd))

        # Relative rotation recovers ~ -1.0 deg pullback around Z with < 0.02 mm spurious translation
        np.testing.assert_allclose(params[1, :3] - params[0, :3], np.zeros(3), atol=0.02)
        np.testing.assert_allclose(params[1, 3:] - params[0, 3:], [0.0, 0.0, -1.0], atol=0.15)

    base_params, base_fd = runs[0]
    for idx, world_centre in enumerate(centres[1:], start=1):
        comp_params, comp_fd = runs[idx]
        np.testing.assert_allclose(
            comp_params[:, :3],
            base_params[:, :3],
            atol=CROSS_ORIGIN_TRANS_TOL_MM,
            err_msg=f"Pure-rotation translation diverged at {world_centre}",
        )
        np.testing.assert_allclose(
            comp_params[:, 3:],
            base_params[:, 3:],
            atol=CROSS_ORIGIN_ANGLE_TOL_DEG,
            err_msg=f"Pure-rotation angles diverged at {world_centre}",
        )
        np.testing.assert_allclose(
            comp_fd,
            base_fd,
            atol=CROSS_ORIGIN_FD_TOL_MM,
            err_msg=f"Pure-rotation FD diverged at {world_centre}",
        )


def test_pure_translation_reported_unchanged_and_resampling_preserves_transform() -> None:
    """Pure translation (R = I) is unchanged regardless of world origin, and conjugated world transforms resample accurately."""
    shape = (20, 20, 16)
    voxel_size = 3.0
    shift = np.array([1.5, -2.25, 0.75], dtype=np.float64)

    for world_centre in [(0.0, 0.0, 0.0), (100.0, 100.0, 50.0)]:
        affine = _affine_with_world_centre(shape, voxel_size, world_centre)
        c = (affine @ np.array([*((np.asarray(shape, dtype=np.float64) - 1.0) / 2.0), 1.0]))[:3]
        t_to_c = np.eye(4, dtype=np.float64)
        t_to_c[:3, 3] = -c
        centered_affine = t_to_c @ affine

        m_trans = np.eye(4, dtype=np.float64)
        m_trans[:3, 3] = shift

        img = nib.Nifti1Image(np.ones((*shape, 2), dtype=np.float32), affine)
        vol_transforms_c = [
            AffineMap(np.eye(4, dtype=np.float64), domain_grid2world=centered_affine, codomain_grid2world=centered_affine),
            AffineMap(m_trans, domain_grid2world=centered_affine, codomain_grid2world=centered_affine),
        ]
        with mock.patch("src.preprocessing.motion.transform_centers_of_mass") as mock_com, mock.patch(
            "src.preprocessing.motion.AffineRegistration"
        ) as mock_affreg:
            mock_com.return_value = vol_transforms_c[0]
            mock_affreg.return_value.optimize.side_effect = vol_transforms_c
            transforms, motion_params, _fd = estimate_motion_parameters(img)

        np.testing.assert_allclose(motion_params[1, :3], shift, atol=1e-12)
        np.testing.assert_allclose(motion_params[1, 3:6], np.zeros(3), atol=1e-12)
        np.testing.assert_allclose(transforms[1].affine, m_trans, atol=1e-12)

    # Exact offset-origin resampling round-trip: transformed moving volume aligns back to reference
    offset_shape = (24, 24, 20)
    bold = _make_rotated_ellipsoid_4d(
        offset_shape,
        voxel_size,
        (45.0, 45.0, 30.0),
        [(0.0, 0.0, 0.0), (1.0, -0.5, 2.0), (0.0, 0.0, 0.0)],
        [(0.0, 0.0, 0.0), (1.2, -0.8, 0.5), (0.0, 0.0, 0.0)],
    )
    transforms, _, _ = estimate_motion_parameters(bold)
    realigned = apply_motion_transforms(bold, transforms)
    assert realigned.shape == bold.shape

    raw_data = bold.get_fdata(dtype=np.float32)
    realigned_data = realigned.get_fdata(dtype=np.float32)
    mae_before = float(np.mean(np.abs(raw_data[..., 0] - raw_data[..., 1])))
    mae_after = float(np.mean(np.abs(realigned_data[..., 0] - realigned_data[..., 1])))
    assert mae_after < mae_before * 0.25, f"Resampling at offset origin failed to align moving vol ({mae_after} vs {mae_before})"
