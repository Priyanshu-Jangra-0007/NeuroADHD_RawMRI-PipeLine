"""Unit tests for QC visualization functions and spatial geometry validation."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np

from src.preprocessing.qc import (
    compute_registration_qc_metrics,
    generate_before_after_qc_figure,
    generate_coregistration_qc_overlay,
    generate_landmark_qc_overlay,
    generate_normalization_qc_overlay,
    generate_parcellation_qc_overlay,
    generate_registration_qc_overlay,
    generate_tissue_mask_qc_overlay,
    validate_qc_grid_alignment,
)


class TestQCVisualization(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.work_dir = Path(self.tmp_dir.name)

        self.shape = (20, 20, 16)
        self.affine = np.diag([3.0, 3.0, 3.0, 1.0])

        bg = np.zeros(self.shape, dtype=np.float32)
        bg[4:16, 4:16, 3:13] = 100.0
        self.bg_img = nib.Nifti1Image(bg, self.affine)

        fg = np.zeros(self.shape, dtype=np.float32)
        fg[6:14, 6:14, 5:11] = 80.0
        self.fg_img = nib.Nifti1Image(fg, self.affine)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_validate_qc_grid_alignment_rejects_shape_mismatch(self):
        mismatched_img = nib.Nifti1Image(np.zeros((15, 15, 10), dtype=np.float32), self.affine)
        with self.assertRaises(ValueError) as ctx:
            validate_qc_grid_alignment(self.bg_img, mismatched_img, "bg", "fg")
        self.assertIn("shape", str(ctx.exception))

    def test_validate_qc_grid_alignment_rejects_affine_mismatch(self):
        diff_affine = np.diag([2.0, 2.0, 2.0, 1.0])
        mismatched_img = nib.Nifti1Image(np.zeros(self.shape, dtype=np.float32), diff_affine)
        with self.assertRaises(ValueError) as ctx:
            validate_qc_grid_alignment(self.bg_img, mismatched_img, "bg", "fg")
        self.assertIn("affine mismatch", str(ctx.exception))

    def test_generate_registration_qc_overlay_creates_valid_file(self):
        out_path = self.work_dir / "reg_qc.png"
        res = generate_registration_qc_overlay(self.bg_img, self.fg_img, out_path, title="Test Reg")
        self.assertTrue(out_path.is_file())
        self.assertGreater(out_path.stat().st_size, 5000)
        self.assertEqual(res, out_path)

    def test_generate_coregistration_qc_overlay(self):
        out_path = self.work_dir / "coreg_qc.png"
        res = generate_coregistration_qc_overlay(self.bg_img, self.fg_img, out_path)
        self.assertTrue(out_path.is_file())
        self.assertGreater(out_path.stat().st_size, 5000)

    def test_generate_normalization_qc_overlay(self):
        out_path = self.work_dir / "norm_qc.png"
        res = generate_normalization_qc_overlay(self.bg_img, self.fg_img, out_path)
        self.assertTrue(out_path.is_file())
        self.assertGreater(out_path.stat().st_size, 5000)

    def test_generate_tissue_mask_qc_overlay(self):
        wm_data = np.zeros(self.shape, dtype=np.int32)
        wm_data[7:13, 7:13, 6:10] = 1
        csf_data = np.zeros(self.shape, dtype=np.int32)
        csf_data[5:7, 5:7, 5:7] = 1

        wm_img = nib.Nifti1Image(wm_data, self.affine)
        csf_img = nib.Nifti1Image(csf_data, self.affine)

        out_path = self.work_dir / "tissue_qc.png"
        res = generate_tissue_mask_qc_overlay(self.bg_img, wm_img, csf_img, out_path)
        self.assertTrue(out_path.is_file())
        self.assertGreater(out_path.stat().st_size, 5000)

    def test_generate_parcellation_qc_overlay(self):
        atlas_data = np.zeros(self.shape, dtype=np.int32)
        atlas_data[5:10, 5:10, 5:10] = 1
        atlas_data[10:15, 10:15, 10:15] = 2
        atlas_img = nib.Nifti1Image(atlas_data, self.affine)

        out_path = self.work_dir / "parc_qc.png"
        res = generate_parcellation_qc_overlay(self.bg_img, atlas_img, out_path)
        self.assertTrue(out_path.is_file())
        self.assertGreater(out_path.stat().st_size, 5000)

    def test_compute_registration_qc_metrics_passing_and_failing(self):
        # High correlation / overlap
        identical_metrics = compute_registration_qc_metrics(self.bg_img, self.bg_img)
        self.assertAlmostEqual(identical_metrics["pearson_r"], 1.0, places=4)
        self.assertAlmostEqual(identical_metrics["rmse"], 0.0, places=4)
        self.assertAlmostEqual(identical_metrics["dice"], 1.0, places=4)
        self.assertTrue(identical_metrics["qc_pass"])

        # Low correlation / failing metrics
        inverted_data = np.zeros(self.shape, dtype=np.float32)
        inverted_data[0:4, 0:4, 0:4] = 100.0  # Non-overlapping
        inverted_img = nib.Nifti1Image(inverted_data, self.affine)

        failing_metrics = compute_registration_qc_metrics(self.bg_img, inverted_img)
        self.assertFalse(failing_metrics["qc_pass"])
        self.assertLess(failing_metrics["dice"], 0.1)

        # With explicit mask
        mask_data = np.zeros(self.shape, dtype=np.int32)
        mask_data[4:16, 4:16, 3:13] = 1
        mask_img = nib.Nifti1Image(mask_data, self.affine)
        masked_metrics = compute_registration_qc_metrics(self.bg_img, self.fg_img, mask=mask_img)
        self.assertIn("pearson_r", masked_metrics)
        self.assertGreater(masked_metrics["n_voxels_evaluated"], 0)

    def test_generate_before_after_qc_figure(self):
        before_data = np.zeros(self.shape, dtype=np.float32)
        before_data[2:10, 2:10, 2:10] = 50.0
        before_img = nib.Nifti1Image(before_data, self.affine)

        out_path = self.work_dir / "before_after_qc.png"
        res = generate_before_after_qc_figure(self.bg_img, before_img, self.fg_img, out_path)
        self.assertTrue(out_path.is_file())
        self.assertGreater(out_path.stat().st_size, 5000)
        self.assertEqual(res, out_path)

    def test_generate_landmark_qc_overlay_and_tre(self):
        # Target landmarks in mm
        t_lms = np.array([
            [12.0, 15.0, 18.0],
            [24.0, 30.0, 36.0],
            [40.0, 40.0, 30.0],
        ])
        # Warped landmarks with small perturbation (mean TRE ~ 1.0 mm)
        w_lms = t_lms + np.array([
            [0.5, 0.5, 0.5],
            [-0.5, 0.0, 0.5],
            [0.2, -0.4, 0.1],
        ])

        out_path = self.work_dir / "landmark_qc.png"
        res_path, metrics = generate_landmark_qc_overlay(
            background_img=self.bg_img,
            target_landmarks_mm=t_lms,
            warped_landmarks_mm=w_lms,
            output_png_path=out_path,
            max_allowed_tre_mm=3.0,
        )
        self.assertTrue(out_path.is_file())
        self.assertGreater(out_path.stat().st_size, 5000)
        self.assertEqual(res_path, out_path)
        self.assertTrue(metrics["qc_pass"])
        self.assertLess(metrics["mean_tre_mm"], 2.0)
        self.assertLess(metrics["max_tre_mm"], 3.0)

        # Test failing TRE
        w_lms_bad = t_lms + 10.0
        out_bad = self.work_dir / "landmark_qc_bad.png"
        _, bad_metrics = generate_landmark_qc_overlay(
            background_img=self.bg_img,
            target_landmarks_mm=t_lms,
            warped_landmarks_mm=w_lms_bad,
            output_png_path=out_bad,
            max_allowed_tre_mm=3.0,
        )
        self.assertFalse(bad_metrics["qc_pass"])
        self.assertGreater(bad_metrics["max_tre_mm"], 10.0)

        # Test shape validation
        with self.assertRaises(ValueError):
            generate_landmark_qc_overlay(self.bg_img, t_lms[:2], w_lms, out_path)

    def test_parcellation_qc_background_identical_across_residual_differences(self):
        """Background pixels in qc_parcellation_cc200.png stay identical when only residuals differ."""
        from PIL import Image
        from unittest import mock
        from dipy.align.imaffine import AffineMap
        from dipy.align.imwarp import DiffeomorphicMap
        from scripts.run_poc_v2 import (
            clean_functional_bold as real_clean_functional_bold,
            generate_synthetic_phantom_session,
            run_poc_v2_pipeline,
        )

        # 1. Direct fixed-windowing test on generate_parcellation_qc_overlay
        rng = np.random.default_rng(7)
        atlas_data = np.zeros(self.shape, dtype=np.int32)
        atlas_data[4:10, 4:10, 3:13] = 1
        atlas_data[10:16, 10:16, 3:13] = 2
        atlas_img = nib.Nifti1Image(atlas_data, self.affine)

        base_bold = np.zeros(self.shape, dtype=np.float32)
        base_bold[4:16, 4:16, 3:13] = 100.0 + rng.normal(0.0, 2.0, size=(12, 12, 10)).astype(np.float32)

        perturbed_bold = base_bold.copy()
        perturbed_bold[4:16, 4:16, 3:13] += rng.normal(0.0, 1.5, size=(12, 12, 10)).astype(np.float32)

        png_a = self.work_dir / "parc_a.png"
        png_b = self.work_dir / "parc_b.png"
        generate_parcellation_qc_overlay(nib.Nifti1Image(base_bold, self.affine), atlas_img, png_a)
        generate_parcellation_qc_overlay(nib.Nifti1Image(perturbed_bold, self.affine), atlas_img, png_b)

        img_a = np.asarray(Image.open(png_a))[..., :3]
        img_b = np.asarray(Image.open(png_b))[..., :3]
        # Sample outside-brain subplot background regions across all 3 orthogonal panels (well outside voxels 4:16)
        h, w = img_a.shape[:2]
        bg_coords = [(h // 2, int(w * 0.03)), (h // 2, int(w * 0.37)), (h // 2, int(w * 0.70))]
        for r, c in bg_coords:
            self.assertEqual(img_a[r, c].tolist(), [0, 0, 0])
            self.assertEqual(img_b[r, c].tolist(), [0, 0, 0])
        np.testing.assert_array_equal(
            img_a[h // 2 - 30 : h // 2 + 30, int(w * 0.02) : int(w * 0.05)],
            img_b[h // 2 - 30 : h // 2 + 30, int(w * 0.02) : int(w * 0.05)],
        )

        # 2. End-to-end run_poc_v2_pipeline check: two runs differing ONLY in nuisance residuals
        orig_env = {"NEUROADHD_HMAC_KEY": "test_hmac_key"}
        inputs_dir = self.work_dir / "inputs"
        with mock.patch.dict("os.environ", orig_env):
            synth = generate_synthetic_phantom_session(inputs_dir, t_vol=50, seed=19)
            target_aff = nib.load(str(synth["cc200_atlas"])).affine
            target_shape = nib.load(str(synth["cc200_atlas"])).shape[:3]
            epi_img = nib.load(str(synth["bold_nii"]))
            epi_aff = epi_img.affine
            epi_shape = epi_img.shape[:3]
            t_vol = epi_img.shape[3]
            ident = AffineMap(
                np.eye(4, dtype=np.float64),
                domain_grid_shape=epi_shape,
                domain_grid2world=epi_aff,
                codomain_grid_shape=epi_shape,
                codomain_grid2world=epi_aff,
            )

            def _fast_motion(bold_img):
                m_rng = np.random.default_rng(123)
                params = m_rng.normal(0.0, 0.05, size=(t_vol, 6))
                fd = np.abs(m_rng.normal(0.0, 0.02, size=t_vol))
                fd[0] = 0.0
                return [ident] * t_vol, params, fd

            def _fast_epi(mean_epi, t1_brain, level_iters=None, **kwargs):
                return np.eye(4, dtype=np.float64), AffineMap(
                    np.eye(4, dtype=np.float64),
                    domain_grid_shape=t1_brain.shape[:3],
                    domain_grid2world=t1_brain.affine,
                    codomain_grid_shape=epi_shape,
                    codomain_grid2world=epi_aff,
                )

            def _fast_mni(t1_brain, mni_img, affine_level_iters=None, syn_level_iters=None, **kwargs):
                syn_map = DiffeomorphicMap(
                    3,
                    disp_shape=target_shape,
                    disp_grid2world=target_aff,
                    domain_shape=t1_brain.shape[:3],
                    domain_grid2world=t1_brain.affine,
                    codomain_shape=target_shape,
                    codomain_grid2world=target_aff,
                )
                syn_map.forward = np.zeros((*target_shape, 3), dtype=np.float32)
                syn_map.backward = np.zeros((*target_shape, 3), dtype=np.float32)
                syn_map.is_inverse = True
                return np.eye(4, dtype=np.float64), syn_map

            def _clean_variant_a(resampled_bold, confounds_df, **kwargs):
                return real_clean_functional_bold(resampled_bold, confounds_df, **kwargs)

            def _clean_variant_b(resampled_bold, confounds_df, **kwargs):
                cleaned = real_clean_functional_bold(resampled_bold, confounds_df, **kwargs)
                arr = np.asanyarray(cleaned.dataobj, dtype=np.float32).copy()
                nz = np.any(arr != 0.0, axis=3)
                arr[nz] = arr[nz] * 2.5 + 0.75
                return nib.Nifti1Image(arr, cleaned.affine, cleaned.header)

            outputs = []
            for label, clean_fn in [("res_a", _clean_variant_a), ("res_b", _clean_variant_b)]:
                with mock.patch("scripts.run_poc_v2.estimate_motion_parameters", side_effect=_fast_motion), mock.patch(
                    "scripts.run_poc_v2.register_epi_to_t1w", side_effect=_fast_epi
                ), mock.patch("scripts.run_poc_v2.register_t1w_to_mni", side_effect=_fast_mni), mock.patch(
                    "scripts.run_poc_v2.clean_functional_bold", side_effect=clean_fn
                ):
                    res = run_poc_v2_pipeline(
                        bold_path=synth["bold_nii"],
                        bold_json_path=synth["bold_json"],
                        t1w_path=synth["t1w_nii"],
                        atlas_path=synth["cc200_atlas"],
                        template_path=synth["mni_template"],
                        output_dir=self.work_dir / label,
                        manifest_path=synth["synthetic_manifest"],
                    )
                outputs.append(Path(res["output_dir"]) / "qc_parcellation_cc200.png")

        px_a = np.asarray(Image.open(outputs[0]))[..., :3]
        px_b = np.asarray(Image.open(outputs[1]))[..., :3]
        self.assertEqual(px_a[180, 100].tolist(), [0, 0, 0])
        np.testing.assert_array_equal(px_a, px_b)



if __name__ == "__main__":
    unittest.main()

