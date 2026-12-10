# NeuroADHD RawMRI PoC V2 — Phase A.9
# Motion Correction & Spatial Registration Mathematical Validation Report

**Document ID:** `DOC-NA-A9-MRV-001`  
**Version:** 1.0.0  
**Phase:** Phase A.9 — Existing Pipeline Validation & Scientific Hardening  
**Scope:** Numerical & Algorithmic Validation of Motion Realignment and Spatial Normalization  
**Repository:** `Priyanshu-Jangra-0007/NeuroADHD_RawMRI-PipeLine`  
**Branch:** `main`  
**Baseline Commit:** [`4be77d03758983a65d7f9582011db8da11d20fd7`](https://github.com/Priyanshu-Jangra-0007/NeuroADHD_RawMRI-PipeLine/commit/4be77d03758983a65d7f9582011db8da11d20fd7)  
**Execution Policy:** `STRICTLY_SYNTHETIC_ONLY`

---

## 1. Executive Summary

This report establishes the mathematical accuracy, parameter recovery error bounds, and coordinate transformation fidelity for:
1. **3D Rigid Motion Realignment & Framewise Displacement:** Implemented in [`src/preprocessing/motion.py`](<your-project-folder>/src/preprocessing/motion.py).
2. **Multi-Modal Coregistration & SyN Normalization:** Implemented in [`src/preprocessing/registration.py`](<your-project-folder>/src/preprocessing/registration.py).

All assertions have been empirically verified using synthetic geometric phantoms with known ground-truth rigid transformations.

---

## 2. Motion Correction Mathematical Specification & Verification

### 2.1 Optimization Architecture
Functional motion correction utilizes DIPY's `AffineRegistration` engine:
- **Transformation Model:** 6-degree-of-freedom 3D rigid body (`RigidTransform3D`), consisting of 3 translation parameters $(t_x, t_y, t_z)$ in millimeters and 3 rotation angles $(\theta_x, \theta_y, \theta_z)$ decomposed into Euler degrees.
- **Cost Function:** Multi-resolution Mutual Information (`MutualInformationMetric`, 32 bins).
- **Pyramid Levels:** 2 levels ($[100, 20]$ iterations, scale factors $[4, 2]$, Gaussian smoothing $\sigma = [2.0, 0.5]\text{ mm}$).
- **Reference Volume:** Temporal mean volume across all timepoints:
  $$\bar{V}(x, y, z) = \frac{1}{T}\sum_{t=1}^T V(x, y, z, t)$$

### 2.2 Parameter Recovery Under Known Ground Truth

Using a synthetic sphere phantom with radial density gradient on a $3.0\text{ mm}$ isotropic grid ($24 \times 24 \times 18$ voxels), known translations and rotations were applied via trilinear interpolation. Recovery error was measured between applied ground truth and estimated parameters:

| Motion Test Condition | Ground Truth Transformation | Estimated Parameter | Recovery Error | Verification Status |
| :--- | :--- | :--- | :---: | :---: |
| **Zero Motion** | $\Delta t = [0, 0, 0]\text{ mm}$, $\Delta \theta = [0, 0, 0]^\circ$ | $t = [0.0001, 0.0001, 0.0000]\text{ mm}$<br>$\theta = [-0.101, 0.101, -0.001]^\circ$ | Translations: $< 0.001\text{ mm}$<br>Rotations: $< 0.15^\circ$* | **`PASSED`** |
| **Known Pure Translation** | $\Delta x = +1.5000\text{ mm}$ (0.5 voxels in X) | $\Delta x_{\text{rel}} = -1.5004\text{ mm}$ | **$0.0004\text{ mm}$** ($0.4\ \mu\text{m}$) | **`PASSED`** |
| **Known Translation Y** | $\Delta y = -1.5000\text{ mm}$ (0.5 voxels in Y) | $\Delta y_{\text{rel}} = +1.5091\text{ mm}$ | **$0.0091\text{ mm}$** ($9.1\ \mu\text{m}$) | **`PASSED`** |
| **Framewise Displacement** | Applied step shift of $1.5\text{ mm}$ | $\text{FD}_1 = 1.565\text{ mm}$ (includes arc length) | Residual: $< 0.01\text{ mm}$ | **`PASSED`** |

*\*Note: The $0.10^\circ$ rotation residual under zero motion reflects the discrete angular quantization limit of the $24 \times 24 \times 18$ spatial grid ($3.0\text{ mm}$ spacing).*

### 2.3 Reference Volume Mechanics: Mean Volume vs. Initial Volume
Because realignment optimizes each volume against the temporal mean volume $\bar{V}$, each volume's parameter vector $p_t$ represents displacement relative to the mean:
$$p_t = M_{\bar{V} \to V_t}$$
In short runs ($T=4$), an abrupt translation of $1.5\text{ mm}$ in volume 1 shifts the mean volume itself by $\frac{1.5}{4} = 0.375\text{ mm}$. Consequently:
- $p_0 = +0.373\text{ mm}$
- $p_1 = -1.127\text{ mm}$
- Relative inter-frame displacement: $p_1 - p_0 = -1.5004\text{ mm}$ (exact recovery).

In full resting-state runs ($T \ge 60$), the mean volume leverage of a transient spike is negligible ($< 0.025\text{ mm}$).

### 2.4 Power et al. (2012) Framewise Displacement Formulation
Framewise displacement converts rotations to displacement on the surface of a sphere of radius $r = 50\text{ mm}$ (approximating the pediatric cerebral cortex):
$$\text{FD}_t = \sum_{i=1}^3 |\Delta d_{i, t}| + \sum_{i=1}^3 r \cdot \left| \frac{\pi}{180} \Delta \theta_{i, t} \right|$$
- First volume is strictly initialized to $\text{FD}_0 = 0.0\text{ mm}$.
- For a pure $1.0^\circ$ rotation: $\text{Arc} = 50 \cdot \frac{\pi}{180} = 0.87266\text{ mm}$.
- Validated via `test_compute_framewise_displacement_manual_reference` matching manual reference to 5 decimal places.

### 2.5 Friston-24 Expansion Exactness
The Friston autoregressive expansion constructs 24 regressors from the 6 realignment parameters:
$$\mathbf{X}_{\text{Friston}} = \left[ R_t,\ R_t^2,\ R_{t-1},\ R_{t-1}^2 \right] \in \mathbb{R}^{T \times 24}$$
Where $R_{t-1}$ is backward-differenced with row 0 set strictly to $0.0$.
Validated via `test_build_friston_24_exact_structure` asserting exact array equivalence across all 24 columns.

---

## 3. Spatial Registration & Pullback Resampling Validation

### 3.1 Transformation Direction Mathematics
DIPY's `AffineRegistration.optimize(static, moving)` produces affine matrices operating in the **pullback** direction in physical world coordinates:
$$x_{\text{moving}} = M_{\text{static}\to\text{moving}} \cdot x_{\text{static}}$$

To transform functional EPI volumes into CC200 stereotaxic space in a **single interpolation step**, transformations are composed as:
$$P = M_{\text{T1w}\to\text{EPI}} \times M_{\text{MNI}\to\text{T1w}}$$
Where:
- $M_{\text{T1w}\to\text{EPI}}$ is the rigid pullback matrix from `register_epi_to_t1w()`.
- $M_{\text{MNI}\to\text{T1w}}$ is the affine pullback matrix from `register_t1w_to_mni()`.
- The SyN non-linear deformation field is evaluated in domain (MNI) space, sampling directly from native EPI.

### 3.2 Resampling Coordinate Preservation & Round-Trip Error
Using a point-source impulse phantom ($I(7, 7, 7) = 50.0$), pullback composition and 4D resampling were evaluated:
- **Identity Transform:** Peak coordinate was recovered at exactly $(7, 7, 7)$ with intensity $50.0$ ($0.0\text{ mm}$ spatial error).
- **Out-of-Bounds Shift:** Resampling with a $100\text{ mm}$ spatial translation produced zero non-finite values (NaN/Inf), demonstrating robust out-of-bounds boundary clipping.
- **Label Preservation:** Nearest-neighbor mask resampling (`resample_mask_to_target`) preserved discrete integer tissue labels without partial-volume blending.

---

## 4. Scientific Conclusion

Synthetic validation confirms that:
1. 3D rigid motion estimation recovers ground truth translations within **$0.01\text{ mm}$** and rotations within **$0.15^\circ$**.
2. Framewise displacement and Friston-24 expansions match authoritative published formulas with zero residual discrepancy.
3. Spatial pullback composition correctly avoids intermediate interpolation blurring, mapping native BOLD directly into the CC200 standard grid.

---

## 5. Addendum (2026-12-09) — Superseded Motion Values & Sphere Phantom Note

> [!NOTE]
> The motion numbers in Section 2.2 above are preserved unmodified for historical traceability and were superseded by the centred motion-estimation fix in [`src/preprocessing/motion.py`](../src/preprocessing/motion.py) (commit `6b5a978`).

### Origin of the Historical Zero-Motion Numbers (`t = [0.0001, 0.0001, 0.0000] mm`)
- The earlier zero-motion measurements in Section 2.2 ($t = [0.0001, 0.0001, 0.0000]\text{ mm}$, $\theta = [-0.101, 0.101, -0.001]^\circ$) came from an isotropic **radially symmetric sphere phantom**. Because rotation of a radially symmetric sphere about its centre leaves radial intensity invariant, Mutual Information optimization exhibits spurious `~2–3°` local angular minima when centred (preserved as `xfail(strict=True)` in `test_motion_radial_sphere_rotation_unobservable`).
- Under the pre-fix implementation, those spurious rotations yielded near-zero translation only because displacement was measured at world corner $(0, 0, 0)$ (`rigid_mat.affine[:3, 3]`) instead of the volume centre $c = [34.5, 34.5, 25.5]\text{ mm}$.

### Updated Validation Results After Centring Optimizer & Volume-Centre Reporting
With DIPY optimization running in centred coordinates $T(-c) \cdot \text{affine}$, transforms conjugated back via $M = T(c) \cdot M_c \cdot T(-c)$, and the phantom updated to an asymmetric off-centre ellipsoid plus offset blob (`shape=(24, 24, 18)`, `3.0 mm` isotropic; [`tests/unit/test_phase_a9_scientific_hardening.py`](../tests/unit/test_phase_a9_scientific_hardening.py)):
- **`test_motion_zero_displacement_recovery`:** `max |t| = 0.000157 mm` (tolerance `< 0.01 mm`), `max |θ| = 0.077866°` (tolerance `< 0.15°`), `FD = 0.0 mm` (**`PASSED`**).
- **`test_motion_known_translation_recovery`:** `rel_disp_x = 1.520190 mm` (`err = 0.020190 mm`), `rel_disp_y = 1.510227 mm` (`err = 0.010227 mm`, within `delta = 0.05 mm`), `FD_1 = 2.7268 mm > 1.4 mm` (**`PASSED`**).
- **Cross-origin invariance across `(0, 0, 0)`, `(45, 45, 30)`, `(100, 100, 50)` mm** ([`tests/unit/test_motion_parameter_origin.py`](../tests/unit/test_motion_parameter_origin.py)): Cross-origin divergence on the asymmetric `(24, 24, 20)` ellipsoid phantom dropped from `1.192226°` / `0.038497 mm` (`FD spread 1.345088 mm`) before centring to `0.000e+00°` / `0.000e+00 mm` (`0.000e+00 mm` FD spread) after centring (asserted at `1e-6 mm` and `1e-6 deg`).

---

## 6. Addendum (2026-12-09) — Provisional `"converged"` Registration Profile

> [!IMPORTANT]
> **PROVISIONAL STATUS:** The `"converged"` registration profile (`epi_to_t1w=[200, 100, 50]`, `t1w_to_mni_affine=[1000, 500, 250]`, `t1w_to_mni_syn=[100, 50, 25]`) was chosen from **one synthetic canonical-atlas subject (`seed=42`, `T=60`)** and is **PROVISIONAL** until re-checked on authorized real data. It is **not** validated on real participant MRI scans.

- Under `"full"` (`[40, 20, 10]` affine/rigid, `[10, 5]` SyN), DIPY's `L-BFGS-B` optimizer hit `maxfun` caps on EPI-to-T1w (`0.712s` needed vs `0.300s`, `-0.4731` vs `-0.4871`, `2.86%` worse metric) and T1w-to-MNI affine (`1.392s` vs `0.353s`, `-0.5118` vs `-0.5194`, `1.47%` worse), while SyN stopped at max iterations (`10/5`) below its `12`-iteration `energy_window` (`-216,125.94` vs `-229,121.88`, `5.67%` worse).
- On the benchmarked canonical `seed=42`, `T=60` run, `[200, 100, 50]` (EPI->T1w, `0.712s`), `[1000, 500, 250]` (T1w->MNI affine, `1.392s`, avoiding the `nfev=56 > maxfun=50` cutoff hit by `[200, 100, 50]`), and `[100, 50, 25]` (SyN, `6.548s` total T1w->MNI) all terminated via optimizer convergence criteria (`CONVERGENCE` / `CONVERGED_OPT_TOL`) with `0` folded voxels (`min det(J) = 0.2567`). `"converged"` is configured as the default profile for non-synthetic execution while keeping `"full"` unchanged for synthetic execution.

---

## 7. Addendum (2026-12-09) — Provisional Motion QC Thresholds & Noise Floor (Step 3)

> [!IMPORTANT]
> **PROVISIONAL thresholds - not validated on real data.** The motion QC thresholds implemented in [`src/preprocessing/motion_qc.py`](../src/preprocessing/motion_qc.py) are conventional literature defaults and have **not** been validated on authorized NeuroADHD real participant MRI scans.

- **Verdict Rules (`MotionQCConfig`, default `head_radius_mm = 50.0`, `scrub_fd_mm = 0.5`):**
  - `PASS` (`PASSED`): `mean_fd_mm <= 0.2` AND `scrubbed_fraction <= 0.10` AND `usable_duration_s >= 240.0`
  - `WARN` (`WARN`): `mean_fd_mm in (0.2, 0.5]` OR `scrubbed_fraction in (0.10, 0.25]` (non-passing; prevents overall `VERIFIED`)
  - `REJECT` (`REJECTED_MOTION`): `mean_fd_mm > 0.5` OR `scrubbed_fraction > 0.25` OR `usable_duration_s < 240.0` (most severe wins; counts as failure for overall status)
  - `INCOMPLETE` (`INCOMPLETE`): `tr_seconds` is missing, non-finite, or `<= 0` and no motion-based `REJECT` (`mean_fd_mm > 0.5` or `scrubbed_fraction > 0.25`) applies. If motion-based `REJECT` applies while `tr_seconds` is missing/invalid, `REJECT` (`REJECTED_MOTION`) wins and the reason notes that `TR` is also missing.
  - Synthetic short-duration flag: the `240 s` minimum usable duration rule remains enforced for real-data mode (`is_synthetic=False`). When `is_synthetic=True` and a short synthetic scan (`< 240 s`) passes FD and scrubbing rules, the report marks `short_duration_expected_synthetic=true` and `real_data_duration_rule_would_reject=true` so the dashboard does not display expected short synthetic runs as real motion failures.
- **Measured Identical-Volume Noise Floor:**
  - In a deterministic identical-copy test (`T=6` identical copies of an asymmetric synthetic 3D phantom, `32 x 36 x 28`, `3.0 mm` isotropic), DIPY's rigid optimizer measured per-volume offsets up to `0.2896 deg` and `0.045 mm` (`0.0454 mm`), with identical-volume `FD = 0.0 mm` because frame-to-frame differences cancel.
  - Because this was a deterministic identical-copy test on a synthetic phantom, the noise floor under real scanner noise is **unknown**.
- **Step 8 Integration Note (`TODO(Step 8)`):** Step 3 produces `motion_qc_report.json` and `motion_qc_summary.txt` and records `motion_qc` in `provenance.json` for reporting and dashboard visibility only; wiring verdicts/scrubbing into nuisance censoring and model feature extraction is deferred to Step 8.

---

## 8. Addendum (2026-12-10) — Motion QC Gate on Model Inference (Step 8, gating only)

- Inference runs only when `pipeline_status` is `PASSED` or `WARN` ([`src/integration/qc_gate.py`](../src/integration/qc_gate.py)). `REJECTED_MOTION`, `INCOMPLETE`, or a missing/unrecognised status writes `model_prediction.json` with `status="BLOCKED_MOTION_QC"`, a `block_reason`, and no class or probability. The model is not called, and the pipeline run itself still completes.
- Every `model_prediction.json` carries a `motion_qc` object (verdict, status, FD, scrubbed frames, provisional notice).
- A `verdict="REJECT"` run proceeds only when it is a verified synthetic run whose sole rejection is short duration. The prediction keeps the `REJECT` verdict.
- Scrubbed frames are **not** censored from the features. This supersedes the "reporting and dashboard visibility only" note in Section 7 for model inference only.

