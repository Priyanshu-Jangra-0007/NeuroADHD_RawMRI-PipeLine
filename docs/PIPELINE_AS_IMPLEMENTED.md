# Pipeline As Implemented

Reference for what `scripts/run_poc_v2.py` actually runs (checked 2026-12-10). Where an older report disagrees on stage numbers or methods, this file applies. A test keeps the stage list in step with the code.

## Stages

| Stage | Step | Method |
|---:|---|---|
| 1 | BIDS input and sidecar validation | TR required from the JSON sidecar |
| 2 | Motion estimation on raw BOLD | DIPY rigid, 6 parameters; motion QC evaluated here |
| 3 | Slice-timing correction | From `SliceTiming` metadata; skipped when absent |
| 4 | Susceptibility distortion correction | Fieldmap-based when available |
| 5 | Apply motion (and distortion) transforms | Applied to slice-timing-corrected BOLD |
| 6 | Functional reference | Temporal mean of realigned volumes |
| 7 | Defacing and privacy audit | Pure-Python Quickshear; metadata sanitisation |
| 8 | Brain extraction | DIPY `median_otsu` with hole filling |
| 9 | Bias-field correction | Log-space polynomial fit, order 2, per-axis powers without cross terms. **Not N4.** |
| 10 | Tissue segmentation | 3-class Gaussian mixture on intensity (CSF, GM, WM). See note below |
| 11 | Mask threshold and erosion | Probability >= 0.96, 1-voxel erosion |
| 12 | EPI to T1w registration | DIPY rigid |
| 13 | T1w to MNI normalisation | DIPY SyN |
| 14 | Composed resampling to CC200 grid | Single-step pullback |
| 15 | Tissue masks to CC200 grid | Same SyN mapping |
| 16 | aCompCor | 5 components from eroded WM and CSF masks |
| 17 | Motion regressors | Friston-24 |
| 18 | Confound matrix | 31 columns: 24 motion, 5 aCompCor, linear and quadratic trends |
| 19 | Regression and band-pass | Simultaneous; Butterworth 0.01-0.10 Hz; no global signal regression |
| 20 | ROI time series | CC200, 200 parcels |
| 21 | Connectivity features | 19,900 Fisher-z values |
| 22 | QC overlays | 4 orthogonal views |
| 23 | Provenance and privacy audit | Schema-validated `provenance.json` |

Optional frozen-model inference runs after the features, behind the motion QC gate.

## Segmentation note

`segment_t1w_tissue` uses `method="gmm"` in the pipeline. Its Gaussian "spatial smoothing" has width 0.1 voxel, which leaves the probabilities unchanged, so the default segmentation has **no effective spatial prior or MRF**. An `hmrf` option exists but the pipeline does not use it. Changing this would change the extracted features, so it needs a scientific decision.

## Not established

Equivalence with the historical C-PAC outputs is not established. See [HISTORICAL_PREPROCESSING_AUDIT.md](HISTORICAL_PREPROCESSING_AUDIT.md).
