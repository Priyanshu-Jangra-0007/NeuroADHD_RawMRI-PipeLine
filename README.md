# NeuroADHD_RawMRI

**Automated Resting-State fMRI Preprocessing & CC200 Feature Extraction Pipeline for the NeuroADHD Research Framework**

---

## 1. Project Purpose & Scope

The **NeuroADHD** machine-learning classifier was trained on resting-state functional MRI (fMRI) functional connectivity features derived from the **Craddock 200 (CC200)** atlas. The current production model accepts pre-extracted regional time-series CSV tables (`roi_CC200.csv`), transforms them into 19,900 Fisher-$z$ Pearson correlation features, selects 100 features via an ANOVA $F$-statistic pipeline, and executes inference using a frozen Random Forest classifier.

**NeuroADHD_RawMRI** is an isolated, specialized project designed to build the missing upstream capability:
Ingesting raw 4D resting-state fMRI scans in BIDS format, executing standardized spatial and temporal preprocessing compatible with the historical training data, and generating valid `roi_CC200.csv` tables to feed into the frozen downstream model.

> [!CAUTION]
> **RESEARCH NOTICE — NOT A CLINICAL DIAGNOSTIC TOOL**
> 
> Attention-Deficit/Hyperactivity Disorder (ADHD) is a complex neurodevelopmental condition diagnosed exclusively by licensed clinicians through formal clinical evaluations, developmental histories, and behavioral assessments.
> 
> This software is an exploratory neuroscience research tool. It is **NOT** a medical diagnostic device, has not been cleared or approved by any regulatory authority (e.g. FDA or CE), and must **NEVER** be used for clinical decision-making, patient diagnosis, risk assessment, or medical triage.

---

## 2. Current Status: 23-STAGE PIPELINE COMPLETE & GOVERNANCE READY

> [!IMPORTANT]
> **STATUS: Steps 1–9 Completed and Merged on Main.**
>
> The complete 23-stage raw resting-state fMRI preprocessing pipeline, pure-Python Quickshear defacing (`DEC-DEF-03`), metadata-driven slice-timing correction (`DEC-STC-01`), B0 susceptibility distortion correction (`DEC-SDC-02`), institutional governance readiness package (Step 7), formal real-data authorization evidence validator (Step 8), and N=6 synthetic feasibility pilot protocol (Step 9) are fully implemented, verified, and merged on `main`.
>
> **Automated Test Suite Status:** see the latest CI run on `main` for current test counts and coverage.
>
> **Stages and methods:** [PIPELINE_AS_IMPLEMENTED.md](docs/PIPELINE_AS_IMPLEMENTED.md).
>
> **Research Safety Gate Posture:** Real-data human participant preprocessing remains fail-closed and strictly disabled (`real_data_authorized = false`, `NOT_AUTHORIZED`, all 23 register items `PENDING`) in `configs/research_authorization_register.json` until genuine institutional ethics committee (IEC) approval and executed DUA records are archived. Real MRI data operations will fail closed until genuine human institutional approvals exist.

---

## 3. Workflow Architecture

```
RAW RESTING-STATE fMRI SCAN (BIDS format: *_bold.nii.gz + *.json)
                           ↓
             RAW DATA & METADATA VALIDATION
                           ↓
      3D RIGID MOTION PARAMETER ESTIMATION (RAW BOLD)
  - Estimates 6-DOF rigid transforms & Power FD directly on raw uncorrected BOLD
                           ↓
        METADATA-DRIVEN SLICE-TIMING CORRECTION
  - BIDS RepetitionTime, SliceTiming, SliceEncodingDirection (i/j/k, +/-)
    or NIfTI header dim_info slice_dim (skips safely if axis unknown)
  - Odd-point-reflected SciPy C2 Cubic Spline (extrapolate=False) to TR/2 (StartTime provenance)
                           ↓
      B0 SUSCEPTIBILITY DISTORTION CORRECTION (DEC-SDC-02)
  - Strict BIDS association (B0FieldSource/B0FieldIdentifier > IntendedFor)
  - PE direction (i/i-/j/j-/k/k-), TotalReadoutTime validation, odd-slice TOPUP config
  - Honest FSL tool gating (SKIPPED_TOOL_UNAVAILABLE when topup/prelude/fugue absent)
  - Calibrated direct fieldmap (Hz / rad/s), Jacobian folding check (J > 0)
                           ↓
             STANDARDIZED fMRI PREPROCESSING
  - Motion Transform (+ Optional SDC) Application & Single-Step Composed Pullback (Motion + SDC + Coreg + SyN)
  - Non-linear MNI152 Standard Space Normalization (CC200 Target Grid)
  - Friston 24-parameter matrix
  - Linear & Quadratic Detrending
  - 5 aCompCor Confound Regressors (CSF/WM masks)
  - 0.01 - 0.10 Hz Temporal Bandpass Filtering
  - Global Signal Regression: OFF (global0)
                           ↓
             CC200 ATLAS PARCELLATION
  - Mean BOLD extraction across 200 Craddock ROIs
                           ↓
                     roi_CC200.csv
  - Exactly 200 ROI rows, header: node/volume,0,1,2,...,T-1
                           ↓
        19,900 PAIRWISE PEARSON CORRELATIONS (Fisher z)
                           ↓
        EXISTING FROZEN PREPROCESSING PIPELINE
  - Median Imputation -> Variance Filter -> Scaler -> SelectKBest 100
                           ↓
          EXISTING TRAINED RANDOM FOREST
                           ↓
     EXPLORATORY ADHD-PATTERN RESEARCH PREDICTION
```

---

## 4. Setup & Prerequisites

### 4.1 System Environment (Verified on Host)
- **OS**: macOS Darwin (Apple Silicon ARM64 / M2)
- **Memory**: 8 GB Physical RAM (Peak memory limit per scan: 2.5 GB)
- **Disk Space**: 274 GiB available SSD storage
- **Python**: Python 3.11 (used by CI and the Docker image; the locked dependencies were tested on 3.11)

### 4.2 Installation

```bash
# Create and activate an isolated virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install pinned dependencies
pip install -r requirements-lock.txt
```

### 4.3 External MRI Storage Configuration

All real MRI data, staged uploads, converted BIDS datasets, downloadable ZIPs, and conversion logs are strictly saved outside the project code tree (default: `~/NeuroADHD_Data` when `NEUROADHD_DATA_ROOT` is unset):

```bash
export NEUROADHD_DATA_ROOT=~/NeuroADHD_Data
```

The external directory structure consists of:
- `dicom_input/`: Staged DICOM studies and uploads.
- `staged_sessions/`: Intake staging sessions.
- `neuroadhd_bids/`: Converted BIDS datasets (`sub-<id>/ses-<id>/...`).
- `validated_sessions/`: Downloadable validated BIDS session ZIPs.
- `conversion_logs/`: Anonymized conversion audit logs.

### 4.4 Local Dashboard and Automated DICOM Intake

Start the local dashboard:

```bash
export NEUROADHD_DATA_ROOT=~/NeuroADHD_Data
python scripts/serve_dashboard.py
```

Open http://127.0.0.1:8765. The dashboard supports:
1. Automated DICOM inspection (inspect-only via `dcm2niix -n -1` / `-n -2`: detects series, dimensions, TR, and modality without writing NIfTI images; remains allowed).
2. De-identification (strips patient names, IDs, DOB, etc.).
3. Explicit series selection (T1w and single/multi-run BOLD).
4. Research-authorization-gated `dcm2niix` conversion to BIDS format (`.nii.gz` and `.json`): requires an unexpired, HMAC-SHA256 signed `APPROVED` register record matching the exact `dataset_id` and permitting `"dicom_conversion"` (fails closed otherwise; `sub-01` is currently `PENDING`).
5. BIDS session validation and downloadable validated session ZIPs.

See [UPLOAD_AND_INTAKE.md](docs/UPLOAD_AND_INTAKE.md) for detailed workflow instructions, BIDS layout, validation rules, and safety boundaries.

---

## 5. Input and Output Specifications

### 5.1 Intended Inputs
- BIDS-formatted directory containing:
  - 4D functional BOLD scan (`*_task-rest_bold.nii.gz`) with $T \ge 50$ timepoints.
  - JSON sidecar (`*_task-rest_bold.json`) containing `RepetitionTime` ($0.5 \le T_R \le 5.0\text{ s}$).
  - Required anatomical scan (`*_T1w.nii.gz`) for anatomical processing and registration.

### 5.2 Intended Outputs
- Cleaned ROI timeseries: `roi_CC200.csv` (200 rows $\times$ $T$ columns).
- Motion & confound metrics: `framewise_displacement.tsv`, `motion_parameters.tsv`, `confounds.tsv`, `motion_qc_report.json`.
- Processing audit reports: `output_manifest.json`, `run_manifest.json` and `provenance.json` with SHA-256 checksums and parameter records.

---

## 6. Pipeline Execution & Automated Tests

### 6.1 Production Pipeline Entry Points
The production synthetic pipeline entry points are:

```bash
# Corrected PoC V2 single-scan synthetic execution
python scripts/run_poc_v2.py --output-dir outputs/synthetic_run --t-vol 60 --seed 42

# Synthetic cohort runner (batch execution)
python scripts/run_synthetic_cohort.py --output-dir outputs/dashboard_cohorts/test_cohort --n-subjects 2 --t-vol 60 --seed 42
```

> [!WARNING]
> **REJECTED V1 PROTOTYPE:**
> `scripts/run_single_scan_poc.py` is the **REJECTED V1 prototype** (see [REJECTED_POC_FORENSIC_AUDIT.md](docs/REJECTED_POC_FORENSIC_AUDIT.md)). It suffered from multi-stage interpolation blurring, incorrect affine composition order, and unverified tissue masks. Do **NOT** use it as an entry point.

### 6.2 Automated Test Suite
Run the automated test suite with the HMAC integrity key:

```bash
NEUROADHD_HMAC_KEY="local_test_key" pytest tests -q
```

**Test Suite Metrics (Re-measured December 2026 on Python 3.11, Steps 1–9 Complete):**
- **Collected:** 690 tests
- **Passed:** 676 passed
- **Skipped:** 13 skipped (5 need Docker, 6 drift tests need `NEUROADHD_MODEL_REPO`, 2 need `NEUROADHD_MODEL_DIR`)
- **Expected failures (xfail):** 1
- **Failed:** 0 failed
- **Statement Coverage:** 84% across `src/` (`pytest --cov=src`, including `77%` on [`src/validation/authorization_evidence.py`](src/validation/authorization_evidence.py), `84%` on [`src/validation/authorization_gate.py`](src/validation/authorization_gate.py), and `86%` on [`src/preprocessing/defacing.py`](src/preprocessing/defacing.py))

### 6.3 Using the Frozen NEUROADHD Model (mounted, never bundled)

The classifier lives in a separate repository, [NEUROADHD](https://github.com/Priyanshu-Jangra-0007/NEUROADHD). This pipeline never contains or retrains it. Mount the folder `NeuroADHD_ModelBenchmark/results/final_locked` of that repo and point `NEUROADHD_MODEL_DIR` at it:

```bash
export NEUROADHD_MODEL_DIR=/path/to/NEUROADHD/NeuroADHD_ModelBenchmark/results/final_locked
python scripts/run_poc_v2.py ... --require-model-inference        # or pass --model-dir
./scripts/docker_run_synthetic.sh outputs/docker_out --require-model-inference   # mounts it read-only
```

On every load the pipeline refuses to continue unless both files match the pinned SHA-256 hashes in `src/integration/model_verifier.py`, are not symlinks, and have the expected structure (4 steps, 100 selected features, 50-tree classifier). Inference is also blocked, and no score is written, when:
- motion QC does not allow it (`BLOCKED_MOTION_QC`), or
- the scan is degenerate, i.e. all ROIs are almost perfectly correlated (`BLOCKED_DEGENERATE_SCAN`). The thresholds match the model repo; the frozen model scores such scans as strongly ADHD (0.81), which would be meaningless.

`docker_run_synthetic.sh` runs the container as your own user (not root), so any output folder you can write to works and the results are owned by you. When run as root it keeps the image's unprivileged user, and the output folder must be writable by it.

`tests/integration/test_model_repo_drift.py` fails if the Fisher-z feature code, feature order, guard thresholds or scores ever diverge from the model repo. Run it locally with `NEUROADHD_MODEL_REPO=/path/to/NEUROADHD` (add `NEUROADHD_MODEL_DIR` for the score comparison). CI checks out the model repo at a pinned commit and runs it on every push; bump that commit in `.github/workflows/ci.yml` only after reviewing the model repo change.

**Running the model-dependent tests:**
- **2 skipped model tests** (`test_container_require_model_inference_fails_closed_without_mount`, etc.) require setting `NEUROADHD_MODEL_DIR` pointing to the trusted frozen model directory (e.g. `NeuroADHD_ModelBenchmark/results/final_locked`).
- **5 skipped Docker tests** require a running Docker daemon and container environment (`docker_run_synthetic.sh`).

---

## 7. Known Scientific Limitation

> [!WARNING]
> **UNPROVEN FEATURE COMPATIBILITY ON REAL PARTICIPANT DATA**
>
> The V2 preprocessing pipeline has been verified against synthetic phantoms and unit tests, but has **never been compared against historical C-PAC CC200 features on a real participant scan** (provenance records `historical_concordance_status: NOT_ASSESSED`). Because real participant execution remains locked under the research authorization gate, feature compatibility between the newly engineered pipeline outputs (`roi_CC200.csv` and resulting Fisher-$z$ connectivity matrices) and the historical training data used to fit the downstream frozen model remains empirically unproven. Investigators must not assume that the frozen model will produce identical probability scores without a formal, authorized concordance audit on real data. See [PHASE_A_9_KNOWN_LIMITATIONS.md](docs/PHASE_A_9_KNOWN_LIMITATIONS.md).

---

## 8. Project Documentation Sitemap

Detailed documentation is available in the `docs/` folder:
- **Step 7–8 Institutional Governance, IEC Readiness & Formal Authorization Validation ([`docs/governance/`](docs/governance/))** *(unsubmitted drafts; real data remains `NOT_AUTHORIZED`)*:
  - [`NEUROADHD_RESEARCH_PROTOCOL_DRAFT.md`](docs/governance/NEUROADHD_RESEARCH_PROTOCOL_DRAFT.md), [`DATASET_PROVENANCE_AND_PERMISSIONS.md`](docs/governance/DATASET_PROVENANCE_AND_PERMISSIONS.md), [`ETHICS_AND_REGULATORY_APPLICABILITY.md`](docs/governance/ETHICS_AND_REGULATORY_APPLICABILITY.md) (ICMR 2017, ICMR Single Ethics Review 2026, DHR NECRBHR/HMSC, DPDP Act 2023 & DPDP Rules 2025 `G.S.R. 846(E)`), [`IEC_SUBMISSION_CHECKLIST.md`](docs/governance/IEC_SUBMISSION_CHECKLIST.md), conditional [`PARTICIPANT_INFORMATION_SHEET_DRAFT.md`](docs/governance/PARTICIPANT_INFORMATION_SHEET_DRAFT.md) & [`INFORMED_CONSENT_FORM_DRAFT.md`](docs/governance/INFORMED_CONSENT_FORM_DRAFT.md), [`DATA_MANAGEMENT_AND_PRIVACY_PLAN.md`](docs/governance/DATA_MANAGEMENT_AND_PRIVACY_PLAN.md), [`ETHICS_RISK_REGISTER.md`](docs/governance/ETHICS_RISK_REGISTER.md), [`ROLES_AND_RESPONSIBILITIES.md`](docs/governance/ROLES_AND_RESPONSIBILITIES.md), [`APPROVAL_TRACKER.csv`](docs/governance/APPROVAL_TRACKER.csv), [`GOVERNANCE_READINESS_GATE.md`](docs/governance/GOVERNANCE_READINESS_GATE.md), [`REAL_DATA_AUTHORIZATION_EVIDENCE_MATRIX.md`](docs/governance/REAL_DATA_AUTHORIZATION_EVIDENCE_MATRIX.md), [`N6_PILOT_AUTHORIZATION_MATRIX.md`](docs/governance/N6_PILOT_AUTHORIZATION_MATRIX.md), and [`STEP8_AUTHORIZATION_VALIDATION_REPORT.md`](docs/governance/STEP8_AUTHORIZATION_VALIDATION_REPORT.md).
- [STEP6_MRI_DEFACING_AND_ANONYMIZATION.md](docs/STEP6_MRI_DEFACING_AND_ANONYMIZATION.md): Stage 7/23 anatomical defacing (pure-Python Quickshear and `pydeface`, `SKIPPED_TOOL_UNAVAILABLE` when absent, never substitutes skull stripping), quantitative QC & mandatory manual visual review warning, denylist BIDS metadata sanitization (scientific fields & `participant_id` preserved, DICOM PHI separate), non-misleading privacy export gate (`PRIVACY_READY_FOR_REVIEW` / `SKIPPED_TOOL_UNAVAILABLE`, never `ANONYMIZED`), and explicit 5-way distinction (`DEC-DEF-03`).
- [STEP5_SUSCEPTIBILITY_DISTORTION_CORRECTION.md](docs/STEP5_SUSCEPTIBILITY_DISTORTION_CORRECTION.md): Architecture, BIDS discovery (`B0FieldSource`/`B0FieldIdentifier` > `IntendedFor`), PE/readout validation, odd-slice TOPUP config, honest fallback status matrix (`SKIPPED_TOOL_UNAVAILABLE` / `SKIPPED_UNSUPPORTED_METHOD`), Jacobian folding QC, single-step composed SDC TRE (`0.051 mm` max / `+11.48` sharpness gain), `64×64×37×240` 22-stage E2E results, and Step 3/4 regressions (`DEC-SDC-02`).
- [STEP4_SLICE_TIMING_CORRECTION.md](docs/STEP4_SLICE_TIMING_CORRECTION.md): Architecture audit, 21-stage ordering (raw-BOLD motion estimation prior to STC + single-step composed resampling), header `slice_dim` axis resolution, 5-region boundary stability & window reporting, CC200 time-axis audit, composed transform landmark validation, and 37-slice × 240-vol E2E results (`DEC-STC-01`).
- [UPLOAD_AND_INTAKE.md](docs/UPLOAD_AND_INTAKE.md): Supported scan uploads, BIDS session structure, report extraction, validation checks, and remaining authorization gates.
- [PROJECT_OVERVIEW.md](docs/PROJECT_OVERVIEW.md): Executive summary, scope, and non-clinical disclaimer.
- [EXISTING_PROJECT_ARCHITECTURE.md](docs/EXISTING_PROJECT_ARCHITECTURE.md): Audit of existing code, models, and endpoints.
- [HISTORICAL_PREPROCESSING_AUDIT.md](docs/HISTORICAL_PREPROCESSING_AUDIT.md): Catalog of historical C-PAC parameters and evidence.
- [DATA_INPUT_SPECIFICATION.md](docs/DATA_INPUT_SPECIFICATION.md): Strict BIDS requirements and metadata rules.
- [RAW_FMRI_PIPELINE_DESIGN.md](docs/RAW_FMRI_PIPELINE_DESIGN.md): Step-by-step pipeline design and toolchain analysis.
- [FEATURE_COMPATIBILITY_PLAN.md](docs/FEATURE_COMPATIBILITY_PLAN.md): Mathematical formulations and frozen pipeline interface.
- [VALIDATION_AND_TEST_PLAN.md](docs/VALIDATION_AND_TEST_PLAN.md): Comprehensive test matrix and error conditions.
- [REJECTED_POC_FORENSIC_AUDIT.md](docs/REJECTED_POC_FORENSIC_AUDIT.md): Forensic audit of the rejected PoC v1 prototype.
- [CORRECTED_POC_V2_DESIGN.md](docs/CORRECTED_POC_V2_DESIGN.md): Architectural design specification for Corrected PoC V2.
- [POC_V2_IMPLEMENTATION_REPORT.md](docs/POC_V2_IMPLEMENTATION_REPORT.md): Implementation details, synthetic tests, and memory benchmarks.
- [HARDWARE_AND_RESOURCE_ESTIMATES.md](docs/HARDWARE_AND_RESOURCE_ESTIMATES.md): RAM budgeting and disk pruning policy.
- [RISKS_AND_OPEN_QUESTIONS.md](docs/RISKS_AND_OPEN_QUESTIONS.md): Technical blockers, open items, and risks.
- [MERGE_AND_ROLLBACK_PLAN.md](docs/MERGE_AND_ROLLBACK_PLAN.md): Phase 5 integration and rollback strategy.

---

## 9. Changelog

- **2026-11-15 (Steps 1–9 Milestones Complete & PR #22 Merged on Main)**:
  - Merged PR #22 into `main`, integrating the Step 7 institutional governance and ethics readiness dossier, Step 8 formal real-data authorization evidence validator, and Step 9 N=6 synthetic feasibility pilot protocol and dry-run execution.
  - Finalized all 9 core development milestones for the NeuroADHD raw resting-state fMRI preprocessing and feature extraction platform.
  - Re-verified complete 23-stage pipeline end-to-end execution, pure-Python Quickshear defacing (`DEC-DEF-03`), metadata-driven slice-timing correction (`DEC-STC-01`), and B0 susceptibility distortion correction (`DEC-SDC-02`) with 516 passing tests (0 failed, 7 skipped; 83% statement coverage across `src/`).
  - Preserved strict fail-closed research authorization gates (`real_data_authorized = false`, `NOT_AUTHORIZED`, 23/23 register items `PENDING`). Real-participant MRI processing remains locked pending authentic institutional approvals.

- **2026-11-12 (Step 8 Formal Real-Data Authorization Readiness)**:
  - Implemented [`src/validation/authorization_evidence.py`](src/validation/authorization_evidence.py) (`AuthorizationEvidenceValidator`) composing [`ResearchAuthorizationGate`](src/validation/authorization_gate.py) without duplicating or weakening HMAC-SHA256 verification: checks 14 documentary evidence criteria, enforces explicit two-phase activation (`READY_FOR_AUTHORIZATION_REVIEW` never unlocks execution), blocks draft/self-created/request-email artifacts, separates retrospective secondary vs. prospective $N=6$ IEC scope, enforces per-participant/session/operation scoping, and prevents MRI data callbacks prior to full authorization.
  - Added [`docs/governance/REAL_DATA_AUTHORIZATION_EVIDENCE_MATRIX.md`](docs/governance/REAL_DATA_AUTHORIZATION_EVIDENCE_MATRIX.md), [`docs/governance/N6_PILOT_AUTHORIZATION_MATRIX.md`](docs/governance/N6_PILOT_AUTHORIZATION_MATRIX.md), and [`docs/governance/STEP8_AUTHORIZATION_VALIDATION_REPORT.md`](docs/governance/STEP8_AUTHORIZATION_VALIDATION_REPORT.md); corrected DPDP Rules 2025 Gazette notification number (`G.S.R. 846(E)`, Nov 13/14, 2025 staggered tranches) in [`docs/governance/ETHICS_AND_REGULATORY_APPLICABILITY.md`](docs/governance/ETHICS_AND_REGULATORY_APPLICABILITY.md) and cross-linked Step 8 in [`docs/governance/GOVERNANCE_READINESS_GATE.md`](docs/governance/GOVERNANCE_READINESS_GATE.md).
  - Extended [`scripts/serve_dashboard.py`](scripts/serve_dashboard.py) (`GET /api/authorization/readiness` and additive `evidence_readiness` in `GET /api/authorization`), [`frontend/index.html`](frontend/index.html), and [`frontend/app.js`](frontend/app.js) with read-only Step 8 documentary readiness status without exposing HMAC keys, raw signatures, or PII; verified with [`tests/unit/test_step8_authorization_evidence.py`](tests/unit/test_step8_authorization_evidence.py) (`55` targeted authorization tests passed; full suite **`494 passed, 7 skipped`**, `82%` `src/` coverage) while keeping `configs/research_authorization_register.json` untouched (`STRICTLY_SYNTHETIC_ONLY`, `NOT_AUTHORIZED`).

- **2026-11-12 (Step 7 Institutional Governance & Ethics Approval Readiness Package)**:
  - Prepared the institutional governance and IEC submission readiness suite in [`docs/governance/`](docs/governance/) (`11` draft templates and approval tracker artifacts cleanly separated from `configs/research_authorization_register.json`), preserving `STRICTLY_SYNTHETIC_ONLY` (`real_data_authorized = false`, `NOT_AUTHORIZED`, all `23` runtime register items `PENDING`, and `sub-01 = PENDING`).

- **2026-11-12 (Step 6 Anatomical MRI Defacing & Metadata De-Identification `DEC-DEF-03`)**:
  - Implemented [`src/preprocessing/defacing.py`](src/preprocessing/defacing.py) providing pure-Python Quickshear defacing (`compute_quickshear_face_mask`, `apply_quickshear_defacing`) and tool discovery (`pydeface`), structural 3D MRI validation, original-file SHA-256 immutability verification, zero brain tissue loss guarantee (`brain_max_diff == 0.0`), idempotency (`idempotent = True`), fail-closed quarantine reporting (`defacing_quarantine_report.json`), metadata sanitization across BIDS JSON/TSV/NIfTI headers, and privacy export gating.
  - Integrated Stage 7 (`Anatomical MRI Defacing, Metadata De-Identification & Privacy Audit`) before Stage 8–13 anatomical processing in the **23-stage** [`scripts/run_poc_v2.py`](scripts/run_poc_v2.py) pipeline (`--strict-defacing`, `--require-export-ready`), added [`configs/provenance_schema.json`](configs/provenance_schema.json) `defacing` + `pipeline_stages_total: 23` validation, and updated live dashboard telemetry.
- **2026-11-11 (Step 5 Susceptibility Distortion Correction `DEC-SDC-02`)**:
  - Implemented [`src/preprocessing/susceptibility_distortion.py`](src/preprocessing/susceptibility_distortion.py) supporting strict BIDS fieldmap association (`B0FieldSource`/`B0FieldIdentifier` priority over `IntendedFor`), voxel-axis PE validation (`i, i-, j, j-, k, k-`), strict `TotalReadoutTime` validation (`EffectiveEchoSpacing * (ReconMatrixPE - 1)` when `TotalReadoutTime` absent; never `TR`), calibrated direct fieldmaps (`Hz`, `rad/s`), Jacobian invertibility QC ($J > 0$), odd-slice-safe TOPUP configuration (`odd_dimension_safe_subsamp1`, `subsamp=[1,1,1,1]`), and honest `SKIPPED_TOOL_UNAVAILABLE` / `SKIPPED_UNSUPPORTED_METHOD` fallbacks when FSL `topup`/`prelude`/`fugue` are absent.
  - Integrated Stage 4 SDC and Stage 13 single-step composed pullback resampling (`compose_sdc_transform`, `apply_composed_sdc_volume`, `resample_4d_bold(..., sdc_displacement=...)`, and `apply_motion_transforms(..., sdc_displacement=...)`) into the **22-stage** [`scripts/run_poc_v2.py`](scripts/run_poc_v2.py) pipeline, preserving bit-identical Stage 2 raw-BOLD motion estimation prior to Stage 3 STC and Stage 4 SDC.
  - Updated [`scripts/serve_dashboard.py`](scripts/serve_dashboard.py), [`src/dashboard/service.py`](src/dashboard/service.py), [`frontend/index.html`](frontend/index.html), [`frontend/app.js`](frontend/app.js), and [`frontend/styles.css`](frontend/styles.css) for 22-stage status & per-subject SDC QC telemetry.
  - Added [`tests/unit/test_susceptibility_distortion.py`](tests/unit/test_susceptibility_distortion.py) (`53/53 passed`), external synthetic validation benchmark [`scripts/validate_step5_sdc.py`](scripts/validate_step5_sdc.py) (`64×64×37×240` E2E: `r = +0.9821` / `-0.9808`, `max TRE = 0.0508 mm`, `+11.48` sharpness gain, Peak RSS `1.12 GB`), and [`docs/STEP5_SUSCEPTIBILITY_DISTORTION_CORRECTION.md`](docs/STEP5_SUSCEPTIBILITY_DISTORTION_CORRECTION.md); verified full suite (`465` collected: `458 passed`, `7 skipped`, `82%` `src/` coverage) plus Step 3 and Step 4.2 22-stage regressions.

- **2026-11-11 (Step 4.2 Final Scientific Audit `DEC-STC-01`)**:
  - Audited and resolved the `200 × 241` vs `(200, 240)` CC200 timepoint report: confirmed `roi_CC200.csv` intentionally prepends column 0 (`"node/volume"` = `1..200`), while [`extract_cc200_timeseries`](src/parcellation/extractor.py), [`compute_connectivity_vector`](src/features/connectivity.py), and [`DashboardDataService.get_timeseries`](src/dashboard/service.py) consume exact 240 aligned timepoints cleanly. Disambiguated `roi_timeseries_shape` vs `roi_csv_shape` in `gate5_roi_coverage` and added opt-in configured volume censoring (`resolve_censor_volumes`, `censor_volumes`) applied post Stage 17 continuous-TR temporal cleaning.
  - Extended temporal boundary-risk provenance with `BoundaryRiskWindowSamplesPerSide = 5`, `BoundaryRiskWindowVolumes` (`[0..4, T-5..T-1]`), 5-region `BoundaryRegions` (`first_volume`, `first_five_volumes`, `interior_volumes`, `last_five_volumes`, `final_volume`), `BoundaryPaddingStrategy = "odd_point_reflection_4tr"`, `BoundaryExtrapolationDisabled = true`, `AutomaticBoundaryVolumeRemovalApplied = false`, and positive/negative shift regression coverage preserving all `T` volumes and `+reference_time` `StartTime`.
  - Independently validated composed spatial transforms ([`compose_transformations`](src/preprocessing/registration.py), [`compose_volume_transform`](src/preprocessing/registration.py), [`resample_4d_bold`](src/preprocessing/registration.py)) across 5 asymmetric 3D landmarks (`mean 0.103 mm`, `max 0.198 mm` / `0.079 vox` forward, swapped-order errors `2.67–2.89 mm`, singular-matrix fail-closed guards); updated [`docs/STEP4_SLICE_TIMING_CORRECTION.md`](docs/STEP4_SLICE_TIMING_CORRECTION.md) and verified `412` tests (`405 passed`, `7 skipped`, `82%` `src/` coverage) plus `37×240` E2E (`r = +0.9791` / `-0.9800`).

- **2026-11-11 (Step 4.1 Slice-Timing Workflow, Header Axis & Boundary Corrections `DEC-STC-01`)**:
  - Decoupled motion estimation from resampling (`estimate_motion_parameters`, `apply_motion_transforms`, `compose_volume_transform`) and updated [`scripts/run_poc_v2.py`](scripts/run_poc_v2.py) and the dashboard/UI to **21 stages**: Stage 2 estimates motion strictly on raw uncorrected BOLD prior to Stage 3 STC, and Stage 12 composes motion + coregistration + MNI affine + SyN in a single spatial pullback.
  - Replaced universal `'k'` defaulting with NIfTI header `dim_info` `slice_dim` (`0/1/2` -> `i/j/k`, conflict fail-closed) and `SKIPPED_UNKNOWN_SLICE_AXIS` when both `SliceEncodingDirection` and `slice_dim` are absent.
  - Replaced unpadded `extrapolate=True` boundary extrapolation with 4-TR odd point-reflection (`extrapolate=False`) plus 5-region (`first`, `first5`, `interior`, `last5`, `final`) validation and `BoundaryEdgeVolumesAtRisk=[0, T-1]` provenance.
  - Added realistic `64x64x37x240` source-acquisition to canonical `(63, 75, 61)` MNI/CC200 E2E validation alongside canonical Step 3 validation; verified full suite at 405 collected tests (398 passed, 7 skipped; 82% statement coverage across `src/`).

- **2026-11-11 (Step 4 Metadata-Driven Slice-Timing Correction `DEC-STC-01`)**:
  - Implemented [`src/preprocessing/slice_timing.py`](src/preprocessing/slice_timing.py) supporting BIDS `RepetitionTime`, `SliceTiming`, and `SliceEncodingDirection` (`i, i-, j, j-, k, k-`), multiband sequences, simultaneous skip, non-periodic SciPy C² cubic spline interpolation, `+TR/2` temporal-origin provenance, double-STC prevention, and immutable BIDS derivative output.
  - Initially integrated Stage 2 slice-timing correction prior to motion realignment in [`scripts/run_poc_v2.py`](scripts/run_poc_v2.py) (subsequently refined to Stage 2 raw motion estimation -> Stage 3 STC in the 21-stage Step 4.1 order).
  - Added external synthetic ground-truth benchmark [`scripts/validate_step4_slice_timing.py`](scripts/validate_step4_slice_timing.py), dashboard UI/API telemetry, unit/negative test suite [`tests/unit/test_slice_timing.py`](tests/unit/test_slice_timing.py), and [`docs/STEP4_SLICE_TIMING_CORRECTION.md`](docs/STEP4_SLICE_TIMING_CORRECTION.md).

- **2026-11-10 (Pipeline Clean-up & Documentation Audit)**:
  - Added automated stale `RUNNING` cohort detection and atomic recovery to `TERMINATED` state in `scripts/serve_dashboard.py`.
  - Added UI indicator in `frontend/index.html` clarifying execution duration for canonical CC200 atlas mode on CPU.
  - Added synthetic phantom data disclaimer to model output panel in `frontend/app.js`.
  - Added formal documentation of unproven feature concordance on real participant data.
  - Expanded test suite to 343 collected tests (336 passed, 7 skipped; 80% statement coverage across `src/`).

- **2026-11-03 (Local MRI Intake UI & Validation)**:
  - Added the complete BIDS-style MRI session ZIP as the primary dashboard upload.
  - Added individual NIfTI, JSON and DICOM file staging.
  - Added safe ZIP extraction, NIfTI dimensionality checks, BOLD time-point checks and RepetitionTime validation.
  - Added a separate PDF/JPEG/PNG report extraction path with optional local PDF/OCR engines.
  - Kept real-participant preprocessing and model inference disabled behind the existing research authorization gate.

- **2026-11-01 (Phase 2 Corrected PoC V2 Implementation & Synthetic Validation)**:
  - Implemented spatial coregistration and MNI SyN normalization in `src/preprocessing/registration.py`.
  - Implemented single-step pullback resampling to eliminate multi-stage interpolation blurring.
  - Implemented anatomical brain extraction, 3D polynomial bias-field correction, and tissue segmentation (CSF/GM/WM) in `src/preprocessing/segmentation.py`.
  - Enforced strict historical 0.96 tissue probability thresholding and 1-voxel 3D morphological erosion.
  - Updated nuisance model in `src/preprocessing/nuisance.py` with 5 aCompCor components extracted strictly from eroded anatomical tissue masks (31 confound columns total, GSR OFF, mean tissue signals OFF).
  - Implemented orthogonal slice contour inspection figure generator in `src/preprocessing/qc.py`.
  - Created comprehensive test suite (initially 34 tests, now expanded to 343 collected tests: 336 passed, 7 skipped with 80% statement coverage as of November 2026).
  - Benchmarked peak RAM at 0.29 GB (well below the 2.50 GB ceiling).
  - Single-subject raw scan execution paused awaiting code review.
- **2026-10-21 (Phase 1 Baseline Audit & Architecture)**:
  - Established isolated `NeuroADHD_RawMRI` project workspace.
  - Completed read-only audit of `NeuroADHD`, `NeuroADHD_ModelBenchmark`, `NeuroADHD_ModelDashboard`, and `ADHD200_Official`.
  - Cataloged historical C-PAC preprocessing parameters with strict status classifications (`VERIFIED`, `PROVISIONAL`, `NOT VERIFIED`).
  - Generated full architectural documentation suite and configuration schemas.
  - Completed hardware audit and established single-scan memory constraints for 8 GB RAM.

---

## License

Copyright © 2026 Priyanshu Jangra. All rights reserved.
No permission is granted to use, copy, modify or distribute this code
without written permission from the author.
