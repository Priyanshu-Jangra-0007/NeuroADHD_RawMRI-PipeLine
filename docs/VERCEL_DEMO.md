# Public Vercel demo (saved synthetic results)

The public website (Vercel) is static hosting, so it cannot run the Python pipeline. Instead it serves the
real output of **one synthetic pipeline run** that was saved as static files in `frontend/demo/`.

- `vercel.json` rewrites each `/api/...` GET request the dashboard makes to a saved JSON file or image.
- The saved health response has `"demo_mode": true`, so the page shows a "Demo: saved synthetic results"
  banner and switches off the Run button and all POST requests (running, uploads, DICOM conversion).
- Real-data authorization stays `NOT_AUTHORIZED`. No real subject data is involved. The classifier is not
  part of the demo (`model_dir_available` is false), so no model output is shown.
- The CSP header (`script-src 'self'; style-src 'self'`) is also set by `vercel.json`.
- Results are synthetic (computer-generated). Research only, not for clinical diagnosis.

## Refreshing the snapshot

1. Start `python scripts/serve_dashboard.py`, run a synthetic cohort and wait for `SUCCESS`.
2. `python scripts/make_demo_snapshot.py COHORT_ID frontend/demo`
3. Download the four `qc_*.png` artifacts for that subject into `frontend/demo/artifacts/`.
4. Replace the absolute project path in `frontend/demo/log.json` with an empty string.
5. `pytest tests/unit/test_vercel_demo_snapshot.py`

Snapshot recorded 2026-12-13 from main at 040a0b5 (23 stages, 60 volumes, seed 42, full registration profile).

## Why the demo shows "22/23 passed, 1 skipped"

The saved scan has no B0 field map, so Stage 4 (susceptibility distortion correction) is honestly skipped
(`SKIPPED_NO_ASSOCIATED_FIELDMAP`) instead of applying a generic warp. A skipped stage is not hidden and is
not counted as passed. To exercise Stage 4 on synthetic data, run the cohort runner with
`--synthetic-fieldmap direct_hz`: Stage 4 then reports `APPLIED_DIRECT_FIELDMAP` (counted as passed).
On the synthetic scan used here that variant makes the Stage 2 motion QC report a WARN (max FD about 1.2 mm),
so it is also not "23/23 clean"; that warning is a real pipeline result and is not suppressed.

## Why the demo cannot run the pipeline or the classifier

Vercel serves static files only. The pipeline needs Python (about 0.8 GB memory and several minutes) and the
frozen model files are private, so neither is available on the public site. Use a local dashboard for both.
