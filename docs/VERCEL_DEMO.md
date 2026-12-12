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
