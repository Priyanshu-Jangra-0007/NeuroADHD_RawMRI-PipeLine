# Project review (advisory)

**Date:** 2026-12-11. Written by Claude, an AI assistant, at the project owner's request to review
the project as a supervisor would. It is **not** an institutional supervisor's review and grants no
approval or authorization.

## Verdict

The engineering is in good shape for synthetic data. The claim that the system can identify ADHD
is **not supported**. The strongest story is two honest pieces together: a safety-gated
preprocessing pipeline, and a pre-registered study showing that the locked model did not generalise.

## Evidence from the research repository

From the [NEUROADHD README](https://github.com/Priyanshu-Jangra-0007/NEUROADHD/blob/main/README.md) and
[Study 2 report](https://github.com/Priyanshu-Jangra-0007/NEUROADHD/blob/main/docs/study2/STUDY2_REPORT.md). This review read the reports and did not
rerun the analyses.

- **Locked test:** 12 of 20 correct (95% interval 39% to 78%), ROC AUC 0.56. The README states
  this test set was scored 10 times in total and that tuning did not use it.
- **Exploratory leave-one-institution-out (118 subjects):** ROC AUC about 0.62, not significantly
  better than age and sex alone.
- **Pre-registered follow-up (Athena data):** ROC AUC 0.52 in the primary analysis; success
  criteria not met; the sealed NYU result was inconclusive. Motion-only and age/sex baselines
  scored as high or higher.

## What holds up

- Site confounding was checked and reported, and the follow-up was registered before the new data
  was inspected.
- The full pipeline runs on synthetic data, with the approved template and the frozen model.
- Real-data processing is blocked by an authorization register and a disabled executor.
- Connectivity features computed from a historical ROI file matched the historical feature table
  ([forensic audit](REJECTED_POC_FORENSIC_AUDIT.md)).

## Main problems, most serious first

1. **Model performance.** 12 of 20 correct, ROC AUC 0.56
   ([source](EXISTING_PROJECT_ARCHITECTURE.md)). A guesser would do at least as well about one time
   in four.
2. **Wrong figures.** Committee documents quoted 67.4% +/- 4.2% (10-fold) and 62.1% +/- 5.8%
   (leave-one-site-out) accuracy. A search of both repositories found no such results. The closest
   values are a ROC AUC of 0.6745 from a model that used **only the site name**, and a
   leave-one-institution-out ROC AUC of 0.6221. They may have been copied and mislabelled. The
   figures are withdrawn.
3. **New data may not match training data.** The only recorded raw-to-historical comparison gave
   r = 0.25 against a target of 0.85; its audit traced this to omitted registration. The current
   pipeline has not been compared, and the original C-PAC settings were not recovered.
4. **Public per-subject data.** The research repository's README says it includes per-subject
   phenotype tables and predictions keyed by public ADHD-200 IDs, and that redistribution terms
   were not verified.
5. **Synthetic tests are limited.** They show that the code runs, not that results are correct on
   real brains.
6. **Template licence** is unconfirmed; see [TEMPLATE_RESOURCES.md](TEMPLATE_RESOURCES.md).

## Recommended decisions

| Topic | Recommendation |
|---|---|
| Project framing | Reproducible, safety-gated raw fMRI preprocessing; classifier is a placeholder |
| New features | Stop. Fix evidence and write up |
| ADHD probability in outputs | Do not show it in a demo without stating the test result beside it |
| Retraining the model | Not now. It is frozen, and a new model would need its own approved protocol |
| Automatic removal of high-motion frames | Not until the historical setting is known |
| Real data | Only after written institutional authorization |

## Next two weeks

1. Check the ADHD-200 terms for the per-subject files in the public research repository. If they do
   not clearly allow sharing, ask your supervisor and consider making it private meanwhile.
2. Correct the subject counts where documents say 134: the split file gives 114 training,
   19 validation and 20 test subjects (153).
3. Write the report: problem, pipeline, synthetic validation, limitations (the six above).
4. Take the report and the authorization request to your institutional supervisor.
