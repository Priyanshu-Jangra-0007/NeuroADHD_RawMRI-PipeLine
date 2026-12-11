# Project review (advisory)

**Date:** 2026-12-11. Written by Claude, an AI assistant, at the project owner's request to review
the project as a supervisor would. It is **not** an institutional supervisor's review and grants no
approval or authorization.

## Verdict

The engineering is in good shape for synthetic data. The scientific claim that the system can
identify ADHD is **not supported**. Present this as a preprocessing pipeline project, not as an
ADHD detector.

## What holds up

- The full pipeline runs on synthetic data, with the approved template and the frozen model.
- Real-data processing is blocked by an authorization register and a disabled executor.
- Connectivity features computed from a historical ROI file matched the historical feature table
  ([forensic audit](REJECTED_POC_FORENSIC_AUDIT.md)).

## Main problems, most serious first

1. **Model performance.** 12 of 20 correct, ROC AUC 0.56
   ([source](EXISTING_PROJECT_ARCHITECTURE.md)). A guesser would do at least as well about one time
   in four.
2. **Unsupported figures.** Supervisor and committee documents quoted cross-validation accuracies
   with no run output in this repository. They have been withdrawn from those documents.
3. **New data may not match training data.** The only recorded raw-to-historical comparison gave
   r = 0.25 against a target of 0.85; its audit traced this to omitted registration. The current
   pipeline has not been compared, and the original C-PAC settings were not recovered.
4. **Subject counts disagree** between documents (134 and 153).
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

1. Find the output behind the withdrawn figures, or leave them withdrawn.
2. Reconcile the subject counts from the original split file.
3. Write the report: problem, pipeline, synthetic validation, limitations (the six above).
4. Take the report and the authorization request to your institutional supervisor.
