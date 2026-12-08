# Demo video script (about 3 minutes)

A silent captioned walkthrough is in [demo.gif](demo.gif). This script is for a narrated version.
In a public recording, do not show real applicants' records: use the synthetic demo for that screen.

Record with Windows Snipping Tool (video mode) or OBS, after a run on real data.
Do not record the synthetic demo as if it showed results.

| Time | Screen | Say |
|---|---|---|
| 0:00 | Dashboard header | The business question. State it is a research prototype, not a lending system. |
| 0:20 | `docs/architecture.md` | Multi-table SQL, as-of rules, and the leakage tests. |
| 0:50 | Performance tab | Baselines first, then the champion; quote the measured numbers. |
| 1:20 | Applicant tab | One high-risk and one low-risk explanation. SHAP is not causation. |
| 1:50 | Threshold simulator | Move the threshold, then change LGD to show the dependence on assumptions. |
| 2:20 | Fairness tab | Name the largest gap you measured. |
| 2:45 | Model card | No out-of-time validation, selection bias, assumed economics. |
