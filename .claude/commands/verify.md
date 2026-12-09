---
description: Run the pre-registered hypothesis verification (verify/) - /verify <H1..H5|H2b|H3-PER|all> [smoke|full]
argument-hint: <H…|all> [smoke|full]
---
Run the automated verification pipeline in `verify/` for: $ARGUMENTS

1. Parse the arguments: hypotheses (`H1 H2 H2b H3 H3-PER H4 H5` or `all`) and the tier (`smoke` default, or `full`).
2. Run from the repo root: `.venv/bin/python -m verify run <hypotheses> --tier <tier>` (long runs: in the background).
   It checks `verify/prereg.lock`, runs the gates, simulations, metrics, verdicts and evidence clips, and prints the run id.
3. Build the report: `.venv/bin/python -m verify report <run_id>` -> `verify/out/<run_id>/report.html` and `report.pdf`.
4. Report back: each verdict vs October, reproduction status (CONSISTENT/CHANGED with the metrics out of tolerance),
   gate results, visual check results, and the report path. If any verdict is NEEDS_HUMAN_REVIEW, say so, list the likely
   causes from `verdicts.json`, do not edit any old report, and stop.
Never change criteria in `verify/hypotheses/` after seeing results; record any change in `verify/DEVIATIONS.md`.
