# Changelog of the study design

Entries record changes to protocol or conclusions after the first v2 run. Nothing is edited in place.

- 2026-12-09: v2 protocol registered (`docs/PROTOCOL.md`) before any v2 training. v1 results reclassified as an exploratory pilot.
  Re-analysis of v1 logs with the motor/grounding decomposition (`results/ANALYSIS.md`) revised an earlier reading: the v1
  gain of joint-correct over Sawyer-only is carried by fewer grounding errors (9.3% -> 1.3%) while the motor-error rate is
  unchanged (69% vs 66%), so it is not "general competence" as first read from success rates alone. It rests on 3 seeds and is not significant.
- 2026-12-09: Integrity fix. The earlier README, `docs/figures/results.png` and the site published a vision-only result (0/50, one seed,
  a +32 pp contrast) whose rollout log was never committed, while `results/REPORT.md` said "not run". It was removed from every
  published surface. New rules, enforced by `scripts/validate_artifacts.py` and CI: every dashboard cell must have its rollout log;
  every rollout log must match `results/rollouts/MANIFEST.sha256`; the README results table is generated from the logs and CI fails on drift.
- 2026-12-10: Lite replication run (3 seeds x 4 conditions, new data and a smaller model). The one-seed pattern from seed 17 (42% vs 0%)
  did not hold: seeds 29 and 43 gave `joint_correct` 6% each. Pooled 18.0% vs 8.7% (`sawyer_only`); no contrast is significant. Reported as such.
- 2026-12-10: Lite replication extended to 5 seeds (adds 61, 73). Pooled: `joint_correct` 15.2%, `sawyer_only` 13.2%, `joint_swap_dest` 6.4%,
  `joint_shuffled` 3.2%. The gain over `sawyer_only` is gone (+2.0 pp); correct vs shuffled (+12.0 pp) is not significant at the seed level.
- 2026-12-10: Added a post-hoc pooled contrast (v1 + lite, 8 seeds): correct vs scrambled Panda labels, +17.2 pp (`scripts/pooled.py`).
