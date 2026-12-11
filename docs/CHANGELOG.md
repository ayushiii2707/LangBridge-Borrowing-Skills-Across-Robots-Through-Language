# Changelog of the study design

Entries record changes to protocol or conclusions after v1. v2 has not been run. Entries are appended, not rewritten.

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
- 2026-12-11: Audit against four VLA benchmarks (`docs/BENCHMARK_AUDIT.md`) and corrections.
  The 2026-12-10 entry "new data" is **wrong**: lite episodes and test layouts are a subset of v1.
  The 2026-12-09 reading "fewer grounding errors, motor unchanged" is withdrawn: the grounding label also fires on a 3 cm bump.
  The column "success when the arm grasped" was mislabelled; it is now computed from rollouts that grasped the requested cube.
  Added published methods as options (`docs/METHODS.md`). No published rollout log changed.
- 2026-12-11: Dev checks of the new options (one seed, 40 rollouts each): temporal ensembling 19/40 against 12/40; a distractor 6/40;
  the flow-matching head 1/40 at 3000 steps. The published design keeps the regression head.
