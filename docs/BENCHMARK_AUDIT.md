# Repository audit against four VLA benchmarks

Date: 2026-12-11. Branch: `research/language-transfer-audit` at `6dd4a33`. Audit only: no code or results were changed.
Follow-up: what was fixed afterwards, and what is still open, is in [METHODS.md](METHODS.md).

## Scope and method

The policy was **not run** on any of the four benchmarks. It only works on this repository's own two-cube task (4-D actions,
9-D state, one camera, four fixed instructions), so it cannot be run or ranked there without a port. This audit compares the
repository with what each benchmark requires and measures, and re-checks code and logs. Benchmark facts come from their public
pages as fetched on this date; leaderboard numbers change.

| Benchmark | What it demands | Can this repo enter today? |
|---|---|---|
| [VLA-Arena](https://github.com/PKU-Alignment/VLA-Arena) | 170 tasks, 11 suites (safety, distractor, extrapolation, long horizon), levels L0-L2, fine-tuning on L0 only, language and visual perturbations | No |
| [Ai2 vla-evaluation-harness](https://github.com/allenai/vla-evaluation-harness) | a model server with `predict()`, Docker benchmarks, recorded configs, e.g. LIBERO 4 suites x 10 tasks x 50 episodes | No |
| [VLA Leaderboard](https://vlaleaderboard.com/) | results on a listed benchmark (32 benchmarks), submitted by pull request | No |
| [SafeVLA-Bench](https://safevla.org/leaderboard.html) | LIBERO / RoboCasa-365 rollouts with per-step logs; success, safety rate, success-but-unsafe, violation severity; 8 constraint families | No |

Severity: **S1** breaks something or makes a published statement wrong. **S2** weakens a conclusion or reproducibility. **S3** hygiene.

## S1: fix before anyone sees the repository

1. **About 290 MB of model checkpoints are committed.** 20 `runs_lite/**/best.pt` files entered in `eac13ea`, `7e239ab` and `5bf6974` because
   `.gitignore` covers `runs/**/*.pt` only. They are not pushed yet; pushing would put them in GitHub history. (Introduced during the earlier lite-run work.)
2. **The bundled checkpoints no longer load.** Both `checkpoints/*_best.pt` raise `TypeError: unexpected keyword argument 'use_cnn'`.
   The keypoint branch was removed from `XEmbPolicy` but old configs still carry the key. Live arcade, `latency.py`, the world-model scripts and any v1
   re-evaluation are broken. The protocol's own "every checkpoint reloads" gate fails. (Introduced during the earlier dead-code removal.)
3. **"Success when the arm grasped" is mislabelled.** The column is `success / (success + grounding errors)`. In 332 of 333 held-out `wrong_object` rows the
   requested cube was never grasped, so the denominator is not "rollouts where the arm grasped", and rows where it grasped then dropped are excluded. Affects both README tables and both ANALYSIS files.
4. **"Grounding error" mixes two things.** `wrong_object` is set if the other cube was grasped, ended in a tray, **or moved more than 3 cm** (`env.py:Evaluator.labels`),
   and it takes priority over `no_grasp`. A clumsy bump counts as choosing the wrong object. The logs do not record which of the three fired, so the motor/grounding
   split, hypothesis H3 and the claim "labels act on grounding, not reach" cannot be checked from the existing data.
5. **The lite run is not "new data".** All 400 lite episodes match v1 episodes in layout, initial state hash and length; the 50 test layouts are identical.
   It is a re-run with half the Panda data and a smaller model. README, CHANGELOG and a commit message say otherwise.
6. **The headline pooled result is weaker than it reads.** Besides being post-hoc: the two runs share data and test layouts, and `balanced_shuffle` uses a fixed
   seed (12345), so all 8 "seeds" cover only **two** distinct scramblings (one per run). The test cannot say whether another scrambling gives the same gap.
7. **Replay mode shows clips that do not belong to the selection.** `playground.html:replayCard` plays `demo_success.mp4` with a "recorded success" badge for any
   `joint_correct` run and `demo_failure.mp4` for every other condition, regardless of seed, layout or instruction.
8. **The results page is out of date.** `dashboard/index.html` shows only the v1 pilot, states the label effect is "separated from reaching" (see 4), and mentions
   neither the lite run (where the gain over Sawyer-only vanished) nor the pooled result.
9. **`scripts/report.py` now mixes the two runs.** It reads every file in `results/rollouts/` and groups by condition and seed; nine keys exist in both v1 and lite.
   Re-running it (as `sweep_v1.sh` does) would corrupt `results/REPORT.md`.

## S2: scientific gaps

10. **Language is not actually tested.** There are four fixed strings, so they work as four task IDs. The ID-embedding baseline and unseen-wording arm (H5) exist in code and were never run.
11. **The policy is too weak to measure transfer.** About two thirds of rollouts never grasp; seen-task success was 45/150 on the one lite seed that recorded it. The scripted expert is 100%.
12. **The pre-registered analysis is not implemented.** The protocol makes grounding-error rate the primary endpoint with an exact test and Holm correction. `analyze.py` runs tests on
    success only, lists grounding differences without any test, and has no Holm step. The README headline uses success.
13. **Pre-registration is blurred.** v2 was never run. The lite tier is not in `PROTOCOL.md`, seeds 61 and 73 were added after seeing three, yet the README calls the swap result a failed "pre-registered" prediction.
14. **Planned controls never run:** `vision_only`, `sawyer_only_matched`, `joint_swap_color`, blank on lite, dose-response, other held-out cells, data-efficiency budgets, layout diversity.
15. **One held-out cell, one task family, two arms, simulation only.** `related_work.md` says a second held-out cell guards against a fluke; it was not run.
16. **Seed variance dominates.** The same condition ranges from 0% to 42% across seeds; checkpoint selection uses offline dev action error, which has not been shown to predict closed-loop success.

## S2: gaps against the benchmarks

**VLA-Arena**

17. No safety suites (static or dynamic obstacles, hazards, cautious grasp, state preservation).
18. No distractor suites: the scene is always two cubes, two trays, fixed colours, fixed camera.
19. Extrapolation is one recombined colour x tray pair: no unseen objects, spatial prepositions or multi-step workflows.
20. No long-horizon tasks; every episode is one pick-and-place within 200 steps.
21. No difficulty levels, and no language or visual perturbation probes.

**Ai2 evaluation harness**

22. No model-server interface or Docker image; inference is wired inside `evaluate.py`.
23. Preprocessing is not stored with the checkpoint. Image resolution comes from the `XEMB_RES` environment variable (default 256; all published runs used 384).
    The harness authors report that single undocumented settings can move scores by up to 55 points.
24. The backbone revision is not pinned (`VLM_REVISION = None`).
25. Rollout rows record no code commit, library versions, backbone revision or resolution.
26. Action and state formats (4-D delta position, no rotation; one camera, no wrist view, no history) do not match any listed benchmark.

**VLA Leaderboard**

27. No result on any listed benchmark by this repository's own policy. The LIBERO-Spatial 85/100 is a downloaded SmolVLA checkpoint, unrelated to the study,
    and 10 episodes per task on one suite is far below the usual protocol.

**SafeVLA-Bench**

28. No safety measurement at all: no contact force, joint torque, self-collision, tilt or grasp-slip signals.
29. The only proxy, the 3 cm movement of the other cube, is six times looser than their 5 mm bystander limit and is folded into "grounding".
30. No per-step trajectories are saved, so existing rollouts cannot be re-scored for safety afterwards.

## S2: engineering and integrity

31. **The integrity check can re-certify itself.** `sweep.sh` ends with `validate_artifacts.py --write-manifest`, which re-hashes whatever is on disk, so an edited log gets a fresh hash.
32. Only the generated tables and `POOLED.md` are checked. The prose numbers in README (pooled paragraph, lite paragraph, bullets) are typed by hand.
33. Manifest hashes are checked for v1 files only, not the lite manifests.
34. No tests for the success/failure referee (`Evaluator`), the expert, data pooling or loading of committed checkpoints. That is why 2 to 4 went unnoticed.
35. CI has never run on this branch (unpushed) and installs unpinned dependencies; it does not build the simulator.
36. v1 and lite checkpoints behind most published numbers are either absent (v1) or committed by accident (lite); there is no model release or download path.
37. 24 `train_log.json` files contain `NaN`, which strict JSON parsers reject.
38. `requirements.lock.txt` has not been verified to install and lists both `opencv-python` and `opencv-python-headless`; the README installs a different, hand-picked set.
39. No `pyproject.toml`, Dockerfile or one-command reproduction.

## S3: documentation and hygiene

40. No `LICENSE` and no `CITATION.cff`; without a licence others may not legally reuse the code.
41. The README's "What this says" bullets describe v1 but sit under the lite heading.
42. `docs/embodiments.md` says the camera is 256 px (data is 384), points to a `data/_invalid_v1/` folder that does not exist, and uses "v1/v2" for something other than the v1/v2 data versions.
43. README says the head has 6 layers (lite uses 4) and the repository map omits the lite split. The changelog link says "after the first v2 run", which never happened.
44. `analyze.py` lists a non-existent condition `joint_consistent_swap`.
45. The arcade's offline message says port 8770; the server default is 8765. Live mode only looks in `runs/`, not `runs_lite/`, and its audit tab ignores lite logs.
46. `serve.py` accepts POSTs without an origin check and takes a run path from the request. It binds to localhost only, so the risk is low.
47. Side experiments (world model, LoRA, LIBERO) are unrelated to the research question and dilute it.
48. Older issues still open: large checkpoints already in `main` history, and the stale remote branch `polish/arcade-reliability`.

## Suggested order

1. Before any push: remove the committed `runs_lite` checkpoints from the unpushed commits and ignore `runs_*/**/*.pt` (item 1).
2. Make old checkpoints load, with a test (2, 34).
3. Correct the wrong statements and the replay clips (3, 5, 6, 7, 8, 9).
4. Split the referee's labels and save per-step trajectories (4, 30). This needs new rollouts.
5. Only then consider a port to LIBERO through the harness, which also unlocks SafeVLA-Bench scoring (22 to 30). This needs a GPU and a larger policy.
