# LangBridge: does language carry skills across robots?

**Question.** When demonstrations from different robots are pooled, does a language-conditioned policy transfer a skill to the target robot *through the language*, or are the instruction labels along for the ride?

Pooling data across embodiments (Open X-Embodiment, pi0, GR00T, CrossFormer, HPT) is the main route to scaling robot learning, and labels on those pools vary widely in quality. Success rates cannot say whether the labels matter, because they mix three things: how well the arm reaches (**motor skill**), which cube and tray it chooses (**grounding**), and how much extra data it saw. LangBridge probes them with a controlled intervention on the source robot's instruction labels and a failure breakdown.

**Setup.** A Franka Panda (source) demonstrates four instructions, *{red, blue} cube to {left, right} tray*. A Sawyer (target) demonstrates only three; **red → right** is held out. Policies share identical Panda trajectories, batch order and update schedule and differ only in the Panda labels. Everything runs in robosuite/MuJoCo with scripted-expert data.

- Protocol, hypotheses and the outcomes that would refute them: [docs/PROTOCOL.md](docs/PROTOCOL.md)
- Prior work and a bounded novelty claim: [docs/related_work.md](docs/related_work.md)
- Embodiments, scene frame, success definition: [docs/embodiments.md](docs/embodiments.md)
- Changes to the design and to earlier claims: [docs/CHANGELOG.md](docs/CHANGELOG.md)
- Published methods used, and which gaps stay open: [docs/METHODS.md](docs/METHODS.md)

## What this shows

**What one robot's instructions say changes what a second robot can do on a task it never saw demonstrated.** The Sawyer had no demonstrations of *red → right*. Training it alongside Panda data, it succeeded on 21.8% of trials (87/400) when the Panda's instructions were correct and 4.5% (18/400) when the same Panda trajectories had scrambled instructions: +17.2 pp over 8 seeds, paired t p = 0.016, exact sign-flip p = 0.031 ([`results/POOLED.md`](results/POOLED.md)).

The practical reading: when pooling data from several robots, wrong instruction labels on one robot's data damage another robot, so check them.

Limits, which are part of the claim:
- This pooled analysis is **post-hoc** (two runs with different model sizes, combined after both were seen), in simulation, on one held-out task.
- The two runs are not independent: they share layouts and test scenes, and the second reuses a subset of the first run's episodes.
- Every scrambled run within a run uses the same label permutation, so only **two** different scramblings are represented.
- It does **not** show that adding correctly labelled Panda data beats training the Sawyer alone (+5.5 pp, p = 0.39).
- The swapped-destination prediction written into the protocol (H2) was not borne out in the lite run: the Sawyer did not carry the cube to the swapped tray.

## Where the evidence stands

**v1 is an exploratory pilot** (3 seeds, 50 test layouts). **v2** (8 seeds, 100 test layouts, new controls) is pre-registered and **not yet run**; `scripts/sweep.sh` runs it. Nothing below is confirmatory.

Held-out *red → right*, 0 target demos, v1 pilot, pooled over 3 seeds (150 rollouts per row). This table is generated from `results/rollouts/` (`python scripts/analyze.py --readme README.md`) and CI fails if it drifts; per-seed counts and intervals are in [results/ANALYSIS.md](results/ANALYSIS.md).

<!-- RESULTS:START -->
| Condition | seeds | success | wrong cube or tray | other failures | success once the requested cube was grasped |
|---|---|---|---|---|---|
| `sawyer_only` | 3 | 21.3% (32/150) | 9.3% | 69.3% | 78% (32/41) |
| `joint_correct` | 3 | 32.7% (49/150) | 1.3% | 66.0% | 78% (49/63) |
| `joint_shuffled` | 3 | 6.7% (10/150) | 36.0% | 57.3% | 42% (10/24) |
| `joint_blank` | 3 | 16.0% (24/150) | 14.0% | 70.0% | 80% (24/30) |
<!-- RESULTS:END -->

*Wrong cube or tray* = the other cube was grasped, ended in a tray or was moved more than 3 cm, or the requested cube went to the wrong tray. A bump counts, so this column does not cleanly isolate instruction following. *Other failures* = never grasped, dropped, or timed out.

What this pilot says, and what it does not:

- With correct labels the Sawyer grasped the requested cube more often (63/150, against 41/150 Sawyer-only and 30/150 blank). Once it had the cube, those three succeeded about equally often (78-80%). Shuffled labels were worse on both counts.
- It is **not** significant at this size. Seed-level contrasts of `joint_correct`: vs `sawyer_only` +12, +22, 0 pp (paired t p = 0.22); vs `joint_shuffled` +18, +32, +28 pp (p = 0.03); vs `joint_blank` +16, +6, +28 pp (p = 0.12). With 3 seeds no sign-flip test can go below p = 0.25.
- The earlier layout-only bootstrap interval in v1 (`[+2.0, +20.7]` for the Sawyer-only gain) ignored seed-to-seed variation and should not be cited.
- A vision-only result (0/50 on one seed) appeared in earlier drafts, but its rollout log is not in the repository, so it is **not** counted here.

### Lite re-run (same layouts, half the Panda data, smaller model, 5 seeds)

This is not an independent replication: its episodes are a subset of v1 and its test scenes are the same. Run on a laptop with `TIER=lite scripts/sweep.sh core`: 50 Panda layouts, d=256 / 4 layers, 3000 steps, held-out instruction only, 50 test layouts per seed.

<!-- RESULTS:lite:START -->
| Condition | seeds | success | wrong cube or tray | other failures | success once the requested cube was grasped |
|---|---|---|---|---|---|
| `sawyer_only` | 5 | 13.2% (33/250) | 22.4% | 64.4% | 92% (33/36) |
| `joint_correct` | 5 | 15.2% (38/250) | 20.0% | 64.8% | 95% (38/40) |
| `joint_shuffled` | 5 | 3.2% (8/250) | 32.4% | 64.4% | 67% (8/12) |
| `joint_swap_dest` | 5 | 6.4% (16/250) | 26.4% | 67.2% | 80% (16/20) |
<!-- RESULTS:lite:END -->

**Correct Panda labels did not clearly beat having no Panda data.** `joint_correct` averaged 15.2% and `sawyer_only` 13.2% (+2.0 pp, bootstrap 95% CI -14.8 to +19.2), so the v1 gain over the Sawyer-only baseline did not replicate. The promising seed 17 (21/50 against 0/50 for wrong labels) was an outlier. Correct labels were never worse than shuffled labels on any seed (+42, 0, 0, +6, +12 pp; mean +12.0, bootstrap CI +0.4 to +28.8), but the seed-level tests do not reach significance (paired t p = 0.20, exact sign-flip p = 0.25), so this is a lead to test, not a finding (`results/ANALYSIS_lite.md`). About 64-67% of rollouts in every condition end in a motor failure, and one condition ranges from 0% to 38% across seeds.

## What v2 adds

| Addition | Why |
|---|---|
| `joint_swap_dest`, `joint_swap_color` | Consistent wrong labels. If the policy follows transferred labels, told *red → right* it should now go **left** (H2). A random shuffle cannot show that. |
| `sawyer_only_matched`, `vision_only` (all 8 seeds) | Extra compute and "language not needed at all" controls, finished instead of left "not run". |
| Grounding error as the primary endpoint | Motor failures cap success; grounding errors measure instruction following. |
| 8 seeds, 100 test layouts, exact sign-flip test | Seed-level inference with enough seeds to reach p < 0.05. |
| Sawyer layouts 40 → 120 (data v2) | The leading explanation for weak grasping is too little layout diversity (H6). |
| ID-embedding baseline and unseen wordings (`--text_mode id`, `--paraphrase`) | With four fixed strings a table lookup is as good as a language model. The language model stays only if it generalises to new wordings (H5). |
| Other held-out cells; dose-response over Panda layouts | One cell is an anecdote. Monotone dose-response is mechanism evidence (H4). |

## The benchmark

Two cubes (red, blue), two grey trays (left, right), one overhead camera, two arms. Both arms take the same 4-D Cartesian delta action `[dx, dy, dz, grip]` but have separate normalisation, state adapter and action head. Every test layout is rolled out under **all four instructions from an identical, hash-verified simulator state**, so the instruction is the only variable and the scene cannot predict the goal. Success needs the instructed cube inside the instructed tray, released and settled for 10 steps. Failure labels come from a privileged evaluator. Details: [docs/embodiments.md](docs/embodiments.md).

## The policy

A frozen SmolVLM2-500M encodes the image and, separately, the instruction (late fusion). A small trained transformer (v1: 6 layers, about 12 M parameters; lite: 4 layers) with per-robot state adapters and action heads predicts an 8-step action chunk and executes 4 before replanning. Checkpoints are selected on dev seen-task error only, never on test layouts.

## Reproduce

Two tiers share all code (`scripts/sweep.sh`):

| Tier | Where | Data | Model | Cost |
|---|---|---|---|---|
| `lite` (default) | an 8 GB Apple-silicon laptop | 50 Panda, 40 Sawyer layouts, 50 test layouts | d=256, 4 layers, 3000 steps | about 16 min per run (measured: 12 training + 4 held-out evaluation) |
| `full` (`TIER=full`) | a CUDA GPU box | v2: 100 Panda, 120 Sawyer, 100 test layouts | d=384, 6 layers, 8000 steps, 8 seeds | the pre-registered protocol |

Both need MuJoCo 3.1.6 and robosuite 1.4.0. On Linux set `MUJOCO_GL=egl` for offscreen rendering. The full lock is `requirements.lock.txt`; the minimal set below was verified to import and run on macOS arm64.

```bash
uv venv -p 3.12 .venv && source .venv/bin/activate
uv pip install torch==2.15.0 transformers==5.22.2 numpy==2.2.6 scipy pillow opencv-python-headless pytest safetensors num2words accelerate
uv pip install --no-deps robosuite==1.4.0 bddl==1.0.1
uv pip install mujoco==3.1.6 gymnasium easydict einops matplotlib numba termcolor imageio imageio-ffmpeg
make check                 # tests, byte-compile, number-vs-log validation, README drift check
scripts/sweep.sh data      # scripted demos, frozen-backbone features (about 10 frames/s on an M2)
scripts/sweep.sh core      # joint_correct, joint_shuffled, joint_swap_dest, sawyer_only, seed by seed
scripts/sweep.sh extras language dose
```

Stop at any time: the sweep is resumable and ordered so each finished seed is complete. `scripts/analyze.py` reports exactly the seeds that finished.

## Repository map

| Path | Role |
|---|---|
| `xemb/env.py`, `expert.py`, `tasks.py`, `splits.py` | simulator task, scripted expert, task definitions, frozen layout splits (v1, lite, v2) |
| `xemb/safety.py`, `ensemble.py` | SafeVLA-Bench safety scoring; ACT temporal ensembling |
| `xemb/interventions.py` | the label interventions applied to Panda demonstrations |
| `xemb/policy.py`, `backbone.py`, `data.py`, `textbank.py`, `language.py` | model, frozen backbone, data pools, instruction wordings |
| `scripts/train.py`, `evaluate.py`, `analyze.py`, `sweep.sh` | training, closed-loop evaluation, seed-aware analysis, tiered runbook |
| `tests/` | label interventions, policy and checkpoint loading, added methods, wordings, analysis maths |
| `results/` | rollout logs, generated reports, LIBERO baseline, side experiments |
| `dashboard/`, `scripts/serve*.py` | the results page and an arcade that runs policies live or replays logs |

## Limitations

- Simulation only, scripted-expert data, two arms, one task family; no real-robot claim.
- The arm succeeds in about a third of seen-task rollouts, so held-out success has a low ceiling. v2 tests the layout-diversity explanation.
- v1 held out one cell only; v2 replicates on three more at 3 seeds.
- Late fusion differs from SmolVLA's joint prefix.
- Side experiments (LoRA with a reduced schedule, a latent world model on a weak base policy) were null and are exploratory.

## Citing

*LangBridge: does language carry skills across robots?* https://github.com/ayushiii2707/LangBridge-Borrowing-Skills-Across-Robots-Through-Language. Built on SmolVLM2 / SmolVLA and LeRobot (Hugging Face), LIBERO, robosuite and MuJoCo.
