# Published methods used, and what they close

Compiled 2026-12-11 in response to [BENCHMARK_AUDIT.md](BENCHMARK_AUDIT.md). Gap numbers refer to that file.

## What the architecture can and cannot borrow

LangBridge keeps a frozen SmolVLM2-500M backbone, late fusion, and a small trained head with per-robot adapters, on an 8 GB laptop.
The open VLAs below are mostly multi-billion-parameter policies for 7-D (or bimanual) actions on LIBERO-style or real robots. Loading
their weights would replace the system under study and its research question, so **no foreign weights were added**. What carries over
is method: training objective, inference rule, evaluation and statistics.

## Open models on the four sites

Licences as stated in each repository. This table covers the model families with public code that these sites build on; the sites
list many more entries (VLA Leaderboard aggregates over a hundred), which were not checked one by one.

| Model | Paper | Code / weights | Licence | Action head idea |
|---|---|---|---|---|
| [SmolVLA / LeRobot](https://github.com/huggingface/lerobot) | [2506.01844](https://arxiv.org/abs/2506.01844) | public | Apache-2.0 | flow matching on a frozen SmolVLM2 (this project's backbone) |
| [pi0, pi0.5 (openpi)](https://github.com/Physical-Intelligence/openpi) | [2410.24164](https://arxiv.org/abs/2410.24164) | public | Apache-2.0 | flow matching |
| [OpenVLA](https://github.com/openvla/openvla) | [2406.09246](https://arxiv.org/abs/2406.09246) | public | code MIT; weights Llama-2 licence | action tokens |
| [OpenVLA-OFT](https://github.com/moojink/openvla-oft) | [2502.19645](https://arxiv.org/abs/2502.19645) | public | MIT (code) | chunked L1 regression |
| [Octo](https://github.com/octo-models/octo) | [2405.12213](https://arxiv.org/abs/2405.12213) | public | MIT | diffusion |
| [GR00T N1.x](https://github.com/NVIDIA/Isaac-GR00T) | [2503.14734](https://arxiv.org/abs/2503.14734) | public | code Apache-2.0; weights NVIDIA Open Model | diffusion transformer |
| [RDT-1B](https://github.com/thu-ml/RoboticsDiffusionTransformer) | [2410.07864](https://arxiv.org/abs/2410.07864) | public | MIT | diffusion transformer |
| [CogACT](https://github.com/microsoft/CogACT) | [2411.19650](https://arxiv.org/abs/2411.19650) | public | MIT | diffusion transformer |
| [UniVLA](https://github.com/OpenDriveLab/UniVLA) | [2505.06111](https://arxiv.org/abs/2505.06111) | public | Apache-2.0 | latent actions |
| [SpatialVLA](https://github.com/SpatialVLA/SpatialVLA) | [2501.15830](https://arxiv.org/abs/2501.15830) | public | MIT | spatial action tokens |

## Methods implemented

| Method | Source | Where | Changes the published design? | Gaps |
|---|---|---|---|---|
| Flow-matching action head, `--head flow` (time Beta(1.5, 1), 10 Euler steps) | pi0; SmolVLA [paper](https://arxiv.org/abs/2506.01844) and [code](https://github.com/huggingface/lerobot) | `xemb/policy.py` | No: opt-in, default stays regression | 11 |
| Temporal ensembling, `--ensemble` (w = exp(-0.01 i), oldest first) | ACT [2304.13705](https://arxiv.org/abs/2304.13705), [code](https://github.com/tonyzhaozh/act) | `xemb/ensemble.py` | No: evaluation option, written to `results/aux_rollouts/` | 11 |
| Safety rate, success-but-unsafe, violation severity; thresholds 200 N, 5 mm, 15°, 2 cm slip, 87 N·m, self-contact | SafeVLA-Bench [2606.00773](https://arxiv.org/abs/2606.00773) | `xemb/safety.py` | No: observes only | 28, 29, 30 |
| Static distractor, `--distractor` | category from VLA-Arena [2512.22539](https://arxiv.org/abs/2512.22539) | `xemb/env.py` | No: evaluation option | 18 (partly) |
| Grounding by the object acted on first | in the spirit of LIBERO-CF [2602.17659](https://arxiv.org/abs/2602.17659) | `xemb/env.py`, `analyze.py` | No | 4 (new logs only) |
| Interquartile mean with bootstrap interval | rliable [2108.13264](https://arxiv.org/abs/2108.13264) | `analyze.py` | No | 16 |
| Holm step-down adjustment | Holm 1979; promised in `PROTOCOL.md` | `analyze.py` | No | 12 |
| Preprocessing and backbone revision pinned, stored and checked | vla-eval [2603.13966](https://arxiv.org/abs/2603.13966) | `backbone.py`, `evaluate.py` | No | 23, 24, 25 |

The safety scoring is a re-implementation from the paper's tables for this robosuite task; the authors' release repository returned
404 on 2026-12-11. It is not a SafeVLA-Bench score. Signals are sampled at 20 Hz, so shorter force spikes can be missed.

## Dev-layout checks of the options

One model (lite `joint_correct`, seed 17), 10 development layouts x 4 instructions = 40 rollouts per row, on an M2 laptop.
Raw logs: `results/aux_rollouts/dev_*_check*.jsonl`. One seed and 40 rollouts give hints, not findings; no test layouts were used.

| Variant | Success | Requested cube grasped | Unsafe rollouts | Reading |
|---|---|---|---|---|
| regression head (current design) | 12/40 | 15/40 | 4/40 | reference |
| + temporal ensembling | 19/40 | 20/40 | 3/40 | promising; costs 4x as many backbone calls |
| + green distractor in view | 6/40 | 8/40 | 2/40 | the policy is sensitive to clutter it never saw |
| flow-matching head, same 3000 steps | 1/40 | 1/40 | 9/40 | **much worse at this budget** |

The flow head passes an overfitting test (it reproduces the actions it was fitted to), and its development action error was still
falling at the last step (0.041 against 0.022 for regression). SmolVLA and pi0 train far longer than 3000 steps. Undertraining is the
likely cause but has not been demonstrated. **Keep the regression head**; revisit flow matching only with a much larger step budget.

In the three regression-head runs, every first grasp was of the requested cube (15/15, 20/20, 8/8). For this model the failures are
mostly imprecise reaching, not choosing the wrong object.

## Status of the 48 audit gaps

| Status | Gaps |
|---|---|
| Fixed | 1, 2, 3, 5, 7, 8, 9, 12, 23, 24, 25, 28, 29, 30, 31, 33, 37, 41, 42, 43, 44, 45, 46 |
| Partly | 4 (new logs only), 6 (disclosed; new runs scramble per seed), 11 (ensembling helped on dev; not yet run on test; flow head did not help), 13 (amendment records it), 18 and 21 (distractor and wording probes, no suites or levels), 32 (key percentages now tested), 34 (loading and new methods tested; referee and expert not), 38 (duplicate removed; install not verified) |
| Open: needs training runs | 10 (ID baseline, unseen wordings), 14 (controls), 15 (more held-out cells), 16 (more seeds) |
| Open: needs a port and a GPU | 17, 19, 20, 22, 26, 27, and any official score on the four benchmarks |
| Open: needs your decision | 35 (push so CI runs), 36 (where to publish weights), 39 (packaging), 40 (citation file; the MIT licence was added 2026-12-18), 47 (keep side experiments), 48 (old files in `main`, stale branch) |

Not implemented although supported by the literature: a **wrist camera** (observation spaces were among the factors studied by
robomimic, [2108.03298](https://arxiv.org/abs/2108.03298)). It needs re-rendered data and a second feature cache that does not fit this machine's memory.
