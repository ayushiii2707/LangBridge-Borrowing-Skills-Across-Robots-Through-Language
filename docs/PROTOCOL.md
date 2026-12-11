# Protocol (v2, pre-registered before any v2 run)

Everything in this file was fixed **before** the v2 sweep was trained or evaluated. v1 (3 seeds, 50 test layouts)
is kept as an exploratory pilot; its numbers motivated the hypotheses below and are not confirmatory.
Changes after the first v2 run are recorded in `docs/CHANGELOG.md`, never edited in place.

## Research question

> When robot data from different embodiments is pooled, does a language-conditioned policy transfer a skill to the
> target robot **through the language**, or are the instruction labels along for the ride?

Why it matters. Pooling data across robots (Open X-Embodiment, pi0, GR00T, CrossFormer, HPT) is the main route to
scaling robot learning, and the instruction labels on those pools come from many annotators of very different quality.
Success rates alone cannot say whether the labels carry the transfer, because they confound three things: how well the arm
reaches (motor skill), which object and tray it picks (grounding), and how much extra data it saw. Practitioners therefore cannot
tell how much a label audit on the *source* robot is worth. This study isolates the label effect with a controlled intervention.

Scope of the claim. Two simulated arms, one held-out object-by-destination cell, scripted-expert data. It tests a mechanism
in a controlled setting; it makes no claim about real robots or large VLAs.

## Design

* Source robot: Franka Panda, all four instructions. Target robot: Sawyer, three instructions; the fourth (*red -> right*) is held out.
* Conditions share the **same trajectories, batch order and update schedule**; only the Panda labels differ (`xemb/interventions.py`).

| Condition | Panda label shown | What it tests |
|---|---|---|
| `sawyer_only` | no Panda data | baseline |
| `sawyer_only_matched` | no Panda data, same number of updates and samples | extra compute, not data |
| `joint_correct` | true instruction | reference |
| `joint_shuffled` | random balanced permutation | label noise destroys structure |
| `joint_swap_dest` | left <-> right, consistently | is a *systematic* lie followed? |
| `joint_swap_color` | red <-> blue, consistently | same, object axis |
| `joint_blank` | blank token | is the language channel needed? |
| `vision_only` | blank for Panda **and** Sawyer | does language matter on the target at all? |

## Hypotheses and the outcomes that would refute them

| | Prediction | Refuted if |
|---|---|---|
| **H1 label causality** | Held-out grounding-error rate is lower under `joint_correct` than under `joint_shuffled`, `joint_swap_dest`, `joint_swap_color` and `joint_blank`. | The 95% interval of the seed-level paired difference to `joint_shuffled` includes 0. |
| **H2 labels are followed** | Under `joint_swap_dest`, told *red -> right*, the Sawyer delivers to the **left** tray more often than under `joint_correct` (wrong-tray rate up). | Wrong-tray rate under `joint_swap_dest` is not above `joint_correct`. Then wrong labels act as noise, not as a learned mapping. |
| **H3 motor/grounding separation** | Motor-error rate (never grasped, dropped, timeout) does not differ between `sawyer_only`, `joint_correct`, `joint_blank`; success differences come from grounding. | Motor-error rates differ by more than 10 pp between those conditions: then transfer is partly motor. |
| **H4 dose-response** | Held-out grounding-error rate falls as Panda layouts rise (25 -> 50 -> 100). | Not monotone, or the 25-layout and 100-layout intervals overlap. |
| **H5 language model needed?** | A frozen language model beats an ID-embedding table on instruction wordings never seen in training. | The ID table is equal on canonical strings **and** the language model does not beat chance on unseen wordings: then the language model is removed from the design. |
| **H6 layout diversity limits grasping** | `sawyer_only` seen-task success rises with Sawyer layouts (40 -> 120). | Seen-task success at 120 layouts is within 5 pp of 40. |

## Confirmatory settings

* Seeds: 17, 29, 43, 61, 73, 89, 101, 113 (8). The unit of replication is the trained model.
* Data v2: 100 test layouts, each run under all four instructions from an identical, hash-checked simulator state.
* Primary endpoint: per-seed held-out **grounding-error rate** (acted on the wrong cube or delivered to the wrong tray) on *red -> right*.
  Held-out **success** is reported alongside it but is not the primary endpoint because the arm's motor failures cap it.
* Primary contrast: `joint_correct` vs `joint_shuffled`. Secondary: vs `joint_swap_dest`, `joint_swap_color`, `joint_blank`, `sawyer_only`, `sawyer_only_matched`.
* Inference: exact paired sign-flip test over seeds (with 8 seeds, 8/8 in one direction gives p = 0.0078), paired-t as a cross-check,
  and a two-level (seed, layout) bootstrap. Wilson intervals for single proportions. Multiple secondary contrasts are Holm-adjusted.
* Stopping: no seeds are added or removed after seeing held-out results. Interrupted or failed seeds stay in the table.

## Secondary analyses (exploratory unless stated)

* **Replication on other held-out cells.** `sawyer_only`, `joint_correct`, `joint_shuffled` for *red -> left*, *blue -> left*, *blue -> right* at 3 seeds each.
  A result confined to *red -> right* is treated as a single-cell finding.
* **Held-out wording (H5).** `joint_correct` with `--paraphrase` and with `--text_mode id`, evaluated on unseen wordings (`--phrasing test`).
* **Layout diversity (H6) and dose-response (H4).** `sawyer_only` at 40/80/120 Sawyer layouts; `joint_correct` at 25/50/100 Panda layouts.
* **Data-efficiency curve.** Target budgets 5 and 20 *red -> right* demos.

## Decision rule

*Consistent with label-mediated transfer* requires all of:
1. H1 holds against `joint_shuffled` and `joint_blank` with p < 0.05 (exact sign-flip) at 8 seeds;
2. the gain over `sawyer_only` is not reproduced by `sawyer_only_matched`;
3. every evaluated checkpoint reloads in a fresh process and every rollout file matches its manifest hash.

Anything less is reported as suggestive. H2 is the strongest mechanistic evidence and is reported whichever way it falls.

## Artifact gate

Reproducible only if the checkpoint, its training config and train log, the data manifests with hashes, the rollout logs and the
pinned environment are available together. `scripts/validate_artifacts.py` and CI check the hashes and the published numbers.

## Amendment 2026-12-11 (written after v1 and lite results were seen; v2 still not run)

* **Not covered by this registration:** the `lite` tier (50 Panda layouts, d=256/4 layers, 3000 steps; dose 12/25), seeds 61 and 73 added to it
  after three seeds had been seen, and the pooled v1 + lite contrast. All are exploratory.
* **Scrambling:** each training seed now draws its own label permutation (`--shuffle_seed`). v1 and lite used one permutation (12345) each.
* **Grounding endpoint:** logs now record the first grasped cube and the three causes of `wrong_object`. For v2 the primary endpoint is
  `wrong_tray`, or `other_ever_grasped`, or `other_in_tray`; a mere bump (`other_moved`) no longer counts.
* **Added secondary outcomes:** SafeVLA-Bench safety rate, success-but-unsafe and violation severity.
* **Policy options** (flow head, temporal ensembling) are not part of the confirmatory design, which keeps the regression head.
