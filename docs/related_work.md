# Related work and novelty claim

Search date: **2026-12-09**. Method: web search plus reading arXiv abstract and HTML renderings (and ACL Anthology pages where cited).
Semantic Scholar, Google Scholar, OpenReview and conference proceedings were **not** searched directly, and several full texts were
truncated by the fetch tool (marked "partial"). A "not found" below therefore means *not found in these sources on this date*. It is not a proof of absence.
All IDs were resolved to real papers; details come from reading the cited versions.

## Queries run

Label-intervention and ablation: "shuffled instructions ablation cross-embodiment", "mismatched language labels multi-robot dataset",
"language label noise robot demonstration", "counterfactual instruction relabeling robot", "label permutation control language-conditioned imitation learning",
"VLA training with blank or random instructions same trajectories", "does language matter in cross-embodiment transfer", "instruction ablation Open X-Embodiment".
Composition and embodiments: "compositional generalization across embodiments held-out task robot pair", "cross-embodiment Panda Sawyer robosuite held-out combinations",
"held-out instruction demonstrated only on other robot". Failure analysis and statistics: "motor versus grounding failure taxonomy", "language-following rate versus manipulation success",
"few-trial statistics robot learning", "seeds and variance in robot imitation learning". Text-domain analogues: "random captions instruction tuning grounding", "label noise CLIP compositional".

## What is already established

| Finding | Evidence | Note |
|---|---|---|
| Standard VLA benchmarks often succeed without reading the instruction. | LIBERO-PRO (2510.03827), LIBERO-Plus (2510.13626), LIBERO-CF (2602.17659), LangForce (2601.15197), Stable Language Guidance (2601.04052) | Almost all **test-time** perturbations; no training-time label manipulation. |
| Same scene, several instructions makes language necessary. | LangGap (2603.00592), MESA (2611.05567), STAGE/SAT-Bench (2609.13458, partial), InstructMove (2608.22990, abstract only) | LangBridge's four-instruction-per-layout evaluation follows this design. |
| Success should be split into execution and grounding. | Robust Skills, Brittle Grounding (2602.24143), LIBERO-CF, MESA (language-following rate), ReGuide (2609.38616, abstract) | Single robot. No cross-embodiment decomposition. |
| Correct relabeling or recombination helps instruction following. | CAST (2508.13446), ACT-VLA (2607.00351), LangGap augmentation | Additive correct labels; no corrupted-label control. |
| Language dropout during training is routine augmentation. | Octo (2405.12213), CrossFormer (2408.11812), RDT-1B (2410.07864) | Applied to all data at random, not as a controlled intervention on one robot's labels. |
| Training-time label corruption has been studied on one robot. | Auditing Instruction-Trajectory Mismatches (2608.07895), VLAFlow (2607.01586, shuffles an auxiliary language target) | Single embodiment, no held-out composition, no cross-robot transfer. |
| Held-out task-by-robot pairs exist. | ZETA (2609.02546), Improving Cross-embodiment Transfer in Latent Action Models (2609.19846), Zero-Shot Compositional Generalization (2611.22797), XSkill (2307.09955) | None manipulates the language labels of the demonstrating robot. |
| Cross-embodiment pooling helps. | Open X-Embodiment/RT-X (2310.08864), Polybot (2307.03719, Franka and Sawyer, one-hot task index, no language), Mirage (2402.19249) | Does not test whether labels carry the transfer. |
| Few-seed uncertainty is thin across the field. | Most of the papers above report no seeds or intervals; MESA (Wilson intervals) and ZETA (3 runs) are exceptions. Agarwal et al. (2108.13264), STEP (2503.10966), Beyond Binary Success (2603.13616). | LangBridge reports seed-level inference. |
| Random labels can matter little in other settings. | Min et al. (2202.12837), contested by later text-domain work | Label-correctness effects are setting-dependent, which is why this must be measured here. |

## What this study adds (bounded)

To our knowledge, and within the sources and date above, we did not find prior work that combines **all** of:
(1) correct, shuffled, consistently swapped and blank instruction labels on the *identical* source-robot trajectories;
(2) a held-out object-by-destination instruction on a target robot that only the source robot demonstrates; and
(3) seed-level inference with a motor-versus-grounding decomposition. Items (1) and (2) separately have partial precedent (above), so the contribution is the
combination and the swap controls (the consistent-swap intervention was not found elsewhere), not any single piece. If a paper appears that already does this, it should be cited and the claim narrowed.

## Closest work to read before submitting

ZETA (2609.02546) and 2609.19846 (held-out robot-task pairs); 2608.07895 (training-time instruction noise); MESA (2611.05567) and LIBERO-CF (2602.17659) (grounding metrics);
VLAFlow (2607.01586, shuffled language targets). Not fully read: STAGE, ReGuide, InstructMove, CounterAlign (2608.21740), GemBench, CALVIN, SmolVLA beyond abstracts.

## Cautions carried into the design

* *Template memorisation* (RoboCombine 2610.15425): the held-out string must never appear for the Sawyer. It does not (`xemb/data.py`), and a second held-out cell (Section "Secondary") is planned to guard against a one-cell fluke; it has not been run.
* *Action-space mismatch* (Mirage): both arms use the same Cartesian delta controller, frame and 4-D action; each has its own normalisation, state adapter and action head.
* *Instruction predictable from the scene* (LangForce): every layout is rolled out under all four instructions from the same state, so the scene alone cannot predict the goal.
