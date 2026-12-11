# Pooled contrast: correct vs. scrambled Panda labels (post-hoc)

Sawyer on *red → right*, a task it has no demonstrations of. Same Panda trajectories in both arms; only the instruction text differs.

| run | seed | correct labels | scrambled labels |
|---|---|---|---|
| v1 | 17 | 16/50 | 7/50 |
| v1 | 29 | 16/50 | 0/50 |
| v1 | 43 | 17/50 | 3/50 |
| lite | 17 | 21/50 | 0/50 |
| lite | 29 | 3/50 | 3/50 |
| lite | 43 | 3/50 | 3/50 |
| lite | 61 | 4/50 | 1/50 |
| lite | 73 | 7/50 | 1/50 |

- Pooled success: **21.8%** (87/400) with correct labels, **4.5%** (18/400) with scrambled labels.
- Mean seed-level difference **+17.2 pp**; paired t-test p = 0.016; exact sign-flip p = 0.031.
- Correct labels ahead on 6 seeds, tied on 2, behind on 0.

Limits: the two runs share layouts, test scenes and (in lite) a subset of the v1 episodes, and every scrambled arm within a run uses the same label permutation (seed 12345), so only two scramblings are represented.
