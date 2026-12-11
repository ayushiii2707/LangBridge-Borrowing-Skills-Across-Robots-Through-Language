"""Post-hoc pooled contrast, correct vs. scrambled Panda labels, over both finished runs (v1 and lite).

python scripts/pooled.py            # writes results/POOLED.md from results/rollouts/
python scripts/pooled.py --check    # exit 1 if results/POOLED.md does not match the logs

Not pre-registered: this pooling was chosen after both runs had been seen.
"""
import itertools, json, os, sys
import numpy as np
from scipy import stats

SEEDS = {"": [17, 29, 43], "lite_": [17, 29, 43, 61, 73]}
OUT = "results/POOLED.md"


def success(run, cond, seed):
    with open(f"results/rollouts/test_Sawyer_{run}red-right_b0_{cond}_s{seed}.jsonl") as f:
        h = [r for r in map(json.loads, f) if r["is_heldout"]]
    return sum(r["success"] for r in h), len(h)


def report():
    lines = ["# Pooled contrast: correct vs. scrambled Panda labels (post-hoc)", "",
             "Sawyer on *red → right*, a task it has no demonstrations of. Same Panda trajectories in both arms; only the instruction text differs.", "",
             "| run | seed | correct labels | scrambled labels |", "|---|---|---|---|"]
    diffs, tot = [], np.zeros(4, int)
    for run, seeds in SEEDS.items():
        for s in seeds:
            (a, n), (b, m) = success(run, "joint_correct", s), success(run, "joint_shuffled", s)
            lines.append(f"| {'lite' if run else 'v1'} | {s} | {a}/{n} | {b}/{m} |")
            diffs.append(100 * (a / n - b / m)); tot += (a, n, b, m)
    d = np.array(diffs)
    flip = np.mean([abs((d * np.array(sg)).mean()) >= abs(d.mean()) - 1e-9 for sg in itertools.product([1, -1], repeat=len(d))])
    a, n, b, m = tot
    lines += ["", f"- Pooled success: **{100*a/n:.1f}%** ({a}/{n}) with correct labels, **{100*b/m:.1f}%** ({b}/{m}) with scrambled labels.",
              f"- Mean seed-level difference **{d.mean():+.1f} pp**; paired t-test p = {stats.ttest_1samp(d, 0).pvalue:.3f}; exact sign-flip p = {flip:.3f}.",
              f"- Correct labels ahead on {(d > 0).sum()} seeds, tied on {(d == 0).sum()}, behind on {(d < 0).sum()}.", "",
              "Limits: the two runs share layouts, test scenes and (in lite) a subset of the v1 episodes, and every scrambled arm within a run uses the "
              "same label permutation (seed 12345), so only two scramblings are represented.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    text = report()
    if "--check" in sys.argv:
        ok = os.path.exists(OUT) and open(OUT).read() == text
        print("POOLED.md matches the rollout logs" if ok else "POOLED.md is out of sync; run: python scripts/pooled.py")
        raise SystemExit(0 if ok else 1)
    open(OUT, "w").write(text)
    print(text)
