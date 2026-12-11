"""Temporal ensembling (ACT) against the recorded rollouts of the same models, on the same 50 test layouts.

Written before any ensembled test rollout existed. Held-out instruction (red -> right) only. Exploratory: not in PROTOCOL.md.
Primary quantity: per-model difference in held-out success (ensembled minus recorded), mean over the lite models, with an
exact sign-flip test over training seeds (each seed's four conditions are averaged first, since they share a seed).

    python scripts/compare_ensemble.py          # writes results/ENSEMBLE.md from whatever has finished
"""
import itertools, json, os
import numpy as np

CONDS = ["joint_correct", "joint_shuffled", "joint_swap_dest", "sawyer_only"]
SEEDS = [17, 29, 43, 61, 73]


def held(path):
    with open(path) as f:
        return {r["layout_id"]: r for r in map(json.loads, f) if r["is_heldout"]}


def main():
    rows, per_seed = [], {}
    models = [("lite", c, s) for s in SEEDS for c in CONDS] + [("v1", "joint_correct", 17), ("v1", "sawyer_only", 17)]
    for data, c, s in models:
        tag = f"test_Sawyer_{'lite_' if data == 'lite' else ''}red-right_b0_{c}_s{s}"
        new = f"results/aux_rollouts/{tag}_ens.jsonl"
        if not os.path.exists(new):
            continue
        a, b = held(f"results/rollouts/{tag}.jsonl"), held(new)
        assert a.keys() == b.keys() and all(a[k]["init_state_hash"] == b[k]["init_state_hash"] for k in a), tag
        old, ens = sum(r["success"] for r in a.values()), sum(r["success"] for r in b.values())
        rows.append((data, c, s, old, ens, len(a), sum(not r["safe"] for r in b.values())))
        if data == "lite":
            per_seed.setdefault(s, []).append(100 * (ens - old) / len(a))
    L = ["# Temporal ensembling on the test layouts (exploratory)", "",
         "Same checkpoints, same 50 layouts, same starting states; only the execution rule differs. Held-out *red → right* only.", "",
         "| run | condition | seed | recorded (replan every 4) | ensembled | unsafe rollouts when ensembled |", "|---|---|---|---|---|---|"]
    L += [f"| {d} | {c} | {s} | {o}/{n} | {e}/{n} | {u}/{n} |" for d, c, s, o, e, n, u in rows]
    lite = [r for r in rows if r[0] == "lite"]
    if lite:
        o, e, n = sum(r[3] for r in lite), sum(r[4] for r in lite), sum(r[5] for r in lite)
        d = np.array([np.mean(v) for s, v in sorted(per_seed.items()) if len(v) == len(CONDS)])
        L += ["", f"- Lite models finished: **{len(lite)}/20**. Recorded **{100*o/n:.1f}%** ({o}/{n}), ensembled **{100*e/n:.1f}%** ({e}/{n})."]
        L += [f"- Better on {sum(r[4] > r[3] for r in lite)} models, equal on {sum(r[4] == r[3] for r in lite)}, worse on {sum(r[4] < r[3] for r in lite)}."]
        if len(d) >= 2:
            p = np.mean([abs((d * np.array(sg)).mean()) >= abs(d.mean()) - 1e-9 for sg in itertools.product([1, -1], repeat=len(d))])
            L += [f"- Complete seeds: {len(d)}. Mean difference per seed {d.mean():+.1f} pp ({', '.join(f'{x:+.1f}' for x in d)}); exact sign-flip p = {p:.3f}."]
        L += ["", "| condition | recorded | ensembled |", "|---|---|---|"]
        for c in CONDS:
            rr = [r for r in lite if r[1] == c]
            if rr:
                n = sum(r[5] for r in rr)
                L.append(f"| {c} | {100*sum(r[3] for r in rr)/n:.1f}% | {100*sum(r[4] for r in rr)/n:.1f}% |")
    text = "\n".join(L) + "\n"
    open("results/ENSEMBLE.md", "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
