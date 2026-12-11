"""Seed-aware analysis of the held-out rollouts, written to results/ANALYSIS.md.

Why this exists. The original report resamples layouts only, so its intervals ignore how much a
trained model varies from seed to seed, and it counts every failure as one number. This module
(1) separates "wrong cube or tray" failures from the other failures (never grasped, dropped, timeout) and (2) reports
seed-level inference, not just layout-level. Methods follow published practice:
  * interquartile mean with a run bootstrap (Agarwal et al., "rliable", arXiv 2108.13264)
  * Holm (1979) step-down adjustment across the contrasts, as docs/PROTOCOL.md promises
  * first-grasped-object grounding, in the spirit of LIBERO-CF (arXiv 2602.17659), for logs that record it
  * SafeVLA-Bench safety metrics (arXiv 2606.00773), for logs that record them

Caveat: `wrong_object` in the rollout logs also fires when the other cube was merely moved more than 3 cm.

    python scripts/analyze.py [--heldout red-right] [--budget 0] [--out results/ANALYSIS.md]

Needs only numpy and scipy.
"""
import argparse, glob, json, os
from collections import defaultdict

import numpy as np
from scipy import stats

CONDS = ["sawyer_only", "sawyer_only_matched", "joint_correct", "joint_shuffled", "joint_swap_dest",
         "joint_swap_color", "joint_blank", "vision_only"]
MOTOR = {"no_grasp", "dropped", "timeout"}
GROUND = {"wrong_object", "wrong_tray"}
NB = 10000


def load(heldout, budget, data="v1", folder="results/rollouts"):
    """Rows keyed by (variant, seed). `variant` is the run's condition folder (e.g. joint_correct, joint_correct_p50,
    joint_correct_idtext); rollouts written before data v2 have no such field and fall back to `condition`."""
    rows = defaultdict(list)
    infix = "" if data == "v1" else f"{data}_"
    for f in sorted(glob.glob(f"{folder}/test_Sawyer_{infix}{heldout}_b{budget}_*.jsonl")):
        for line in open(f):
            r = json.loads(line)
            rows[(r.get("variant", r["condition"]), r["train_seed"])].append(r)
    return rows


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def cell_stats(rows):
    """Counts for one (condition, seed). held-out rollouts only unless stated."""
    ho = [r for r in rows if r["is_heldout"]]
    seen = [r for r in rows if not r["is_heldout"]]
    n = len(ho)
    succ = sum(r["success"] for r in ho)
    ground = sum((not r["success"]) and r["primary"] in GROUND for r in ho)
    motor = sum((not r["success"]) and r["primary"] in MOTOR for r in ho)
    s_succ = sum(r["success"] for r in seen)
    s_ground = sum((not r["success"]) and r["primary"] in GROUND for r in seen)
    return dict(n=n, succ=succ, ground=ground, motor=motor, seen_n=len(seen), seen_succ=s_succ, seen_ground=s_ground)


def hier_bootstrap(a_rows, b_rows, seeds, rng, key="success"):
    """Two-level paired bootstrap: resample training seeds, then layouts inside each drawn seed.
    With few seeds the interval is wide on purpose; it is the honest one."""
    def table(rows):
        t = defaultdict(dict)
        for r in rows:
            if r["is_heldout"]:
                t[r["train_seed"]][r["layout_id"]] = float(r[key] if key == "success" else r["primary"] in GROUND)
        return t
    A, B = table(a_rows), table(b_rows)
    seeds = [s for s in seeds if s in A and s in B]
    if len(seeds) < 2:
        return None
    lays = sorted(set.intersection(*[set(A[s]) & set(B[s]) for s in seeds]))
    a = np.array([[A[s][L] for L in lays] for s in seeds])
    b = np.array([[B[s][L] for L in lays] for s in seeds])
    pt = 100 * (a.mean() - b.mean())
    ds = []
    for _ in range(NB):
        si = rng.integers(0, len(seeds), len(seeds))
        li = rng.integers(0, len(lays), len(lays))
        ds.append(100 * (a[si][:, li].mean() - b[si][:, li].mean()))
    return pt, np.percentile(ds, 2.5), np.percentile(ds, 97.5), len(seeds), len(lays)


def holm(pvals):
    """Holm step-down adjusted p-values, in the input order."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty(len(p))
    out[order] = np.minimum(adj, 1.0)
    return out


def sign_flip_p(d):
    d = np.asarray(d, float)
    signs = np.array([[1 if (m >> i) & 1 else -1 for i in range(len(d))] for m in range(2 ** len(d))])
    return float(np.mean(np.abs((signs * d).mean(1)) >= abs(d.mean()) - 1e-9))


def iqm_ci(values, rng, nb=NB):
    """Interquartile mean over training runs and its 95% bootstrap interval."""
    v = np.asarray(values, float)
    draws = stats.trim_mean(v[rng.integers(0, len(v), (nb, len(v)))], 0.25, axis=1)
    return float(stats.trim_mean(v, 0.25)), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def grasped_target(rows):
    """(successes, rollouts in which the requested cube was grasped at least once), held-out only."""
    g = [r for r in rows if r["is_heldout"] and not r.get("no_grasp", False)]
    return sum(r["success"] for r in g), len(g)


def markers(data):
    tag = "RESULTS" if data == "v1" else f"RESULTS:{data}"
    return f"<!-- {tag}:START -->", f"<!-- {tag}:END -->"


def results_table(rows, conds):
    """The headline table embedded in the README. Only conditions with logged rollouts appear."""
    seeds_of = {c: sorted(s for (cc, s) in rows if cc == c) for c in conds}
    out = ["| Condition | seeds | success | wrong cube or tray | other failures | success once the requested cube was grasped |", "|---|---|---|---|---|---|"]
    for c in conds:
        t = defaultdict(int)
        for s in seeds_of[c]:
            for k, v in cell_stats(rows[(c, s)]).items():
                t[k] += v
        n = t["n"]
        k, g = grasped_target([r for s in seeds_of[c] for r in rows[(c, s)]])
        out.append(f"| `{c}` | {len(seeds_of[c])} | {100*t['succ']/n:.1f}% ({t['succ']}/{n}) | {100*t['ground']/n:.1f}% | {100*t['motor']/n:.1f}% | "
                   f"{100*k/g if g else float('nan'):.0f}% ({k}/{g}) |")
    return "\n".join(out)


def sync_readme(path, table, check, data="v1"):
    """Replace (or, with check=True, verify) the generated block between the markers. Returns True if in sync."""
    text = open(path).read()
    start, end = markers(data)
    s, e = text.index(start) + len(start), text.index(end)
    new = text[:s] + "\n" + table + "\n" + text[e:]
    if check:
        return new == text
    open(path, "w").write(new)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heldout", default="red-right")
    ap.add_argument("--budget", type=int, default=0)
    ap.add_argument("--data", default="v1", choices=["v1", "lite", "v2"])
    ap.add_argument("--folder", default="results/rollouts", help="e.g. results/aux_rollouts for wording-test evaluations")
    ap.add_argument("--out", default="results/ANALYSIS.md")
    ap.add_argument("--readme", default=None, help="README to sync the generated results table into")
    ap.add_argument("--check-readme", action="store_true", help="exit 1 if the README table does not match the rollout logs")
    a = ap.parse_args()
    rows = load(a.heldout, a.budget, a.data, a.folder)
    seen_variants = {k[0] for k in rows}
    conds = [c for c in CONDS if c in seen_variants] + sorted(seen_variants - set(CONDS))
    seeds_of = {c: sorted(s for (cc, s) in rows if cc == c) for c in conds}
    if a.readme or a.check_readme:
        path = a.readme or "README.md"
        ok = sync_readme(path, results_table(rows, conds), a.check_readme, a.data)
        if a.check_readme:
            print("README results table matches the rollout logs" if ok else "README results table is out of sync with results/rollouts; run: python scripts/analyze.py --readme README.md")
            raise SystemExit(0 if ok else 1)
        print("README results table updated")
        return
    rng = np.random.default_rng(0)
    L = []
    P = L.append
    P(f"# Seed-aware analysis (held-out {a.heldout.replace('-', ' → ')}, {a.budget} target demos)\n")
    P("Generated by `scripts/analyze.py` from `results/rollouts/`. Every cell is k/n with a Wilson 95% interval.\n")

    P("## 1. Success versus failure type, held-out cell\n")
    P("*Grounding* = the other cube was grasped, ended in a tray or **moved more than 3 cm**, or the requested cube went to the wrong tray. "
      "*Motor* = never grasped, dropped or timed out. A bump therefore counts as grounding: the two are not cleanly separated in these logs.\n")
    P("| Condition | seed | success | grounding errors | motor errors |\n|---|---|---|---|---|")
    pooled = {}
    for c in conds:
        tot = defaultdict(int)
        for s in seeds_of[c]:
            st = cell_stats(rows[(c, s)])
            for k, v in st.items():
                tot[k] += v
            lo, hi = wilson(st["succ"], st["n"])
            P(f"| {c} | {s} | {st['succ']}/{st['n']} ({100*lo:.0f}–{100*hi:.0f}%) | {st['ground']}/{st['n']} | {st['motor']}/{st['n']} |")
        pooled[c] = dict(tot)
    P("")
    P("### Pooled over seeds\n")
    P("| Condition | seeds | held-out success | grounding-error rate | motor-error rate | success once the requested cube was grasped | seen-task grounding-error rate |\n|---|---|---|---|---|---|---|")
    for c in conds:
        t = pooled[c]
        n = t["n"]
        k, g = grasped_target([r for s in seeds_of[c] for r in rows[(c, s)]])
        cond_acc = k / g if g else float("nan")
        P(f"| {c} | {len(seeds_of[c])} | {100*t['succ']/n:.1f}% | {100*t['ground']/n:.1f}% | {100*t['motor']/n:.1f}% | "
          f"{100*cond_acc:.0f}% ({k}/{g}) | {(str(round(100*t['seen_ground']/t['seen_n'], 1)) + '%') if t['seen_n'] else 'n/a'} |")
    P("")
    P("### Interquartile mean over seeds (rliable)\n")
    P("| Condition | seeds | held-out success IQM [95% CI] |\n|---|---|---|")
    for c in conds:
        v = [100 * cell_stats(rows[(c, s)])["succ"] / cell_stats(rows[(c, s)])["n"] for s in seeds_of[c]]
        m, lo, hi = iqm_ci(v, rng)
        P(f"| {c} | {len(v)} | {m:.1f}% [{lo:.1f}, {hi:.1f}] |")
    P("")

    P("## 2. Seed-level contrasts (the unit of replication is the trained model)\n")
    ref = "joint_correct"
    P("| joint_correct − X | per-seed diff (pp) | mean | paired t (df=k−1) | exact sign-flip p | hierarchical-bootstrap 95% CI (seeds and layouts) |\n|---|---|---|---|---|---|")
    for c in conds:
        if c == ref or ref not in seeds_of:
            continue
        shared = sorted(set(seeds_of[ref]) & set(seeds_of[c]))
        if len(shared) < 2:
            P(f"| {c} | seeds shared: {len(shared)} | not enough seeds | | | |")
            continue
        d = np.array([100 * (cell_stats(rows[(ref, s)])["succ"] / cell_stats(rows[(ref, s)])["n"]
                             - cell_stats(rows[(c, s)])["succ"] / cell_stats(rows[(c, s)])["n"]) for s in shared])
        t = stats.ttest_1samp(d, 0.0)
        p_flip = sign_flip_p(d)
        bs = hier_bootstrap([r for s in shared for r in rows[(ref, s)]], [r for s in shared for r in rows[(c, s)]], shared, rng)
        ci = f"{bs[0]:+.1f} [{bs[1]:+.1f}, {bs[2]:+.1f}]" if bs else "n/a"
        P(f"| {c} | {', '.join(f'{x:+.0f}' for x in d)} | {d.mean():+.1f} | t={t.statistic:.2f}, p={t.pvalue:.3f} | {p_flip:.3f} | {ci} |")
    P("")
    P(f"With k seeds the smallest attainable exact sign-flip p is 2/2^k (k=3: 0.25; k=8: 0.0078). "
      "Three seeds therefore cannot reach p<0.05 by any non-parametric test, whatever the effect size.\n")

    P("## 3. Registered endpoint: grounding-error rate, with Holm adjustment\n")
    P("| X − joint_correct | per-seed diff (pp) | mean | exact sign-flip p | Holm-adjusted p |\n|---|---|---|---|---|")
    fam = []
    for c in conds:
        shared = sorted(set(seeds_of.get(ref, [])) & set(seeds_of[c]))
        if c == ref or len(shared) < 2:
            continue
        d = [100 * (cell_stats(rows[(c, s)])["ground"] / cell_stats(rows[(c, s)])["n"]
                    - cell_stats(rows[(ref, s)])["ground"] / cell_stats(rows[(ref, s)])["n"]) for s in shared]
        fam.append((c, d, sign_flip_p(d)))
    for (c, d, p), q in zip(fam, holm([f[2] for f in fam]) if fam else []):
        P(f"| {c} | {', '.join(f'{x:+.0f}' for x in d)} | {np.mean(d):+.1f} | {p:.3f} | {q:.3f} |")
    P("")
    new = [r for v in rows.values() for r in v if "safe" in r]
    P("## 4. Instruction grounding by first grasped cube, and safety\n")
    if not new:
        P("These rollout logs predate both measurements (no `first_grasped`, no safety signals), and neither can be reconstructed from them.\n")
    else:
        P("| Condition | first grasp was the requested cube | safe rollouts | success but unsafe | mean violation severity |\n|---|---|---|---|---|")
        for c in conds:
            rr = [r for s in seeds_of[c] for r in rows[(c, s)] if "safe" in r and r["is_heldout"]]
            if rr:
                g = [r for r in rr if r["first_grasped"]]
                P(f"| {c} | {sum(r['first_grasped'] == r['color'] for r in g)}/{len(g)} | {sum(r['safe'] for r in rr)}/{len(rr)} | "
                  f"{sum(r['sbu'] for r in rr)}/{len(rr)} | {np.mean([r['vsi'] for r in rr]):.3f} |")
        P("")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    open(a.out, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
