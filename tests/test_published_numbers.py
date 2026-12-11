"""Hand-written percentages in the README and the results page must follow from the rollout logs."""
import json, pathlib

ROOT = pathlib.Path(__file__).parents[1]


def pct(runs, cond, seeds):
    rows = [json.loads(l) for run in runs for s in seeds[run]
            for l in open(ROOT / f"results/rollouts/test_Sawyer_{run}red-right_b0_{cond}_s{s}.jsonl")]
    held = [r for r in rows if r["is_heldout"]]
    return f"{100 * sum(r['success'] for r in held) / len(held):.1f}%"


SEEDS = {"": [17, 29, 43], "lite_": [17, 29, 43, 61, 73]}


def test_lite_and_pooled_percentages():
    page, readme = (ROOT / "dashboard/index.html").read_text(), (ROOT / "README.md").read_text()
    for cond in ("sawyer_only", "joint_correct", "joint_shuffled", "joint_swap_dest"):
        v = pct(["lite_"], cond, SEEDS)
        assert v in page and v in readme, (cond, v)
    for cond in ("joint_correct", "joint_shuffled"):
        v = pct(["", "lite_"], cond, SEEDS)
        assert v in page and v in readme, (cond, v)
