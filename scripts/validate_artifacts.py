"""Verify that published dashboard evidence matches committed raw artifacts.

This is a fast, dependency-free integrity check. It deliberately does not
validate a model's scientific quality; it catches accidental divergence between
rollout logs, dashboard/data.js, manifests, and replay media.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_MANIFESTS = {
    "train_episodes.json": "96a0e825d555da06926002c9e6e2ff6f2d66e3d09f2a7d3304cbe5ae5387b5f6",
    "eval_layouts.json": "ded01bd7661a7bb9f0c776454c770222d32c79544f9d44c1aee9dec88ced43e8",
    "train_episodes_lite.json": "6b4d8cc78ae2015c27d275d0cdbe7acbfd14df1f49fd85b67c3f8718240cffdb",
    "eval_layouts_lite.json": "5d2552e0e01a37e2ef946f2ce9ff31333cf7d094bc8ace93a8ec0906f56c20d7",
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dashboard_data() -> dict:
    raw = (ROOT / "dashboard/data.js").read_text()
    prefix = "window.DATA = "
    if not raw.startswith(prefix) or not raw.rstrip().endswith(";"):
        raise ValueError("dashboard/data.js is not a window.DATA JSON assignment")
    return json.loads(raw[len(prefix):].rstrip().removesuffix(";"))


MANIFEST = ROOT / "results/rollouts/MANIFEST.sha256"


def rollout_hashes() -> dict[str, str]:
    return {p.name: sha(p) for p in sorted((ROOT / "results/rollouts").glob("*.jsonl"))}


def main() -> int:
    errors: list[str] = []
    if "--write-manifest" in sys.argv:
        # append-only: new logs get recorded, but an already recorded log that changed or vanished is not silently re-certified
        old = dict(line.split("  ", 1)[::-1] for line in MANIFEST.read_text().splitlines()) if MANIFEST.exists() else {}
        now = rollout_hashes()
        changed = sorted(n for n, h in old.items() if now.get(n) != h)
        if changed and "--force" not in sys.argv:
            print("refusing to re-record changed or missing logs (use --force deliberately):", *changed, sep="\n  - ")
            return 1
        MANIFEST.write_text("".join(f"{h}  {n}\n" for n, h in rollout_hashes().items()))
        print(f"wrote {MANIFEST.relative_to(ROOT)} ({len(rollout_hashes())} files)")
        return 0
    data = dashboard_data()
    # Every published rollout log must match its recorded hash, and no log may be unrecorded (and vice versa).
    recorded = dict(line.split("  ", 1)[::-1] for line in MANIFEST.read_text().splitlines()) if MANIFEST.exists() else {}
    actual = rollout_hashes()
    for name, h in actual.items():
        if name not in recorded:
            errors.append(f"rollout log not in MANIFEST.sha256: {name}")
        elif recorded[name] != h:
            errors.append(f"rollout log changed since it was recorded: {name}")
    for name in recorded:
        if name not in actual:
            errors.append(f"MANIFEST.sha256 lists a missing rollout log: {name}")
    # Integrity rule: no published number without its raw log.
    for key, cell in data["cells"].items():
        condition, seed = key.rsplit("/", 1)
        if cell is not None and f"test_Sawyer_red-right_b0_{condition}_s{seed}.jsonl" not in actual:
            errors.append(f"dashboard publishes {key} but its rollout log is not in the repository")
    for cond, c in (data.get("contrasts") or {}).items():
        if c is not None and not any(k.startswith(cond + "/") and v for k, v in data["cells"].items()):
            errors.append(f"dashboard contrast against {cond} has no underlying cells")
    for name, expected in EXPECTED_MANIFESTS.items():
        mpath = ROOT / "data/manifests" / name
        if not mpath.exists():
            errors.append(f"missing manifest: {name}")
        elif sha(mpath) != expected:
            errors.append(f"manifest hash mismatch: {name}")

    for path in sorted((ROOT / "results/rollouts").glob("test_Sawyer_red-right_b0_*.jsonl")):
        match = re.fullmatch(r"test_Sawyer_red-right_b0_(.+)_s(\d+)\.jsonl", path.name)
        if not match:
            continue
        condition, seed = match.groups()
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        held = [row for row in rows if row["is_heldout"]]
        seen = [row for row in rows if not row["is_heldout"]]
        got = data["cells"].get(f"{condition}/{seed}")
        expected = {
            "held": sum(bool(row["success"]) for row in held), "held_n": len(held),
            "seen": sum(bool(row["success"]) for row in seen), "seen_n": len(seen),
        }
        if got is None:
            errors.append(f"dashboard is missing cell {condition}/{seed}")
        elif any(got[key] != value for key, value in expected.items()):
            errors.append(f"dashboard counts disagree with {path.name}")

    for media, exists in data.get("media", {}).items():
        if exists and not (ROOT / "dashboard/media" / media).is_file():
            errors.append(f"missing replay media: {media}")

    if errors:
        print("Artifact validation failed:", *[f"  - {error}" for error in errors], sep="\n")
        return 1
    print("Artifact validation passed: manifests, dashboard counts, and replay media agree.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
