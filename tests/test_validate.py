import importlib.util, json, pathlib

spec = importlib.util.spec_from_file_location("va", pathlib.Path(__file__).parents[1] / "scripts" / "validate_artifacts.py")
va = importlib.util.module_from_spec(spec); spec.loader.exec_module(va)


def tree(tmp, cells, logs, contrasts=None):
    (tmp / "results/rollouts").mkdir(parents=True)
    (tmp / "dashboard").mkdir()
    (tmp / "data/manifests").mkdir(parents=True)
    for n in logs:
        (tmp / "results/rollouts" / n).write_text('{"is_heldout": true, "success": false}\n')
    (tmp / "dashboard/data.js").write_text("window.DATA = " + json.dumps(dict(cells=cells, contrasts=contrasts or {}, media={})) + ";\n")
    va.ROOT, va.MANIFEST = tmp, tmp / "results/rollouts/MANIFEST.sha256"


def run(capsys):
    va.main()
    return capsys.readouterr().out


def test_number_without_a_log_is_rejected(tmp_path, capsys):
    cell = dict(held=0, held_n=50, seen=0, seen_n=150)
    tree(tmp_path, {"vision_only/17": cell}, [])
    assert "vision_only/17 but its rollout log is not in the repository" in run(capsys)


def test_contrast_against_a_condition_with_no_cells_is_rejected(tmp_path, capsys):
    tree(tmp_path, {}, [], contrasts={"vision_only": dict(diff=32)})
    assert "contrast against vision_only has no underlying cells" in run(capsys)


def test_modified_or_unrecorded_log_is_rejected(tmp_path, capsys):
    name = "test_Sawyer_red-right_b0_sawyer_only_s17.jsonl"
    tree(tmp_path, {}, [name])
    assert "not in MANIFEST.sha256" in run(capsys)
    import sys
    sys.argv.append("--write-manifest"); va.main(); sys.argv.remove("--write-manifest")
    (tmp_path / "results/rollouts" / name).write_text('{"is_heldout": true, "success": true}\n')
    assert "changed since it was recorded" in run(capsys)
    sys.argv.append("--write-manifest"); assert va.main() == 1; sys.argv.remove("--write-manifest")   # cannot re-certify an edit
    capsys.readouterr()
    assert "changed since it was recorded" in run(capsys)
