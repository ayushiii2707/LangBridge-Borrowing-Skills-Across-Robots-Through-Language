import importlib.util, pathlib, sys

spec = importlib.util.spec_from_file_location("analyze", pathlib.Path(__file__).parents[1] / "scripts" / "analyze.py")
an = importlib.util.module_from_spec(spec); spec.loader.exec_module(an)


def row(success, primary, held=True):
    return dict(success=success, primary="success" if success else primary, is_heldout=held)


def test_cell_stats_separates_motor_from_grounding():
    rows = [row(True, None)] * 3 + [row(False, "no_grasp")] * 4 + [row(False, "wrong_object")] * 2 + [row(False, "wrong_tray")]
    st = an.cell_stats(rows)
    assert (st["succ"], st["motor"], st["ground"], st["n"]) == (3, 4, 3, 10)


def test_seen_rows_do_not_leak_into_heldout_counts():
    rows = [row(True, None, held=False)] * 5 + [row(False, "no_grasp", held=True)]
    st = an.cell_stats(rows)
    assert st["n"] == 1 and st["succ"] == 0 and st["seen_succ"] == 5


def test_wilson_bounds():
    lo, hi = an.wilson(0, 50)
    assert lo == 0 or lo < 1e-9
    assert 0 < hi < 0.1
    lo, hi = an.wilson(25, 50)
    assert lo < 0.5 < hi
