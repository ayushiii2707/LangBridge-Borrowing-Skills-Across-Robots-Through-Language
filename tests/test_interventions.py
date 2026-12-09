import numpy as np
import pytest

from xemb import interventions as iv

TRUE = np.repeat(np.arange(4), 25)  # 100 episodes, 25 per instruction


def test_swaps_are_involutions_and_never_correct():
    for fn in (iv.swap_dest, iv.swap_color):
        out = fn(TRUE)
        assert (out != TRUE).all()
        assert (fn(out) == TRUE).all()


def test_swap_dest_flips_only_the_tray():
    # indices: 0 red-left, 1 red-right, 2 blue-left, 3 blue-right
    assert list(iv.swap_dest([0, 1, 2, 3])) == [1, 0, 3, 2]
    assert list(iv.swap_color([0, 1, 2, 3])) == [2, 3, 0, 1]


def test_shuffle_preserves_label_multiset_and_is_deterministic():
    a, kept_a = iv.balanced_shuffle(TRUE, seed=1)
    b, _ = iv.balanced_shuffle(TRUE, seed=1)
    assert (a == b).all()
    assert sorted(a) == sorted(TRUE)
    assert kept_a == int((a == TRUE).sum())


def test_shuffle_does_not_depend_on_episode_order_of_labels_only_on_count():
    a, _ = iv.balanced_shuffle(np.arange(40) % 4, seed=7)
    assert np.bincount(a, minlength=4).tolist() == [10, 10, 10, 10]


def test_blank_and_correct():
    assert (iv.blank(TRUE) == iv.BLANK).all()
    assert (iv.correct(TRUE) == TRUE).all() and iv.correct(TRUE) is not TRUE


def test_apply_dispatch_and_unknown():
    lab, info = iv.apply("shuffled", TRUE)
    assert "unchanged" in info and len(lab) == len(TRUE)
    with pytest.raises(ValueError):
        iv.apply("nonsense", TRUE)
