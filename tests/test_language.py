from xemb import language as lg


def test_test_wordings_never_appear_in_training():
    train = {t for ts in lg.TRAIN_PHRASINGS.values() for t in ts}
    test = {t for ts in lg.TEST_PHRASINGS.values() for t in ts}
    assert not (train & test)


def test_every_instruction_has_both_splits_and_names_its_object_and_tray():
    from xemb.tasks import COMBOS
    for i, (c, t) in enumerate(COMBOS):
        for ts in (lg.TRAIN_PHRASINGS[i], lg.TEST_PHRASINGS[i]):
            assert ts and all(c in x and t in x for x in ts)
