import numpy as np

from utils import false_alarms_per_1000, keyword_rule, load_data, make_group_id, pick_threshold


def test_load_data():
    df, bad = load_data()
    assert len(df) == 5574
    assert bad == 0
    assert (df.label == "spam").sum() == 747


def test_false_alarms():
    assert false_alarms_per_1000(3, 597) == 5.0
    assert false_alarms_per_1000(0, 50) == 0.0
    assert false_alarms_per_1000(0, 0) is None


def test_group_id():
    assert make_group_id("Call 09000000001 NOW!") == make_group_id("call 09000000002 now")
    assert make_group_id("hi") != make_group_id("hello")


def test_keyword_rule():
    assert keyword_rule("You WIN a prize") == 1
    assert keyword_rule("see you at 5") == 0


def test_pick_threshold():
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.7, 0.6, 0.8, 0.9])
    # from 0.71 up to 0.80 only the 2 spam at 0.8 and 0.9 are blocked, a tie goes to the higher one
    assert pick_threshold(y, p, 0.99) == 0.8
