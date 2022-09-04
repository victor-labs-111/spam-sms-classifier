from utils import group_split, load_data


def test_groups_dont_overlap():
    df, _ = load_data()
    train, val, test = group_split(df)
    assert len(set(train.group) & set(val.group)) == 0
    assert len(set(train.group) & set(test.group)) == 0
    assert len(set(val.group) & set(test.group)) == 0
    assert len(train) + len(val) + len(test) == len(df)


def test_split_sizes():
    df, _ = load_data()
    train, val, test = group_split(df)
    assert 0.55 < len(train) / len(df) < 0.65
    assert test.spam.sum() > 100
