import json
import os
import pickle

import pandas as pd
import pytest
from sklearn.feature_extraction.text import CountVectorizer

from utils import group_split, load_data, pick_threshold

ROOT = os.path.join(os.path.dirname(__file__), "..")


def test_vocab_only_has_train_words():
    df, _ = load_data()
    train, val, test = group_split(df)
    vec = CountVectorizer().fit(train.msg)
    tok = vec.build_analyzer()
    train_words = set(w for m in train.msg for w in tok(m))
    test_words = set(w for m in test.msg for w in tok(m))
    only_in_test = test_words - train_words
    assert len(only_in_test) > 0
    for w in only_in_test:
        assert w not in vec.vocabulary_


def test_saved_model_vocab():
    # same check on the actual model (only if train.py was run)
    path = os.path.join(ROOT, "model.pkl")
    if not os.path.exists(path):
        pytest.skip("run train.py first")
    model = pickle.load(open(path, "rb"))
    vocab = model.named_steps["vec"].vocabulary_
    df, _ = load_data()
    train, val, test = group_split(df)
    tok = model.named_steps["vec"].build_analyzer()
    train_words = set(w for m in train.msg for w in tok(m))
    for m in test.msg:
        for w in tok(m):
            if w not in train_words:
                assert w not in vocab


def test_threshold_from_saved_val_predictions():
    info = json.load(open(os.path.join(ROOT, "outputs", "threshold.json")))
    val = pd.read_csv(os.path.join(ROOT, "outputs", "val_predictions.csv"))
    t = pick_threshold(val.spam, val["p_" + info["model"]].values, info["min_precision"])
    assert t == info["threshold"]
