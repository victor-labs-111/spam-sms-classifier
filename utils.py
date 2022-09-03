import re

import numpy as np
import pandas as pd
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import GroupShuffleSplit

DATA_FILE = "dataset/SMSSpamCollection"

SPAM_WORDS = ["free", "win", "prize", "claim", "urgent", "cash", "txt", "call now"]


def load_data(path=DATA_FILE):
    # reading line by line because pd.read_csv was giving 5572 rows instead of 5574
    # (some msgs have " in them and pandas treats it as a quote)
    rows = []
    bad = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 2 or parts[0] not in ("ham", "spam"):
                bad += 1
                continue
            rows.append(parts)
    df = pd.DataFrame(rows, columns=["label", "msg"])
    df["spam"] = (df.label == "spam").astype(int)
    return df, bad


def make_group_id(msg):
    # msgs that are the same apart from numbers / punctuation / case get the same id
    # (same spam sent to many people with different phone numbers)
    msg = msg.lower()
    msg = re.sub(r"[0-9]", "#", msg)
    msg = re.sub(r"[^a-z#\s]", " ", msg)
    return " ".join(msg.split())


def group_split(df, seed=1):
    """train 60 / val 20 / test 20, msgs with the same group id always stay together"""
    df = df.copy()
    df["group"] = df.msg.apply(make_group_id)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    rest_idx, test_idx = next(gss.split(df, groups=df.group))
    rest, test = df.iloc[rest_idx], df.iloc[test_idx]
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
    tr_idx, val_idx = next(gss2.split(rest, groups=rest.group))
    return rest.iloc[tr_idx], rest.iloc[val_idx], test


ps = PorterStemmer()
tokenize = CountVectorizer().build_analyzer()


def stem_words(msg):
    return [ps.stem(w) for w in tokenize(msg)]


def pick_threshold(y, probs, min_precision=0.99):
    # try thresholds 0.05, 0.06 ... 0.99 and keep the one with the best recall
    # where precision on the val set is still >= min_precision
    y = np.array(y)
    best_t, best_rec = None, -1
    for t in np.round(np.arange(0.05, 1.0, 0.01), 2):
        pred = probs >= t
        tp = np.sum(pred & (y == 1))
        fp = np.sum(pred & (y == 0))
        if tp + fp == 0:
            continue
        prec = tp / (tp + fp)
        rec = tp / np.sum(y == 1)
        if prec >= min_precision and rec >= best_rec:  # >= so a higher threshold wins a tie
            best_t, best_rec = float(t), rec
    return best_t


def keyword_rule(msg):
    m = msg.lower()
    if any(w in m for w in SPAM_WORDS):
        return 1
    if re.search(r"\d{5,}", m):  # long numbers = premium numbers / shortcodes
        return 1
    return 0


def false_alarms_per_1000(fp, tn):
    # out of 1000 ham msgs, how many would get blocked
    if fp + tn == 0:
        return None  # no ham at all
    return fp / (fp + tn) * 1000
