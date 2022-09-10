import json
import os
import pickle

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, classification_report  # noqa: F401
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from utils import group_split, keyword_rule, load_data, pick_threshold

MIN_PRECISION = 0.99

df, bad = load_data()
print("rows:", len(df), "bad lines:", bad)
train, val, test = group_split(df)
print("train/val/test:", len(train), len(val), len(test))
print("spam in each:", train.spam.sum(), val.spam.sum(), test.spam.sum())

# check that no group is in two splits
assert not set(train.group) & set(val.group)
assert not set(train.group) & set(test.group)
assert not set(val.group) & set(test.group)

# vectorizer inside the pipeline so it only learns words from train
nb = Pipeline([("vec", CountVectorizer()), ("clf", MultinomialNB())])
lr = Pipeline([("vec", TfidfVectorizer()), ("clf", LogisticRegression(C=10, max_iter=1000))])
# lr = Pipeline([("vec", TfidfVectorizer()), ("clf", LogisticRegression(max_iter=1000))])  # C=1, see notebook
# TODO try char n-grams

nb.fit(train.msg, train.spam)
lr.fit(train.msg, train.spam)

p_nb = nb.predict_proba(val.msg)[:, 1]
p_lr = lr.predict_proba(val.msg)[:, 1]

# only val for now. test is for the very end
# blocking a real msg is much worse than letting one spam through, so: the threshold with
# the best recall while at least 99% of the blocked val msgs are spam
results = {}
for name, p in [("nb", p_nb), ("lr", p_lr)]:
    t = pick_threshold(val.spam, p, MIN_PRECISION)
    pred = p >= t
    tp = int(np.sum(pred & (val.spam == 1)))
    fp = int(np.sum(pred & (val.spam == 0)))
    results[name] = {"threshold": t, "avg_precision": average_precision_score(val.spam, p),
                     "recall": tp / int(val.spam.sum()), "precision": tp / (tp + fp), "false_alarms": fp}
    print(name, results[name])
    # print(classification_report(val.spam, pred.astype(int), digits=3))

rule = val.msg.apply(keyword_rule)
tp = int(((rule == 1) & (val.spam == 1)).sum())
fp = int(((rule == 1) & (val.spam == 0)).sum())
results["keyword_rule"] = {"recall": tp / int(val.spam.sum()), "precision": tp / (tp + fp), "false_alarms": fp}
print("keyword rule", results["keyword_rule"])

# model with the best recall at the precision target
best = max(["nb", "lr"], key=lambda n: results[n]["recall"])
print("using", best)
model = nb if best == "nb" else lr

os.makedirs("outputs", exist_ok=True)
with open("outputs/val_results.json", "w") as f:
    json.dump(results, f, indent=2)
with open("outputs/threshold.json", "w") as f:
    json.dump({"model": best, "threshold": results[best]["threshold"], "min_precision": MIN_PRECISION}, f, indent=2)
pd.DataFrame({"row": val.index, "spam": val.spam, "p_nb": p_nb, "p_lr": p_lr}).to_csv(
    "outputs/val_predictions.csv", index=False)
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)
