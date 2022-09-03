import json
import pickle

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix

from utils import false_alarms_per_1000, group_split, load_data

df, _ = load_data()
train, val, test = group_split(df)
y = test.spam.values

with open("model.pkl", "rb") as f:
    model = pickle.load(f)
with open("outputs/threshold.json") as f:
    info = json.load(f)
thr = info["threshold"]

p = model.predict_proba(test.msg)[:, 1]
pred = (p >= thr).astype(int)

tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
print("model:", info["model"], "threshold:", thr)
print("confusion matrix")
print(confusion_matrix(y, pred))
print("precision", tp / (tp + fp), "recall", tp / (tp + fn))
print("ham blocked per 1000 ham:", false_alarms_per_1000(fp, tn))
print("avg precision", average_precision_score(y, p))
print("spam in test:", np.sum(y))
