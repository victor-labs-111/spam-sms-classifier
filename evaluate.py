import json
import os
import pickle

import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, precision_recall_curve

from utils import false_alarms_per_1000, group_split, keyword_rule, load_data

os.makedirs("outputs", exist_ok=True)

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


def summary(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "precision": tp / (tp + fp) if tp + fp > 0 else None,
        "recall": tp / (tp + fn),
        "ham_blocked_per_1000": false_alarms_per_1000(fp, tn),
    }


results = {
    "model": info["model"],
    "threshold": thr,
    "test_size": len(test),
    "test_spam": int(y.sum()),
    "chosen_model": summary(y, pred),
    "keyword_rule": summary(y, test.msg.apply(keyword_rule).values),
    "always_ham": summary(y, np.zeros(len(y), dtype=int)),
    "avg_precision": average_precision_score(y, p),
}
for k in ["chosen_model", "keyword_rule", "always_ham"]:
    print(k, results[k])
print("confusion matrix (chosen model)")
print(confusion_matrix(y, pred))

# precision recall curve
prec, rec, _ = precision_recall_curve(y, p)
plt.figure(figsize=(6, 4.5))
plt.plot(rec, prec, label=f"{info['model']}, AP = {results['avg_precision']:.3f}")
m = results["chosen_model"]
plt.plot(m["recall"], m["precision"], "ro", label=f"threshold {thr}")
r = results["keyword_rule"]
plt.plot(r["recall"], r["precision"], "kx", markersize=9, label="keyword rule")
plt.xlabel("recall")
plt.ylabel("precision")
plt.title("test set")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("outputs/pr_curve.png")

# calibration. the threshold is on the probabilities so check if they mean anything
p_val = model.predict_proba(val.msg)[:, 1]
results["brier_val"] = brier_score_loss(val.spam, p_val)
results["brier_test"] = brier_score_loss(y, p)
print("brier val/test:", results["brier_val"], results["brier_test"])
plt.figure(figsize=(5, 5))
for name, yy, pp in [("val", val.spam, p_val), ("test", y, p)]:
    frac_pos, mean_pred = calibration_curve(yy, pp, n_bins=10)
    plt.plot(mean_pred, frac_pos, "o-", label=name)
plt.plot([0, 1], [0, 1], "k--", label="perfect")
plt.xlabel("predicted probability")
plt.ylabel("fraction of spam")
plt.legend()
plt.savefig("outputs/calibration.png")

with open("outputs/test_results.json", "w") as f:
    json.dump(results, f, indent=2)
