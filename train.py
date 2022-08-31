import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, classification_report
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from utils import group_split, load_data, stem_words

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
nb = Pipeline([("vec", CountVectorizer(analyzer=stem_words)), ("clf", MultinomialNB())])
lr = Pipeline([("vec", TfidfVectorizer()), ("clf", LogisticRegression(max_iter=1000))])

nb.fit(train.msg, train.spam)
lr.fit(train.msg, train.spam)

p_nb = nb.predict_proba(val.msg)[:, 1]
p_lr = lr.predict_proba(val.msg)[:, 1]

# only val for now. test is for the very end
for name, p in [("nb", p_nb), ("lr", p_lr)]:
    print(name, "avg precision:", round(average_precision_score(val.spam, p), 4))
    print(classification_report(val.spam, (p >= 0.5).astype(int), digits=3))
