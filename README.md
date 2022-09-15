# spam-sms-classifier

SMS spam detection with simple ML (Naive Bayes / Logistic Regression) vs a keyword rule.

In my summer internship I worked on classifying support tickets, so I wanted to do a spam filter
properly on a public dataset. Main thing I cared about: **a real msg getting blocked is much worse
than one spam getting through** (OTPs, msgs from home etc.), so I don't use accuracy to compare.

## Dataset

[SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) from UCI
(Almeida et al., 2011). Original file + readme are in `dataset/`.

- 5574 msgs, 4827 ham / 747 spam (13.4% spam), 0 lines that couldn't be parsed
- english only. the ham is mostly from Singapore (NUS SMS Corpus) and the UK, the spam from a UK
  forum (Grumbletext) and the SMS Spam Corpus. numbers per source are in the dataset readme
- 403 exact duplicates. after removing numbers/punctuation there are 5103 unique msgs
  and none of them appears with both labels
- `pd.read_csv(..., sep="\t")` only gives 5572 rows because of `"` inside some msgs, so `utils.load_data`
  reads the file line by line

## How it works

- **Split**: msgs that are the same apart from numbers/punctuation/case get one group id
  (`utils.make_group_id`), and `GroupShuffleSplit` keeps a whole group in one split, so the same spam
  sent with different numbers can't be in train and test. 60% train / 20% val / 20% test.
- **Models**: CountVectorizer + Multinomial NB, and TF-IDF + Logistic Regression (C=10). The vectorizer is
  inside the sklearn Pipeline so it only learns words from the train msgs.
- **Threshold** (on val): the one with the best recall where at least 99% of the blocked msgs are
  really spam. The model with the better recall at that point is used.
- **Baselines**: the keyword rule (`utils.keyword_rule`) and "never block anything".

## Results

Validation (1128 msgs, 158 spam):

| | threshold | avg precision | recall | precision | ham blocked |
| --- | --- | --- | --- | --- | --- |
| nb | 0.86 | 0.9767 | 0.873 | 1.000 | 0 |
| lr | 0.39 | 0.9771 | 0.911 | 0.993 | 1 |
| keyword rule | - | - | 0.905 | 0.803 | 35 |

Test (1131 msgs, 146 spam) with **lr** at threshold **0.39**:

| | precision | recall | spam let through | ham blocked | ham blocked per 1000 ham |
| --- | --- | --- | --- | --- | --- |
| lr @ 0.39 | 0.978 | 0.897 | 15 | 3 | 3.0 |
| keyword rule | 0.766 | 0.897 | 15 | 40 | 40.6 |
| never block | - | 0.000 | 146 | 0 | 0.0 |

![pr curve](outputs/pr_curve.png)

Notes:
- the keyword rule gets similar recall but blocks 40 real msgs in the test set, the model 3.
- precision on test (0.978) is a bit below the 99% I tuned for on val. with only 134
  blocked msgs one or two mistakes already move it a lot.
- Naive Bayes would have blocked 0 real msgs on test but also let more spam through. I picked the
  model on val so I'm keeping LR, but it's close.
- I ran `evaluate.py` again after changing the model (C=10, no stemming), so the test set isn't
  100% untouched anymore.
- calibration (`outputs/calibration.png`): Brier score 0.0156 val / 0.0156 test.
  the probabilities are ok-ish, not something I would show to a user as "x% spam".
- random split vs group split (`notebooks/experiments.ipynb`): with a random split about 13% of the msgs in the test part have a near copy in train, but the avg precision didn't move in one direction over 3 seeds (sometimes higher, sometimes lower). so the repeats don't seem to inflate the score much on this data, the group split is still the safer way

## Run

```
pip install -r requirements.txt
python train.py
python evaluate.py
python predict.py
python predict.py "your message here"
pytest
```

```
$ python predict.py
0.011  ok    hey are you coming to the lab tomorrow?
0.995  SPAM  WINNER! You have been selected for a cash prize of 5000. Call 09000000000 now to claim
0.003  ok    amma said dinner at 8, come early
0.988  SPAM  Your mobile no. has won a free trip. txt YES to 80000
0.004  ok    can you share the DBMS notes pls
0.946  SPAM  Get 50% off on all ringtones this week. Reply STOP to unsubscribe
0.016  ok    ok will call you after the placement talk
```

## Limitations

These are old (2000s) UK / Singapore SMS in English. Spam in India now is mostly in Hindi/Tamil/
Hinglish and about bank/UPI/KYC/loan apps, so these numbers don't say anything about that. Also
the test set is small (146 spam), one bad split could change things.
