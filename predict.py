import json
import pickle
import sys

# made up examples, not real msgs
examples = [
    "hey are you coming to the lab tomorrow?",
    "WINNER! You have been selected for a cash prize of 5000. Call 09000000000 now to claim",
    "amma said dinner at 8, come early",
    "Your mobile no. has won a free trip. txt YES to 80000",
    "can you share the DBMS notes pls",
    "Get 50% off on all ringtones this week. Reply STOP to unsubscribe",
    "ok will call you after the placement talk",
]

msgs = sys.argv[1:] if len(sys.argv) > 1 else examples

model = pickle.load(open("model.pkl", "rb"))
thr = json.load(open("outputs/threshold.json"))["threshold"]

for m, p in zip(msgs, model.predict_proba(msgs)[:, 1]):
    print(f"{p:.3f}  {'SPAM' if p >= thr else 'ok  '}  {m}")
