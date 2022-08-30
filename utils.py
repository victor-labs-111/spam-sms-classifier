import re

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

DATA_FILE = "dataset/SMSSpamCollection"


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
