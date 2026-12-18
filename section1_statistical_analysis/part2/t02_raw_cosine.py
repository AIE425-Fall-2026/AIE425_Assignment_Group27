#omar fakka
#222200019


import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from utils.data_loader import prepare, RES
from utils.similarity import RatingMatrix, pair_stats

OUT = os.path.join(RES, "section1")

if __name__ == "__main__":
    train, test, targets = prepare()
    tgt = targets["userId"].tolist()
    rm = RatingMatrix(train)
    co, cos = pair_stats(rm, tgt)
    rows = []
    for k, u in enumerate(tgt):
        cand = np.nonzero(co[k] > 0)[0]
        rows.append(pd.DataFrame({"target_user": u, "candidate_user": rm.users[cand],
                                  "co_rated_count": co[k, cand].astype(int),
                                  "raw_cosine": cos[k, cand]}))
    df = pd.concat(rows, ignore_index=True)

    # sanity check against Task 1
    t1 = pd.read_csv(os.path.join(OUT, "t01_corated_counts.csv"))
    assert len(t1) == len(df) and (t1.co_rated_count.values == df.co_rated_count.values).all()
    assert df.raw_cosine.between(0, 1 + 1e-9).all() and df.raw_cosine.notna().all()
    df.to_csv(os.path.join(OUT, "t02_all_pairs_cosine.csv"), index=False)

    print("pairs:", len(df))
    print(df.raw_cosine.describe().round(4).to_string())
    print("\nco = 1 pairs:", int((df.co_rated_count == 1).sum()),
          "| of which cosine == 1:", int(((df.co_rated_count == 1) & (df.raw_cosine > 1 - 1e-9)).sum()))
    print("cosine >= 0.95:", int((df.raw_cosine >= 0.95).sum()))
    print(df.groupby(pd.cut(df.co_rated_count, [0, 1, 5, 10, 20, 50, 100, 1000]))["raw_cosine"]
          .agg(["count", "mean", "std", "min"]).round(4).to_string())
