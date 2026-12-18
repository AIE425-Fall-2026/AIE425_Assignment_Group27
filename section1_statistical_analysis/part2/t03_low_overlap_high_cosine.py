#omar fakka
#222200019


import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from utils.data_loader import prepare, RES
from utils.similarity import RatingMatrix, common_items

OUT = os.path.join(RES, "section1")
SEED = 425

if __name__ == "__main__":
    train, test, targets = prepare()
    rm = RatingMatrix(train)
    df = pd.read_csv(os.path.join(OUT, "t02_all_pairs_cosine.csv"))
    max_co = df.groupby("target_user")["co_rated_count"].max()
    ok_targets = max_co.index[max_co >= 40]
    cand = df[df.co_rated_count.between(2, 5) & (df.raw_cosine >= 0.99)
              & df.target_user.isin(ok_targets)]
    print("candidate low-overlap/high-cosine pairs:", len(cand))
    cand = cand.iloc[np.random.RandomState(SEED).permutation(len(cand))]
    sel = cand.drop_duplicates("target_user").head(5).copy()

    desc = []
    for _, r in sel.iterrows():
        ci = common_items(rm, int(r.target_user), int(r.candidate_user))
        desc.append(("items=" + str([c[0] for c in ci]),
                     "target_ratings=" + str([c[1] for c in ci]),
                     "candidate_ratings=" + str([c[2] for c in ci])))
    sel["common_items"], sel["target_ratings"], sel["candidate_ratings"] = zip(*desc)
    sel.to_csv(os.path.join(OUT, "t03_low_overlap_high_cosine.csv"), index=False)
    print(sel.to_string(index=False))
    print("\nAmong ALL pairs with 2<=co<=5:", int(df.co_rated_count.between(2, 5).sum()),
          "| with cosine>=0.99:", int((df.co_rated_count.between(2, 5) & (df.raw_cosine >= .99)).sum()))
