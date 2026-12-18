#omar fakka
#222200019

import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from utils.data_loader import prepare, RES
from utils.similarity import RatingMatrix

OUT = os.path.join(RES, "section1")

if __name__ == "__main__":
    train, test, targets = prepare()
    rm = RatingMatrix(train)
    n_of = dict(zip(rm.users, rm.n_u.astype(int)))
    df = pd.read_csv(os.path.join(OUT, "t02_all_pairs_cosine.csv"))
    df["n_target"] = df.target_user.map(n_of)
    df["n_candidate"] = df.candidate_user.map(n_of)
    df["union_size"] = df.n_target + df.n_candidate - df.co_rated_count
    df["jaccard"] = df.co_rated_count / df.union_size
    df.to_csv(os.path.join(OUT, "t05_all_pairs_metrics.csv"), index=False)

    t3 = pd.read_csv(os.path.join(OUT, "t03_low_overlap_high_cosine.csv"))[["target_user", "candidate_user"]]
    t4 = pd.read_csv(os.path.join(OUT, "t04_high_overlap_pairs.csv"))[["target_user", "candidate_user"]]
    t3["group"], t4["group"] = "low_overlap_high_cosine", "high_overlap"
    sel = pd.concat([t3, t4]).astype({"candidate_user": int})
    sel["target_user"] = sel["target_user"].astype(int)
    out = sel.merge(df, on=["target_user", "candidate_user"], how="left")
    out = out[["group", "target_user", "candidate_user", "n_target", "n_candidate",
               "co_rated_count", "union_size", "raw_cosine", "jaccard"]]
    out.to_csv(os.path.join(OUT, "t05_jaccard_selected_pairs.csv"), index=False)
    print(out.round(5).to_string(index=False))
    print("\nJaccard over all eligible pairs:")
    print(df.jaccard.describe().round(5).to_string())
    print("\nMean Jaccard by group:")
    print(out.groupby("group")[["raw_cosine", "jaccard"]].mean().round(5).to_string())
