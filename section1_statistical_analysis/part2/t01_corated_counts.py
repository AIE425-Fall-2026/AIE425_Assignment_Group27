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
    tgt = targets["userId"].tolist()
    rm = RatingMatrix(train)
    t = rm.rows(tgt)
    co = (rm.M[t] @ rm.M.T).toarray()                    # all intersections at once
    rows = []
    for k, u in enumerate(tgt):
        co[k, t[k]] = 0                                   # remove the target itself
        cand = np.nonzero(co[k] > 0)[0]                   # eligible candidates
        rows.append(pd.DataFrame({"target_user": u, "candidate_user": rm.users[cand],
                                  "co_rated_count": co[k, cand].astype(int)}))
    table = pd.concat(rows, ignore_index=True)
    os.makedirs(OUT, exist_ok=True)
    table.to_csv(os.path.join(OUT, "t01_corated_counts.csv"), index=False)

    g = targets.set_index("userId")
    s = table.groupby("target_user")["co_rated_count"].agg(
        n_eligible_candidates="count", min="min", median="median", mean="mean", max="max")
    s.insert(0, "activity_group", g.loc[s.index, "activity_group"].values)
    s.insert(1, "n_train_ratings", g.loc[s.index, "n_train"].values)
    s = s.sort_values(["activity_group", "n_train_ratings"])
    s.to_csv(os.path.join(OUT, "t01_corated_summary.csv"))
    print(s.round(2).to_string())
    print("\nTotal (target, candidate) pairs:", len(table))
    print("Pairs with co-rated count == 1:", int((table.co_rated_count == 1).sum()))
    print("Pairs with co-rated count <= 5:", int((table.co_rated_count <= 5).sum()))
