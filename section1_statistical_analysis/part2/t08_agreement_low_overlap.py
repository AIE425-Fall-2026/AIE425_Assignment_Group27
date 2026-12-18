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
    Rd = rm.R.toarray().astype(np.float32)
    Md = rm.M.toarray().astype(np.float32)
    df = pd.read_csv(os.path.join(OUT, "t05_all_pairs_metrics.csv"))

    mad = []
    for u, g in df.groupby("target_user", sort=False):
        k = rm.u_idx[u]
        both = Md[k] * Md                                       # co-rated mask (m x items)
        s = (np.abs(Rd[k] - Rd) * both).sum(axis=1)
        co = both.sum(axis=1)
        v_idx = g.candidate_user.map(rm.u_idx).to_numpy()
        mad.append(pd.Series(s[v_idx] / co[v_idx], index=g.index))
    df["mean_abs_diff"] = pd.concat(mad)
    df["overlap_coeff"] = df.co_rated_count / np.minimum(df.n_target, df.n_candidate)
    p25 = df.jaccard.quantile(.25)

    hit = df[(df.co_rated_count >= 3) & (df.mean_abs_diff <= 0.5) & (df.jaccard < p25)]
    hit = hit.sort_values(["mean_abs_diff", "co_rated_count"], ascending=[True, False])
    cols = ["target_user", "candidate_user", "co_rated_count", "n_target", "n_candidate",
            "mean_abs_diff", "raw_cosine", "jaccard", "overlap_coeff"]
    hit[cols].to_csv(os.path.join(OUT, "t08_agreement_low_overlap.csv"), index=False)

    agree = df[(df.co_rated_count >= 3) & (df.mean_abs_diff <= 0.5)]
    txt = [f"Jaccard P25 threshold = {p25:.4f}",
           f"Pairs with co>=3 and MAD<=0.5 (high agreement): {len(agree)}",
           f"  of which Jaccard < P25 (low relative overlap): {len(hit)} ({len(hit)/max(len(agree),1)*100:.1f}%)",
           f"  Mean Jaccard of these high-agreement pairs: {agree.jaccard.mean():.4f} vs all pairs {df.jaccard.mean():.4f}",
           "Top 10 examples (smallest MAD, then largest co):", hit[cols].head(10).round(4).to_string(index=False), "",
           "Interpretation: these pairs agree almost perfectly on the few items they both rated, but those items are a tiny "
           "fraction of what each user has rated (large union, small intersection). The agreement is therefore weak evidence "
           "about overall taste similarity: 'high agreement on common items' is not 'similar rating histories'."]
    open(os.path.join(OUT, "t08_interpretation.txt"), "w").write("\n".join(txt))
    print("\n".join(txt))
