#omar fakka
#222200019


import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from utils.data_loader import RES

OUT = os.path.join(RES, "section1")

if __name__ == "__main__":
    df = pd.read_csv(os.path.join(OUT, "t02_all_pairs_cosine.csv"))
    t3 = pd.read_csv(os.path.join(OUT, "t03_low_overlap_high_cosine.csv"))
    rows = []
    for u in t3.target_user:
        sub = df[df.target_user == u]
        rows.append(sub.loc[sub.co_rated_count.idxmax()])
    hi = pd.DataFrame(rows).reset_index(drop=True)
    hi["co_rated_count"] = hi["co_rated_count"].astype(int)
    hi.to_csv(os.path.join(OUT, "t04_high_overlap_pairs.csv"), index=False)

    comp = pd.DataFrame({
        "target_user": t3.target_user.values,
        "low_candidate": t3.candidate_user.values, "low_co": t3.co_rated_count.values,
        "low_cosine": t3.raw_cosine.values,
        "high_candidate": hi.candidate_user.astype(int).values, "high_co": hi.co_rated_count.values,
        "high_cosine": hi.raw_cosine.values})
    comp["cosine_difference(low-high)"] = comp.low_cosine - comp.high_cosine
    comp.to_csv(os.path.join(OUT, "t04_comparison.csv"), index=False)
    print(comp.round(4).to_string(index=False))
    big = df[df.co_rated_count >= 50]
    print(f"\nAll {len(big)} pairs with co>=50: mean cosine={big.raw_cosine.mean():.4f}, "
          f"std={big.raw_cosine.std():.4f}, max={big.raw_cosine.max():.4f}, "
          f"share with cosine>=0.99: {(big.raw_cosine >= .99).mean()*100:.2f}%")
    small = df[df.co_rated_count.between(2, 5)]
    print(f"All {len(small)} pairs with 2<=co<=5: mean={small.raw_cosine.mean():.4f}, "
          f"std={small.raw_cosine.std():.4f}, share with cosine>=0.99: {(small.raw_cosine >= .99).mean()*100:.2f}%")
    print(f"Mean cosine of the 5 low-overlap pairs {comp.low_cosine.mean():.4f} vs "
          f"5 high-overlap pairs {comp.high_cosine.mean():.4f}")
