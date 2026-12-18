#omar fakka
#222200019

import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from utils.data_loader import RES

OUT = os.path.join(RES, "section1")

if __name__ == "__main__":
    df = pd.read_csv(os.path.join(OUT, "t05_all_pairs_metrics.csv"))
    sel = pd.read_csv(os.path.join(OUT, "t05_jaccard_selected_pairs.csv"))
    low, high = df.co_rated_count <= 5, df.co_rated_count >= 50
    mid = ~(low | high)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(df.co_rated_count[mid], df.raw_cosine[mid], s=4, c="grey", alpha=.25, label=f"Mid overlap (6-49), n={mid.sum():,}")
    ax.scatter(df.co_rated_count[low], df.raw_cosine[low], s=4, c="red", alpha=.25, label=f"Low overlap (<=5), n={low.sum():,}")
    ax.scatter(df.co_rated_count[high], df.raw_cosine[high], s=6, c="blue", alpha=.4, label=f"High overlap (>=50), n={high.sum():,}")
    ax.scatter(sel.co_rated_count, sel.raw_cosine, s=90, facecolors="none", edgecolors="black",
               linewidths=1.5, label="Pairs selected in Tasks 3-4")
    ax.set_xscale("log")
    ax.set_xlabel("Number of co-rated items (log scale)")
    ax.set_ylabel("Raw cosine similarity (co-rated items)")
    ax.set_title("Raw cosine similarity vs. number of co-rated items\n(30 target users x all eligible candidates, MovieLens 1M training set)")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "t06_cosine_vs_corated.png"), dpi=200)

    bins = pd.cut(df.co_rated_count, [0, 1, 5, 10, 20, 50, 100, 1000])
    b = df.groupby(bins, observed=True)["raw_cosine"].agg(
        n_pairs="count", mean="mean", std="std", min="min", max="max",
        pct_ge_099=lambda s: (s >= .99).mean() * 100)
    b.to_csv(os.path.join(OUT, "t06_binned_stats.csv"))
    r = np.corrcoef(np.log(df.co_rated_count), df.raw_cosine)[0, 1]
    txt = [
        "Interpretation of Figure t06_cosine_vs_corated.png",
        f"- Pearson correlation between log(co-rated count) and raw cosine = {r:.3f}.",
        f"- Spread (std) of cosine falls from {b['std'].iloc[1]:.3f} (2-5 common items) to {b['std'].iloc[-1]:.3f} (>100 common items):"
        " the scatter is a funnel; with few common items cosine can take almost any value (0.38 to 1.0).",
        f"- {b['pct_ge_099'].iloc[1]:.1f}% of 2-5-overlap pairs reach cosine >= 0.99, but only {(df.raw_cosine[high] >= .99).mean()*100:.2f}% of pairs with >= 50 common items do.",
        "- All co = 1 pairs sit exactly at cosine = 1.0 (left edge of the plot): the highest similarities in the dataset are the least reliable.",
        "- Large-overlap pairs concentrate lower (about 0.94) with small spread, i.e. they are the statistically trustworthy estimates, "
        "but they never look as 'similar' as the lucky small-overlap pairs.",
        "Consequence: ranking neighbours by raw cosine alone favours users with tiny overlap. Significance weighting / discounting is needed."]
    open(os.path.join(OUT, "t06_interpretation.txt"), "w").write("\n".join(txt))
    print(b.round(4).to_string()); print(); print("\n".join(txt))
