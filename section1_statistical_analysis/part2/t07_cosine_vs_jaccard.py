#omar fakka
#222200019


import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, pearsonr
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from utils.data_loader import RES

OUT = os.path.join(RES, "section1")

if __name__ == "__main__":
    df = pd.read_csv(os.path.join(OUT, "t05_all_pairs_metrics.csv"))
    j90 = df.jaccard.quantile(0.90)
    df["high_cos"] = df.raw_cosine >= 0.99
    df["high_jac"] = df.jaccard >= j90
    ct = pd.crosstab(df.high_cos, df.high_jac)
    ct.index = ["cos<0.99", "cos>=0.99"]; ct.columns = ["Jaccard<P90", "Jaccard>=P90"]
    ct.to_csv(os.path.join(OUT, "t07_contingency.csv"))
    p_j_given_c = df.high_jac[df.high_cos].mean() * 100
    p_c_given_j = df.high_cos[df.high_jac].mean() * 100
    base_j, base_c = df.high_jac.mean() * 100, df.high_cos.mean() * 100
    pr = pearsonr(df.raw_cosine, df.jaccard)[0]
    sp = spearmanr(df.raw_cosine, df.jaccard)[0]

    ex1 = df[df.high_cos].sort_values(["jaccard"]).head(5)
    ex2 = df[df.high_jac].sort_values("raw_cosine").head(5)
    ex = pd.concat([ex1.assign(case="high cosine, lowest Jaccard"),
                    ex2.assign(case="high Jaccard (>=P90), lowest cosine")])
    ex = ex[["case", "target_user", "candidate_user", "co_rated_count", "n_target", "n_candidate",
             "raw_cosine", "jaccard"]]
    ex.to_csv(os.path.join(OUT, "t07_examples.csv"), index=False)

    fig, ax = plt.subplots(figsize=(8, 6))
    sc = ax.scatter(df.jaccard, df.raw_cosine, s=4, c=np.log10(df.co_rated_count), cmap="viridis", alpha=.4)
    ax.axhline(.99, color="r", ls="--", lw=1, label="cosine = 0.99")
    ax.axvline(j90, color="b", ls="--", lw=1, label=f"Jaccard P90 = {j90:.3f}")
    plt.colorbar(sc, label="log10(co-rated items)")
    ax.set_xlabel("Jaccard similarity of rated-item sets"); ax.set_ylabel("Raw cosine similarity")
    ax.set_title("Raw cosine vs. Jaccard similarity for all target/candidate pairs")
    ax.legend(); ax.grid(alpha=.3); fig.tight_layout()
    fig.savefig(os.path.join(OUT, "t07_cosine_vs_jaccard.png"), dpi=200)

    txt = [
        f"Jaccard P90 threshold = {j90:.4f}",
        f"Pearson(cosine, Jaccard) = {pr:.3f}; Spearman = {sp:.3f}",
        f"P(high Jaccard | high cosine) = {p_j_given_c:.2f}%  (baseline P(high Jaccard) = {base_j:.1f}%)",
        f"P(high cosine | high Jaccard) = {p_c_given_j:.2f}%  (baseline P(high cosine) = {base_c:.1f}%)",
        "Contingency table (pair counts):", ct.to_string(), "",
        "Interpretation: cosine (computed on rating values of the common items) and Jaccard (overlap of the rated-item sets) "
        "measure different things. High cosine does not imply high Jaccard "
        + ("(high-cosine pairs are even LESS likely than average to have high Jaccard)" if p_j_given_c < base_j else "") +
        "; the examples in t07_examples.csv show cosine = 1 with Jaccard about 0.01, and high-Jaccard pairs with unremarkable cosine."]
    open(os.path.join(OUT, "t07_interpretation.txt"), "w").write("\n".join(txt))
    print("\n".join(txt)); print(); print(ex.round(4).to_string(index=False))
