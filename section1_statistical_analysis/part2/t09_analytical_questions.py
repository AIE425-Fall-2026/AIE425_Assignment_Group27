#omar fakka
#222200019


import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from utils.data_loader import prepare, RES
from utils.similarity import RatingMatrix, common_items

OUT = os.path.join(RES, "section1")
SEED = 425


def cos_on(a, b):
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


if __name__ == "__main__":
    train, test, targets = prepare()
    rm = RatingMatrix(train)
    df = pd.read_csv(os.path.join(OUT, "t05_all_pairs_metrics.csv"))
    md = []

    # ------------------------------------------------------------------ Q1.4
    # Cauchy-Schwarz: cos = 1  <=>  r_u|C = lambda * r_v|C (lambda>0), C = I_u ∩ I_v.
    # Jaccard = |C| / (|I_u| + |I_v| - |C|) does not depend on rating values and -> 0 when |I_v| grows.
    a, b = np.array([4., 4.]), np.array([5., 5.])
    j_toy = 2 / (2 + 100 - 2)
    ex = df[(df.raw_cosine > 1 - 1e-9) & (df.co_rated_count >= 2)].sort_values("jaccard").head(5)
    ex.to_csv(os.path.join(OUT, "t09_q14_data_examples.csv"), index=False)
    md += ["# Q1.4  Can cosine = 1 and Jaccard be very low?", "**Yes.**",
           "Let C = I_u ∩ I_v and a = r_u|C, b = r_v|C. Cosine over the co-rated items equals 1 iff a = λ·b with λ > 0 "
           "(equality case of Cauchy-Schwarz); it depends only on the DIRECTION of the rating vectors on C. "
           "Jaccard = |C| / (|I_u| + |I_v| - |C|) ignores rating values and shrinks as the histories grow.",
           f"Toy example: u rated items {{1,2}} with (4,4); v rated items 1,2 with (5,5) and 98 other items. "
           f"cos = (4·5+4·5)/(√32·√50) = {cos_on(a, b):.4f}; J = 2/(2+100-2) = {j_toy:.4f}. "
           "Letting |I_v| → ∞ gives J → 0 while cos stays 1.",
           "Real data (cosine = 1.0, co >= 2, smallest Jaccard):",
           ex[["target_user", "candidate_user", "co_rated_count", "n_target", "n_candidate",
               "raw_cosine", "jaccard"]].round(4).to_string(index=False),
           "Note: this relies on the co-rated-only convention. If missing ratings were treated as zeros in a full-vector cosine, "
           "the unshared items would lower the cosine (but missing != 0, which the assignment forbids).", ""]

    # ------------------------------------------------------------------ Q1.5
    # (a) A has 3 common ratings, B has 30: raw cosine vs shrinkage DS = min(co/beta,1)*cos (beta=30)
    lst = []
    for u, g in df.groupby("target_user"):
        A, B = g[g.co_rated_count == 3], g[g.co_rated_count == 30]
        if len(A) and len(B):
            a_ = A.loc[A.raw_cosine.idxmax()]; b_ = B.loc[B.raw_cosine.idxmax()]
            lst.append(dict(target_user=u, A=int(a_.candidate_user), cos_A=a_.raw_cosine,
                            B=int(b_.candidate_user), cos_B=b_.raw_cosine))
    q15 = pd.DataFrame(lst)
    q15["A_beats_B_on_raw_cosine"] = q15.cos_A > q15.cos_B
    q15["DS_A(beta=30)"] = q15.cos_A * 3 / 30
    q15["DS_B(beta=30)"] = q15.cos_B
    q15.to_csv(os.path.join(OUT, "t09_q15_A3_vs_B30.csv"), index=False)

    # (b) held-out evidence: how well does a candidate's rating predict the target's TEST rating?
    #     Pairs with cosine >= 0.99, grouped by overlap size. Similarity from train, evaluation on test.
    Rd = rm.R.toarray().astype(np.float32); Md = rm.M.toarray().astype(np.float32)
    tmat = np.zeros((len(targets), Rd.shape[1]), np.float32)
    for k, u in enumerate(targets.userId):
        tt = test[test.userId == u]
        tmat[k, [rm.i_idx[i] for i in tt.itemId]] = tt.rating.values
    pair_err = []
    for k, u in enumerate(targets.userId):
        g = df[df.target_user == u]
        v = g.candidate_user.map(rm.u_idx).to_numpy()
        tm = (tmat[k] > 0).astype(np.float32)
        msk = Md[v] * tm                                # candidate rated an item the target has in TEST
        err = (np.abs(tmat[k] - Rd[v]) * msk).sum(axis=1)
        n = msk.sum(axis=1)
        pair_err.append(pd.DataFrame({"idx": g.index, "abs_err_sum": err, "n_eval": n}))
    pe = pd.concat(pair_err).set_index("idx")
    d2 = df.join(pe)
    hc = d2[(d2.raw_cosine >= 0.99) & (d2.n_eval > 0)].copy()
    hc["overlap_group"] = pd.cut(hc.co_rated_count, [0, 5, 20, 1000], labels=["1-5", "6-20", ">20"])
    heldout = hc.groupby("overlap_group", observed=True).agg(
        n_pairs=("co_rated_count", "count"), mean_cosine=("raw_cosine", "mean"),
        sum_err=("abs_err_sum", "sum"), n_eval=("n_eval", "sum"))
    heldout["heldout_MAE_of_neighbour_rating"] = heldout.sum_err / heldout.n_eval
    heldout.drop(columns="sum_err").to_csv(os.path.join(OUT, "t09_q15_heldout_by_overlap.csv"))
    md += ["# Q1.5  A shares 3 ratings, B shares 30: must B always be preferred?",
           "**No - but B's similarity is far more trustworthy.** Co-rated count measures the amount of EVIDENCE, not the similarity itself. "
           "A raw cosine from 3 values has a huge sampling variance (cosine std: 0.057 for 2-5 common items vs 0.023 for >100, see T6), "
           "so a high value from A is weak evidence, while B's value is precise but may be genuinely mediocre. "
           "Preferring B 'always' would be wrong if B's cosine is clearly low (e.g. 0.78) and another user has 30 common items with cosine 0.95.",
           f"Same-target examples (A: co=3, B: co=30, best cosine of each): A has the higher RAW cosine in "
           f"{int(q15.A_beats_B_on_raw_cosine.sum())}/{len(q15)} targets; after discounting DS = min(co/30,1)·cos the order is reversed "
           f"in {int((q15['DS_A(beta=30)'] < q15['DS_B(beta=30)']).sum())}/{len(q15)}.",
           q15.round(4).to_string(index=False), "",
           "Held-out check (pairs with cosine >= 0.99; error = |target's TEST rating - candidate's rating| on items the candidate rated):",
           heldout.drop(columns="sum_err").round(4).to_string(), ""]

    # ------------------------------------------------------------------ Q1.6
    # Counterexample: build the co-rated set item by item (ascending item id) and track cosine.
    rng = np.random.RandomState(SEED)
    big = df[df.co_rated_count >= 30]
    smp = big.iloc[rng.permutation(len(big))[:4000]]
    best = None; n_drop = 0; n_tot = 0
    for _, r in smp.iterrows():
        k, v = rm.u_idx[int(r.target_user)], rm.u_idx[int(r.candidate_user)]
        idx = np.nonzero((Md[k] * Md[v]) > 0)[0]
        a_, b_ = Rd[k, idx].astype(float), Rd[v, idx].astype(float)
        cum = np.cumsum(a_ * b_) / np.sqrt(np.cumsum(a_ ** 2) * np.cumsum(b_ ** 2))
        n_tot += 1; n_drop += cum[-1] < cum[4]
        drop = cum[2] - cum[-1]
        if cum[2] >= 0.99 and (best is None or drop > best[0]):
            best = (drop, r, idx, a_, b_, cum)
    drop, r, idx, a_, b_, cum = best
    ks = [1, 2, 3, 5, 10, 20, len(cum)]
    tab = pd.DataFrame({"k_common_items_used": ks, "cosine": [cum[k - 1] for k in ks]})
    tab.to_csv(os.path.join(OUT, "t09_q16_prefix_cosine.csv"), index=False)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(range(1, len(cum) + 1), cum, marker="o", ms=3)
    ax.set_xlabel("Number of co-rated items used (ascending item id)"); ax.set_ylabel("Raw cosine")
    ax.set_title(f"Q1.6: cosine of users {int(r.target_user)} and {int(r.candidate_user)} as co-rated items are added")
    ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(os.path.join(OUT, "t09_q16_prefix_cosine.png"), dpi=200)
    toy = cos_on(np.array([5., 4., 5.]), np.array([5., 4., 1.]))
    md += ["# Q1.6  Does more co-rated items necessarily increase cosine?",
           "**No.** Cosine is a normalised dot product (an angle), not a sum, so each new co-rated item pulls it up or down "
           "depending on whether the two ratings agree.",
           f"Toy: (5,4) vs (5,4): cos = 1.0. Add a third common item rated 5 vs 1: cos = 46/(√66·√42) = {toy:.4f} < 1.",
           f"Real pair (target {int(r.target_user)}, candidate {int(r.candidate_user)}, {len(cum)} common items): cosine on the first 3 common "
           f"items = {cum[2]:.4f}, on all {len(cum)} = {cum[-1]:.4f}.", tab.round(4).to_string(index=False),
           f"In a seeded sample of {n_tot} pairs with co >= 30, the full cosine is LOWER than the cosine of the first 5 common items in "
           f"{n_drop/n_tot*100:.1f}% of the pairs. Over all {len(df):,} pairs corr(log co, cosine) = "
           f"{np.corrcoef(np.log(df.co_rated_count), df.raw_cosine)[0, 1]:.3f} (negative)."]
    open(os.path.join(OUT, "t09_answers.md"), "w").write("\n\n".join(md))
    print("\n\n".join(md))
