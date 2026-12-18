#omar fakka
#222200019


import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from utils.data_loader import prepare, RES

OUT = os.path.join(RES, "section1")

if __name__ == "__main__":
    train, test, targets = prepare()
    df = pd.read_csv(os.path.join(OUT, "t05_all_pairs_metrics.csv"))
    t3 = pd.read_csv(os.path.join(OUT, "t03_low_overlap_high_cosine.csv"))
    t4c = pd.read_csv(os.path.join(OUT, "t04_comparison.csv"))
    q14 = pd.read_csv(os.path.join(OUT, "t09_q14_data_examples.csv")).iloc[0]
    pre = pd.read_csv(os.path.join(OUT, "t09_q16_prefix_cosine.csv"))
    t8 = pd.read_csv(os.path.join(OUT, "t08_agreement_low_overlap.csv")).iloc[0]
    t7 = pd.read_csv(os.path.join(OUT, "t07_examples.csv"))
    t7h = t7[t7.case.str.startswith("high Jaccard")].iloc[0]

    # CE1: co = 1  ->  cosine = 1 always
    n1 = int((df.co_rated_count == 1).sum()); n1c = int(((df.co_rated_count == 1) & (df.raw_cosine > 1 - 1e-9)).sum())
    ce1 = df[df.co_rated_count == 1].iloc[0]
    # CE2: low overlap beats high overlap on raw cosine for the same target
    c2 = t4c.sort_values("cosine_difference(low-high)", ascending=False).iloc[0]
    rows = [
        ("CE1", "A single common item gives a perfect similarity",
         f"target {int(ce1.target_user)} / candidate {int(ce1.candidate_user)}", int(ce1.co_rated_count),
         ce1.raw_cosine, ce1.jaccard,
         f"{n1:,} eligible pairs have co = 1 and {n1c:,} of them have cosine exactly 1.0: with one positive rating each, cosine = r_u*r_v/(r_u*r_v) = 1."),
        ("CE2", "Low overlap beats high overlap on raw cosine (same target)",
         f"target {int(c2.target_user)}: neighbour {int(c2.low_candidate)} vs {int(c2.high_candidate)}",
         f"{int(c2.low_co)} vs {int(c2.high_co)}", f"{c2.low_cosine:.4f} vs {c2.high_cosine:.4f}", "",
         "Ranking by raw cosine puts the 2-item neighbour above the 121-item neighbour; the larger overlap is the better-supported estimate."),
        ("CE3", "Cosine = 1 but Jaccard almost 0",
         f"target {int(q14.target_user)} / candidate {int(q14.candidate_user)}", int(q14.co_rated_count),
         q14.raw_cosine, q14.jaccard,
         f"Proportional ratings on the {int(q14.co_rated_count)} common items, but histories of {int(q14.n_target)} and {int(q14.n_candidate)} items: Jaccard = {q14.jaccard:.4f}."),
        ("CE4", "More co-rated items LOWER the cosine",
         "pair from Task 9 (Q1.6)", int(pre.k_common_items_used.iloc[-1]),
         f"{pre.cosine.iloc[2]:.4f} (first 3 items) -> {pre.cosine.iloc[-1]:.4f} (all items)", "",
         "New common items on which the ratings disagree reduce the angle-based similarity."),
        ("CE5", "Perfect agreement on common items, tiny overlap with the full histories",
         f"target {int(t8.target_user)} / candidate {int(t8.candidate_user)}", int(t8.co_rated_count),
         t8.raw_cosine, t8.jaccard,
         f"Mean absolute rating difference = {t8.mean_abs_diff:.1f} on {int(t8.co_rated_count)} items, yet histories have {int(t8.n_target)} and {int(t8.n_candidate)} items."),
    ]
    ce = pd.DataFrame(rows, columns=["id", "counterexample", "pair", "co_rated", "raw_cosine", "jaccard", "explanation"])
    ce.to_csv(os.path.join(OUT, "t10_counterexamples.csv"), index=False)
    extra = (f"Bonus (T7): high Jaccard but low cosine: target {int(t7h.target_user)} / candidate {int(t7h.candidate_user)}, "
             f"Jaccard = {t7h.jaccard:.3f} but cosine = {t7h.raw_cosine:.3f}.")
    md = ["# Five documented counterexamples (Section 1, Part 2)"]
    for _, r in ce.iterrows():
        md.append(f"**{r.id} - {r.counterexample}**\n- Pair: {r.pair}\n- Co-rated: {r.co_rated}\n"
                  f"- Raw cosine: {r.raw_cosine if isinstance(r.raw_cosine, str) else round(float(r.raw_cosine), 4)}"
                  f"{'' if r.jaccard == '' else f' | Jaccard: {float(r.jaccard):.4f}'}\n- Why: {r.explanation}")
    md.append(extra)
    open(os.path.join(OUT, "t10_counterexamples.md"), "w").write("\n\n".join(md))

    # ------------------------------------------------------------------ diagnostic conclusion
    co_med = df.co_rated_count.median()
    le5 = (df.co_rated_count <= 5).mean() * 100
    ties = df.assign(one=df.raw_cosine > 1 - 1e-9).groupby("target_user")["one"].sum()
    cos99 = df.assign(h=df.raw_cosine >= .99).groupby("target_user")["h"].sum()
    # top-10 by raw cosine: how many have co <= 5?  (break ties by larger overlap -> optimistic view)
    top10 = (df.sort_values(["target_user", "raw_cosine", "co_rated_count"], ascending=[True, False, False])
               .groupby("target_user").head(10))
    top10_small = (top10.co_rated_count <= 5).mean() * 100
    top10_med = top10.co_rated_count.median()
    cov = []
    g = targets.set_index("userId")["activity_group"]
    for b in [5, 10, 20, 40]:
        c = df[df.co_rated_count >= b].groupby("target_user").size().reindex(targets.userId, fill_value=0)
        cov.append(pd.DataFrame({"beta": b, "group": g.loc[c.index].values, "n_neighbours": c.values}))
    cov = pd.concat(cov).groupby(["beta", "group"], observed=True)["n_neighbours"].agg(["median", "min"]).unstack()
    cov.to_csv(os.path.join(OUT, "t10_neighbours_with_overlap_ge_beta.csv"))
    hub = df[df.n_candidate >= 1000].shape[0]
    hubs = df.groupby("candidate_user").size()
    concl = [
        "# Diagnostic conclusion (Section 1 - Part 2)",
        f"1. **Overlap is thin.** Median co-rated count over eligible pairs is {co_med:.0f}; {le5:.1f}% of pairs share <= 5 items and {n1:,} share exactly one.",
        f"2. **Raw cosine is compressed and unreliable at low overlap.** Because MovieLens ratings are all positive, raw cosine has mean "
        f"{df.raw_cosine.mean():.3f} and std {df.raw_cosine.std():.3f}; the highest values come from the smallest overlaps "
        f"(corr(log co, cosine) = {np.corrcoef(np.log(df.co_rated_count), df.raw_cosine)[0, 1]:.2f}).",
        f"3. **Top-k selection by raw cosine is dominated by noise.** The median target has {int(ties.median())} pairs with cosine exactly 1.0 "
        f"({int((ties >= 10).sum())}/30 targets have at least 10 ties), so its top-10 is decided by ties; even with ties broken in favour of the larger overlap, "
        f"{top10_small:.1f}% of the top-10 neighbours share <= 5 items (median overlap {top10_med:.0f}).",
        f"4. **Cosine and Jaccard disagree.** Pearson(cosine, Jaccard) = {df.raw_cosine.corr(df.jaccard):.2f}; only 0.56% of high-cosine pairs (>= 0.99) "
        "also have top-10% Jaccard (T7), so neither measure alone describes 'similar users'.",
        "5. **Held-out evidence favours larger overlap.** Among pairs with cosine >= 0.99, the neighbour's rating error on the target's TEST items is "
        "0.99 (overlap 1-5), 0.77 (6-20), 0.59 (>20) (T9, Q1.5).",
        f"6. **Coverage risk for significance weighting.** Median number of candidates with co >= beta by activity group (beta = 5, 10, 20, 40):\n\n```\n{cov.round(0).to_string()}\n```\n"
        "Low-activity target users lose most candidates as beta grows, so larger beta values will reduce coverage for them.",
        f"7. **Heavy users act as hubs.** Candidates with >= 1000 ratings appear in {hub:,} target-pairs and are the largest-overlap neighbours "
        "of many targets (e.g. user 1680), so overlap partly reflects activity rather than taste.",
        "",
        "**Implications for later experiments:** use mean-centred cosine or Pearson instead of raw cosine, apply significance weighting (discount factor) "
        "with beta chosen against the overlap distribution above, handle ties and co = 1 explicitly, and report coverage next to MAE/RMSE.",
    ]
    open(os.path.join(OUT, "t10_diagnostic_conclusion.md"), "w").write("\n\n".join(concl))
    print(open(os.path.join(OUT, "t10_counterexamples.md")).read()); print(); print("\n\n".join(concl))
