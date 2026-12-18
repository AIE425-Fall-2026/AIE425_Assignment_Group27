# Name: Ahmed Elsayed Elshenawy | Student ID: 222100036
# Track C — Section 2, Part 1: User-Based Collaborative Filtering

from config import *
import time
import numpy as np
import pandas as pd
from .config import (OUT, SEED, RATING_MIN, RATING_MAX, TOP_K, BETAS, KS, METHODS, LOG, say)
from .data import load_ratings, clean, prepare
from .similarity import Mats, similarities, discount, top_k_list
from .prediction import predict, metrics, per_user_mae

def main():
    """Run Case studies 1 to 3 and save all results."""
    df = clean(load_ratings())
    uniq_users, uniq_items, train, core, val, test, targets = prepare(df)
    m, n = len(uniq_users), len(uniq_items)
    T = [u for u, _ in targets]
    tpos = {u: p for p, u in enumerate(T)}
    group = {u: g for u, g in targets}
    test_t = test[test["u"].isin(T)].reset_index(drop=True)
    val_t = val[val["u"].isin(T)].reset_index(drop=True)
    say(f"Targets: {len(T)} users | test pairs requested: {len(test_t)} | validation pairs: {len(val_t)}")
    pd.DataFrame({"user_id": [uniq_users[u] for u in T], "activity_group": [group[u] for u in T],
                  "train_ratings": [int((train["u"] == u).sum()) for u in T],
                  "test_ratings": [int((test_t["u"] == u).sum()) for u in T]}
                 ).to_csv(OUT / "target_users.csv", index=False)

    say("\nEquations used (stated as required by Section 7):")
    say("  mu_u = mean of ALL training ratings of user u (complete training history).")
    say("  raw cosine      : sum_c r_ui*r_vi / ( sqrt(sum_c r_ui^2) * sqrt(sum_c r_vi^2) ),  c = co-rated items")
    say("  mean-centered   : sum_c (r_ui-mu_u)(r_vi-mu_v) / ( sqrt(sum_c (r_ui-mu_u)^2) * sqrt(sum_c (r_vi-mu_v)^2) )")
    say("  Pearson         : standard Pearson over co-rated items (means taken over the co-rated items only)")
    say(f"  Similarity is undefined (NaN, never 0) if common items < {MIN_COMMON} or variance is 0.")
    say("  Prediction (raw cosine)           : p = sum s*r_vi / sum s")
    say("  Prediction (mean-centered/Pearson): p = mu_u + sum s*(r_vi-mu_v) / sum s")
    say("  Neighborhood for (u,i): the k most similar users with s>0 who rated item i (k = maximum, not guaranteed).")
    say("  Discount: DS = s * min(n_common, beta) / beta")

    mats_full, mats_core = Mats(train, m, n), Mats(core, m, n)
    t0 = time.perf_counter()
    sims_full, n_full = similarities(mats_full, T)
    t_sim_full = time.perf_counter() - t0
    sims_core, n_core = similarities(mats_core, T)
    say(f"\nSimilarity computation time (3 measures, {len(T)} targets x {m} users): {t_sim_full:.2f}s")

    y_test, y_val = test_t["rating"].values, val_t["rating"].values

    # ======================= Case study 1 =======================
    say("\n=== Case study 1: Similarity Ranking Reversal ===")
    lists = {meth: [top_k_list(sims_full[s][p], TOP_K) for p in range(len(T))]
             for meth, (s, _) in METHODS.items()}
    rows = []
    for p, u in enumerate(T):
        a, b, c = (set(lists[x][p]) for x in METHODS)
        jac = lambda x, y: len(x & y) / max(len(x | y), 1)
        rows.append({"user_id": uniq_users[u], "group": group[u],
                     "overlap_raw_vs_mc": jac(a, b), "overlap_raw_vs_pearson": jac(a, c),
                     "overlap_mc_vs_pearson": jac(b, c)})
    ov = pd.DataFrame(rows)
    ov["min_overlap"] = ov[["overlap_raw_vs_mc", "overlap_raw_vs_pearson", "overlap_mc_vs_pearson"]].min(axis=1)
    ov.sort_values("min_overlap").to_csv(OUT / "case1_neighbor_overlap.csv", index=False)
    changed = ov[ov["min_overlap"] <= 0.5]
    say(f"Users whose top-{TOP_K} neighbor sets change substantially (Jaccard <= 0.5 between some pair of methods): "
        f"{len(changed)} of {len(T)}")
    worst = ov.sort_values("min_overlap").head(5)
    say("Five cases with the largest change in neighbors:")
    say(worst.round(2).to_string(index=False))

    with open(OUT / "case1_detailed_examples.txt", "w", encoding="utf-8") as f:
        for _, r in ov.sort_values("min_overlap").head(2).iterrows():
            u = int(pd.Index(uniq_users).get_loc(r["user_id"]))
            p = tpos[u]
            f.write(f"##### Target user {r['user_id']}  (mean rating {mats_full.mu[u]:.3f}) #####\n")
            for meth, (s, _) in METHODS.items():
                f.write(f"\nTop-5 neighbors by {meth}:\n")
                for rank, v in enumerate(lists[meth][p][:5], 1):
                    f.write(f"  {rank}. user {uniq_users[v]}  sim={sims_full[s][p][v]:.4f}  "
                            f"common items={int(n_full[p][v])}  mean_v={mats_full.mu[v]:.3f}\n")
            for meth, (s, _) in METHODS.items():
                if not lists[meth][p]:
                    continue
                v = lists[meth][p][0]
                ru, rv = mats_full.row(u), mats_full.row(v)
                common = sorted(set(ru) & set(rv))
                f.write(f"\nCommon ratings with the #1 neighbor of {meth} (user {uniq_users[v]}):\n")
                f.write("  item | r_u | r_v | r_u-mu_u | r_v-mu_v\n")
                for it in common[:15]:
                    f.write(f"  {uniq_items[it]} | {ru[it]:.1f} | {rv[it]:.1f} | "
                            f"{ru[it] - mats_full.mu[u]:+.3f} | {rv[it] - mats_full.mu[v]:+.3f}\n")
                f.write(f"  similarities -> raw {sims_full['raw'][p][v]:.4f}, "
                        f"mean-centered {sims_full['mc'][p][v]:.4f}, pearson {sims_full['pearson'][p][v]:.4f}\n")
            f.write("\n")

    def run_all(mats, sims, pairs, k, betas_by_method=None, ncommon=None):
        res = {}
        for meth, (s, mode) in METHODS.items():
            sim = sims[s]
            b = 0 if betas_by_method is None else betas_by_method[meth]
            sim = discount(sim, ncommon, b)
            res[meth] = predict(mats, sim, tpos, pairs, mode, k)
        return res

    t0 = time.perf_counter()
    base = run_all(mats_full, sims_full, test_t, TOP_K, None, n_full)
    t_pred = time.perf_counter() - t0
    rows = []
    allok = np.all([np.isfinite(base[x][0]) for x in METHODS], axis=0)
    for meth in METHODS:
        mt = metrics(base[meth][0], y_test)
        mc_ = metrics(np.where(allok, base[meth][0], np.nan), y_test)
        rows.append({"method": meth, "MAE": mt["MAE"], "RMSE": mt["RMSE"],
                     "coverage_pct": mt["coverage_pct"], "n_pred": mt["n_pred"],
                     "MAE_common_pairs": mc_["MAE"], "RMSE_common_pairs": mc_["RMSE"],
                     "n_common_pairs": mc_["n_pred"]})
    c1 = pd.DataFrame(rows)
    c1["prediction_time_s"] = t_pred
    c1["similarity_time_s"] = t_sim_full
    c1.to_csv(OUT / "case1_method_comparison.csv", index=False)
    say(f"\nCase 1 results (k={TOP_K}, no discounting, test set). "
        f"'common_pairs' = pairs predicted by ALL three methods:")
    say(c1.round(3).to_string(index=False))

    # ---- Q2.1 / Q2.2 / Q2.3 evidence ----
    with open(OUT / "q2_1_to_q2_3_evidence.txt", "w", encoding="utf-8") as f:
        f.write("Q2.1 constructed example: u=[5,4], v=[4,5] on two common items\n")
        f.write(f"  raw cosine = {(5*4+4*5)/(np.sqrt(41)*np.sqrt(41)):.4f}  (close to +1)\n")
        f.write("  Pearson (centered by common mean 4.5): u->[+0.5,-0.5], v->[-0.5,+0.5] => -1.0\n")
        f.write("  Reason: all ratings are positive, so raw cosine ignores the opposite direction of the deviations.\n\n")
        a, b, c = sims_full["raw"], sims_full["pearson"], n_full
        msk = np.isfinite(a) & np.isfinite(b) & (a >= 0.9) & (b < -0.3)
        f.write(f"Dataset evidence: pairs (target, neighbor) with raw cosine >= 0.9 and Pearson < -0.3: {int(msk.sum())}\n")
        if msk.any():
            tp, v = np.argwhere(msk)[0]
            u = T[tp]
            ru, rv = mats_full.row(u), mats_full.row(v)
            f.write(f"  Example: target {uniq_users[u]} vs user {uniq_users[v]}: raw={a[tp, v]:.3f}, "
                    f"pearson={b[tp, v]:.3f}, common={int(c[tp, v])}\n")
            for it in sorted(set(ru) & set(rv))[:10]:
                f.write(f"    item {uniq_items[it]}: r_u={ru[it]:.1f}, r_v={rv[it]:.1f}\n")
        pu = {m_: per_user_mae(test_t, base[m_][0]) for m_ in METHODS}
        tbl = pd.DataFrame(pu)
        tbl.index = [uniq_users[i] for i in tbl.index]
        tbl["mc_worse_than_raw"] = tbl["mean_centered_cosine"] > tbl["raw_cosine"]
        tbl.to_csv(OUT / "case1_per_user_mae.csv")
        f.write(f"\nQ2.2: users for whom mean-centered cosine has HIGHER MAE than raw cosine: "
                f"{int(tbl['mc_worse_than_raw'].sum())} of {len(tbl)} (see case1_per_user_mae.csv)\n")
        same = {}
        for x, y in [("mean_centered_cosine", "pearson"), ("raw_cosine", "mean_centered_cosine")]:
            px, py = base[x][0], base[y][0]
            both = np.isfinite(px) & np.isfinite(py)
            eq = both & (np.abs(px - py) < 1e-6)
            diff_sets = np.array([base[x][2][j] != base[y][2][j] for j in range(len(px))])
            same[(x, y)] = int((eq & diff_sets).sum())
            f.write(f"Q2.3: {x} vs {y}: pairs with identical prediction but different neighbor sets: "
                    f"{same[(x, y)]} of {int(both.sum())} jointly predicted pairs\n")

    
    say("\n=== Case study 2: The Discount Factor ===")
    pos = np.isfinite(n_full) & (n_full > 0)
    cand_n = n_full[pos]
    say("Overlap distribution (common items per target-candidate pair): "
        f"median {np.median(cand_n):.0f}, 90th pct {np.percentile(cand_n, 90):.0f}, max {cand_n.max():.0f}")
    meaningful = {b: float((cand_n >= b).mean() * 100) for b in BETAS}
    say("Share of candidate pairs with overlap >= beta: " +
        ", ".join(f"beta={b}: {v:.2f}%" for b, v in meaningful.items()))

    rows, val_rows, store = [], [], {}
    for b in [0] + BETAS:
        t0 = time.perf_counter()
        res_t = run_all(mats_full, sims_full, test_t, TOP_K, {x: b for x in METHODS}, n_full)
        tt = time.perf_counter() - t0
        res_v = run_all(mats_core, sims_core, val_t, TOP_K, {x: b for x in METHODS}, n_core)
        for meth, (s, _) in METHODS.items():
            dsim = discount(sims_full[s], n_full, b)
            repl = []
            for p in range(len(T)):
                old = top_k_list(sims_full[s][p], TOP_K)
                new = top_k_list(dsim[p], TOP_K)
                repl.append(100 * (1 - len(set(old) & set(new)) / max(len(old), 1)) if old else np.nan)
            mt, mv = metrics(res_t[meth][0], y_test), metrics(res_v[meth][0], y_val)
            rows.append({"method": meth, "beta": b, "neighbors_replaced_pct": np.nanmean(repl),
                         "test_MAE": mt["MAE"], "test_RMSE": mt["RMSE"], "test_coverage_pct": mt["coverage_pct"],
                         "val_MAE": mv["MAE"], "val_RMSE": mv["RMSE"], "val_coverage_pct": mv["coverage_pct"],
                         "prediction_time_s": tt})
            store[(meth, b)] = res_t[meth][0]
    c2 = pd.DataFrame(rows)
    c2.to_csv(OUT / "case2_discount_results.csv", index=False)
    say(c2.round(3).to_string(index=False))

    best_beta = {}
    say("\nCriterion for choosing beta: lowest VALIDATION MAE among betas whose validation coverage is "
        "within 5 percentage points of the undiscounted coverage.")
    for meth in METHODS:
        d = c2[c2["method"] == meth].set_index("beta")
        cov0 = d.loc[0, "val_coverage_pct"]
        cand = d.loc[BETAS]
        cand = cand[cand["val_coverage_pct"] >= cov0 - 5]
        best_beta[meth] = int(cand["val_MAE"].idxmin()) if len(cand) else int(d.loc[BETAS, "val_MAE"].idxmin())
        say(f"  {meth}: best beta = {best_beta[meth]}")
    pd.DataFrame([{"method": k_, "best_beta": v} for k_, v in best_beta.items()]
                 ).to_csv(OUT / "case2_best_beta.csv", index=False)

    ex = []
    for meth in METHODS:
        before, after = store[(meth, 0)], store[(meth, best_beta[meth])]
        ok = np.isfinite(before) & np.isfinite(after)
        gain = np.abs(before - y_test) - np.abs(after - y_test)
        gain = np.where(ok, gain, np.nan)
        order = np.argsort(np.nan_to_num(gain, nan=0))
        for label, sel in [("worse", order[:2]), ("improved", order[::-1][:2])]:
            for j in sel:
                if ok[j]:
                    ex.append({"method": meth, "effect": label, "user_id": uniq_users[test_t["u"].iloc[j]],
                               "item_id": uniq_items[test_t["i"].iloc[j]], "actual": y_test[j],
                               "pred_before": before[j], "pred_after": after[j], "beta": best_beta[meth]})
    pd.DataFrame(ex).to_csv(OUT / "case2_improved_vs_worse_examples.csv", index=False)

    neg = []
    for meth, (s, _) in METHODS.items():
        sm = sims_full[s]
        ds = discount(sm, n_full, best_beta[meth])
        isneg = np.isfinite(sm) & (sm < 0)
        neg.append({"method": meth, "undefined_pairs": int((~np.isfinite(sm)).sum()),
                    "negative_pairs": int(isneg.sum()),
                    "mean_abs_reduction_on_negative": float(np.nanmean(np.abs(sm[isneg]) - np.abs(ds[isneg])))
                    if isneg.any() else np.nan,
                    "handling": "undefined and negative similarities are excluded from neighbor selection and prediction"})
    pd.DataFrame(neg).to_csv(OUT / "case2_negative_similarity_handling.csv", index=False)

    q27 = None
    s, b = METHODS["pearson"][0], best_beta["pearson"]
    for p in range(len(T)):
        sm = sims_full[s][p]
        ds = discount(sims_full[s], n_full, b)[p]
        cand = [int(j) for j in np.argsort(-np.nan_to_num(sm, nan=-9))[:200] if np.isfinite(sm[j]) and sm[j] > 0]
        for x in cand:
            for y in cand:
                if sm[x] > sm[y] and ds[y] > ds[x]:
                    q27 = (p, x, y, sm[x], sm[y], n_full[p][x], n_full[p][y], ds[x], ds[y])
                    break
            if q27:
                break
        if q27:
            break
    with open(OUT / "q2_7_example.txt", "w", encoding="utf-8") as f:
        if q27:
            p, x, y, sx, sy, nx, ny, dx, dy = q27
            f.write(f"Pearson, beta={b}, target {uniq_users[T[p]]}:\n"
                    f"  neighbor A (user {uniq_users[x]}): sim={sx:.4f}, common={int(nx)} -> DS={dx:.4f}\n"
                    f"  neighbor B (user {uniq_users[y]}): sim={sy:.4f}, common={int(ny)} -> DS={dy:.4f}\n"
                    "  B has LOWER original similarity but HIGHER discounted similarity (more common ratings).\n")
        else:
            f.write("No such pair found in the top-200 neighbors of the targets.\n")

    #  Case study 3
    say("\n=== Case study 3: Neighborhood Size vs Prediction Quality ===")
    rows, pu = [], {}
    for k in KS:
        res_t = run_all(mats_full, sims_full, test_t, k, best_beta, n_full)
        res_v = run_all(mats_core, sims_core, val_t, k, best_beta, n_core)
        for meth in METHODS:
            mt, mv = metrics(res_t[meth][0], y_test), metrics(res_v[meth][0], y_val)
            used = res_t[meth][1][res_t[meth][1] > 0]
            rows.append({"method": meth, "beta": best_beta[meth], "k": k,
                         "test_MAE": mt["MAE"], "test_RMSE": mt["RMSE"], "test_coverage_pct": mt["coverage_pct"],
                         "val_MAE": mv["MAE"], "val_coverage_pct": mv["coverage_pct"],
                         "avg_neighbors_used": used.mean() if len(used) else np.nan})
            pu[(meth, k)] = per_user_mae(test_t, res_t[meth][0])
    c3 = pd.DataFrame(rows)
    c3.to_csv(OUT / "case3_neighborhood_size.csv", index=False)
    say(c3.round(3).to_string(index=False))

    best_row = c3.loc[c3["val_MAE"].idxmin()]
    best_m = best_row["method"]
    users_tbl = pd.DataFrame({f"MAE_k{k}": pu[(best_m, k)] for k in KS})
    users_tbl["worse_at_k40_than_k5"] = users_tbl[f"MAE_k{KS[-1]}"] > users_tbl[f"MAE_k{KS[0]}"]
    users_tbl.index = [uniq_users[i] for i in users_tbl.index]
    users_tbl.to_csv(OUT / "case3_per_user_mae.csv")
    say(f"\nUsers whose MAE gets worse when k goes {KS[0]} -> {KS[-1]} ({best_m}): "
        f"{int(users_tbl['worse_at_k40_than_k5'].sum())} of {len(users_tbl)}")

    d = c3[c3["method"] == best_m].set_index("k")
    ok = d[(d["val_MAE"] <= d["val_MAE"].min() * 1.01) &
           (d["val_coverage_pct"] >= d["val_coverage_pct"].max() - 2)]
    rec_k = int(ok.index.min()) if len(ok) else int(d["val_MAE"].idxmin())
    rec = c3[(c3["method"] == best_m) & (c3["k"] == rec_k)].iloc[0]
    say("\n=== Recommendation (chosen using VALIDATION data) ===")
    say(f"Similarity measure: {best_m}, beta = {int(rec['beta'])}, k = {rec_k}")
    say(f"Test MAE {rec['test_MAE']:.3f}, RMSE {rec['test_RMSE']:.3f}, coverage {rec['test_coverage_pct']:.2f}%")
    say(f"Criterion for k: smallest k whose validation MAE is within 1% of the best and coverage within 2 points of the best.")
    pd.DataFrame([rec]).to_csv(OUT / "section2_part1_recommendation.csv", index=False)

    with open(OUT / "section2_part1_summary.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(LOG))
    print(f"\nDone. Outputs saved in: {OUT}")

