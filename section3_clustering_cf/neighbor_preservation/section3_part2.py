# Name: Omar Fakka | Student ID: 222200019
# Track B - Section 3, Part 2: The Missing Neighbor Problem
#
# What this script does (task numbers refer to the assignment specification):
#   1-2. Global top-10 neighbours of every target user and the cluster of each neighbour.
#   3-4. NP@10(u) = |N10_global(u) ∩ C(u)| / 10 per user and its average (for every K).
#   5-7. Five users with the lowest NP@10, global vs cluster-restricted predictions/errors,
#        and the link between low preservation and larger prediction error.
#   8-9. A boundary-relaxation strategy (tuned on VALIDATION data, reported on TEST data)
#        compared with strict clustering and global CF (accuracy, coverage, cost).
#
# Conventions (kept identical to Section 3 Part 1 so that the comparison is fair):
#   * Similarity : mean-centred cosine. Ratings are centred with the user's mean over the
#                  COMPLETE training history; the dot product runs over co-rated items and the
#                  norms are taken over each user's complete centred history.
#   * Discount   : DS = sim * min(n_common, BETA) / BETA, BETA = 20.
#   * Prediction : p = mean_u + sum(s * (r_vi - mean_v)) / sum(|s|) over the k = 20 most similar
#                  neighbours with s > 0 who rated the item, clipped to [1, 5].
#   * Undefined similarities (no co-rated items / zero norm) are NaN and are never used.
#   * Missing ratings are never treated as zero ratings.
#   * Random seed = 425. K-means is the one implemented in Section 3 Part 1.
#
# All paths are relative to this file.  Run:  python section3_part2.py

import os
import sys
import json
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, pearsonr

HERE = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(BASE_DIR, "section3_clustering_cf", "kmeans"))
from section3_part1 import kmeans_from_scratch  # K-means from scratch (Track C)

SPLIT_DIR = os.path.join(BASE_DIR, "results", "splits")
OUT_DIR = os.path.join(BASE_DIR, "results", "section3_part2")
os.makedirs(OUT_DIR, exist_ok=True)

SEED = 425
K_VALUES = [5, 10, 15, 20, 30, 50]
PRIMARY_K = 10          # clustering used for the detailed analysis (tasks 5-9)
TOP_K_NEIGHBORS = 20    # neighbourhood size k (same as Section 3 Part 1)
BETA = 20               # discount threshold (same as Section 3 Part 1)
NP_N = 10               # N in NP@N
J_GRID = [1, 2, 3]      # boundary relaxation: number of adjacent clusters searched
R_GRID = [3, 5, 10]     # boundary relaxation: max outside-cluster neighbours per prediction


class CFContext:
    """Dense rating data, cluster assignments and CF evaluation for one (train, eval) pair."""

    def __init__(self, train_file, eval_file):
        train = pd.read_csv(os.path.join(SPLIT_DIR, train_file))
        ev = pd.read_csv(os.path.join(SPLIT_DIR, eval_file))
        targets = pd.read_csv(os.path.join(SPLIT_DIR, "target_users.csv"))

        self.users = np.sort(train["user_id"].unique())
        self.items = np.sort(train["item_id"].unique())
        self.u2i = {u: i for i, u in enumerate(self.users)}
        self.it2i = {it: i for i, it in enumerate(self.items)}
        self.m, self.n = len(self.users), len(self.items)

        # user features (training observations only), exactly as in Section 3 Part 1
        st = train.groupby("user_id")["rating"].agg(["mean", "count", "std"]).reindex(self.users)
        st["std"] = st["std"].fillna(0.0)
        self.user_stats = st
        self.user_means = st["mean"].to_numpy(dtype=np.float64)
        x_raw = np.column_stack([
            st["mean"].to_numpy(dtype=np.float64),
            np.log1p(st["count"].to_numpy(dtype=np.float64)),
            st["std"].to_numpy(dtype=np.float64),
        ])
        sd = x_raw.std(axis=0)
        self.X_std = (x_raw - x_raw.mean(axis=0)) / np.where(sd == 0, 1.0, sd)

        # dense matrices: observed entries only, "missing" is never a zero rating
        rows = train["user_id"].map(self.u2i).to_numpy()
        cols = train["item_id"].map(self.it2i).to_numpy()
        vals = train["rating"].to_numpy(dtype=np.float64)
        self.Rc = np.zeros((self.m, self.n), dtype=np.float64)       # mean-centred ratings
        self.Rc[rows, cols] = vals - self.user_means[rows]
        self.Rbf = np.zeros((self.m, self.n), dtype=np.float32)      # 1 where observed
        self.Rbf[rows, cols] = 1.0
        self.RbT = np.ascontiguousarray(self.Rbf.T > 0)              # item x user, boolean
        self.row_norms = np.sqrt(np.einsum("ij,ij->i", self.Rc, self.Rc))
        self._all = np.arange(self.m)

        # target users and their eligible evaluation pairs
        self.group = dict(zip(targets["user_id"], targets["activity_group"]))
        self.target_idx = [self.u2i[u] for u in targets["user_id"] if u in self.u2i]
        tset = set(self.target_idx)
        self.eval_pairs = {}
        for r in ev.itertuples(index=False):
            if r.user_id in self.u2i and r.item_id in self.it2i:
                ui = self.u2i[r.user_id]
                if ui in tset:
                    self.eval_pairs.setdefault(ui, []).append((self.it2i[r.item_id], float(r.rating)))
        self.n_eligible = sum(len(v) for v in self.eval_pairs.values())
        self._clusters = {}

    # ------------------------------------------------------------------ clustering
    def clustering(self, K):
        """K-means on the standardised features (cached). Also stores nearest-cluster order."""
        if K not in self._clusters:
            t0 = time.perf_counter()
            labels, centroids, wcss = kmeans_from_scratch(self.X_std, K, seed=SEED)
            elapsed = time.perf_counter() - t0
            members = [np.where(labels == c)[0] for c in range(K)]
            d2 = ((centroids[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
            adj = []
            for c in range(K):
                order = [d for d in np.argsort(d2[c], kind="stable") if d != c and len(members[d]) > 0]
                adj.append(order)
            self._clusters[K] = dict(labels=labels, centroids=centroids, wcss=wcss,
                                     time=elapsed, members=members, adj=adj)
        return self._clusters[K]

    # ------------------------------------------------------------------ similarity
    def similarities(self, u, cands, full=False):
        """Discounted mean-centred cosine between user u and every candidate (NaN if undefined)."""
        if full:  # candidates are all users: no row gathering needed
            dots = (self.Rc @ self.Rc[u])[cands]
            co = (self.Rbf @ self.Rbf[u])[cands]
        else:
            dots = self.Rc[cands] @ self.Rc[u]
            co = self.Rbf[cands] @ self.Rbf[u]
        denom = self.row_norms[u] * self.row_norms[cands]
        sims = np.full(len(cands), np.nan)
        valid = (denom > 0) & (co > 0)
        sims[valid] = (dots[valid] / denom[valid]) * (np.minimum(co[valid], BETA) / float(BETA))
        return sims

    def pool(self, u, variant):
        """Candidate neighbours for user u and a flag marking those outside u's own cluster."""
        mode = variant["mode"]
        if mode == "global":
            cands = np.delete(self._all, u)
            return cands, np.zeros(len(cands), dtype=bool)
        cl = self.clustering(variant["K"])
        c = cl["labels"][u]
        own = cl["members"][c]
        own = own[own != u]
        if mode == "strict":
            return own, np.zeros(len(own), dtype=bool)
        adj = cl["adj"][c][:variant["J"]]
        outside = np.concatenate([cl["members"][d] for d in adj]) if adj else np.array([], dtype=int)
        cands = np.concatenate([own, outside])
        flag = np.concatenate([np.zeros(len(own), dtype=bool), np.ones(len(outside), dtype=bool)])
        return cands, flag

    # ------------------------------------------------------------------ evaluation
    def evaluate(self, variant):
        """Predict every eligible pair of every target user. Returns (pair table, cost dict)."""
        mode = variant["mode"]
        r_cap = variant.get("R", 0) if mode == "relaxed" else np.inf
        rows = []
        sim_t = pred_t = 0.0
        comps = out_comps = 0
        for u in self.target_idx:
            pairs = self.eval_pairs.get(u)
            if not pairs:
                continue
            t0 = time.perf_counter()
            cands, outside = self.pool(u, variant)
            sims = self.similarities(u, cands, full=(mode == "global")) if len(cands) else np.array([])
            t1 = time.perf_counter()
            comps += len(cands)
            out_comps += int(outside.sum())

            with np.errstate(invalid="ignore"):
                pos = sims > 0
            pc, ps, po = cands[pos], sims[pos], outside[pos]
            order = np.argsort(-ps, kind="stable")
            pc, ps, po = pc[order], ps[order], po[order]
            for item, true_r in pairs:
                pred, n_nb, n_out = np.nan, 0, 0
                idx = np.flatnonzero(self.RbT[item][pc])
                if len(idx):
                    out_f = po[idx]
                    keep = (~out_f) | (np.cumsum(out_f) <= r_cap)
                    sel = idx[keep][:TOP_K_NEIGHBORS]
                    if len(sel):
                        nb, ns = pc[sel], ps[sel]
                        pred = float(np.clip(self.user_means[u] + np.dot(ns, self.Rc[nb, item]) / np.sum(np.abs(ns)), 1.0, 5.0))
                        n_nb, n_out = len(sel), int(po[sel].sum())
                rows.append((int(self.users[u]), int(self.items[item]), true_r, pred, n_nb, n_out))
            t2 = time.perf_counter()
            sim_t += t1 - t0
            pred_t += t2 - t1
        df = pd.DataFrame(rows, columns=["user_id", "item_id", "true", "pred", "n_neighbors", "n_outside_used"])
        cost = dict(sim_time_s=sim_t, pred_time_s=pred_t, comparisons=comps, cross_cluster_comparisons=out_comps)
        return df, cost

    def global_neighbors(self, u, n=NP_N):
        """Top-n positively similar global neighbours (index, similarity) plus the full similarity vector."""
        cands = np.delete(self._all, u)
        sims = self.similarities(u, cands, full=True)
        with np.errstate(invalid="ignore"):
            pos = sims > 0
        pc, ps = cands[pos], sims[pos]
        order = np.argsort(-ps, kind="stable")
        return pc[order][:n], ps[order][:n], cands, sims


def metrics(df, n_eligible):
    """MAE/RMSE on successful predictions only; coverage reported separately."""
    ok = df["pred"].notna()
    err = (df["true"] - df["pred"])[ok]
    return dict(MAE=float(err.abs().mean()), RMSE=float(np.sqrt((err ** 2).mean())),
                n_pred=int(ok.sum()), n_eligible=int(n_eligible),
                coverage_pct=100.0 * ok.sum() / n_eligible)


def common_pair_metrics(dfs):
    """MAE/RMSE of every method restricted to the pairs that ALL methods predicted."""
    keys = None
    for df in dfs.values():
        k = set(map(tuple, df.loc[df["pred"].notna(), ["user_id", "item_id"]].to_numpy()))
        keys = k if keys is None else keys & k
    out = {}
    for name, df in dfs.items():
        mask = [tuple(x) in keys for x in df[["user_id", "item_id"]].to_numpy()]
        sub = df[mask]
        e = sub["true"] - sub["pred"]
        out[name] = dict(n_common=len(sub), MAE_common=float(e.abs().mean()),
                         RMSE_common=float(np.sqrt((e ** 2).mean())))
    return out


def run():
    t_start = time.perf_counter()
    ctx = CFContext("train_full.csv", "test.csv")
    print(f"TEST context: {ctx.m} users, {ctx.n} items, {len(ctx.target_idx)} target users, "
          f"{ctx.n_eligible} eligible test pairs")

    # ---------------------------------------------------------------- tasks 1-4
    gl = {}
    for u in ctx.target_idx:
        gl[u] = ctx.global_neighbors(u)

    primary = ctx.clustering(PRIMARY_K)
    nb_rows = []
    for u in ctx.target_idx:
        idx, sims, cands, all_sims = gl[u]
        co = (ctx.Rbf[idx] @ ctx.Rbf[u]).astype(int)
        for rank, (v, s, c) in enumerate(zip(idx, sims, co), start=1):
            nb_rows.append(dict(user_id=int(ctx.users[u]), rank=rank, neighbor_id=int(ctx.users[v]),
                                similarity=round(float(s), 6), co_rated_items=int(c),
                                target_cluster=int(primary["labels"][u]),
                                neighbor_cluster=int(primary["labels"][v]),
                                same_cluster=bool(primary["labels"][v] == primary["labels"][u])))
    pd.DataFrame(nb_rows).to_csv(os.path.join(OUT_DIR, f"global_top10_neighbors_K{PRIMARY_K}.csv"), index=False)

    np_rows, k_rows = [], []
    for K in K_VALUES:
        cl = ctx.clustering(K)
        vals, excl = [], []
        for u in ctx.target_idx:
            idx = gl[u][0]
            size_c = int((cl["labels"] == cl["labels"][u]).sum()) - 1   # |C(u)| excluding u
            preserved = int(np.sum(cl["labels"][idx] == cl["labels"][u]))
            np_val = preserved / float(NP_N)
            vals.append(np_val)
            excl.append(100.0 * (1 - size_c / (ctx.m - 1)))
            np_rows.append(dict(K=K, user_id=int(ctx.users[u]), activity_group=ctx.group[ctx.users[u]],
                                n_global_neighbors=len(idx), preserved=preserved,
                                excluded=len(idx) - preserved, NP_at_10=np_val,
                                cluster_size_excl_u=size_c, candidates_removed_pct=round(excl[-1], 2)))
        v = np.array(vals)
        k_rows.append(dict(K=K, mean_NP_at_10=v.mean(), median_NP_at_10=np.median(v), min_NP_at_10=v.min(),
                           max_NP_at_10=v.max(), users_with_NP_below_0_5=int((v < 0.5).sum()),
                           mean_candidates_removed_pct=float(np.mean(excl))))
    np_long = pd.DataFrame(np_rows)
    np_long.to_csv(os.path.join(OUT_DIR, "np10_per_user_all_K.csv"), index=False)
    np_by_k = pd.DataFrame(k_rows)
    np_by_k.round(4).to_csv(os.path.join(OUT_DIR, "np10_by_K.csv"), index=False)
    print("\nNP@10 by K (average over the 30 target users):")
    print(np_by_k.round(3).to_string(index=False))

    # ---------------------------------------------------------------- tasks 5-7 (K = PRIMARY_K)
    glob_df, glob_cost = ctx.evaluate(dict(mode="global"))
    strict_df, strict_cost = ctx.evaluate(dict(mode="strict", K=PRIMARY_K))
    g_m, s_m = metrics(glob_df, ctx.n_eligible), metrics(strict_df, ctx.n_eligible)
    print(f"\nGlobal CF  : MAE={g_m['MAE']:.4f} RMSE={g_m['RMSE']:.4f} coverage={g_m['coverage_pct']:.2f}%")
    print(f"Strict K={PRIMARY_K}: MAE={s_m['MAE']:.4f} RMSE={s_m['RMSE']:.4f} coverage={s_m['coverage_pct']:.2f}%")

    both = glob_df.merge(strict_df, on=["user_id", "item_id", "true"], suffixes=("_global", "_strict"))
    both["abs_err_global"] = (both["true"] - both["pred_global"]).abs()
    both["abs_err_strict"] = (both["true"] - both["pred_strict"]).abs()
    common = both.dropna(subset=["pred_global", "pred_strict"]).copy()
    common["abs_err_increase"] = common["abs_err_strict"] - common["abs_err_global"]

    npk = np_long[np_long["K"] == PRIMARY_K].set_index("user_id")
    user_rows = []
    for uid, g in common.groupby("user_id"):
        n_elig_u = int((both["user_id"] == uid).sum())
        n_strict = int(both.loc[both["user_id"] == uid, "pred_strict"].notna().sum())
        user_rows.append(dict(
            user_id=uid, activity_group=npk.loc[uid, "activity_group"], NP_at_10=npk.loc[uid, "NP_at_10"],
            cluster_size=npk.loc[uid, "cluster_size_excl_u"] + 1,
            eligible_pairs=n_elig_u, common_pairs=len(g),
            strict_coverage_pct=round(100.0 * n_strict / n_elig_u, 2),
            MAE_global=g["abs_err_global"].mean(), MAE_strict=g["abs_err_strict"].mean(),
            MAE_increase=g["abs_err_strict"].mean() - g["abs_err_global"].mean()))
    per_user = pd.DataFrame(user_rows).sort_values(["NP_at_10", "user_id"]).reset_index(drop=True)
    per_user.round(4).to_csv(os.path.join(OUT_DIR, f"per_user_np_vs_error_K{PRIMARY_K}.csv"), index=False)

    low5 = per_user.head(5)
    low5_ids = set(low5["user_id"])
    low5_pairs = common[common["user_id"].isin(low5_ids)][
        ["user_id", "item_id", "true", "pred_global", "pred_strict", "abs_err_global", "abs_err_strict"]]
    low5_pairs.round(4).to_csv(os.path.join(OUT_DIR, f"lowest5_np_pair_predictions_K{PRIMARY_K}.csv"), index=False)
    low5.round(4).to_csv(os.path.join(OUT_DIR, f"lowest5_np_users_K{PRIMARY_K}.csv"), index=False)
    print("\nFive users with the lowest NP@10 (global vs cluster-restricted, common pairs):")
    print(low5.round(3).to_string(index=False))

    rho, rho_p = spearmanr(per_user["NP_at_10"], per_user["MAE_increase"])
    pr, pr_p = pearsonr(per_user["NP_at_10"], per_user["MAE_increase"])
    third = len(per_user) // 3
    low_grp, high_grp = per_user.head(third), per_user.tail(third)
    corr = dict(spearman_rho=float(rho), spearman_p=float(rho_p), pearson_r=float(pr), pearson_p=float(pr_p),
                mean_MAE_increase_lowest_third=float(low_grp["MAE_increase"].mean()),
                mean_MAE_increase_highest_third=float(high_grp["MAE_increase"].mean()),
                NP_range_lowest_third=[float(low_grp["NP_at_10"].min()), float(low_grp["NP_at_10"].max())],
                NP_range_highest_third=[float(high_grp["NP_at_10"].min()), float(high_grp["NP_at_10"].max())],
                n_users=len(per_user))
    print("\nNP@10 vs MAE increase (strict - global):", json.dumps(corr, indent=1))

    # ---------------------------------------------------------------- task 8: tune relaxation on VALIDATION
    vctx = CFContext("train_core.csv", "val.csv")
    print(f"\nVALIDATION context: {vctx.m} users, {vctx.n_eligible} validation pairs (K-means refit on train_core)")
    grid = [dict(name="strict", mode="strict", K=PRIMARY_K)]
    for J in J_GRID:
        for R in R_GRID:
            grid.append(dict(name=f"relaxed_J{J}_R{R}", mode="relaxed", K=PRIMARY_K, J=J, R=R))
    v_dfs, v_cost = {}, {}
    for var in grid:
        v_dfs[var["name"]], v_cost[var["name"]] = vctx.evaluate(var)
    v_common = common_pair_metrics(v_dfs)
    val_rows = []
    for var in grid:
        mm = metrics(v_dfs[var["name"]], vctx.n_eligible)
        val_rows.append(dict(config=var["name"], J=var.get("J", 0), R=var.get("R", 0),
                             val_MAE=mm["MAE"], val_RMSE=mm["RMSE"], val_coverage_pct=mm["coverage_pct"],
                             val_MAE_common=v_common[var["name"]]["MAE_common"],
                             val_n_common=v_common[var["name"]]["n_common"],
                             comparisons=v_cost[var["name"]]["comparisons"],
                             cross_cluster_comparisons=v_cost[var["name"]]["cross_cluster_comparisons"]))
    val_df = pd.DataFrame(val_rows)
    val_df.round(4).to_csv(os.path.join(OUT_DIR, "relaxation_validation_grid.csv"), index=False)
    print("\nBoundary-relaxation grid on validation data:")
    print(val_df.round(4).to_string(index=False))
    relaxed_only = val_df[val_df["config"] != "strict"].sort_values(["val_MAE_common", "comparisons"])
    best = relaxed_only.iloc[0]
    best_cfg = dict(K=PRIMARY_K, J=int(best["J"]), R=int(best["R"]), name=best["config"],
                    criterion="lowest validation MAE on pairs predicted by every grid configuration; ties -> fewer comparisons")
    with open(os.path.join(OUT_DIR, "best_relaxation.json"), "w") as f:
        json.dump(best_cfg, f, indent=1)
    print("Selected boundary relaxation:", best_cfg)

    # ---------------------------------------------------------------- task 9: final comparison on TEST
    final = [dict(name="global", mode="global"),
             dict(name="strict", mode="strict", K=PRIMARY_K),
             dict(name=best_cfg["name"], mode="relaxed", K=PRIMARY_K, J=best_cfg["J"], R=best_cfg["R"])]
    t_dfs, t_cost = {"global": glob_df, "strict": strict_df}, {"global": glob_cost, "strict": strict_cost}
    t_dfs[final[2]["name"]], t_cost[final[2]["name"]] = ctx.evaluate(final[2])
    t_common = common_pair_metrics(t_dfs)
    cmp_rows = []
    for name, df in t_dfs.items():
        mm = metrics(df, ctx.n_eligible)
        cmp_rows.append(dict(method=name, **{k: round(v, 4) if isinstance(v, float) else v for k, v in mm.items()},
                             MAE_common=round(t_common[name]["MAE_common"], 4),
                             RMSE_common=round(t_common[name]["RMSE_common"], 4),
                             n_common=t_common[name]["n_common"],
                             similarity_comparisons=t_cost[name]["comparisons"],
                             cross_cluster_comparisons=t_cost[name]["cross_cluster_comparisons"],
                             similarity_time_s=round(t_cost[name]["sim_time_s"], 4),
                             prediction_time_s=round(t_cost[name]["pred_time_s"], 4),
                             total_time_s=round(t_cost[name]["sim_time_s"] + t_cost[name]["pred_time_s"], 4)))
    cmp_df = pd.DataFrame(cmp_rows)
    cmp_df.to_csv(os.path.join(OUT_DIR, "strict_vs_relaxed_vs_global_test.csv"), index=False)
    print("\nTEST comparison (K=%d):" % PRIMARY_K)
    print(cmp_df.to_string(index=False))

    # full grid on test (supplementary, not used for selection)
    sup_rows = []
    for var in grid[1:]:
        d, c = ctx.evaluate(var)
        mm = metrics(d, ctx.n_eligible)
        sup_rows.append(dict(config=var["name"], MAE=round(mm["MAE"], 4), RMSE=round(mm["RMSE"], 4),
                             coverage_pct=round(mm["coverage_pct"], 2), comparisons=c["comparisons"],
                             cross_cluster_comparisons=c["cross_cluster_comparisons"]))
    pd.DataFrame(sup_rows).to_csv(os.path.join(OUT_DIR, "relaxation_grid_test_supplementary.csv"), index=False)

    # per-user effect of relaxing the boundary
    rel_name = final[2]["name"]
    rel = t_dfs[rel_name].merge(strict_df, on=["user_id", "item_id", "true"], suffixes=("_rel", "_strict"))
    rel = rel.dropna(subset=["pred_rel", "pred_strict"])
    rel["e_rel"] = (rel["true"] - rel["pred_rel"]).abs()
    rel["e_strict"] = (rel["true"] - rel["pred_strict"]).abs()
    pu = rel.groupby("user_id")[["e_strict", "e_rel"]].mean()
    n_better, n_worse = int((pu["e_rel"] < pu["e_strict"] - 1e-12).sum()), int((pu["e_rel"] > pu["e_strict"] + 1e-12).sum())
    pair_better = int((rel["e_rel"] < rel["e_strict"] - 1e-12).sum())
    pair_worse = int((rel["e_rel"] > rel["e_strict"] + 1e-12).sum())
    rel_eff = dict(users_improved=n_better, users_worsened=n_worse, users_equal=len(pu) - n_better - n_worse,
                   pairs_improved=pair_better, pairs_worsened=pair_worse, pairs_total=len(rel))
    print("\nEffect of restoring outside neighbours (relaxed vs strict):", rel_eff)

    # pool preservation: share of the global top-10 reachable by each relaxation width J
    pool_rows = []
    for J in [0] + J_GRID:
        vals = []
        for u in ctx.target_idx:
            idx = gl[u][0]
            c = primary["labels"][u]
            reach = {c} | set(primary["adj"][c][:J]) if J else {c}
            vals.append(np.mean([primary["labels"][v] in reach for v in idx]) if len(idx) else np.nan)
        pool_rows.append(dict(J=J, mean_share_of_global_top10_reachable=float(np.nanmean(vals))))
    pool_df = pd.DataFrame(pool_rows)
    pool_df.round(4).to_csv(os.path.join(OUT_DIR, "relaxation_neighbor_reach.csv"), index=False)

    # ---------------------------------------------------------------- evidence for Q3.5
    ev_rows = []
    for u in ctx.target_idx:
        _, _, cands, sims = gl[u]
        lab = primary["labels"]
        same = lab[cands] == lab[u]
        with np.errstate(invalid="ignore"):
            s_in, s_out = sims[same & (sims > 0)], sims[~same & (sims > 0)]
        ev_rows.append(dict(user_id=int(ctx.users[u]),
                            max_sim_same_cluster=float(s_in.max()) if len(s_in) else np.nan,
                            median_sim_same_cluster=float(np.median(s_in)) if len(s_in) else np.nan,
                            max_sim_other_cluster=float(s_out.max()) if len(s_out) else np.nan,
                            n_other_cluster_more_similar_than_median_same=int(np.sum(s_out > np.median(s_in))) if len(s_in) else 0))
    q35 = pd.DataFrame(ev_rows)
    q35.round(4).to_csv(os.path.join(OUT_DIR, "q3_5_cross_cluster_similarity_evidence.csv"), index=False)

    # ---------------------------------------------------------------- figures
    colors = {"low": "#c05621", "medium": "#2b6cb0", "high": "#2f855a"}
    srt = per_user.sort_values("NP_at_10")
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(range(len(srt)), srt["NP_at_10"], color=[colors[g] for g in srt["activity_group"]], edgecolor="black")
    ax.axhline(srt["NP_at_10"].mean(), color="black", ls="--", label=f"mean = {srt['NP_at_10'].mean():.2f}")
    ax.set_xticks(range(len(srt)))
    ax.set_xticklabels(srt["user_id"].astype(str), rotation=90, fontsize=7)
    ax.set_xlabel("Target user id (sorted by NP@10)")
    ax.set_ylabel("NP@10")
    ax.set_title(f"Neighbor preservation per target user (K = {PRIMARY_K})", fontweight="bold")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()]
    ax.legend(handles + [ax.lines[0]], [f"{g} activity" for g in colors] + [ax.lines[0].get_label()])
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "np10_per_user.png"), dpi=200)
    plt.close()

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(np_by_k["K"], np_by_k["mean_NP_at_10"], marker="o", color="#2b6cb0", label="mean NP@10")
    ax.plot(np_by_k["K"], 1 - np_by_k["mean_candidates_removed_pct"] / 100.0, marker="s", ls="--",
            color="#c05621", label="share of candidates kept (|C(u)|/(m-1))")
    ax.set_xlabel("Number of clusters K")
    ax.set_ylabel("Fraction")
    ax.set_title("Neighbor preservation vs. number of clusters", fontweight="bold")
    ax.grid(alpha=0.35)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "np10_vs_K.png"), dpi=200)
    plt.close()

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(per_user["NP_at_10"], per_user["MAE_increase"],
               c=[colors[g] for g in per_user["activity_group"]], edgecolor="black")
    if per_user["NP_at_10"].nunique() > 1:
        a, b = np.polyfit(per_user["NP_at_10"], per_user["MAE_increase"], 1)
        xs = np.linspace(per_user["NP_at_10"].min(), per_user["NP_at_10"].max(), 20)
        ax.plot(xs, a * xs + b, color="black", ls="--", label=f"linear trend, Spearman rho = {rho:.2f}")
        ax.legend()
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xlabel("NP@10 of the target user")
    ax.set_ylabel("MAE(strict cluster) - MAE(global)  [common pairs]")
    ax.set_title(f"Does low neighbor preservation mean larger error? (K = {PRIMARY_K})", fontweight="bold")
    ax.grid(alpha=0.35)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "np10_vs_error_increase.png"), dpi=200)
    plt.close()

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for _, r in cmp_df.iterrows():
        ax.scatter(r["similarity_comparisons"], r["MAE_common"], s=90, label=r["method"], edgecolor="black")
    ax.set_xlabel("Similarity computations for the 30 target users")
    ax.set_ylabel("MAE on common predicted pairs")
    ax.set_title("Accuracy vs. computation: global, strict, boundary-relaxed", fontweight="bold")
    ax.grid(alpha=0.35)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "strict_vs_relaxed_tradeoff.png"), dpi=200)
    plt.close()

    # ---------------------------------------------------------------- written answers with computed evidence
    write_answers(ctx, primary, np_by_k, per_user, low5, corr, cmp_df, best_cfg, rel_eff, pool_df, q35, gl)
    print(f"\nSaved all Section 3 Part 2 outputs to {OUT_DIR}  ({time.perf_counter() - t_start:.1f}s)")


def write_answers(ctx, primary, np_by_k, per_user, low5, corr, cmp_df, best_cfg, rel_eff, pool_df, q35, gl):
    """Q3.5 - Q3.8 with numerical evidence produced by this run."""
    def fmt(x, d=3):
        return f"{x:.{d}f}"

    k_row = np_by_k[np_by_k["K"] == PRIMARY_K].iloc[0]
    n_gt = int((q35["max_sim_other_cluster"] > q35["median_sim_same_cluster"]).sum())
    n_gt_max = int((q35["max_sim_other_cluster"] > q35["max_sim_same_cluster"]).sum())
    worst = per_user.iloc[0]
    wu = ctx.u2i[int(worst["user_id"])]
    idx, sims, cands, all_sims = gl[wu]
    lab = primary["labels"]
    out_nb = [(v, s) for v, s in zip(idx, sims) if lab[v] != lab[wu]]
    ex = ""
    if out_nb:
        v, s = out_nb[0]
        same_mask = lab[cands] == lab[wu]
        with np.errstate(invalid="ignore"):
            cand_in = np.flatnonzero(same_mask & (all_sims > 0) & (all_sims < s))
        if len(cand_in):
            w = cand_in[np.argmax(all_sims[cand_in])]
            ex = (f"Example: target user {int(ctx.users[wu])} (cluster {int(lab[wu])}) has global neighbour "
                  f"{int(ctx.users[v])} in cluster {int(lab[v])} with similarity {s:.3f}, while the most similar user "
                  f"inside the same cluster that is less similar than that neighbour is {int(ctx.users[cands[w]])} "
                  f"with similarity {all_sims[w]:.3f}. Two users in different clusters are therefore more similar than "
                  f"two users in the same cluster.")
    g = cmp_df.set_index("method")
    rname = best_cfg["name"]
    lines = [
        "# Section 3, Part 2 - Missing Neighbor Problem: answers with evidence",
        "Name: Omar Fakka | Student ID: 222200019",
        "",
        f"All numbers below are generated by `section3_part2.py` (K = {PRIMARY_K} unless stated, seed 425).",
        "",
        "## Q3.5 Can two users in different clusters be more similar than two users in the same cluster?",
        "Yes. Clustering uses only three aggregate features (mean rating, log activity, rating spread), not the rating "
        "vectors that the similarity measure compares.",
        f"- For {n_gt} of {len(q35)} target users, the most similar user outside their cluster is more similar than the "
        f"median user inside their cluster; for {n_gt_max} users it is even more similar than the best in-cluster user.",
        ex,
        "",
        "## Q3.6 Clustering removes ~80% of candidate neighbours but keeps only 40% of the top-10: a good trade-off?",
        "Not necessarily. Removing candidates is only a gain if the removed ones are mostly useless.",
        f"- At K = {PRIMARY_K} clustering removes {fmt(k_row['mean_candidates_removed_pct'], 1)}% of the candidates on average "
        f"while the average NP@10 is {fmt(k_row['mean_NP_at_10'])}, i.e. {fmt(100 * (1 - k_row['mean_NP_at_10']), 1)}% of the "
        f"globally best neighbours are lost.",
        f"- Measured on the test set, strict clustering gives MAE {fmt(g.loc['strict', 'MAE_common'], 4)} against "
        f"{fmt(g.loc['global', 'MAE_common'], 4)} for global CF (common pairs) and coverage "
        f"{fmt(g.loc['strict', 'coverage_pct'], 2)}% against {fmt(g.loc['global', 'coverage_pct'], 2)}%.",
        "- Whether the trade-off is acceptable depends on that accuracy/coverage loss versus the saved computation (Part 3).",
        "",
        "## Q3.7 Does restoring the excluded neighbours always improve prediction accuracy?",
        f"No. With boundary relaxation ({rname}) the MAE on common pairs is {fmt(g.loc[rname, 'MAE_common'], 4)} versus "
        f"{fmt(g.loc['strict', 'MAE_common'], 4)} for strict clustering and {fmt(g.loc['global', 'MAE_common'], 4)} for global CF.",
        f"- Per user: {rel_eff['users_improved']} users improved, {rel_eff['users_worsened']} got worse and "
        f"{rel_eff['users_equal']} were unchanged; per prediction: {rel_eff['pairs_improved']} improved, "
        f"{rel_eff['pairs_worsened']} worsened out of {rel_eff['pairs_total']}.",
        "- Restored neighbours are similar on the co-rated items but may rate the target item differently, and the "
        "outside-cluster similarities are often based on few co-ratings, so more neighbours do not guarantee better predictions.",
        "",
        "## Q3.8 How does the number of clusters affect the probability of excluding useful neighbours?",
        "More clusters give smaller clusters, so a larger share of the global top-10 falls outside the target's cluster.",
        np_by_k[["K", "mean_NP_at_10", "mean_candidates_removed_pct"]].round(3).to_markdown(index=False)
        if hasattr(pd.DataFrame, "to_markdown") and _has_tabulate() else np_by_k[["K", "mean_NP_at_10", "mean_candidates_removed_pct"]].round(3).to_string(index=False),
        "",
        "## Is low NP@10 associated with larger prediction error? (tasks 5-7)",
        f"- Spearman rho between NP@10 and the MAE increase (strict - global) over the {corr['n_users']} target users: "
        f"{fmt(corr['spearman_rho'])} (p = {fmt(corr['spearman_p'])}); Pearson r = {fmt(corr['pearson_r'])} "
        f"(p = {fmt(corr['pearson_p'])}).",
        f"- Mean MAE increase of the lowest-NP third: {fmt(corr['mean_MAE_increase_lowest_third'], 4)}; "
        f"of the highest-NP third: {fmt(corr['mean_MAE_increase_highest_third'], 4)}.",
        ("- Verdict: the lowest-NP users do lose more accuracy on average, but the correlation over all users is "
         "weak and not statistically significant (p > 0.05), so low NP@10 alone does not reliably predict a larger error."
         if corr["spearman_p"] > 0.05 else
         "- Verdict: the association between low NP@10 and larger error is statistically significant (p <= 0.05)."),
        "",
        "## Boundary relaxation reach (share of the global top-10 inside the searched pool)",
        pool_df.round(3).to_string(index=False),
    ]
    with open(os.path.join(OUT_DIR, "section3_part2_answers.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def _has_tabulate():
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    run()
