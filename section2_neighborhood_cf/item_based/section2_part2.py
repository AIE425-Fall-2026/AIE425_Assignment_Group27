# Group 27 — Track D (Shared): Omar Ahmed (222200019), Ahmed Elsayed (222100036), Mahmoud Abdallah (223102112)

import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.sparse import csr_matrix

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SPLIT_CANDIDATES = [
    os.path.join(BASE_DIR, "results", "splits"),
    os.path.join(BASE_DIR, "results", "section2_part1", "splits"),
]
SPLIT_DIR = next((p for p in SPLIT_CANDIDATES if os.path.isdir(p)), SPLIT_CANDIDATES[0])
OUT_DIR = os.path.join(BASE_DIR, "results", "section2_part2")
os.makedirs(OUT_DIR, exist_ok=True)

SEED = 425
BETAS = [0, 5, 10, 20, 40]  # 0 = no discounting
TOP_K_USER = 20
BETA_USER = 20
TOP_K_ITEM = 20


def build_matrices(df, u2i, it2i, m, n):
    rows = df["user_id"].map(u2i).to_numpy()
    cols = df["item_id"].map(it2i).to_numpy()
    vals = df["rating"].to_numpy(dtype=np.float64)

    R_raw = csr_matrix((vals, (rows, cols)), shape=(m, n))
    R_bin = csr_matrix((np.ones_like(vals), (rows, cols)), shape=(m, n))

    u_counts = np.asarray(R_bin.sum(axis=1)).ravel()
    u_sums = np.asarray(R_raw.sum(axis=1)).ravel()
    user_means = np.divide(u_sums, u_counts, out=np.zeros(m), where=u_counts > 0)

    it_counts = np.asarray(R_bin.sum(axis=0)).ravel()
    it_sums = np.asarray(R_raw.sum(axis=0)).ravel()
    item_means = np.divide(it_sums, it_counts, out=np.zeros(n), where=it_counts > 0)

    R_u_centered = csr_matrix((vals - user_means[rows], (rows, cols)), shape=(m, n))
    R_it_centered = csr_matrix((vals - item_means[cols], (rows, cols)), shape=(m, n))
    return R_raw, R_bin, R_u_centered, R_it_centered, user_means, item_means, u_counts, it_counts


def compute_adjusted_cosine_matrix(R_u_centered, R_bin):
    """Item-item adjusted cosine using user-mean-centered ratings (full training norms)."""
    t0 = time.perf_counter()
    dot_mat = (R_u_centered.T @ R_u_centered).toarray()
    co_mat = (R_bin.T @ R_bin).toarray()
    norms = np.sqrt(np.asarray(R_u_centered.power(2).sum(axis=0)).ravel())
    denom = np.outer(norms, norms)

    sim_mat = np.zeros_like(dot_mat, dtype=np.float64)
    valid = (denom > 0) & (co_mat > 0)
    sim_mat[valid] = dot_mat[valid] / denom[valid]
    np.fill_diagonal(sim_mat, 0.0)
    np.fill_diagonal(co_mat, 0.0)
    sim_time = time.perf_counter() - t0
    return sim_mat, co_mat, sim_time


def apply_discount(sim_mat, co_mat, beta):
    if beta <= 0:
        return sim_mat.copy()
    discount = np.minimum(co_mat, float(beta)) / float(beta)
    return sim_mat * discount


def predict_item_cf(eval_pairs, S_mat, R_it_centered, R_bin, item_means, k=TOP_K_ITEM):
    """Item-based CF prediction: r_hat(u,i) = mean_i + sum(sim(i,j)*(r_uj - mean_j)) / sum(|sim(i,j)|)."""
    t0 = time.perf_counter()
    preds = {}
    abs_err, sq_err = [], []
    n_elig = 0

    for u, items in eval_pairs.items():
        if not items:
            continue
        u_rated_cols = R_bin.getrow(u).indices
        if len(u_rated_cols) == 0:
            n_elig += len(items)
            continue
        u_it_cent = R_it_centered[u, u_rated_cols].toarray().ravel()

        for item_idx, true_r in items:
            n_elig += 1
            sims = S_mat[item_idx, u_rated_cols]
            pos = sims > 0
            if not np.any(pos):
                continue
            p_sims = sims[pos]
            p_cent = u_it_cent[pos]
            if len(p_sims) > k:
                top_idx = np.argpartition(p_sims, -k)[-k:]
                p_sims = p_sims[top_idx]
                p_cent = p_cent[top_idx]
            ssum = np.sum(np.abs(p_sims))
            if ssum == 0:
                continue
            pred_r = float(np.clip(item_means[item_idx] + np.dot(p_sims, p_cent) / ssum, 1.0, 5.0))
            preds[(u, item_idx)] = pred_r
            err = true_r - pred_r
            abs_err.append(abs(err))
            sq_err.append(err ** 2)

    pred_time = time.perf_counter() - t0
    mae = float(np.mean(abs_err)) if abs_err else np.nan
    rmse = float(np.sqrt(np.mean(sq_err))) if sq_err else np.nan
    cov = (len(preds) / n_elig * 100.0) if n_elig > 0 else 0.0
    return mae, rmse, cov, pred_time, preds, n_elig


def predict_user_cf(target_u_idx, eval_pairs, R_u_centered, R_bin, user_means, beta=BETA_USER, k=TOP_K_USER):
    """Best User-Based CF baseline (mean-centered cosine, beta=20, k=20)."""
    t0 = time.perf_counter()
    row_norms = np.sqrt(np.asarray(R_u_centered.power(2).sum(axis=1)).ravel())
    all_idx = np.arange(R_u_centered.shape[0])
    preds = {}
    abs_err, sq_err = [], []
    n_elig = 0

    for u in target_u_idx:
        items = eval_pairs.get(u, [])
        if not items:
            continue
        n_elig += len(items)
        cands = all_idx[all_idx != u]
        dots = (R_u_centered[cands] @ R_u_centered.getrow(u).T).toarray().ravel()
        co = (R_bin[cands] @ R_bin.getrow(u).T).toarray().ravel()
        denom = row_norms[u] * row_norms[cands]

        sims = np.zeros(len(cands), dtype=np.float64)
        valid = (denom > 0) & (co > 0)
        sims[valid] = (dots[valid] / denom[valid]) * (np.minimum(co[valid], float(beta)) / float(beta))

        pos = sims > 0
        pos_cands, pos_sims = cands[pos], sims[pos]
        if len(pos_cands) == 0:
            continue
        order = np.argsort(pos_sims)[::-1]
        pos_cands, pos_sims = pos_cands[order], pos_sims[order]

        for item_idx, true_r in items:
            rated = R_bin[pos_cands, item_idx].toarray().ravel() > 0
            if not np.any(rated):
                continue
            nbrs = pos_cands[rated][:k]
            nsims = pos_sims[rated][:k]
            ncent = R_u_centered[nbrs, item_idx].toarray().ravel()
            ssum = np.sum(np.abs(nsims))
            if ssum == 0:
                continue
            pred_r = float(np.clip(user_means[u] + np.dot(nsims, ncent) / ssum, 1.0, 5.0))
            preds[(u, item_idx)] = pred_r
            err = true_r - pred_r
            abs_err.append(abs(err))
            sq_err.append(err ** 2)

    runtime = time.perf_counter() - t0
    mae = float(np.mean(abs_err)) if abs_err else np.nan
    rmse = float(np.sqrt(np.mean(sq_err))) if sq_err else np.nan
    cov = (len(preds) / n_elig * 100.0) if n_elig > 0 else 0.0
    return mae, rmse, cov, runtime, preds, n_elig


def select_20_target_items(train_df, test_df, it2i, seed=SEED):
    rng = np.random.default_rng(seed)
    tr_stats = train_df.groupby("item_id")["rating"].agg(["count", "mean"]).rename(
        columns={"count": "train_count", "mean": "train_mean"}
    )
    te_counts = test_df.groupby("item_id")["rating"].count().rename("test_count")
    stats = tr_stats.join(te_counts, how="inner").reset_index()
    stats = stats[stats["item_id"].isin(it2i)]

    pop_thresh = stats["train_count"].quantile(0.80)
    pop_pool = stats[(stats["train_count"] >= pop_thresh) & (stats["test_count"] >= 10)]["item_id"].to_numpy()
    infreq_pool = stats[(stats["train_count"] >= 5) & (stats["train_count"] <= 30) & (stats["test_count"] >= 3)]["item_id"].to_numpy()
    if len(infreq_pool) < 10:
        infreq_pool = stats[(stats["train_count"] <= 40) & (stats["test_count"] >= 2)]["item_id"].to_numpy()

    chosen_pop = rng.choice(pop_pool, size=10, replace=False)
    chosen_infreq = rng.choice(infreq_pool, size=10, replace=False)

    sel = stats[stats["item_id"].isin(np.concatenate([chosen_pop, chosen_infreq]))].copy()
    sel["popularity_group"] = np.where(sel["item_id"].isin(chosen_pop), "popular", "infrequent")
    sel = sel.sort_values(["popularity_group", "train_count"], ascending=[False, False]).reset_index(drop=True)
    return sel


def top_k_similar_items(S_mat, co_mat, item_idx, i2it, k=10):
    row = S_mat[item_idx]
    pos = np.where(row > 0)[0]
    if len(pos) == 0:
        return []
    order = pos[np.argsort(row[pos])[::-1][:k]]
    return [(int(i2it[j]), float(row[j]), int(co_mat[item_idx, j])) for j in order]


def run_section2_part2():
    train_full = pd.read_csv(os.path.join(SPLIT_DIR, "train_full.csv"))
    test_df = pd.read_csv(os.path.join(SPLIT_DIR, "test.csv"))
    train_core = pd.read_csv(os.path.join(SPLIT_DIR, "train_core.csv"))
    val_df = pd.read_csv(os.path.join(SPLIT_DIR, "val.csv"))
    target_users = pd.read_csv(os.path.join(SPLIT_DIR, "target_users.csv"))["user_id"].to_numpy()

    unique_users = np.sort(train_full["user_id"].unique())
    unique_items = np.sort(train_full["item_id"].unique())
    u2i = {u: idx for idx, u in enumerate(unique_users)}
    it2i = {it: idx for idx, it in enumerate(unique_items)}
    i2u = {idx: u for u, idx in u2i.items()}
    i2it = {idx: it for it, idx in it2i.items()}
    m, n = len(unique_users), len(unique_items)
    target_u_idx = [u2i[u] for u in target_users if u in u2i]

    # Build eval pair dicts for the 30 target users
    def build_pairs(df):
        d = {}
        for row in df.itertuples(index=False):
            if row.user_id in u2i and row.item_id in it2i:
                ui = u2i[row.user_id]
                if ui in target_u_idx:
                    d.setdefault(ui, []).append((it2i[row.item_id], float(row.rating)))
        return d

    val_pairs = build_pairs(val_df)
    test_pairs = build_pairs(test_df)
    true_test_lookup = {(u, it): r for u, lst in test_pairs.items() for it, r in lst}

    # --- Case Study 1: Select 20 target items & compute Adjusted Cosine ---
    target_items_df = select_20_target_items(train_full, test_df, it2i)
    target_items_df.to_csv(os.path.join(OUT_DIR, "target_items_20.csv"), index=False)
    target_it_idx = [it2i[it] for it in target_items_df["item_id"]]

    _, R_bin_f, R_uc_f, R_ic_f, u_means_f, it_means_f, u_cnt_f, it_cnt_f = build_matrices(train_full, u2i, it2i, m, n)
    S_raw_f, co_f, sim_time_f = compute_adjusted_cosine_matrix(R_uc_f, R_bin_f)

    # Top-10 similar items (raw adjusted cosine)
    top10_rows = []
    raw_top10_sets = {}
    for row in target_items_df.itertuples(index=False):
        idx = it2i[row.item_id]
        nbrs = top_k_similar_items(S_raw_f, co_f, idx, i2it, k=10)
        raw_top10_sets[idx] = {x[0] for x in nbrs}
        for rank, (nid, sim_val, co_val) in enumerate(nbrs, 1):
            top10_rows.append({
                "target_item_id": row.item_id, "popularity_group": row.popularity_group,
                "rank": rank, "neighbor_item_id": nid,
                "adj_cosine": round(sim_val, 4), "common_raters": co_val,
            })
    pd.DataFrame(top10_rows).to_csv(os.path.join(OUT_DIR, "case1_top10_similar_items.csv"), index=False)

    # Best User-Based CF baseline on test_pairs
    u_mae, u_rmse, u_cov, u_time, u_preds, n_elig_test = predict_user_cf(
        target_u_idx, test_pairs, R_uc_f, R_bin_f, u_means_f, beta=BETA_USER, k=TOP_K_USER
    )

    # --- Case Study 2: Validation selection of beta + Test evaluation ---
    _, R_bin_c, R_uc_c, R_ic_c, _, it_means_c, _, _ = build_matrices(train_core, u2i, it2i, m, n)
    S_raw_c, co_c, _ = compute_adjusted_cosine_matrix(R_uc_c, R_bin_c)

    beta_rows = []
    test_preds_by_beta = {}
    for beta in BETAS:
        S_val = apply_discount(S_raw_c, co_c, beta)
        v_mae, v_rmse, v_cov, _, _, _ = predict_item_cf(val_pairs, S_val, R_ic_c, R_bin_c, it_means_c)

        S_test = apply_discount(S_raw_f, co_f, beta)
        t_mae, t_rmse, t_cov, t_pred_time, t_preds, _ = predict_item_cf(test_pairs, S_test, R_ic_f, R_bin_f, it_means_f)
        test_preds_by_beta[beta] = t_preds

        # Neighbor replacement % on the 20 target items
        rep_rates = []
        for idx in target_it_idx:
            new_set = {x[0] for x in top_k_similar_items(S_test, co_f, idx, i2it, k=10)}
            base_set = raw_top10_sets[idx]
            if len(base_set) > 0:
                rep_rates.append((1.0 - len(base_set & new_set) / len(base_set)) * 100.0)
        avg_rep = float(np.mean(rep_rates)) if rep_rates else 0.0

        beta_rows.append({
            "beta": beta, "val_MAE": round(v_mae, 4), "val_RMSE": round(v_rmse, 4),
            "val_coverage_pct": round(v_cov, 2),
            "test_MAE": round(t_mae, 4), "test_RMSE": round(t_rmse, 4),
            "test_coverage_pct": round(t_cov, 2),
            "top10_replaced_pct": round(avg_rep, 2),
            "sim_time_sec": round(sim_time_f, 4), "pred_time_sec": round(t_pred_time, 4),
            "total_time_sec": round(sim_time_f + t_pred_time, 4),
        })

    beta_df = pd.DataFrame(beta_rows)
    beta_df.to_csv(os.path.join(OUT_DIR, "case2_item_discount_results.csv"), index=False)
    print("=== Case Study 2: Item-Based CF Across Discount Thresholds (beta) ===")
    print(beta_df.to_string(index=False))

    # Best beta selected by lowest val_MAE (among discounted betas > 0, or overall)
    best_row = beta_df.loc[beta_df["val_MAE"].idxmin()]
    best_beta = int(best_row["beta"])
    best_item_preds = test_preds_by_beta[best_beta]
    raw_item_preds = test_preds_by_beta[0]

    # --- Head-to-head comparison on identical common test pairs ---
    def common_metrics(preds_a, preds_b):
        common = sorted(set(preds_a.keys()) & set(preds_b.keys()))
        err_a = np.array([true_test_lookup[k] - preds_a[k] for k in common])
        err_b = np.array([true_test_lookup[k] - preds_b[k] for k in common])
        return (
            len(common),
            float(np.mean(np.abs(err_a))), float(np.sqrt(np.mean(err_a ** 2))),
            float(np.mean(np.abs(err_b))), float(np.sqrt(np.mean(err_b ** 2))),
        )

    n_comm_raw, u_cmae_raw, u_crmse_raw, i_cmae_raw, i_crmse_raw = common_metrics(u_preds, raw_item_preds)
    n_comm_best, u_cmae_best, u_crmse_best, i_cmae_best, i_crmse_best = common_metrics(u_preds, best_item_preds)

    raw_row = beta_df[beta_df["beta"] == 0].iloc[0]
    dense_user_mb = (m * m * 8) / (1024 ** 2)
    dense_item_mb = (n * n * 8) / (1024 ** 2)

    comp_df = pd.DataFrame([
        {
            "method": f"Best_User_CF (beta={BETA_USER}, k={TOP_K_USER})",
            "full_MAE": round(u_mae, 4), "full_RMSE": round(u_rmse, 4),
            "coverage_pct": round(u_cov, 2), "n_pred": len(u_preds),
            "common_MAE": round(u_cmae_best, 4), "common_RMSE": round(u_crmse_best, 4),
            "n_common": n_comm_best, "runtime_sec": round(u_time, 4),
            "est_dense_sim_MB": round(dense_user_mb, 2),
        },
        {
            "method": f"Item_CF_Raw (beta=0, k={TOP_K_ITEM})",
            "full_MAE": raw_row["test_MAE"], "full_RMSE": raw_row["test_RMSE"],
            "coverage_pct": raw_row["test_coverage_pct"], "n_pred": len(raw_item_preds),
            "common_MAE": round(i_cmae_raw, 4), "common_RMSE": round(i_crmse_raw, 4),
            "n_common": n_comm_raw, "runtime_sec": raw_row["total_time_sec"],
            "est_dense_sim_MB": round(dense_item_mb, 2),
        },
        {
            "method": f"Best_Item_CF (beta={best_beta}, k={TOP_K_ITEM})",
            "full_MAE": best_row["test_MAE"], "full_RMSE": best_row["test_RMSE"],
            "coverage_pct": best_row["test_coverage_pct"], "n_pred": len(best_item_preds),
            "common_MAE": round(i_cmae_best, 4), "common_RMSE": round(i_crmse_best, 4),
            "n_common": n_comm_best, "runtime_sec": best_row["total_time_sec"],
            "est_dense_sim_MB": round(dense_item_mb, 2),
        },
    ])
    comp_df.to_csv(os.path.join(OUT_DIR, "case2_best_user_vs_best_item.csv"), index=False)
    print("\n=== Head-to-Head: Best User-Based CF vs. Item-Based CF ===")
    print(comp_df.to_string(index=False))

    # --- Case Study 1 Task 7: Large prediction differences ---
    diff_rows = []
    for (u, it) in (set(u_preds.keys()) & set(best_item_preds.keys())):
        up, ip = u_preds[(u, it)], best_item_preds[(u, it)]
        tr = true_test_lookup[(u, it)]
        diff_rows.append({
            "user_id": int(i2u[u]), "item_id": int(i2it[it]), "true_rating": tr,
            "user_cf_pred": round(up, 4), "item_cf_pred": round(ip, 4),
            "abs_pred_diff": round(abs(up - ip), 4),
            "user_cf_abs_err": round(abs(tr - up), 4),
            "item_cf_abs_err": round(abs(tr - ip), 4),
            "user_train_count": int(u_cnt_f[u]), "item_train_count": int(it_cnt_f[it]),
            "user_mean": round(float(u_means_f[u]), 3), "item_mean": round(float(it_means_f[it]), 3),
        })
    diff_df = pd.DataFrame(diff_rows).sort_values("abs_pred_diff", ascending=False).head(15)
    diff_df.to_csv(os.path.join(OUT_DIR, "case1_large_prediction_diffs.csv"), index=False)
    print("\n=== Top 5 Largest Prediction Differences (User CF vs. Item CF) ===")
    print(diff_df.head(5).to_string(index=False))

    # --- Case Study 2 Task 6: Discounting effectiveness (Popular vs. Infrequent items) ---
    pop_cut = np.quantile(it_cnt_f[it_cnt_f > 0], 0.75)
    infreq_cut = np.quantile(it_cnt_f[it_cnt_f > 0], 0.50)

    pop_rows = []
    for group_name, mask_fn in [
        ("Popular (Top 25% count)", lambda c: c >= pop_cut),
        ("Moderate (50%-75%)", lambda c: (c > infreq_cut) & (c < pop_cut)),
        ("Infrequent (Bottom 50%)", lambda c: c <= infreq_cut),
    ]:
        for b_label, p_dict in [("Raw (beta=0)", raw_item_preds), (f"Discounted (beta={best_beta})", best_item_preds)]:
            grp_keys = [k for k in true_test_lookup if mask_fn(it_cnt_f[k[1]])]
            pred_keys = [k for k in grp_keys if k in p_dict]
            errs = np.array([true_test_lookup[k] - p_dict[k] for k in pred_keys])
            pop_rows.append({
                "item_group": group_name, "config": b_label,
                "n_eligible": len(grp_keys), "n_predicted": len(pred_keys),
                "coverage_pct": round(len(pred_keys) / len(grp_keys) * 100.0, 2) if grp_keys else 0.0,
                "MAE": round(float(np.mean(np.abs(errs))), 4) if len(errs) else np.nan,
                "RMSE": round(float(np.sqrt(np.mean(errs ** 2))), 4) if len(errs) else np.nan,
            })

    # Also neighbor replacement % on 20 target items split by popular vs infrequent
    S_best_f = apply_discount(S_raw_f, co_f, best_beta)
    for grp in ["popular", "infrequent"]:
        sub_idx = [it2i[it] for it in target_items_df[target_items_df["popularity_group"] == grp]["item_id"]]
        reps = []
        for idx in sub_idx:
            new_s = {x[0] for x in top_k_similar_items(S_best_f, co_f, idx, i2it, k=10)}
            old_s = raw_top10_sets[idx]
            if old_s:
                reps.append((1.0 - len(old_s & new_s) / len(old_s)) * 100.0)
        print(f"20-Target-Items Top-10 Neighbor Replacement ({grp}, beta={best_beta}): {np.mean(reps):.2f}%")

    pop_df = pd.DataFrame(pop_rows)
    pop_df.to_csv(os.path.join(OUT_DIR, "case2_popular_vs_infrequent_discount.csv"), index=False)
    print("\n=== Discounting Effect: Popular vs. Infrequent Items ===")
    print(pop_df.to_string(index=False))

    # --- Plot ---
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    axes[0].plot(beta_df["beta"], beta_df["val_MAE"], marker="o", label="Validation MAE", color="#2b6cb0")
    axes[0].plot(beta_df["beta"], beta_df["test_MAE"], marker="s", label="Test MAE", color="#c53030")
    axes[0].set_title("Item-Based CF: MAE vs. Discount Threshold (beta)", fontweight="bold")
    axes[0].set_xlabel("Discount Threshold (beta)")
    axes[0].set_ylabel("MAE")
    axes[0].legend()
    axes[0].grid(True, alpha=0.35)

    axes[1].plot(beta_df["beta"], beta_df["top10_replaced_pct"], marker="^", color="#2f855a")
    axes[1].set_title("Top-10 Similar Items Replaced (%) vs. beta", fontweight="bold")
    axes[1].set_xlabel("Discount Threshold (beta)")
    axes[1].set_ylabel("Neighbors Replaced (%)")
    axes[1].grid(True, alpha=0.35)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "item_cf_discount_analysis.png"), dpi=220)
    plt.close()

    with open(os.path.join(OUT_DIR, "README.txt"), "w", encoding="utf-8") as f:
        f.write(
            "Name: Ahmed Elsayed Elshenawy | Student ID: 222100036\n"
            "Track D â€” Section 2, Part 2: Item-Based Collaborative Filtering\n"
            f"Best validation beta selected: {best_beta} (k={TOP_K_ITEM})\n"
        )
    print(f"\nSaved all Section 2 Part 2 outputs to {OUT_DIR}")


if __name__ == "__main__":
    run_section2_part2()
