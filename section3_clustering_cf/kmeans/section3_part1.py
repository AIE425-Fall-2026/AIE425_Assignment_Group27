# Name: Ahmed Elsayed Elshenawy | Student ID: 222100036
# Track C — Section 3, Part 1: Clustering Quality Versus Recommendation Quality

import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.sparse import csr_matrix

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SPLIT_CANDIDATES = [
    os.path.join(BASE_DIR, "AIE425-Assigment-member3_section2_part1", "results", "splits"),
    os.path.join(BASE_DIR, "results", "splits"),
]
SPLIT_DIR = next((p for p in SPLIT_CANDIDATES if os.path.isdir(p)), SPLIT_CANDIDATES[0])
OUT_DIR = os.path.join(BASE_DIR, "results", "section3_part1")
os.makedirs(OUT_DIR, exist_ok=True)

SEED = 425
K_VALUES = [5, 10, 15, 20, 30, 50]
TOP_K_NEIGHBORS = 20
BETA = 20


def kmeans_from_scratch(X, k, seed=SEED, max_iter=100, tol=1e-4):
    rng = np.random.default_rng(seed)
    n_samples = X.shape[0]
    centroids = np.empty((k, X.shape[1]), dtype=np.float64)
    centroids[0] = X[rng.integers(0, n_samples)]

    for c in range(1, k):
        dists_sq = np.min(np.sum((X[:, None, :] - centroids[None, :c, :]) ** 2, axis=2), axis=1)
        probs = dists_sq / np.sum(dists_sq)
        centroids[c] = X[rng.choice(n_samples, p=probs)]

    labels = np.zeros(n_samples, dtype=np.int32)
    for _ in range(max_iter):
        dists_sq = np.sum((X[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
        new_labels = np.argmin(dists_sq, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        new_centroids = np.copy(centroids)
        for c in range(k):
            members = X[labels == c]
            if len(members) > 0:
                new_centroids[c] = members.mean(axis=0)
        if np.linalg.norm(new_centroids - centroids) < tol:
            centroids = new_centroids
            break
        centroids = new_centroids

    wcss = float(np.sum((X - centroids[labels]) ** 2))
    return labels, centroids, wcss


def silhouette_score_from_scratch(X, labels, sample_size=1500, seed=SEED):
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    if n > sample_size:
        idx = rng.choice(n, size=sample_size, replace=False)
        Xs, ls = X[idx], labels[idx]
    else:
        Xs, ls = X, labels

    diff = Xs[:, None, :] - Xs[None, :, :]
    dist_mat = np.sqrt(np.sum(diff ** 2, axis=2))

    unique_labels = np.unique(ls)
    s_vals = np.zeros(len(Xs), dtype=np.float64)

    for i in range(len(Xs)):
        own_c = ls[i]
        own_mask = ls == own_c
        own_mask[i] = False
        if not np.any(own_mask):
            s_vals[i] = 0.0
            continue
        a_i = np.mean(dist_mat[i, own_mask])

        b_i = np.inf
        for other_c in unique_labels:
            if other_c == own_c:
                continue
            other_mask = ls == other_c
            if np.any(other_mask):
                b_i = min(b_i, np.mean(dist_mat[i, other_mask]))

        denom = max(a_i, b_i)
        s_vals[i] = (b_i - a_i) / denom if denom > 0 else 0.0

    return float(np.mean(s_vals))


def evaluate_user_cf(target_u_idx, test_pairs, R_centered, R_binary, user_means, candidate_map):
    t0 = time.perf_counter()
    row_norms = np.sqrt(np.asarray(R_centered.power(2).sum(axis=1)).ravel())
    abs_err, sq_err = [], []
    n_pred, n_elig = 0, 0

    for u in target_u_idx:
        items = test_pairs.get(u, [])
        if not items:
            continue
        n_elig += len(items)
        cands = candidate_map[u]
        if len(cands) == 0:
            continue

        dots = (R_centered[cands] @ R_centered.getrow(u).T).toarray().ravel()
        co = (R_binary[cands] @ R_binary.getrow(u).T).toarray().ravel()
        denom = row_norms[u] * row_norms[cands]

        sims = np.zeros(len(cands), dtype=np.float64)
        valid = (denom > 0) & (co > 0)
        sims[valid] = (dots[valid] / denom[valid]) * (np.minimum(co[valid], BETA) / float(BETA))

        pos = sims > 0
        pos_cands, pos_sims = cands[pos], sims[pos]
        if len(pos_cands) == 0:
            continue

        order = np.argsort(pos_sims)[::-1]
        pos_cands, pos_sims = pos_cands[order], pos_sims[order]

        for item_idx, true_r in items:
            rated = R_binary[pos_cands, item_idx].toarray().ravel() > 0
            if not np.any(rated):
                continue
            nbrs = pos_cands[rated][:TOP_K_NEIGHBORS]
            nsims = pos_sims[rated][:TOP_K_NEIGHBORS]
            ncent = R_centered[nbrs, item_idx].toarray().ravel()
            ssum = np.sum(np.abs(nsims))
            if ssum == 0:
                continue
            pred_r = np.clip(user_means[u] + np.dot(nsims, ncent) / ssum, 1.0, 5.0)
            err = true_r - pred_r
            abs_err.append(abs(err))
            sq_err.append(err ** 2)
            n_pred += 1

    runtime = time.perf_counter() - t0
    mae = float(np.mean(abs_err)) if abs_err else np.nan
    rmse = float(np.sqrt(np.mean(sq_err))) if sq_err else np.nan
    cov = (n_pred / n_elig * 100.0) if n_elig > 0 else 0.0
    return mae, rmse, cov, runtime, n_pred, n_elig


def run_section3_part1():
    train_df = pd.read_csv(os.path.join(SPLIT_DIR, "train_full.csv"))
    test_df = pd.read_csv(os.path.join(SPLIT_DIR, "test.csv"))
    target_users = pd.read_csv(os.path.join(SPLIT_DIR, "target_users.csv"))["user_id"].to_numpy()

    unique_users = np.sort(train_df["user_id"].unique())
    unique_items = np.sort(train_df["item_id"].unique())
    u2i = {u: idx for idx, u in enumerate(unique_users)}
    it2i = {it: idx for idx, it in enumerate(unique_items)}
    m, n = len(unique_users), len(unique_items)

    u_stats = train_df.groupby("user_id")["rating"].agg(["mean", "count", "std"]).reindex(unique_users)
    u_stats["std"] = u_stats["std"].fillna(0.0)
    user_means = u_stats["mean"].to_numpy(dtype=np.float64)

    X_raw = np.column_stack([
        u_stats["mean"].to_numpy(dtype=np.float64),
        np.log1p(u_stats["count"].to_numpy(dtype=np.float64)),
        u_stats["std"].to_numpy(dtype=np.float64),
    ])
    X_std = (X_raw - X_raw.mean(axis=0)) / np.where(X_raw.std(axis=0) == 0, 1.0, X_raw.std(axis=0))

    rows = train_df["user_id"].map(u2i).to_numpy()
    cols = train_df["item_id"].map(it2i).to_numpy()
    vals = train_df["rating"].to_numpy(dtype=np.float64)
    R_centered = csr_matrix((vals - user_means[rows], (rows, cols)), shape=(m, n))
    R_binary = csr_matrix((np.ones_like(vals), (rows, cols)), shape=(m, n))

    target_u_idx = [u2i[u] for u in target_users if u in u2i]
    test_pairs = {}
    for row in test_df.itertuples(index=False):
        if row.user_id in u2i and row.item_id in it2i:
            ui = u2i[row.user_id]
            if ui in target_u_idx:
                test_pairs.setdefault(ui, []).append((it2i[row.item_id], float(row.rating)))

    all_idx = np.arange(m)
    global_cands = {u: all_idx[all_idx != u] for u in target_u_idx}
    g_mae, g_rmse, g_cov, g_time, _, _ = evaluate_user_cf(
        target_u_idx, test_pairs, R_centered, R_binary, user_means, global_cands
    )

    results = [{
        "K": 1, "method": "Global_CF", "WCSS": np.nan, "silhouette": np.nan,
        "min_cluster_size": m, "max_cluster_size": m,
        "MAE": round(g_mae, 4), "RMSE": round(g_rmse, 4),
        "coverage_pct": round(g_cov, 2), "runtime_sec": round(g_time, 4),
    }]

    best_sil = -1.0
    best_k = None
    best_labels = None

    for K in K_VALUES:
        labels, centroids, wcss = kmeans_from_scratch(X_std, K, seed=SEED)
        sil = silhouette_score_from_scratch(X_std, labels)
        sizes = np.bincount(labels, minlength=K)

        if sil > best_sil:
            best_sil = sil
            best_k = K
            best_labels = labels

        pd.DataFrame({"cluster_id": np.arange(K), "user_count": sizes}).to_csv(
            os.path.join(OUT_DIR, f"cluster_sizes_K{K}.csv"), index=False
        )

        cands = {u: np.where(labels == labels[u])[0] for u in target_u_idx}
        cands = {u: arr[arr != u] for u, arr in cands.items()}
        mae, rmse, cov, rt, _, _ = evaluate_user_cf(
            target_u_idx, test_pairs, R_centered, R_binary, user_means, cands
        )

        results.append({
            "K": K, "method": "Cluster_CF", "WCSS": round(wcss, 2), "silhouette": round(sil, 4),
            "min_cluster_size": int(sizes.min()), "max_cluster_size": int(sizes.max()),
            "MAE": round(mae, 4), "RMSE": round(rmse, 4),
            "coverage_pct": round(cov, 2), "runtime_sec": round(rt, 4),
        })

    res_df = pd.DataFrame(results)
    res_df.to_csv(os.path.join(OUT_DIR, "kmeans_cf_comparison.csv"), index=False)
    print(res_df.to_string(index=False))

    u_stats["cluster"] = best_labels
    char_df = u_stats.groupby("cluster").agg(
        user_count=("count", "size"),
        avg_mean_rating=("mean", "mean"),
        avg_num_ratings=("count", "mean"),
        avg_std_rating=("std", "mean"),
    ).reset_index()
    char_df.to_csv(os.path.join(OUT_DIR, f"cluster_characterization_K{best_k}.csv"), index=False)
    print(f"\nCluster Characterization (Best Silhouette K={best_k}):")
    print(char_df.to_string(index=False))

    k_df = res_df[res_df["method"] == "Cluster_CF"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))

    axes[0].plot(k_df["K"], k_df["WCSS"], marker="o", color="#2b6cb0")
    axes[0].set_title("Elbow Curve (WCSS vs. K)", fontweight="bold")
    axes[0].set_xlabel("Number of Clusters (K)")
    axes[0].set_ylabel("WCSS")
    axes[0].grid(True, alpha=0.35)

    axes[1].plot(k_df["K"], k_df["silhouette"], marker="s", color="#2f855a")
    axes[1].set_title("Silhouette Score vs. K", fontweight="bold")
    axes[1].set_xlabel("Number of Clusters (K)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].grid(True, alpha=0.35)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "elbow_and_silhouette.png"), dpi=220)
    plt.close()
    print(f"\nSaved all Section 3 Part 1 outputs to {OUT_DIR}")


if __name__ == "__main__":
    run_section3_part1()