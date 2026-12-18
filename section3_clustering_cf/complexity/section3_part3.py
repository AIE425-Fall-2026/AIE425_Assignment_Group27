# Name: Mahmoud Abdallah | Student ID: 223102112
# Track A - Section 3, Part 3: Computational Complexity Challenge
#
# Compares global CF, strict clustering-based CF and boundary-relaxed clustering-based CF.
#   1-4  Theoretical comparison counts, percentage reduction and reduction factor.
#   5-6  Measured execution time (similarity stage and prediction stage) and its relation
#        to the theoretical reduction.
#   7    Dense-matrix memory estimate (64-bit floats).
#   8    Effect of cluster imbalance on the number of similarity computations.
#   9    Effect of K on efficiency, accuracy and coverage.
#   10   Offline pre-processing cost versus online prediction cost.
#
# Re-uses the K-means of Section 3 Part 1 and the CF evaluation / boundary-relaxation of
# Section 3 Part 2 (same similarity, beta, k and splits), so every number is comparable.
# Boundary-relaxation parameters (J, R) are read from the validation-tuned file written by
# Part 2 (results/section3_part2/best_relaxation.json).
#
# All paths are relative to this file.  Run Part 2 first, then:  python section3_part3.py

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

HERE = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(BASE_DIR, "section3_clustering_cf", "neighbor_preservation"))
from section3_part2 import (CFContext, metrics, common_pair_metrics, K_VALUES, PRIMARY_K,  # noqa: E402
                            BETA, SEED)

OUT_DIR = os.path.join(BASE_DIR, "results", "section3_part3")
PART2_CFG = os.path.join(BASE_DIR, "results", "section3_part2", "best_relaxation.json")
os.makedirs(OUT_DIR, exist_ok=True)

BYTES = 8            # 64-bit floating point value
N_REPEATS = 3        # repetitions for online timings (the minimum is reported)


# ---------------------------------------------------------------------- theory
def pair_count(sizes):
    sizes = np.asarray(sizes, dtype=np.float64)
    return float(np.sum(sizes * (sizes - 1) / 2.0))


def theoretical_table(ctx, J, R):
    """Tasks 1-4, 7, 8: comparison counts, reductions, memory and imbalance for every K."""
    m = ctx.m
    c_global = m * (m - 1) / 2.0
    rows = []
    for K in K_VALUES:
        cl = ctx.clustering(K)
        sizes = np.array([len(mem) for mem in cl["members"]])
        c_cluster = pair_count(sizes)
        # boundary relaxation: cluster pairs (c, d) where d is among the J nearest clusters of c
        # (or vice versa) additionally compare every cross-cluster user pair once
        pairs = set()
        for c in range(K):
            if sizes[c] == 0:
                continue
            for d in cl["adj"][c][:J]:
                pairs.add((min(c, d), max(c, d)))
        cross = float(sum(sizes[c] * sizes[d] for c, d in pairs))
        c_relaxed = c_cluster + cross
        ideal = K * pair_count([m / K])                       # perfectly balanced clusters
        rows.append(dict(
            K=K, m=m, C_global=c_global, C_cluster=c_cluster,
            reduction_pct=(1 - c_cluster / c_global) * 100.0,
            reduction_factor=c_global / c_cluster,
            C_relaxed=c_relaxed, relaxed_reduction_pct=(1 - c_relaxed / c_global) * 100.0,
            relaxed_reduction_factor=c_global / c_relaxed,
            C_balanced_ideal=ideal, balanced_reduction_pct=(1 - ideal / c_global) * 100.0,
            imbalance_ratio_actual_over_ideal=c_cluster / ideal,
            min_size=int(sizes.min()), max_size=int(sizes.max()), mean_size=m / K,
            size_cv=float(sizes.std() / sizes.mean()), largest_cluster_share_pct=100.0 * sizes.max() / m,
            largest_cluster_share_of_comparisons_pct=100.0 * (sizes.max() * (sizes.max() - 1) / 2.0) / c_cluster,
            mem_global_MB=m * m * BYTES / 1e6, mem_cluster_MB=float(np.sum(sizes.astype(np.float64) ** 2)) * BYTES / 1e6,
            mem_relaxed_MB=float(np.sum(sizes.astype(np.float64) ** 2) + 2 * cross) * BYTES / 1e6,
            mem_reduction_pct=(1 - np.sum(sizes.astype(np.float64) ** 2) / (m * m)) * 100.0))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------- measured offline cost
def full_similarity_block(ctx, rows_a, rows_b):
    """Discounted mean-centred cosine between two sets of users (dense block, no Python loop)."""
    dots = ctx.Rc[rows_a] @ ctx.Rc[rows_b].T
    co = ctx.Rbf[rows_a] @ ctx.Rbf[rows_b].T
    denom = np.outer(ctx.row_norms[rows_a], ctx.row_norms[rows_b])
    sims = np.full(dots.shape, np.nan)
    valid = (denom > 0) & (co > 0)
    sims[valid] = (dots[valid] / denom[valid]) * (np.minimum(co[valid], BETA) / float(BETA))
    return sims


def time_offline(ctx, K, J):
    """Wall-clock time to build the complete similarity matrices (offline stage)."""
    cl = ctx.clustering(K)
    members = cl["members"]
    t0 = time.perf_counter()
    for mem in members:
        if len(mem) > 1:
            full_similarity_block(ctx, mem, mem)
    t_strict = time.perf_counter() - t0
    pairs = set()
    for c in range(K):
        for d in cl["adj"][c][:J]:
            pairs.add((min(c, d), max(c, d)))
    t0 = time.perf_counter()
    for c, d in pairs:
        full_similarity_block(ctx, members[c], members[d])
    t_cross = time.perf_counter() - t0
    return t_strict, t_cross


def time_global_offline(ctx):
    t0 = time.perf_counter()
    full_similarity_block(ctx, ctx._all, ctx._all)
    return time.perf_counter() - t0


def run():
    t_start = time.perf_counter()
    if os.path.exists(PART2_CFG):
        with open(PART2_CFG) as f:
            cfg = json.load(f)
        J, R = int(cfg["J"]), int(cfg["R"])
    else:  # Part 2 not run yet
        J, R = 2, 10
        print("WARNING: results/section3_part2/best_relaxation.json not found; using J=2, R=10")
    print(f"Boundary relaxation parameters: J={J} adjacent clusters, R={R} outside neighbours max")

    ctx = CFContext("train_full.csv", "test.csv")
    m = ctx.m
    print(f"{m} users, {ctx.n} items, {len(ctx.target_idx)} target users, {ctx.n_eligible} eligible test pairs")

    # ---- tasks 1-4, 7, 8 -------------------------------------------------
    theory = theoretical_table(ctx, J, R)
    theory.to_csv(os.path.join(OUT_DIR, "theoretical_complexity_and_memory.csv"), index=False)
    show = theory[["K", "C_global", "C_cluster", "reduction_pct", "reduction_factor", "C_relaxed",
                   "relaxed_reduction_pct", "imbalance_ratio_actual_over_ideal", "mem_global_MB", "mem_cluster_MB"]]
    print("\nTheoretical comparison counts / memory:")
    print(show.round(2).to_string(index=False))

    # ---- offline cost (measured) -----------------------------------------
    print("\nMeasuring offline similarity-matrix construction ...")
    t_global_off = min(time_global_offline(ctx) for _ in range(2))
    off_rows = []
    for K in K_VALUES:
        cl = ctx.clustering(K)
        ts, tc = (min(v) for v in zip(*[time_offline(ctx, K, J) for _ in range(2)]))
        off_rows.append(dict(K=K, kmeans_fit_time_s=cl["time"], global_matrix_time_s=t_global_off,
                             strict_matrix_time_s=ts, cross_cluster_matrix_time_s=tc,
                             relaxed_matrix_time_s=ts + tc))
    off = pd.DataFrame(off_rows)

    # ---- online cost + accuracy (measured on the 30 target users) --------
    print("Measuring online prediction cost and accuracy ...")
    variants = [dict(name="global", mode="global")]
    for K in K_VALUES:
        variants.append(dict(name=f"strict_K{K}", mode="strict", K=K))
        variants.append(dict(name=f"relaxed_K{K}", mode="relaxed", K=K, J=J, R=R))
    dfs, costs = {}, {}
    for var in variants:
        best = None
        for _ in range(N_REPEATS):
            df, cost = ctx.evaluate(var)
            if best is None or cost["sim_time_s"] + cost["pred_time_s"] < best["sim_time_s"] + best["pred_time_s"]:
                best, bdf = cost, df
        dfs[var["name"]], costs[var["name"]] = bdf, best
    common_all = common_pair_metrics(dfs)

    on_rows = []
    for var in variants:
        name = var["name"]
        mm = metrics(dfs[name], ctx.n_eligible)
        c = costs[name]
        on_rows.append(dict(
            config=name, mode=var["mode"], K=var.get("K", 1), MAE=mm["MAE"], RMSE=mm["RMSE"],
            coverage_pct=mm["coverage_pct"], n_pred=mm["n_pred"],
            MAE_common_all_configs=common_all[name]["MAE_common"], n_common_all_configs=common_all[name]["n_common"],
            comparisons_for_targets=c["comparisons"], cross_cluster_comparisons=c["cross_cluster_comparisons"],
            similarity_time_s=c["sim_time_s"], prediction_time_s=c["pred_time_s"],
            total_online_time_s=c["sim_time_s"] + c["pred_time_s"]))
    online = pd.DataFrame(on_rows)
    online.round(5).to_csv(os.path.join(OUT_DIR, "online_cost_accuracy_all_configs.csv"), index=False)

    # ---- tasks 5, 6, 9: theory vs measurement per K ----------------------
    g = online[online["config"] == "global"].iloc[0]
    cmp_rows = []
    for K in K_VALUES:
        th = theory[theory["K"] == K].iloc[0]
        s = online[online["config"] == f"strict_K{K}"].iloc[0]
        r = online[online["config"] == f"relaxed_K{K}"].iloc[0]
        o = off[off["K"] == K].iloc[0]
        cmp_rows.append(dict(
            K=K,
            theoretical_pair_reduction_pct=th["reduction_pct"],
            measured_offline_matrix_time_reduction_pct=(1 - o["strict_matrix_time_s"] / o["global_matrix_time_s"]) * 100,
            measured_online_similarity_time_reduction_pct=(1 - s["similarity_time_s"] / g["similarity_time_s"]) * 100,
            measured_online_total_time_reduction_pct=(1 - s["total_online_time_s"] / g["total_online_time_s"]) * 100,
            online_comparison_reduction_pct=(1 - s["comparisons_for_targets"] / g["comparisons_for_targets"]) * 100,
            relaxed_theoretical_reduction_pct=th["relaxed_reduction_pct"],
            relaxed_online_comparison_reduction_pct=(1 - r["comparisons_for_targets"] / g["comparisons_for_targets"]) * 100,
            relaxed_online_total_time_reduction_pct=(1 - r["total_online_time_s"] / g["total_online_time_s"]) * 100,
            strict_MAE=s["MAE"], strict_RMSE=s["RMSE"], strict_coverage_pct=s["coverage_pct"],
            relaxed_MAE=r["MAE"], relaxed_RMSE=r["RMSE"], relaxed_coverage_pct=r["coverage_pct"],
            global_MAE=g["MAE"], global_RMSE=g["RMSE"], global_coverage_pct=g["coverage_pct"],
            strict_MAE_common=s["MAE_common_all_configs"], relaxed_MAE_common=r["MAE_common_all_configs"],
            global_MAE_common=g["MAE_common_all_configs"]))
    cmp_df = pd.DataFrame(cmp_rows)
    cmp_df.round(4).to_csv(os.path.join(OUT_DIR, "theory_vs_measured_and_k_effect.csv"), index=False)
    print("\nTheory vs measurement (reductions relative to global CF, %):")
    print(cmp_df[["K", "theoretical_pair_reduction_pct", "measured_offline_matrix_time_reduction_pct",
                  "online_comparison_reduction_pct", "measured_online_similarity_time_reduction_pct",
                  "measured_online_total_time_reduction_pct"]].round(2).to_string(index=False))
    print("\nAccuracy / coverage versus K:")
    print(cmp_df[["K", "global_MAE", "strict_MAE", "relaxed_MAE", "global_coverage_pct", "strict_coverage_pct",
                  "relaxed_coverage_pct"]].round(4).to_string(index=False))

    # ---- task 10: offline vs online -------------------------------------
    off_on = []
    for K in K_VALUES:
        o = off[off["K"] == K].iloc[0]
        s = online[online["config"] == f"strict_K{K}"].iloc[0]
        r = online[online["config"] == f"relaxed_K{K}"].iloc[0]
        off_on.append(dict(
            K=K, offline_kmeans_fit_s=o["kmeans_fit_time_s"],
            offline_strict_matrices_s=o["strict_matrix_time_s"], offline_relaxed_matrices_s=o["relaxed_matrix_time_s"],
            offline_global_matrix_s=o["global_matrix_time_s"],
            online_global_30users_s=g["total_online_time_s"], online_strict_30users_s=s["total_online_time_s"],
            online_relaxed_30users_s=r["total_online_time_s"],
            online_strict_per_user_ms=1000 * s["total_online_time_s"] / len(ctx.target_idx),
            online_relaxed_per_user_ms=1000 * r["total_online_time_s"] / len(ctx.target_idx),
            online_global_per_user_ms=1000 * g["total_online_time_s"] / len(ctx.target_idx),
            strict_cluster_extra_offline_kmeans_over_global_online_saving_s=(
                o["kmeans_fit_time_s"] - (g["total_online_time_s"] - s["total_online_time_s"]))))
    off_on_df = pd.DataFrame(off_on)
    off_on_df.round(5).to_csv(os.path.join(OUT_DIR, "offline_vs_online_cost.csv"), index=False)
    print("\nOffline vs online cost:")
    print(off_on_df[["K", "offline_kmeans_fit_s", "offline_global_matrix_s", "offline_strict_matrices_s",
                     "offline_relaxed_matrices_s", "online_global_per_user_ms", "online_strict_per_user_ms",
                     "online_relaxed_per_user_ms"]].round(4).to_string(index=False))

    # ---- figures ---------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(cmp_df["K"], cmp_df["theoretical_pair_reduction_pct"], marker="o", label="theoretical pair-count reduction")
    ax.plot(cmp_df["K"], cmp_df["measured_offline_matrix_time_reduction_pct"], marker="s",
            label="measured reduction, offline similarity matrices")
    ax.plot(cmp_df["K"], cmp_df["measured_online_total_time_reduction_pct"], marker="^",
            label="measured reduction, online (30 users, sim + prediction)")
    ax.set_xlabel("Number of clusters K")
    ax.set_ylabel("Reduction relative to global CF (%)")
    ax.set_title("Theoretical comparison-count reduction vs. measured time reduction", fontweight="bold")
    ax.grid(alpha=0.35)
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "theory_vs_measured_reduction.png"), dpi=200)
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(theory["K"], theory["C_cluster"] / 1e6, marker="o", label="actual clusters (imbalanced)")
    axes[0].plot(theory["K"], theory["C_balanced_ideal"] / 1e6, marker="s", ls="--", label="perfectly balanced clusters")
    axes[0].plot(theory["K"], theory["C_relaxed"] / 1e6, marker="^", label=f"boundary-relaxed (J={J})")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Number of clusters K")
    axes[0].set_ylabel("Pairwise comparisons (millions, log scale)")
    axes[0].set_title("Effect of cluster imbalance on comparisons", fontweight="bold")
    axes[0].grid(alpha=0.35, which="both")
    axes[0].legend(fontsize=8)
    axes[1].plot(theory["K"], theory["mem_global_MB"], marker="o", label="global dense matrix")
    axes[1].plot(theory["K"], theory["mem_cluster_MB"], marker="s", label="cluster-restricted matrices")
    axes[1].plot(theory["K"], theory["mem_relaxed_MB"], marker="^", label="boundary-relaxed matrices")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Number of clusters K")
    axes[1].set_ylabel("Memory (MB, 64-bit floats, log scale)")
    axes[1].set_title("Dense similarity-matrix memory", fontweight="bold")
    axes[1].grid(alpha=0.35, which="both")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "imbalance_and_memory.png"), dpi=200)
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(cmp_df["K"], cmp_df["strict_MAE_common"], marker="o", label="strict clustering")
    axes[0].plot(cmp_df["K"], cmp_df["relaxed_MAE_common"], marker="^", label="boundary-relaxed")
    axes[0].axhline(cmp_df["global_MAE_common"].iloc[0], color="black", ls="--", label="global CF")
    axes[0].set_xlabel("Number of clusters K")
    axes[0].set_ylabel("MAE on pairs predicted by every configuration")
    axes[0].set_title("Accuracy vs. K", fontweight="bold")
    axes[0].grid(alpha=0.35)
    axes[0].legend(fontsize=8)
    axes[1].plot(cmp_df["K"], cmp_df["strict_coverage_pct"], marker="o", label="strict clustering")
    axes[1].plot(cmp_df["K"], cmp_df["relaxed_coverage_pct"], marker="^", label="boundary-relaxed")
    axes[1].axhline(cmp_df["global_coverage_pct"].iloc[0], color="black", ls="--", label="global CF")
    axes[1].set_xlabel("Number of clusters K")
    axes[1].set_ylabel("Prediction coverage (%)")
    axes[1].set_title("Coverage vs. K", fontweight="bold")
    axes[1].grid(alpha=0.35)
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "accuracy_coverage_vs_K.png"), dpi=200)
    plt.close()

    write_answers(ctx, theory, off, online, cmp_df, off_on_df, J, R)
    print(f"\nSaved all Section 3 Part 3 outputs to {OUT_DIR}  ({time.perf_counter() - t_start:.1f}s)")


def write_answers(ctx, theory, off, online, cmp_df, off_on_df, J, R):
    """Q3.9 - Q3.12 and task 8/9/10 discussion backed by numbers from this run."""
    f2 = lambda x: f"{x:.2f}"
    k_main = PRIMARY_K
    th = theory[theory["K"] == k_main].iloc[0]
    cm = cmp_df[cmp_df["K"] == k_main].iloc[0]
    oo = off_on_df[off_on_df["K"] == k_main].iloc[0]
    worst = theory.sort_values("imbalance_ratio_actual_over_ideal", ascending=False).iloc[0]
    k20 = cmp_df[cmp_df["K"] == 20].iloc[0]
    k50 = cmp_df[cmp_df["K"] == 50].iloc[0]
    k5 = cmp_df[cmp_df["K"] == 5].iloc[0]
    lines = [
        "# Section 3, Part 3 - Computational Complexity: answers with evidence",
        "Name: Mahmoud Abdallah | Student ID: 223102112",
        "",
        f"All numbers are generated by `section3_part3.py` (m = {ctx.m} users, 30 target users, seed 425, "
        f"relaxation J = {J}, R = {R}).",
        "",
        f"- Global CF needs C_global = m(m-1)/2 = {theory['C_global'].iloc[0]:,.0f} comparisons.",
        f"- At K = {k_main}: C_cluster = {th['C_cluster']:,.0f} ({f2(th['reduction_pct'])}% fewer, factor {f2(th['reduction_factor'])}x); "
        f"boundary-relaxed needs {th['C_relaxed']:,.0f} ({f2(th['relaxed_reduction_pct'])}% fewer).",
        "",
        "## Q3.9 Why can a 90% reduction in comparisons give a much smaller reduction in execution time?",
        f"- At K = {k_main} the theoretical pair reduction is {f2(cm['theoretical_pair_reduction_pct'])}%, the measured offline "
        f"similarity-matrix time reduction is {f2(cm['measured_offline_matrix_time_reduction_pct'])}% and the measured online "
        f"(30 users, similarity + prediction) time reduction is {f2(cm['measured_online_total_time_reduction_pct'])}%.",
        "- Time contains costs that do not shrink with the number of pairs: Python loop overhead per user and per item, "
        "gathering the cluster's rows into a new array, sorting neighbours, prediction (which only touches <= k neighbours) "
        "and fixed costs such as K-means. Dense BLAS also runs small blocks less efficiently than one large product.",
        "",
        "## Q3.10 Can more clusters reduce cost and still increase prediction error?",
        f"Yes. From K = 5 to K = 50 the pair-count reduction goes from {f2(k5['theoretical_pair_reduction_pct'])}% to "
        f"{f2(k50['theoretical_pair_reduction_pct'])}%, while strict MAE (common pairs) changes from "
        f"{k5['strict_MAE_common']:.4f} to {k50['strict_MAE_common']:.4f} (global: {k5['global_MAE_common']:.4f}) and "
        f"coverage from {f2(k5['strict_coverage_pct'])}% to {f2(k50['strict_coverage_pct'])}%.",
        "",
        "## Q3.11 Why can two clusterings with the same K need very different numbers of comparisons?",
        "Because C_cluster = sum of m_c(m_c-1)/2 is quadratic in each cluster size: one very large cluster dominates the sum.",
        f"- Actual K-means clusters vs. perfectly balanced ones: at K = {int(worst['K'])} the actual count is "
        f"{f2(worst['imbalance_ratio_actual_over_ideal'])}x the balanced ideal (largest cluster holds "
        f"{f2(worst['largest_cluster_share_pct'])}% of users and {f2(worst['largest_cluster_share_of_comparisons_pct'])}% of all in-cluster comparisons).",
        "",
        "## Q3.12 When can clustering add more overhead than it saves?",
        f"- Offline: K-means fitting costs {f2(oo['offline_kmeans_fit_s'])}s at K = {k_main}, compared with an online saving of "
        f"{f2(oo['online_global_30users_s'] - oo['online_strict_30users_s'])}s for the 30 target users; clustering only pays off "
        "when the number of served users/requests (or the matrix reuse) is large enough to amortise the offline cost.",
        f"- Boundary relaxation (J = {J}) searches extra clusters: its online time for 30 users is {f2(oo['online_relaxed_30users_s'])}s "
        f"against {f2(oo['online_strict_30users_s'])}s for strict clustering and {f2(oo['online_global_30users_s'])}s for global CF, so the cross-cluster "
        "search can eat most of the saving.",
        "- Clustering is also not worth it when clusters are very imbalanced, K is tiny, or the data changes often "
        "(re-clustering).",
        "",
        "## Task 8: cluster imbalance",
        theory[["K", "min_size", "max_size", "size_cv", "C_cluster", "C_balanced_ideal",
                "imbalance_ratio_actual_over_ideal"]].round(3).to_string(index=False),
        "",
        "## Task 9: effect of K (strict clustering unless stated)",
        cmp_df[["K", "theoretical_pair_reduction_pct", "strict_MAE_common", "relaxed_MAE_common",
                "global_MAE_common", "strict_coverage_pct", "relaxed_coverage_pct"]].round(3).to_string(index=False),
        "",
        "## Task 10: offline vs online cost (seconds)",
        off_on_df[["K", "offline_kmeans_fit_s", "offline_global_matrix_s", "offline_strict_matrices_s",
                   "offline_relaxed_matrices_s", "online_global_per_user_ms", "online_strict_per_user_ms",
                   "online_relaxed_per_user_ms"]].round(4).to_string(index=False),
        "",
        "Memory (dense, 64-bit): global matrix "
        f"{theory['mem_global_MB'].iloc[0]:.1f} MB; cluster-restricted matrices {theory['mem_cluster_MB'].min():.1f}-"
        f"{theory['mem_cluster_MB'].max():.1f} MB depending on K.",
    ]
    with open(os.path.join(OUT_DIR, "section3_part3_answers.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    run()
