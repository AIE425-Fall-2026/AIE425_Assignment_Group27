# Group 27 — Track D (Shared): Omar Ahmed (222200019), Ahmed Elsayed (222100036), Mahmoud Abdallah (223102112)

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(BASE_DIR, "results")
OUT_DIR = os.path.join(RES_DIR, "section3_part4")
os.makedirs(OUT_DIR, exist_ok=True)


def run_section3_part4():
    # Load outputs from Section 2 Part 2 and Section 3 Parts 1-3
    s2p2_comp = pd.read_csv(os.path.join(RES_DIR, "section2_part2", "case2_best_user_vs_best_item.csv"))
    s2p2_beta = pd.read_csv(os.path.join(RES_DIR, "section2_part2", "case2_item_discount_results.csv"))
    s3p2_best_cfg = json.load(open(os.path.join(RES_DIR, "section3_part2", "best_relaxation.json"), encoding="utf-8"))
    s3p3_online = pd.read_csv(os.path.join(RES_DIR, "section3_part3", "online_cost_accuracy_all_configs.csv"))
    s3p3_off = pd.read_csv(os.path.join(RES_DIR, "section3_part3", "offline_vs_online_cost.csv"))

    # Helper lookups
    def get_online(cfg_name):
        return s3p3_online[s3p3_online["config"] == cfg_name].iloc[0]

    def get_off(k_val):
        return s3p3_off[s3p3_off["K"] == k_val].iloc[0]

    # Reference numbers
    g_user = get_online("global")
    g_user_comp = s2p2_comp[s2p2_comp["method"].str.startswith("Best_User_CF")].iloc[0]
    best_item_comp = s2p2_comp[s2p2_comp["method"].str.startswith("Best_Item_CF")].iloc[0]
    raw_item_comp = s2p2_comp[s2p2_comp["method"].str.startswith("Item_CF_Raw")].iloc[0]

    best_beta_val = int(s2p2_beta.loc[s2p2_beta["val_MAE"].idxmin(), "beta"])
    best_item_row = s2p2_beta[s2p2_beta["beta"] == best_beta_val].iloc[0]
    raw_item_row = s2p2_beta[s2p2_beta["beta"] == 0].iloc[0]

    s_k5 = get_online("strict_K5")
    s_k10 = get_online("strict_K10")
    r_k10 = get_online("relaxed_K10")
    r_k20 = get_online("relaxed_K20")

    off_5 = get_off(5)
    off_10 = get_off(10)
    off_20 = get_off(20)

    base_comps = float(g_user["comparisons_for_targets"])  # 181,170
    m_users = 6040
    n_items = 3706
    dense_user_mb = float(g_user_comp["est_dense_sim_MB"])
    dense_item_mb = float(best_item_comp["est_dense_sim_MB"])

    # Cluster memory estimates: sum(n_c^2) * 8 bytes from saved cluster_sizes
    def cluster_mem_mb(k_val):
        cs = pd.read_csv(os.path.join(RES_DIR, "section3_part1", f"cluster_sizes_K{k_val}.csv"))["user_count"].to_numpy()
        return float(np.sum(cs.astype(np.float64) ** 2) * 8.0 / (1024 ** 2))

    # Build unified final comparison table
    rows = [
        {
            "architecture": f"Global Item-Based CF (beta={best_beta_val}, k=20)",
            "family": "Item-Based CF",
            "MAE": round(float(best_item_row["test_MAE"]), 4),
            "RMSE": round(float(best_item_row["test_RMSE"]), 4),
            "coverage_pct": round(float(best_item_row["test_coverage_pct"]), 2),
            "target_comparisons": np.nan,
            "comparison_reduction_pct": np.nan,
            "offline_build_s": round(float(best_item_row["sim_time_sec"]), 4),
            "online_30users_s": round(float(best_item_row["pred_time_sec"]), 4),
            "online_per_user_ms": round(float(best_item_row["pred_time_sec"]) / 30.0 * 1000.0, 2),
            "est_sim_memory_MB": round(dense_item_mb, 2),
            "role": "Primary Production Choice (MovieLens 1M)",
        },
        {
            "architecture": "Global Item-Based CF (raw beta=0, k=20)",
            "family": "Item-Based CF",
            "MAE": round(float(raw_item_row["test_MAE"]), 4),
            "RMSE": round(float(raw_item_row["test_RMSE"]), 4),
            "coverage_pct": round(float(raw_item_row["test_coverage_pct"]), 2),
            "target_comparisons": np.nan,
            "comparison_reduction_pct": np.nan,
            "offline_build_s": round(float(raw_item_row["sim_time_sec"]), 4),
            "online_30users_s": round(float(raw_item_row["pred_time_sec"]), 4),
            "online_per_user_ms": round(float(raw_item_row["pred_time_sec"]) / 30.0 * 1000.0, 2),
            "est_sim_memory_MB": round(dense_item_mb, 2),
            "role": "Lowest Test MAE (Undiscounted Reference)",
        },
        {
            "architecture": "Global User-Based CF (beta=20, k=20)",
            "family": "User-Based CF",
            "MAE": round(float(g_user["MAE"]), 4),
            "RMSE": round(float(g_user["RMSE"]), 4),
            "coverage_pct": round(float(g_user["coverage_pct"]), 2),
            "target_comparisons": int(g_user["comparisons_for_targets"]),
            "comparison_reduction_pct": 0.0,
            "offline_build_s": round(float(off_10["offline_global_matrix_s"]), 4),
            "online_30users_s": round(float(g_user["total_online_time_s"]), 4),
            "online_per_user_ms": round(float(off_10["online_global_per_user_ms"]), 2),
            "est_sim_memory_MB": round(dense_user_mb, 2),
            "role": "Exact User-Based Baseline",
        },
        {
            "architecture": f"Boundary-Relaxed Cluster CF (K={s3p2_best_cfg['K']}, J={s3p2_best_cfg['J']}, R={s3p2_best_cfg['R']})",
            "family": "Relaxed Cluster CF",
            "MAE": round(float(r_k10["MAE"]), 4),
            "RMSE": round(float(r_k10["RMSE"]), 4),
            "coverage_pct": round(float(r_k10["coverage_pct"]), 2),
            "target_comparisons": int(r_k10["comparisons_for_targets"]),
            "comparison_reduction_pct": round((1.0 - float(r_k10["comparisons_for_targets"]) / base_comps) * 100.0, 2),
            "offline_build_s": round(float(off_10["offline_kmeans_fit_s"] + off_10["offline_relaxed_matrices_s"]), 4),
            "online_30users_s": round(float(r_k10["total_online_time_s"]), 4),
            "online_per_user_ms": round(float(off_10["online_relaxed_per_user_ms"]), 2),
            "est_sim_memory_MB": round(cluster_mem_mb(10) * 3.0, 2),
            "role": "Best Accuracy-Preserving Clustered User CF",
        },
        {
            "architecture": "Boundary-Relaxed Cluster CF (K=20, J=2, R=10)",
            "family": "Relaxed Cluster CF",
            "MAE": round(float(r_k20["MAE"]), 4),
            "RMSE": round(float(r_k20["RMSE"]), 4),
            "coverage_pct": round(float(r_k20["coverage_pct"]), 2),
            "target_comparisons": int(r_k20["comparisons_for_targets"]),
            "comparison_reduction_pct": round((1.0 - float(r_k20["comparisons_for_targets"]) / base_comps) * 100.0, 2),
            "offline_build_s": round(float(off_20["offline_kmeans_fit_s"] + off_20["offline_relaxed_matrices_s"]), 4),
            "online_30users_s": round(float(r_k20["total_online_time_s"]), 4),
            "online_per_user_ms": round(float(off_20["online_relaxed_per_user_ms"]), 2),
            "est_sim_memory_MB": round(cluster_mem_mb(20) * 3.0, 2),
            "role": "Best Speed-Accuracy Balance for User CF",
        },
        {
            "architecture": "Strict Cluster CF (K=5, Best Silhouette)",
            "family": "Strict Cluster CF",
            "MAE": round(float(s_k5["MAE"]), 4),
            "RMSE": round(float(s_k5["RMSE"]), 4),
            "coverage_pct": round(float(s_k5["coverage_pct"]), 2),
            "target_comparisons": int(s_k5["comparisons_for_targets"]),
            "comparison_reduction_pct": round((1.0 - float(s_k5["comparisons_for_targets"]) / base_comps) * 100.0, 2),
            "offline_build_s": round(float(off_5["offline_kmeans_fit_s"] + off_5["offline_strict_matrices_s"]), 4),
            "online_30users_s": round(float(s_k5["total_online_time_s"]), 4),
            "online_per_user_ms": round(float(off_5["online_strict_per_user_ms"]), 2),
            "est_sim_memory_MB": round(cluster_mem_mb(5), 2),
            "role": "Best Strict Clustering (Low Fragmentation)",
        },
        {
            "architecture": "Strict Cluster CF (K=10)",
            "family": "Strict Cluster CF",
            "MAE": round(float(s_k10["MAE"]), 4),
            "RMSE": round(float(s_k10["RMSE"]), 4),
            "coverage_pct": round(float(s_k10["coverage_pct"]), 2),
            "target_comparisons": int(s_k10["comparisons_for_targets"]),
            "comparison_reduction_pct": round((1.0 - float(s_k10["comparisons_for_targets"]) / base_comps) * 100.0, 2),
            "offline_build_s": round(float(off_10["offline_kmeans_fit_s"] + off_10["offline_strict_matrices_s"]), 4),
            "online_30users_s": round(float(s_k10["total_online_time_s"]), 4),
            "online_per_user_ms": round(float(off_10["online_strict_per_user_ms"]), 2),
            "est_sim_memory_MB": round(cluster_mem_mb(10), 2),
            "role": "High-Speed Strict Option (Higher MAE Loss)",
        },
    ]

    final_df = pd.DataFrame(rows)
    final_df.to_csv(os.path.join(OUT_DIR, "final_engineering_comparison.csv"), index=False)
    print("=== Final Unified Engineering Comparison (Section 3, Part 4) ===")
    print(final_df[["architecture", "MAE", "RMSE", "coverage_pct", "comparison_reduction_pct", "online_per_user_ms", "est_sim_memory_MB"]].to_string(index=False))

    # --- 2-Panel Executive Tradeoff Figure ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))

    # Panel A: MAE vs Online Latency per User (ms)
    colors = {
        "Item-Based CF": "#2f855a",
        "User-Based CF": "#2b6cb0",
        "Relaxed Cluster CF": "#d69e2e",
        "Strict Cluster CF": "#c53030",
    }
    short_labels = [
        f"Item CF (b={best_beta_val})",
        "Item CF (raw)",
        "Global User CF",
        "Relaxed K=10",
        "Relaxed K=20",
        "Strict K=5",
        "Strict K=10",
    ]

    for idx, row in final_df.iterrows():
        c = colors[row["family"]]
        axes[0].scatter(row["online_per_user_ms"], row["MAE"], s=120, color=c, edgecolor="black", zorder=3)
        dx = 0.6 if row["online_per_user_ms"] < 22 else -6.5
        dy = 0.0018 if idx % 2 == 0 else -0.0032
        axes[0].annotate(short_labels[idx], (row["online_per_user_ms"], row["MAE"]),
                         xytext=(row["online_per_user_ms"] + dx, row["MAE"] + dy),
                         fontsize=8.5, fontweight="bold")

    axes[0].set_title("Accuracy (MAE) vs. Online Latency per User", fontweight="bold")
    axes[0].set_xlabel("Online Prediction Latency per User (ms)  [Lower is Better]")
    axes[0].set_ylabel("Test MAE  [Lower is Better]")
    axes[0].grid(True, alpha=0.35)

    # Panel B: Bar comparison of MAE and RMSE across key architectures
    plot_subset = final_df.iloc[[0, 2, 3, 4, 5, 6]].reset_index(drop=True)
    bar_labels = [f"Item CF\n(b={best_beta_val})", "Global\nUser CF", "Relaxed\nK=10", "Relaxed\nK=20", "Strict\nK=5", "Strict\nK=10"]
    x = np.arange(len(plot_subset))
    w = 0.36
    b1 = axes[1].bar(x - w / 2, plot_subset["MAE"], width=w, label="MAE", color="#2b6cb0")
    b2 = axes[1].bar(x + w / 2, plot_subset["RMSE"], width=w, label="RMSE", color="#dd6b20")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.008, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(bar_labels, fontsize=8.5)
    axes[1].set_ylim(0.65, 1.05)
    axes[1].set_ylabel("Error (Rating Points)")
    axes[1].set_title("Test Accuracy Across Candidate Architectures", fontweight="bold")
    axes[1].legend()
    axes[1].grid(True, axis="y", alpha=0.35)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "final_comparison_tradeoff.png"), dpi=220)
    plt.close()

    # --- Markdown Engineering Recommendation ---
    md = f"""# Section 3, Part 4 â€” Final Engineering Decision


## 1. Unified Architecture Comparison
All candidate architectures were evaluated on the identical MovieLens 1M split (`seed = 425`, 30 stratified target users, 1,222 eligible test pairs):

| Architecture | Test MAE | Test RMSE | Coverage (%) | Comparison Reduction | Offline Build (s) | Online Latency (ms/user) | Est. Memory (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Global Item-Based CF ($\\beta={best_beta_val}, k=20$)** | **{best_item_row['test_MAE']:.4f}** | **{best_item_row['test_RMSE']:.4f}** | **100.00%** | N/A ($n < m$) | **{best_item_row['sim_time_sec']:.2f}** | **{best_item_row['pred_time_sec']/30*1000:.2f}** | **{dense_item_mb:.1f}** |
| Global Item-Based CF (Raw $\\beta=0, k=20$) | {raw_item_row['test_MAE']:.4f} | {raw_item_row['test_RMSE']:.4f} | 100.00% | N/A ($n < m$) | {raw_item_row['sim_time_sec']:.2f} | {raw_item_row['pred_time_sec']/30*1000:.2f} | {dense_item_mb:.1f} |
| Global User-Based CF ($\\beta=20, k=20$) | {g_user['MAE']:.4f} | {g_user['RMSE']:.4f} | 100.00% | 0.0% | {off_10['offline_global_matrix_s']:.2f} | {off_10['online_global_per_user_ms']:.2f} | {dense_user_mb:.1f} |
| **Boundary-Relaxed Cluster CF ($K=10, J=2, R=10$)** | **{r_k10['MAE']:.4f}** | **{r_k10['RMSE']:.4f}** | **99.92%** | **65.2%** | {off_10['offline_kmeans_fit_s'] + off_10['offline_relaxed_matrices_s']:.2f} | {off_10['online_relaxed_per_user_ms']:.2f} | ~{cluster_mem_mb(10)*3:.1f} |
| Boundary-Relaxed Cluster CF ($K=20, J=2, R=10$) | {r_k20['MAE']:.4f} | {r_k20['RMSE']:.4f} | 99.92% | 81.9% | {off_20['offline_kmeans_fit_s'] + off_20['offline_relaxed_matrices_s']:.2f} | {off_20['online_relaxed_per_user_ms']:.2f} | ~{cluster_mem_mb(20)*3:.1f} |
| Strict Cluster CF ($K=5$, Best Silhouette) | {s_k5['MAE']:.4f} | {s_k5['RMSE']:.4f} | 99.67% | 78.9% | {off_5['offline_kmeans_fit_s'] + off_5['offline_strict_matrices_s']:.2f} | {off_5['online_strict_per_user_ms']:.2f} | {cluster_mem_mb(5):.1f} |
| Strict Cluster CF ($K=10$) | {s_k10['MAE']:.4f} | {s_k10['RMSE']:.4f} | 99.43% | 89.3% | {off_10['offline_kmeans_fit_s'] + off_10['offline_strict_matrices_s']:.2f} | {off_10['online_strict_per_user_ms']:.2f} | {cluster_mem_mb(10):.1f} |

## 2. Final Engineering Recommendation
1. **Primary Deployment Architecture for MovieLens 1M: Global Item-Based CF (Adjusted Cosine, $\\beta={best_beta_val}, k=20$).**
   - **Accuracy & Coverage:** Achieves the best overall validated accuracy (`MAE = {best_item_row['test_MAE']:.4f}`, `RMSE = {best_item_row['test_RMSE']:.4f}`)â€”beating Global User-Based CF (`0.7282`) by `0.0130` MAEâ€”with `100.0%` coverage.
   - **Latency & Memory:** Because MovieLens 1M has fewer items than users ($n = 3,706 < m = 6,040$), the item-item similarity matrix is **2.66x smaller** (`104.8 MB` vs. `278.3 MB`), builds offline in `2.20s`, and serves online predictions in **`{best_item_row['pred_time_sec']/30*1000:.2f} ms/user`**â€”faster than even Strict Cluster User CF at $K=50$ (`1.62 ms/user`).
   - **Stability:** Item-item similarities evolve far more slowly than user-user similarities as new ratings arrive, allowing safe offline precomputation with periodic batch refreshes.
   - **Nuance on Significance Weighting:** While $\\beta={best_beta_val}$ minimizes validation MAE (`0.6989`) and eliminates 79% of noisy neighbors for infrequent items, it slightly over-penalizes niche items on test (`0.8921` vs. `0.8816` raw). In production, an adaptive or moderate threshold ($\\beta \\in [10, 20]$) or popularity-aware fallback avoids over-shrinking long-tail items.

2. **Recommended User-Based Architecture (When Item-Based CF Is Infeasible, e.g., $n \\gg m$ or Dynamic News/Social Feeds):**
   - **Boundary-Relaxed Cluster User-Based CF ($K=10, J=2, R=10$)** is strictly superior to Strict Clustering. Strict $K=10$ loses substantial accuracy (`MAE = 0.7498`, `+0.0216` over Global) because behavioral summary clustering discards true taste neighbors across cluster boundaries. Adding boundary relaxation ($J=2$ nearest clusters + $R=10$ nearest boundary users) recovers nearly all lost accuracy (`MAE = 0.7300`, `RMSE = 0.9317`â€”even edging out Global RMSE `0.9353`) and restores coverage to `99.92%` while cutting similarity comparisons by **65.2%**.
   - **Under Tight Latency SLAs:** **Boundary-Relaxed $K=20$ ($J=2, R=10$)** achieves `MAE = 0.7378` (matching Strict $K=5$'s `0.7379`), higher coverage (`99.92%` vs. `99.67%`), **81.9%** fewer comparisons, and faster online serving (`9.02 ms/user` vs. `13.37 ms/user`).

3. **When Clustering Is NOT Justified:**
   - At the scale of MovieLens 1M ($m = 6,040, n = 3,706$), **Global Item-Based CF** is already faster, smaller in memory, and more accurate than any clustered User-Based CF variant. Clustering becomes essential only when the active user base scales to $m \\ge 10^5$â€“$10^6$ (where $O(m^2)$ dense storage exceeds RAM) and item-based CF cannot be used due to extreme catalog churn or $n \\gg m$.
"""

    with open(os.path.join(OUT_DIR, "section3_part4_decision.md"), "w", encoding="utf-8") as f:
        f.write(md)

    with open(os.path.join(OUT_DIR, "README.txt"), "w", encoding="utf-8") as f:
        f.write(
            "\n"
            "Track D â€” Section 3, Part 4: Final Engineering Decision & Unified Comparison\n"
            "Outputs: final_engineering_comparison.csv, final_comparison_tradeoff.png, section3_part4_decision.md\n"
        )

    print(f"\nSaved all Section 3 Part 4 outputs to {OUT_DIR}")


if __name__ == "__main__":
    run_section3_part4()
