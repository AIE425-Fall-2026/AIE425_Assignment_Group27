# Section 3, Part 4 — Final Engineering Decision


## 1. Unified Architecture Comparison
All candidate architectures were evaluated on the identical MovieLens 1M split (`seed = 425`, 30 stratified target users, 1,222 eligible test pairs):

| Architecture | Test MAE | Test RMSE | Coverage (%) | Comparison Reduction | Offline Build (s) | Online Latency (ms/user) | Est. Memory (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Global Item-Based CF ($\beta=40, k=20$)** | **0.7152** | **0.9147** | **100.00%** | N/A ($n < m$) | **2.20** | **1.35** | **104.8** |
| Global Item-Based CF (Raw $\beta=0, k=20$) | 0.7129 | 0.9117 | 100.00% | N/A ($n < m$) | 2.20 | 1.12 | 104.8 |
| Global User-Based CF ($\beta=20, k=20$) | 0.7282 | 0.9353 | 100.00% | 0.0% | 6.24 | 26.84 | 278.3 |
| **Boundary-Relaxed Cluster CF ($K=10, J=2, R=10$)** | **0.7300** | **0.9317** | **99.92%** | **65.2%** | 2.24 | 25.95 | ~91.0 |
| Boundary-Relaxed Cluster CF ($K=20, J=2, R=10$) | 0.7378 | 0.9417 | 99.92% | 81.9% | 1.55 | 9.02 | ~48.2 |
| Strict Cluster CF ($K=5$, Best Silhouette) | 0.7379 | 0.9487 | 99.67% | 78.9% | 1.47 | 13.37 | 60.3 |
| Strict Cluster CF ($K=10$) | 0.7498 | 0.9616 | 99.43% | 89.3% | 0.92 | 5.83 | 30.3 |

## 2. Final Engineering Recommendation
1. **Primary Deployment Architecture for MovieLens 1M: Global Item-Based CF (Adjusted Cosine, $\beta=40, k=20$).**
   - **Accuracy & Coverage:** Achieves the best overall validated accuracy (`MAE = 0.7152`, `RMSE = 0.9147`)—beating Global User-Based CF (`0.7282`) by `0.0130` MAE—with `100.0%` coverage.
   - **Latency & Memory:** Because MovieLens 1M has fewer items than users ($n = 3,706 < m = 6,040$), the item-item similarity matrix is **2.66x smaller** (`104.8 MB` vs. `278.3 MB`), builds offline in `2.20s`, and serves online predictions in **`1.35 ms/user`**—faster than even Strict Cluster User CF at $K=50$ (`1.62 ms/user`).
   - **Stability:** Item-item similarities evolve far more slowly than user-user similarities as new ratings arrive, allowing safe offline precomputation with periodic batch refreshes.
   - **Nuance on Significance Weighting:** While $\beta=40$ minimizes validation MAE (`0.6989`) and eliminates 79% of noisy neighbors for infrequent items, it slightly over-penalizes niche items on test (`0.8921` vs. `0.8816` raw). In production, an adaptive or moderate threshold ($\beta \in [10, 20]$) or popularity-aware fallback avoids over-shrinking long-tail items.

2. **Recommended User-Based Architecture (When Item-Based CF Is Infeasible, e.g., $n \gg m$ or Dynamic News/Social Feeds):**
   - **Boundary-Relaxed Cluster User-Based CF ($K=10, J=2, R=10$)** is strictly superior to Strict Clustering. Strict $K=10$ loses substantial accuracy (`MAE = 0.7498`, `+0.0216` over Global) because behavioral summary clustering discards true taste neighbors across cluster boundaries. Adding boundary relaxation ($J=2$ nearest clusters + $R=10$ nearest boundary users) recovers nearly all lost accuracy (`MAE = 0.7300`, `RMSE = 0.9317`—even edging out Global RMSE `0.9353`) and restores coverage to `99.92%` while cutting similarity comparisons by **65.2%**.
   - **Under Tight Latency SLAs:** **Boundary-Relaxed $K=20$ ($J=2, R=10$)** achieves `MAE = 0.7378` (matching Strict $K=5$'s `0.7379`), higher coverage (`99.92%` vs. `99.67%`), **81.9%** fewer comparisons, and faster online serving (`9.02 ms/user` vs. `13.37 ms/user`).

3. **When Clustering Is NOT Justified:**
   - At the scale of MovieLens 1M ($m = 6,040, n = 3,706$), **Global Item-Based CF** is already faster, smaller in memory, and more accurate than any clustered User-Based CF variant. Clustering becomes essential only when the active user base scales to $m \ge 10^5$–$10^6$ (where $O(m^2)$ dense storage exceeds RAM) and item-based CF cannot be used due to extreme catalog churn or $n \gg m$.
