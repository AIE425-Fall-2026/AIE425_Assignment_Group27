# Diagnostic conclusion (Section 1 - Part 2)

1. **Overlap is thin.** Median co-rated count over eligible pairs is 10; 31.6% of pairs share <= 5 items and 10,424 share exactly one.

2. **Raw cosine is compressed and unreliable at low overlap.** Because MovieLens ratings are all positive, raw cosine has mean 0.956 and std 0.040; the highest values come from the smallest overlaps (corr(log co, cosine) = -0.23).

3. **Top-k selection by raw cosine is dominated by noise.** The median target has 399 pairs with cosine exactly 1.0 (30/30 targets have at least 10 ties), so its top-10 is decided by ties; even with ties broken in favour of the larger overlap, 83.3% of the top-10 neighbours share <= 5 items (median overlap 4).

4. **Cosine and Jaccard disagree.** Pearson(cosine, Jaccard) = -0.12; only 0.56% of high-cosine pairs (>= 0.99) also have top-10% Jaccard (T7), so neither measure alone describes 'similar users'.

5. **Held-out evidence favours larger overlap.** Among pairs with cosine >= 0.99, the neighbour's rating error on the target's TEST items is 0.99 (overlap 1-5), 0.77 (6-20), 0.59 (>20) (T9, Q1.5).

6. **Coverage risk for significance weighting.** Median number of candidates with co >= beta by activity group (beta = 5, 10, 20, 40):

```
       median                   min             
group    high     low  medium  high   low medium
beta                                            
5      5517.0  3224.0  4239.0  5140  1502   3634
10     4347.0  1624.0  2737.0  3749   417   2379
20     2924.0   392.0  1412.0  2281    22   1157
40     1550.0     0.0   366.0   958     0    223
```
Low-activity target users lose most candidates as beta grows, so larger beta values will reduce coverage for them.

7. **Heavy users act as hubs.** Candidates with >= 1000 ratings appear in 420 target-pairs and are the largest-overlap neighbours of many targets (e.g. user 1680), so overlap partly reflects activity rather than taste.



**Implications for later experiments:** use mean-centred cosine or Pearson instead of raw cosine, apply significance weighting (discount factor) with beta chosen against the overlap distribution above, handle ties and co = 1 explicitly, and report coverage next to MAE/RMSE.