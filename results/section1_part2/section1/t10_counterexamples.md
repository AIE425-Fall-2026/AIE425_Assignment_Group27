# Five documented counterexamples (Section 1, Part 2)

**CE1 - A single common item gives a perfect similarity**
- Pair: target 2477 / candidate 3
- Co-rated: 1
- Raw cosine: 1.0 | Jaccard: 0.0116
- Why: 10,424 eligible pairs have co = 1 and 10,424 of them have cosine exactly 1.0: with one positive rating each, cosine = r_u*r_v/(r_u*r_v) = 1.

**CE2 - Low overlap beats high overlap on raw cosine (same target)**
- Pair: target 602: neighbour 861 vs 563
- Co-rated: 4 vs 88
- Raw cosine: 0.9956 vs 0.9042
- Why: Ranking by raw cosine puts the 2-item neighbour above the 121-item neighbour; the larger overlap is the better-supported estimate.

**CE3 - Cosine = 1 but Jaccard almost 0**
- Pair: target 473 / candidate 4819
- Co-rated: 2
- Raw cosine: 1.0 | Jaccard: 0.0041
- Why: Proportional ratings on the 2 common items, but histories of 37 and 453 items: Jaccard = 0.0041.

**CE4 - More co-rated items LOWER the cosine**
- Pair: pair from Task 9 (Q1.6)
- Co-rated: 34
- Raw cosine: 0.9929 (first 3 items) -> 0.8182 (all items)
- Why: New common items on which the ratings disagree reduce the angle-based similarity.

**CE5 - Perfect agreement on common items, tiny overlap with the full histories**
- Pair: target 473 / candidate 3724
- Co-rated: 8
- Raw cosine: 1.0 | Jaccard: 0.0173
- Why: Mean absolute rating difference = 0.0 on 8 items, yet histories have 37 and 434 items.

Bonus (T7): high Jaccard but low cosine: target 3012 / candidate 1434, Jaccard = 0.162 but cosine = 0.731.