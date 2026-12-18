#name --> mahmoud abdallah
#id ----> 223102112





import numpy as np
import matplotlib.pyplot as plt
from common import load_data, RESULTS
df = load_data()
user_stats = df.groupby("user_id")["rating"].agg(count="count", mean="mean")
user_stats["std"] = df.groupby("user_id")["rating"].std()
active = user_stats[user_stats["count"] >= 20].dropna(subset=["std"]).sort_values("mean")
means = active["mean"].values
stds = active["std"].values

best = None
for i in range(0, len(active), 5):
    j = np.searchsorted(means, means[i] + 0.05, side="right")
    if j - i < 3:
        continue
    w = stds[i:j]
    lo = i + int(np.argmin(w))
    hi = i + int(np.argmax(w))
    mid = i + int(np.argmin(np.abs(w - (stds[lo] + stds[hi]) / 2)))
    if len({lo, mid, hi}) < 3:
        continue
    spread = stds[hi] - stds[lo]
    if best is None or spread > best[0]:
        best = (spread, lo, mid, hi)

if best is None:
    raise ValueError("Not enough active users to select three users.")

chosen = active.index[[best[1], best[2], best[3]]]
three = active.loc[chosen, ["count", "mean", "std"]]
three.to_csv(RESULTS / "three_users.csv")
print(three.round(2))

fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
for ax, uid in zip(axes, chosen):
    ratings = df.loc[df["user_id"] == uid, "rating"]
    counts = ratings.value_counts().reindex(sorted(df["rating"].unique()), fill_value=0)
    ax.bar(counts.index.astype(str), counts.values, edgecolor="black")
    ax.set_title(f"User {uid}: mean={ratings.mean():.2f}, std={ratings.std():.2f}")
    ax.set_xlabel("Rating value")
    ax.set_ylabel("Number of ratings")
fig.tight_layout()
fig.savefig(RESULTS / "three_users_histograms.png", dpi=150)
plt.show()
