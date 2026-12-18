#name --> mahmoud abdallah
#id ----> 223102112





import matplotlib.pyplot as plt
from common import load_data, RESULTS
df = load_data()
user_stats = df.groupby("user_id")["rating"].agg(count="count", mean="mean")
pearson = user_stats["count"].corr(user_stats["mean"])
spearman = user_stats["count"].corr(user_stats["mean"], method="spearman")
print(f"Pearson = {pearson:.2f}, Spearman = {spearman:.2f}")
plt.scatter(user_stats["count"], user_stats["mean"], s=6, alpha=0.3)
plt.xscale("log")
plt.title(f"User activity vs average rating (Pearson r = {pearson:.2f})")
plt.xlabel("Number of ratings per user (log scale)")
plt.ylabel("Average rating of user")
plt.savefig(RESULTS / "activity_vs_mean.png", dpi=150)
plt.show()
