#name --> mahmoud abdallah
#id ----> 223102112




from common import load_data, RESULTS
df = load_data()
user_stats = df.groupby("user_id")["rating"].agg(count="count", mean="mean")
mu = user_stats["mean"].mean()
sd = user_stats["mean"].std()
low_cut, high_cut = mu - 0.5 * sd, mu + 0.5 * sd

def label(x):
    if x < low_cut:
        return "strict"
    if x > high_cut:
        return "generous"
    return "moderate"

user_stats["category"] = user_stats["mean"].apply(label)
summary = user_stats.groupby("category").agg(
    users=("mean", "size"),
    avg_rating=("mean", "mean"),
    avg_ratings_per_user=("count", "mean"),
)
summary["pct_of_users"] = summary["users"] / summary["users"].sum() * 100
summary = summary.reindex(["strict", "moderate", "generous"])
user_stats.to_csv(RESULTS / "user_categories.csv")
summary.to_csv(RESULTS / "category_summary.csv")
print(summary.round(2))
