#name --> mahmoud abdallah
#id ----> 223102112




from common import load_data, RESULTS
df = load_data()
user_stats = df.groupby("user_id")["rating"].agg(count="count", mean="mean")
mu = user_stats["mean"].mean()
sd = user_stats["mean"].std()
low_cut = mu - 0.5 * sd
high_cut = mu + 0.5 * sd

def label(x):
    if x < low_cut:
        return "strict"
    if x > high_cut:
        return "generous"
    return "moderate"

user_stats["category"] = user_stats["mean"].apply(label)
user_stats.to_csv(RESULTS / "user_categories.csv")
print(f"mu={mu:.2f}, sd={sd:.2f}, low_cut={low_cut:.2f}, high_cut={high_cut:.2f}")
print(user_stats["category"].value_counts())
