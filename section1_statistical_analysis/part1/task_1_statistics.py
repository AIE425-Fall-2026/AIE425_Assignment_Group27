#name --> mahmoud abdallah
#id ----> 223102112




from common import load_data, RESULTS
df = load_data()
user_stats = df.groupby("user_id")["rating"].agg(count="count", mean="mean")
item_stats = df.groupby("item_id")["rating"].agg(count="count", mean="mean")
global_dist = df["rating"].value_counts().sort_index()
user_stats.to_csv(RESULTS / "user_stats.csv")
item_stats.to_csv(RESULTS / "item_stats.csv")
global_dist.to_csv(RESULTS / "global_distribution.csv")
print(user_stats.describe())
print(item_stats.describe())
print(global_dist)
