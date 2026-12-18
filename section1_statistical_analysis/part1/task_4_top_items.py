#name --> mahmoud abdallah
#id ----> 223102112



import math
from common import load_data, RESULTS
df = load_data()
item_stats = df.groupby("item_id")["rating"].agg(count="count", mean="mean")
n = df["item_id"].nunique()
nr = len(df)
top_n = math.ceil(0.10 * n)
top_items = item_stats.sort_values("count", ascending=False).head(top_n)
share = top_items["count"].sum() / nr * 100
top_items.to_csv(RESULTS / "top10pct_items.csv")
print("Top 10% items =", top_n)
print(f"Their share of all ratings: {share:.2f}%")
