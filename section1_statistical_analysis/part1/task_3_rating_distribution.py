#name --> mahmoud abdallah
#id ----> 223102112




import matplotlib.pyplot as plt
from common import load_data, RESULTS
df = load_data()
global_dist = df["rating"].value_counts().sort_index()
plt.bar(global_dist.index.astype(str), global_dist.values, edgecolor="black")
plt.title("Global Rating Distribution")
plt.xlabel("Rating value")
plt.ylabel("Number of ratings")
plt.savefig(RESULTS / "rating_distribution.png", dpi=150)
plt.show()
