#name --> mahmoud abdallah
#id ----> 223102112


from common import DATA_FILE
import pandas as pd

df = pd.read_csv(DATA_FILE, sep="::", engine="python",
                 names=["userid", "movieid", "rating", "timestamp"])
print("Columns:", list(df.columns))
print(df.head())
print("Shape:", df.shape)
print(df.dtypes)
print("Nulls:\n", df.isnull().sum())

n_users = df["userid"].nunique()
n_items = df["movieid"].nunique()
n_ratings = len(df)
sparsity = 1 - n_ratings / (n_users * n_items)
print("Users:", n_users)
print("Movies:", n_items)
print("Ratings:", n_ratings)
print("Sparsity: {:.4f}".format(sparsity))
print("Rating distribution:\n", df["rating"].value_counts().sort_index())
print("Avg rating:", df["rating"].mean())
print("Duplicates:", df.duplicated(["userid", "movieid"]).sum())
