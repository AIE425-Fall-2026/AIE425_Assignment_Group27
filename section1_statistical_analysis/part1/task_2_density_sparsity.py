#name --> mahmoud abdallah
#id ----> 223102112




from common import load_data
df = load_data()
m = df["user_id"].nunique()
n = df["item_id"].nunique()
nr = len(df)
density = nr / (m * n) * 100
sparsity = 100 - density
print("Users:", m, "Items:", n, "Ratings:", nr)
print(f"Density: {density:.2f}%  Sparsity: {sparsity:.2f}%")
