#name --> mahmoud abdallah
#id ----> 223102112




from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent
DATA_FILE = BASE.parents[1] / "dataset" / "ratings.dat"
RESULTS = BASE.parents[1] / "results" / "section1_part1"
RESULTS.mkdir(exist_ok=True)

def load_data():
    df = pd.read_csv(
        DATA_FILE,
        sep="::",
        engine="python",
        names=["userid", "movieid", "rating", "timestamp"]
    )
    df = df.rename(columns={"userid": "user_id", "movieid": "item_id"})
    df = df.dropna(subset=["user_id", "item_id", "rating"])
    df = df[(df["rating"] >= 0.5) & (df["rating"] <= 5)]
    df = df.drop_duplicates(subset=["user_id", "item_id"], keep="last")
    return df
