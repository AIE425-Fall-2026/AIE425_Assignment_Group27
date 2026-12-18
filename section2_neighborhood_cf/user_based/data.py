# Name: Ahmed Elsayed Elshenawy | Student ID: 222100036
# Track C — Section 2, Part 1: User-Based Collaborative Filtering

import numpy as np
import pandas as pd
from pathlib import Path
from .config import (DATA_FILE, DATASET_DIR, SPLITS, SEED, RATING_MIN, RATING_MAX, N_TARGETS, say)

def load_ratings():
    """Read the ratings file and return a DataFrame with user_id, item_id and rating columns."""
    if DATA_FILE is not None:
        path = Path(DATA_FILE)
    else:
        exts = {".csv", ".dat", ".tsv", ".txt", ".data"}
        files = sorted(p for p in DATASET_DIR.iterdir() if p.suffix.lower() in exts)
        rf = [p for p in files if "rating" in p.name.lower()]
        path = (rf or files)[0]
    say(f"Data file: {path.name}")
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        first = f.readline()
    if "::" in first:
        sep, eng = "::", "python"
    elif "\t" in first:
        sep, eng = "\t", "c"
    elif "," in first:
        sep, eng = ",", "c"
    elif ";" in first:
        sep, eng = ";", "c"
    else:
        sep, eng = r"\s+", "python"
    toks = [t.strip().lower() for t in first.strip().split(sep if sep != r"\s+" else None)]
    known = {"userid", "user_id", "user", "reviewerid", "customer_id", "movieid", "movie_id",
             "itemid", "item_id", "item", "asin", "book_id", "bookid", "rating", "score",
             "stars", "overall", "business_id"}
    if any(t in known for t in toks):
        df = pd.read_csv(path, sep=sep, engine=eng)
        low = {c: c.strip().lower() for c in df.columns}

        def pick(c):
            return next((k for k, v in low.items() if v in c), None)

        u = pick(["userid", "user_id", "user", "reviewerid", "customer_id"])
        i = pick(["movieid", "movie_id", "itemid", "item_id", "item", "asin", "book_id",
                  "bookid", "business_id"])
        r = pick(["rating", "score", "stars", "overall"])
        t = pick(["timestamp", "time", "unixreviewtime", "date"])
        if not (u and i and r):
            raise ValueError(f"Could not identify the user, item and rating columns: {list(df.columns)}")
        cols = {u: "user_id", i: "item_id", r: "rating"}
        if t:
            cols[t] = "timestamp"
        df = df.rename(columns=cols)[list(cols.values())]
    else:
        df = pd.read_csv(path, sep=sep, engine=eng, header=None)
        names = ["user_id", "item_id", "rating", "timestamp"][: df.shape[1]]
        df = df.iloc[:, : len(names)]
        df.columns = names
    return df


def clean(df):
    """Remove null, out-of-range and duplicate (user, item) records; the last rating is kept for duplicates."""
    n0 = len(df)
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df = df.dropna(subset=["user_id", "item_id", "rating"])
    df = df[(df["rating"] >= RATING_MIN) & (df["rating"] <= RATING_MAX)]
    if "timestamp" in df.columns:
        df = df.sort_values("timestamp", kind="stable")
    df = df.drop_duplicates(subset=["user_id", "item_id"], keep="last").reset_index(drop=True)
    say(f"Cleaning: {n0} rows -> {len(df)} rows (nulls, out-of-range, duplicates removed; "
        f"duplicate rule = keep last rating)")
    return df[["user_id", "item_id", "rating"]]


def make_splits(df):
    """Create the fixed 20% test set and a 20% validation subset of the training data (seed 425)."""
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(df))
    n_test = int(round(0.2 * len(df)))
    test, train = df.iloc[perm[:n_test]], df.iloc[perm[n_test:]]
    ok = test["u"].isin(train["u"]) & test["i"].isin(train["i"])
    train = pd.concat([train, test[~ok]])
    test = test[ok]
    tperm = rng.permutation(len(train))
    n_val = int(round(0.2 * len(train)))
    val, core = train.iloc[tperm[:n_val]], train.iloc[tperm[n_val:]]
    okv = val["u"].isin(core["u"]) & val["i"].isin(core["i"])
    core = pd.concat([core, val[~okv]])
    val = val[okv]
    return train, core, val, test


def pick_targets(train, test):
    """Select 30 target users with at least 20 training and 10 test ratings, spread across low, medium and high activity."""
    e = pd.DataFrame({"train": train.groupby("u").size(), "test": test.groupby("u").size()}).dropna()
    e = e[(e["train"] >= 20) & (e["test"] >= 10)].sort_values("train")
    if len(e) < N_TARGETS:
        raise RuntimeError("Fewer than 30 users satisfy the target-user requirements; obtain TA approval for an alternative selection.")
    rng = np.random.default_rng(SEED)
    chosen, tiers = [], np.array_split(e.index.values, 3)
    for name, t in zip(["low", "medium", "high"], tiers):
        for u in rng.choice(t, size=N_TARGETS // 3, replace=False):
            chosen.append((int(u), name))
    return chosen


def prepare(df):
    """Index users and items, then create or load the train, validation and test splits and the target users."""
    df = df.copy()
    df["u"], uniq_users = pd.factorize(df["user_id"], sort=True)
    df["i"], uniq_items = pd.factorize(df["item_id"], sort=True)
    files = ["train_full.csv", "train_core.csv", "val.csv", "test.csv", "target_users.csv"]
    if all((SPLITS / f).exists() for f in files):
        say("Using existing splits from results/splits/")
        uidx, iidx = pd.Index(uniq_users), pd.Index(uniq_items)

        def rd(name):
            d = pd.read_csv(SPLITS / name)
            d["u"] = uidx.get_indexer(d["user_id"])
            d["i"] = iidx.get_indexer(d["item_id"])
            return d

        train, core, val, test = rd(files[0]), rd(files[1]), rd(files[2]), rd(files[3])
        t = pd.read_csv(SPLITS / files[4])
        targets = [(int(uidx.get_loc(x)), c) for x, c in zip(t["user_id"], t["activity_group"])]
    else:
        train, core, val, test = make_splits(df)
        targets = pick_targets(train, test)
        for d, name in zip([train, core, val, test], files[:4]):
            d[["user_id", "item_id", "rating"]].to_csv(SPLITS / name, index=False)
        pd.DataFrame({"user_id": [uniq_users[u] for u, _ in targets],
                      "activity_group": [c for _, c in targets]}).to_csv(SPLITS / files[4], index=False)
        say(f"Splits (seed {SEED}): train {len(train)} (core {len(core)}, validation {len(val)}), "
            f"test {len(test)}")
    return uniq_users, uniq_items, train, core, val, test, targets

