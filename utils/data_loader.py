# Name: Omar Fakka | Student ID: 222200019
# Shared data preparation (MovieLens 1M). All paths are relative to this file.
#
# Protocol (Assignment spec, section 2.3), random seed = 425:
#   1. Clean: drop invalid ratings (not in 1..5 / missing), resolve duplicate (user,item)
#      records by keeping the LATEST timestamp.
#   2. Test set  = 20% of all observed ratings, random permutation with seed 425.
#      Any test row whose user or item has no remaining training rating is moved back
#      to training  -> every test user and test item is represented in training.
#   3. Validation = 20% of the remaining training rows (random, seed 425).
#      train_sub = 80% of train (for choosing parameters); train_full = train_sub + val
#      (used for final fitting and for all Section 1 statistics).
#   4. 30 target users: >=20 training ratings AND >=10 test ratings, 10 each from the
#      low / medium / high activity tertiles (by training-rating count), seed 425.
import json
import os
import numpy as np
import pandas as pd

SEED = 425
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
DATA_PATH = os.path.join(ROOT, "dataset", "ratings.dat")
RES = os.path.join(ROOT, "results", "section1_part2")


def load_raw():
    return pd.read_csv(DATA_PATH, sep="::", engine="python", header=None,
                       names=["userId", "itemId", "rating", "timestamp"])


def clean(df):
    n0 = len(df)
    df = df.dropna()
    df = df[(df["rating"] >= 1) & (df["rating"] <= 5)]
    n_invalid = n0 - len(df)
    df = df.sort_values("timestamp")
    n1 = len(df)
    df = df.drop_duplicates(["userId", "itemId"], keep="last")   # conflict rule: latest wins
    return df.reset_index(drop=True), {"raw_rows": n0, "invalid_removed": n_invalid,
                                       "duplicates_removed": n1 - len(df)}


def split(df):
    rng = np.random.RandomState(SEED)
    perm = rng.permutation(len(df))
    n_test = int(round(0.2 * len(df)))
    test = df.iloc[perm[:n_test]]
    train = df.iloc[perm[n_test:]]
    # keep every test user / item represented in training
    u_ok = test["userId"].isin(set(train["userId"]))
    i_ok = test["itemId"].isin(set(train["itemId"]))
    back = test[~(u_ok & i_ok)]
    test = test[u_ok & i_ok]
    train = pd.concat([train, back])
    # validation = 20% of remaining training rows
    rng2 = np.random.RandomState(SEED)
    p2 = rng2.permutation(len(train))
    n_val = int(round(0.2 * len(train)))
    val = train.iloc[p2[:n_val]]
    train_sub = train.iloc[p2[n_val:]]
    return (train.reset_index(drop=True), train_sub.reset_index(drop=True),
            val.reset_index(drop=True), test.reset_index(drop=True), len(back))


def pick_targets(train, test):
    n_tr = train.groupby("userId").size()
    n_te = test.groupby("userId").size()
    elig = pd.DataFrame({"n_train": n_tr, "n_test": n_te}).dropna()
    elig = elig[(elig.n_train >= 20) & (elig.n_test >= 10)]
    elig["group"] = pd.qcut(elig["n_train"], 3, labels=["low", "medium", "high"])
    rng = np.random.RandomState(SEED)
    chosen = []
    for g in ["low", "medium", "high"]:
        ids = np.sort(elig.index[elig["group"] == g].to_numpy())
        chosen += list(rng.choice(ids, 10, replace=False))
    out = elig.loc[chosen].reset_index().rename(columns={"index": "userId"})
    out.columns = ["userId", "n_train", "n_test", "activity_group"]
    return out, len(elig)


def prepare(force=False):
    os.makedirs(RES, exist_ok=True)
    p_full = os.path.join(RES, "train_ratings.csv")
    if not force and os.path.exists(p_full):
        return load_prepared()
    df, rep = clean(load_raw())
    train, train_sub, val, test, moved = split(df)
    targets, n_elig = pick_targets(train, test)
    train.to_csv(p_full, index=False)
    train_sub.to_csv(os.path.join(RES, "train_sub_ratings.csv"), index=False)
    val.to_csv(os.path.join(RES, "val_ratings.csv"), index=False)
    test.to_csv(os.path.join(RES, "test_ratings.csv"), index=False)
    targets.to_csv(os.path.join(RES, "target_users.csv"), index=False)
    rep.update({"clean_rows": len(df), "train_full": len(train), "train_sub": len(train_sub),
                "validation": len(val), "test": len(test), "test_rows_moved_back_to_train": moved,
                "users": int(df.userId.nunique()), "items": int(df.itemId.nunique()),
                "eligible_target_users": int(n_elig), "seed": SEED})
    with open(os.path.join(RES, "split_report.json"), "w") as f:
        json.dump(rep, f, indent=2)
    return load_prepared()


def load_prepared():
    train = pd.read_csv(os.path.join(RES, "train_ratings.csv"))
    test = pd.read_csv(os.path.join(RES, "test_ratings.csv"))
    targets = pd.read_csv(os.path.join(RES, "target_users.csv"))
    return train, test, targets


if __name__ == "__main__":
    tr, te, tg = prepare(force=True)
    print(open(os.path.join(RES, "split_report.json")).read())
    print(tg.groupby("activity_group")["n_train"].describe())
