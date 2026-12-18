# Name: Ahmed Elsayed Elshenawy | Student ID: 222100036
# Track C — Section 2, Part 1: User-Based Collaborative Filtering

import numpy as np
import pandas as pd
from .config import RATING_MIN, RATING_MAX

def predict(mats, sim, tpos, pairs, mode, k):
    """Predict ratings for (user, item) pairs from the k most similar neighbors who rated the item."""
    preds = np.full(len(pairs), np.nan)
    nused = np.zeros(len(pairs), dtype=int)
    sets = [frozenset()] * len(pairs)
    for idx, (u, i) in enumerate(zip(pairs["u"].values, pairs["i"].values)):
        users, rats = mats.item_col(i)
        s = sim[tpos[u]][users]
        good = np.isfinite(s) & (s > 0)
        if not good.any():
            continue
        users, rats, s = users[good], rats[good], s[good]
        if len(s) > k:
            o = np.lexsort((users, -s))[:k]
            users, rats, s = users[o], rats[o], s[o]
        tot = s.sum()
        if mode == "raw":
            p = (s * rats).sum() / tot
        else:
            p = mats.mu[u] + (s * (rats - mats.mu[users])).sum() / tot
        preds[idx] = min(max(p, RATING_MIN), RATING_MAX)
        nused[idx] = len(s)
        sets[idx] = frozenset(users.tolist())
    return preds, nused, sets


def metrics(pred, actual):
    """Compute MAE, RMSE and prediction coverage over the successfully predicted pairs."""
    ok = np.isfinite(pred)
    if ok.sum() == 0:
        return dict(MAE=np.nan, RMSE=np.nan, coverage_pct=0.0, n_pred=0, n_requested=len(pred))
    e = pred[ok] - actual[ok]
    return dict(MAE=np.abs(e).mean(), RMSE=np.sqrt((e ** 2).mean()),
                coverage_pct=ok.mean() * 100, n_pred=int(ok.sum()), n_requested=len(pred))


def per_user_mae(pairs, pred):
    """Compute the mean absolute error of each target user."""
    d = pd.DataFrame({"u": pairs["u"].values, "err": np.abs(pred - pairs["rating"].values)})
    return d.dropna().groupby("u")["err"].mean()

