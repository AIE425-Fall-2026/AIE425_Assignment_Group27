# Name: Ahmed Elsayed Elshenawy | Student ID: 222100036
# Track C — Section 2, Part 1: User-Based Collaborative Filtering

import numpy as np
from scipy import sparse
from .config import MIN_COMMON

class Mats:
    """Sparse rating, indicator and mean-centered matrices built from a training set."""

    def __init__(self, tr, m, n):
        u, i = tr["u"].values, tr["i"].values
        r = tr["rating"].values.astype(float)
        mk = lambda d: sparse.csr_matrix((d, (u, i)), shape=(m, n))
        self.R, self.M, self.R2 = mk(r), mk(np.ones_like(r)), mk(r * r)
        cnt = np.asarray(self.M.sum(axis=1)).ravel()
        s = np.asarray(self.R.sum(axis=1)).ravel()
        self.mu = np.divide(s, cnt, out=np.zeros(m), where=cnt > 0)
        c = r - self.mu[u]
        self.C, self.C2 = mk(c), mk(c * c)
        csc = self.R.tocsc()
        self.cp, self.ci, self.cd = csc.indptr, csc.indices, csc.data

    def item_col(self, i):
        a, b = self.cp[i], self.cp[i + 1]
        return self.ci[a:b], self.cd[a:b]

    def row(self, u):
        a, b = self.R.indptr[u], self.R.indptr[u + 1]
        return dict(zip(self.R.indices[a:b], self.R.data[a:b]))


def similarities(mats, targets):
    """Compute raw cosine, mean-centered cosine and Pearson similarity between each target user and all users, with the number of common items."""
    T = np.asarray(targets)
    Rt, Mt, R2t, Ct, C2t = mats.R[T], mats.M[T], mats.R2[T], mats.C[T], mats.C2[T]
    f = lambda a, b: (a @ b.T).toarray()
    n = f(Mt, mats.M)
    Sx, Sy, Sxy = f(Rt, mats.M), f(Mt, mats.R), f(Rt, mats.R)
    Sxx, Syy = f(R2t, mats.M), f(Mt, mats.R2)
    Cxy, Cxx, Cyy = f(Ct, mats.C), f(C2t, mats.M), f(Mt, mats.C2)
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = Sxy / np.sqrt(Sxx * Syy)
        mc = Cxy / np.sqrt(Cxx * Cyy)
        vx = np.maximum(Sxx - Sx ** 2 / n, 0)
        vy = np.maximum(Syy - Sy ** 2 / n, 0)
        pear = (Sxy - Sx * Sy / n) / np.sqrt(vx * vy)
        pear[(vx <= 1e-12) | (vy <= 1e-12)] = np.nan
    out = {}
    for name, s in [("raw", raw), ("mc", mc), ("pearson", pear)]:
        s = np.clip(s, -1, 1)
        s[(n < MIN_COMMON) | ~np.isfinite(s)] = np.nan
        s[np.arange(len(T)), T] = np.nan
        out[name] = s
    return out, n


def discount(sim, n, beta):
    """Apply significance weighting: DS = sim * min(n_common, beta) / beta."""
    return sim if beta == 0 else sim * np.minimum(n, beta) / beta


def top_k_list(row, k):
    """Return the indices of the k most similar neighbors with positive, defined similarity."""
    s = np.where(np.isfinite(row) & (row > 0), row, -np.inf)
    order = np.lexsort((np.arange(len(s)), -s))[:k]
    return [int(j) for j in order if np.isfinite(s[j])]

