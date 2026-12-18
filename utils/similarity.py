# Name: Omar Fakka | Student ID: 222200019
# Shared helpers for Section 1 Part 2. Missing ratings are NEVER treated as zero:
# R holds ratings only where observed, M is the 0/1 "observed" mask.
import numpy as np
from scipy.sparse import csr_matrix


class RatingMatrix:
    def __init__(self, train):
        self.users = np.sort(train["userId"].unique())
        self.items = np.sort(train["itemId"].unique())
        self.u_idx = {u: k for k, u in enumerate(self.users)}
        self.i_idx = {i: k for k, i in enumerate(self.items)}
        r = train["userId"].map(self.u_idx).to_numpy()
        c = train["itemId"].map(self.i_idx).to_numpy()
        shape = (len(self.users), len(self.items))
        self.R = csr_matrix((train["rating"].to_numpy(float), (r, c)), shape=shape)
        self.M = csr_matrix((np.ones(len(train)), (r, c)), shape=shape)
        self.R2 = self.R.multiply(self.R).tocsr()
        self.n_u = np.asarray(self.M.sum(axis=1)).ravel()      # |I_u|

    def rows(self, user_ids):
        return [self.u_idx[u] for u in user_ids]


def pair_stats(rm, target_ids):
    """For each target u and every other user v, return dense arrays (n_targets x m):
       co  = |I_u ∩ I_v|
       cos = raw cosine computed ONLY over the co-rated items (convention used everywhere):
             sum_i r_ui r_vi / ( sqrt(sum_i r_ui^2) * sqrt(sum_i r_vi^2) ),  i in I_u ∩ I_v
       NaN where co = 0 (undefined; not converted to 0)."""
    t = rm.rows(target_ids)
    co = (rm.M[t] @ rm.M.T).toarray()
    num = (rm.R[t] @ rm.R.T).toarray()
    du = (rm.R2[t] @ rm.M.T).toarray()          # sum over co-rated of r_u^2
    dv = (rm.M[t] @ rm.R2.T).toarray()          # sum over co-rated of r_v^2
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = num / np.sqrt(du * dv)
    cos[co == 0] = np.nan
    for k, row in enumerate(t):                 # exclude the target itself
        co[k, row] = 0
        cos[k, row] = np.nan
    return co, cos


def common_items(rm, u, v):
    """Items rated by both users with their ratings (for worked examples)."""
    ru, rv = rm.R[rm.u_idx[u]], rm.R[rm.u_idx[v]]
    iu, iv = set(ru.indices), set(rv.indices)
    both = sorted(iu & iv)
    ru_d, rv_d = ru.toarray().ravel(), rv.toarray().ravel()
    return [(int(rm.items[i]), float(ru_d[i]), float(rv_d[i])) for i in both]
