r"""Least squares for the entry + block model with very many, mostly unreplicated, entries.

Model: y = entry + block + e, with v entries and b blocks. A dense fit costs O(n v^2),
which is slow for germplasm trials with thousands of accessions. Absorption gives the
same least-squares results at O(n b^2):

1. Sweep out entries: subtract each entry's own mean from y and from the block columns.
   Plots of unreplicated entries become exactly zero, so only replicated entries carry
   information about blocks and error.
2. Take the SVD  B~ = U S V'  of the swept block columns. Then
       rank(model) = v + rank(B~),     M_full y = y~ - U U' y~   (residuals),
       block solution  g = V S^-1 U' y~   (minimum norm).
3. Least-squares mean of entry i over a chosen set of blocks (weights u, sum 1), with
   w_i the proportions of entry i's plots in each block:
       m_i = ybar_i - (w_i - u)' g,
       Cov(m_i, m_j) = sigma2 [ d_ij / r_i + a_i' a_j ],   a_i = (w_i - u)' V S^-1.
   (Entry means are uncorrelated with g, which uses only within-entry contrasts.)
   m_i is estimable iff w_i - u lies in the row space of B~.

With b = 1 (no blocks) step 2 is empty and the model is a one-way classification.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from breederlab.statistical_analysis.linear import _EPS, indicator_matrix


class EntryBlockModel:
    def __init__(self, entry: np.ndarray, v: int, block: np.ndarray, b: int):
        self.entry, self.block = np.asarray(entry, int), np.asarray(block, int)
        self.n, self.v, self.b = len(self.entry), v, b
        self.r = np.bincount(self.entry, minlength=v).astype(float)
        N = np.zeros((v, b))
        np.add.at(N, (self.entry, self.block), 1.0)
        self.N = N
        self.block_size = N.sum(axis=0)
        self.W = N / self.r[:, None]
        informative = np.flatnonzero(self.r[self.entry] > 1)
        Bs = indicator_matrix(self.block[informative], b) - self.W[self.entry[informative]]
        self.U = np.zeros((self.n, 0))
        self.VSinv = np.zeros((b, 0))
        self.V = np.zeros((b, 0))
        self.s = np.zeros(0)
        if len(informative) and b > 1:
            U, s, Vt = np.linalg.svd(Bs, full_matrices=False)
            keep = s > max(Bs.shape) * _EPS * max(1.0, s.max()) * 1e3
            self.U = np.zeros((self.n, int(keep.sum())))
            self.U[informative] = U[:, keep]
            self.V, self.s = Vt[keep].T, s[keep]
            self.VSinv = self.V / s[keep]
        self.block_rank = self.U.shape[1]
        self.rank = v + self.block_rank
        self.residual_df = self.n - self.rank

    # -- projections (y may be a vector or an n x m matrix)
    def entry_means(self, Y: np.ndarray) -> np.ndarray:
        Y2 = Y.reshape(self.n, -1)
        out = np.column_stack([np.bincount(self.entry, Y2[:, j], minlength=self.v) for j in range(Y2.shape[1])])
        return (out / self.r[:, None]).reshape((self.v,) + Y.shape[1:])

    def sweep_entries(self, Y: np.ndarray) -> np.ndarray:
        S = Y - self.entry_means(Y)[self.entry]
        S[self.r[self.entry] == 1] = 0.0
        return S

    def residuals(self, Y: np.ndarray) -> np.ndarray:
        S = self.sweep_entries(Y)
        for _ in range(2):  # twice, for orthogonality to working precision
            S = S - self.U @ (self.U.T @ S)
        return S

    def block_component(self, Y: np.ndarray) -> np.ndarray:
        """U'y~: its squared norm is SS(blocks eliminating entries)."""
        return self.U.T @ self.sweep_entries(Y)

    def leverage(self) -> np.ndarray:
        return 1.0 / self.r[self.entry] + np.sum(self.U ** 2, axis=1)

    # -- entries after blocks (the genotype line of an RCBD or alpha lattice; b = 1 gives a CRD)
    def sweep_blocks(self, Y: np.ndarray) -> np.ndarray:
        """Y minus its block means."""
        Y2 = Y.reshape(self.n, -1)
        m = np.column_stack([np.bincount(self.block, Y2[:, j], minlength=self.b) for j in range(Y2.shape[1])])
        return Y - (m / self.block_size[:, None])[self.block].reshape(Y.shape)

    def entry_adjusted(self, Y: np.ndarray) -> np.ndarray:
        """(M_blocks - M_full) Y: its squared norm is SS(entries eliminating blocks)."""
        return self.sweep_blocks(Y) - self.residuals(Y)

    @property
    def df_entry_adjusted(self) -> int:
        return self.rank - self.b

    def k_entry_adjusted(self) -> float:
        """Exact EMS coefficient of random entries: [tr(Z'Z) - ||P_blocks Z||^2] / df."""
        df = self.df_entry_adjusted
        return (self.n - float((self.N ** 2 / self.block_size).sum())) / df if df else float("nan")

    # -- connectedness
    def components(self) -> np.ndarray:
        """Component number of each block; blocks are linked when they share an entry."""
        g = coo_matrix((np.ones(self.n), (self.entry, self.v + self.block)), shape=(self.v + self.b,) * 2)
        return connected_components(g, directed=False)[1][self.v:]

    # -- least-squares means
    def block_solution(self, y: np.ndarray) -> np.ndarray:
        return self.VSinv @ self.block_component(y)

    def ls_means(self, y: np.ndarray, weights: np.ndarray):
        """(estimate, A, estimable); Var(m_i - m_j)/sigma2 = 1/r_i + 1/r_j + |A_i - A_j|^2."""
        D = self.W - weights
        est = self.entry_means(y) - D @ self.block_solution(y)
        miss = np.abs(D - (D @ self.V) @ self.V.T).max(axis=1)
        return est, D @ self.VSinv, miss <= 1e-8


@lru_cache(maxsize=4)
def _cached_model(entry: bytes, v: int, block: bytes, b: int) -> EntryBlockModel:
    return EntryBlockModel(np.frombuffer(entry, np.int64), v, np.frombuffer(block, np.int64), b)


def entry_block_model(entry: np.ndarray, v: int, block: np.ndarray, b: int) -> EntryBlockModel:
    """EntryBlockModel, reused when the same layout comes again. Traits recorded on the same plots
    share one decomposition, so 50 traits cost little more than one. Treat it as read-only."""
    return _cached_model(np.asarray(entry, np.int64).tobytes(), v, np.asarray(block, np.int64).tobytes(), b)


# ---------------------------------------------------------------- differences between entry means
def mean_difference_variance(d: np.ndarray, A: np.ndarray) -> float:
    """Mean of Var(m_i - m_j) over all pairs, for Var(m) = diag(d) + A A'."""
    m = len(d)
    if m < 2:
        return float("nan")
    trace = float(d.sum() + np.sum(A ** 2))
    total = float(d.sum() + np.sum(A.sum(axis=0) ** 2))
    return 2 * (m * trace - total) / (m * (m - 1))


def difference_se_summary(d: np.ndarray, A: np.ndarray, chunk: int = 512) -> tuple[float, float, float]:
    """(mean, min, max) of SE(m_i - m_j) over all pairs, for Var(m) = diag(d) + A A'. Works through
    the pairs in slices, so memory stays small however many entries there are."""
    m = len(d)
    if m < 2 or not np.all(np.isfinite(d)):
        return (float("nan"),) * 3
    v = d + np.sum(A ** 2, axis=1)
    tot, lo, hi = 0.0, np.inf, 0.0
    for a in range(0, m - 1, chunk):
        i = np.arange(a, min(a + chunk, m - 1))
        S = v[i][:, None] + v[None, a + 1:] - 2 * (A[i] @ A[a + 1:].T)
        S = np.sqrt(np.clip(S, 0, None))
        up = np.arange(a + 1, m)[None, :] > i[:, None]
        tot += float(S[up].sum())
        lo, hi = min(lo, float(S[up].min())), max(hi, float(S[up].max()))
    return tot / (m * (m - 1) / 2), lo, hi


MAX_PAIR_TABLE = 200


def pair_table(names, d: np.ndarray, A: np.ndarray):
    """SE(d) of every pair as a table, for up to MAX_PAIR_TABLE entries (None above: 2,000 entries
    would give 2 million rows per trait, which nobody reads and which fills the memory)."""
    import pandas as pd

    m = len(d)
    if m > MAX_PAIR_TABLE:
        return None
    i, j = np.triu_indices(m, 1)
    v = d[i] + d[j] + np.sum((A[i] - A[j]) ** 2, axis=1)
    names = np.array(names, dtype=object)
    return pd.DataFrame({"g1": names[i], "g2": names[j], "se_d": np.sqrt(v)})
