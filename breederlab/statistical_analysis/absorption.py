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
        self.W = N / self.r[:, None]
        informative = np.flatnonzero(self.r[self.entry] > 1)
        Bs = indicator_matrix(self.block[informative], b) - self.W[self.entry[informative]]
        self.U = np.zeros((self.n, 0))
        self.VSinv = np.zeros((b, 0))
        self.V = np.zeros((b, 0))
        if len(informative) and b > 1:
            U, s, Vt = np.linalg.svd(Bs, full_matrices=False)
            keep = s > max(Bs.shape) * _EPS * max(1.0, s.max()) * 1e3
            self.U = np.zeros((self.n, int(keep.sum())))
            self.U[informative] = U[:, keep]
            self.V = Vt[keep].T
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
