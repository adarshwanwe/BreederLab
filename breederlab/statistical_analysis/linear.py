r"""Least-squares engine for fixed-effects linear models.

Sequential (Type I) sums of squares
-----------------------------------
For a model with ordered terms T_1, ..., T_m (after the intercept) and design
matrices X_1, ..., X_m, let P_k be the orthogonal projector onto
col(1, X_1, ..., X_k). The sequential sum of squares of term k is

    SS(T_k | 1, T_1..T_{k-1}) = y' (P_k - P_{k-1}) y,

with degrees of freedom rank(P_k) - rank(P_{k-1}).

Implementation: block Gram-Schmidt. Each X_k is orthogonalised against the
current orthonormal basis (twice, for numerical stability), and an
orthonormal basis Q_k of what remains is obtained by SVD with a rank
tolerance. Then P_k - P_{k-1} = Q_k Q_k', so

    SS_k = ||Q_k' y||^2,   df_k = ncol(Q_k),
    SP_k(y, z) = (Q_k' y) . (Q_k' z)   (sum of cross-products, used later for
                                         covariance analysis).

This never forms X'X and never uses the "correction factor" hand formulas,
so it is free of catastrophic cancellation.

Henderson Method III coefficient
--------------------------------
If a term's effects are random, u ~ (0, sigma2_u I) entering through an
incidence matrix Z, then for the quadratic form SS_k = y'Q_kQ_k'y,

    E(SS_k) = df_k sigma2_e + tr(Q_k' Z Z' Q_k) sigma2_u + (fixed-effect terms
              that are zero if all fixed terms preceding or equal to k are
              in the model before k)

so the EMS coefficient is k_u = ||Q_k' Z||_F^2 / df_k (Henderson 1953;
Searle, Casella & McCulloch 1992, ch. 5). For balanced data this reduces to
the textbook values (e.g. r for genotypes in an RCBD with r blocks).

Least-squares means and their standard errors
---------------------------------------------
With an over-parameterised design matrix X (intercept plus one indicator
column per level of every factor), b = X^+ y (Moore-Penrose). For an
estimable function L b (L in the row space of X) the estimate L b and its
variance sigma2 L (X'X)^+ L' do not depend on the generalised inverse chosen.
Estimability is checked numerically: ||L - L X^+ X|| must be ~0.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_EPS = np.finfo(float).eps


def indicator_matrix(codes: np.ndarray, n_levels: int) -> np.ndarray:
    """n x n_levels 0/1 matrix with one column per factor level."""
    codes = np.asarray(codes, dtype=int)
    Z = np.zeros((codes.size, n_levels))
    Z[np.arange(codes.size), codes] = 1.0
    return Z


def _orth_complement_basis(X: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Orthonormal basis of col(X) projected onto the orthogonal complement of col(Q)."""
    R = X.copy()
    for _ in range(2):  # re-orthogonalise once ("twice is enough", Kahan/Parlett)
        if Q.shape[1]:
            R = R - Q @ (Q.T @ R)
    if R.shape[1] == 0:
        return np.zeros((X.shape[0], 0))
    U, s, _ = np.linalg.svd(R, full_matrices=False)
    scale = max(1.0, np.linalg.norm(X, 2))
    tol = max(X.shape) * _EPS * scale * 1e3
    return U[:, s > tol]


@dataclass
class SequentialDecomposition:
    """Orthogonal decomposition of R^n according to an ordered list of terms."""

    names: list[str]
    bases: list[np.ndarray]  # Q_k for each named term (intercept excluded)
    n: int
    model_rank: int

    @classmethod
    def build(cls, terms: list[tuple[str, np.ndarray]]) -> "SequentialDecomposition":
        n = terms[0][1].shape[0] if terms else 0
        Q = np.ones((n, 1)) / np.sqrt(n)  # intercept
        names, bases = [], []
        for name, X in terms:
            Qk = _orth_complement_basis(np.asarray(X, float), Q)
            names.append(name)
            bases.append(Qk)
            Q = np.hstack([Q, Qk])
        return cls(names=names, bases=bases, n=n, model_rank=Q.shape[1])

    @property
    def dfs(self) -> list[int]:
        return [b.shape[1] for b in self.bases]

    @property
    def residual_df(self) -> int:
        return self.n - self.model_rank

    def ss(self, y: np.ndarray) -> np.ndarray:
        return np.array([float(np.sum((Q.T @ y) ** 2)) for Q in self.bases])

    def sp(self, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        return np.array([float((Q.T @ y) @ (Q.T @ z)) for Q in self.bases])

    def total_ss(self, y: np.ndarray) -> float:
        return float(np.sum((y - y.mean()) ** 2))

    def residual_ss(self, y: np.ndarray) -> float:
        # computed directly from residuals, not by subtraction, to avoid cancellation
        Q = np.hstack([np.ones((self.n, 1)) / np.sqrt(self.n)] + self.bases)
        r = y - Q @ (Q.T @ y)
        return float(r @ r)

    def ems_coefficient(self, term: str, Z: np.ndarray) -> float:
        Q = self.bases[self.names.index(term)]
        df = Q.shape[1]
        return float(np.sum((Q.T @ Z) ** 2) / df) if df else float("nan")


@dataclass
class LeastSquaresFit:
    """Over-parameterised least-squares fit with estimable-function inference."""

    X: np.ndarray
    y: np.ndarray
    beta: np.ndarray
    XtX_pinv: np.ndarray
    X_pinv: np.ndarray
    sigma2: float
    df_resid: int

    @classmethod
    def fit(cls, X: np.ndarray, y: np.ndarray) -> "LeastSquaresFit":
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        U, s, Vt = np.linalg.svd(X, full_matrices=False)
        tol = max(X.shape) * _EPS * s.max() * 1e3
        keep = s > tol
        rank = int(keep.sum())
        s_inv = np.where(keep, 1.0 / np.where(keep, s, 1.0), 0.0)
        X_pinv = (Vt.T * s_inv) @ U.T
        XtX_pinv = (Vt.T * s_inv**2) @ Vt
        beta = X_pinv @ y
        resid = y - X @ beta
        df = X.shape[0] - rank
        sigma2 = float(resid @ resid / df) if df > 0 else float("nan")
        return cls(X, y, beta, XtX_pinv, X_pinv, sigma2, df)

    def estimable(self, L: np.ndarray, tol: float = 1e-8) -> np.ndarray:
        """Row-wise estimability of L (one boolean per row), checked in a single batch.

        L b is estimable iff L = L X^+ X. Computing X^+ X once per row made large
        augmented trials O(v p^3) (audit defect D12); here it is formed once.
        """
        L = np.atleast_2d(L)
        if not hasattr(self, "_H"):
            self._H = self.X_pinv @ self.X
        dev = np.max(np.abs(L - L @ self._H), axis=1)
        scale = np.maximum(1.0, np.max(np.abs(L), axis=1))
        return dev <= tol * scale

    def is_estimable(self, L: np.ndarray, tol: float = 1e-8) -> bool:
        return bool(np.all(self.estimable(L, tol)))

    def estimate(self, L: np.ndarray) -> np.ndarray:
        return np.atleast_2d(L) @ self.beta

    def variance(self, L: np.ndarray, sigma2: float | None = None) -> np.ndarray:
        s2 = self.sigma2 if sigma2 is None else sigma2
        L = np.atleast_2d(L)
        return s2 * (L @ self.XtX_pinv @ L.T)
