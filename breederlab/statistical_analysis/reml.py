r"""Restricted maximum likelihood (REML) for linear mixed models with a few
independent random factors. Dense reference implementation (cost n^3). The alpha
lattice analysis uses the fast equivalent in reml_blocks.py, which is tested against this one.

Model
-----
    y = X b + sum_k Z_k u_k + e,   u_k ~ N(0, s2_k I),  e ~ N(0, s2_e I)
    V = s2_e H(g),   H(g) = I + sum_k g_k Z_k Z_k',   g_k = s2_k / s2_e

Profiled REML log-likelihood (s2_e concentrated out; Harville 1977;
Searle, Casella & McCulloch 1992, ch. 6):

    l(g) = -1/2 [ (n - p) log(q / (n - p)) + log|H| + log|X'H^-1 X| ],
    q = (y - X b)' H^-1 (y - X b),  b = (X'H^-1 X)^-1 X'H^-1 y,
    s2_e = q / (n - p),

where X is reduced to full column rank p for the likelihood. The ratios g_k are
found by bounded quasi-Newton optimisation over log g_k from several starting
points, and each component is also tested at its boundary (g_k = 0).

Estimates
---------
* BLUEs of estimable functions L b use the generalised inverse of X'V^-1 X on the
  over-parameterised X; they and their variances do not depend on the g-inverse.
* BLUPs of a random factor: u = G Z' P y, with prediction error variance
  PEV = G - G Z' P Z G and P = V^-1 - V^-1 X (X'V^-1 X)^- X'V^-1 (Henderson 1975).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import linalg, optimize

from breederlab.core.exceptions import EstimationError

MAX_DENSE_N = 4000
_LOG_G_MIN, _LOG_G_MAX = -25.0, 12.0


def full_rank_columns(X: np.ndarray, tol: float | None = None) -> np.ndarray:
    """Indices of a maximal set of linearly independent columns (pivoted QR)."""
    _, R, piv = linalg.qr(X, mode="economic", pivoting=True)
    d = np.abs(np.diag(R))
    if tol is None:
        tol = max(X.shape) * np.finfo(float).eps * (d[0] if d.size else 1.0) * 1e3
    rank = int((d > tol).sum())
    return np.sort(piv[:rank])


@dataclass
class REMLFit:
    names: list[str]
    sigma2: dict  # component -> variance; includes "residual"
    loglik: float
    converged: bool
    boundary: list[str]
    X: np.ndarray  # over-parameterised fixed design
    y: np.ndarray
    Zs: dict
    V: np.ndarray = field(repr=False, default=None)
    Vinv: np.ndarray = field(repr=False, default=None)
    XtViX_pinv: np.ndarray = field(repr=False, default=None)
    beta: np.ndarray = field(repr=False, default=None)
    n_fixed_rank: int = 0

    # --- fixed effects
    def estimate(self, L: np.ndarray) -> np.ndarray:
        return np.atleast_2d(L) @ self.beta

    def variance(self, L: np.ndarray) -> np.ndarray:
        L = np.atleast_2d(L)
        return L @ self.XtViX_pinv @ L.T

    def estimable(self, L: np.ndarray, tol: float = 1e-8) -> np.ndarray:
        L = np.atleast_2d(L)
        H = np.linalg.pinv(self.X) @ self.X
        return np.max(np.abs(L - L @ H), axis=1) <= tol * np.maximum(1.0, np.max(np.abs(L), axis=1))

    # --- random effects
    def _P(self) -> np.ndarray:
        VX = self.Vinv @ self.X
        return self.Vinv - VX @ self.XtViX_pinv @ VX.T

    def blup(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """BLUPs and their prediction-error covariance matrix for random factor `name`."""
        Z = self.Zs[name]
        s2 = self.sigma2[name]
        P = self._P()
        u = s2 * (Z.T @ (P @ self.y))
        ZPZ = Z.T @ P @ Z
        pev = s2 * np.eye(Z.shape[1]) - s2 * s2 * ZPZ
        return u, pev


def _profile(y, X, ZZ, logg):
    n, p = X.shape
    H = np.eye(n)
    for M, lg in zip(ZZ, logg):
        if lg > _LOG_G_MIN + 1e-9:
            H = H + np.exp(lg) * M
    try:
        c = linalg.cho_factor(H, lower=True, check_finite=False)
    except linalg.LinAlgError:
        return np.inf, None
    HiX = linalg.cho_solve(c, X, check_finite=False)
    Hiy = linalg.cho_solve(c, y, check_finite=False)
    A = X.T @ HiX
    try:
        cA = linalg.cho_factor(A, lower=True, check_finite=False)
    except linalg.LinAlgError:
        return np.inf, None
    b = linalg.cho_solve(cA, X.T @ Hiy, check_finite=False)
    r = y - X @ b
    q = float(r @ linalg.cho_solve(c, r, check_finite=False))
    if q <= 0:
        return np.inf, None
    logdetH = 2 * np.sum(np.log(np.diag(c[0])))
    logdetA = 2 * np.sum(np.log(np.diag(cA[0])))
    nll = 0.5 * ((n - p) * np.log(q / (n - p)) + logdetH + logdetA)
    return nll, q / (n - p)


def optimise(f, k: int):
    """Minimise the negative REML log-likelihood over log variance ratios (k components), with
    each component also tried at zero. Returns (scipy result, log ratios).

    Three starting points are used. The tolerance is at rounding level, so the line search often
    stops with an "abnormal" message at the optimum itself; the fit counts as converged if scipy
    says so or if two starting points reach the same likelihood.
    """
    bounds = [(_LOG_G_MIN, _LOG_G_MAX)] * k
    opts = {"ftol": 1e-15, "gtol": 1e-10, "maxiter": 500}
    runs = []
    for start in (0.0, -2.0, 2.0):
        runs.append(optimize.minimize(f, np.full(k, start), method="L-BFGS-B", bounds=bounds, options=opts))
    best = min(runs, key=lambda r: r.fun)
    ok = bool(best.success) or sum(r.fun <= best.fun + 1e-6 for r in runs) >= 2
    logg = best.x.copy()
    # boundary candidates: each component exactly zero (re-optimising the others)
    for i in range(k):
        if k == 1:
            val = f(np.array([_LOG_G_MIN]))
            if val <= best.fun + 1e-10:
                logg = np.array([_LOG_G_MIN])
                best, ok = optimize.OptimizeResult(x=logg, fun=val), True
            continue
        others = [j for j in range(k) if j != i]

        def fi(z, i=i, others=others):
            lg = np.empty(k)
            lg[i] = _LOG_G_MIN
            lg[others] = z
            return f(lg)

        r2 = optimize.minimize(fi, logg[others], method="L-BFGS-B", bounds=[bounds[j] for j in others], options=opts)
        if r2.fun < best.fun - 1e-10:
            ok = ok or bool(r2.success)
            logg = np.empty(k)
            logg[i] = _LOG_G_MIN
            logg[others] = r2.x
            best = optimize.OptimizeResult(x=logg, fun=r2.fun)
    best["success"] = ok
    return best, logg


def fit_reml(y: np.ndarray, X: np.ndarray, Zs: dict) -> REMLFit:
    y = np.asarray(y, float)
    n = len(y)
    if n > MAX_DENSE_N:
        raise EstimationError(f"REML: {n} plots exceeds the dense-algorithm limit of {MAX_DENSE_N}.")
    cols = full_rank_columns(X)
    Xr = X[:, cols]
    names = list(Zs)
    ZZ = [Zs[k] @ Zs[k].T for k in names]
    best, logg = optimise(lambda lg: _profile(y, Xr, ZZ, lg)[0], len(names))
    nll, s2e = _profile(y, Xr, ZZ, logg)
    if not np.isfinite(nll):
        raise EstimationError("REML: likelihood could not be evaluated (singular model).")
    boundary = [nm for nm, lg in zip(names, logg) if lg <= _LOG_G_MIN + 1e-6]
    sigma2 = {nm: (0.0 if nm in boundary else float(np.exp(lg) * s2e)) for nm, lg in zip(names, logg)}
    sigma2["residual"] = float(s2e)
    V = s2e * np.eye(n)
    for nm in names:
        V = V + sigma2[nm] * (Zs[nm] @ Zs[nm].T)
    Vinv = linalg.cho_solve(linalg.cho_factor(V, lower=True), np.eye(n))
    XtViX = X.T @ Vinv @ X
    XtViX_pinv = np.linalg.pinv(XtViX, rcond=1e-12, hermitian=True)
    beta = XtViX_pinv @ (X.T @ (Vinv @ y))
    return REMLFit(names=names, sigma2=sigma2, loglik=-float(nll), converged=bool(best.success),
                   boundary=boundary, X=X, y=y, Zs=Zs, V=V, Vinv=Vinv, XtViX_pinv=XtViX_pinv,
                   beta=beta, n_fixed_rank=Xr.shape[1])


def mean_pairwise_diff_variance(C: np.ndarray) -> float:
    """Mean of Var(a_i - a_j) over all pairs i<j, from a covariance matrix C."""
    d = np.diag(C)
    m = C.shape[0]
    if m < 2:
        return float("nan")
    total = (m - 1) * d.sum() - (C.sum() - d.sum())  # sum_{i<j} (d_i + d_j - 2 C_ij)
    return float(total / (m * (m - 1) / 2))
