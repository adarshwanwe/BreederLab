r"""REML for genotypes in replications and incomplete blocks, by absorption.

`reml.fit_reml` works with the n x n matrix V, so its cost grows as n^3 per likelihood
evaluation: 900 plots take minutes. Here genotypes are absorbed first, which leaves
matrices of the size of the number of incomplete blocks b (about n / block size). The
likelihood, the optimiser and its starting points are the same, so the estimates agree
with the dense algorithm to the optimiser's precision (tested on random layouts).

Notation: H = V / s2_e;  r_i plots of genotype i;  N genotype x block counts;
W = diag(1/r) N;  B = M_G Z_b = U diag(s) V' the block columns swept for genotypes
(EntryBlockModel);  C = B'B;  T the b x R matrix mapping blocks to replications.

Genotypes FIXED (blocks random; replications fixed or random)
    Error contrasts lie in the complement of the genotypes. With z = U'y and D = 1 + g_b s^2,
        H restricted to that space = I + U [diag(D) - I + g_r F F'] U',   F = diag(s) V'T.
    The part outside U contributes the intra-block error SS. Replications fixed is the limit
    in which the space is also orthogonal to F. One evaluation costs O(b R^2).
    Means: with t the block totals (replication + block effects), m_i = ybar_i - w_i' t-hat, and
        Var(m) = s2_e [diag(1/r) + A A'],  A a b-column factor.

Genotypes RANDOM (replications fixed, blocks random)
    (I + g_g Z_g Z_g')^-1 is diagonal after absorption, so with e_i = 1 / (1 + g_g r_i)
        K = Z_b' (I + g_g Z_g Z_g')^-1 Z_b = C + N' diag(e / r) N
    and everything else follows from the b x b matrix I + g_b K.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import linalg

from breederlab.core.exceptions import EstimationError
from breederlab.statistical_analysis.absorption import EntryBlockModel, mean_difference_variance
from breederlab.statistical_analysis.reml import _LOG_G_MIN, full_rank_columns, optimise

MAX_BLOCKS = 2500


@dataclass
class BlockREML:
    sigma2: dict
    loglik: float
    converged: bool
    boundary: list
    mean: np.ndarray = field(repr=False, default=None)  # genotype means (genotypes fixed)
    estimable: np.ndarray = field(repr=False, default=None)
    d: np.ndarray = field(repr=False, default=None)  # Var(means) = diag(d) + A A'
    A: np.ndarray = field(repr=False, default=None)
    wald: tuple | None = None  # (F, q) for equality of all genotype means
    blup: np.ndarray = field(repr=False, default=None)
    vbar_blup: float = float("nan")

    @property
    def vbar(self) -> float:
        return mean_difference_variance(self.d[self.estimable], self.A[self.estimable])


def _g(lg):
    return 0.0 if lg <= _LOG_G_MIN + 1e-9 else float(np.exp(lg))


def _finish(names, f):
    best, logg = optimise(f, len(names))
    nll, s2e = f(logg, True)
    if not np.isfinite(nll):
        raise EstimationError("REML: likelihood could not be evaluated (singular model).")
    boundary = [nm for nm, lg in zip(names, logg) if lg <= _LOG_G_MIN + 1e-6]
    ratio = {nm: 0.0 if nm in boundary else float(np.exp(lg)) for nm, lg in zip(names, logg)}
    sigma2 = {nm: g * float(s2e) for nm, g in ratio.items()} | {"residual": float(s2e)}
    return ratio, sigma2, -float(nll), bool(best.success), boundary


class IncompleteBlockREML:
    """`rep_of_block[j]` is the replication of block j."""

    def __init__(self, model: EntryBlockModel, rep_of_block: np.ndarray, n_rep: int):
        if model.b > MAX_BLOCKS:
            raise EstimationError(f"REML: {model.b} incomplete blocks exceed the limit of {MAX_BLOCKS}.")
        self.m, self.R = model, n_rep
        self.T = np.zeros((model.b, n_rep))
        self.T[np.arange(model.b), rep_of_block] = 1.0
        self.F = model.s[:, None] * (model.V.T @ self.T)
        comp = model.components()  # null space of B: block vectors constant on connected groups
        Z = np.zeros((model.b, comp.max() + 1))
        Z[np.arange(model.b), comp] = 1.0
        self.null = Z / np.sqrt(Z.sum(axis=0))
        self.C = (model.V * model.s ** 2) @ model.V.T

    def _parts(self, y):
        y = y - y.mean()
        res = self.m.residuals(y)
        return self.m.entry_means(y), self.m.block_component(y), float(res @ res)

    # ------------------------------------------------------------ genotypes fixed
    def genotypes_fixed(self, y: np.ndarray, reps_random: bool) -> BlockREML:
        m, s2_ = self.m, self.m.s ** 2
        ybar, z, sse = self._parts(y)
        shift = y.mean()
        F, const = self.F, float(np.log(m.r).sum())
        if reps_random:
            p, names = m.v, ["replication", "block"]
        else:
            Fr = F[:, full_rank_columns(F)] if F.size and np.abs(F).max() > 1e-10 else F[:, :0]
            p, names = m.v + Fr.shape[1], ["block"]
            const += np.linalg.slogdet(Fr.T @ Fr)[1] if Fr.shape[1] else 0.0
            Q = linalg.qr(Fr, mode="economic")[0] if Fr.shape[1] else Fr
        df = m.n - p

        def f(lg, full=False):
            gb = _g(lg[-1])
            D = 1.0 + gb * s2_
            zD = z / D
            ld = float(np.log(D).sum())
            if reps_random:
                gr = _g(lg[0])
                S = np.eye(self.R) + gr * (F.T @ (F / D[:, None]))
                h = F.T @ zD
                w = gr
            else:
                S = Q.T @ (Q / D[:, None])
                h = Q.T @ zD
                w = 1.0
            q = sse + float(z @ zD)
            if S.size:
                try:
                    c = linalg.cho_factor(S, lower=True, check_finite=False)
                except linalg.LinAlgError:
                    return (np.inf, None) if full else np.inf
                q -= w * float(h @ linalg.cho_solve(c, h, check_finite=False))
                ld += 2 * float(np.log(np.diag(c[0])).sum())
            if q <= 0:
                return (np.inf, None) if full else np.inf
            nll = 0.5 * (df * np.log(q / df) + ld + const)
            return (nll, q / df) if full else nll

        ratio, sigma2, ll, ok, boundary = _finish(names, f)
        s2e, gb = sigma2["residual"], ratio["block"]
        Bty = m.V @ (m.s * z)
        if reps_random:
            # Gamma = g_b I + g_r T T' (block totals); its symmetric square root is explicit
            br = self.T.sum(axis=0)
            root = np.sqrt(gb) * np.eye(m.b)
            root += (self.T * ((np.sqrt(gb + ratio["replication"] * br) - np.sqrt(gb)) / br)) @ self.T.T
            L = linalg.cholesky(np.eye(m.b) + root @ self.C @ root, lower=True)
            A = linalg.solve_triangular(L, root @ m.W.T, lower=True).T
            est = ybar - A @ linalg.solve_triangular(L, root @ Bty, lower=True)
            ok_est = np.ones(m.v, bool)
        else:
            e = 1.0 / (1.0 + gb * s2_)
            inv = lambda X: X - m.V @ ((1 - e).reshape((-1,) + (1,) * (X.ndim - 1)) * (m.V.T @ X))  # noqa: E731
            J = self.F.T @ (self.F * e[:, None])  # information on replications
            lam, P = np.linalg.eigh(J)
            keep = lam > 1e-10 * max(1.0, lam.max())
            Jroot = P[:, keep] / np.sqrt(lam[keep])
            h = m.W @ inv(self.T) - 1.0 / self.R
            rho = Jroot @ (Jroot.T @ (self.T.T @ inv(Bty)))
            beta = gb * inv(Bty - self.C @ (self.T @ rho))
            est = ybar - m.W @ (self.T @ rho + beta) + rho.mean()
            A = np.hstack([np.sqrt(gb) * (m.W @ m.V) * np.sqrt(e), np.sqrt(gb) * (m.W @ self.null), h @ Jroot])
            a = m.W @ self.T - 1.0 / self.R  # estimable iff a is orthogonal to the null space of J
            ok_est = np.abs(a @ P[:, ~keep] @ P[:, ~keep].T).max(axis=1) <= 1e-8
        wald = None
        if reps_random:
            r = m.r
            G = np.eye(A.shape[1]) + A.T @ (A * r[:, None])
            mu = est - est.mean()
            X = np.column_stack([mu, np.ones(m.v)])
            RX = X * r[:, None]
            K = X.T @ RX - (A.T @ RX).T @ linalg.solve(G, A.T @ RX, assume_a="pos")
            wald = (float((K[0, 0] - K[0, 1] ** 2 / K[1, 1]) / s2e / (m.v - 1)), m.v - 1)
        return BlockREML(sigma2, ll, ok, boundary, mean=est + shift, estimable=ok_est, d=s2e / m.r,
                         A=np.sqrt(s2e) * A, wald=wald)

    # ------------------------------------------------------------ genotypes random
    def genotypes_random(self, y: np.ndarray) -> BlockREML:
        m, T = self.m, self.T
        ybar, z, sse = self._parts(y)
        within = sse + float(z @ z)
        Bty = m.V @ (m.s * z)
        reps = np.unique(m.r)
        NN = [(r, (m.N[m.r == r]).T @ m.N[m.r == r]) for r in reps]
        df = m.n - self.R

        def parts(gb, gg):
            e = 1.0 / (1.0 + gg * m.r)
            K = self.C.copy()
            for r, M in NN:
                K += M / (r * (1.0 + gg * r))
            c = linalg.cho_factor(np.eye(m.b) + gb * K, lower=True, check_finite=False, overwrite_a=True)
            KT, k = K @ T, Bty + m.N.T @ (e * ybar)
            yAy = within + float(np.sum(m.r * ybar ** 2 * e))
            SK, Sk = linalg.cho_solve(c, KT, check_finite=False), linalg.cho_solve(c, k, check_finite=False)
            XHX = T.T @ KT - gb * (KT.T @ SK)
            XHy = T.T @ k - gb * (KT.T @ Sk)
            yHy = yAy - gb * float(k @ Sk)
            return e, K, c, k, XHX, XHy, yHy

        def f(lg, full=False):
            gb, gg = _g(lg[0]), _g(lg[1])
            bad = (np.inf, None) if full else np.inf
            try:
                _, _, c, _, XHX, XHy, yHy = parts(gb, gg)
                cx = linalg.cho_factor(XHX, lower=True, check_finite=False)
            except linalg.LinAlgError:
                return bad
            q = yHy - float(XHy @ linalg.cho_solve(cx, XHy, check_finite=False))
            if q <= 0:
                return bad
            nll = 0.5 * (df * np.log(q / df) + float(np.log1p(gg * m.r).sum())
                         + 2 * float(np.log(np.diag(c[0])).sum()) + 2 * float(np.log(np.diag(cx[0])).sum()))
            return (nll, q / df) if full else nll

        ratio, sigma2, ll, ok, boundary = _finish(["block", "genotype"], f)
        gb, gg = ratio["block"], ratio["genotype"]
        e, K, c, k, XHX, XHy, _ = parts(gb, gg)
        rho = np.linalg.solve(XHX, XHy)
        # u = g_g Z_g' H^-1 (y - X rho);  Z_g' H^-1 x = e * [r xbar - g_b N (I + g_b K)^-1 Z_b' A^-1 x]
        beta = gb * linalg.cho_solve(c, k - K @ (T @ rho))
        u = gg * e * m.r * (ybar - m.W @ (T @ rho + beta))
        # prediction error variance = s2_e [g_g diag(e) + Q Q'],  Q from blocks and replications
        E = (gg * e)[:, None] * m.N
        L = c[0]
        Q1 = np.sqrt(gb) * linalg.solve_triangular(L, E.T, lower=True).T
        KT = K @ T
        X1 = E @ T - gb * (E @ linalg.cho_solve(c, KT))
        Q2 = linalg.solve_triangular(linalg.cholesky(XHX, lower=True), X1.T, lower=True).T
        s2e = sigma2["residual"]
        vbar = mean_difference_variance(s2e * gg * e, np.sqrt(s2e) * np.hstack([Q1, Q2]))
        return BlockREML(sigma2, ll, ok, boundary, blup=u, vbar_blup=vbar)
