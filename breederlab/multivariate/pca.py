r"""Principal component analysis of genotype means (Pearson 1901; Hotelling 1933).

Data: one row per genotype (adjusted means), one column per trait; genotypes with a
missing mean are excluded (listwise). With scale=True (default) traits are standardised,
i.e. PCA of the correlation matrix, needed when traits have different units.

    X = U S V'  (centred, optionally scaled)
    eigenvalue_j = s_j^2 / (n - 1)     variance explained by PC_j
    loadings     = V (eigenvectors);   scores = X V
    biplot (Gabriel 1971, form biplot alpha = 1): points = scores, arrows = loadings

Sign convention: each eigenvector is oriented so that its largest-|loading| element is
positive, which makes results reproducible. Signs are arbitrary in PCA.
Kaiser (1960) criterion: retain components with eigenvalue > 1 (correlation PCA only).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from breederlab.core.flags import Flag, Severity


@dataclass(frozen=True)
class PCAResult:
    traits: list
    genotypes: list
    scaled: bool
    eigenvalues: np.ndarray
    proportion: np.ndarray
    cumulative: np.ndarray
    loadings: pd.DataFrame  # traits x PCs
    scores: pd.DataFrame  # genotypes x PCs
    flags: tuple

    def summary(self) -> pd.DataFrame:
        pcs = [f"PC{i + 1}" for i in range(len(self.eigenvalues))]
        return pd.DataFrame({"Component": pcs, "Eigenvalue": self.eigenvalues,
                             "Variance (%)": 100 * self.proportion, "Cumulative (%)": 100 * self.cumulative})


def pca(means: pd.DataFrame, scale: bool = True) -> PCAResult:
    flags = []
    M = means.dropna()
    if len(M) < len(means):
        flags.append(Flag("PCA_ROWS_DROPPED", Severity.INFO,
                          f"{len(means) - len(M)} genotype(s) with a missing mean excluded from PCA."))
    X = M.to_numpy(float)
    n, t = X.shape
    if n < 3 or t < 2:
        raise ValueError("PCA needs at least 3 genotypes and 2 traits.")
    X = X - X.mean(axis=0)
    if scale:
        sd = X.std(axis=0, ddof=1)
        const = sd <= 0
        if const.any():
            raise ValueError("Trait(s) with zero variance across genotypes: " +
                             ", ".join(np.array(M.columns)[const]))
        X = X / sd
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    ev = s ** 2 / (n - 1)
    V = Vt.T
    for j in range(V.shape[1]):
        if V[np.argmax(np.abs(V[:, j])), j] < 0:
            V[:, j] *= -1
    pcs = [f"PC{i + 1}" for i in range(len(ev))]
    total = ev.sum()
    if n <= t:
        flags.append(Flag("PCA_FEW_GENOTYPES", Severity.WARNING,
                          f"Only {n} genotypes for {t} traits: at most {n - 1} components carry information."))
    return PCAResult(list(M.columns), list(M.index), scale, ev, ev / total, np.cumsum(ev) / total,
                     pd.DataFrame(V, index=M.columns, columns=pcs), pd.DataFrame(X @ V, index=M.index, columns=pcs),
                     tuple(flags))
