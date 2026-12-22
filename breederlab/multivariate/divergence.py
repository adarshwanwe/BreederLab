r"""Genetic divergence: Mahalanobis D² and clustering.

Mahalanobis D² (Mahalanobis 1936; Rao 1952)
    D²_ij = (x_i - x_j)' W^-1 (x_i - x_j)
    x = vector of adjusted genotype means; W = error variance-covariance matrix of plot
    observations (M_E from the analysis of covariance). It requires error df >= number
    of traits. Rao's transformation: with W = L L' (Cholesky), y = L^-1 x gives
    uncorrelated variables, and D² is the squared Euclidean distance between y's.

Tocher's method (Rao 1952; Singh & Chaudhary 1985)
    theta = max_i min_{j != i} D²_ij (the largest of the nearest-neighbour distances).
    Starting from the closest unassigned pair, the unassigned genotype with the smallest
    average D² to the current members is the candidate. It is added if the average
    intra-cluster D² (over all pairs of members, candidate included) stays <= theta.
    Then the next cluster starts from the closest remaining pair. Genotypes that cannot
    join form solitary clusters.

Ward's minimum-variance hierarchical clustering (Ward 1963)
    on Euclidean distances of standardised adjusted means (default) or on D (sqrt D²).
    Equivalent to R's hclust(method = "ward.D2"). Cut at k clusters.

Cluster summaries
    intra-cluster D²  = mean D² over pairs within a cluster (0 for solitary clusters)
    inter-cluster D²  = mean D² over pairs with one member in each cluster
    cluster means     = mean of genotype means in each cluster
    trait contribution (Singh 1981): for every pair of genotypes, the trait with the
    largest |difference| in Rao-transformed (uncorrelated, unit-error-variance) values
    is ranked first. Contribution % = 100 x (times ranked first) / (number of pairs).
    The transformed variables are the Cholesky ordering of W, so the attribution
    depends on trait order. This is stated in the output, as in the original method.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from breederlab.core.flags import Flag, Severity


@dataclass(frozen=True)
class ClusterResult:
    method: str
    membership: pd.Series  # genotype -> cluster number (1..)
    intra_inter: pd.DataFrame  # D² (or squared Euclidean) matrix of cluster averages; diagonal = intra
    cluster_means: pd.DataFrame
    sizes: pd.Series
    distance: str
    linkage_matrix: np.ndarray | None = None


def mahalanobis_d2(means: pd.DataFrame, W: np.ndarray) -> pd.DataFrame:
    X = means.to_numpy(float)
    L = np.linalg.cholesky(W)
    Y = np.linalg.solve(L, X.T).T  # Rao's uncorrelated variables
    G = Y @ Y.T
    d = np.diag(G)
    D2 = np.clip(d[:, None] + d[None, :] - 2 * G, 0, None)
    np.fill_diagonal(D2, 0.0)
    return pd.DataFrame(D2, index=means.index, columns=means.index)


def rao_transform(means: pd.DataFrame, W: np.ndarray) -> pd.DataFrame:
    L = np.linalg.cholesky(W)
    return pd.DataFrame(np.linalg.solve(L, means.to_numpy(float).T).T, index=means.index, columns=means.columns)


def tocher(D2: pd.DataFrame) -> pd.Series:
    D = D2.to_numpy(float)
    n = len(D)
    names = list(D2.index)
    off = D + np.diag(np.full(n, np.inf))
    theta = float(np.max(np.min(off, axis=1)))
    unassigned = set(range(n))
    labels = np.zeros(n, dtype=int)
    c = 0
    while unassigned:
        c += 1
        pool = sorted(unassigned)
        if len(pool) == 1:
            labels[pool[0]] = c
            break
        sub = off[np.ix_(pool, pool)]
        i, j = np.unravel_index(np.argmin(sub), sub.shape)
        a, b = pool[i], pool[j]
        if D[a, b] > theta:  # nearest remaining pair too far apart: all remaining are solitary
            for g in pool:
                labels[g] = c
                c += 1
            c -= 1
            break
        members = [a, b]
        unassigned -= {a, b}
        to_members = D[:, a] + D[:, b]  # running sum of D² from every genotype to the members
        within = float(D[a, b])  # running sum of D² over pairs of members
        while unassigned:
            cand = np.array(sorted(unassigned))
            best = int(cand[np.argmin(to_members[cand] / len(members))])
            m = len(members) + 1
            intra = (within + float(to_members[best])) / (m * (m - 1) / 2)
            if intra <= theta:
                within += float(to_members[best])
                to_members = to_members + D[:, best]
                members.append(best)
                unassigned.discard(best)
            else:
                break
        labels[members] = c
    s = pd.Series(labels, index=names, name="cluster")
    s.attrs["theta"] = theta
    return s


def ward(X: pd.DataFrame, k: int, standardise: bool = True) -> tuple[pd.Series, np.ndarray]:
    Z = X.to_numpy(float)
    if standardise:
        Z = (Z - Z.mean(axis=0)) / Z.std(axis=0, ddof=1)
    link = linkage(Z, method="ward", metric="euclidean")
    lab = fcluster(link, t=k, criterion="maxclust")
    return pd.Series(relabel_by_size(lab), index=X.index, name="cluster"), link


def ward_on_d2(D2: pd.DataFrame, k: int) -> tuple[pd.Series, np.ndarray]:
    link = linkage(squareform(np.sqrt(D2.to_numpy(float)), checks=False), method="ward")
    lab = fcluster(link, t=k, criterion="maxclust")
    return pd.Series(relabel_by_size(lab), index=D2.index, name="cluster"), link


def relabel_by_size(lab: np.ndarray) -> np.ndarray:
    """Clusters numbered 1..k by decreasing size (ties: first appearance), for stable reports."""
    lab = np.asarray(lab)
    uniq, first = np.unique(lab, return_index=True)
    sizes = np.array([(lab == u).sum() for u in uniq])
    order = sorted(range(len(uniq)), key=lambda i: (-sizes[i], first[i]))
    mapping = {uniq[i]: r + 1 for r, i in enumerate(order)}
    return np.array([mapping[v] for v in lab])


def summarise(method: str, membership: pd.Series, D: pd.DataFrame, means: pd.DataFrame, distance: str,
              link=None) -> ClusterResult:
    cl = sorted(membership.unique())
    A = np.zeros((len(cl), len(cl)))
    Dm = D.loc[membership.index, membership.index].to_numpy(float)
    lab = membership.to_numpy()
    for a, ca in enumerate(cl):
        ia = np.flatnonzero(lab == ca)
        for b, cb in enumerate(cl):
            ib = np.flatnonzero(lab == cb)
            if a == b:
                A[a, a] = Dm[np.ix_(ia, ia)][np.triu_indices(len(ia), 1)].mean() if len(ia) > 1 else 0.0
            else:
                A[a, b] = Dm[np.ix_(ia, ib)].mean()
    names = [f"Cluster {c}" for c in cl]
    cm = means.loc[membership.index].groupby(membership.to_numpy()).mean()
    cm.index = names
    return ClusterResult(method, membership, pd.DataFrame(A, index=names, columns=names), cm,
                         membership.value_counts().sort_index().rename(lambda c: f"Cluster {c}"),
                         distance, link)


def trait_contribution(means: pd.DataFrame, W: np.ndarray) -> pd.DataFrame:
    Y = rao_transform(means, W).to_numpy(float)
    n, t = Y.shape
    iu = np.triu_indices(n, 1)
    diff = np.abs(Y[iu[0]] - Y[iu[1]])
    first = np.bincount(np.argmax(diff, axis=1), minlength=t)
    return pd.DataFrame({"Trait": list(means.columns), "Times ranked first": first,
                         "Contribution (%)": 100 * first / len(iu[0])})


def check_error_matrix(W: np.ndarray, df_e: int, n_traits: int) -> list[Flag]:
    if df_e < n_traits:
        return [Flag("D2_NOT_POSSIBLE", Severity.BLOCKING,
                     f"Error df {df_e} < {n_traits} traits: the error dispersion matrix is singular and "
                     "Mahalanobis D² cannot be computed. Use Euclidean distance on standardised means.")]
    if np.linalg.eigvalsh(W).min() <= 1e-12 * np.trace(W):
        return [Flag("D2_NOT_POSSIBLE", Severity.BLOCKING,
                     "The error dispersion matrix is singular (collinear traits); D² cannot be computed.")]
    return []
