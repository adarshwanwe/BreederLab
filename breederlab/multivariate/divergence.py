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

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial import cKDTree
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


def tocher_points(Y: pd.DataFrame) -> pd.Series:
    """`tocher` from Rao's uncorrelated variables Y instead of the n x n matrix of D² values
    (D² = squared Euclidean distance between rows of Y). Same rule and same clusters, with
    memory proportional to n, so thousands of genotypes can be grouped."""
    X = Y.to_numpy(float)
    X = X - X.mean(axis=0)
    n = len(X)
    sq = np.sum(X ** 2, axis=1)

    def nearest(idx):
        """Nearest other point within idx, as (distance², position in idx)."""
        dist, pos = cKDTree(X[idx]).query(X[idx], k=2)
        own = pos[:, 0] == np.arange(len(idx))  # duplicates may be returned in either order
        return dist[:, 1] ** 2, np.where(own, pos[:, 1], pos[:, 0])

    if n < 2:
        out = pd.Series(np.ones(n, int), index=Y.index, name="cluster")
        out.attrs["theta"] = 0.0
        return out
    nn2, nn = nearest(np.arange(n))
    theta = float(nn2.max())
    free = np.ones(n, bool)
    labels = np.zeros(n, dtype=int)
    c = 0
    while free.any():
        c += 1
        pool = np.flatnonzero(free)
        if len(pool) == 1:
            labels[pool[0]] = c
            break
        stale = pool[~free[nn[pool]]]  # their nearest neighbour has joined a cluster
        if len(stale):
            tree = cKDTree(X[pool])
            dist, pos = tree.query(X[stale], k=2)
            own = pool[pos[:, 0]] == stale
            nn[stale] = pool[np.where(own, pos[:, 1], pos[:, 0])]
            nn2[stale] = dist[:, 1] ** 2
        a = pool[np.argmin(nn2[pool])]
        b = nn[a]
        if nn2[a] > theta * (1 + 1e-12):  # nearest remaining pair too far apart: all remaining are solitary
            labels[pool] = np.arange(c, c + len(pool))
            break
        members = [a, b]
        free[[a, b]] = False
        total, ssq, within = X[a] + X[b], sq[a] + sq[b], float(nn2[a])
        while free.any():
            m = len(members)
            to_members = np.where(free, m * sq + ssq - 2 * (X @ total), np.inf)  # sum of D² to the members
            best = int(np.argmin(to_members))
            if (within + to_members[best]) / ((m + 1) * m / 2) > theta:
                break
            within += float(to_members[best])
            members.append(best)
            free[best] = False
            total, ssq = total + X[best], ssq + sq[best]
        labels[members] = c
    out = pd.Series(labels, index=Y.index, name="cluster")
    out.attrs["theta"] = theta
    return out


def ward_linkage(X: np.ndarray) -> np.ndarray:
    """Ward linkage of the rows of X in scipy's format, by the nearest-neighbour chain on cluster
    centroids (Murtagh 1983). Same tree as scipy's `linkage(X, "ward")`, which stores all n(n-1)/2
    distances (400 MB for 10,000 genotypes); this needs only the centroids."""
    n = len(X)
    cen = np.vstack([X])
    size = np.ones(n)
    active = np.ones(n, bool)
    chain: list[int] = []
    merges = np.empty((n - 1, 3))
    for step in range(n - 1):
        if not chain:
            chain.append(int(np.argmax(active)))
        while True:
            x = chain[-1]
            d = np.sum((cen - cen[x]) ** 2, axis=1) * (2 * size * size[x] / (size + size[x]))
            d[~active] = np.inf
            d[x] = np.inf
            y = int(np.argmin(d))
            if len(chain) > 1 and d[chain[-2]] <= d[y]:  # reciprocal nearest neighbours
                y = chain[-2]
                break
            chain.append(y)
        chain = chain[:-2]
        lo, hi = min(x, y), max(x, y)
        merges[step] = lo, hi, np.sqrt(d[y])
        cen[hi] = (size[x] * cen[x] + size[y] * cen[y]) / (size[x] + size[y])
        size[hi] = size[x] + size[y]
        active[lo] = False
    # sort merges by height and number the clusters as scipy does (union-find)
    merges = merges[np.argsort(merges[:, 2], kind="stable")]
    parent, count = np.arange(2 * n - 1), np.ones(2 * n - 1)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    Z = np.empty((n - 1, 4))
    for i, (p, q, h) in enumerate(merges):
        a, b = sorted((find(int(p)), find(int(q))))
        parent[a] = parent[b] = n + i
        count[n + i] = count[a] + count[b]
        Z[i] = a, b, h, count[n + i]
    return Z


WARD_PAIRWISE_MAX = 2000


def _ward_tree(Z: np.ndarray) -> np.ndarray:
    return linkage(Z, method="ward", metric="euclidean") if len(Z) <= WARD_PAIRWISE_MAX else ward_linkage(Z)


def ward(X: pd.DataFrame, k: int, standardise: bool = True) -> tuple[pd.Series, np.ndarray]:
    Z = X.to_numpy(float)
    if standardise:
        Z = (Z - Z.mean(axis=0)) / Z.std(axis=0, ddof=1)
    link = _ward_tree(Z)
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
    return _cluster_result(method, membership, A, means, distance, link)


MAX_CLUSTER_TABLE = 100  # clusters in the table of intra- and inter-cluster distances (largest first)


def summarise_points(method: str, membership: pd.Series, P: pd.DataFrame, means: pd.DataFrame, distance: str,
                     link=None) -> ClusterResult:
    """`summarise` for squared Euclidean distances between rows of P, without forming them:
    the mean over pairs from two clusters is v_a + v_b + |c_a - c_b|² with c the centroid and v the
    mean squared distance to it; within a cluster of m genotypes it is 2 m v / (m - 1)."""
    if membership.nunique() > MAX_CLUSTER_TABLE:  # e.g. Tocher leaving hundreds of solitary genotypes
        big = membership.value_counts(sort=True).index[:MAX_CLUSTER_TABLE]
        part = membership[membership.isin(big)]
        A = summarise_points(method, part, P, means, distance).intra_inter
        full = _cluster_result(method, membership, None, means, distance, link)
        return replace(full, intra_inter=A)
    X = P.loc[membership.index].to_numpy(float)
    cl, lab = np.unique(membership.to_numpy(), return_inverse=True)
    m = np.bincount(lab).astype(float)
    cen = np.column_stack([np.bincount(lab, x) for x in X.T]) / m[:, None]
    v = np.bincount(lab, np.sum((X - cen[lab]) ** 2, axis=1)) / m
    A = v[:, None] + v[None, :] + np.maximum(
        np.sum(cen ** 2, 1)[:, None] + np.sum(cen ** 2, 1)[None, :] - 2 * cen @ cen.T, 0)
    np.fill_diagonal(A, np.where(m > 1, 2 * m * v / np.maximum(m - 1, 1), 0.0))
    return _cluster_result(method, membership, A, means, distance, link)


def _cluster_result(method, membership, A, means, distance, link) -> ClusterResult:
    names = [f"Cluster {c}" for c in sorted(membership.unique())]
    cm = means.loc[membership.index].groupby(membership.to_numpy()).mean()
    cm.index = names
    return ClusterResult(method, membership, None if A is None else
                         pd.DataFrame(A, index=names, columns=names), cm,
                         membership.value_counts().sort_index().rename(lambda c: f"Cluster {c}"),
                         distance, link)


def trait_contribution(means: pd.DataFrame, W: np.ndarray) -> pd.DataFrame:
    Y = rao_transform(means, W).to_numpy(float)
    n, t = Y.shape
    first = np.zeros(t, int)
    for i in range(0, n - 1, 256):  # slices of pairs, so memory stays small
        rows = np.arange(i, min(i + 256, n - 1))
        top = np.argmax(np.abs(Y[rows][:, None, :] - Y[None, i + 1:, :]), axis=2)
        first += np.bincount(top[np.arange(i + 1, n)[None, :] > rows[:, None]], minlength=t)
    return pd.DataFrame({"Trait": list(means.columns), "Times ranked first": first,
                         "Contribution (%)": 100 * first / (n * (n - 1) / 2)})


def check_error_matrix(W: np.ndarray, df_e: int, n_traits: int) -> list[Flag]:
    if df_e < n_traits:
        return [Flag("D2_NOT_POSSIBLE", Severity.BLOCKING,
                     f"Error df {df_e} < {n_traits} traits: the error dispersion matrix is singular and "
                     "Mahalanobis D² cannot be computed. Use Euclidean distance on standardised means.")]
    if np.linalg.eigvalsh(W).min() <= 1e-12 * np.trace(W):
        return [Flag("D2_NOT_POSSIBLE", Severity.BLOCKING,
                     "The error dispersion matrix is singular (collinear traits); D² cannot be computed.")]
    return []
