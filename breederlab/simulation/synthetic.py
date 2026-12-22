"""Seeded synthetic data generators with known true parameters.

Used for testing only: every dataset is fully reproducible from its seed,
and the true parameter values are returned alongside the data so tests can
check that estimators recover them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def simulate_crd(
    n_genotypes: int = 10,
    n_reps: int | list[int] = 4,
    mu: float = 50.0,
    sigma2_g: float = 16.0,
    sigma2_e: float = 4.0,
    seed: int = 1,
    trait: str = "yield",
) -> tuple[pd.DataFrame, dict]:
    """y_ij = mu + g_i + e_ij with g ~ N(0, s2g), e ~ N(0, s2e), units in random order.

    `n_reps` is one number, or a list with the number of units of each genotype.
    """
    rng = np.random.default_rng(seed)
    reps = [n_reps] * n_genotypes if isinstance(n_reps, int) else list(n_reps)
    if len(reps) != n_genotypes:
        raise ValueError("n_reps must have one value per genotype")
    g = rng.normal(0, np.sqrt(sigma2_g), n_genotypes)
    units = [(i, j) for i in range(n_genotypes) for j in range(reps[i])]
    rows = []
    for u in rng.permutation(len(units)):  # completely randomised order
        i, j = units[u]
        rows.append({"genotype": f"G{i + 1:03d}", "replication": f"R{j + 1}",
                     trait: mu + g[i] + rng.normal(0, np.sqrt(sigma2_e))})
    return pd.DataFrame(rows), {"mu": mu, "g": g, "sigma2_g": sigma2_g, "sigma2_e": sigma2_e}


def simulate_rcbd(
    n_genotypes: int = 10,
    n_blocks: int = 3,
    mu: float = 50.0,
    sigma2_g: float = 16.0,
    sigma2_b: float = 9.0,
    sigma2_e: float = 4.0,
    missing: int = 0,
    seed: int = 1,
    trait: str = "yield",
) -> tuple[pd.DataFrame, dict]:
    """y_ij = mu + g_i + b_j + e_ij with g ~ N(0, s2g), b ~ N(0, s2b), e ~ N(0, s2e).

    `missing` plots are deleted at random (never deleting every plot of a
    genotype), producing an unbalanced RCBD.
    """
    rng = np.random.default_rng(seed)
    g = rng.normal(0, np.sqrt(sigma2_g), n_genotypes)
    b = rng.normal(0, np.sqrt(sigma2_b), n_blocks)
    rows = []
    for j in range(n_blocks):
        for i in rng.permutation(n_genotypes):  # randomised order within block
            rows.append({
                "genotype": f"G{i + 1:03d}",
                "block": f"R{j + 1}",
                trait: mu + g[i] + b[j] + rng.normal(0, np.sqrt(sigma2_e)),
            })
    df = pd.DataFrame(rows)
    if missing:
        drop = []
        candidates = rng.permutation(len(df))
        counts = df["genotype"].value_counts().to_dict()
        for idx in candidates:
            if len(drop) == missing:
                break
            gname = df.loc[idx, "genotype"]
            if counts[gname] > 1:
                counts[gname] -= 1
                drop.append(idx)
        df = df.drop(index=drop).reset_index(drop=True)
    truth = {"mu": mu, "g": g, "b": b, "sigma2_g": sigma2_g, "sigma2_e": sigma2_e}
    return df, truth


def simulate_augmented(
    n_checks: int = 3,
    n_tests: int = 30,
    n_blocks: int = 6,
    mu: float = 50.0,
    check_effects: tuple[float, ...] | None = None,
    sigma2_g: float = 25.0,
    sigma2_b: float = 16.0,
    sigma2_e: float = 4.0,
    seed: int = 1,
    trait: str = "yield",
) -> tuple[pd.DataFrame, dict]:
    """Augmented RCBD: every check once in every block, each test once overall.

    Tests are spread over blocks as evenly as possible (block sizes may differ
    by one). Test effects g_t ~ N(0, s2g); block effects b_j ~ N(0, s2b).
    """
    rng = np.random.default_rng(seed)
    if check_effects is None:
        check_effects = tuple(np.linspace(-3, 3, n_checks))
    g = rng.normal(0, np.sqrt(sigma2_g), n_tests)
    b = rng.normal(0, np.sqrt(sigma2_b), n_blocks)
    test_block = rng.permutation(np.arange(n_tests) % n_blocks)
    rows = []
    for j in range(n_blocks):
        entries = [("check", c) for c in range(n_checks)] + [
            ("test", t) for t in np.where(test_block == j)[0]
        ]
        for k in rng.permutation(len(entries)):
            kind, idx = entries[k]
            effect = check_effects[idx] if kind == "check" else g[idx]
            rows.append({
                "entry": f"C{idx + 1}" if kind == "check" else f"T{idx + 1:03d}",
                "block": f"B{j + 1:02d}",
                "type": kind,
                trait: mu + effect + b[j] + rng.normal(0, np.sqrt(sigma2_e)),
            })
    truth = {"mu": mu, "check_effects": check_effects, "g": g, "b": b,
             "sigma2_g": sigma2_g, "sigma2_e": sigma2_e, "test_block": test_block}
    return pd.DataFrame(rows), truth


def simulate_augmented_flexible(
    tests_per_block: list[int],
    checks_per_block: list[list[int]],
    mu: float = 50.0,
    sigma2_g: float = 25.0,
    sigma2_b: float = 16.0,
    sigma2_e: float = 4.0,
    seed: int = 1,
    trait: str = "yield",
) -> tuple[pd.DataFrame, dict]:
    """Augmented trial of any shape: `tests_per_block[j]` unreplicated accessions in block j and the
    check numbers in `checks_per_block[j]` (repeat a number to repeat that check in the block)."""
    rng = np.random.default_rng(seed)
    n_checks = 1 + max((c for cs in checks_per_block for c in cs), default=0)
    ce = np.linspace(-3, 3, n_checks) if n_checks > 1 else np.zeros(1)
    b = rng.normal(0, np.sqrt(sigma2_b), len(tests_per_block))
    g = rng.normal(0, np.sqrt(sigma2_g), sum(tests_per_block))
    rows, k = [], 0
    for j, (nt, cs) in enumerate(zip(tests_per_block, checks_per_block)):
        plots = [(f"Check{c + 1}", "check", ce[c]) for c in cs]
        for _ in range(nt):
            plots.append((f"ACC{k + 1:04d}", "test", g[k]))
            k += 1
        for i in rng.permutation(len(plots)):
            e, kind, eff = plots[i]
            rows.append({"entry": e, "block": f"B{j + 1:02d}", "type": kind,
                         trait: mu + eff + b[j] + rng.normal(0, np.sqrt(sigma2_e))})
    return pd.DataFrame(rows), {"g": g, "b": b, "check_effects": ce}


def simulate_alpha_lattice(
    n_genotypes: int = 24,
    block_size: int = 4,
    n_reps: int = 3,
    mu: float = 50.0,
    sigma2_g: float = 16.0,
    sigma2_r: float = 4.0,
    sigma2_b: float = 6.0,
    sigma2_e: float = 4.0,
    missing: int = 0,
    seed: int = 1,
    trait: str = "yield",
) -> tuple[pd.DataFrame, dict]:
    """Resolvable incomplete-block (alpha-type) layout: every genotype once per
    replication, replications split into blocks of `block_size`.

    The allocation is random within each replication (a valid resolvable design,
    not an optimised alpha design), which is sufficient for testing estimators.
    Block labels restart in every replication (B1..Bs), as in field books.
    """
    if n_genotypes % block_size:
        raise ValueError("n_genotypes must be a multiple of block_size")
    rng = np.random.default_rng(seed)
    s = n_genotypes // block_size
    g = rng.normal(0, np.sqrt(sigma2_g), n_genotypes)
    rep = rng.normal(0, np.sqrt(sigma2_r), n_reps)
    blk = rng.normal(0, np.sqrt(sigma2_b), (n_reps, s))
    rows = []
    for r in range(n_reps):
        perm = rng.permutation(n_genotypes)
        for b in range(s):
            for i in perm[b * block_size:(b + 1) * block_size]:
                rows.append({"rep": f"R{r + 1}", "block": f"B{b + 1}", "genotype": f"G{i + 1:03d}",
                             trait: mu + g[i] + rep[r] + blk[r, b] + rng.normal(0, np.sqrt(sigma2_e))})
    df = pd.DataFrame(rows)
    if missing:
        drop = rng.choice(len(df), size=missing, replace=False)
        df.loc[drop, trait] = np.nan
    return df, {"g": g, "sigma2_g": sigma2_g, "sigma2_b": sigma2_b, "sigma2_e": sigma2_e}
