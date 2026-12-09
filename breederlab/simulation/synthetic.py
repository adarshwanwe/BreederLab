"""Seeded synthetic data generators with known true parameters.

Used for testing only: every dataset is fully reproducible from its seed,
and the true parameter values are returned alongside the data so tests can
check that estimators recover them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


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
