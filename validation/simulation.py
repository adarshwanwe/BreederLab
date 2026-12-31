"""Monte Carlo study of the genotypic variance estimators for augmented designs (about 4 min on 2 cores).

Run from the validation/ folder:  python simulation.py   (writes simulation_summary.csv)
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from breederlab.experimental_designs.augmented_rcbd import AugmentedRCBDSpec, analyse_augmented_rcbd  # noqa: E402
from breederlab.simulation.synthetic import simulate_augmented  # noqa: E402

LAYOUTS = [(3, 20, 10), (3, 30, 6), (3, 60, 6), (3, 144, 12)]  # checks, tests, blocks
N_SIM = 5000
SPEC = AugmentedRCBDSpec(entry="entry", block="block", traits=["yield"], entry_type="type")


def one(job):
    c, t, b, seed = job
    df, _ = simulate_augmented(c, t, b, sigma2_g=4.0, sigma2_b=4.0, sigma2_e=4.0, seed=seed)
    v = analyse_augmented_rcbd(df, SPEC)["yield"].variance_components
    return c, t, b, seed, v[0].ems_coefficient, v[0].sigma2_g, v[1].sigma2_g, v[2].sigma2_g, v[0].sigma2_e


def main():
    jobs = [(*lay, 100000 + i) for lay in LAYOUTS for i in range(N_SIM)]
    with ProcessPoolExecutor() as ex:
        out = list(ex.map(one, jobs, chunksize=100))
    cols = ["checks", "tests", "blocks", "seed", "k", "exact", "k1", "unadjusted", "s2e"]
    rows = []
    for (c, t, b), g in pd.DataFrame(out, columns=cols).groupby(["checks", "tests", "blocks"]):
        row = {"checks": c, "tests": t, "blocks": b, "error_df": (b - 1) * (c - 1), "k": g["k"].iloc[0], "n_sim": len(g)}
        for q in ("exact", "k1", "unadjusted", "s2e"):
            sd = g[q].std(ddof=1)
            row.update({f"{q}_mean": g[q].mean(), f"{q}_mcse": sd / np.sqrt(len(g)), f"{q}_sd": sd})
        rows.append(row)
    res = pd.DataFrame(rows)
    res.to_csv(HERE / "simulation_summary.csv", index=False)
    print(res.round(4).to_string())


if __name__ == "__main__":
    main()
