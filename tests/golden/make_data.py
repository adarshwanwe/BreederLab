"""Generate the golden datasets (run once; outputs are committed).

    python tests/golden/make_data.py
    Rscript tests/r_reference/reference.R
"""

from pathlib import Path

from breederlab.simulation.synthetic import simulate_augmented, simulate_rcbd

OUT = Path(__file__).parent / "data"
OUT.mkdir(exist_ok=True)

simulate_rcbd(12, 4, seed=11)[0].to_csv(OUT / "rcbd_balanced.csv", index=False)
simulate_rcbd(12, 4, missing=5, seed=12)[0].to_csv(OUT / "rcbd_missing.csv", index=False)
# low genetic variance -> chance of MS_G < MS_E (negative sigma2_g path)
simulate_rcbd(8, 3, sigma2_g=0.2, sigma2_e=9, seed=13)[0].to_csv(OUT / "rcbd_lowvar.csv", index=False)

simulate_augmented(4, 24, 5, seed=21)[0].to_csv(OUT / "aug_standard.csv", index=False)
# thesis-sized layout: 3 checks, 144 tests, 12 blocks -> error df 22
simulate_augmented(3, 144, 12, seed=22)[0].to_csv(OUT / "aug_large.csv", index=False)
# one check plot missing (irregular layout)
d, _ = simulate_augmented(4, 24, 5, seed=23)
d = d.drop(index=d[(d.entry == "C2") & (d.block == "B03")].index).reset_index(drop=True)
d.to_csv(OUT / "aug_missing_check.csv", index=False)
print("written:", sorted(p.name for p in OUT.glob("*.csv")))

from breederlab.simulation.synthetic import simulate_alpha_lattice  # noqa: E402

simulate_alpha_lattice(24, 4, 3, seed=31)[0].to_csv(OUT / "alpha_complete.csv", index=False)
simulate_alpha_lattice(30, 5, 2, missing=4, seed=32)[0].to_csv(OUT / "alpha_missing.csv", index=False)
print("alpha lattice fixtures written")

# multi-trait RCBD with correlated genotypic effects (association / multivariate references)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

_rng = np.random.default_rng(41)
_G = np.array([[9, 4, 3, 2], [4, 16, 6, 1], [3, 6, 25, 8], [2, 1, 8, 4]], float)
_E = np.array([[3, 1, .5, .2], [1, 5, 1, .3], [.5, 1, 8, 1], [.2, .3, 1, 1.5]], float)
_g = _rng.multivariate_normal(np.zeros(4), _G, 25)
_b = _rng.normal(0, 2, (3, 4))
_rows = []
for _j in range(3):
    for _i in _rng.permutation(25):
        _y = np.array([40, 95, 60, 12]) + _g[_i] + _b[_j] + _rng.multivariate_normal(np.zeros(4), _E)
        _rows.append({"genotype": f"G{_i + 1:02d}", "block": f"R{_j + 1}", "DFF": _y[0], "PH": _y[1],
                      "PPP": _y[2], "SYP": _y[3]})
pd.DataFrame(_rows).round(3).to_csv(OUT / "rcbd_multitrait.csv", index=False)
print("multi-trait RCBD written")

from breederlab.simulation.synthetic import simulate_crd  # noqa: E402

simulate_crd(10, 4, seed=51)[0].to_csv(OUT / "crd_balanced.csv", index=False)
simulate_crd(9, [5, 4, 4, 3, 6, 2, 4, 1, 5], seed=52)[0].to_csv(OUT / "crd_unequal.csv", index=False)
# low genetic variance: MS_G < MS_E (negative sigma2_g path)
simulate_crd(8, 3, sigma2_g=0.1, sigma2_e=9, seed=50)[0].to_csv(OUT / "crd_lowvar.csv", index=False)
# multi-trait CRD with unequal replication and correlated effects
_rng = np.random.default_rng(58)
_g = _rng.multivariate_normal(np.zeros(4), _G, 18)
_rows = [{"genotype": f"G{_i + 1:02d}", "replication": f"R{_j + 1}",
          **dict(zip(("DFF", "PH", "PPP", "SYP"),
                     np.array([40, 95, 60, 12]) + _g[_i] + _rng.multivariate_normal(np.zeros(4), _E)))}
         for _i in range(18) for _j in range(3 + _i % 3)]
pd.DataFrame(_rows).round(3).to_csv(OUT / "crd_multitrait.csv", index=False)
print("CRD fixtures written")

# Flexible augmented layouts: germplasm-style trials that are not the textbook design
from breederlab.simulation.synthetic import simulate_augmented_flexible  # noqa: E402

# very unequal blocks; one check absent from a block, another grown twice in a block
simulate_augmented_flexible([4, 22, 9, 15], [[0, 1, 2], [0, 1], [0, 1, 2, 2], [0, 1, 2]], seed=71)[0].to_csv(
    OUT / "augflex_uneven.csv", index=False)
# different checks in different blocks, linked by shared checks
simulate_augmented_flexible([8, 8, 8, 8, 8, 8], [[0, 1], [1, 2], [2, 3], [3, 0], [0, 2], [1, 3]], seed=72)[0].to_csv(
    OUT / "augflex_linked.csv", index=False)
# a single check, three plots in every block
simulate_augmented_flexible([10, 6, 12, 9], [[0, 0, 0]] * 4, seed=73)[0].to_csv(
    OUT / "augflex_single.csv", index=False)
# no blocks at all: checks with unequal numbers of plots
simulate_augmented_flexible([40], [[0] * 6 + [1] * 4 + [2] * 5], seed=74)[0].drop(columns="block").to_csv(
    OUT / "augflex_noblocks.csv", index=False)
print("flexible augmented layouts written")
