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
