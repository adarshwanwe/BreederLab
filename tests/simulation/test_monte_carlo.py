"""Monte Carlo checks: estimators recover known true parameters.

Each test simulates data with known sigma2_g / sigma2_e and checks the mean
estimate lies within 4 Monte Carlo standard errors of the truth (false
alarm probability < 1e-4 per check). Seeds are fixed, so results are
reproducible.
"""

import numpy as np
import pytest
from scipy import stats

from breederlab.experimental_designs.augmented_rcbd import AugmentedRCBDSpec, analyse_augmented_rcbd
from breederlab.experimental_designs.crd import CRDSpec, analyse_crd
from breederlab.experimental_designs.rcbd import RCBDSpec, analyse_rcbd
from breederlab.simulation.synthetic import simulate_augmented, simulate_crd, simulate_rcbd

pytestmark = pytest.mark.slow
RSPEC = RCBDSpec(genotype="genotype", block="block", traits=["yield"])
ASPEC = AugmentedRCBDSpec(entry="entry", block="block", traits=["yield"], entry_type="type")


def within(est, truth, z=4.0):
    est = np.asarray(est)
    se = est.std(ddof=1) / np.sqrt(est.size)
    return abs(est.mean() - truth) <= z * se, est.mean(), se


@pytest.mark.parametrize("missing", [0, 6])
def test_rcbd_variance_components_unbiased(missing):
    s2g, s2e = 16.0, 4.0
    g_est, e_est = [], []
    for seed in range(400):
        df, _ = simulate_rcbd(12, 3, sigma2_g=s2g, sigma2_e=s2e, missing=missing, seed=seed)
        vc = analyse_rcbd(df, RSPEC)["yield"].variance_components[0]
        g_est.append(vc.sigma2_g)
        e_est.append(vc.sigma2_e)
    ok_g, mg, seg = within(g_est, s2g)
    ok_e, me, see = within(e_est, s2e)
    assert ok_g, f"sigma2_g mean {mg:.3f} +/- {seg:.3f}, truth {s2g}"
    assert ok_e, f"sigma2_e mean {me:.3f} +/- {see:.3f}, truth {s2e}"


def test_rcbd_genotype_f_test_size_under_null():
    """With sigma2_g = 0 the genotype F-test must reject at about the nominal 5%."""
    rejections = 0
    n = 1000
    for seed in range(n):
        df, _ = simulate_rcbd(10, 3, sigma2_g=0.0, seed=10_000 + seed)
        p = analyse_rcbd(df, RSPEC)["yield"].anova[0].row("Genotype").p
        rejections += p < 0.05
    lo, hi = stats.binom.ppf([0.0001, 0.9999], n, 0.05)
    assert lo <= rejections <= hi, rejections


@pytest.mark.parametrize("reps", [4, [6, 5, 5, 4, 4, 4, 3, 3, 2, 2]])
def test_crd_variance_components_unbiased_and_f_test_size(reps):
    spec = CRDSpec(genotype="genotype", traits=["yield"])
    vcs = [analyse_crd(simulate_crd(10, reps, seed=s)[0], spec)["yield"].variance_components[0] for s in range(400)]
    for est, truth in (([v.sigma2_g for v in vcs], 16.0), ([v.sigma2_e for v in vcs], 4.0)):
        ok, m, se = within(est, truth)
        assert ok, f"mean {m:.3f} +/- {se:.3f}, truth {truth}"
    n = 1000
    rejections = sum(analyse_crd(simulate_crd(10, reps, sigma2_g=0.0, seed=20_000 + s)[0], spec)["yield"]
                     .anova[0].row("Genotype").p < 0.05 for s in range(n))
    lo, hi = stats.binom.ppf([0.0001, 0.9999], n, 0.05)
    assert lo <= rejections <= hi, rejections


def test_augmented_test_variance_unbiased_and_k1_biased():
    s2g, s2e = 25.0, 4.0
    exact, conv = [], []
    for seed in range(400):
        df, _ = simulate_augmented(3, 30, 6, sigma2_g=s2g, sigma2_e=s2e, seed=seed)
        vcs = analyse_augmented_rcbd(df, ASPEC)["yield"].variance_components
        exact.append(vcs[0].sigma2_g)
        conv.append(vcs[1].sigma2_g)
        k = vcs[0].ems_coefficient
    ok, m, se = within(exact, s2g)
    assert ok, f"exact-k sigma2_g mean {m:.3f} +/- {se:.3f}, truth {s2g}"
    # the k = 1 convention is biased by factor ~k (documented, kept for comparison only)
    ok1, m1, se1 = within(conv, k * s2g)  # E(MS_T - MS_E) = k * sigma2_g
    assert ok1, f"k=1 mean {m1:.3f}, expected about {k * s2g:.3f}"
    assert not within(conv, s2g)[0]


def test_augmented_error_variance_unbiased():
    est = [analyse_augmented_rcbd(simulate_augmented(3, 30, 6, sigma2_e=4.0, seed=s)[0], ASPEC)
           ["yield"].error_ms for s in range(400)]
    ok, m, se = within(est, 4.0)
    assert ok, f"MS_E mean {m:.3f} +/- {se:.3f}"
