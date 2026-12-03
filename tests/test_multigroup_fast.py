#!/usr/bin/env python
"""
Equivalence checks for the speed options of run_regression_multigroup.

collapse_cells and warm_start_null must not change the test: same full-model
log-likelihood, same null log-likelihood, same p-values and PSI as the plain fit
(collapse_cells=False, warm_start_null=False). min_abs_delta_psi must only turn
small-effect targets into p=1 rows that still enter BH (tested=True).

Simulated Dirichlet-multinomial counts: 8 groups x 150 cells, 3 junctions, ~3
reads per covered cell, some groups shifted. Runs with or without pytest:

    python tests/test_multigroup_fast.py
"""
import numpy as np

from scquint.differential_splicing import run_regression_multigroup


def f(s):
    return np.asarray(s, dtype=float)


LEGACY = dict(collapse_cells=False, warm_start_null=False, min_abs_delta_psi=None)


def simulate(seed, n_groups=8, n_cells=150, n_classes=3, shift=1.0, mean_reads=3.0, alpha=5.0):
    rng = np.random.default_rng(seed)
    base = rng.normal(size=n_classes)
    logits = np.tile(base, (n_groups, 1))
    logits[: n_groups // 2, 0] += shift * rng.normal(size=n_groups // 2)
    psi = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    codes = np.repeat(np.arange(n_groups), n_cells)
    y = np.zeros((len(codes), n_classes))
    for i, g in enumerate(codes):
        n = rng.poisson(mean_reads)
        if n:
            y[i] = rng.multinomial(n, rng.dirichlet(alpha * psi[g]))
    return y, codes, n_groups


def run(y, codes, n_groups, **speed):
    opts = dict(alpha_mode="per_group", weights="cells", null_space="simplex",
                min_cells_per_target=30, min_cells_per_group=10, group_names=None, device="cpu")
    opts.update(speed)
    return run_regression_multigroup(("ig", y, codes, list(range(n_groups)), n_groups, opts))


def test_collapse_and_warm_start_match_plain_fit():
    for seed in range(3):
        y, codes, k = simulate(seed)
        g0, i0 = run(y, codes, k, **LEGACY)
        g1, i1 = run(y, codes, k)               # defaults: collapse + warm start
        assert np.allclose(f(g0.ll), f(g1.ll), atol=1e-3), (seed, f(g0.ll)[:1], f(g1.ll)[:1])
        assert np.allclose(f(g0.ll_null), f(g1.ll_null), atol=1e-3), (seed, f(g0.ll_null), f(g1.ll_null))
        assert np.allclose(f(g0.p_value), f(g1.p_value), atol=1e-3, rtol=1e-2), (
            seed, f(g0.p_value), f(g1.p_value))
        assert np.allclose(f(i0.psi_a), f(i1.psi_a), atol=1e-4), seed
        print("seed %d: max |dll_null| %.2g, max |dp| %.2g, %d targets" % (
            seed, np.abs(f(g0.ll_null) - f(g1.ll_null)).max(), np.abs(f(g0.p_value) - f(g1.p_value)).max(), len(g0)))


def test_min_abs_delta_psi_skips_only_small_effects():
    y, codes, k = simulate(0)
    g1, i1 = run(y, codes, k)
    g2, i2 = run(y, codes, k, min_abs_delta_psi=0.05)
    dpsi = (i1.psi_a - i1.psi_b).abs().groupby(i1.test_group).max()
    small = dpsi[dpsi < 0.05].index
    skipped = g2.skip_reason == "lrt_skipped_small_delta_psi"
    assert set(g2.test_group[skipped]) == set(small)
    assert (g2.p_value[skipped] == 1.0).all() and g2.tested[skipped].all()
    kept = ~skipped.values
    assert np.allclose(f(g1.p_value)[kept], f(g2.p_value)[kept])
    # PSI is still reported for skipped targets (from the full fit)
    assert np.allclose(f(i1.psi_a), f(i2.psi_a)) and np.allclose(f(i1.psi_b), f(i2.psi_b))
    print("min_abs_delta_psi=0.05: %d of %d targets skipped" % (skipped.sum(), len(g2)))


if __name__ == "__main__":
    test_collapse_and_warm_start_match_plain_fit()
    test_min_abs_delta_psi_skips_only_small_effects()
    print("ok")
