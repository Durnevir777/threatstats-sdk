"""Независимые проверки эталонов и методики исследований."""

from math import exp, log
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import binom

import threatstats as sdk
from benchmarks.experiments import (
    coverage_uncertainty,
    models,
    moments,
    seed_for,
    write_json,
)


def test_independent_moments_against_exact_small_models() -> None:
    """Эталоны из конечных исходов и интегралов, не SDK аналитики."""
    b = sdk.BernoulliThreat(0.25, sdk.ConstantLoss(4), "RUB", "year")
    p = sdk.PoissonThreat(2, sdk.UniformLoss(0, 3), "RUB", "year")
    # B*4: 0(.75),4(.25); E=1, Var=3. E[U²]=3, λE[U²]=6.
    assert moments((b,)) == (1, 3)
    assert moments((p,)) == (3, 6)
    assert moments((b, p)) == (4, 9)
    lognormal = sdk.BernoulliThreat(
        1, sdk.LognormalLoss(log(2) - 0.5, 1), "RUB", "year"
    )
    assert moments((lognormal,)) == pytest.approx((2, 4 * (exp(1) - 1)))
    assert len(models()) == 7


def test_seed_plan_distinct_and_global_rng_unchanged() -> None:
    before = np.random.get_state()
    values = [
        seed_for(2, 0, n, r)
        for n in (100, 1000, 10000, 100000, 1000000)
        for r in range(30)
    ]
    assert len(set(values)) == 150
    assert values[0] == seed_for(2, 0, 100, 0)
    after = np.random.get_state()
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]


@pytest.mark.parametrize("k", [0, 30, 100])
def test_mc_uncertainty_clopper_pearson_matches_binomial_tails(k: int) -> None:
    """Проверка обращением CDF биномиального распределения."""
    ci = coverage_uncertainty(k, 100)
    if k:
        assert binom.sf(k - 1, 100, ci["mc_lower"]) == pytest.approx(0.025)
    else:
        assert ci["mc_lower"] == 0
    if k < 100:
        assert binom.cdf(k, 100, ci["mc_upper"]) == pytest.approx(0.025)
    else:
        assert ci["mc_upper"] == 1


def test_metadata_rejects_invalid_json_numbers(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        write_json(tmp_path / "invalid.json", {"bad": float("nan")})
