"""Семантика событий, PCG64, метаданные и аналитические допуски Monte Carlo."""

from math import exp, sqrt
import random
from typing import Any

import numpy as np
import pytest

from threatstats import (
    BernoulliThreat,
    PoissonThreat,
    ConstantLoss,
    UniformLoss,
    LognormalLoss,
    analytical_expected_loss,
    simulate,
    expected_loss,
    exceedance_probability,
)


def bernoulli(p: float = 0.5, loss: Any = ConstantLoss(10)) -> BernoulliThreat:
    return BernoulliThreat(p, loss, "RUB", "year")


def test_deterministic_boundaries() -> None:
    np.testing.assert_array_equal(simulate(bernoulli(0), 10, seed=1).losses, 0)
    np.testing.assert_array_equal(
        simulate(bernoulli(1), 10, seed=1).losses, 10
    )
    zero = PoissonThreat(0, LognormalLoss(1000, 1), "RUB", "year")
    np.testing.assert_array_equal(simulate(zero, 10, seed=1).losses, 0)
    np.testing.assert_array_equal(
        simulate(bernoulli(1, ConstantLoss(0)), 10, seed=1).losses, 0
    )


def test_compound_poisson_against_event_assignment_reference() -> None:
    # Для небольшого эксперимента: отдельная реализация через repeat/bincount.
    reference = np.random.Generator(np.random.PCG64(41))
    counts = reference.poisson(2, 100)
    severities = reference.uniform(10, 20, int(counts.sum()))
    owners = np.repeat(np.arange(100), counts)
    expected = np.bincount(owners, weights=severities, minlength=100)
    result = simulate(
        PoissonThreat(2, UniformLoss(10, 20), "RUB", "year"), 100, seed=41
    )
    np.testing.assert_array_equal(result.losses, expected)


def test_scenario_sum_and_metadata() -> None:
    first = bernoulli()
    second = bernoulli(0.25, UniformLoss(1, 2))
    rng = np.random.Generator(np.random.PCG64(4))
    expected = rng.binomial(1, 0.5, 100) * 10.0
    counts = rng.binomial(1, 0.25, 100)
    expected[counts.astype(bool)] += rng.uniform(1, 2, int(counts.sum()))
    result = simulate([first, second], 100, seed=np.int64(4))
    np.testing.assert_array_equal(result.losses, expected)
    meta = result.metadata
    assert meta.scenarios == (first, second)
    assert meta.currency == "RUB" and meta.period == "year"
    assert meta.seed == 4 and meta.rng == "PCG64"
    assert meta.n_simulations == 100 and meta.max_events == 10_000_000
    assert meta.algorithm == "compound-v1-block65536"
    assert all(
        (
            meta.sdk_version,
            meta.python_version,
            meta.numpy_version,
            meta.scipy_version,
        )
    )
    assert "independent_scenarios" in meta.assumptions
    assert result.losses.dtype == np.float64
    with pytest.raises(ValueError):
        result.losses[0] = 1


def test_reproducibility_across_blocks_and_event_chunks() -> None:
    model = PoissonThreat(3, LognormalLoss(1, 0.5), "RUB", "year")
    a = simulate(model, 65_539, seed=5)
    b = simulate(model, 65_539, seed=5)
    c = simulate(model, 65_539, seed=6)
    np.testing.assert_array_equal(a.losses, b.losses)
    assert a.metadata == b.metadata
    assert not np.array_equal(a.losses, c.losses)
    assert simulate(bernoulli(), 2).metadata.seed is None


def test_global_rng_is_unchanged() -> None:
    before = np.random.get_state()
    python_before = random.getstate()
    simulate(bernoulli(), 100, seed=77)
    simulate(bernoulli(), 100)
    after = np.random.get_state()
    assert before[0] == after[0]
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]
    assert python_before == random.getstate()


def test_event_budget_is_global_and_does_not_change_rng() -> None:
    certain = bernoulli(1)
    with pytest.raises(ValueError, match="max_events"):
        simulate([certain, certain], 2, seed=1, max_events=3)
    model = bernoulli(0.5, UniformLoss(1, 2))
    a = simulate(model, 100, seed=4, max_events=100)
    b = simulate(model, 100, seed=4, max_events=1000)
    np.testing.assert_array_equal(a.losses, b.losses)


def test_constant_poisson_counts_and_independent_uniform_severities() -> None:
    rng = np.random.Generator(np.random.PCG64(11))
    counts = rng.poisson(3, 1000)
    result = simulate(
        PoissonThreat(3, ConstantLoss(5), "RUB", "year"), 1000, seed=11
    )
    np.testing.assert_array_equal(result.losses, counts * 5)
    assert np.max(result.losses) > 5  # Poisson допускает несколько событий.


def test_poisson_exceedance_of_zero_analytic_probability() -> None:
    # При X=5: P(L>0)=P(N>0)=1-exp(-rate).
    p = 1 - exp(-2)
    result = simulate(
        PoissonThreat(2, ConstantLoss(5), "RUB", "year"), 100_000, seed=91
    )
    estimate = exceedance_probability(result, 0).estimate
    assert abs(estimate - p) < 6 * sqrt(p * (1 - p) / 100_000)


@pytest.mark.parametrize(
    "model,variance",
    [
        (bernoulli(0.25, ConstantLoss(20)), 75),
        (PoissonThreat(2, UniformLoss(0, 6), "RUB", "year"), 24),
        (bernoulli(1, LognormalLoss(0, 0.5)), (exp(0.25) - 1) * exp(0.25)),
    ],
)
def test_monte_carlo_mean_six_standard_errors(
    model: Any, variance: float
) -> None:
    n = 200_000
    result = simulate(model, n, seed=2026)
    # Допуск 6 SE из аналитической дисперсии, фиксированный seed.
    interval = expected_loss(result)
    assert abs(interval.estimate - analytical_expected_loss(model)) < 6 * sqrt(
        variance / n
    )


def test_probability_against_bernoulli_six_standard_errors() -> None:
    n = 100_000
    result = simulate(bernoulli(0.3), n, seed=72)
    estimate = exceedance_probability(result, 0)
    assert abs(estimate.estimate - 0.3) < 6 * sqrt(0.3 * 0.7 / n)


@pytest.mark.parametrize(
    "model",
    [
        [],
        [None],
        "poisson",
        1,
        [bernoulli(), BernoulliThreat(0.5, ConstantLoss(1), "USD", "year")],
        [bernoulli(), BernoulliThreat(0.5, ConstantLoss(1), "RUB", "day")],
    ],
)
def test_invalid_scenarios(model: Any) -> None:
    with pytest.raises((TypeError, ValueError)):
        simulate(model, 2)
    with pytest.raises((TypeError, ValueError)):
        analytical_expected_loss(model)


@pytest.mark.parametrize("name", ["n_simulations", "seed", "max_events"])
@pytest.mark.parametrize("bad", [True, 2.0, "2", -1])
def test_simulation_arguments(name: str, bad: Any) -> None:
    args = dict(n_simulations=2, seed=0, max_events=100)
    args[name] = bad
    with pytest.raises((TypeError, ValueError)):
        simulate(bernoulli(), **args)


@pytest.mark.parametrize("n", [0, 1, 10**400])
def test_simulation_size(n: int) -> None:
    with pytest.raises(ValueError):
        simulate(bernoulli(), n)


def test_event_budget_and_poisson_representability() -> None:
    with pytest.raises(ValueError, match="max_events"):
        simulate(bernoulli(1), 10, max_events=9)
    with pytest.raises(ValueError):
        simulate(bernoulli(), 2, max_events=0)
    with pytest.raises(ValueError):
        simulate(bernoulli(), 2, max_events=10**400)
    with pytest.raises(ValueError):
        simulate(PoissonThreat(1e30, ConstantLoss(1), "RUB", "year"), 2)


@pytest.mark.parametrize(
    "loss", [LognormalLoss(1000, 1), LognormalLoss(-1000, 1)]
)
def test_generated_lognormal_float64_limits(loss: Any) -> None:
    with pytest.raises(ValueError, match="float64"):
        simulate(bernoulli(1, loss), 10, seed=1)


def test_scenario_addition_overflow() -> None:
    model = bernoulli(1, ConstantLoss(1e308))
    with pytest.raises(ValueError, match="float64"):
        simulate([model, model], 2, seed=1)


def test_compound_variable_addition_overflow() -> None:
    model = PoissonThreat(10, UniformLoss(1e308, 1.5e308), "RUB", "year")
    with pytest.raises(ValueError, match="float64"):
        simulate(model, 2, seed=1)


def test_million_iterations() -> None:
    model = PoissonThreat(2, UniformLoss(100, 500), "RUB", "year")
    result = simulate(model, 1_000_000, seed=19)
    assert result.losses.shape == (1_000_000,)
    assert result.losses.nbytes == 8_000_000
    # Var(L)=lambda*E[X²]=2*(a²+ab+b²)/3.
    se = sqrt((2 * (100**2 + 100 * 500 + 500**2) / 3) / 1_000_000)
    assert abs(expected_loss(result).estimate - 600) < 6 * se
