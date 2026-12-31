"""Unit tests for derivkit.forecasting.getdist_dali_samples module."""

from __future__ import annotations

import numpy as np
import pytest

from derivkit.forecasting import expansions, getdist_dali_samples
from derivkit.forecasting.getdist_dali_samples import (
    dali_to_getdist_emcee,
    dali_to_getdist_importance,
)


def _toy_dali_dict(p: int = 2) -> tuple[np.ndarray, dict[int, tuple[np.ndarray, ...]]]:
    """Creates toy (theta0, dali) inputs for testing in dict[multiplet] form up to order 3."""
    theta0 = np.zeros(p, dtype=float)

    # Fisher
    f = np.eye(p, dtype=float)

    # Doublet tensors (introduced at order 2)
    d1 = np.zeros((p, p, p), dtype=float)          # ndim=3
    d2 = np.zeros((p, p, p, p), dtype=float)       # ndim=4

    # Triplet tensors (introduced at order 3)
    t1 = np.zeros((p, p, p, p), dtype=float)       # ndim=4
    t2 = np.zeros((p, p, p, p, p), dtype=float)    # ndim=5
    t3 = np.zeros((p, p, p, p, p, p), dtype=float) # ndim=6

    dali = {
        1: (f,),
        2: (d1, d2),
        3: (t1, t2, t3),
    }
    return theta0, dali


def test_dali_to_getdist_importance_returns_mcsamples_and_shapes():
    """Tests that dali_to_getdist_importance returns weighted MCSamples with expected shapes."""
    theta0, dali = _toy_dali_dict(2)
    names = ["a", "b"]
    labels = ["a", "b"]

    m = dali_to_getdist_importance(
        theta0,
        dali,
        names=names,
        labels=labels,
        n_samples=2000,
        kernel_scale=1.2,
        seed=123,
    )

    samples = np.asarray(m.samples)
    weights = np.asarray(m.weights)
    loglikes = np.asarray(m.loglikes)

    assert samples.ndim == 2 and samples.shape[1] == 2
    assert weights.shape == (samples.shape[0],)
    assert loglikes.shape == (samples.shape[0],)
    assert np.all(np.isfinite(weights))
    assert np.all(weights >= 0.0)


def test_dali_to_getdist_importance_reproducible_with_seed():
    """Tests that dali_to_getdist_importance is reproducible with a seed."""
    theta0, dali = _toy_dali_dict(2)
    names = ["a", "b"]
    labels = ["a", "b"]

    m1 = dali_to_getdist_importance(
        theta0,
        dali,
        names=names,
        labels=labels,
        n_samples=1500,
        seed=7,
    )
    m2 = dali_to_getdist_importance(
        theta0,
        dali,
        names=names,
        labels=labels,
        n_samples=1500,
        seed=7,
    )

    assert np.allclose(np.asarray(m1.samples), np.asarray(m2.samples))
    assert np.allclose(np.asarray(m1.weights), np.asarray(m2.weights))
    assert np.allclose(np.asarray(m1.loglikes), np.asarray(m2.loglikes))


def test_dali_to_getdist_importance_raises_on_names_labels_mismatch():
    """Tests that dali_to_getdist_importance raises if names and/or labels length != p."""
    theta0, dali = _toy_dali_dict(2)

    with pytest.raises(ValueError, match=r"names must have length p=2"):
        dali_to_getdist_importance(
            theta0,
            dali,
            names=["a"],
            labels=["a", "b"],
            n_samples=10,
        )

    with pytest.raises(ValueError, match=r"labels must have length p=2"):
        dali_to_getdist_importance(
            theta0,
            dali,
            names=["a", "b"],
            labels=["a"],
            n_samples=10,
        )


def test_dali_to_getdist_importance_sampler_bounds_filters_samples():
    """Tests that sampler_bounds filters proposal samples before posterior evaluation."""
    theta0, dali = _toy_dali_dict(2)
    names = ["a", "b"]
    labels = ["a", "b"]
    sampler_bounds = [(-0.1, 0.1), (-0.1, 0.1)]

    m = dali_to_getdist_importance(
        theta0,
        dali,
        names=names,
        labels=labels,
        n_samples=5000,
        seed=0,
        sampler_bounds=sampler_bounds,
    )

    s = np.asarray(m.samples)
    assert s.shape[0] < 5000
    assert np.all(s[:, 0] >= -0.1) and np.all(s[:, 0] <= 0.1)
    assert np.all(s[:, 1] >= -0.1) and np.all(s[:, 1] <= 0.1)


def test_dali_to_getdist_importance_raises_if_all_rejected_by_sampler_bounds():
    """Tests that dali_to_getdist_importance raises if sampler_bounds reject all samples."""
    theta0, dali = _toy_dali_dict(2)
    names = ["a", "b"]
    labels = ["a", "b"]
    sampler_bounds = [(10.0, 11.0), (None, None)]  # impossible around theta0=0

    with pytest.raises(RuntimeError, match=r"All kernel samples rejected"):
        dali_to_getdist_importance(
            theta0,
            dali,
            names=names,
            labels=labels,
            n_samples=50,
            seed=0,
            sampler_bounds=sampler_bounds,
        )


def test_dali_to_getdist_importance_raises_if_all_rejected_by_logposterior():
    """Tests that dali_to_getdist_importance raises if posterior/prior makes all logpost -inf."""
    theta0, dali = _toy_dali_dict(2)
    names = ["a", "b"]
    labels = ["a", "b"]

    def logprior(_th: np.ndarray) -> float:
        """Reject all samples."""
        return -np.inf

    with pytest.raises(RuntimeError, match=r"All kernel samples were rejected"):
        dali_to_getdist_importance(
            theta0,
            dali,
            names=names,
            labels=labels,
            n_samples=200,
            seed=1,
            logprior=logprior,
        )


def test_dali_to_getdist_emcee_raises_on_names_labels_mismatch():
    """Tests that dali_to_getdist_emcee raises if names/labels length != p."""
    theta0, dali = _toy_dali_dict(2)

    with pytest.raises(ValueError, match=r"names must have length p=2"):
        dali_to_getdist_emcee(
            theta0,
            dali,
            names=["a"],
            labels=["a", "b"],
            n_steps=20,
            burn=0,
            thin=1,
            n_walkers=8,
        )

    with pytest.raises(ValueError, match=r"labels must have length p=2"):
        dali_to_getdist_emcee(
            theta0,
            dali,
            names=["a", "b"],
            labels=["a"],
            n_steps=20,
            burn=0,
            thin=1,
            n_walkers=8,
        )


def test_dali_to_getdist_emcee_returns_mcsamples_and_loglikes_shapes():
    """Tests that dali_to_getdist_emcee returns MCSamples with consistent sample/loglikes shapes."""
    theta0, dali = _toy_dali_dict(2)
    names = ["a", "b"]
    labels = ["a", "b"]

    m = dali_to_getdist_emcee(
        theta0,
        dali,
        names=names,
        labels=labels,
        n_steps=60,
        burn=10,
        thin=2,
        n_walkers=8,
        init_scale=0.2,
        seed=0,
    )

    samples = np.asarray(m.samples)
    loglikes = np.asarray(m.loglikes)

    # GetDist may internally concatenate list-of-chains into a single array.
    assert samples.ndim == 2 and samples.shape[1] == 2
    assert loglikes.ndim == 1 and loglikes.shape[0] == samples.shape[0]
    assert np.all(np.isfinite(loglikes))


def test_dali_to_getdist_emcee_sampler_bounds_respected():
    """Tests that dali_to_getdist_emcee runs with sampler_bounds and returns valid samples."""
    theta0, dali = _toy_dali_dict(2)
    names = ["a", "b"]
    labels = ["a", "b"]
    sampler_bounds = [(-0.2, 0.2), (-0.2, 0.2)]

    m = dali_to_getdist_emcee(
        theta0,
        dali,
        names=names,
        labels=labels,
        n_steps=80,
        burn=10,
        thin=2,
        n_walkers=10,
        init_scale=0.3,
        seed=2,
        sampler_bounds=sampler_bounds,
    )

    s = np.asarray(m.samples)
    ll = np.asarray(m.loglikes)

    assert s.ndim == 2 and s.shape[1] == 2
    assert ll.ndim == 1 and ll.shape[0] == s.shape[0]
    assert np.all(np.isfinite(ll))
    assert np.all(s[:, 0] >= -0.2) and np.all(s[:, 0] <= 0.2)
    assert np.all(s[:, 1] >= -0.2) and np.all(s[:, 1] <= 0.2)


def test_dali_to_getdist_importance_rejects_non_dict_dali():
    """Tests that dali_to_getdist_importance requires the dict DALI form."""
    theta0 = np.zeros(2, dtype=float)
    with pytest.raises(TypeError, match=r"dali must be the dict form"):
        dali_to_getdist_importance(theta0, np.eye(2), names=["a", "b"], labels=["a", "b"], n_samples=10)


def test_dali_to_getdist_emcee_rejects_non_dict_dali():
    """Tests that dali_to_getdist_emcee requires the dict DALI form."""
    theta0 = np.zeros(2, dtype=float)
    with pytest.raises(TypeError, match=r"dali must be the dict form"):
        dali_to_getdist_emcee(theta0, np.eye(2), names=["a", "b"], labels=["a", "b"], n_steps=10, burn=0, thin=1)


def test_dali_to_getdist_importance_raises_if_missing_fisher_key():
    """Tests that dali_to_getdist_importance requires dali[1] == (F,)."""
    theta0, dali = _toy_dali_dict(2)
    dali = {k: v for k, v in dali.items() if k != 1}

    with pytest.raises(ValueError, match=r"start at key=1"):
        dali_to_getdist_importance(theta0, dali, names=["a", "b"], labels=["a", "b"], n_samples=10)


def test_dali_to_getdist_emcee_raises_if_missing_fisher_key():
    """Tests that dali_to_getdist_emcee requires dali[1] == (F,)."""
    theta0, dali = _toy_dali_dict(2)
    dali = {k: v for k, v in dali.items() if k != 1}

    with pytest.raises(ValueError, match=r"start at key=1"):
        dali_to_getdist_emcee(theta0, dali, names=["a", "b"], labels=["a", "b"], n_steps=10, burn=0, thin=1)


def test_importance_raises_on_ambiguous_prior_spec():
    """Tests that logprior cannot be combined with prior_terms/prior_bounds."""
    theta0, dali = _toy_dali_dict(2)

    def logprior(_th: np.ndarray) -> float:
        return 0.0

    with pytest.raises(ValueError, match=r"Ambiguous prior specification"):
        dali_to_getdist_importance(
            theta0,
            dali,
            names=["a", "b"],
            labels=["a", "b"],
            n_samples=10,
            logprior=logprior,
            prior_bounds=[(-1.0, 1.0), (-1.0, 1.0)],
        )


def test_emcee_raises_on_ambiguous_prior_spec():
    """Tests that logprior cannot be combined with prior_terms/prior_bounds."""
    theta0, dali = _toy_dali_dict(2)

    def logprior(_th: np.ndarray) -> float:
        return 0.0

    with pytest.raises(ValueError, match=r"Ambiguous prior specification"):
        dali_to_getdist_emcee(
            theta0,
            dali,
            names=["a", "b"],
            labels=["a", "b"],
            n_steps=10,
            burn=0,
            thin=1,
            logprior=logprior,
            prior_bounds=[(-1.0, 1.0), (-1.0, 1.0)],
        )


def test_importance_raises_on_empty_support_intersection():
    """Tests that incompatible prior_bounds and sampler_bounds raise ValueError."""
    theta0, dali = _toy_dali_dict(2)

    with pytest.raises(ValueError, match=r"Empty support for parameter index 0"):
        dali_to_getdist_importance(
            theta0,
            dali,
            names=["a", "b"],
            labels=["a", "b"],
            n_samples=10,
            prior_bounds=[(0.0, 0.1), (None, None)],
            sampler_bounds=[(0.2, 0.3), (None, None)],
        )


def test_importance_accepts_forecast_order_3():
    """Smoke test that forecast_order=3 runs with a triplet DALI dict."""
    theta0, dali = _toy_dali_dict(2)
    m = dali_to_getdist_importance(
        theta0,
        dali,
        forecast_order=3,
        names=["a", "b"],
        labels=["a", "b"],
        n_samples=200,
        seed=0,
    )
    s = np.asarray(m.samples)
    assert s.ndim == 2 and s.shape[1] == 2


def _gaussian_dali(fisher):
    """Construct order-2 DALI tensors with vanishing non-Gaussian terms."""
    p = fisher.shape[0]
    return {
        1: (fisher,),
        2: (np.zeros((p, p, p)), np.zeros((p, p, p, p))),
    }


def _linear_bias(vector):
    """Construct a linear systematic source with zero quadratic contribution."""
    p = vector.size
    return {
        1: vector,
        2: np.zeros((p, p)),
    }


def test_dali_importance_zero_bias_matches_default():
    """Tests that zero systematic bias reproduces default importance samples."""
    theta0 = np.array([0.2, -0.1])
    fisher = np.array([[4.0, 0.5], [0.5, 3.0]])
    dali = _gaussian_dali(fisher)

    kwargs = dict(
        names=["x", "y"],
        labels=["x", "y"],
        n_samples=1000,
        seed=42,
    )

    default = dali_to_getdist_importance(theta0, dali, **kwargs)
    zero_bias = dali_to_getdist_importance(
        theta0, dali, bias=_linear_bias(np.zeros(2)), **kwargs
    )

    np.testing.assert_allclose(default.samples, zero_bias.samples)
    np.testing.assert_allclose(default.weights, zero_bias.weights)
    np.testing.assert_allclose(default.loglikes, zero_bias.loglikes)


def test_dali_importance_bias_shifts_weighted_mean():
    """Tests that importance sampling reproduces the analytic Fisher shift."""
    theta0 = np.array([0.2, -0.1])
    fisher = np.array([[4.0, 0.5], [0.5, 3.0]])
    bias_vector = np.array([0.8, -0.4])
    dali = _gaussian_dali(fisher)

    samples = dali_to_getdist_importance(
        theta0,
        dali,
        bias=_linear_bias(bias_vector),
        names=["x", "y"],
        labels=["x", "y"],
        n_samples=20_000,
        kernel_scale=1.5,
        seed=42,
    )

    expected_mean = theta0 + np.linalg.solve(fisher, bias_vector)
    weighted_mean = np.average(
        samples.samples, axis=0, weights=samples.weights
    )

    np.testing.assert_allclose(weighted_mean, expected_mean, atol=0.025)


def test_dali_importance_bias_loglikes():
    """Tests that importance loglikes include the linear systematic source."""
    theta0 = np.array([0.2, -0.1])
    fisher = np.array([[4.0, 0.5], [0.5, 3.0]])
    bias_vector = np.array([0.8, -0.4])
    dali = _gaussian_dali(fisher)

    samples = dali_to_getdist_importance(
        theta0,
        dali,
        bias=_linear_bias(bias_vector),
        names=["x", "y"],
        labels=["x", "y"],
        n_samples=100,
        seed=42,
    )

    delta = samples.samples - theta0
    expected = (
        0.5 * np.einsum("ni,ij,nj->n", delta, fisher, delta)
        - delta @ bias_vector
    )

    np.testing.assert_allclose(samples.loglikes, expected)


def test_dali_importance_bias_changes_weights():
    """Tests that bias changes importance weights without changing proposals."""
    theta0 = np.array([0.2, -0.1])
    fisher = np.array([[4.0, 0.5], [0.5, 3.0]])
    dali = _gaussian_dali(fisher)

    kwargs = dict(
        names=["x", "y"],
        labels=["x", "y"],
        n_samples=1000,
        seed=42,
    )

    unbiased = dali_to_getdist_importance(theta0, dali, **kwargs)
    biased = dali_to_getdist_importance(
        theta0,
        dali,
        bias=_linear_bias(np.array([0.8, -0.4])),
        **kwargs,
    )

    np.testing.assert_allclose(unbiased.samples, biased.samples)
    assert not np.allclose(unbiased.weights, biased.weights)


def test_dali_importance_higher_order_bias_loglikes():
    """Tests that quadratic systematic bias enters with its factorial weight."""
    theta0 = np.zeros(2)
    fisher = np.eye(2)
    dali = _gaussian_dali(fisher)

    bias = {
        1: np.array([0.4, -0.2]),
        2: np.array([[0.2, 0.0], [0.0, -0.1]]),
    }

    samples = dali_to_getdist_importance(
        theta0,
        dali,
        bias=bias,
        names=["x", "y"],
        labels=["x", "y"],
        n_samples=100,
        seed=42,
    )

    delta = samples.samples - theta0
    expected = (
        0.5 * np.sum(delta**2, axis=1)
        - delta @ bias[1]
        - 0.5 * np.einsum("ni,ij,nj->n", delta, bias[2], delta)
    )

    np.testing.assert_allclose(samples.loglikes, expected)


def test_dali_importance_bias_effective_sample_size():
    """Tests that biased importance sampling retains sufficient effective samples."""
    theta0 = np.array([0.2, -0.1])
    fisher = np.array([[4.0, 0.5], [0.5, 3.0]])
    dali = _gaussian_dali(fisher)

    samples = dali_to_getdist_importance(
        theta0,
        dali,
        bias=_linear_bias(np.array([0.8, -0.4])),
        names=["x", "y"],
        labels=["x", "y"],
        n_samples=10_000,
        kernel_scale=1.5,
        seed=42,
    )

    weights = np.asarray(samples.weights)
    ess = np.sum(weights) ** 2 / np.sum(weights**2)

    assert np.all(np.isfinite(weights))
    assert ess > 0.2 * len(weights)


def test_dali_emcee_bias_shifts_sample_mean():
    """Tests that biased DALI MCMC recovers the analytic Gaussian mean."""
    theta0 = np.array([0.2, -0.1])
    fisher = np.array([[4.0, 0.5], [0.5, 3.0]])
    bias_vector = np.array([0.8, -0.4])
    dali = _gaussian_dali(fisher)

    samples = dali_to_getdist_emcee(
        theta0,
        dali,
        bias=_linear_bias(bias_vector),
        names=["x", "y"],
        labels=["x", "y"],
        n_steps=1500,
        burn=300,
        thin=2,
        n_walkers=32,
        seed=42,
    )

    expected_mean = theta0 + np.linalg.solve(fisher, bias_vector)

    np.testing.assert_allclose(
        np.mean(samples.samples, axis=0),
        expected_mean,
        atol=0.08,
    )


def test_dali_emcee_bias_loglikes():
    """Tests that MCMC loglikes include the systematic source contribution."""
    theta0 = np.array([0.2, -0.1])
    fisher = np.array([[4.0, 0.5], [0.5, 3.0]])
    bias_vector = np.array([0.8, -0.4])
    dali = _gaussian_dali(fisher)

    samples = dali_to_getdist_emcee(
        theta0,
        dali,
        bias=_linear_bias(bias_vector),
        names=["x", "y"],
        labels=["x", "y"],
        n_steps=100,
        burn=20,
        thin=2,
        n_walkers=32,
        seed=42,
    )

    delta = samples.samples - theta0
    expected = (
        0.5 * np.einsum("ni,ij,nj->n", delta, fisher, delta)
        - delta @ bias_vector
    )

    np.testing.assert_allclose(samples.loglikes, expected)


def test_dali_importance_nongaussian_mean_against_grid():
    """Tests that importance sampling recovers a non-Gaussian posterior mean."""
    theta0 = np.array([0.0])
    fisher = np.array([[2.0]])

    cubic = np.zeros((1, 1, 1))
    quartic = np.array([[[[1.0]]]])

    dali = {
        1: (fisher,),
        2: (cubic, quartic),
    }
    bias = _linear_bias(np.array([0.5]))

    grid = np.linspace(-5.0, 5.0, 20_001)

    logp = (
        -0.5 * fisher[0, 0] * grid**2
        - 0.125 * quartic[0, 0, 0, 0] * grid**4
        + bias[1][0] * grid
    )

    density = np.exp(logp - np.max(logp))
    expected_mean = (
        np.trapezoid(grid * density, grid)
        / np.trapezoid(density, grid)
    )

    samples = dali_to_getdist_importance(
        theta0,
        dali,
        bias=bias,
        names=["x"],
        labels=["x"],
        n_samples=30_000,
        kernel_scale=1.5,
        seed=42,
    )

    sampled_mean = np.average(
        samples.samples[:, 0],
        weights=samples.weights,
    )

    np.testing.assert_allclose(sampled_mean, expected_mean, atol=0.025)


def test_dali_importance_quadratic_bias_shifts_mean():
    """Tests that quadratic bias changes the posterior mean analytically."""
    theta0 = np.array([0.2, -0.1])
    fisher = np.array([[4.0, 0.5], [0.5, 3.0]])
    dali = _gaussian_dali(fisher)

    bias = {
        1: np.array([0.8, -0.4]),
        2: np.array([[0.4, 0.1], [0.1, -0.2]]),
    }

    samples = dali_to_getdist_importance(
        theta0,
        dali,
        bias=bias,
        names=["x", "y"],
        labels=["x", "y"],
        n_samples=30_000,
        kernel_scale=1.5,
        seed=42,
    )

    expected_mean = theta0 + np.linalg.solve(
        fisher - bias[2], bias[1]
    )
    weighted_mean = np.average(
        samples.samples, axis=0, weights=samples.weights
    )

    np.testing.assert_allclose(weighted_mean, expected_mean, atol=0.025)


def test_dali_emcee_nongaussian_mean_against_grid():
    """Tests that emcee recovers a non-Gaussian posterior mean."""
    theta0 = np.array([0.0])
    fisher = np.array([[2.0]])

    cubic = np.zeros((1, 1, 1))
    quartic = np.array([[[[1.0]]]])

    dali = {
        1: (fisher,),
        2: (cubic, quartic),
    }
    bias = _linear_bias(np.array([0.5]))

    grid = np.linspace(-5.0, 5.0, 20_001)
    logp = (
        -0.5 * fisher[0, 0] * grid**2
        - 0.125 * quartic[0, 0, 0, 0] * grid**4
        + bias[1][0] * grid
    )

    density = np.exp(logp - np.max(logp))
    expected_mean = (
        np.trapezoid(grid * density, grid)
        / np.trapezoid(density, grid)
    )

    samples = dali_to_getdist_emcee(
        theta0,
        dali,
        bias=bias,
        names=["x"],
        labels=["x"],
        n_steps=1500,
        burn=300,
        thin=2,
        n_walkers=32,
        seed=42,
    )

    np.testing.assert_allclose(
        np.mean(samples.samples[:, 0]),
        expected_mean,
        atol=0.05,
    )


@pytest.mark.parametrize("method", ["importance", "emcee"])
@pytest.mark.parametrize("forecast_order", [1, 2, 3, 4, None])
def test_dali_sampling_validates_once(monkeypatch, method, forecast_order):
    """Tests that DALI sampling validates once and preserves posterior values."""
    theta0, dali = _toy_dali_dict(2)
    dali[2][1][0, 0, 0, 0] = 0.1
    dali[3][2][1, 1, 1, 1, 1, 1] = 0.2

    dali[4] = tuple(np.zeros((2,) * rank) for rank in range(5, 9))
    dali[4][3][(0,) * 8] = 0.1

    bias = {
        1: np.array([0.1, -0.2]),
        2: 0.05 * np.eye(2),
        3: np.full((2, 2, 2), 0.01),
        4: np.full((2, 2, 2, 2), 0.001),
    }

    def logprior(theta):
        return -0.1 * float(theta @ theta)

    original = expansions.validate_dali_shape
    calls = []

    def counted_validation(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(
        expansions,
        "validate_dali_shape",
        counted_validation,
    )
    monkeypatch.setattr(
        getdist_dali_samples,
        "validate_dali_shape",
        counted_validation,
    )

    kwargs = dict(
        names=["a", "b"],
        labels=["a", "b"],
        forecast_order=forecast_order,
        bias=bias,
        logprior=logprior,
        seed=42,
    )

    if method == "importance":
        result = dali_to_getdist_importance(
            theta0, dali, n_samples=500, **kwargs
        )
    else:
        result = dali_to_getdist_emcee(
            theta0,
            dali,
            n_walkers=16,
            n_steps=100,
            burn=20,
            thin=1,
            **kwargs,
        )

    assert len(calls) == 1

    expected = np.array([
        -expansions.build_logposterior_dali(
            theta,
            theta0,
            dali,
            forecast_order=forecast_order,
            bias=bias,
            logprior=logprior,
        )
        for theta in result.samples
    ])

    np.testing.assert_allclose(
        result.loglikes,
        expected,
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    "sampler",
    [dali_to_getdist_importance, dali_to_getdist_emcee],
)
@pytest.mark.parametrize(
    "forecast_order,bias,error,match",
    [
        (0, None, ValueError, "not supported"),
        (5, None, ValueError, "not supported"),
        (4, None, ValueError, "Requested forecast order 4 is unavailable"),
        (2.5, None, TypeError, "must be an integer"),
        (True, None, TypeError, "must be an integer"),
        (2, [], TypeError, "bias must be a dictionary"),
        (2, {}, ValueError, "Missing systematic mismatch tensor of order 1"),
        (
            2,
            {1: np.zeros(2)},
            ValueError,
            "Missing systematic mismatch tensor of order 2",
        ),
        (
            2,
            {1: np.zeros(2), 2: np.zeros(2)},
            ValueError,
            "Systematic mismatch tensor of order 2 must have shape",
        ),
    ],
)
def test_dali_sampling_rejects_invalid_configuration(
    sampler, forecast_order, bias, error, match
):
    """Tests that DALI sampling rejects invalid configurations before evaluation."""
    theta0, dali = _toy_dali_dict(2)

    def logprior(theta):
        pytest.fail("Invalid configuration reached posterior evaluation.")

    with pytest.raises(error, match=match):
        sampler(
            theta0,
            dali,
            names=["a", "b"],
            labels=["a", "b"],
            forecast_order=forecast_order,
            bias=bias,
            logprior=logprior,
        )


@pytest.mark.parametrize("method", ["importance", "emcee"])
@pytest.mark.parametrize("forecast_order", [1, None])
def test_dali_sampling_fisher_only(method, forecast_order):
    """Tests that Fisher-only DALI sampling recovers the quadratic posterior."""
    theta0 = np.array([0.1, -0.2])
    fisher = np.array([[2.0, 0.3], [0.3, 1.5]])
    bias = np.array([0.2, -0.1])
    dali = {1: (fisher,)}

    def logprior(theta):
        return -0.1 * float(theta @ theta)

    kwargs = dict(
        names=["a", "b"],
        labels=["a", "b"],
        forecast_order=forecast_order,
        bias={1: bias},
        logprior=logprior,
        seed=42,
    )

    if method == "importance":
        result = dali_to_getdist_importance(
            theta0, dali, n_samples=500, **kwargs
        )
    else:
        result = dali_to_getdist_emcee(
            theta0,
            dali,
            n_walkers=16,
            n_steps=100,
            burn=20,
            thin=1,
            **kwargs,
        )

    assert result.samples.shape[0] > 0
    assert result.samples.shape[1] == 2

    d = result.samples - theta0
    expected = (
        0.5 * np.einsum("ni,ij,nj->n", d, fisher, d)
        - d @ bias
        + 0.1 * np.sum(result.samples**2, axis=1)
    )

    np.testing.assert_allclose(
        result.loglikes,
        expected,
        rtol=1e-12,
        atol=1e-12,
    )
