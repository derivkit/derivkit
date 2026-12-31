"""Tests for ForecastKit class."""

import threading
import time

import numpy as np
import pytest

from derivkit.forecast_kit import ForecastKit


def _make_fake_dali(p, forecast_order=4):
    """Returns mock DALI tensors through the requested forecast order."""
    dali = {
        1: (
            np.eye(p),
        ),
        2: (
            np.zeros((p,) * 3),
            np.zeros((p,) * 4),
        ),
        3: (
            np.zeros((p,) * 4),
            np.zeros((p,) * 5),
            np.zeros((p,) * 6),
        ),
        4: (
            np.zeros((p,) * 5),
            np.zeros((p,) * 6),
            np.zeros((p,) * 7),
            np.zeros((p,) * 8),
        ),
    }

    return {
        order: tensors
        for order, tensors in dali.items()
        if order <= forecast_order
    }


def test_forecastkit_delegates(monkeypatch):
    """Tests that ForecastKit delegates to fisher/dali helpers correctly."""
    calls = {
        "fisher": None,
        "dali": None,
    }

    def fake_build_fisher_matrix(function, theta0, cov, *, method=None, n_workers=1, **dk_kwargs):
        """Returns a mock Fisher matrix."""
        calls["fisher"] = {
            "function": function,
            "theta0": np.asarray(theta0),
            "cov": np.asarray(cov),
            "method": method,
            "n_workers": n_workers,
            "dk_kwargs": dk_kwargs,
        }
        return np.full((2, 2), 42.0)

    def fake_build_dali(
            function,
            theta0,
            cov,
            *,
            forecast_order,
            method=None,
            n_workers=1,
            **dk_kwargs
    ):
        """Returns mock DALI tensors."""
        calls["dali"] = {
            "function": function,
            "theta0": np.asarray(theta0),
            "cov": np.asarray(cov),
            "method": method,
            "forecast_order": forecast_order,
            "n_workers": n_workers,
            "dk_kwargs": dk_kwargs,
        }

        return _make_fake_dali(
            len(np.asarray(theta0)),
            forecast_order=forecast_order,
        )

    # Patch the helpers that ForecastKit uses internally
    monkeypatch.setattr(
        "derivkit.forecast_kit.build_fisher_matrix", fake_build_fisher_matrix, raising=True
    )
    monkeypatch.setattr(
        "derivkit.forecast_kit.build_dali", fake_build_dali, raising=True
    )

    # inputs
    def model(theta):
        return np.asarray(theta)  # any callable

    theta0 = np.array([0.1, -0.2])
    cov = np.eye(2)

    fk = ForecastKit(
        function=model,
        theta0=theta0,
        cov=cov,
        use_input_cache=False,
    )

    # The Fisher computation delegates to the helper function and forwards n_workers.
    fish = fk.fisher(n_workers=3)
    assert fish.shape == (2, 2)
    assert np.all(fish == 42.0)

    assert calls["fisher"] is not None
    np.testing.assert_allclose(calls["fisher"]["theta0"], theta0)
    np.testing.assert_allclose(calls["fisher"]["cov"], cov)
    assert calls["fisher"]["function"] is model
    assert calls["fisher"]["n_workers"] == 3

    # Define a few mock variables. Their value doesn't matter.
    mock_forecast_order = 4

    dali = fk.dali(
        forecast_order=mock_forecast_order,
        n_workers=4,
    )

    F = dali[1][0]
    D1, D2 = dali[2]

    assert F.shape == (2, 2)
    assert D1.shape == (2, 2, 2)
    assert D2.shape == (2, 2, 2, 2)

    assert calls["dali"] is not None
    np.testing.assert_allclose(calls["dali"]["theta0"], theta0)
    np.testing.assert_allclose(calls["dali"]["cov"], cov)
    assert calls["dali"]["function"] is model
    assert calls["dali"]["forecast_order"] == 4
    assert calls["dali"]["n_workers"] == 4
    assert set(dali) == {1, 2, 3, 4}


def test_default_n_workers_forwarded(monkeypatch):
    """Tests that default n_workers=1 is forwarded to fisher/dali helpers."""
    n_workers_seen = {"fisher": None, "dali": None}

    def fake_build_fisher_matrix(*args, n_workers=1, **kwargs):
        n_workers_seen["fisher"] = n_workers
        return np.zeros((1, 1))

    def fake_build_dali(*args, n_workers=1, **kwargs):
        n_workers_seen["dali"] = n_workers
        F = np.zeros((1, 1))
        D1 = np.zeros((1, 1, 1))
        D2 = np.zeros((1, 1, 1, 1))
        return {1: (F,), 2: (D1, D2)}

    monkeypatch.setattr(
        "derivkit.forecast_kit.build_fisher_matrix", fake_build_fisher_matrix, raising=True
    )
    monkeypatch.setattr(
        "derivkit.forecast_kit.build_dali", fake_build_dali, raising=True
    )

    fk = ForecastKit(lambda x: np.asarray(x), np.array([0.0]), np.eye(1))
    fk.fisher()
    fk.dali()

    assert n_workers_seen["fisher"] == 1
    assert n_workers_seen["dali"] == 1


def test_return_types_match_helpers(monkeypatch):
    """Tests that return types from ForecastKit match those from helper functions."""

    def fake_build_fisher_matrix(*args, **kwargs):
        """Returns mock Fisher matrix."""
        return np.array([[123.0]])

    def fake_build_dali(*args, **kwargs):
        """Returns mock DALI tensors."""
        F = np.eye(1)
        D1 = np.zeros((1, 1, 1))
        D2 = np.zeros((1, 1, 1, 1))
        return {1: (F,), 2: (D1, D2)}

    monkeypatch.setattr(
        "derivkit.forecast_kit.build_fisher_matrix",
        fake_build_fisher_matrix,
        raising=True,
    )
    monkeypatch.setattr(
        "derivkit.forecast_kit.build_dali",
        fake_build_dali,
        raising=True,
    )

    fk = ForecastKit(lambda x: np.asarray(x), np.array([0.0]), np.eye(1))

    fish = fk.fisher()
    assert isinstance(fish, np.ndarray)

    dali = fk.dali()
    assert isinstance(dali, dict)
    assert 1 in dali
    assert 2 in dali
    assert isinstance(dali[1][0], np.ndarray)
    assert isinstance(dali[2][0], np.ndarray)
    assert isinstance(dali[2][1], np.ndarray)


def test_init_resolves_covariance_callable_caches_cov0():
    """Tests that ForecastKit accepts cov=cov_fn and caches cov0."""

    def cov_fn(_theta):
        """Returns a mock covariance matrix."""
        return np.eye(3)

    fk = ForecastKit(function=None, theta0=np.array([0.1, -0.2]), cov=cov_fn)

    assert fk.cov_fn is cov_fn
    assert fk.cov0.shape == (3, 3)
    np.testing.assert_allclose(fk.cov0, np.eye(3))
    assert fk.n_observables == 3


def test_fisher_raises_if_function_is_none():
    """Tests that ForecastKit.fisher requires a mean model."""
    fk = ForecastKit(function=None, theta0=np.array([0.0]), cov=np.eye(1))
    with pytest.raises(ValueError, match=r"ForecastKit\.fisher: function must be provided\."):
        fk.fisher()


def test_dali_raises_if_function_is_none():
    """Tests that ForecastKit.dali requires a mean model."""
    fk = ForecastKit(function=None, theta0=np.array([0.0]), cov=np.eye(1))
    with pytest.raises(ValueError, match=r"ForecastKit\.dali: function must be provided\."):
        fk.dali()


def test_fisher_bias_delegates(monkeypatch):
    """Tests that ForecastKit.fisher_bias delegates to build_fisher_bias."""
    seen = {}

    def fake_build_fisher_bias(
        *,
        function,
        theta0,
        cov,
        fisher_matrix,
        delta_nu,
        method=None,
        n_workers=1,
        rcond=1e-12,
        **dk_kwargs,
    ):
        """Mock build_fisher_bias that records inputs and returns fixed outputs."""
        seen["function"] = function
        seen["theta0"] = np.asarray(theta0)
        seen["cov"] = np.asarray(cov)
        seen["fisher_matrix"] = np.asarray(fisher_matrix)
        seen["delta_nu"] = np.asarray(delta_nu)
        seen["method"] = method
        seen["n_workers"] = n_workers
        seen["rcond"] = rcond
        seen["dk_kwargs"] = dk_kwargs
        return np.array([0.1, 0.2]), np.array([-0.01, 0.03])

    monkeypatch.setattr(
        "derivkit.forecast_kit.build_fisher_bias",
        fake_build_fisher_bias,
        raising=True,
    )

    def model(theta):
        """Mock mean model function."""
        return np.asarray(theta)

    theta0 = np.array([0.1, -0.2])
    fk = ForecastKit(function=model, theta0=theta0, cov=np.eye(3), use_input_cache=False)

    fisher_matrix = np.eye(2)
    delta_nu = np.arange(3.0)

    bias_vec, dtheta = fk.fisher_bias(
        fisher_matrix=fisher_matrix,
        delta_nu=delta_nu,
        method="finite",
        n_workers=7,
        rcond=1e-9,
        stepsize=1e-4,
    )

    np.testing.assert_allclose(bias_vec, np.array([0.1, 0.2]))
    np.testing.assert_allclose(dtheta, np.array([-0.01, 0.03]))

    assert seen["function"] is model
    np.testing.assert_allclose(seen["theta0"], theta0)
    np.testing.assert_allclose(seen["cov"], np.eye(3))
    np.testing.assert_allclose(seen["fisher_matrix"], fisher_matrix)
    np.testing.assert_allclose(seen["delta_nu"], delta_nu)
    assert seen["method"] == "finite"
    assert seen["n_workers"] == 7
    assert seen["rcond"] == 1e-9
    assert seen["dk_kwargs"]["stepsize"] == 1e-4


def test_delta_nu_delegates(monkeypatch):
    """Tests that ForecastKit.delta_nu delegates to build_delta_nu."""
    seen = {}

    def fake_build_delta_nu(*, cov, data_biased, data_unbiased):
        """Mock build_delta_nu that records inputs and returns fixed output."""
        seen["cov"] = np.asarray(cov)
        seen["biased"] = np.asarray(data_biased)
        seen["unbiased"] = np.asarray(data_unbiased)
        return np.array([1.0, 2.0, 3.0])

    monkeypatch.setattr(
        "derivkit.forecast_kit.build_delta_nu",
        fake_build_delta_nu,
        raising=True,
    )

    fk = ForecastKit(function=lambda t: np.asarray(t), theta0=np.array([0.0]), cov=np.eye(3))
    out = fk.delta_nu(data_unbiased=np.zeros(3), data_biased=np.ones(3))

    np.testing.assert_allclose(out, np.array([1.0, 2.0, 3.0]))
    np.testing.assert_allclose(seen["cov"], np.eye(3))
    np.testing.assert_allclose(seen["biased"], np.ones(3))
    np.testing.assert_allclose(seen["unbiased"], np.zeros(3))


def test_generalized_fisher_delegates_with_cov_fn(monkeypatch):
    """Tests that ForecastKit.gaussian_fisher delegates to build_gaussian_fisher_matrix."""
    seen = {}

    def fake_build_gaussian_fisher_matrix(
        *,
        theta0,
        cov,
        function,
        method=None,
        n_workers=1,
        rcond=1e-12,
        symmetrize_dcov=True,
        **dk_kwargs,
    ):
        """Mock build_gaussian_fisher_matrix that records inputs and returns fixed output."""
        seen["theta0"] = np.asarray(theta0)
        seen["cov"] = cov
        seen["function"] = function
        seen["method"] = method
        seen["n_workers"] = n_workers
        seen["rcond"] = rcond
        seen["symmetrize_dcov"] = symmetrize_dcov
        seen["dk_kwargs"] = dk_kwargs
        return np.full((2, 2), 9.0)

    monkeypatch.setattr(
        "derivkit.forecast_kit.build_gaussian_fisher_matrix",
        fake_build_gaussian_fisher_matrix,
        raising=True,
    )

    def cov_fn(_theta):
        """Mock covariance function."""
        return np.eye(3)

    fk = ForecastKit(function=None, theta0=np.array([0.1, -0.2]), cov=cov_fn)

    out = fk.gaussian_fisher(
        method="finite",
        n_workers=5,
        rcond=1e-8,
        symmetrize_dcov=False,
        stepsize=1e-4,
    )

    np.testing.assert_allclose(out, np.full((2, 2), 9.0))
    assert callable(seen["cov"])
    assert seen["function"] is None
    assert seen["method"] == "finite"
    assert seen["n_workers"] == 5
    assert seen["rcond"] == 1e-8
    assert seen["symmetrize_dcov"] is False
    assert seen["dk_kwargs"]["stepsize"] == 1e-4


def test_dali_bias_tensor(monkeypatch):
    """Tests that ForecastKit.dali_bias_tensor delegates."""
    seen: dict[str, object] = {}

    def fake_dali_bias_tensor(*,
        function,
        theta0,
        cov,
        delta_nu,
        bias_order,
        method,
        n_workers,
        derivatives,
        **dk_kwargs
    ):
        """Mock delta_chi2_fisher that records inputs and returns fixed output."""
        seen["function"] = function
        seen["theta0"] = np.asarray(theta0)
        seen["cov"] = np.asarray(cov)
        seen["delta_nu"] = np.asarray(delta_nu)
        seen["bias_order"] = bias_order
        seen["method"] = method
        seen["n_workers"] = n_workers
        seen["derivatives"] = derivatives
        seen["dk_kwargs"] = dk_kwargs
        return 123.0

    monkeypatch.setattr(
        "derivkit.forecast_kit.build_dali_bias_tensor",
        fake_dali_bias_tensor,
        raising=True,
    )

    theta0 = np.array([0.1, -0.2])
    cov = np.eye(1)
    def model(x):
        return True
    fk = ForecastKit(function=model, theta0=theta0, cov=cov, use_input_cache=False)

    delta_nu = np.array([0.3, 0.4])
    bias_order = 2
    method = "test"
    n_workers = 1
    derivatives = {1: np.array([1]), 2: np.array([2, 3])}
    dk_kwargs = {"key": "value"}
    out = fk.dali_bias_tensor(
        delta_nu=delta_nu,
        bias_order=bias_order,
        method=method,
        n_workers=n_workers,
        derivatives=derivatives,
        **dk_kwargs,
    )

    assert out == 123.0
    assert seen["function"] is model
    np.testing.assert_allclose(seen["theta0"], theta0)
    np.testing.assert_allclose(seen["cov"], cov)
    np.testing.assert_allclose(seen["delta_nu"], delta_nu)
    np.testing.assert_allclose(seen["bias_order"], bias_order)
    assert seen["method"] == method
    assert seen["n_workers"] == n_workers
    assert seen["derivatives"] == derivatives
    assert seen["dk_kwargs"] == dk_kwargs


def test_dali_map_shift(monkeypatch):
    """Tests that ForecastKit.dali_map_shift delegates."""
    seen: dict[str, object] = {}

    def fake_dali_map_shift(*,
        function,
        theta0,
        cov,
        delta_nu,
        expansion_order,
        return_metadata,
        method,
        n_workers,
        derivatives,
        **dk_kwargs
    ):
        """Mock build_dali_map_shift that records inputs and returns fixed output."""
        seen["function"] = function
        seen["theta0"] = np.asarray(theta0)
        seen["cov"] = np.asarray(cov)
        seen["delta_nu"] = np.asarray(delta_nu)
        seen["expansion_order"] = expansion_order
        seen["return_metadata"] = return_metadata
        seen["method"] = method
        seen["n_workers"] = n_workers
        seen["derivatives"] = derivatives
        seen["dk_kwargs"] = dk_kwargs
        return 123.0

    monkeypatch.setattr(
        "derivkit.forecast_kit.build_dali_map_shift",
        fake_dali_map_shift,
        raising=True,
    )

    theta0 = np.array([0.1, -0.2])
    cov = np.eye(1)
    def model(x):
        return True
    fk = ForecastKit(function=model, theta0=theta0, cov=cov, use_input_cache=False)

    delta_nu = np.array([0.3, 0.4])
    expansion_order = 2
    return_metadata = "yes"
    method = "test"
    n_workers = 1
    derivatives = {1: np.array([1]), 2: np.array([2, 3])}
    dk_kwargs = {"key": "value"}
    out = fk.dali_map_shift(
        delta_nu=delta_nu,
        expansion_order=expansion_order,
        return_metadata=return_metadata,
        method=method,
        n_workers=n_workers,
        derivatives=derivatives,
        **dk_kwargs,
    )

    assert out == 123.0
    assert seen["function"] is model
    np.testing.assert_allclose(seen["theta0"], theta0)
    np.testing.assert_allclose(seen["cov"], cov)
    np.testing.assert_allclose(seen["delta_nu"], delta_nu)
    np.testing.assert_allclose(seen["expansion_order"], expansion_order)
    assert seen["return_metadata"] == return_metadata
    assert seen["method"] == method
    assert seen["n_workers"] == n_workers
    assert seen["derivatives"] == derivatives
    assert seen["dk_kwargs"] == dk_kwargs


def test_dali_mean_shift(monkeypatch):
    """Tests that ForecastKit.dali_mean_shift delegates."""
    seen: dict[str, object] = {}

    def fake_dali_mean_shift(*,
        function,
        theta0,
        cov,
        delta_nu,
        return_metadata,
        method,
        n_workers,
        derivatives,
        **dk_kwargs
    ):
        """Mock build_dali_mean_shift that records inputs and returns fixed output."""
        seen["function"] = function
        seen["theta0"] = np.asarray(theta0)
        seen["cov"] = np.asarray(cov)
        seen["delta_nu"] = np.asarray(delta_nu)
        seen["return_metadata"] = return_metadata
        seen["method"] = method
        seen["n_workers"] = n_workers
        seen["derivatives"] = derivatives
        seen["dk_kwargs"] = dk_kwargs
        return 123.0

    monkeypatch.setattr(
        "derivkit.forecast_kit.build_dali_mean_shift",
        fake_dali_mean_shift,
        raising=True,
    )

    theta0 = np.array([0.1, -0.2])
    cov = np.eye(1)
    def model(x):
        return True
    fk = ForecastKit(function=model, theta0=theta0, cov=cov, use_input_cache=False)

    delta_nu = np.array([0.3, 0.4])
    return_metadata = "yes"
    method = "test"
    n_workers = 1
    derivatives = {1: np.array([1]), 2: np.array([2, 3])}
    dk_kwargs = {"key": "value"}
    out = fk.dali_mean_shift(
        delta_nu=delta_nu,
        return_metadata=return_metadata,
        method=method,
        n_workers=n_workers,
        derivatives=derivatives,
        **dk_kwargs,
    )

    assert out == 123.0
    assert seen["function"] is model
    np.testing.assert_allclose(seen["theta0"], theta0)
    np.testing.assert_allclose(seen["cov"], cov)
    np.testing.assert_allclose(seen["delta_nu"], delta_nu)
    assert seen["return_metadata"] == return_metadata
    assert seen["method"] == method
    assert seen["n_workers"] == n_workers
    assert seen["derivatives"] == derivatives
    assert seen["dk_kwargs"] == dk_kwargs


def test_delta_chi2_fisher_delegates_uses_self_theta0(monkeypatch):
    """Tests that ForecastKit.delta_chi2_fisher delegates and uses self.theta0."""
    seen: dict[str, object] = {}

    def fake_delta_chi2_fisher(*, theta, theta0, fisher):
        """Mock delta_chi2_fisher that records inputs and returns fixed output."""
        seen["theta"] = np.asarray(theta)
        seen["theta0"] = np.asarray(theta0)
        seen["fisher"] = np.asarray(fisher)
        return 123.0

    monkeypatch.setattr(
        "derivkit.forecast_kit.build_delta_chi2_fisher",
        fake_delta_chi2_fisher,
        raising=True,
    )

    theta0 = np.array([0.1, -0.2])
    fk = ForecastKit(function=None, theta0=theta0, cov=np.eye(1))

    theta = np.array([0.3, 0.4])
    fisher = np.eye(2)

    out = fk.delta_chi2_fisher(theta=theta, fisher=fisher)

    assert out == 123.0
    np.testing.assert_allclose(seen["theta"], theta)
    np.testing.assert_allclose(seen["theta0"], theta0)
    np.testing.assert_allclose(seen["fisher"], fisher)


def test_dali_mean_response(monkeypatch):
    """Tests that ForecastKit.dali_mean_response delegates."""
    seen: dict[str, object] = {}

    def fake_dali_mean_response(*,
        function,
        theta0,
        cov,
        delta_nu,
        theta,
        weights,
        forecast_order,
        response_order,
        return_metadata,
        method,
        n_workers,
        derivatives,
        **dk_kwargs
    ):
        """Mock build_dali_mean_response that records inputs and returns fixed output."""
        seen["function"] = function
        seen["theta0"] = np.asarray(theta0)
        seen["cov"] = np.asarray(cov)
        seen["delta_nu"] = np.asarray(delta_nu)
        seen["theta"] = theta
        seen["weights"] = weights
        seen["forecast_order"] = forecast_order
        seen["response_order"] = response_order
        seen["return_metadata"] = return_metadata
        seen["method"] = method
        seen["n_workers"] = n_workers
        seen["derivatives"] = derivatives
        seen["dk_kwargs"] = dk_kwargs
        return 123.0

    monkeypatch.setattr(
        "derivkit.forecast_kit.build_dali_mean_response_shift",
        fake_dali_mean_response,
        raising=True,
    )

    theta0 = np.array([0.1, -0.2])
    cov = np.eye(1)
    def model(x):
        return True
    fk = ForecastKit(function=model, theta0=theta0, cov=cov, use_input_cache=False)

    delta_nu = np.array([0.3, 0.4])
    theta = 2
    weights = np.ones((1,1,1))
    forecast_order = "forecast"
    response_order = "response"
    return_metadata = "yes"
    method = "test"
    n_workers = 1
    derivatives = {1: np.array([1]), 2: np.array([2, 3])}
    dk_kwargs = {"key": "value"}
    out = fk.dali_mean_response(
        delta_nu=delta_nu,
        theta=theta,
        weights=weights,
        forecast_order=forecast_order,
        response_order=response_order,
        return_metadata=return_metadata,
        method=method,
        n_workers=n_workers,
        derivatives=derivatives,
        **dk_kwargs,
    )

    assert out == 123.0
    assert seen["function"] is model
    np.testing.assert_allclose(seen["theta0"], theta0)
    np.testing.assert_allclose(seen["cov"], cov)
    np.testing.assert_allclose(seen["delta_nu"], delta_nu)
    assert seen["theta"] == theta
    assert seen["weights"] == weights
    assert seen["forecast_order"] == forecast_order
    assert seen["response_order"] == response_order
    assert seen["return_metadata"] == return_metadata
    assert seen["method"] == method
    assert seen["n_workers"] == n_workers
    assert seen["derivatives"] == derivatives
    assert seen["dk_kwargs"] == dk_kwargs


def test_delta_chi2_dali_delegates_uses_self_theta0_and_forwards_convention(monkeypatch):
    """Tests that ForecastKit.delta_chi2_dali delegates and forwards convention."""
    seen: dict[str, object] = {}

    def fake_delta_chi2_dali(*, theta, theta0, dali, forecast_order=2):
        """Mock delta_chi2_dali that records inputs and returns fixed output."""
        seen["theta"] = np.asarray(theta)
        seen["theta0"] = np.asarray(theta0)
        seen["dali"] = dali
        seen["forecast_order"] = forecast_order
        return 456.0

    monkeypatch.setattr(
        "derivkit.forecast_kit.build_delta_chi2_dali",
        fake_delta_chi2_dali,
        raising=True,
    )

    theta0 = np.array([0.1, -0.2])
    fk = ForecastKit(function=None, theta0=theta0, cov=np.eye(1))

    theta = np.array([0.3, 0.4])
    dali = _make_fake_dali(2, forecast_order=4)

    out = fk.delta_chi2_dali(
        theta=theta,
        dali=dali,
        forecast_order=4,
    )

    assert out == 456.0
    np.testing.assert_allclose(seen["theta"], theta)
    np.testing.assert_allclose(seen["theta0"], theta0)
    assert seen["dali"] is dali
    assert seen["forecast_order"] == 4


def test_logposterior_fisher_delegates_uses_self_theta0_and_forwards_priors(monkeypatch):
    """Tests that ForecastKit.logposterior_fisher delegates and forwards prior inputs."""
    seen: dict[str, object] = {}

    def fake_logposterior_fisher(
        *,
        theta,
        theta0,
        fisher,
        bias,
        prior_terms=None,
        prior_bounds=None,
        logprior=None,
    ):
        """Mock logposterior_fisher that records inputs and returns fixed output."""
        seen["theta"] = np.asarray(theta)
        seen["theta0"] = np.asarray(theta0)
        seen["fisher"] = np.asarray(fisher)
        seen["bias"] = np.asarray(bias)
        seen["prior_terms"] = prior_terms
        seen["prior_bounds"] = prior_bounds
        seen["logprior"] = logprior
        return -3.0

    monkeypatch.setattr(
        "derivkit.forecast_kit.build_logposterior_fisher",
        fake_logposterior_fisher,
        raising=True,
    )

    theta0 = np.array([0.1, -0.2])
    fk = ForecastKit(function=None, theta0=theta0, cov=np.eye(1))

    theta = np.array([0.3, 0.4])
    fisher = np.eye(2)
    bias = np.eye(3)
    prior_terms = [("gaussian", {"mu": 0.0, "sigma": 1.0, "idx": 0})]
    prior_bounds = [(None, None), (0.0, 1.0)]

    def lp(_theta):
        return 0.0

    out = fk.logposterior_fisher(
        theta=theta,
        fisher=fisher,
        bias=bias,
        prior_terms=prior_terms,
        prior_bounds=prior_bounds,
        logprior=lp,
    )

    assert out == -3.0
    np.testing.assert_allclose(seen["theta"], theta)
    np.testing.assert_allclose(seen["theta0"], theta0)
    np.testing.assert_allclose(seen["fisher"], fisher)
    np.testing.assert_allclose(seen["bias"], bias)
    assert seen["prior_terms"] == prior_terms
    assert seen["prior_bounds"] == prior_bounds
    assert seen["logprior"] is lp


def test_logposterior_dali_delegates_uses_self_theta0_and_forwards_priors_and_convention(monkeypatch):
    """Tests that ForecastKit.logposterior_dali delegates and forwards priors and convention."""
    seen: dict[str, object] = {}

    def fake_logposterior_dali(
        *,
        theta,
        theta0,
        dali,
        bias,
        forecast_order=2,
        prior_terms=None,
        prior_bounds=None,
        logprior=None,
    ):
        """Mock logposterior_dali that records inputs and returns fixed output."""
        seen["theta"] = np.asarray(theta)
        seen["theta0"] = np.asarray(theta0)
        seen["dali"] = dali
        seen["bias"] = bias
        seen["forecast_order"] = forecast_order
        seen["prior_terms"] = prior_terms
        seen["prior_bounds"] = prior_bounds
        seen["logprior"] = logprior
        return -7.0

    monkeypatch.setattr(
        "derivkit.forecast_kit.build_logposterior_dali",
        fake_logposterior_dali,
        raising=True,
    )

    theta0 = np.array([0.1, -0.2])
    fk = ForecastKit(function=None, theta0=theta0, cov=np.eye(1))

    theta = np.array([0.3, 0.4])

    prior_terms = [{"kind": "hard_bounds", "bounds": [(None, None), (-1.0, 1.0)]}]

    dali = _make_fake_dali(2, forecast_order=4)
    bias = np.eye(2)

    out = fk.logposterior_dali(
        theta=theta,
        dali=dali,
        bias=bias,
        forecast_order=4,
        prior_terms=prior_terms,
        prior_bounds=None,
        logprior=None,
    )

    assert out == -7.0
    np.testing.assert_allclose(seen["theta"], theta)
    np.testing.assert_allclose(seen["theta0"], theta0)
    assert seen["dali"] is dali
    assert seen["bias"] is bias
    assert seen["forecast_order"] == 4
    assert seen["prior_terms"] == prior_terms
    assert seen["prior_bounds"] is None
    assert seen["logprior"] is None


def test_negative_logposterior_delegates(monkeypatch):
    """Tests that ForecastKit.negative_logposterior delegates to negative_logposterior."""
    seen: dict[str, object] = {}

    def fake_negative_logposterior(theta, *, logposterior):
        """Mock negative_logposterior that records inputs and returns fixed output."""
        seen["theta"] = np.asarray(theta)
        seen["logposterior"] = logposterior
        return 12.5

    monkeypatch.setattr(
        "derivkit.forecast_kit.build_negative_logposterior",
        fake_negative_logposterior,
        raising=True,
    )

    fk = ForecastKit(function=None, theta0=np.array([0.0, 1.0]), cov=np.eye(1))

    def logpost(_theta):
        return -1.0

    theta = np.array([0.2, 0.3])
    out = fk.negative_logposterior(theta, logposterior=logpost)

    assert out == 12.5
    np.testing.assert_allclose(seen["theta"], theta)
    assert seen["logposterior"] is logpost


def test_laplace_hessian_delegates_uses_self_theta0_and_forwards_kwargs(monkeypatch):
    """Tests that ForecastKit.laplace_hessian delegates, uses self.theta0, and forwards kwargs."""
    seen: dict[str, object] = {}

    def fake_laplace_hessian(
        *,
        neg_logposterior,
        theta_map,
        method=None,
        n_workers=1,
        dk_kwargs=None,
    ):
        seen["neg_logposterior"] = neg_logposterior
        seen["theta_map"] = np.asarray(theta_map)
        seen["method"] = method
        seen["n_workers"] = n_workers
        seen["dk_kwargs"] = {} if dk_kwargs is None else dict(dk_kwargs)
        return np.eye(2)

    monkeypatch.setattr(
        "derivkit.forecast_kit.build_laplace_hessian",
        fake_laplace_hessian,
        raising=True,
    )

    theta0 = np.array([0.1, -0.2])
    fk = ForecastKit(function=None, theta0=theta0, cov=np.eye(1))

    def neglogpost(_theta):
        """Mock logposterior that returns fixed output."""
        return 0.0

    out = fk.laplace_hessian(
        neg_logposterior=neglogpost,
        theta_map=None,
        method="finite",
        n_workers=3,
        stepsize=1e-4,
    )

    np.testing.assert_allclose(out, np.eye(2))
    assert seen["neg_logposterior"] is neglogpost
    np.testing.assert_allclose(seen["theta_map"], theta0)
    assert seen["method"] == "finite"
    assert seen["n_workers"] == 3
    assert seen["dk_kwargs"]["stepsize"] == 1e-4


def test_laplace_hessian_delegates_uses_theta_map_override(monkeypatch):
    """Tests that ForecastKit.laplace_hessian uses theta_map when provided."""
    seen: dict[str, object] = {}

    def fake_laplace_hessian(*, theta_map, **_kwargs):
        """Mock laplace_hessian that records theta_map and returns fixed output."""
        seen["theta_map"] = np.asarray(theta_map)
        return np.eye(1)

    monkeypatch.setattr(
        "derivkit.forecast_kit.build_laplace_hessian",
        fake_laplace_hessian,
        raising=True,
    )

    fk = ForecastKit(function=None, theta0=np.array([0.1, -0.2]), cov=np.eye(1))

    def neglogpost(_theta):
        """Mock logposterior that returns fixed output."""
        return 0.0

    theta_map = np.array([9.0, 8.0])
    fk.laplace_hessian(neg_logposterior=neglogpost, theta_map=theta_map)

    np.testing.assert_allclose(seen["theta_map"], theta_map)


def test_laplace_covariance_delegates(monkeypatch):
    """Tests that ForecastKit.laplace_covariance delegates to laplace_covariance."""
    seen: dict[str, object] = {}

    def fake_laplace_covariance(hessian, *, rcond=1e-12):
        """Mock laplace_covariance that records inputs and returns fixed output."""
        seen["hessian"] = np.asarray(hessian)
        seen["rcond"] = rcond
        return np.full((2, 2), 3.0)

    monkeypatch.setattr(
        "derivkit.forecast_kit.build_laplace_covariance",
        fake_laplace_covariance,
        raising=True,
    )

    fk = ForecastKit(function=None, theta0=np.array([0.0]), cov=np.eye(1))

    hess = np.eye(2)
    out = fk.laplace_covariance(hessian=hess, rcond=1e-9)

    np.testing.assert_allclose(out, np.full((2, 2), 3.0))
    np.testing.assert_allclose(seen["hessian"], hess)
    assert seen["rcond"] == 1e-9


def test_laplace_approximation_delegates_uses_self_theta0_and_forwards_kwargs(monkeypatch):
    """Tests that ForecastKit.laplace_approximation delegates, uses self.theta0, and forwards kwargs."""
    seen: dict[str, object] = {}

    def fake_laplace_approximation(
            *,
            neg_logposterior,
            theta_map,
            method=None,
            n_workers=1,
            ensure_spd=True,
            rcond=1e-12,
            dk_kwargs=None,
    ):
        """Mock laplace_approximation that records inputs and returns fixed output."""
        seen["neg_logposterior"] = neg_logposterior
        seen["theta_map"] = np.asarray(theta_map)
        seen["method"] = method
        seen["n_workers"] = n_workers
        seen["ensure_spd"] = ensure_spd
        seen["rcond"] = rcond
        seen["dk_kwargs"] = {} if dk_kwargs is None else dict(dk_kwargs)
        return {"ok": True}

    monkeypatch.setattr(
        "derivkit.forecast_kit.build_laplace_approximation",
        fake_laplace_approximation,
        raising=True,
    )

    theta0 = np.array([0.1, -0.2])
    fk = ForecastKit(function=None, theta0=theta0, cov=np.eye(1))

    def neglogpost(_theta):
        return 0.0

    out = fk.laplace_approximation(
        neg_logposterior=neglogpost,
        theta_map=None,
        method="finite",
        n_workers=4,
        ensure_spd=False,
        rcond=1e-9,
        stepsize=1e-4,
    )

    assert out == {"ok": True}
    assert seen["neg_logposterior"] is neglogpost
    np.testing.assert_allclose(seen["theta_map"], theta0)
    assert seen["method"] == "finite"
    assert seen["n_workers"] == 4
    assert seen["ensure_spd"] is False
    assert seen["rcond"] == 1e-9
    assert seen["dk_kwargs"]["stepsize"] == 1e-4


def test_laplace_approximation_delegates_uses_theta_map_override(monkeypatch):
    """Tests that ForecastKit.laplace_approximation uses theta_map when provided."""
    seen: dict[str, object] = {}

    def fake_laplace_approximation(*, theta_map, **_kwargs):
        """Mock laplace_approximation that records theta_map and returns fixed output."""
        seen["theta_map"] = np.asarray(theta_map)
        return {"ok": True}

    monkeypatch.setattr(
        "derivkit.forecast_kit.build_laplace_approximation",
        fake_laplace_approximation,
        raising=True,
    )

    fk = ForecastKit(function=None, theta0=np.array([0.1, -0.2]), cov=np.eye(1))

    def neglogpost(_theta):
        return 0.0

    theta_map = np.array([7.0, 6.0])
    fk.laplace_approximation(neg_logposterior=neglogpost, theta_map=theta_map)

    np.testing.assert_allclose(seen["theta_map"], theta_map)


def test_fisher_to_getdist_gaussiannd_delegates_uses_self_theta0(monkeypatch):
    """Tests that ForecastKit.fisher_to_getdist_gaussiannd delegates and uses self.theta0."""
    seen: dict[str, object] = {}

    def fake_fisher_to_getdist_gaussiannd(theta0, fisher, *, names=None, labels=None, **kwargs):
        """Mock fisher_to_getdist_gaussiannd that records inputs and returns sentinel."""
        seen["theta0"] = np.asarray(theta0)
        seen["fisher"] = np.asarray(fisher)
        seen["names"] = names
        seen["labels"] = labels
        seen["kwargs"] = kwargs
        return object()

    monkeypatch.setattr(
        "derivkit.forecast_kit.fisher_to_getdist_gaussiannd",
        fake_fisher_to_getdist_gaussiannd,
        raising=True,
    )

    theta0 = np.array([0.1, -0.2])
    fk = ForecastKit(function=None, theta0=theta0, cov=np.eye(1))

    fisher = np.eye(2)
    names = ["a", "b"]
    labels = [r"a", r"b"]

    out = fk.getdist_fisher_gaussian(
        fisher=fisher,
        names=names,
        labels=labels,
        label="mylabel",
        rcond=1e-9,
    )

    assert out is not None
    np.testing.assert_allclose(seen["theta0"], theta0)
    np.testing.assert_allclose(seen["fisher"], fisher)
    assert seen["names"] == names
    assert seen["labels"] == labels
    assert seen["kwargs"]["label"] == "mylabel"
    assert seen["kwargs"]["rcond"] == 1e-9


def test_fisher_to_getdist_samples_delegates_uses_self_theta0(monkeypatch):
    """Tests that ForecastKit.fisher_to_getdist_samples delegates and uses self.theta0."""
    seen: dict[str, object] = {}

    def fake_fisher_to_getdist_samples(theta0, fisher, *, names, labels, **kwargs):
        """Mock fisher_to_getdist_samples that records inputs and returns sentinel."""
        seen["theta0"] = np.asarray(theta0)
        seen["fisher"] = np.asarray(fisher)
        seen["names"] = list(names)
        seen["labels"] = list(labels)
        seen["kwargs"] = kwargs
        return object()

    monkeypatch.setattr(
        "derivkit.forecast_kit.fisher_to_getdist_samples",
        fake_fisher_to_getdist_samples,
        raising=True,
    )

    theta0 = np.array([0.1, -0.2])
    fk = ForecastKit(function=None, theta0=theta0, cov=np.eye(1))

    fisher = np.eye(2)
    names = ["a", "b"]
    labels = [r"a", r"b"]

    out = fk.getdist_fisher_samples(
        fisher=fisher,
        names=names,
        labels=labels,
        n_samples=123,
        seed=7,
        kernel_scale=2.0,
    )

    assert out is not None
    np.testing.assert_allclose(seen["theta0"], theta0)
    np.testing.assert_allclose(seen["fisher"], fisher)
    assert seen["names"] == names
    assert seen["labels"] == labels
    assert seen["kwargs"]["n_samples"] == 123
    assert seen["kwargs"]["seed"] == 7
    assert seen["kwargs"]["kernel_scale"] == 2.0


def test_dali_to_getdist_importance_delegates_uses_self_theta0(monkeypatch):
    """Tests that ForecastKit.dali_to_getdist_importance delegates and uses self.theta0."""
    seen: dict[str, object] = {}

    def fake_dali_to_getdist_importance(theta0, dali, *, bias, names, labels, **kwargs):
        """Mock dali_to_getdist_importance that records inputs and returns sentinel."""
        seen["theta0"] = np.asarray(theta0)
        seen["dali"] = dali
        seen["bias"] = bias
        seen["names"] = list(names)
        seen["labels"] = list(labels)
        seen["kwargs"] = kwargs
        return object()

    monkeypatch.setattr(
        "derivkit.forecast_kit.dali_to_getdist_importance",
        fake_dali_to_getdist_importance,
        raising=True,
    )

    theta0 = np.array([0.1, -0.2])
    fk = ForecastKit(function=None, theta0=theta0, cov=np.eye(1))

    names = ["a", "b"]
    labels = [r"a", r"b"]

    dali = _make_fake_dali(2, forecast_order=4)
    bias = np.eye(2)

    out = fk.getdist_dali_importance(
        dali=dali,
        bias=bias,
        names=names,
        labels=labels,
        forecast_order=4,
        n_samples=1000,
        seed=11,
    )

    assert out is not None
    np.testing.assert_allclose(seen["theta0"], theta0)
    assert seen["dali"] is dali
    assert seen["bias"] is bias
    assert seen["names"] == names
    assert seen["labels"] == labels
    assert seen["kwargs"]["forecast_order"] == 4
    assert seen["kwargs"]["n_samples"] == 1000
    assert seen["kwargs"]["seed"] == 11


def test_dali_to_getdist_emcee_delegates_uses_self_theta0(monkeypatch):
    """Tests that ForecastKit.dali_to_getdist_emcee delegates and uses self.theta0."""
    seen: dict[str, object] = {}

    def fake_dali_to_getdist_emcee(
        theta0,
        dali,
        bias,
        *,
        names,
        labels,
        **kwargs,
    ):
        """Mock dali_to_getdist_emcee that records inputs and returns sentinel."""
        seen["theta0"] = np.asarray(theta0)
        seen["dali"] = dali
        seen["bias"] = bias
        seen["names"] = list(names)
        seen["labels"] = list(labels)
        seen["kwargs"] = kwargs
        return object()

    monkeypatch.setattr(
        "derivkit.forecast_kit.dali_to_getdist_emcee",
        fake_dali_to_getdist_emcee,
        raising=True,
    )

    theta0 = np.array([0.1, -0.2])
    fk = ForecastKit(function=None, theta0=theta0, cov=np.eye(1))

    names = ["a", "b"]
    labels = [r"a", r"b"]

    dali = _make_fake_dali(2, forecast_order=4)
    bias = np.eye(2)

    out = fk.getdist_dali_emcee(
        dali=dali,
        bias=bias,
        names=names,
        labels=labels,
        forecast_order=4,
        n_steps=50,
        burn=10,
        thin=2,
        n_walkers=16,
        init_scale=1e-2,
        seed=5,
    )

    assert out is not None
    np.testing.assert_allclose(seen["theta0"], theta0)
    assert seen["dali"] is dali
    assert seen["bias"] is bias
    assert seen["names"] == names
    assert seen["labels"] == labels
    assert seen["kwargs"]["forecast_order"] == 4
    assert seen["kwargs"]["n_steps"] == 50
    assert seen["kwargs"]["burn"] == 10
    assert seen["kwargs"]["thin"] == 2
    assert seen["kwargs"]["n_walkers"] == 16
    assert seen["kwargs"]["init_scale"] == 1e-2
    assert seen["kwargs"]["seed"] == 5


def test_forecastkit_use_input_cache_adds_cache_api():
    """Tests that use_input_cache=True wraps the model with a cache API."""
    def model(theta):
        """Mock model that returns theta."""
        return np.asarray(theta, dtype=float)

    fk = ForecastKit(
        function=model,
        theta0=np.array([0.1, -0.2]),
        cov=np.eye(2),
        use_input_cache=True,
        cache_number_decimal_places=14,
        cache_maxsize=128,
    )

    assert callable(fk.function)

    # cache API should exist on the wrapped function
    assert hasattr(fk.function, "cache_info")
    assert hasattr(fk.function, "cache_clear")

    cache_info = getattr(fk.function, "cache_info")
    cache_clear = getattr(fk.function, "cache_clear")

    assert callable(cache_info)
    assert callable(cache_clear)

    info = cache_info()
    assert hasattr(info, "hits")
    assert hasattr(info, "misses")
    assert hasattr(info, "maxsize")
    assert hasattr(info, "currsize")
    assert getattr(info, "maxsize") == 128


def test_forecastkit_use_input_cache_caches_model_calls_without_breaking_fisher(monkeypatch):
    """Tests that use_input_cache=True prevents repeated model evaluation during fisher()."""
    calls = {"n": 0}

    def model(theta):
        """Mock model that increments a counter and returns theta."""
        calls["n"] += 1
        return np.asarray(theta, dtype=float)

    # Capture the function ForecastKit passes into build_fisher_matrix,
    # then call it multiple times with the same theta to verify caching.
    seen = {"function": None}

    def fake_build_fisher_matrix(*, function, theta0, cov, method=None, n_workers=1, **dk_kwargs):
        """Mock fisher builder that exercises the passed function repeatedly."""
        seen["function"] = function

        theta = np.asarray(theta0, dtype=float)

        y1 = function(theta)
        y2 = function(theta)
        y3 = function(theta)

        np.testing.assert_allclose(y1, y2)
        np.testing.assert_allclose(y2, y3)

        p = len(theta)
        return np.eye(p)

    monkeypatch.setattr(
        "derivkit.forecast_kit.build_fisher_matrix",
        fake_build_fisher_matrix,
        raising=True,
    )

    fk = ForecastKit(
        function=model,
        theta0=np.array([0.1, -0.2]),
        cov=np.eye(2),
        use_input_cache=True,
        cache_number_decimal_places=14,
        cache_maxsize=128,
    )

    out = fk.fisher(method="finite", n_workers=1)
    assert out.shape == (2, 2)

    # Without caching, the above would call model 3 times.
    assert calls["n"] == 1

    # And the wrapped function should report hits/misses consistent with caching.
    assert seen["function"] is not None
    assert hasattr(seen["function"], "cache_info")
    info = getattr(seen["function"], "cache_info")()

    assert getattr(info, "misses") == 1
    assert getattr(info, "hits") == 2


def test_forecastkit_use_input_cache_false_does_not_cache_model_calls(monkeypatch):
    """Tests that use_input_cache=False leaves the model uncached during fisher()."""
    calls = {"n": 0}

    def model(theta):
        """Mock model that increments a counter and returns theta."""
        calls["n"] += 1
        return np.asarray(theta, dtype=float)

    def fake_build_fisher_matrix(*, function, theta0, cov, **_kwargs):
        """Mock fisher builder that calls the passed function repeatedly."""
        theta = np.asarray(theta0, dtype=float)
        function(theta)
        function(theta)
        function(theta)
        return np.eye(len(theta))

    monkeypatch.setattr(
        "derivkit.forecast_kit.build_fisher_matrix",
        fake_build_fisher_matrix,
        raising=True,
    )

    fk = ForecastKit(
        function=model,
        theta0=np.array([0.1, -0.2]),
        cov=np.eye(2),
        use_input_cache=False,
    )

    _ = fk.fisher(method="finite", n_workers=1)

    # With caching off, we really evaluate 3 times.
    assert calls["n"] == 3


def test_xy_fisher_delegates(monkeypatch):
    """Tests that ForecastKit.xy_fisher delegates to build_xy_gaussian_fisher_matrix."""
    seen: dict[str, object] = {}

    def fake_build_xy_gaussian_fisher_matrix(
        *,
        theta0,
        x0,
        mu_xy,
        cov,
        method=None,
        n_workers=1,
        rcond=1e-12,
        symmetrize_dcov=True,
        **dk_kwargs,
    ):
        seen["theta0"] = np.asarray(theta0)
        seen["x0"] = np.asarray(x0)
        seen["mu_xy"] = mu_xy
        seen["cov"] = np.asarray(cov)
        seen["method"] = method
        seen["n_workers"] = n_workers
        seen["rcond"] = rcond
        seen["symmetrize_dcov"] = symmetrize_dcov
        seen["dk_kwargs"] = dk_kwargs
        return np.full((2, 2), 7.0)

    monkeypatch.setattr(
        "derivkit.forecast_kit.build_xy_gaussian_fisher_matrix",
        fake_build_xy_gaussian_fisher_matrix,
        raising=True,
    )

    def mu_xy(x, theta):
        return np.array([x[0] + theta[0], x[0] - theta[0]], dtype=float)

    theta0 = np.array([0.1, -0.2])
    cyy = np.eye(2)

    # x has length 1, y has length 2 -> stacked cov is (3, 3)
    x0 = np.array([0.7])
    cxx = np.array([[0.06]])
    cxy = np.array([[0.01, -0.02]])
    top = np.hstack([cxx, cxy])
    bot = np.hstack([cxy.T, cyy])
    cov_xy = np.vstack([top, bot])

    fk = ForecastKit(function=None, theta0=theta0, cov=cyy, use_input_cache=False)

    out = fk.xy_fisher(
        x0=x0,
        mu_xy=mu_xy,
        cov_xy=cov_xy,
        method="finite",
        n_workers=3,
        rcond=1e-9,
        symmetrize_dcov=False,
        stepsize=1e-4,
    )

    np.testing.assert_allclose(out, np.full((2, 2), 7.0))

    np.testing.assert_allclose(seen["theta0"], theta0)
    np.testing.assert_allclose(seen["x0"], x0)
    assert seen["mu_xy"] is mu_xy
    np.testing.assert_allclose(seen["cov"], cov_xy)
    assert seen["method"] == "finite"
    assert seen["n_workers"] == 3
    assert seen["rcond"] == 1e-9
    assert seen["symmetrize_dcov"] is False
    assert seen["dk_kwargs"]["stepsize"] == 1e-4


def _make_concurrency_probe(*, sleep_s: float = 0.03):
    """Returns (fn, get_max_active) to measure peak concurrent executions with a sleep delay."""
    state_lock = threading.Lock()
    state = {"active": 0, "max_active": 0}

    def fn(x):
        """Sleeps briefly and tracks concurrent entries before returning sum of squares."""
        x = np.asarray(x, dtype=float)

        with state_lock:
            state["active"] += 1
            state["max_active"] = max(state["max_active"], state["active"])

        time.sleep(sleep_s)

        with state_lock:
            state["active"] -= 1

        return float(np.sum(x**2))

    def get_max_active():
        """Returns the maximum number of overlapping fn calls observed."""
        with state_lock:
            return int(state["max_active"])

    return fn, get_max_active


def _run_concurrent_calls(callable_, *, n_threads: int = 40):
    """Runs callable_ concurrently from many threads and waits for completion."""
    start = threading.Barrier(n_threads + 1)

    def worker():
        start.wait()
        callable_([1.0, 2.0, 3.0])

    threads = [threading.Thread(target=worker) for _ in range(n_threads)]
    for t in threads:
        t.start()

    start.wait()  # release all workers
    for t in threads:
        t.join()


def test_thread_safe_serializes_forecastkit_function_calls():
    """Tests that thread_safe=True serializes concurrent calls to fk.function."""
    fn, get_max_active = _make_concurrency_probe(sleep_s=0.03)

    fk = ForecastKit(
        function=fn,
        theta0=np.array([0.0, 1.0]),
        cov=np.eye(2),
        use_input_cache=False,
        thread_safe=True,
    )

    _run_concurrent_calls(fk.function, n_threads=50)
    assert get_max_active() == 1


def test_thread_unsafe_allows_overlapping_forecastkit_function_calls():
    """Tests that thread_safe=False allows overlapping calls to fk.function."""
    fn, get_max_active = _make_concurrency_probe(sleep_s=0.03)

    fk = ForecastKit(
        function=fn,
        theta0=np.array([0.0, 1.0]),
        cov=np.eye(2),
        use_input_cache=False,
        thread_safe=False,
    )

    _run_concurrent_calls(fk.function, n_threads=50)
    assert get_max_active() > 1


def test_thread_safe_uses_provided_lock(monkeypatch):
    """Tests that thread_safe=True forwards thread_lock into wrap_with_lock."""
    lock = threading.RLock()
    called = {}

    def fake_wrap_with_lock(func, lock=None):
        called["func"] = func
        called["lock"] = lock

        def wrapped(x):
            return func(x)

        return wrapped

    monkeypatch.setattr(
        "derivkit.forecast_kit.wrap_with_lock",
        fake_wrap_with_lock,
        raising=True,
    )

    _ = ForecastKit(
        function=lambda x: np.asarray(x, dtype=float),
        theta0=np.array([0.0]),
        cov=np.eye(1),
        use_input_cache=False,
        thread_safe=True,
        thread_lock=lock,
    )

    assert called["func"] is not None
    assert called["lock"] is lock


@pytest.mark.parametrize("forecast_order", [2, 3, 4])
def test_dali_higher_order_smoke(forecast_order):
    """Tests higher-order DALI forecasts through the ForecastKit API."""
    def model(theta):
        """Smooth model for higher-order DALI tests."""
        theta = np.asarray(theta, dtype=float)
        return np.array([np.exp(theta[0])])

    fk = ForecastKit(
        function=model,
        theta0=np.array([0.0]),
        cov=np.eye(1),
        use_input_cache=False,
    )

    dali = fk.dali(
        forecast_order=forecast_order,
        method="finite",
        n_workers=1,
    )

    assert set(dali) == set(range(1, forecast_order + 1))

    for order, tensors in dali.items():
        assert len(tensors) == order
        assert all(np.isfinite(tensor).all() for tensor in tensors)


def test_gaussian_fisher_fixed_covariance_derivatives():
    """Tests that Gaussian Fisher returns derivatives for fixed covariance."""
    fk = ForecastKit(
        function=lambda theta: 2.0 * theta,
        theta0=np.array([0.0]),
        cov=np.eye(1),
    )

    fisher, derivatives = fk.gaussian_fisher(
        method="finite",
        return_derivatives=True,
    )

    np.testing.assert_allclose(fisher, [[4.0]])
    np.testing.assert_allclose(derivatives["mean"], [[2.0]])
    assert derivatives["covariance"] is None


def test_gaussian_fisher_covariance_only():
    """Tests that Gaussian Fisher supports covariance-only inference."""
    fk = ForecastKit(
        function=None,
        theta0=np.array([0.0]),
        cov=lambda theta: np.array([[np.exp(theta[0])]]),
    )

    fisher, derivatives = fk.gaussian_fisher(
        method="finite",
        return_derivatives=True,
    )

    np.testing.assert_allclose(fisher, [[0.5]], rtol=1e-5)
    np.testing.assert_allclose(
        derivatives["covariance"],
        [[[1.0]]],
        rtol=1e-5,
    )
    assert derivatives["mean"] is None


def test_gaussian_fisher_matches_standard_fisher():
    """Tests that Gaussian Fisher reduces to standard Fisher for fixed covariance."""
    fk = ForecastKit(
        function=lambda theta: np.array([
            theta[0] + 2.0 * theta[1],
            3.0 * theta[0] - theta[1],
        ]),
        theta0=np.array([0.1, -0.2]),
        cov=np.array([
            [2.0, 0.3],
            [0.3, 1.0],
        ]),
    )

    fisher = fk.fisher(method="finite")
    gaussian = fk.gaussian_fisher(method="finite")

    np.testing.assert_allclose(gaussian, fisher)
