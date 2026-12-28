"""Unit tests for LocalPolynomialDerivative."""

from __future__ import annotations

from functools import partial

import numpy as np
import pytest

from derivkit.derivatives.local_polynomial_derivative.local_polynomial_derivative import (
    LocalPolyConfig,
    LocalPolynomialDerivative,
)


def _rel_err(a: float, b: float) -> float:
    """Computes relative error between a and b."""
    d = max(1.0, abs(a), abs(b))
    return abs(a - b) / d


def eval_poly_derivative(k: int, x: float, coeffs, degree: int) -> float:
    """Analytic-like k-th derivative of p(x) = sum_j coeffs[j] x^j at x."""
    val = 0.0
    for j in range(k, degree + 1):
        factor = 1.0
        for m in range(j - k + 1, j + 1):
            factor *= m
        val += coeffs[j] * factor * (x ** (j - k))
    return float(val)


def poly_function(x: float, coeffs, degree: int) -> float:
    """Polynomial with given coefficients."""
    return sum(coeffs[j] * x**j for j in range(degree + 1))


def noisy_edge_sine(x: float, x0: float) -> float:
    """A noisy sine function with perturbations at the edges."""
    val = np.sin(x)
    if abs(x - x0) > 0.1:
        val += 5e-2
    return val


def linear_function(x: float, slope: float = 3.5, intercept: float = -2.0) -> float:
    """Linear function with given slope and intercept."""
    return slope * x + intercept


@pytest.mark.parametrize("degree", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("x0", [-1.3, -0.5, 0.0, 0.7, 1.2])
def test_polynomial_exact_derivatives(degree, x0):
    """Tests that LocalPolynomialDerivative recovers exact derivatives of polynomials."""
    rng = np.random.default_rng(42 + degree)
    coeffs = rng.normal(size=degree + 1)

    f = partial(poly_function, coeffs=coeffs, degree=degree)

    config = LocalPolyConfig(
        rel_steps=(0.01, 0.02, 0.04, 0.08),
        max_degree=degree,
        min_samples=degree + 3,
        center=True,
    )

    for order in range(1, min(5, degree) + 1):
        lp = LocalPolynomialDerivative(f, float(x0), config=config)
        est, diag = lp.differentiate(order=order, degree=degree, diagnostics=True)

        truth = eval_poly_derivative(order, float(x0), coeffs, degree)
        err = _rel_err(float(est), truth)

        # With exact polynomial and sufficient degree, expect near machine precision.
        assert err < 1e-8, (
            f"poly deg={degree}, order={order}, x0={x0}: "
            f"est={est}, truth={truth}, err={err}, diag={diag}"
        )
        assert diag["ok"], f"Expected ok=True on exact polynomial fit, got diag={diag}"


@pytest.mark.parametrize(
    "name,f,df2,df3",
    [
        (
            "sin",
            np.sin,
            lambda x: -np.sin(x),  # 2nd derivative
            lambda x: -np.cos(x),  # 3rd derivative
        ),
        (
            "exp",
            np.exp,
            np.exp,
            np.exp,
        ),
    ],
)


@pytest.mark.parametrize("x0", [-2.0, -0.7, 0.0, 0.5, 1.3, 2.0])
def test_smooth_functions_orders_1_to_3(name, f, df2, df3, x0):
    """LocalPolynomialDerivative should be accurate on smooth functions."""
    config = LocalPolyConfig(
        rel_steps=(0.01, 0.02, 0.04, 0.08),
        max_degree=6,
        min_samples=8,
        center=True,
        tol_rel=1e-2,
    )

    if name == "sin":
        d1_true = np.cos(x0)
    else:
        d1_true = np.exp(x0)

    d2_true = float(df2(x0))
    d3_true = float(df3(x0))

    lp = LocalPolynomialDerivative(f, float(x0), config=config)

    d1, diag1 = lp.differentiate(order=1, diagnostics=True)
    d2, diag2 = lp.differentiate(order=2, diagnostics=True)
    d3, diag3 = lp.differentiate(order=3, diagnostics=True)

    for est, truth, diag, order in [
        (d1, d1_true, diag1, 1),
        (d2, d2_true, diag2, 2),
        (d3, d3_true, diag3, 3),
    ]:
        est = float(est)
        assert np.isfinite(est), f"{name} order {order} @ x0={x0}: non-finite est, diag={diag}"
        err = _rel_err(est, truth)
        # Baseline target: comfortably better than 1e-4
        assert err < 1e-4, (
            f"{name} order {order} @ x0={x0}: est={est}, truth={truth}, "
            f"err={err}, diag={diag}"
        )
        if diag["ok"]:
            # If we claim ok=True, be a bit stricter.
            assert err < 5e-5, (
                f"{name} order {order} @ x0={x0}: ok=True but err={err} too large, diag={diag}"
            )


def test_trimming_shaves_bad_edges():
    """Tests trimming handles bad edge samples without breaking the estimate."""
    config = LocalPolyConfig(
        rel_steps=(0.01, 0.02, 0.04, 0.08, 0.16),
        max_degree=4,
        min_samples=6,
        max_trim=10,
        center=True,
        tol_rel=5e-3,
    )

    x0 = 0.5
    f_noisy = partial(noisy_edge_sine, x0=x0)

    lp = LocalPolynomialDerivative(f_noisy, x0, config=config)
    d1, diag = lp.differentiate(order=1, diagnostics=True)

    g_true = np.cos(x0)
    err = _rel_err(float(d1), g_true)

    assert diag["ok"], f"Expected ok after trimming or stable fit; diag={diag}"
    assert err < 5e-3, f"Trimmed derivative too far from truth: err={err}, diag={diag}"


def test_center_false_matches_center_true_for_linear():
    """Tests that center=False matches center=True on a linear function."""
    x0 = 0.7

    config_center = LocalPolyConfig(
        rel_steps=(0.01, 0.02, 0.04),
        max_degree=3,
        min_samples=5,
        center=True,
    )
    config_nocenter = LocalPolyConfig(
        rel_steps=(0.01, 0.02, 0.04),
        max_degree=3,
        min_samples=5,
        center=False,
    )

    lp_c = LocalPolynomialDerivative(linear_function, x0, config=config_center)
    lp_nc = LocalPolynomialDerivative(linear_function, x0, config=config_nocenter)

    d_c, diag_c = lp_c.differentiate(order=1, diagnostics=True)
    d_nc, diag_nc = lp_nc.differentiate(order=1, diagnostics=True)

    assert _rel_err(float(d_c), 3.5) < 1e-9, f"center=True wrong: {d_c}, diag={diag_c}"
    assert _rel_err(float(d_nc), 3.5) < 1e-9, f"center=False wrong: {d_nc}, diag={diag_nc}"
    assert diag_c["ok"]
    assert diag_nc["ok"]


def test_return_error_on_polynomial_small():
    """Tests that error estimate is small on exact polynomial."""
    degree = 4
    x0 = 0.3
    rng = np.random.default_rng(123)
    coeffs = rng.normal(size=degree + 1)

    f = partial(poly_function, coeffs=coeffs, degree=degree)
    config = LocalPolyConfig(
        rel_steps=(0.01, 0.02, 0.04),
        max_degree=degree,
        min_samples=degree + 3,
        center=True,
    )

    lp = LocalPolynomialDerivative(f, float(x0), config=config)

    est, err = lp.differentiate(order=1, degree=degree, return_error=True)

    truth = eval_poly_derivative(1, float(x0), coeffs, degree)
    rel_est = _rel_err(float(est), truth)

    # Derivative itself is still accurate
    assert rel_est < 1e-8

    # Internal “error” should also be tiny for an exact polynomial
    assert float(err) < 1e-6


def test_return_error_with_diagnostics_triplet():
    """Tests that return_error=True with diagnostics=True returns a triplet."""
    x0 = 0.5
    lp = LocalPolynomialDerivative(linear_function, float(x0))

    out = lp.differentiate(order=1, return_error=True, diagnostics=True)

    # Expect (deriv, err, diag)
    assert isinstance(out, tuple)
    assert len(out) == 3

    deriv, err, diag = out

    assert np.isfinite(float(deriv))
    assert np.isfinite(float(err))
    assert isinstance(diag, dict)
    assert "fit_type" in diag
    assert "n_workers" in diag


@pytest.mark.parametrize("order", [1, 2, 3])
def test_uncentered_polynomial_derivatives(order):
    """Tests that uncentered derivatives are evaluated at the expansion point."""
    x0 = 0.7
    coeffs = [2.0, 3.0, 4.0, 5.0]

    config = LocalPolyConfig(
        center=False,
        min_samples=6,
    )

    f = partial(poly_function, coeffs=coeffs, degree=3)
    lp = LocalPolynomialDerivative(f, x0, config=config)

    deriv, diag = lp.differentiate(
        order=order,
        degree=3,
        diagnostics=True,
    )

    expected = eval_poly_derivative(order, x0, coeffs, 3)

    np.testing.assert_allclose(deriv, expected, rtol=1e-8)
    assert diag["fit_type"] == "trimmed"


def test_uncentered_fallback_diagnostics():
    """Tests that fallback diagnostics use the centered polynomial basis."""
    config = LocalPolyConfig(
        center=False,
        min_samples=9,
    )

    x0 = 0.7
    lp = LocalPolynomialDerivative(
        lambda x: 2.0 + 3.0 * x + 4.0 * x**2,
        x0,
        config=config,
    )

    deriv, diag = lp.differentiate(
        order=1,
        degree=2,
        diagnostics=True,
    )

    np.testing.assert_allclose(deriv, 3.0 + 8.0 * x0)
    assert diag["fit_type"] == "least_squares"
    assert diag["max_rel_err_used"] < 1e-10
    assert diag["center"]
    assert not config.center


def test_default_config_allows_trimmed_fit():
    """Tests that default sampling permits trimmed polynomial regression."""
    lp = LocalPolynomialDerivative(np.exp, 0.5)

    deriv, diag = lp.differentiate(
        order=1,
        diagnostics=True,
    )

    np.testing.assert_allclose(deriv, np.exp(0.5), rtol=1e-6)
    assert diag["n_all"] == 8
    assert diag["ok"]
    assert diag["fit_type"] == "trimmed"


@pytest.mark.parametrize("x0", [1e-5, 1e-3, 0.1, 1.0, 100.0])
@pytest.mark.parametrize("order", [1, 2, 3])
@pytest.mark.parametrize("min_samples", [6, 9])
def test_polynomial_derivatives_across_parameter_scales(
    x0, order, min_samples,
):
    """Tests that polynomial derivatives remain accurate across parameter scales."""
    config = LocalPolyConfig(min_samples=min_samples)

    lp = LocalPolynomialDerivative(
        lambda x: (x / x0)**3,
        x0,
        config=config,
    )

    expected = (3.0, 6.0, 6.0)[order - 1] / x0**order

    deriv = lp.differentiate(order=order, degree=3)

    np.testing.assert_allclose(deriv, expected, rtol=1e-8)


@pytest.mark.parametrize("min_samples", [7, 9])
@pytest.mark.parametrize("order", [1, 2, 3])
def test_derivative_independent_of_return_error(min_samples, order):
    """Tests that requesting errors does not change the derivative."""
    config = LocalPolyConfig(min_samples=min_samples)
    lp = LocalPolynomialDerivative(np.exp, 0.5, config=config)

    deriv, diag = lp.differentiate(
        order=order,
        diagnostics=True,
    )
    deriv_with_error, error, diag_with_error = lp.differentiate(
        order=order,
        return_error=True,
        diagnostics=True,
    )

    np.testing.assert_array_equal(deriv, deriv_with_error)
    assert diag == diag_with_error
    assert np.all(np.isfinite(error))


def test_reuses_successful_untrimmed_fit(monkeypatch):
    """Tests that a successful centered fit is not repeated."""
    config = LocalPolyConfig(min_samples=7)
    lp = LocalPolynomialDerivative(np.exp, 0.5, config=config)

    def unexpected_fit(*args, **kwargs):
        pytest.fail("Redundant least-squares fit.")

    monkeypatch.setattr(
        "derivkit.derivatives.local_polynomial_derivative."
        "local_polynomial_derivative.centered_polyfit_least_squares",
        unexpected_fit,
    )

    deriv, error, diag = lp.differentiate(
        order=1,
        return_error=True,
        diagnostics=True,
    )

    np.testing.assert_allclose(deriv, np.exp(0.5), rtol=1e-6)
    assert error == 0.0
    assert diag["ok"]
    assert diag["fit_type"] == "trimmed"
    assert diag["n_used"] == diag["n_all"]
