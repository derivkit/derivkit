"""Tests for local polynomial configuration forwarding."""

import numpy as np
import pytest

from derivkit import CalculusKit, DerivativeKit, ForecastKit, LocalPolyConfig
from derivkit.derivatives.local_polynomial_derivative.local_polynomial_derivative import (
    LocalPolynomialDerivative,
)


@pytest.fixture
def config(monkeypatch):
    """Returns a restricted configuration and verifies engine forwarding."""
    configuration = LocalPolyConfig(
        rel_steps=tuple(np.linspace(0.001, 0.008, 10)),
    )
    original_init = LocalPolynomialDerivative.__init__
    received = []

    def checked_init(self, *args, **kwargs):
        """Verifies that the engine receives the supplied configuration."""
        assert kwargs.get("config") is configuration
        original_init(self, *args, **kwargs)
        assert self.config is configuration
        received.append(self.config)

    monkeypatch.setattr(
        LocalPolynomialDerivative, "__init__", checked_init,
    )

    yield configuration

    assert received


@pytest.fixture
def restricted_model():
    """Returns a polynomial model with a restricted validity domain."""
    def model(theta):
        """Evaluates the polynomial within its validity domain."""
        theta = np.asarray(theta)
        if np.any(np.abs(theta - 1.0) > 0.01):
            raise ValueError("Outside model validity domain.")

        return theta**3

    return model


@pytest.mark.parametrize(
    "method", [None, "local_polynomial", "polyfit", "lp"],
)
def test_derivative_config_forwarding(method, config, restricted_model):
    """Tests that DerivativeKit respects the configured sampling domain."""
    kit = DerivativeKit(restricted_model, 1.0)

    result = kit.differentiate(method=method, config=config)

    np.testing.assert_allclose(result, 3.0, rtol=1e-6)


@pytest.mark.parametrize(
    "method", [None, "local_polynomial", "polyfit", "lp"],
)
def test_calculus_config_forwarding(method, config, restricted_model):
    """Tests that CalculusKit respects the configured sampling domain."""
    kit = CalculusKit(restricted_model, [1.0])

    result = kit.jacobian(method=method, config=config)

    np.testing.assert_allclose(result, [[3.0]], rtol=1e-6)


@pytest.mark.parametrize(
    "method", [None, "local_polynomial", "polyfit", "lp"],
)
def test_forecast_config_forwarding(method, config, restricted_model):
    """Tests that ForecastKit respects the configured sampling domain."""
    kit = ForecastKit(
        function=restricted_model,
        theta0=np.array([1.0]),
        cov=np.eye(1),
    )

    result = kit.fisher(method=method, config=config)

    np.testing.assert_allclose(result, [[9.0]], rtol=1e-6)


def test_multiple_expansion_points(config):
    """Tests that configuration is applied at every expansion point."""
    points = np.array([0.5, 1.0, 2.0])
    kit = DerivativeKit(lambda x: x**3, points)

    result = kit.differentiate(config=config)

    np.testing.assert_allclose(result, 3.0 * points**2, rtol=1e-6)


@pytest.fixture
def restricted_mixed_model():
    """Returns a restricted model with nonzero mixed derivatives."""
    def model(theta):
        """Evaluates the polynomial within its validity domain."""
        theta = np.asarray(theta)
        if np.any(np.abs(theta - 1.0) > 0.025):
            raise ValueError("Outside model validity domain.")

        x, y = theta
        return np.array([x**2 * y**2])

    return model


@pytest.mark.parametrize("n_workers", [1, 2])
@pytest.mark.parametrize("method", [None, "local_polynomial", "polyfit", "lp"])
def test_hessian_config_forwarding(
    method, n_workers, config, restricted_mixed_model,
):
    """Tests that mixed second derivatives respect the configuration."""
    kit = CalculusKit(restricted_mixed_model, [1.0, 1.0])

    result = kit.hessian(
        method=method,
        config=config,
        n_workers=n_workers,
    )

    expected = np.array([[2.0, 4.0], [4.0, 2.0]])

    np.testing.assert_allclose(
        np.squeeze(result), expected, rtol=1e-5, atol=1e-7,
    )


@pytest.mark.parametrize("n_workers", [1, 2])
@pytest.mark.parametrize("method", [None, "local_polynomial", "polyfit", "lp"])
def test_hyper_hessian_config_forwarding(
    method, n_workers, config, restricted_mixed_model,
):
    """Tests that mixed third derivatives respect the configuration."""
    kit = CalculusKit(restricted_mixed_model, [1.0, 1.0])

    result = kit.hyper_hessian(
        method=method,
        config=config,
        n_workers=n_workers,
    )

    expected = np.full((2, 2, 2), 4.0)
    expected[0, 0, 0] = 0.0
    expected[1, 1, 1] = 0.0

    np.testing.assert_allclose(
        np.squeeze(result), expected, rtol=1e-4, atol=1e-5,
    )


@pytest.mark.slow
@pytest.mark.parametrize("n_workers", [1, 2])
@pytest.mark.parametrize("method", [None, "local_polynomial", "polyfit", "lp"])
def test_dali_config_forwarding(
    method, n_workers, config, restricted_mixed_model,
):
    """Tests that DALI respects the configuration through fourth order."""
    kit = ForecastKit(
        function=restricted_mixed_model,
        theta0=np.ones(2),
        cov=np.eye(1),
    )

    tensors, derivatives = kit.dali(
        method=method,
        config=config,
        forecast_order=4,
        n_workers=n_workers,
        return_derivatives=True,
        symmetrize=False,
    )

    expected = {
        1: np.array([2.0, 2.0]),
        2: np.array([[2.0, 4.0], [4.0, 2.0]]),
        3: np.full((2, 2, 2), 4.0),
        4: np.zeros((2, 2, 2, 2)),
    }

    expected[3][0, 0, 0] = 0.0
    expected[3][1, 1, 1] = 0.0

    for index in np.ndindex(2, 2, 2, 2):
        if sum(index) == 2:
            expected[4][index] = 4.0

    assert set(derivatives) == set(tensors) == {1, 2, 3, 4}

    for order in range(1, 5):
        np.testing.assert_allclose(
            derivatives[order],
            expected[order][None, ...],
            rtol=1e-3,
            atol=1e-3,
        )

        assert len(tensors[order]) == order

        for lower_order in range(1, order + 1):
            np.testing.assert_allclose(
                tensors[order][lower_order - 1],
                np.multiply.outer(
                    expected[order],
                    expected[lower_order],
                ),
                rtol=1e-3,
                atol=1e-2,
            )
