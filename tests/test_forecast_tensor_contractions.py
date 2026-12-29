"""Tests for reusable covariance-weighted derivative contractions."""

from unittest.mock import patch

import numpy as np
import pytest

from derivkit.forecasting.forecast_core import get_forecast_tensors
from derivkit.utils.linalg import invert_covariance
from derivkit.utils.tensors import symmetrize_tensor


@pytest.mark.parametrize("covariance_kind", ["dense", "diagonal", "singular"])
@pytest.mark.parametrize("symmetrize", [False, True])
def test_forecast_tensor_contractions(covariance_kind, symmetrize):
    """Tests that reusable contractions agree with direct tensor contractions."""
    rng = np.random.default_rng(42)
    n, p = 5, 3

    if covariance_kind == "dense":
        a = rng.normal(size=(n, n))
        cov = a @ a.T + np.eye(n)
    elif covariance_kind == "diagonal":
        cov = np.diag(np.arange(1, n + 1, dtype=float))
    else:
        cov = np.diag([1.0, 2.0, 3.0, 4.0, 0.0])

    derivatives = {
        order: rng.normal(size=(n,) + (p,) * order)
        for order in range(1, 5)
    }

    invcov = invert_covariance(cov)

    with patch(
        "derivkit.forecasting.forecast_core._get_derivatives",
        side_effect=AssertionError("Derivatives must be reused."),
    ):
        tensors = get_forecast_tensors(
            function=lambda theta: np.zeros(n),
            theta0=np.ones(p),
            cov=cov,
            forecast_order=4,
            derivatives=derivatives,
            symmetrize_dali=symmetrize,
        )

    for m in range(1, 5):
        assert len(tensors[m]) == m

        for k in range(1, m + 1):
            expected = np.empty((p,) * (m + k))

            for index in np.ndindex(expected.shape):
                left_index = index[:m]
                right_index = index[m:]

                expected[index] = sum(
                    derivatives[m][(i,) + left_index]
                    * invcov[i, j]
                    * derivatives[k][(j,) + right_index]
                    for i in range(n)
                    for j in range(n)
                )

            if symmetrize:
                expected = symmetrize_tensor(expected)

            actual = tensors[m][k - 1]

            assert actual.shape == (p,) * (m + k)
            assert actual.dtype == np.float64

            np.testing.assert_allclose(
                actual,
                expected,
                rtol=1e-12,
                atol=1e-12,
            )


@pytest.mark.parametrize(
    "order, shape",
    [
        (1, (3, 5)),
        (1, (5, 4)),
        (2, (5, 9)),
        (2, (5, 3, 4)),
        (3, (5, 3, 9)),
        (4, (5, 3, 3, 9)),
    ],
)
def test_precomputed_derivative_shape_validation(order, shape):
    """Tests that incorrectly shaped precomputed derivatives are rejected."""
    derivatives = {
        k: np.ones((5,) + (3,) * k)
        for k in range(1, order + 1)
    }
    derivatives[order] = np.ones(shape)

    with pytest.raises(ValueError, match=f"Derivative of order {order}"):
        get_forecast_tensors(
            function=lambda theta: np.zeros(5),
            theta0=np.ones(3),
            cov=np.eye(5),
            forecast_order=order,
            derivatives=derivatives,
        )
