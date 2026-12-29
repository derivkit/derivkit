"""Tests for intermediate derivative reuse."""

from importlib import import_module
from unittest.mock import patch

import numpy as np
import pytest

from derivkit import CalculusKit


@pytest.mark.parametrize("order", [3, 4])
def test_intermediate_reuse_reduces_computations(order):
    """Tests that intermediate reuse reduces computations without changing results."""
    module = import_module("derivkit.calculus.hyper_hessian")
    theta0 = np.array([0.2, 0.5, 0.8])

    def model(theta):
        return np.exp(np.sum(theta**2))

    def no_cache(*args, **kwargs):
        return lambda function: function

    with (
        patch.object(module, "lru_cache", no_cache),
        patch.object(
            module,
            "_higher_derivative_entry",
            wraps=module._higher_derivative_entry,
        ) as tracked,
    ):
        reference = CalculusKit(model, theta0).hyper_hessian(
            order=order,
        )
        original_calls = tracked.call_count

    with patch.object(
        module,
        "_higher_derivative_entry",
        wraps=module._higher_derivative_entry,
    ) as tracked:
        result = CalculusKit(model, theta0).hyper_hessian(
            order=order,
        )
        optimized_calls = tracked.call_count

    np.testing.assert_array_equal(result, reference)
    assert optimized_calls < original_calls


@pytest.mark.parametrize("method", [None, "finite", "adaptive"])
def test_intermediate_reuse_parallel_agreement(method):
    """Tests that intermediate reuse preserves serial and parallel agreement."""
    theta0 = np.array([0.2, 0.5, 0.8])

    def model(theta):
        x, y, z = theta
        return np.array([x**2 * y * z, x * y**2 * z])

    kit = CalculusKit(model, theta0)

    serial = kit.hyper_hessian(
        order=3,
        method=method,
        n_workers=1,
    )
    parallel = kit.hyper_hessian(
        order=3,
        method=method,
        n_workers=2,
    )

    np.testing.assert_allclose(
        parallel, serial, rtol=1e-10, atol=1e-12,
    )


def test_intermediate_reuse_isolation():
    """Tests that intermediate derivatives are not reused across calculations."""
    theta0 = np.array([0.2, 0.5, 0.8])
    amplitude = 1.0

    def model(theta):
        x, y, z = theta
        return amplitude * x * y * z

    first = CalculusKit(model, theta0).hyper_hessian(order=3)

    amplitude = 2.0
    second = CalculusKit(model, theta0).hyper_hessian(order=3)

    np.testing.assert_allclose(second, 2.0 * first, atol=1e-8)


def test_intermediate_reuse_respects_cache_opt_out():
    """Tests that disabling caching also disables intermediate derivative reuse."""
    module = import_module("derivkit.calculus.hyper_hessian")
    theta0 = np.array([0.2, 0.5, 0.8])

    def model(theta):
        return np.exp(np.sum(theta**2))

    with patch.object(module, "lru_cache") as cache:
        result = module.build_hyper_hessian(
            model,
            theta0,
            order=3,
            dk_init_kwargs={"use_input_cache": False},
        )

    cache.assert_not_called()

    reference = module.build_hyper_hessian(
        model,
        theta0,
        order=3,
    )

    np.testing.assert_array_equal(result, reference)
