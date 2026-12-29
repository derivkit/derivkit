"""Tests for finite-difference stencil coefficient reuse."""

from unittest.mock import patch

import numpy as np
import pytest

from derivkit.derivatives.finite.stencil import (
    _finite_difference_coeffs,
    get_finite_difference_tables,
)


@pytest.mark.parametrize("stepsize", [1e-5, 0.01, 0.1, 1.0])
def test_stencil_coefficient_scaling(stepsize):
    """Tests that rescaled coefficients match directly computed coefficients."""
    offsets, coefficients = get_finite_difference_tables(stepsize)

    for (n, m), values in coefficients.items():
        expected = _finite_difference_coeffs(
            offsets[n], m, stepsize
        )
        np.testing.assert_array_equal(values, expected)


def test_stencil_tables_require_no_solves():
    """Tests that stencil table construction requires no linear solves."""
    with patch("numpy.linalg.solve") as solve:
        get_finite_difference_tables(0.01)
        get_finite_difference_tables(0.02)

    solve.assert_not_called()


def test_stencil_tables_are_independent():
    """Tests that modifying returned tables does not affect subsequent calls."""
    offsets, coefficients = get_finite_difference_tables(0.01)

    offsets[3][0] = 100
    coefficients[(3, 1)][:] = 0.0

    new_offsets, new_coefficients = get_finite_difference_tables(0.01)

    assert new_offsets[3] == [-1, 0, 1]
    np.testing.assert_array_equal(
        new_coefficients[(3, 1)],
        _finite_difference_coeffs([-1, 0, 1], 1, 0.01),
    )
