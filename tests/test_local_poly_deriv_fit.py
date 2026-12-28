"""unit tests for local polynomial derivative fitting utilities."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from derivkit.derivatives.local_polynomial_derivative.fit import (
    centered_polyfit_least_squares,
    design_matrix,
    trimmed_polyfit,
)


class DummyConfig:
    """Minimal config with just the attributes used by the fit utilities."""

    def __init__(
        self,
        *,
        center: bool = True,
        min_samples: int = 3,
        max_trim: int = 5,
        tol_abs: float = 1e-12,
        tol_rel: float = 1e-8,
    ):
        """Initializes DummyConfig with given attributes."""
        self.center = center
        self.min_samples = min_samples
        self.max_trim = max_trim
        self.tol_abs = tol_abs
        self.tol_rel = tol_rel


def test_design_matrix_centered_matches_manual_vandermonde():
    """Tests that design_matrix with centering produces expected results."""
    x0 = 1.0
    xs = np.array([0.5, 1.0, 1.5])
    degree = 2
    cfg = DummyConfig(center=True)

    mat = design_matrix(x0, cfg, xs, degree)

    z = xs - x0
    expected = np.vstack([[1.0, zi, zi**2] for zi in z])

    assert_allclose(mat, expected, atol=0.0, rtol=0.0)


def test_design_matrix_uncentered_uses_raw_coordinates():
    """Tests that design_matrix without centering produces expected results."""
    x0 = 1.0
    xs = np.array([0.5, 1.0, 1.5])
    degree = 2
    cfg = DummyConfig(center=False)

    mat = design_matrix(x0, cfg, xs, degree)

    z = xs
    expected = np.vstack([[1.0, zi, zi**2] for zi in z])

    assert_allclose(mat, expected, atol=0.0, rtol=0.0)


@pytest.mark.parametrize("compute_std", [True, False])
def test_centered_polyfit_least_squares_recovers_scalar_polynomial(compute_std):
    """Tests that centered_polyfit_least_squares recovers known polynomial coefficients."""
    # y = 2 + 3 (x - x0) - (x - x0)^2
    x0 = 0.5
    xs = np.linspace(0.0, 1.0, 10)
    t = xs - x0

    coeff_true = np.array([2.0, 3.0, -1.0])
    ys = coeff_true[0] + coeff_true[1] * t + coeff_true[2] * t**2

    coeffs, used_mask, coeff_std = centered_polyfit_least_squares(
        x0, xs, ys, degree=2, compute_std=compute_std,
    )

    assert used_mask.all()

    # Basic checks on coeff_std (shape + non-negative)
    if compute_std:
        assert coeff_std.shape == coeffs.shape
        assert np.all(coeff_std >= 0.0)
    else:
        assert coeff_std is None
        expected_coeffs, expected_mask, _ = centered_polyfit_least_squares(
            x0, xs, ys, degree=2,
        )
        np.testing.assert_array_equal(coeffs, expected_coeffs)
        np.testing.assert_array_equal(used_mask, expected_mask)

    # One output component -> coeffs[:, 0] should match coeff_true
    assert_allclose(coeffs[:, 0], coeff_true, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("compute_std", [True, False])
def test_centered_polyfit_least_squares_handles_vector_valued_output(compute_std):
    """Tests that centered_polyfit_least_squares works with multi-component outputs."""
    # Component 0: y = x
    # Component 1: y = x^2
    x0 = 0.0
    xs = np.linspace(-1.0, 1.0, 9)
    ys = np.column_stack([xs, xs**2])

    coeffs, used_mask, coeff_std = centered_polyfit_least_squares(
        x0, xs, ys, degree=2, compute_std=compute_std,
    )

    assert used_mask.all()

    if compute_std:
        assert coeff_std.shape == coeffs.shape
        assert np.all(coeff_std >= 0.0)
    else:
        assert coeff_std is None
        expected_coeffs, expected_mask, _ = centered_polyfit_least_squares(
            x0, xs, ys, degree=2,
        )
        np.testing.assert_array_equal(coeffs, expected_coeffs)
        np.testing.assert_array_equal(used_mask, expected_mask)

    # In powers of (x - x0) with x0 = 0:
    # y = x         -> [0, 1, 0]
    # y = x^2       -> [0, 0, 1]
    assert_allclose(coeffs[:, 0], [0.0, 1.0, 0.0], atol=1e-12, rtol=0.0)
    assert_allclose(coeffs[:, 1], [0.0, 0.0, 1.0], atol=1e-12, rtol=0.0)


def _eval_poly(coeffs: np.ndarray, x0: float, xs: np.ndarray, center: bool) -> np.ndarray:
    """Helper: evaluate polynomial with coefficients in powers of (x - x0) or x."""
    xs = np.asarray(xs, dtype=float)
    t = xs - x0 if center else xs
    vander = np.vander(t, N=coeffs.shape[0], increasing=True)
    return vander @ coeffs


def test_trimmed_polyfit_perfect_data_no_trimming():
    """Tests that trimmed_polyfit recovers polynomial on perfect data without trimming."""
    x0 = 0.0
    cfg = DummyConfig(
        center=True,
        min_samples=3,
        max_trim=5,
        tol_abs=1e-12,
        tol_rel=1e-6,
    )

    xs = np.linspace(-1.0, 1.0, 7)
    # y = 1 + 0.5 t + 2 t^2
    true_coeffs = np.array([[1.0], [0.5], [2.0]])
    ys = _eval_poly(true_coeffs, x0, xs, center=True)

    coeffs, used_mask, ok = trimmed_polyfit(x0, cfg, xs, ys, degree=2)

    assert ok
    assert used_mask.all()
    assert coeffs.shape == true_coeffs.shape
    assert_allclose(coeffs, true_coeffs, rtol=1e-10, atol=1e-10)


def test_trimmed_polyfit_trims_noisy_edges_and_recovers_polynomial():
    """Tests that trimmed_polyfit removes outliers at edges and recovers polynomial."""
    x0 = 0.0
    cfg = DummyConfig(
        center=True,
        min_samples=3,
        max_trim=10,
        tol_abs=1e-6,
        tol_rel=1e-3,
    )

    xs = np.linspace(-1.0, 1.0, 9)
    # y = t^2 with t = x - x0
    true_coeffs = np.array([[0.0], [0.0], [1.0]])
    ys = _eval_poly(true_coeffs, x0, xs, center=True)

    # Introduce large outliers at both ends
    ys[0, 0] = 10.0
    ys[-1, 0] = -10.0

    coeffs, used_mask, ok = trimmed_polyfit(x0, cfg, xs, ys, degree=2)

    # Expect edges to be dropped, interior kept
    assert not used_mask[0]
    assert not used_mask[-1]
    assert used_mask[1:-1].all()
    assert ok

    # Recovered polynomial should be close to y = t^2
    assert_allclose(coeffs[:, 0], [0.0, 0.0, 1.0], atol=1e-2, rtol=0.0)


def test_trimmed_polyfit_stops_when_min_samples_prevent_further_trimming():
    """Tests that trimmed_polyfit stops trimming when min_samples reached."""
    x0 = 0.0
    cfg = DummyConfig(
        center=True,
        min_samples=4,
        max_trim=1,  # only one trimming step allowed
        tol_abs=1e-6,
        tol_rel=1e-3,
    )

    xs = np.linspace(-1.0, 1.0, 5)
    # y = t with t = x - x0
    true_coeffs = np.array([[0.0], [1.0]])
    ys = _eval_poly(true_coeffs, x0, xs, center=True)

    # Add a big interior outlier (cannot be shaved away by edge trimming)
    ys[2, 0] = 10.0

    coeffs, used_mask, ok = trimmed_polyfit(x0, cfg, xs, ys, degree=1)

    # We should still have at least min_samples points, but tolerances not satisfied
    assert used_mask.sum() >= cfg.min_samples
    assert not ok
    # Coeffs are not checked here – behaviour is “best effort” under constraints.


def test_trimmed_polyfit_returns_zero_coeffs_if_never_fits():
    """Tests that trimmed_polyfit returns zero coeffs if fitting never succeeds."""
    x0 = 0.0
    cfg = DummyConfig(
        center=True,
        min_samples=10,
        max_trim=0,
        tol_abs=1e-6,
        tol_rel=1e-3,
    )

    xs = np.linspace(-1.0, 1.0, 5)  # fewer than min_samples
    ys = np.ones((xs.size, 1))

    coeffs, used_mask, ok = trimmed_polyfit(x0, cfg, xs, ys, degree=2)

    assert not ok
    assert coeffs.shape == (3, 1)    # degree + 1 rows
    assert np.all(coeffs == 0.0)
    # Mask should still reflect “all points considered”
    assert used_mask.shape == xs.shape
    assert used_mask.all()


def test_centered_polyfit_least_squares_std_small_for_exact_poly():
    """Tests that coeff_std is small when fitting exact polynomial data."""
    x0 = 0.5
    xs = np.linspace(0.0, 1.0, 10)
    t = xs - x0

    coeff_true = np.array([2.0, -1.0, 0.5])
    ys = coeff_true[0] + coeff_true[1] * t + coeff_true[2] * t**2

    coeffs, used_mask, coeff_std = centered_polyfit_least_squares(x0, xs, ys, degree=2)

    assert used_mask.all()
    assert coeffs.shape == coeff_std.shape
    # All stds should be ~0 for exact data
    assert_allclose(coeff_std, 0.0, atol=1e-10, rtol=0.0)


def test_centered_polyfit_least_squares_std_responds_to_noise():
    """Tests that coeff_std increases when noise is added to data."""
    x0 = 0.0
    xs = np.linspace(-1.0, 1.0, 50)
    rng = np.random.default_rng(123)

    # True model: y = 1 + 2 x + 0.5 x^2
    t = xs - x0
    coeff_true = np.array([1.0, 2.0, 0.5])
    y_clean = coeff_true[0] + coeff_true[1] * t + coeff_true[2] * t**2

    # Noiseless fit
    coeffs_clean, used_clean, std_clean = centered_polyfit_least_squares(
        x0, xs, y_clean, degree=2
    )

    # Noisy fit
    noise = 0.1 * rng.normal(size=xs.size)
    y_noisy = y_clean + noise
    coeffs_noisy, used_noisy, std_noisy = centered_polyfit_least_squares(
        x0, xs, y_noisy, degree=2
    )

    assert used_clean.all()
    assert used_noisy.all()
    assert std_clean.shape == std_noisy.shape

    # Noisy standard deviations should be larger than (or at least not smaller than) clean ones
    assert np.all(std_noisy >= std_clean)
    # And at least one coefficient should have noticeably non-zero std
    assert np.any(std_noisy > 1e-4)


def test_trimmed_polyfit_zero_max_trim():
    """Tests that zero trimming iterations preserve all samples."""
    xs = np.linspace(-1.0, 1.0, 9)
    ys = (1.0 + xs**2)[:, None]
    ys[0, 0] += 10.0
    ys[-1, 0] -= 10.0

    cfg = DummyConfig(max_trim=0)

    coeffs, used, ok = trimmed_polyfit(
        0.0, cfg, xs, ys, degree=2,
    )

    expected = np.array([[1.0], [-16.0 / 3.0], [1.0]])

    assert used.all()
    assert not ok
    assert_allclose(coeffs, expected)


def test_least_squares_std_matches_reference():
    """Tests that coefficient uncertainties agree with a fixed reference."""
    xs = np.linspace(-0.01, 0.01, 12)
    ys = 1.0 + xs + 0.001 * np.sin(1000.0 * xs)
    degree = 5

    _, _, std = centered_polyfit_least_squares(
        0.0, xs, ys, degree,
    )

    # Reference computed independently using 70-digit arithmetic.
    expected = np.array([
        4.838392291297001e-4,
        1.894729109637094e-1,
        2.692292801257271e1,
        6.751951065206637e3,
        2.620009798304868e5,
        5.257384167290057e7,
    ])

    assert_allclose(std[:, 0], expected, rtol=1e-8)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("target", ["x0", "xs", "ys"])
@pytest.mark.parametrize("trimmed", [True, False])
def test_polyfit_rejects_nonfinite_inputs(value, target, trimmed):
    """Tests that polynomial fitting rejects non-finite inputs."""
    x0 = 0.0
    xs = np.linspace(-1.0, 1.0, 9)
    ys = (1.0 + xs**2)[:, None]

    if target == "x0":
        x0 = value
    elif target == "xs":
        xs[0] = value
    else:
        ys[0, 0] = value

    with pytest.raises(FloatingPointError, match="must be finite"):
        if trimmed:
            trimmed_polyfit(x0, DummyConfig(), xs, ys, degree=2)
        else:
            centered_polyfit_least_squares(x0, xs, ys, degree=2)
