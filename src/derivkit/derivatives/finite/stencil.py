"""Stencil definitions and utilities for finite-difference derivative calculations."""

import math

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

__all__ = [
    "get_finite_difference_tables",
    "validate_supported_combo",
    "SUPPORTED_BY_STENCIL",
    "TRUNCATION_ORDER",
    "STENCILS",
    "ORDERS",
]


#: A list of supported stencil sizes.
STENCILS = (3, 5, 7, 9)
#: A list of supported derivative orders.
ORDERS = (1, 2, 3, 4)


def supported_orders(
    num_points: int,
    *,
    max_order: int = 4,
) -> set[int]:
    """Creates a list of supported derivative orders for a given stencil size, and a maximum derivative order.

    Args:
        num_points: Number of points in the stencil. The supported stencil sizes are defined in :data:`STENCILS`.
        max_order: The maximum supported derivative order.

    Returns:
        The list of supported derivative orders for the given stencil size.

    Raises:
        ValueError: If ``num_points`` is not in :data:`STENCILS`.
        ValueError: If ``max_order < 1`` or ``max_order > 4``.
    """
    if num_points not in STENCILS:
        raise ValueError(f"num_points must be one of {STENCILS}")
    if max_order < 1:
        raise ValueError("max_order must be at least 1")
    if max_order > max(ORDERS):
        raise ValueError(f"max_order must be {max(ORDERS)} or less")

    return set(range(1, min(max_order, num_points - 1) + 1))


# Dictionary containing the derivative orders by the available stencil sizes.
SUPPORTED_BY_STENCIL = {n: supported_orders(n) for n in STENCILS}


def _central_offsets(
    num_points: int,
) -> FloatArray:
    """Creates a grid of central offset values for a desired number of points.

    Args:
        num_points: Number of points desired in the grid.

    Returns:
        An array of offset values centered at zero.
    """
    half = num_points // 2
    return np.arange(-half, half + 1, dtype=np.float64)


def truncation_order_from_coeffs(
    offsets: FloatArray,
    coeffs: FloatArray,
    deriv_order: int,
    tol: float = 1e-12,
) -> int:
    """Computes the truncation order from the coefficients and offsets, for some numerical tolerance.

    Args:
        offsets: Array of integer offsets for the finite difference stencil.
        coeffs: Array of finite difference coefficients.
        deriv_order: The requested derivative order.
        tol: Numerical tolerance used to determine the truncation order.

    Returns:
        The truncation order for the given numerical tolerance.
    """
    m = deriv_order
    max_r = 40

    for r in range(m + 1, max_r + 1):
        moment = float(np.dot(coeffs, offsets**r))
        if abs(moment) > tol:
            return r - m
    raise RuntimeError("Could not detect truncation order.")


def _finite_difference_coeffs(
    offsets: list[int] | NDArray,
    deriv_order: int,
    stepsize: float,
) -> NDArray:
    """Compute finite difference coefficients for given offsets and derivative order.

    This method solves a linear system to find the coefficients that
    approximate the derivative of specified order using the provided offsets.

    Args:
        offsets: List or array of integer offsets for the finite difference stencil.
        deriv_order: The order of the derivative to approximate.
        stepsize: The stepsize used in the finite difference calculation.

    Returns:
        An array of finite difference coefficients.
    """
    offsets = np.asarray(offsets, dtype=float)
    n = offsets.size

    matrix = np.zeros((n, n), dtype=float)
    b = np.zeros(n, dtype=float)

    # Match Taylor expansion up to degree n-1
    for k in range(n):
        matrix[k, :] = offsets**k / math.factorial(k)
    b[deriv_order] = 1.0  # enforce correct derivative of order m

    coeffs = np.linalg.solve(matrix, b) / (stepsize**deriv_order)
    return coeffs


# Unit-step coefficients shared by all finite-difference evaluations.
_UNIT_COEFFS = {
    (n, m): _finite_difference_coeffs(_central_offsets(n), m, 1.0)
    for n in STENCILS
    for m in supported_orders(n)
}


def _build_truncation_orders(
) -> dict[tuple[int, int], int]:
    """Dynamically computes the truncation orders for the supported stencil combinations.

    Returns:
        A dictionary of truncation order for the supported stencil sizes and derivative orders.
    """
    out: dict[tuple[int, int], int] = {}
    for n in STENCILS:
        k = _central_offsets(n)
        for m in supported_orders(n):
            c = _UNIT_COEFFS[(n, m)]
            out[(n, m)] = truncation_order_from_coeffs(k, c, m)
    return out


#: Dictionary of truncation order for the supported stencil sizes and derivative orders.
TRUNCATION_ORDER = _build_truncation_orders()


def get_finite_difference_tables(
    stepsize: float,
) -> tuple[dict[int, list[int]], dict[tuple[int, int], np.ndarray]]:
    """Dynamically computes offset patterns and coefficient tables.

    Args:
        stepsize: The step size to use for the stencil spacing.

    Returns:
        A dictionary of offsets, and a dictionary of coefficient tables,
        for a range of supported stencil sizes and derivative orders.
    """
    offsets = {n: _central_offsets(n).astype(int).tolist() for n in STENCILS}
    coeffs_table = {
        (n, m): coeffs / stepsize**m
        for (n, m), coeffs in _UNIT_COEFFS.items()
    }

    return offsets, coeffs_table


def validate_supported_combo(
    num_points: int,
    order: int,
) -> None:
    """Validates that the (stencil size, order) combo is supported.

    Args:
        num_points: Number of points in the finite difference stencil.
        order: The order of the derivative to compute.

    Raises:
        ValueError: If the combination of num_points and order is not supported.
    """
    if num_points not in STENCILS:
        raise ValueError(
            f"[FiniteDifference] Unsupported stencil size: {num_points}. "
            f"Must be one of {list(STENCILS)}."
        )
    if order not in ORDERS:
        raise ValueError(
            f"[FiniteDifference] Unsupported derivative order: {order}. "
            f"Must be one of {list(ORDERS)}."
        )

    allowed = SUPPORTED_BY_STENCIL[num_points]
    if order not in allowed:
        raise ValueError(
            "[FiniteDifference] Not implemented yet: "
            f"{num_points}-point stencil for order {order}.\n"
        )
