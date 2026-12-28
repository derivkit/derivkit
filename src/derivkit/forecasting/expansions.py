"""Utilities for evaluating Fisher and DALI likelihood expansions.

This module provides functional helpers to evaluate approximate likelihoods
(or posterior) surfaces from forecast tensors.

Conventions
-----------

This module uses a single convention throughout:

- ``delta_chi2`` is defined from the displacement ``d = theta - theta0``.
- The log posterior is returned (up to an additive constant) as::

    log p(theta) = logprior(theta) - 0.5 * delta_chi2(theta)

When ``bias`` is provided, an additional systematic source term is included.

With the forecast tensors returned by :func:`derivkit.forecasting.get_forecast_tensors`
(using the introduced-at-order convention):

- ``dali[1] == (F,)``
- ``dali[2] == (D1, D2)``
- ``dali[3] == (T1, T2, T3)``
- ``dali[4] == (Qa1, Qa2, Qa3, Qa4)``

the DALI ``delta_chi2`` is:

- order 1 (Fisher): ``d.T @ F @ d``
- order 2 (doublet): add ``D1[d^3] + (1/4) D2[d^4]``
- order 3 (triplet): add ``(1/3) T1[d^4] + (1/6) T2[d^5] + (1/36) T3[d^6]``
- order 4 (quadruplet): add ``(1/12) Qa1[d^5] + (1/24) Qa2[d^6] + (1/72) Qa3[d^7] + (1/576) Qa4[d^8]``

GetDist convention
------------------

GetDist expects ``loglikes`` to be the negative log posterior, up to a constant.
Since this module defines::

    log p = logprior - 0.5 * delta_chi2 + const

a compatible choice for GetDist is::

    loglikes = -logprior + 0.5 * delta_chi2 - systematic_source

(optionally shifted by an additive constant for numerical stability).
The systematic source is zero when ``bias=None``.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np
from numpy.typing import NDArray

from derivkit.forecasting.forecast_core import SUPPORTED_FORECAST_ORDERS
from derivkit.forecasting.priors_core import build_prior
from derivkit.utils.tensors import (
    evaluate_tensor_expansion,
)
from derivkit.utils.validate import (
    validate_dali_shape,
    validate_fisher_shape,
)

__all__ = [
    "build_subspace",
    "build_delta_chi2_fisher",
    "build_delta_chi2_dali",
    "build_logposterior_fisher",
    "build_logposterior_dali",
]


def _validate_and_normalize_idx(idx: Sequence[int], *, p: int) -> list[int]:
    """Validates and normalizes a sequence of parameter indices.

    Args:
        idx: Sequence of parameter indices.
        p: Total number of parameters.

    Returns:
        Indices as a list of Python ``int``.

    Raises:
        TypeError: If any entry of ``idx`` is not an integer.
        IndexError: If any index is out of bounds for ``p``.
    """
    idx_list = list(idx)
    if not all(isinstance(i, (int, np.integer)) for i in idx_list):
        raise TypeError("idx must contain integer indices")
    if any((i < 0) or (i >= p) for i in idx_list):
        raise IndexError(f"idx contains out-of-bounds indices for p={p}: {idx_list}")
    return idx_list


def _slice_param_tensor(t: NDArray[np.floating], idx: list[int]) -> NDArray[np.float64]:
    """Slices a parameter-space tensor along all axes.

    This helper assumes ``t`` is a tensor whose every axis indexes parameters,
    e.g. Fisher ``(p, p)``, a cubic tensor ``(p, p, p)``, etc.

    Args:
        t: Tensor to slice.
        idx: Parameter indices to keep.

    Returns:
        Sliced tensor as ``float64``.
    """
    t64 = np.asarray(t, np.float64)
    sl = np.ix_(*([idx] * t64.ndim))
    return t64[sl]


def build_subspace(
    idx: Sequence[int],
    *,
    theta0: NDArray[np.floating],
    fisher: NDArray[np.floating] | None = None,
    dali: dict[int, tuple[NDArray[np.floating], ...]] | None = None,
) -> dict[str, Any]:
    """Extracts a parameter subspace for Fisher or DALI expansions.

    This returns a *slice* through parameter space: parameters not in ``idx`` are
    held fixed at their expansion values. This is not a marginalization.

    Provide exactly one of ``fisher`` or ``dali``:

    - Fisher: ``fisher`` has shape ``(p, p)`` and the return dict contains
      ``{"theta0": theta0_sub, "fisher": fisher_sub}``.
    - DALI: ``dali`` is the dict form returned by
      :func:`derivkit.forecasting.get_forecast_tensors` using the introduced-at-order
      convention, and the return dict contains ``{"theta0": theta0_sub, "dali": dali_sub}``.

    Args:
        idx: Parameter indices to extract.
        theta0: Expansion point of shape ``(p,)``.
        fisher: Fisher matrix of shape ``(p, p)``.
        dali: Forecast tensors as a dict mapping ``order -> multiplet``.

    Returns:
        A dict containing the sliced objects. Always includes ``"theta0"``.
        Includes ``"fisher"`` if ``fisher`` was provided, or ``"dali"`` if ``dali``
        was provided.

    Raises:
        ValueError: If not exactly one of ``fisher`` or ``dali`` is provided.
        TypeError: If ``idx`` contains non-integers, or if ``dali`` is not a dict.
        IndexError: If any index in ``idx`` is out of bounds.
        ValueError: If the provided arrays have incompatible shapes.
    """
    theta0_arr = np.asarray(theta0, np.float64).reshape(-1)
    p = int(theta0_arr.shape[0])

    if (fisher is None) == (dali is None):
        raise ValueError("Provide exactly one of `fisher` or `dali`.")

    if fisher is not None:
        fisher_arr = np.asarray(fisher, np.float64)
        validate_fisher_shape(theta0_arr, fisher_arr)
        idx_list = _validate_and_normalize_idx(idx, p=p)
        return {
            "theta0": theta0_arr[idx_list],
            "fisher": fisher_arr[np.ix_(idx_list, idx_list)],
        }

    # dali is not None
    if not isinstance(dali, dict):
        raise TypeError("dali must be the dict form returned by get_forecast_tensors.")

    validate_dali_shape(theta0_arr, dali)
    idx_list = _validate_and_normalize_idx(idx, p=p)

    dali_sub: dict[int, tuple[NDArray[np.float64], ...]] = {}
    for k, multiplet in dali.items():
        dali_sub[int(k)] = tuple(_slice_param_tensor(t, idx_list) for t in multiplet)

    return {
        "theta0": theta0_arr[idx_list],
        "dali": dali_sub,
    }


def build_delta_chi2_fisher(
    theta: NDArray[np.floating],
    theta0: NDArray[np.floating],
    fisher: NDArray[np.floating],
) -> float:
    """Computes a displacement chi-squared under the Fisher approximation.

    Args:
        theta: Evaluation point in parameter space. This is the trial parameter vector
            at which the Fisher expansion is evaluated.
        theta0: Expansion point (reference parameter vector). The Fisher matrix
            is assumed to have been computed at this point, and the expansion is
            taken in the displacement ``theta - theta0``.
        fisher: Fisher matrix with shape ``(p, p)`` with ``p`` the number of parameters.

    Returns:
        The scalar delta chi-squared value between ``theta`` and ``theta_0``.
    """
    theta = np.asarray(theta, float)
    theta0 = np.asarray(theta0, float)
    fisher = np.asarray(fisher, float)
    validate_fisher_shape(theta0, fisher)

    displacement = theta - theta0
    return float(displacement @ fisher @ displacement)


def _resolve_logprior(
    *,
    prior_terms: Sequence[tuple[str, dict[str, Any]] | dict[str, Any]] | None,
    prior_bounds: Sequence[tuple[float | None, float | None]] | None,
    logprior: Callable[[NDArray[np.floating]], float] | None,
) -> Callable[[NDArray[np.floating]], float] | None:
    """Determines which log-prior to use for likelihoods expansion evaluation.

    This helper allows callers to specify a prior in one of two ways: either by passing
    a pre-built ``logprior(theta)`` callable directly, or by providing a lightweight
    prior specification (``prior_terms`` and/or ``prior_bounds``) that is compiled
    internally using :func:`derivkit.forecasting.priors.core.build_prior`.

    Only one of these input styles may be used at a time. Providing both results in a
    ``ValueError``. If neither is provided, the function returns ``None``, indicating
    that no prior is applied.

    Args:
        prior_terms: Prior term specification passed to
            :func:`derivkit.forecasting.priors.core.build_prior`.
        prior_bounds: Global hard bounds passed to
            :func:`derivkit.forecasting.priors.core.build_prior`.
        logprior: Optional custom log-prior callable. If it returns a non-finite value,
            the posterior is treated as zero at that point and the function returns ``-np.inf``.

    Returns:
        A function that computes the log-prior contribution to the posterior, or
        ``None`` if the likelihoods should be evaluated without a prior.
    """
    if logprior is not None and (prior_terms is not None or prior_bounds is not None):
        raise ValueError("Use either `logprior` or (`prior_terms`/`prior_bounds`), not both.")

    if logprior is None and (prior_terms is not None or prior_bounds is not None):
        return build_prior(terms=prior_terms, bounds=prior_bounds)

    return logprior


def build_logposterior_fisher(
    theta: NDArray[np.floating],
    theta0: NDArray[np.floating],
    fisher: NDArray[np.floating],
    *,
    bias: NDArray[np.floating] | None = None,
    prior_terms: Sequence[tuple[str, dict[str, Any]] | dict[str, Any]] | None = None,
    prior_bounds: Sequence[tuple[float | None, float | None]] | None = None,
    logprior: Callable[[NDArray[np.floating]], float] | None = None,
) -> float:
    """Computes the log posterior under the Fisher approximation.

    The returned value is defined up to an additive constant in log space.
    This corresponds to an overall multiplicative normalization of the posterior
    density in probability space.

    If no prior is provided, this returns the Fisher log-likelihoods expansion
    with a flat prior and no hard cutoffs.

    The Fisher approximation corresponds to a purely quadratic ``delta_chi2`` surface::

        delta_chi2 = d.T @ F @ d

    so the log posterior is::

        log p = -0.5 * delta_chi2

    The Fisher approximation describes a Gaussian likelihood through its
    quadratic form. The enclosed probability associated with a given
    ``delta_chi2`` threshold depends on the number of parameters.

    The DALI approximation extends this quadratic form with higher-order
    terms, allowing the likelihood to depart from Gaussianity.
    See :func:`build_delta_chi2_dali` for the corresponding DALI expansion.

    Args:
        theta: Evaluation point in parameter space. This is the trial parameter vector
            at which the Fisher/DALI expansion is evaluated.
        theta0: Expansion point (reference parameter vector). The Fisher matrix and any
            DALI tensors are assumed to have been computed at this point, and the
            expansion is taken in the displacement ``theta - theta0``.
        fisher: Fisher matrix with shape ``(p, p)`` with ``p`` the number of parameters.
        bias: Optional linear systematic-bias vector of shape ``(p,)``.
            If provided, adds ``bias @ (theta - theta0)`` to the
            Fisher log posterior.
        prior_terms: prior term specification passed to
            :func:`derivkit.forecasting.priors.core.build_prior`.
        prior_bounds: Global hard bounds passed to
            :func:`derivkit.forecasting.priors.core.build_prior`.
        logprior: Optional custom log-prior callable. If it returns a non-finite value,
            the posterior is treated as zero at that point and the function returns ``-np.inf``.

    Returns:
        Scalar log posterior value, defined up to an additive constant.
    """
    theta = np.asarray(theta, float)
    theta0 = np.asarray(theta0, float)
    fisher = np.asarray(fisher, float)
    validate_fisher_shape(theta0, fisher)

    logprior_fn = _resolve_logprior(prior_terms=prior_terms, prior_bounds=prior_bounds, logprior=logprior)

    logprior_val = 0.0
    if logprior_fn is not None:
        logprior_val = float(logprior_fn(theta))
        if not np.isfinite(logprior_val):
            return -np.inf

    displacement = theta - theta0
    chi2 = float(displacement @ fisher @ displacement)

    source = 0.0
    if bias is not None:
        bias = np.asarray(bias, dtype=float)
        if bias.shape != theta0.shape:
            raise ValueError(
                f"bias must have shape {theta0.shape}; got {bias.shape}."
            )
        source = float(bias @ displacement)

    return logprior_val - 0.5 * chi2 + source


def _contract_dali_tensor(
    tensor: NDArray[np.floating],
    left: NDArray[np.floating],
    right: NDArray[np.floating],
) -> float:
    """Contracts a DALI tensor with two flattened displacement products.

    Args:
        tensor: Forecast tensor.
        left: Flattened displacement product for the leading axes.
        right: Flattened displacement product for the remaining axes.

    Returns:
        Scalar tensor contraction.
    """
    matrix = np.asarray(tensor, dtype=float).reshape(
        left.size, right.size
    )
    return float(left @ (matrix @ right))


def build_delta_chi2_dali(
    theta: NDArray[np.floating],
    theta0: NDArray[np.floating],
    dali: Any,
    *,
    forecast_order: int | None = 2,
) -> float:
    """Compute ``delta_chi2`` under the DALI approximation.

    This evaluates a scalar ``delta_chi2`` from the displacement ``d = theta - theta0``
    using forecast tensors returned by :func:`derivkit.forecasting.get_forecast_tensors`.

    The input must be the dict form using the introduced-at-order convention:

    - ``dali[1] == (F,)`` with ``F`` of shape ``(p, p)``
    - ``dali[2] == (D1, D2)`` with shapes ``(p, p, p)`` and ``(p, p, p, p)``
    - ``dali[3] == (T1, T2, T3)`` with shapes ``(p,)*4``, ``(p,)*5``, ``(p,)*6``
    - ``dali[4] == (Qa1, Qa2, Qa3, Qa4)`` with shapes ``(p,)*5``, `(p,)*6``, ``(p,)*7``, ``(p,)*8``

    The evaluated quantity is:

    - order 2: ``d.T @ F @ d + D1[d^3] + (1/4) D2[d^4]``
    - order 3: order 2 plus ``(1/3) T1[d^4] + (1/6) T2[d^5] + (1/36) T3[d^6]``
    - order 4: order 3 plus ``(1/12) Qa1[d^5] + (1/24) Qa2[d^6]``
      ``+ (1/72) Qa3[d^7] + (1/576) Qa4[d^8]``

    Args:
        theta: Evaluation point in parameter space.
        theta0: Expansion point (fiducial parameters).
        dali: Forecast tensors as a dict.
        forecast_order: Maximum order to include. If ``None``, uses the highest key in
            ``dali`` and requires it to be at least 2.

    Returns:
        Scalar ``delta_chi2``.

    Raises:
        TypeError: If ``dali`` is not a dict.
        ValueError: If required tensor orders are missing or have incompatible shapes.
    """
    theta = np.asarray(theta, float).reshape(-1)
    theta0 = np.asarray(theta0, float).reshape(-1)

    if theta.shape != theta0.shape:
        raise ValueError(
            f"theta and theta0 must have the same shape; got {theta.shape} and {theta0.shape}.")

    # DALI evaluation requires the dict form (needs Fisher inside dali[1]).
    if not isinstance(dali, dict):
        raise TypeError(
            "build_delta_chi2_dali expects the dict form from get_forecast_tensors "
            "(needs dali[1]=(F,) plus higher-order tensors)."
        )

    validate_dali_shape(theta0, dali)

    # Choose order
    if forecast_order is None:
        chosen = max(dali.keys())
    else:
        if isinstance(forecast_order, (bool, np.bool_)) or not isinstance(
                forecast_order, (int, np.integer)
        ):
            raise TypeError(
                f"forecast_order must be an integer or None; got {type(forecast_order)}."
            )
        chosen = int(forecast_order)

    if chosen not in SUPPORTED_FORECAST_ORDERS:
        raise ValueError(
            f"forecast_order={chosen} is not supported."
            f" Supported values: {SUPPORTED_FORECAST_ORDERS}."
        )

    if chosen < 2:
        raise ValueError(
            "build_delta_chi2_dali requires forecast_order >= 2. "
            "Use your Fisher delta-chi2 function for forecast_order=1."
        )

    # Require the needed keys exist
    if 1 not in dali or 2 not in dali:
        raise ValueError(
            "dali must contain keys 1 and 2 (Fisher + doublet tensors).")
    if chosen >= 3 and 3 not in dali:
        raise ValueError(
            "forecast_order=3 requires dali to contain key 3 (triplet tensors).")
    if chosen >= 4 and 4 not in dali:
        raise ValueError(
            "forecast_order=4 requires dali to contain key 4 (quadruplet tensors).")

    d = theta - theta0
    fisher = dali[1][0]
    chi2 = float(d @ fisher @ d)

    # Reuse displacement products in the higher-order contractions.
    q2 = np.outer(d, d).ravel()

    d1, d2 = dali[2]
    chi2 += _contract_dali_tensor(d1, d, q2)
    chi2 += 1 / 4 * _contract_dali_tensor(d2, q2, q2)

    if chosen >= 3:
        q3 = np.outer(q2, d).ravel()

        t1, t2, t3 = dali[3]
        chi2 += 1 / 3 * _contract_dali_tensor(t1, q2, q2)
        chi2 += 1 / 6 * _contract_dali_tensor(t2, q2, q3)
        chi2 += 1 / 36 * _contract_dali_tensor(t3, q3, q3)

    if chosen >= 4:
        q4 = np.outer(q2, q2).ravel()

        qa1, qa2, qa3, qa4 = dali[4]
        chi2 += 1 / 12 * _contract_dali_tensor(qa1, q2, q3)
        chi2 += 1 / 24 * _contract_dali_tensor(qa2, q3, q3)
        chi2 += 1 / 72 * _contract_dali_tensor(qa3, q3, q4)
        chi2 += 1 / 576 * _contract_dali_tensor(qa4, q4, q4)

    return float(chi2)


def build_logposterior_dali(
    theta: NDArray[np.floating],
    theta0: NDArray[np.floating],
    dali: Any,
    *,
    bias: dict[int, NDArray[np.floating]] | None = None,
    forecast_order: int | None = 2,
    prior_terms: Sequence[tuple[str, dict[str, Any]] | dict[str, Any]] | None = None,
    prior_bounds: Sequence[tuple[float | None, float | None]] | None = None,
    logprior: Callable[[NDArray[np.floating]], float] | None = None,
) -> float:
    """Computes the log posterior under the DALI approximation.

    The log posterior combines the prior, the DALI likelihood expansion,
    and an optional systematic mismatch contribution.

    The DALI contribution is evaluated using :func:`build_delta_chi2_dali`.
    When ``bias`` is provided, the mismatch tensors are contracted with
    the parameter displacement and weighted by the factorial of their order.

    The mismatch tensors can be obtained from
    :func:`derivkit.forecasting.dali_bias.build_dali_bias_tensor`.

    Args:
        theta: Evaluation point in parameter space.
        theta0: Expansion point (fiducial parameters).
        dali: Forecast tensors as a dict in the introduced-at-order convention.
        bias: Optional dictionary of systematic mismatch tensors returned by
            :func:`derivkit.forecasting.dali_bias.build_dali_bias_tensor`.
            The dictionary maps derivative orders to parameter-space tensors.
            The tensors contribute to the log posterior through the requested
            ``forecast_order``. If ``None``, no systematic mismatch is included.
        forecast_order: Maximum order to include in ``delta_chi2``. If ``None``, uses
            the highest key in ``dali``.
        prior_terms: Prior term specification passed to :func:`build_prior`.
        prior_bounds: Global hard bounds passed to :func:`build_prior`.
        logprior: Optional custom log-prior callable.

    Returns:
        Scalar log posterior value (up to an additive constant). If the prior evaluates
        to a non-finite value, returns ``-np.inf``.
    """
    theta = np.asarray(theta, float).reshape(-1)
    theta0 = np.asarray(theta0, float).reshape(-1)

    if theta.shape != theta0.shape:
        raise ValueError(
            f"theta and theta0 must have the same shape; got {theta.shape} and {theta0.shape}."
        )

    if not isinstance(dali, dict):
        raise TypeError(
            "build_logposterior_dali expects the dict form from get_forecast_tensors."
        )

    validate_dali_shape(theta0, dali)

    logprior_fn = _resolve_logprior(
        prior_terms=prior_terms, prior_bounds=prior_bounds, logprior=logprior
    )
    logprior_val = 0.0
    if logprior_fn is not None:
        logprior_val = float(logprior_fn(theta))
        if not np.isfinite(logprior_val):
            return -np.inf

    chi2 = build_delta_chi2_dali(
        theta, theta0, dali,
        forecast_order=forecast_order,
    )

    source = 0.0
    if bias is not None:
        if not isinstance(bias, dict):
            raise TypeError("bias must be a dictionary of mismatch tensors.")

        order = max(dali.keys()) if forecast_order is None else int(forecast_order)

        for n in range(1, order + 1):
            if n not in bias:
                raise ValueError(f"bias must contain tensor order {n}.")

            expected_shape = (theta0.size,) * n
            if np.shape(bias[n]) != expected_shape:
                raise ValueError(
                    f"bias[{n}] must have shape {expected_shape}; "
                    f"got {np.shape(bias[n])}."
                )

        source = evaluate_tensor_expansion(
            bias,
            theta - theta0,
            max_order=order,
        )

    return logprior_val - 0.5 * chi2 + source
