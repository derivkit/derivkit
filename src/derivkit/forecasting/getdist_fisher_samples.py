"""Provides conversion helpers for Fisher–Gaussian forecasts and GetDist objects.

This module converts Fisher-matrix Gaussian approximations into
GetDist-compatible representations for plotting and analysis.

Two outputs are supported:

- An analytic Gaussian approximation via :class:`getdist.gaussian_mixtures.GaussianND`
  with mean ``theta0`` and covariance from the (pseudo-)inverse Fisher matrix.
  An optional systematic bias shifts the mean.
- Monte Carlo samples drawn from the Fisher Gaussian as :class:`getdist.MCSamples`, with
  optional prior support hard bounds, and :attr:`getdist.MCSamples.loglikes`.

These helpers are intended for quick visualization (e.g. triangle plots) and
simple prior truncation without running an MCMC sampler.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np
from getdist import MCSamples
from getdist.gaussian_mixtures import GaussianND
from numpy.typing import NDArray

from derivkit.forecasting.priors_core import build_prior
from derivkit.forecasting.sampling_utils import (
    _sample_from_cholesky,
    apply_parameter_bounds,
    fisher_to_cov,
    stabilized_cholesky,
)
from derivkit.utils.validate import validate_fisher_shape

__all__ = [
    "fisher_to_getdist_gaussiannd",
    "fisher_to_getdist_samples",
]


def fisher_to_getdist_gaussiannd(
    theta0: NDArray[np.floating],
    fisher: NDArray[np.floating],
    *,
    bias: NDArray[np.floating] | None = None,
    names: Sequence[str] | None = None,
    labels: Sequence[str] | None = None,
    label: str = "Fisher (Gaussian)",
    rcond: float | None = None,
) -> GaussianND:
    """Returns :class:`getdist.gaussian_mixtures.GaussianND` for the Fisher Gaussian.

    Args:
        theta0: Fiducial parameter vector with shape ``(p,)`` with ``p`` parameters.
        fisher: Fisher matrix with shape ``(p, p)``.
        bias: Optional Fisher systematic bias vector of shape ``(p,)``.
            Shifts the Gaussian mean by ``covariance @ bias``.
        names: Optional parameter names (length ``p``).
            Defaults to ``["p" + str(x) for x in range(len(theta0))]``.
        labels: Optional parameter labels (length ``p``).
            Defaults to ``["p" + str(x) for x in range(len(theta0))]``.
        label: Label attached to the returned object.
        rcond: Cutoff passed to the Fisher (pseudo-)inverse when forming the covariance.

    Returns:
        A :class:`getdist.gaussian_mixtures.GaussianND` with mean ``theta0``
        and covariance from ``fisher``. If ``bias`` is provided, the mean
        is shifted by ``covariance @ bias``.

    Raises:
        ValueError: If ``names``/``labels`` lengths do not match ``p``.
    """
    theta0 = np.asarray(theta0, dtype=float)
    fisher = np.asarray(fisher, dtype=float)
    validate_fisher_shape(theta0, fisher)

    n_params = int(theta0.size)

    default_names = [f"p{i}" for i in range(n_params)]
    default_labels = [rf"p_{{{i}}}" for i in range(n_params)]

    param_names = list(default_names if names is None else names)
    param_labels = list(default_labels if labels is None else labels)

    if len(param_names) != n_params:
        raise ValueError(
            f"`names` must have length {n_params} (number of parameters), got {len(param_names)}."
        )
    if len(param_labels) != n_params:
        raise ValueError(
            f"`labels` must have length {n_params} (number of parameters), got {len(param_labels)}."
        )

    covariance = fisher_to_cov(fisher, rcond=rcond)

    mean = theta0
    if bias is not None:
        bias = np.asarray(bias, dtype=float)
        if bias.shape != theta0.shape:
            raise ValueError(f"bias must have shape {theta0.shape}; got {bias.shape}.")
        mean = theta0 + covariance @ bias

    return GaussianND(
        mean=mean,
        cov=covariance,
        names=param_names,
        labels=param_labels,
        label=label,
    )


def fisher_to_getdist_samples(
    theta0: NDArray[np.floating],
    fisher: NDArray[np.floating],
    *,
    names: Sequence[str],
    labels: Sequence[str],
    bias: NDArray[np.floating] | None = None,
    n_samples: int = 30_000,
    seed: int | None = None,
    kernel_scale: float = 1.0,
    prior_terms: Sequence[tuple[str, dict[str, Any]] | dict[str, Any]] | None = None,
    prior_bounds: Sequence[tuple[float | None, float | None]] | None = None,
    logprior: Callable[[NDArray[np.floating]], float] | None = None,
    hard_bounds: Sequence[tuple[float | None, float | None]] | None = None,
    store_loglikes: bool = True,
    label: str = "Fisher (samples)",
) -> MCSamples:
    """Draws samples from the Fisher Gaussian as :class:`getdist.MCSamples`.

    Samples are drawn from a multivariate Gaussian centered at ``theta0``
    with covariance ``kernel_scale**2 * pinv(fisher)``. An optional
    systematic bias shifts the sampling mean by ``pinv(fisher) @ bias``.

    Samples can be truncated by hard bounds or prior support.

    When requested, ``loglikes`` stores the negative log posterior,
    up to an additive constant::

        -log p(theta|d) = 0.5 * delta.T @ F @ delta
                          - bias @ delta - logprior(theta) + C

    where ``delta = theta - theta0`` and ``F`` is the Fisher matrix.
    The bias and prior terms are omitted when not provided.

    Args:
        theta0: Fiducial parameter vector with shape ``(p,)`` with ``p`` parameters.
        fisher: Fisher matrix with shape ``(p, p)``.
        names: Parameter names (length ``p``).
        labels: Parameter labels (length ``p``).
        bias: Optional Fisher systematic bias vector of shape ``(p,)``.
            Shifts the Gaussian sampling mean by ``pinv(fisher) @ bias``
            and contributes to the stored negative log posterior.
        n_samples: Number of samples to draw.
        seed: Random seed.
        kernel_scale: Multiplicative scale applied to the Gaussian covariance.
        prior_terms: Optional prior term specifications used to build a prior.
            Can be provided with or without ``prior_bounds``.
        prior_bounds: Optional bounds used to truncate prior support.
            Can be provided with or without ``prior_terms``.
        logprior: Custom log-prior callable. Mutually exclusive with
            ``prior_terms``/``prior_bounds``.
        hard_bounds: Hard bounds applied by rejection (samples outside are dropped).
            Mutually exclusive with encoding support via ``prior_terms``/``prior_bounds``.
        store_loglikes: If ``True``, compute and store :attr:`getdist.MCSamples.loglikes`.
        label: Label for the returned :class:`getdist.MCSamples`.

    Returns:
        :class:`getdist.MCSamples` containing the retained samples and
        optional :attr:`getdist.MCSamples.loglikes`.

    Raises:
        ValueError: If ``n_samples`` is non-positive, if ``names`` or ``labels`` have
            incorrect length, or if mutually exclusive options are provided.
        RuntimeError: If all samples are rejected by bounds or prior support.
    """
    theta0 = np.asarray(theta0, dtype=float)
    fisher = np.asarray(fisher, dtype=float)
    validate_fisher_shape(theta0, fisher)

    n_params = int(theta0.size)

    if len(names) != n_params:
        raise ValueError(
            f"`names` must have length {n_params} (number of parameters), got {len(names)}."
        )
    if len(labels) != n_params:
        raise ValueError(
            f"`labels` must have length {n_params} (number of parameters), got {len(labels)}."
        )

    n_samples = int(n_samples)
    if n_samples <= 0:
        raise ValueError("n_samples must be a positive integer")

    if logprior is not None and (prior_terms is not None or prior_bounds is not None):
        raise ValueError(
            "Ambiguous prior specification: pass either `logprior` or `prior_terms` and `prior_bounds`, not both. "
            "`prior_terms` and `prior_bounds` can be provided independently."
        )

    if hard_bounds is not None and (prior_terms is not None or prior_bounds is not None):
        raise ValueError(
            "Ambiguous support: choose either `hard_bounds` or prior-based support "
            "via (`prior_terms`/`prior_bounds`)."
        )

    if bias is not None:
        bias = np.asarray(bias, dtype=float)
        if bias.shape != theta0.shape:
            raise ValueError(f"bias must have shape {theta0.shape}; got {bias.shape}.")

    covariance = fisher_to_cov(fisher)
    sample_mean = theta0 if bias is None else theta0 + covariance @ bias
    kernel_cov = float(kernel_scale)**2 * covariance
    chol_lower = stabilized_cholesky(kernel_cov)

    samples = _sample_from_cholesky(
        sample_mean,
        chol_lower,
        n_samples=n_samples,
        seed=seed,
    )

    samples = apply_parameter_bounds(samples, hard_bounds)
    if samples.shape[0] == 0:
        raise RuntimeError("All samples rejected by hard bounds (no samples left).")

    loglikes: NDArray[np.floating] | None = None
    if store_loglikes:
        delta = samples - theta0[None, :]
        theta_quad = np.einsum(
            "ni,ij,nj->n", delta, fisher, delta,
            optimize=True,
        ).astype(float, copy=False)
        logprior_fn: Callable[[NDArray[np.floating]], float] | None = None
        if logprior is not None:
            logprior_fn = logprior
        elif prior_terms is not None or prior_bounds is not None:
            logprior_fn = build_prior(terms=prior_terms, bounds=prior_bounds)

        log_prior_vals: NDArray[np.floating] | None = None
        if logprior_fn is not None:
            log_prior_vals = np.array([float(logprior_fn(s)) for s in samples], dtype=float)
            keep = np.isfinite(log_prior_vals)
            samples = samples[keep]
            theta_quad = theta_quad[keep]
            log_prior_vals = log_prior_vals[keep]
            if samples.shape[0] == 0:
                raise RuntimeError(
                    "All samples were rejected by the prior: logprior evaluated to -inf for every sample, "
                    "indicating zero prior density outside the allowed prior support."
                )

        loglikes = 0.5 * theta_quad

        if bias is not None:
            loglikes -= (samples - theta0) @ bias

        if log_prior_vals is not None:
            loglikes -= log_prior_vals

    return MCSamples(
        samples=samples,
        loglikes=loglikes,
        names=list(names),
        labels=list(labels),
        label=label,
    )
