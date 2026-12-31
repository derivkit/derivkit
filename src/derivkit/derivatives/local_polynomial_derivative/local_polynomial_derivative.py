"""Local polynomial-regression derivative estimator."""

from __future__ import annotations

import math
from copy import copy
from typing import Any, Callable

import numpy as np

from derivkit.derivatives.local_polynomial_derivative.diagnostics import (
    make_diagnostics,
)
from derivkit.derivatives.local_polynomial_derivative.fit import (
    centered_polyfit_least_squares,
    trimmed_polyfit,
)
from derivkit.derivatives.local_polynomial_derivative.local_poly_config import (
    LocalPolyConfig,
)
from derivkit.derivatives.local_polynomial_derivative.sampling import (
    build_samples,
)
from derivkit.utils.numerics import relative_error


class LocalPolynomialDerivative:
    """Estimates derivatives via trimmed local polynomial regression around x0."""

    def __init__(
        self,
        func: Callable[[float], Any],
        x0: float,
        config: LocalPolyConfig | None = None,
    ):
        """Initializes the LocalPolynomialDerivative instance.

        Args:
            func:
                Function to differentiate. It should take a float and return either
                a scalar or a NumPy array (vector or tensor); derivatives are
                computed componentwise with the same output shape.
            x0:
                The point at which to estimate the derivative.
            config:
                An optional :class:`derivkit.local_polynomial_derivative.local_poly_config.LocalPolyConfig`
                instance with configuration settings.
        """
        self.func = func
        self.x0 = float(x0)
        self.config = config or LocalPolyConfig()

    def differentiate(
        self,
        order: int = 1,
        degree: int | None = None,
        n_workers: int = 1,
        return_error: bool = False,
        diagnostics: bool = False,
    ):
        """Local polynomial-regression derivative estimator.

        This class estimates derivative at ``x0`` by sampling the function in a
        small neighborhood around that point, fitting a polynomial to those samples,
        and trimming away samples whose residuals are inconsistent with the fit.
        Once a stable local polynomial is obtained, the k-th derivative is read off
        directly from the coefficient of the fitted polynomial (``k! * a_k``). The
        method works for scalar or vector/tensor-valued functions, and can optionally return
        a diagnostics dictionary showing which samples were used, how trimming
        behaved, and whether the final fit passed all internal checks.

        Args:
            order: The order of the derivative to estimate (must be >= 1).
            degree: The degree of the polynomial fit. If ``None``, it is set to
                ``max(order + 2, 3)`` but capped by ``self.config.max_degree``.
            n_workers: The number of parallel workers for function evaluation
                (must be >= 1).
            return_error: If ``True``, also returns a relative error estimate
                based on the disagreement between trimmed and least-squares fits.
            diagnostics: If ``True``, returns a diagnostics dictionary along with
                the derivative estimate.

        Returns:
            The return type depends on ``return_error`` and ``diagnostics``:

            - If ``return_error`` is False and ``diagnostics`` is False:
              the estimated derivative (float or np.ndarray).
            - If ``return_error`` is True and ``diagnostics`` is False:
              ``(derivative, error)``.
            - If ``return_error`` is False and ``diagnostics`` is True:
              ``(derivative, diagnostics_dict)``.
            - If both ``return_error`` and ``diagnostics`` are True:
              ``(derivative, error, diagnostics_dict)``.

        Raises:
            ValueError:
                If order < 1, n_workers < 1, or degree < order.
        """
        if order < 1:
            raise ValueError(f"order must be at least 1 but is {order}.")
        if n_workers < 1:
            raise ValueError(f"n_workers must be at least 1 but is {n_workers}.")

        # Choose polynomial degree with a bit of headroom.
        if degree is None:
            degree = max(order + 2, 3)
        degree = int(min(degree, self.config.max_degree))
        if degree < order:
            raise ValueError("degree must be >= order.")

        xs, ys = build_samples(self.func, self.x0, self.config, n_workers=n_workers)

        # First, try the trimmed fit
        coeffs_trim, used_mask_trim, ok = trimmed_polyfit(
            self.x0, self.config, xs, ys, degree
        )

        # Reuse the fit when trimming did not change the centered system.
        if ok and self.config.center and used_mask_trim.all():
            coeffs_ls = coeffs_trim
            used_mask_ls = used_mask_trim
            coeff_std_ls = None
        else:
            coeffs_ls, used_mask_ls, coeff_std_ls = centered_polyfit_least_squares(
                self.x0, xs, ys, degree,
                compute_std=return_error and not ok,
            )

        # Decide which coefficients to trust
        if not ok:
            # Trimmed fit failed -> trust LS and estimate error from LS statistics.
            coeffs = coeffs_ls
            used_mask = used_mask_ls
            fit_type = "least_squares"

            err = None
            if return_error:
                factorial = math.factorial(order)
                deriv_ls = factorial * coeffs_ls[order]
                sigma_deriv = factorial * coeff_std_ls[order]

                tiny = np.finfo(float).tiny
                err = np.abs(sigma_deriv) / np.maximum(np.abs(deriv_ls), tiny)
        else:
            # Both fits available -> compare their implied derivatives
            coeffs_trim = np.asarray(coeffs_trim)
            coeffs_ls = np.asarray(coeffs_ls)
            if coeffs_trim.ndim == 1:
                coeffs_trim = coeffs_trim[:, None]
            if coeffs_ls.ndim == 1:
                coeffs_ls = coeffs_ls[:, None]

            # Derivative from trimmed fit
            if self.config.center:
                deriv_trim = math.factorial(order) * coeffs_trim[order]
            else:
                deriv_trim = np.polynomial.polynomial.polyval(
                    self.x0,
                    np.polynomial.polynomial.polyder(
                        coeffs_trim, m=order,
                    ),
                )
            # Derivative from LS fit
            deriv_ls = math.factorial(order) * coeffs_ls[order]

            err = relative_error(deriv_trim, deriv_ls)
            # Tolerance can be tuned; keep it modest so polynomials/sin pass.
            rel_err_tol = 1e-3

            if err <= rel_err_tol:
                coeffs = coeffs_trim
                used_mask = used_mask_trim
                fit_type = "trimmed"
            else:
                coeffs = coeffs_ls
                used_mask = used_mask_ls
                fit_type = "least_squares"

        coeffs = np.asarray(coeffs)
        if coeffs.ndim == 1:
            coeffs = coeffs[:, None]

        n_comp = coeffs.shape[1]
        factorial = math.factorial(order)
        a_k = coeffs[order]
        if fit_type == "trimmed" and not self.config.center:
            deriv = deriv_trim
        else:
            deriv = factorial * a_k
        deriv_out = float(deriv[0]) if n_comp == 1 else deriv

        # Make error output shape match the derivative shape
        if return_error:
            err_arr = np.asarray(err)
            if n_comp == 1 and err_arr.ndim > 0:
                err_out = float(err_arr[0])
            else:
                err_out = err_arr

        if diagnostics:
            config = self.config
            if fit_type == "least_squares" and not config.center:
                # The LS fallback uses a centered basis. Preserve the
                # original configuration for subsequent fits.
                config = copy(config)
                config.center = True

            diag = make_diagnostics(
                self.x0,
                config,
                xs,
                ys,
                used_mask,
                coeffs,
                degree,
                order,
                ok,
            )
            diag["n_workers"] = int(n_workers)
            diag["fit_type"] = fit_type

            if return_error:
                return deriv_out, err_out, diag
            return deriv_out, diag

        # diagnostics is False
        if return_error:
            return deriv_out, err_out

        return deriv_out
