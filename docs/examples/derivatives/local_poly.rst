.. |dklogo| image:: ../../assets/logos/logo-black.png
   :alt: DerivKit logo black
   :width: 32px

|dklogo| Local polynomial fit
=============================

This section shows how to compute derivatives using the local polynomial
backend in DerivKit.

With ``method="local_polynomial"`` (aliases: ``"local-polynomial"``, ``"polyfit"``, ``"lp"``),
derivatives are estimated by sampling the function near the expansion point
``x0`` and fitting a low-order polynomial locally. The desired derivative is
then read off from the fitted polynomial coefficients.

This method is intended as a **simple and robust alternative to finite
differences**, particularly when function evaluations are mildly noisy or when
step-size tuning becomes fragile. Unlike the adaptive Chebyshev backend, the
local polynomial method does not attempt to optimize the sampling grid or
conditioning automatically, making it lightweight and predictable.

For more information on this and other implemented derivative methods,
see :doc:`../../about/kits/derivative_kit`.

The primary interface for this backend is
:meth:`derivkit.derivative_kit.DerivativeKit.differentiate`.
You can select this backend via ``method="local_polynomial"`` (or ``"lp"``) and
control the polynomial degree, trimming behavior, and diagnostics using keyword
arguments.


Basic usage
-----------

By default, the polynomial degree is chosen as ``max(order + 2, 3)`` (capped by
the backend configuration).

.. doctest:: lp_basic

   >>> import numpy as np
   >>> from derivkit import DerivativeKit
   >>> # Initialize DerivativeKit with the target function and expansion point
   >>> dk = DerivativeKit(function=np.sin, x0=0.7)
   >>> # Compute the first derivative
   >>> deriv = dk.differentiate(method="local_polynomial", order=1)
   >>> # Print a stable reference-friendly value (rounding avoids tiny platform diffs)
   >>> print(float(np.round(deriv, 8)))
   0.76484218
   >>> # Compare against the analytic derivative cos(x0)
   >>> print(abs(deriv - np.cos(0.7)) < 1e-6)
   True


Specify polynomial degree
-------------------------

You can explicitly choose the polynomial degree (must satisfy
``degree >= order``).

.. doctest:: lp_degree

   >>> import numpy as np
   >>> from derivkit import DerivativeKit
   >>> dk = DerivativeKit(function=np.sin, x0=0.7)
   >>> deriv = dk.differentiate(method="lp", order=1, degree=5)
   >>> print(f"{deriv:.8f}")
   0.76484219
   >>> print(abs(deriv - np.cos(0.7)) < 1e-8)
   True


Custom sampling configuration
-----------------------------

The default sampling grid can be customized using
:class:`~derivkit.derivatives.local_polynomial_derivative.local_poly_config.LocalPolyConfig`.
This is particularly useful when the model is only valid within a narrow
parameter range or when the default sampling offsets are too large.

The same configuration can be passed to ``DerivativeKit``, ``CalculusKit``
and ``ForecastKit`` through the ``config`` keyword argument.

.. doctest:: lp_config

   >>> import numpy as np
   >>> from derivkit import CalculusKit, DerivativeKit, ForecastKit, LocalPolyConfig
   >>> config = LocalPolyConfig(
   ...     rel_steps=tuple(np.linspace(0.001, 0.008, 10)),
   ... )
   >>> def model(theta):
   ...     theta = np.asarray(theta)
   ...     if np.any(np.abs(theta - 1.0) > 0.01):
   ...         raise ValueError("Outside model validity domain.")
   ...     return theta**3

Compute a derivative using the custom sampling grid:

.. doctest:: lp_config

   >>> dk = DerivativeKit(function=model, x0=1.0)
   >>> derivative = dk.differentiate(method="lp", config=config)
   >>> bool(np.allclose(derivative, 3.0))
   True

Reuse the configuration for multivariate differentiation:

.. doctest:: lp_config

   >>> ck = CalculusKit(model, [1.0])
   >>> jacobian = ck.jacobian(method="lp", config=config)
   >>> np.allclose(jacobian, [[3.0]])
   True

Compute a Fisher matrix with the same configuration:

.. doctest:: lp_config

   >>> fk = ForecastKit(
   ...     function=model,
   ...     theta0=np.array([1.0]),
   ...     cov=np.eye(1),
   ... )
   >>> fisher = fk.fisher(method="lp", config=config)
   >>> np.allclose(fisher, [[9.0]])
   True

The configuration can also be passed to ``ForecastKit.dali()`` and
higher-order calculus methods.

For nonzero expansion points, ``rel_steps`` specifies relative offsets.
At zero, these values are interpreted as absolute offsets.

.. note::

   Sampling offsets are not hard parameter bounds. Nested mixed
   differentiation can accumulate offsets beyond the sampling range of
   an individual derivative. Smaller steps may also amplify numerical
   noise, particularly for higher-order derivatives. Check convergence
   when choosing a custom sampling grid.


Return an internal error estimate
---------------------------------

If ``return_error=True``, the method returns an internal error proxy. This is
typically based on disagreement between a trimmed fit and an untrimmed
least-squares fit (or a fallback uncertainty estimate if trimming is disabled
or fails).

.. doctest:: lp_error

   >>> import numpy as np
   >>> from derivkit import DerivativeKit
   >>> dk = DerivativeKit(function=np.sin, x0=0.7)
   >>> deriv, err = dk.differentiate(
   ...     method="local_polynomial",
   ...     order=1,
   ...     degree=5,
   ...     return_error=True,
   ... )
   >>> print(f"{deriv:.8f}")
   0.76484219
   >>> print("err_small:", err < 1e-8)
   err_small: True
   >>> print(abs(deriv - np.cos(0.7)) < 1e-8)
   True


Diagnostics (what was sampled / what got trimmed)
-------------------------------------------------

If ``diagnostics=True``, the method returns a diagnostics dictionary that
includes the sampled points, which samples were used in the final fit, and
basic metadata about the fit.

.. doctest:: lp_diagnostics

   >>> import numpy as np
   >>> from derivkit import DerivativeKit
   >>> dk = DerivativeKit(function=np.sin, x0=0.7)
   >>> deriv, diagnostics = dk.differentiate(
   ...     method="local_polynomial",
   ...     order=1,
   ...     diagnostics=True,
   ... )
   >>> print(float(np.round(deriv, 8)))
   0.76484218
   >>> required = ["ok", "x0", "degree", "order", "n_all", "n_used", "x_used", "max_rel_err_used"]
   >>> print("has_keys:", all(k in diagnostics for k in required))
   has_keys: True
   >>> print("n_used_le_n_all:", diagnostics["n_used"] <= diagnostics["n_all"])
   n_used_le_n_all: True
   >>> print("x_used_len_matches_n_used:", len(diagnostics["x_used"]) == diagnostics["n_used"])
   x_used_len_matches_n_used: True
   >>> print("ok_is_bool:", isinstance(diagnostics["ok"], bool))
   ok_is_bool: True


Noisy function example
----------------------

Local polynomial fitting is often more stable than plain finite differences when
function evaluations are noisy.

.. doctest:: lp_noisy

   >>> import numpy as np
   >>> from derivkit import DerivativeKit
   >>> # Build a deterministic "noisy" function: noise is sampled once and interpolated
   >>> rng = np.random.default_rng(42)
   >>> x_noise = np.linspace(0.0, 2.0, 2049)  # dense grid for stable interpolation
   >>> eps = 0.01 * rng.normal(size=x_noise.size)
   >>> def noisy_sin(x):
   ...     return np.sin(x) + np.interp(x, x_noise, eps)
   >>> dk = DerivativeKit(function=noisy_sin, x0=0.7)
   >>> deriv = dk.differentiate(method="local_polynomial", order=1, degree=5)
   >>> # Example-level check: derivative stays close to cos(x) despite mild noise
   >>> print(abs(deriv - np.cos(0.7)) < 0.2)
   True


Notes
-----

- This backend supports scalar and vector outputs (computed component-wise).
- The polynomial degree must satisfy ``degree >= order``.
- Internal error estimates are heuristic and intended for diagnostics, not
  rigorous uncertainty quantification.
- For strongly noisy functions or poorly conditioned local fits, consider the
  ``adaptive`` backend.
- If ``x0`` is an array, derivatives are computed independently at each point
  and stacked with leading shape ``x0.shape``.
