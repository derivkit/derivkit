.. |dklogo| image:: ../../assets/logos/logo-black.png
   :alt: DerivKit logo black
   :width: 32px

|dklogo| Gaussian Fisher matrix
===============================

This section shows how to compute a Gaussian Fisher matrix for models with a
parameter-dependent mean and/or covariance.

The Gaussian Fisher generalizes the standard Fisher matrix by including
contributions from derivatives of the covariance matrix when
:math:`C(\theta)` depends on the model parameters.

For a model with mean prediction :math:`\mu(\theta)` and covariance
:math:`C(\theta)`, the Fisher matrix is

.. math::

   F_{\alpha\beta}
   =
   \mu_{,\alpha}^{\mathrm T} C^{-1} \mu_{,\beta}
   +
   \frac{1}{2}
   \mathrm{Tr}\!\left[
     C^{-1} C_{,\alpha} C^{-1} C_{,\beta}
   \right].

If the covariance is independent of the parameters, the second term vanishes
and the expression reduces to the standard Fisher matrix.

The primary interface for this workflow is
:class:`derivkit.forecast_kit.ForecastKit`.
For conceptual background and interpretation, see
:doc:`../../about/kits/forecast_kit`.

The Gaussian Fisher is useful when noise properties, systematics, or model
uncertainties depend explicitly on the parameters being forecast.


A mock example
--------------

This example compares:

- **Standard Fisher**: uses a fixed covariance :math:`C(\theta_0)` and computes
  :math:`F = J^\mathsf{T} C^{-1} J`.

- **Full Gaussian Fisher**: allows :math:`C(\theta)` and adds the corresponding
  covariance-derivative terms to the Fisher matrix.

- The covariance dependence is chosen to be noticeable but not dominant, while
  remaining symmetric positive definite (SPD) by construction, ensuring a valid
  and invertible covariance matrix.


.. doctest:: gaussian_fisher_standard_vs_full

   >>> import numpy as np
   >>> from getdist import plots as getdist_plots
   >>> from derivkit import ForecastKit
   >>> # Toy model: data vector in R^3, parameters in R^2
   >>> def model(theta):
   ...     a, b = theta
   ...     return np.array([a + 0.5 * b, 0.4 * a * b, 0.8 * a + 0.3 * b], dtype=float)
   >>> # Parameter-dependent covariance
   >>> # C(theta) = C_base + alpha * S(theta) S(theta)^T.
   >>> def cov_fn(theta):
   ...     a, b = theta
   ...     c_base = np.array(
   ...         [
   ...             [0.30, 0.03, 0.01],
   ...             [0.03, 0.26, 0.02],
   ...             [0.01, 0.02, 0.22],
   ...         ],
   ...         dtype=float,
   ...     )
   ...     s = np.array(
   ...         [
   ...             [1.0 + 0.9 * a,  0.7 * b,        0.15 * a],
   ...             [0.25 * b,       0.9 + 0.8 * b,  0.35 * a],
   ...             [0.10 * a,       0.45 * b,       0.8 + 1.0 * a],
   ...         ],
   ...         dtype=float,
   ...     )
   ...     alpha = 0.25
   ...     return c_base + alpha * (s @ s.T)
   >>> # Fiducial parameters
   >>> theta0 = np.array([1.2, -0.3])
   >>> # Build ForecastKit and compute both Fisher matrices
   >>> fk = ForecastKit(function=model, theta0=theta0, cov=cov_fn)
   >>> fisher_std = fk.fisher()
   >>> fisher_full = fk.gaussian_fisher()
   >>> # Convert to GetDist GaussianND samples for visualization
   >>> gnd_std = fk.getdist_fisher_gaussian(
   ...     fisher=fisher_std,
   ...     names=["a", "b"],
   ...     labels=[r"a", r"b"],
   ...     label="Standard Fisher",
   ... )
   >>> gnd_full = fk.getdist_fisher_gaussian(
   ...     fisher=fisher_full,
   ...     names=["a", "b"],
   ...     labels=[r"a", r"b"],
   ...     label="Full Gaussian Fisher",
   ... )
   >>> (gnd_std is not None) and (gnd_full is not None)
   True
   >>> # Plot the results
   >>> dk_yellow = "#e1af00"
   >>> dk_red = "#f21901"
   >>> line_width = 1.5
   >>> plotter = getdist_plots.get_subplot_plotter(width_inch=3.6)
   >>> plotter.settings.linewidth_contour = line_width
   >>> plotter.settings.linewidth = line_width
   >>> plotter.settings.figure_legend_frame = False
   >>> plotter.triangle_plot(
   ...     [gnd_std, gnd_full],
   ...     params=["a", "b"],
   ...     legend_labels=["Standard Fisher", "Full Fisher"],
   ...     legend_ncol=1,
   ...     filled=[False, False],
   ...     contour_colors=[dk_yellow, dk_red],
   ...     contour_lws=[line_width, line_width],
   ...     contour_ls=["-", "-"],
   ... )



.. plot::
   :include-source: False
   :width: 420

   import numpy as np
   from getdist import plots as getdist_plots

   from derivkit import ForecastKit

   def model(theta):
       a, b = theta
       return np.array([a + 0.5 * b, 0.4 * a * b, 0.8 * a + 0.3 * b], dtype=float)

   def cov_fn(theta):
       a, b = theta
       c_base = np.array(
           [
               [0.30, 0.03, 0.01],
               [0.03, 0.26, 0.02],
               [0.01, 0.02, 0.22],
           ],
           dtype=float,
       )
       s = np.array(
           [
               [1.0 + 0.9 * a,  0.7 * b,        0.15 * a],
               [0.25 * b,       0.9 + 0.8 * b,  0.35 * a],
               [0.10 * a,       0.45 * b,       0.8 + 1.0 * a],
           ],
           dtype=float,
       )
       alpha = 0.25
       return c_base + alpha * (s @ s.T)

   theta0 = np.array([1.2, -0.3])
   fk = ForecastKit(function=model, theta0=theta0, cov=cov_fn)

   fisher_std = fk.fisher()
   fisher_full = fk.gaussian_fisher()

   gnd_std = fk.getdist_fisher_gaussian(
       fisher=fisher_std,
       names=["a", "b"],
       labels=[r"a", r"b"],
       label="Standard Fisher",
   )
   gnd_full = fk.getdist_fisher_gaussian(
       fisher=fisher_full,
       names=["a", "b"],
       labels=[r"a", r"b"],
       label="Full Gaussian Fisher",
   )

   dk_yellow = "#e1af00"
   dk_red = "#f21901"
   line_width = 1.5

   plotter = getdist_plots.get_subplot_plotter(width_inch=3.6)
   plotter.settings.linewidth_contour = line_width
   plotter.settings.linewidth = line_width
   plotter.settings.figure_legend_frame = False

   plotter.triangle_plot(
       [gnd_std, gnd_full],
       params=["a", "b"],
       legend_labels=["Standard Fisher", "Full Fisher"],
       legend_ncol=1,
       filled=[False, False],
       contour_colors=[dk_yellow, dk_red],
       contour_lws=[line_width, line_width],
       contour_ls=["-", "-"],
   )


Covariance-only Fisher
----------------------

When the model mean is independent of the parameters, only the
covariance-derivative contribution remains:

.. math::

   F_{\alpha\beta}
   =
   \frac{1}{2}
   \mathrm{Tr}\!\left[
     C^{-1} C_{,\alpha} C^{-1} C_{,\beta}
   \right].

This case can be computed by setting ``function=None`` and providing
a callable covariance.

Consider two independent datasets with parameter-dependent covariances
and parameter-independent means. We compare the constraints obtained
from the first dataset alone with those obtained by combining both
datasets.

The combined Fisher matrix is

.. math::

   F_{\mathrm{A+B}} = F_{\mathrm A} + F_{\mathrm B}.

Both covariance matrices are positive definite by construction.

.. doctest:: gaussian_fisher_covariance_only

   >>> import numpy as np
   >>> from getdist import plots as getdist_plots
   >>> from derivkit import ForecastKit
   >>> def cov_a(theta):
   ...     a, b = theta
   ...     return np.diag(np.exp([a + 0.5 * b, 0.3 * a + b]))
   >>> def cov_b(theta):
   ...     a, b = theta
   ...     return np.diag(np.exp([a - 0.8 * b, 0.5 * a + b]))
   >>> theta0 = np.array([0.0, 0.0])
   >>> fk_a = ForecastKit(function=None, theta0=theta0, cov=cov_a)
   >>> fk_b = ForecastKit(function=None, theta0=theta0, cov=cov_b)
   >>> fisher_a, derivatives = fk_a.gaussian_fisher(
   ...     method="finite",
   ...     return_derivatives=True,
   ... )
   >>> fisher_b = fk_b.gaussian_fisher(method="finite")
   >>> fisher_combined = fisher_a + fisher_b
   >>> derivatives["mean"] is None
   True
   >>> derivatives["covariance"].shape
   (2, 2, 2)
   >>> np.allclose(fisher_a, [[0.545, 0.4], [0.4, 0.625]])
   True
   >>> np.allclose(fisher_combined, [[1.17, 0.25], [0.25, 1.445]])
   True
   >>> gnd_a = fk_a.getdist_fisher_gaussian(
   ...     fisher=fisher_a,
   ...     names=["a", "b"],
   ...     labels=[r"a", r"b"],
   ...     label="Dataset A",
   ... )
   >>> gnd_combined = fk_a.getdist_fisher_gaussian(
   ...     fisher=fisher_combined,
   ...     names=["a", "b"],
   ...     labels=[r"a", r"b"],
   ...     label="Datasets A+B",
   ... )
   >>> dk_yellow = "#e1af00"
   >>> dk_red = "#f21901"
   >>> line_width = 1.5
   >>> plotter = getdist_plots.get_subplot_plotter(width_inch=3.6)
   >>> plotter.settings.linewidth_contour = line_width
   >>> plotter.settings.linewidth = line_width
   >>> plotter.settings.figure_legend_frame = False
   >>> plotter.triangle_plot(
   ...     [gnd_a, gnd_combined],
   ...     params=["a", "b"],
   ...     legend_labels=["Dataset A", "Datasets A+B"],
   ...     legend_ncol=1,
   ...     filled=[False, False],
   ...     contour_colors=[dk_yellow, dk_red],
   ...     contour_lws=[line_width, line_width],
   ...     contour_ls=["-", "-"],
   ... )


.. plot::
   :include-source: False
   :width: 420

   import numpy as np
   from getdist import plots as getdist_plots

   from derivkit import ForecastKit

   def cov_a(theta):
       a, b = theta
       return np.diag(np.exp([a + 0.5 * b, 0.3 * a + b]))

   def cov_b(theta):
       a, b = theta
       return np.diag(np.exp([a - 0.8 * b, 0.5 * a + b]))

   theta0 = np.array([0.0, 0.0])

   fk_a = ForecastKit(function=None, theta0=theta0, cov=cov_a)
   fk_b = ForecastKit(function=None, theta0=theta0, cov=cov_b)

   fisher_a = fk_a.gaussian_fisher(method="finite")
   fisher_b = fk_b.gaussian_fisher(method="finite")
   fisher_combined = fisher_a + fisher_b

   gnd_a = fk_a.getdist_fisher_gaussian(
       fisher=fisher_a,
       names=["a", "b"],
       labels=[r"a", r"b"],
       label="Dataset A",
   )
   gnd_combined = fk_a.getdist_fisher_gaussian(
       fisher=fisher_combined,
       names=["a", "b"],
       labels=[r"a", r"b"],
       label="Datasets A+B",
   )

   dk_yellow = "#e1af00"
   dk_red = "#f21901"
   line_width = 1.5

   plotter = getdist_plots.get_subplot_plotter(width_inch=3.6)
   plotter.settings.linewidth_contour = line_width
   plotter.settings.linewidth = line_width
   plotter.settings.figure_legend_frame = False

   plotter.triangle_plot(
       [gnd_a, gnd_combined],
       params=["a", "b"],
       legend_labels=["Dataset A", "Datasets A+B"],
       legend_ncol=1,
       filled=[False, False],
       contour_colors=[dk_yellow, dk_red],
       contour_lws=[line_width, line_width],
       contour_ls=["-", "-"],
   )

The combined constraints are tighter because the second dataset provides
additional information through its covariance dependence, despite neither
dataset having a parameter-dependent mean.


Notes
-----

- :meth:`ForecastKit.fisher` uses a fixed covariance :math:`C(\theta_0)` and computes
  only the mean-derivative term.

- :meth:`ForecastKit.gaussian_fisher` includes the additional covariance-derivative
  contribution when a parameter-dependent covariance :math:`C(\theta)` is provided.

- For covariance-only inference, use ``function=None`` with a callable
  covariance.

- With ``return_derivatives=True``, the Gaussian Fisher matrix is returned
  together with a dictionary containing ``mean`` and ``covariance``
  derivatives. Absent derivative contributions are represented by ``None``.
