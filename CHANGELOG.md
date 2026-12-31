# Changelog

## Unreleased

### Added

* Support for first-order (Fisher) evaluation of DALI expansions.
* Exposed `LocalPolyConfig` through the top-level package.
* Added support for custom local polynomial configurations through `DerivativeKit`, `CalculusKit`, and `ForecastKit`.
* Documentation example for covariance-only Gaussian Fisher forecasts.

### Changed

* Optimized tensor contractions in Fisher and DALI forecasts, DALI bias calculations, and Fisher sampling.
* Avoided unnecessary coefficient uncertainty and derivative error calculations in local polynomial derivatives.
* Reused successful centered polynomial fits when no samples were removed.
* Reused intermediate higher-order derivatives within hyper-Hessian calculations.
* Reused covariance-weighted derivatives in forecast tensor contractions.
* Reduced redundant linear solves in Gauss–Richardson extrapolation.
* Reused unit-step finite-difference stencil coefficients.
* Reused covariance matrices and Cholesky factorizations in Fisher sampling and walker initialization.
* Avoided unnecessary quadratic likelihood calculations when loglikes are not requested.
* Optimized DALI posterior evaluation by reusing parameter displacement products and using matrix-vector contractions.
* Avoided repeated forecast tensor and systematic mismatch validation during DALI sampling.
* Centralized validation of DALI forecast orders and systematic mismatch tensors.
* Improved local polynomial regression stability through basis normalization and QR-based coefficient uncertainty estimation.
* Changed the default minimum sample count from 9 to 8 to match the default sampling grid.

* Reused singular values for covariance condition number and rank calculations.

### Fixed

* Corrected local polynomial trimming when the maximum number of removed samples is reached.
* Corrected derivative evaluation for uncentered polynomial fits.
* Corrected diagnostics for centered least-squares fallback fits.
* Added validation for non-finite polynomial fitting inputs and design matrices.
* Added explicit shape validation for derivatives used in forecast tensor contractions.
* Fixed covariance-only Gaussian Fisher forecasts when no mean function is provided.
* Fixed Gaussian Fisher derivative returns for fixed covariance, with absent derivative contributions represented by `None`.
* Improved Gaussian Fisher input validation and corrected API documentation.
* Corrected linear solves and pseudoinverses for asymmetric and approximately symmetric matrices.
* Corrected the reported regularization cutoff in covariance pseudoinverse warnings.


## v1.5.1

Released on 2026-11-16.

### Fixed

* Removed `numdifftools` from the list of dependencies, as it has not been used since 7cafc542.


## v1.5.0

Released on 2026-11-07.

### Added

* New methods to `ForecastKit`:
    * `dali_bias_tensor()`, which computes data-modelling mismatch in the DALI expansion,
    * `dali_map_shift()`, which computes the shift in the shift in the posterior MAP due to data-modelling mismatch,
    * `dali_mean_shift()`, which computes the analytic shift in the posterior mean due to data-modelling mismatch,
    * `dali_mean_response()`, which computes the semi-analytic shift in the posterior mean due to data-modelling mismatch,j
* New diagnostic utilities in `derivkit.utils.diagnostics`:
    * `matrix_diagnostics()`: matrix summary statistics and stability information,
    * `fisher_diagnostics()`: Fisher matrix summary statistics, optional Jacobian sensitivity diagnostics,
    * `dali_diagnostics()`: Directional non-linear model response diagnostics for higher-rder derivatives.

### Changed

* `ForecastKit.logposterior_dali()` and `ForecastKit.logposterior_fisher()` now admit an optional systematic data-modelling mismatch through the input `bias`.
* `ForecastKit` sampling methods can now be used with biased logposteriors.
  An additional input for systematic data-model mismatch has been added to:
    * `ForecastKit.getdist_dali_importance()`
    * `ForecastKit.getdist_dali_emcee()`
    * `ForecastKit.getdist_fisher_samples()`
    * `ForecastKit.getdist_fisher_gaussian()`
* Forecasting methods in `ForecastKit` can now optionally return the derivatives used to construct the forecast tensors, by supplying an input `return_derivatives=True`.
* `get_forecast_tensors()` can now take precomputed derivatives as an optional input, so the derivatives do not have to be recomputed with each call.
* The documentation was updated with more in-depth information about the changes in this version.


## v1.4.0

Released on 2026-10-02.

### Added

* `CalculusKit` is now able to compute hyper-Hessians of order greater than 3.
* `ForecastKit` is now able to construct DALI quadruplet tensors.
* `ForecastKit` is now able to perform DALI forecasts using the quadruplet tensors.

### Changed

* `ForecastKit.logposterior_dali()` or `ForecastKit.delta_chi2_dali()` will now compute the forecast to the highest available order if `forecast_order=None` is set.

### Removed

* `ForecastKit` will no longer issue a warning if higher-order forecasts do not use the `finite` method.


## v1.3.0

Released on 2026-09-14.

### Added

* `ForecastKit.dali()` now has a `symmetrize` option.
  A value of `True` (default) will tell derivkit to symmetrize all DALI tensors with respect to permutation of any pair of axes.
  **Note**: This implies that, in general, `Forecastkit.dali()` yields a different output compared to older versions.

### Changed

* The default derivative method of `DerivativeKit` has been changed from the adaptive fit to the local polynomial method.
* `ForecastKit` will no longer force a fallback for derivative backends.
  Instead it will warn the user about potential unwanted behaviour.

### Fixed

*  Updates the numerical factors in the chi-squared polynomial constructed in `derivkit.forecasting.expansions.build_delta_chi2_dali()`.


## v1.2.1

### Fixed

* Forced a fallback for derivative backends which washed out higher curvature.


## v1.2.0

### Added

* Added thread-safety options to `ForecastKit` and `CalculusKit`.
* Added a multiprocessing support to `parallel_execute()`, which avoids the Python GIL.
* Added input-level caching of function evaluations.

### Changed

* Exposed the $X-Y$ Gaussian Fisher matrix through `ForecastKit.xy_fisher()`.
* Improved the general documentation.


## v1.1.0

### Added

* Added caching of function and derivative values for forecasting.


## v1.0.2

### Fixed

* Fixed how `dk_kwargs` are passed to `ForecastKit`.


## v1.0.1

### Fixed

* Fixed an issue where the Hessian routine would repeatedly evaluate the input function if the function is vector-valued.
* Fixed an issue where the Hyper-Hessian routine would repeatedly evaluate the input function if the function is vector-valued.
