"""Tests for reuse of Fisher sampling matrix decompositions."""

from unittest.mock import patch

import numpy as np
import pytest

from derivkit.forecasting.getdist_fisher_samples import (
    fisher_to_getdist_samples,
)
from derivkit.forecasting.sampling_utils import (
    init_walkers_from_fisher,
)


@pytest.mark.parametrize("bias", [None, np.array([0.1, 0.2])])
def test_fisher_sampling_single_pseudoinverse(bias):
    """Tests that Fisher sampling computes the covariance only once."""
    with patch("numpy.linalg.pinv", wraps=np.linalg.pinv) as pinv:
        fisher_to_getdist_samples(
            np.zeros(2),
            np.eye(2),
            names=["x", "y"],
            labels=["x", "y"],
            bias=bias,
            n_samples=1000,
            seed=42,
        )

    assert pinv.call_count == 1


def test_walker_initialization_reuses_factorization():
    """Tests that bounded walker initialization reuses matrix decompositions."""
    with (
        patch("numpy.linalg.pinv", wraps=np.linalg.pinv) as pinv,
        patch(
            "numpy.linalg.cholesky",
            wraps=np.linalg.cholesky,
        ) as chol,
    ):
        walkers = init_walkers_from_fisher(
            np.zeros(2),
            np.eye(2),
            n_walkers=100,
            init_scale=0.2,
            seed=42,
            sampler_bounds=[(-0.2, 0.2), (-0.2, 0.2)],
        )

    assert walkers.shape == (100, 2)
    assert pinv.call_count == 1
    assert chol.call_count == 1


def test_fisher_sampling_skips_unused_loglikes():
    """Tests that disabling loglikes avoids the quadratic likelihood calculation."""
    with patch(
        "derivkit.forecasting.getdist_fisher_samples.np.einsum",
        wraps=np.einsum,
    ) as einsum:
        samples = fisher_to_getdist_samples(
            np.zeros(2),
            np.eye(2),
            names=["x", "y"],
            labels=["x", "y"],
            n_samples=1000,
            seed=42,
            store_loglikes=False,
        )

    assert samples.loglikes is None
    assert not any(
        call.args[0] == "ni,ij,nj->n"
        for call in einsum.call_args_list
    )
