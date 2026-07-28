import numpy as np

from zinc_ping import (
    ZINCPINGConfig,
    ZINCPINGModel,
    ZINCPINGSampler,
    make_spatial_demo,
)


def test_likelihood_and_posterior_shapes():
    locations, response, _ = make_spatial_demo(n_side=4)
    model = ZINCPINGModel(locations, response)
    eta = np.zeros(model.n)
    mean = np.full(model.n, 0.3)
    assert np.isfinite(model.occurrence_log_likelihood(eta))
    assert np.isfinite(model.prevalence_log_likelihood(mean, 3.0))
    quantities = model.posterior_quantities(eta, mean, 3.0)
    assert all(value.shape == (model.n,) for value in quantities.values())
    assert np.all((quantities["near_zero_probability"] >= 0))


def test_short_chain_is_finite_and_has_expected_shape():
    locations, response, _ = make_spatial_demo(n_side=4)
    model = ZINCPINGModel(
        locations,
        response,
        config=ZINCPINGConfig(num_ping_factors=2),
    )
    result = ZINCPINGSampler(model, seed=3).sample(
        num_results=3, burnin=2
    )
    assert result.prevalence_mean.shape == (3, model.n)
    assert np.all(np.isfinite(result.prevalence_mean))
    assert all(0.0 <= rate <= 1.0 for rate in result.acceptance_rate.values())

