import numpy as np

from zinc_ping import (
    ZINCPINGConfig,
    ZINCPINGModel,
    ZINCPINGSampler,
    make_spatial_demo,
    make_ping_simulation,
    evaluate_predictions,
    stratified_train_test_indices,
    shape_diagnostics,
    make_lee_haran_semicontinuous,
)


def test_shape_diagnostics_reward_exact_surface_recovery():
    truth = np.array([0.01, 0.02, 0.04, 0.1, 0.3, 1.0, 4.0, 12.0])
    exact = shape_diagnostics(truth, truth)
    smoothed = shape_diagnostics(truth, np.full_like(truth, truth.mean()))
    assert exact["Surface_RMSE"] == 0.0
    assert exact["Tail_RMSE"] == 0.0
    assert exact["Peak_Jaccard"] == 1.0
    assert exact["Kurtosis_Error"] == 0.0
    assert smoothed["Surface_RMSE"] > 0.0
    assert smoothed["Tail_RMSE"] > 0.0


def test_unfiltered_ping_generator_reports_realized_shape():
    _, _, _, truth = make_ping_simulation(n=60, num_ping_factors=3, seed=17)
    assert np.isfinite(truth["latent_excess_kurtosis"])
    assert truth["latent_tail_ratio"] > 0.0


def test_lee_haran_semicontinuous_setting():
    locations, X, response, truth = make_lee_haran_semicontinuous(
        n_total=40, rho=0.7, phi_o=0.2, phi_p=0.2, tau2=0.1, seed=9
    )
    assert locations.shape == (40, 2)
    assert X.shape == (40, 2)
    assert response.shape == (40,)
    assert np.all(response >= 0)
    assert np.allclose(truth["beta_o"], [1.0, 1.0])
    assert np.allclose(truth["beta_p"], [1.0, 1.0])
    assert truth["rho"] == 0.7


def test_lee_haran_target_zero_rate_is_calibrated_in_expectation():
    _, _, _, truth = make_lee_haran_semicontinuous(
        n_total=100, zero_rate=0.7, seed=12
    )
    assert abs(np.mean(truth["pi"]) - 0.3) < 1e-10
    assert truth["target_zero_rate"] == 0.7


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


def test_lognormal_ping_chain_updates_prevalence_coefficients():
    locations, X, response, _ = make_lee_haran_semicontinuous(n_total=24, seed=4)
    config = ZINCPINGConfig(
        num_ping_factors=2, positive_likelihood="lognormal",
        lognormal_tau2=0.1, cross_correlation=0.7,
    )
    model = ZINCPINGModel(
        locations, response, X, X, config=config
    )
    result = ZINCPINGSampler(model, seed=4, update_lengthscales=False).sample(2, 2)
    assert result.beta_p.shape == (2, 2)
    assert np.all(np.isfinite(result.prevalence_mean))


def test_metrics_and_stratified_split():
    labels = np.array([0, 0, 0, 1, 1, 1])
    train, test = stratified_train_test_indices(labels, n_test=2, seed=1)
    assert len(train) == 4 and len(test) == 2
    assert set(labels[test]) == {0, 1}
    observed = np.array([0.0, 1.0, 0.0, 2.0])
    metrics = evaluate_predictions(
        observed,
        predicted_mean=np.array([0.1, 0.8, 0.2, 1.8]),
        occurrence_probability=np.array([0.1, 0.8, 0.2, 0.9]),
        prevalence_mean=np.array([0.2, 1.1, 0.2, 2.2]),
    )
    assert metrics["AUC"] == 1.0
    assert metrics["F1"] == 1.0
