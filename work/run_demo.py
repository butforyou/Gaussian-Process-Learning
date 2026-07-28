"""Command-line smoke demo for the ZINC--PING implementation."""

from zinc_ping import (
    ZINCPINGConfig,
    ZINCPINGModel,
    ZINCPINGSampler,
    make_spatial_demo,
)


def main() -> None:
    locations, response, _ = make_spatial_demo(n_side=6)
    model = ZINCPINGModel(
        locations,
        response,
        config=ZINCPINGConfig(num_ping_factors=2),
    )
    result = ZINCPINGSampler(model, seed=11).sample(
        num_results=10, burnin=10
    )
    means = result.posterior_mean()
    print(f"observations={model.n}, zeros={(response == 0).sum()}")
    print(f"mean occurrence probability={means['occurrence_probability'].mean():.3f}")
    print(f"mean near-zero probability={means['near_zero_probability'].mean():.3f}")
    print(f"acceptance rates={result.acceptance_rate}")


if __name__ == "__main__":
    main()

