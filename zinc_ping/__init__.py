"""GPflow implementation of the ZINC--PING spatial model."""

from .model import ZINCPINGConfig, ZINCPINGModel
from .evaluation import evaluate_predictions, stratified_train_test_indices
from .prediction import predict_held_out
from .sampler import MCMCResult, ZINCPINGSampler
from .benchmark import SimulationScenario, run_repeated_benchmark, shape_diagnostics
from .baselines import fit_classical_baselines
from .synthetic import (
    make_lee_haran_semicontinuous,
    make_ping_simulation,
    make_spatial_demo,
)

__all__ = [
    "MCMCResult",
    "SimulationScenario",
    "run_repeated_benchmark",
    "shape_diagnostics",
    "fit_classical_baselines",
    "ZINCPINGConfig",
    "ZINCPINGModel",
    "ZINCPINGSampler",
    "make_spatial_demo",
    "make_ping_simulation",
    "make_lee_haran_semicontinuous",
    "evaluate_predictions",
    "stratified_train_test_indices",
    "predict_held_out",
]
