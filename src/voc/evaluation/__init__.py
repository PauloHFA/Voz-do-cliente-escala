"""Avaliação no conjunto de ouro (Precisão, Recall, F1, Kappa) e benchmarks de custo/volume."""

from voc.evaluation.benchmark import run_cost_benchmark, run_volume_stress_test
from voc.evaluation.golden_set import (
    create_golden_sample,
    create_stratified_golden_sample,
    evaluate_predictions,
)

__all__ = [
    "create_golden_sample",
    "create_stratified_golden_sample",
    "evaluate_predictions",
    "run_cost_benchmark",
    "run_volume_stress_test",
]
