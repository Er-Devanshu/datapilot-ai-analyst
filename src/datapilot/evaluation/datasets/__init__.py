"""Versioned evaluation benchmark datasets."""

from datapilot.evaluation.datasets.benchmark import (
    BENCHMARK_DATASET_NAME,
    BENCHMARK_DATASET_VERSION,
    EvaluationDataset,
    load_core_benchmark,
)

__all__ = [
    "BENCHMARK_DATASET_NAME",
    "BENCHMARK_DATASET_VERSION",
    "EvaluationDataset",
    "load_core_benchmark",
]