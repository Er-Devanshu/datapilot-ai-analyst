"""Evaluation models and utilities for DataPilot."""

from datapilot.evaluation.datasets import (
    BENCHMARK_DATASET_NAME,
    BENCHMARK_DATASET_VERSION,
    EvaluationDataset,
    load_core_benchmark,
)
from datapilot.evaluation.evaluators import (
    AnalyticsEvaluator,
    AnswerEvaluator,
    EvidenceEvaluator,
    SQLEvaluator,
)
from datapilot.evaluation.models import (
    EvaluationCase,
    EvaluationCaseResult,
    EvaluationExpectation,
    EvaluationMetricScore,
    EvaluationObservation,
    EvaluationReport,
)
from datapilot.evaluation.reporting import (
    EvaluationDomainSummary,
    EvaluationReportBuilder,
    EvaluationReportSerializer,
    EvaluationRunReport,
)
from datapilot.evaluation.runner import (
    EvaluationCaseRun,
    EvaluationRunResult,
    EvaluationRunner,
    RecordedEvaluationObservation,
)
from datapilot.evaluation.scoring import DeterministicScorer

__all__ = [
    "AnalyticsEvaluator",
    "AnswerEvaluator",
    "BENCHMARK_DATASET_NAME",
    "BENCHMARK_DATASET_VERSION",
    "DeterministicScorer",
    "EvaluationCase",
    "EvaluationCaseResult",
    "EvaluationCaseRun",
    "EvaluationDataset",
    "EvaluationDomainSummary",
    "EvaluationExpectation",
    "EvaluationMetricScore",
    "EvaluationObservation",
    "EvaluationReport",
    "EvaluationReportBuilder",
    "EvaluationReportSerializer",
    "EvaluationRunReport",
    "EvaluationRunResult",
    "EvaluationRunner",
    "EvidenceEvaluator",
    "RecordedEvaluationObservation",
    "SQLEvaluator",
    "load_core_benchmark",
]