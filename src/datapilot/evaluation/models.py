from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import Mapping


def _validate_non_empty_string(value: object, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string.")


def _validate_optional_string(
    value: object,
    field_name: str,
) -> None:
    if value is not None:
        _validate_non_empty_string(value, field_name)


def _validate_mapping(
    value: object,
    field_name: str,
) -> None:
    if not isinstance(value, Mapping):
        raise ValueError(f"{field_name} must be a mapping.")


def _validate_mapping_tuple(
    value: object,
    field_name: str,
) -> None:
    if not isinstance(value, tuple):
        raise ValueError(f"{field_name} must be a tuple.")

    if not all(isinstance(item, Mapping) for item in value):
        raise ValueError(
            f"Every item in {field_name} must be a mapping."
        )


def _validate_string_tuple(
    value: object,
    field_name: str,
) -> None:
    if not isinstance(value, tuple):
        raise ValueError(f"{field_name} must be a tuple.")

    for item in value:
        _validate_non_empty_string(item, field_name)


@dataclass(frozen=True)
class EvaluationExpectation:
    """Expected outputs and constraints for one evaluation case."""

    expected_status: str | None = None
    expected_sql: str | None = None
    expected_rows: tuple[Mapping[str, object], ...] | None = None
    expected_analytics: Mapping[str, object] | None = None
    required_fact_ids: tuple[str, ...] = ()
    expected_answer: str | None = None
    expected_answer_validation: Mapping[str, object] | None = None
    expected_claim_grounding: Mapping[str, object] | None = None
    expected_visualization: Mapping[str, object] | None = None

    def __post_init__(self) -> None:
        """Validate the expected outcome structure."""

        _validate_optional_string(
            self.expected_status,
            "Expected status",
        )
        _validate_optional_string(
            self.expected_sql,
            "Expected SQL",
        )
        _validate_optional_string(
            self.expected_answer,
            "Expected answer",
        )

        if self.expected_rows is not None:
            _validate_mapping_tuple(
                self.expected_rows,
                "Expected rows",
            )

        for field_name in (
            "expected_analytics",
            "expected_answer_validation",
            "expected_claim_grounding",
            "expected_visualization",
        ):
            value = getattr(self, field_name)
            if value is not None:
                _validate_mapping(value, field_name)

        _validate_string_tuple(
            self.required_fact_ids,
            "Required fact IDs",
        )


@dataclass(frozen=True)
class EvaluationCase:
    """One reproducible question and its expected outcome."""

    case_id: str
    question: str
    expected: EvaluationExpectation
    input_data: Mapping[str, object] = field(default_factory=dict)
    category: str = "general"
    tags: tuple[str, ...] = ()
    dataset_version: str = "1.0"

    def __post_init__(self) -> None:
        """Validate the evaluation case."""

        _validate_non_empty_string(self.case_id, "Case ID")
        _validate_non_empty_string(self.question, "Question")
        _validate_non_empty_string(self.category, "Category")
        _validate_non_empty_string(
            self.dataset_version,
            "Dataset version",
        )

        if not isinstance(self.expected, EvaluationExpectation):
            raise ValueError(
                "Expected outcome must be an EvaluationExpectation."
            )

        _validate_mapping(self.input_data, "Input data")
        _validate_string_tuple(self.tags, "Tags")


@dataclass(frozen=True)
class EvaluationObservation:
    """Recorded outputs produced by one system execution."""

    status: str
    sql: str | None = None
    rows: tuple[Mapping[str, object], ...] = ()
    analytics: Mapping[str, object] | None = None
    evidence_facts: tuple[Mapping[str, object], ...] = ()
    answer: str | None = None
    answer_validation: Mapping[str, object] | None = None
    claim_grounding: Mapping[str, object] | None = None
    visualization: Mapping[str, object] | None = None
    runtime_ms: float | None = None
    error: str | None = None

    def __post_init__(self) -> None:
        """Validate the recorded observation."""

        _validate_non_empty_string(self.status, "Observation status")
        _validate_optional_string(self.sql, "Observed SQL")
        _validate_optional_string(self.answer, "Observed answer")
        _validate_optional_string(self.error, "Observed error")

        _validate_mapping_tuple(self.rows, "Observed rows")
        _validate_mapping_tuple(
            self.evidence_facts,
            "Observed evidence facts",
        )

        for field_name in (
            "analytics",
            "answer_validation",
            "claim_grounding",
            "visualization",
        ):
            value = getattr(self, field_name)
            if value is not None:
                _validate_mapping(value, field_name)

        if self.runtime_ms is not None:
            if (
                isinstance(self.runtime_ms, bool)
                or not isinstance(self.runtime_ms, (int, float))
                or not isfinite(self.runtime_ms)
                or self.runtime_ms < 0
            ):
                raise ValueError(
                    "Runtime must be a finite, non-negative number."
                )


@dataclass(frozen=True)
class EvaluationMetricScore:
    """One deterministic metric result for an evaluation case."""

    metric_name: str
    score: float
    passed: bool | None
    details: str = ""
    weight: float = 1.0

    def __post_init__(self) -> None:
        """Validate the metric score."""

        _validate_non_empty_string(
            self.metric_name,
            "Metric name",
        )

        if (
            isinstance(self.score, bool)
            or not isinstance(self.score, (int, float))
            or not isfinite(self.score)
            or not 0.0 <= self.score <= 1.0
        ):
            raise ValueError(
                "Metric score must be a finite number between 0 and 1."
            )

        if self.passed is not None and not isinstance(self.passed, bool):
            raise ValueError("Metric passed must be a boolean or None.")

        if not isinstance(self.details, str):
            raise ValueError("Metric details must be a string.")

        if (
            isinstance(self.weight, bool)
            or not isinstance(self.weight, (int, float))
            or not isfinite(self.weight)
            or self.weight <= 0
        ):
            raise ValueError(
                "Metric weight must be a finite number greater than zero."
            )


@dataclass(frozen=True)
class EvaluationCaseResult:
    """All metric results for one evaluated case."""

    case_id: str
    scores: tuple[EvaluationMetricScore, ...]

    def __post_init__(self) -> None:
        """Validate the case result."""

        _validate_non_empty_string(self.case_id, "Case result ID")

        if not isinstance(self.scores, tuple):
            raise ValueError("Case scores must be provided as a tuple.")

        if not all(
            isinstance(score, EvaluationMetricScore)
            for score in self.scores
        ):
            raise ValueError(
                "Every case score must be an EvaluationMetricScore."
            )

    @property
    def passed(self) -> bool | None:
        """Return the aggregate pass state for this case."""

        if not self.scores:
            return None

        if any(score.passed is False for score in self.scores):
            return False

        if any(score.passed is None for score in self.scores):
            return None

        return True

    @property
    def weighted_score(self) -> float | None:
        """Return the weighted mean of metric scores."""

        if not self.scores:
            return None

        total_weight = sum(score.weight for score in self.scores)

        if total_weight <= 0:
            return None

        weighted_total = sum(
            score.score * score.weight
            for score in self.scores
        )

        return weighted_total / total_weight


@dataclass(frozen=True)
class EvaluationReport:
    """Aggregate results from one evaluation run."""

    run_id: str
    dataset_name: str
    dataset_version: str
    case_results: tuple[EvaluationCaseResult, ...]

    def __post_init__(self) -> None:
        """Validate the evaluation report."""

        _validate_non_empty_string(self.run_id, "Run ID")
        _validate_non_empty_string(
            self.dataset_name,
            "Dataset name",
        )
        _validate_non_empty_string(
            self.dataset_version,
            "Dataset version",
        )

        if not isinstance(self.case_results, tuple):
            raise ValueError(
                "Case results must be provided as a tuple."
            )

        if not all(
            isinstance(result, EvaluationCaseResult)
            for result in self.case_results
        ):
            raise ValueError(
                "Every report entry must be an EvaluationCaseResult."
            )

        case_ids = [result.case_id for result in self.case_results]
        if len(case_ids) != len(set(case_ids)):
            raise ValueError(
                "Evaluation report cannot contain duplicate case IDs."
            )

    @property
    def case_count(self) -> int:
        """Return the number of cases in the report."""

        return len(self.case_results)

    @property
    def passed_cases(self) -> int:
        """Return the number of cases that passed all assessed metrics."""

        return sum(result.passed is True for result in self.case_results)

    @property
    def failed_cases(self) -> int:
        """Return the number of cases with at least one failed metric."""

        return sum(result.passed is False for result in self.case_results)

    @property
    def unscored_cases(self) -> int:
        """Return the number of cases without a complete pass/fail result."""

        return sum(result.passed is None for result in self.case_results)

    @property
    def overall_score(self) -> float | None:
        """Return the weighted mean across all scored case metrics."""

        weighted_total = 0.0
        total_weight = 0.0

        for case_result in self.case_results:
            for score in case_result.scores:
                weighted_total += score.score * score.weight
                total_weight += score.weight

        if total_weight == 0:
            return None

        return weighted_total / total_weight