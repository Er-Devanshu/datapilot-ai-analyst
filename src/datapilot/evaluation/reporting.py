from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from datapilot.evaluation.evaluators import (
    AnalyticsEvaluator,
    AnswerEvaluator,
    EvidenceEvaluator,
    SQLEvaluator,
)
from datapilot.evaluation.models import (
    EvaluationCaseResult,
    EvaluationMetricScore,
    EvaluationReport,
)
from datapilot.evaluation.runner import EvaluationRunResult


def _weighted_score(
    scores: tuple[EvaluationMetricScore, ...],
) -> float | None:
    """Calculate a weighted score using assessed metrics only."""

    assessed_scores = tuple(
        score for score in scores if score.passed is not None
    )

    if not assessed_scores:
        return None

    total_weight = sum(score.weight for score in assessed_scores)

    if total_weight <= 0:
        return None

    weighted_total = sum(
        score.score * score.weight
        for score in assessed_scores
    )

    return weighted_total / total_weight


@dataclass(frozen=True)
class EvaluationDomainSummary:
    """Aggregate metric outcomes for one evaluation domain."""

    domain: str
    metric_count: int
    assessed_metric_count: int
    unassessed_metric_count: int
    passed_metric_count: int
    failed_metric_count: int
    score: float | None

    def __post_init__(self) -> None:
        if not isinstance(self.domain, str) or not self.domain.strip():
            raise ValueError("Domain must be a non-empty string.")

        counts = (
            self.metric_count,
            self.assessed_metric_count,
            self.unassessed_metric_count,
            self.passed_metric_count,
            self.failed_metric_count,
        )

        if any(
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < 0
            for value in counts
        ):
            raise ValueError("Domain metric counts must be non-negative integers.")

        if (
            self.assessed_metric_count + self.unassessed_metric_count
            != self.metric_count
        ):
            raise ValueError(
                "Assessed and unassessed counts must equal metric count."
            )

        if (
            self.passed_metric_count + self.failed_metric_count
            != self.assessed_metric_count
        ):
            raise ValueError(
                "Passed and failed counts must equal assessed metric count."
            )

        if self.score is not None:
            if (
                isinstance(self.score, bool)
                or not isinstance(self.score, (int, float))
                or not 0.0 <= self.score <= 1.0
            ):
                raise ValueError(
                    "Domain score must be between 0 and 1 or None."
                )

        if self.assessed_metric_count == 0 and self.score is not None:
            raise ValueError(
                "A domain without assessed metrics cannot have a score."
            )

        if self.assessed_metric_count > 0 and self.score is None:
            raise ValueError(
                "A domain with assessed metrics must have a score."
            )


@dataclass(frozen=True)
class EvaluationRunReport:
    """Complete evaluation report with domain and run-level metadata."""

    evaluation_report: EvaluationReport
    domain_summaries: tuple[EvaluationDomainSummary, ...]
    observed_count: int
    missing_count: int
    missing_case_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.evaluation_report, EvaluationReport):
            raise ValueError(
                "Evaluation report must be an EvaluationReport."
            )

        if not isinstance(self.domain_summaries, tuple):
            raise ValueError("Domain summaries must be a tuple.")

        if not all(
            isinstance(summary, EvaluationDomainSummary)
            for summary in self.domain_summaries
        ):
            raise ValueError(
                "Every domain summary must be an EvaluationDomainSummary."
            )

        if (
            isinstance(self.observed_count, bool)
            or not isinstance(self.observed_count, int)
            or self.observed_count < 0
        ):
            raise ValueError("Observed count must be a non-negative integer.")

        if (
            isinstance(self.missing_count, bool)
            or not isinstance(self.missing_count, int)
            or self.missing_count < 0
        ):
            raise ValueError("Missing count must be a non-negative integer.")

        if not isinstance(self.missing_case_ids, tuple):
            raise ValueError("Missing case IDs must be a tuple.")

        if any(
            not isinstance(case_id, str) or not case_id.strip()
            for case_id in self.missing_case_ids
        ):
            raise ValueError(
                "Every missing case ID must be a non-empty string."
            )

        if self.missing_count != len(self.missing_case_ids):
            raise ValueError(
                "Missing count must equal the number of missing case IDs."
            )

        if (
            self.observed_count + self.missing_count
            != self.evaluation_report.case_count
        ):
            raise ValueError(
                "Observed and missing counts must equal report case count."
            )

        domain_names = [
            summary.domain for summary in self.domain_summaries
        ]

        if len(domain_names) != len(set(domain_names)):
            raise ValueError(
                "Report cannot contain duplicate domain summaries."
            )

    @property
    def run_id(self) -> str:
        return self.evaluation_report.run_id

    @property
    def dataset_name(self) -> str:
        return self.evaluation_report.dataset_name

    @property
    def dataset_version(self) -> str:
        return self.evaluation_report.dataset_version

    @property
    def case_results(self) -> tuple[EvaluationCaseResult, ...]:
        return self.evaluation_report.case_results

    @property
    def case_count(self) -> int:
        return self.evaluation_report.case_count

    @property
    def passed_cases(self) -> int:
        return self.evaluation_report.passed_cases

    @property
    def failed_cases(self) -> int:
        return self.evaluation_report.failed_cases

    @property
    def unscored_cases(self) -> int:
        return self.evaluation_report.unscored_cases

    @property
    def overall_score(self) -> float | None:
        """Return the weighted score across assessed metrics only."""

        all_scores = tuple(
            score
            for case_result in self.case_results
            for score in case_result.scores
        )

        return _weighted_score(all_scores)

    @property
    def metric_count(self) -> int:
        return sum(
            len(case_result.scores)
            for case_result in self.case_results
        )

    @property
    def assessed_metric_count(self) -> int:
        return sum(
            score.passed is not None
            for case_result in self.case_results
            for score in case_result.scores
        )

    @property
    def unassessed_metric_count(self) -> int:
        return self.metric_count - self.assessed_metric_count

    @property
    def passed_metric_count(self) -> int:
        return sum(
            score.passed is True
            for case_result in self.case_results
            for score in case_result.scores
        )

    @property
    def failed_metric_count(self) -> int:
        return sum(
            score.passed is False
            for case_result in self.case_results
            for score in case_result.scores
        )

    @property
    def failed_metrics(self) -> tuple[dict[str, str], ...]:
        """Return the metric failures with their case IDs and details."""

        failures = []

        for case_result in self.case_results:
            for score in case_result.scores:
                if score.passed is False:
                    failures.append(
                        {
                            "case_id": case_result.case_id,
                            "metric_name": score.metric_name,
                            "details": score.details,
                        }
                    )

        return tuple(failures)


class EvaluationReportBuilder:
    """Build reports from an evaluation run and recorded observations."""

    def __init__(self) -> None:
        self._evaluators = (
            ("sql", SQLEvaluator()),
            ("analytics", AnalyticsEvaluator()),
            ("evidence", EvidenceEvaluator()),
            ("answer", AnswerEvaluator()),
        )

    def build(
        self,
        run: EvaluationRunResult,
    ) -> EvaluationRunReport:
        """Evaluate recorded cases and construct an aggregate report."""

        if not isinstance(run, EvaluationRunResult):
            raise ValueError(
                "Run must be an EvaluationRunResult."
            )

        case_results: list[EvaluationCaseResult] = []
        scores_by_domain: dict[
            str,
            list[EvaluationMetricScore],
        ] = {
            domain: []
            for domain, _ in self._evaluators
        }

        for case_run in run.case_runs:
            case_scores: list[EvaluationMetricScore] = []

            for domain, evaluator in self._evaluators:
                domain_scores = evaluator.evaluate(
                    case_run.case,
                    case_run.observation,
                )

                scores_by_domain[domain].extend(domain_scores)
                case_scores.extend(domain_scores)

            case_results.append(
                EvaluationCaseResult(
                    case_id=case_run.case.case_id,
                    scores=tuple(case_scores),
                )
            )

        evaluation_report = EvaluationReport(
            run_id=run.run_id,
            dataset_name=run.dataset_name,
            dataset_version=run.dataset_version,
            case_results=tuple(case_results),
        )

        domain_summaries = tuple(
            self._build_domain_summary(domain, tuple(scores))
            for domain, scores in scores_by_domain.items()
        )

        return EvaluationRunReport(
            evaluation_report=evaluation_report,
            domain_summaries=domain_summaries,
            observed_count=run.observed_count,
            missing_count=run.missing_count,
            missing_case_ids=run.missing_case_ids,
        )

    @staticmethod
    def _build_domain_summary(
        domain: str,
        scores: tuple[EvaluationMetricScore, ...],
    ) -> EvaluationDomainSummary:
        """Build one domain's aggregate metrics."""

        assessed = tuple(
            score for score in scores if score.passed is not None
        )

        unassessed_count = len(scores) - len(assessed)

        return EvaluationDomainSummary(
            domain=domain,
            metric_count=len(scores),
            assessed_metric_count=len(assessed),
            unassessed_metric_count=unassessed_count,
            passed_metric_count=sum(
                score.passed is True for score in assessed
            ),
            failed_metric_count=sum(
                score.passed is False for score in assessed
            ),
            score=_weighted_score(scores),
        )


class EvaluationReportSerializer:
    """Serialize evaluation reports into JSON-compatible structures."""

    @staticmethod
    def to_dict(report: EvaluationRunReport) -> dict[str, Any]:
        """Convert an evaluation report into a JSON-compatible dictionary."""

        if not isinstance(report, EvaluationRunReport):
            raise ValueError(
                "Report must be an EvaluationRunReport."
            )

        cases = []

        for case_result in report.case_results:
            cases.append(
                {
                    "case_id": case_result.case_id,
                    "passed": case_result.passed,
                    "weighted_score": _weighted_score(
                        case_result.scores
                    ),
                    "metric_count": len(case_result.scores),
                    "assessed_metric_count": sum(
                        score.passed is not None
                        for score in case_result.scores
                    ),
                    "unassessed_metric_count": sum(
                        score.passed is None
                        for score in case_result.scores
                    ),
                    "failed_metrics": [
                        score.metric_name
                        for score in case_result.scores
                        if score.passed is False
                    ],
                    "metrics": [
                        {
                            "name": score.metric_name,
                            "score": score.score,
                            "passed": score.passed,
                            "weight": score.weight,
                            "details": score.details,
                        }
                        for score in case_result.scores
                    ],
                }
            )

        domains = [
            {
                "domain": summary.domain,
                "metric_count": summary.metric_count,
                "assessed_metric_count": (
                    summary.assessed_metric_count
                ),
                "unassessed_metric_count": (
                    summary.unassessed_metric_count
                ),
                "passed_metric_count": summary.passed_metric_count,
                "failed_metric_count": summary.failed_metric_count,
                "score": summary.score,
            }
            for summary in report.domain_summaries
        ]

        return {
            "schema_version": "1.0",
            "run": {
                "run_id": report.run_id,
                "dataset_name": report.dataset_name,
                "dataset_version": report.dataset_version,
            },
            "summary": {
                "case_count": report.case_count,
                "observed_count": report.observed_count,
                "missing_count": report.missing_count,
                "missing_case_ids": list(report.missing_case_ids),
                "passed_cases": report.passed_cases,
                "failed_cases": report.failed_cases,
                "unscored_cases": report.unscored_cases,
                "overall_score": report.overall_score,
                "metric_count": report.metric_count,
                "assessed_metric_count": (
                    report.assessed_metric_count
                ),
                "unassessed_metric_count": (
                    report.unassessed_metric_count
                ),
                "passed_metric_count": report.passed_metric_count,
                "failed_metric_count": report.failed_metric_count,
            },
            "domains": domains,
            "failures": list(report.failed_metrics),
            "cases": cases,
        }

    @classmethod
    def to_json(
        cls,
        report: EvaluationRunReport,
        *,
        indent: int = 2,
    ) -> str:
        """Serialize a report as deterministic JSON."""

        if (
            isinstance(indent, bool)
            or not isinstance(indent, int)
            or indent < 0
        ):
            raise ValueError("Indent must be a non-negative integer.")

        return json.dumps(
            cls.to_dict(report),
            indent=indent,
            sort_keys=True,
            allow_nan=False,
        )