from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from datapilot.evaluation.models import (
    EvaluationCase,
    EvaluationMetricScore,
    EvaluationObservation,
)
from datapilot.evaluation.scoring import DeterministicScorer


class SQLEvaluator:
    """Evaluate recorded SQL outputs and execution results."""

    def __init__(
        self,
        scorer: DeterministicScorer | None = None,
    ) -> None:
        self.scorer = scorer or DeterministicScorer()

    def evaluate(
        self,
        case: EvaluationCase,
        observation: EvaluationObservation | None,
    ) -> tuple[EvaluationMetricScore, ...]:
        """Evaluate SQL text, execution status, and result rows."""

        if not isinstance(case, EvaluationCase):
            raise ValueError("Case must be an EvaluationCase.")

        if (
            observation is not None
            and not isinstance(observation, EvaluationObservation)
        ):
            raise ValueError(
                "Observation must be an EvaluationObservation or None."
            )

        scores: list[EvaluationMetricScore] = []
        expected = case.expected

        if expected.expected_status is not None:
            scores.append(
                self.scorer.score_exact_match(
                    metric_name="sql_execution_status",
                    expected=expected.expected_status,
                    observed=(
                        observation.status
                        if observation is not None
                        else None
                    ),
                )
            )

        if expected.expected_sql is not None:
            scores.append(
                self.scorer.score_exact_match(
                    metric_name="sql_text_match",
                    expected=expected.expected_sql,
                    observed=(
                        observation.sql
                        if observation is not None
                        else None
                    ),
                )
            )

        if expected.expected_rows is not None:
            scores.append(
                self.scorer.score_sequence_match(
                    metric_name="sql_result_match",
                    expected=expected.expected_rows,
                    observed=(
                        observation.rows
                        if observation is not None
                        else None
                    ),
                )
            )

        return tuple(scores)


class AnalyticsEvaluator:
    """Evaluate recorded analytical outputs."""

    def __init__(
        self,
        scorer: DeterministicScorer | None = None,
    ) -> None:
        self.scorer = scorer or DeterministicScorer()

    def evaluate(
        self,
        case: EvaluationCase,
        observation: EvaluationObservation | None,
    ) -> tuple[EvaluationMetricScore, ...]:
        """Compare expected and observed analytical structures."""

        if not isinstance(case, EvaluationCase):
            raise ValueError("Case must be an EvaluationCase.")

        if (
            observation is not None
            and not isinstance(observation, EvaluationObservation)
        ):
            raise ValueError(
                "Observation must be an EvaluationObservation or None."
            )

        if case.expected.expected_analytics is None:
            return ()

        return (
            self.scorer.score_mapping_match(
                metric_name="analytics_result_match",
                expected=case.expected.expected_analytics,
                observed=(
                    observation.analytics
                    if observation is not None
                    else None
                ),
            ),
        )


class EvidenceEvaluator:
    """Evaluate evidence coverage and provenance integrity."""

    def evaluate(
        self,
        case: EvaluationCase,
        observation: EvaluationObservation | None,
    ) -> tuple[EvaluationMetricScore, ...]:
        """Evaluate required facts and recorded fact provenance."""

        if not isinstance(case, EvaluationCase):
            raise ValueError("Case must be an EvaluationCase.")

        if (
            observation is not None
            and not isinstance(observation, EvaluationObservation)
        ):
            raise ValueError(
                "Observation must be an EvaluationObservation or None."
            )

        scores: list[EvaluationMetricScore] = []
        required_fact_ids = case.expected.required_fact_ids

        if required_fact_ids:
            if observation is None:
                scores.append(
                    EvaluationMetricScore(
                        metric_name="evidence_fact_coverage",
                        score=0.0,
                        passed=None,
                        details=(
                            "Not assessed: evidence observation "
                            "is unavailable."
                        ),
                    )
                )
            else:
                observed_fact_ids = {
                    fact.get("fact_id")
                    for fact in observation.evidence_facts
                    if isinstance(fact.get("fact_id"), str)
                    and fact.get("fact_id", "").strip()
                }

                matched_fact_ids = (
                    set(required_fact_ids) & observed_fact_ids
                )
                coverage = (
                    len(matched_fact_ids) / len(required_fact_ids)
                )
                missing_fact_ids = sorted(
                    set(required_fact_ids) - observed_fact_ids
                )
                passed = not missing_fact_ids

                details = (
                    "All required evidence facts are present."
                    if passed
                    else (
                        "Some required evidence facts are missing. "
                        f"Missing fact IDs: {missing_fact_ids}."
                    )
                )

                scores.append(
                    EvaluationMetricScore(
                        metric_name="evidence_fact_coverage",
                        score=coverage,
                        passed=passed,
                        details=details,
                    )
                )

        if observation is not None and observation.evidence_facts:
            facts = observation.evidence_facts
            fact_ids = [
                fact.get("fact_id")
                for fact in facts
                if isinstance(fact.get("fact_id"), str)
                and fact.get("fact_id", "").strip()
            ]

            valid_provenance_count = sum(
                1
                for fact in facts
                if (
                    isinstance(fact.get("fact_id"), str)
                    and bool(fact.get("fact_id", "").strip())
                    and isinstance(fact.get("source"), str)
                    and bool(fact.get("source", "").strip())
                )
            )

            unique_fact_ids = len(fact_ids) == len(set(fact_ids))
            provenance_ratio = (
                valid_provenance_count / len(facts)
            )
            passed = (
                valid_provenance_count == len(facts)
                and unique_fact_ids
            )

            details = (
                "Every evidence fact has a non-empty fact ID "
                "and source, with no duplicate fact IDs."
                if passed
                else (
                    "Evidence provenance is incomplete or contains "
                    "duplicate fact IDs. "
                    f"Facts with valid provenance: "
                    f"{valid_provenance_count}/{len(facts)}; "
                    f"unique fact IDs: {unique_fact_ids}."
                )
            )

            scores.append(
                EvaluationMetricScore(
                    metric_name="evidence_provenance_integrity",
                    score=provenance_ratio,
                    passed=passed,
                    details=details,
                )
            )

        return tuple(scores)


class AnswerEvaluator:
    """Evaluate answer text, validation, and claim-grounding outcomes."""

    def __init__(
        self,
        scorer: DeterministicScorer | None = None,
    ) -> None:
        self.scorer = scorer or DeterministicScorer()

    def evaluate(
        self,
        case: EvaluationCase,
        observation: EvaluationObservation | None,
    ) -> tuple[EvaluationMetricScore, ...]:
        """Compare expected and observed answer-related outcomes."""

        if not isinstance(case, EvaluationCase):
            raise ValueError("Case must be an EvaluationCase.")

        if (
            observation is not None
            and not isinstance(observation, EvaluationObservation)
        ):
            raise ValueError(
                "Observation must be an EvaluationObservation or None."
            )

        expected = case.expected
        scores: list[EvaluationMetricScore] = []

        if expected.expected_answer is not None:
            scores.append(
                self.scorer.score_exact_match(
                    metric_name="answer_text_match",
                    expected=expected.expected_answer,
                    observed=(
                        observation.answer
                        if observation is not None
                        else None
                    ),
                )
            )

        if expected.expected_answer_validation is not None:
            scores.append(
                self.scorer.score_mapping_match(
                    metric_name="answer_validation_match",
                    expected=expected.expected_answer_validation,
                    observed=(
                        observation.answer_validation
                        if observation is not None
                        else None
                    ),
                )
            )

        if expected.expected_claim_grounding is not None:
            scores.append(
                self.scorer.score_mapping_match(
                    metric_name="claim_grounding_match",
                    expected=expected.expected_claim_grounding,
                    observed=(
                        observation.claim_grounding
                        if observation is not None
                        else None
                    ),
                )
            )

        return tuple(scores)