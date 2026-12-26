from __future__ import annotations

import json

import pytest

from datapilot.evaluation import (
    BENCHMARK_DATASET_NAME,
    BENCHMARK_DATASET_VERSION,
    EvaluationObservation,
    EvaluationReportBuilder,
    EvaluationReportSerializer,
    EvaluationRunner,
    RecordedEvaluationObservation,
    load_core_benchmark,
)


@pytest.fixture
def benchmark():
    return load_core_benchmark()


def _build_recorded_observations(benchmark):
    """Create deterministic synthetic observations for every benchmark case.

    These fixtures simulate recorded system outputs. They do not execute
    the production agent or any external service.
    """

    observations = []

    for case in benchmark.cases:
        expected = case.expected

        evidence_facts = tuple(
            {
                "fact_id": fact_id,
                "source": "benchmark_fixture",
            }
            for fact_id in expected.required_fact_ids
        )

        observation = EvaluationObservation(
            status=expected.expected_status or "completed",
            sql=expected.expected_sql,
            rows=expected.expected_rows or (),
            analytics=expected.expected_analytics,
            evidence_facts=evidence_facts,
            answer=expected.expected_answer,
            answer_validation=expected.expected_answer_validation,
            claim_grounding=expected.expected_claim_grounding,
        )

        observations.append(
            RecordedEvaluationObservation(
                case_id=case.case_id,
                observation=observation,
            )
        )

    return tuple(observations)


def _build_run_report(benchmark, observations):
    """Run the benchmark through the existing evaluation pipeline."""

    run = EvaluationRunner().run(
        run_id="benchmark-e2e-001",
        dataset_name=benchmark.name,
        dataset_version=benchmark.version,
        cases=benchmark.cases,
        observations=observations,
    )

    return EvaluationReportBuilder().build(run)


def test_end_to_end_pipeline_evaluates_complete_benchmark(benchmark):
    observations = _build_recorded_observations(benchmark)

    # Reverse input order to verify that the runner matches observations
    # by case ID and preserves the original dataset order.
    report = _build_run_report(
        benchmark,
        tuple(reversed(observations)),
    )

    assert report.run_id == "benchmark-e2e-001"
    assert report.dataset_name == BENCHMARK_DATASET_NAME
    assert report.dataset_version == BENCHMARK_DATASET_VERSION

    assert report.case_count == 20
    assert report.observed_count == 20
    assert report.missing_count == 0
    assert report.missing_case_ids == ()

    assert tuple(
        result.case_id for result in report.case_results
    ) == tuple(
        case.case_id for case in benchmark.cases
    )

    assert {
        summary.domain for summary in report.domain_summaries
    } == {
        "sql",
        "analytics",
        "evidence",
        "answer",
    }

    assert report.metric_count > 0
    assert report.assessed_metric_count > 0
    assert report.metric_count == (
        report.assessed_metric_count
        + report.unassessed_metric_count
    )


def test_end_to_end_pipeline_preserves_domain_case_distribution(
    benchmark,
):
    report = _build_run_report(
        benchmark,
        _build_recorded_observations(benchmark),
    )

    domain_case_counts = {
        domain: sum(
            case.category == domain
            for case in benchmark.cases
        )
        for domain in (
            summary.domain for summary in report.domain_summaries
        )
    }

    assert domain_case_counts == {
        "sql": 5,
        "analytics": 5,
        "evidence": 4,
        "answer": 6,
    }


def test_end_to_end_pipeline_handles_partial_observation_coverage(
    benchmark,
):
    all_observations = _build_recorded_observations(benchmark)

    selected_case_ids = {
        "sql-001",
        "analytics-001",
        "evidence-001",
        "answer-001",
    }

    partial_observations = tuple(
        recorded
        for recorded in all_observations
        if recorded.case_id in selected_case_ids
    )

    report = _build_run_report(
        benchmark,
        partial_observations,
    )

    expected_missing_ids = tuple(
        case.case_id
        for case in benchmark.cases
        if case.case_id not in selected_case_ids
    )

    assert report.case_count == 20
    assert report.observed_count == 4
    assert report.missing_count == 16
    assert report.missing_case_ids == expected_missing_ids

    assert report.metric_count > 0
    assert report.unassessed_metric_count > 0


def test_end_to_end_pipeline_keeps_missing_cases_unassessed(
    benchmark,
):
    report = _build_run_report(benchmark, ())

    assert report.case_count == 20
    assert report.observed_count == 0
    assert report.missing_count == 20
    assert report.overall_score is None

    assert report.assessed_metric_count == 0
    assert report.unassessed_metric_count == report.metric_count

    assert report.passed_metric_count == 0
    assert report.failed_metric_count == 0

    assert report.missing_case_ids == tuple(
        case.case_id for case in benchmark.cases
    )


def test_end_to_end_pipeline_reports_failed_sql_evaluation(
    benchmark,
):
    case = benchmark.get_case("sql-001")

    incorrect_observation = EvaluationObservation(
        status="failed",
        sql="SELECT COUNT(*) FROM sales",
        rows=(
            {"total_revenue": 100.0},
        ),
    )

    report = _build_run_report(
        benchmark,
        (
            RecordedEvaluationObservation(
                case_id=case.case_id,
                observation=incorrect_observation,
            ),
        ),
    )

    assert report.observed_count == 1
    assert report.missing_count == 19
    assert report.failed_metric_count >= 2

    failed_metric_names = {
        failure["metric_name"]
        for failure in report.failed_metrics
    }

    assert "sql_execution_status" in failed_metric_names
    assert "sql_text_match" in failed_metric_names


def test_end_to_end_serializer_includes_complete_run_summary(
    benchmark,
):
    report = _build_run_report(
        benchmark,
        _build_recorded_observations(benchmark),
    )

    payload = EvaluationReportSerializer.to_dict(report)

    assert payload["schema_version"] == "1.0"

    assert payload["run"] == {
        "run_id": "benchmark-e2e-001",
        "dataset_name": BENCHMARK_DATASET_NAME,
        "dataset_version": BENCHMARK_DATASET_VERSION,
    }

    summary = payload["summary"]

    assert summary["case_count"] == 20
    assert summary["observed_count"] == 20
    assert summary["missing_count"] == 0
    assert summary["missing_case_ids"] == []

    assert summary["metric_count"] == report.metric_count
    assert summary["assessed_metric_count"] == (
        report.assessed_metric_count
    )
    assert summary["unassessed_metric_count"] == (
        report.unassessed_metric_count
    )


def test_end_to_end_serializer_includes_all_benchmark_cases(
    benchmark,
):
    report = _build_run_report(
        benchmark,
        _build_recorded_observations(benchmark),
    )

    payload = EvaluationReportSerializer.to_dict(report)

    serialized_case_ids = tuple(
        case["case_id"] for case in payload["cases"]
    )

    expected_case_ids = tuple(
        case.case_id for case in benchmark.cases
    )

    assert serialized_case_ids == expected_case_ids
    assert len(payload["cases"]) == 20

    assert all(
        "metrics" in case
        and "metric_count" in case
        and "assessed_metric_count" in case
        and "unassessed_metric_count" in case
        for case in payload["cases"]
    )


def test_end_to_end_serializer_produces_valid_json(
    benchmark,
):
    report = _build_run_report(
        benchmark,
        _build_recorded_observations(benchmark),
    )

    serialized = EvaluationReportSerializer.to_json(report)
    payload = json.loads(serialized)

    assert payload["schema_version"] == "1.0"
    assert payload["summary"]["case_count"] == 20


def test_end_to_end_serialization_is_deterministic(
    benchmark,
):
    observations = _build_recorded_observations(benchmark)

    first_report = _build_run_report(
        benchmark,
        observations,
    )

    second_report = _build_run_report(
        benchmark,
        observations,
    )

    first_json = EvaluationReportSerializer.to_json(first_report)
    second_json = EvaluationReportSerializer.to_json(second_report)

    assert first_json == second_json


def test_end_to_end_report_contains_no_unexpected_failures(
    benchmark,
):
    report = _build_run_report(
        benchmark,
        _build_recorded_observations(benchmark),
    )

    assert report.failed_metrics == ()

    assert report.failed_metric_count == 0