import json

import pytest

from datapilot.evaluation import (
    EvaluationCase,
    EvaluationExpectation,
    EvaluationObservation,
    EvaluationRunner,
    RecordedEvaluationObservation,
)
from datapilot.evaluation.reporting import (
    EvaluationDomainSummary,
    EvaluationReportBuilder,
    EvaluationReportSerializer,
    EvaluationRunReport,
)


def _case(
    case_id: str,
    expected: EvaluationExpectation,
) -> EvaluationCase:
    return EvaluationCase(
        case_id=case_id,
        question="Evaluate this analytical request.",
        expected=expected,
    )


def _observation(**kwargs) -> EvaluationObservation:
    return EvaluationObservation(
        status=kwargs.pop("status", "completed"),
        **kwargs,
    )


def _run(cases, observations):
    return EvaluationRunner().run(
        run_id="run-001",
        dataset_name="sales-benchmark",
        dataset_version="1.0",
        cases=cases,
        observations=observations,
    )


# Domain summary


def test_domain_summary_accepts_valid_counts():
    summary = EvaluationDomainSummary(
        domain="sql",
        metric_count=4,
        assessed_metric_count=3,
        unassessed_metric_count=1,
        passed_metric_count=2,
        failed_metric_count=1,
        score=2 / 3,
    )

    assert summary.domain == "sql"
    assert summary.metric_count == 4
    assert summary.assessed_metric_count == 3
    assert summary.unassessed_metric_count == 1
    assert summary.passed_metric_count == 2
    assert summary.failed_metric_count == 1


def test_domain_summary_rejects_inconsistent_assessed_counts():
    with pytest.raises(ValueError, match="equal metric count"):
        EvaluationDomainSummary(
            domain="sql",
            metric_count=4,
            assessed_metric_count=2,
            unassessed_metric_count=1,
            passed_metric_count=1,
            failed_metric_count=1,
            score=0.5,
        )


def test_domain_summary_rejects_inconsistent_pass_counts():
    with pytest.raises(ValueError, match="equal assessed metric count"):
        EvaluationDomainSummary(
            domain="sql",
            metric_count=3,
            assessed_metric_count=3,
            unassessed_metric_count=0,
            passed_metric_count=1,
            failed_metric_count=1,
            score=0.5,
        )


def test_domain_summary_allows_unassessed_domain_without_score():
    summary = EvaluationDomainSummary(
        domain="answer",
        metric_count=2,
        assessed_metric_count=0,
        unassessed_metric_count=2,
        passed_metric_count=0,
        failed_metric_count=0,
        score=None,
    )

    assert summary.score is None


def test_domain_summary_rejects_score_when_nothing_was_assessed():
    with pytest.raises(ValueError, match="cannot have a score"):
        EvaluationDomainSummary(
            domain="answer",
            metric_count=2,
            assessed_metric_count=0,
            unassessed_metric_count=2,
            passed_metric_count=0,
            failed_metric_count=0,
            score=0.0,
        )


def test_domain_summary_rejects_missing_score_when_assessed():
    with pytest.raises(ValueError, match="must have a score"):
        EvaluationDomainSummary(
            domain="answer",
            metric_count=1,
            assessed_metric_count=1,
            unassessed_metric_count=0,
            passed_metric_count=1,
            failed_metric_count=0,
            score=None,
        )


# Report builder


def test_report_builder_builds_all_four_domains():
    case = _case(
        "case-001",
        EvaluationExpectation(
            expected_status="completed",
            expected_sql="SELECT 1",
            expected_rows=({"value": 1},),
            expected_analytics={
                "analysis_type": "trend",
            },
            required_fact_ids=("fact-001",),
            expected_answer="Revenue increased.",
            expected_answer_validation={"valid": True},
            expected_claim_grounding={
                "assessment_status": "valid",
            },
        ),
    )
    observation = _observation(
        sql="SELECT 1",
        rows=({"value": 1.0},),
        analytics={
            "analysis_type": "trend",
        },
        evidence_facts=(
            {
                "fact_id": "fact-001",
                "source": "analytics",
            },
        ),
        answer="Revenue increased.",
        answer_validation={"valid": True},
        claim_grounding={
            "assessment_status": "valid",
        },
    )

    report = EvaluationReportBuilder().build(
        _run(
            [case],
            [
                RecordedEvaluationObservation(
                    case_id="case-001",
                    observation=observation,
                )
            ],
        )
    )

    assert report.case_count == 1
    assert report.observed_count == 1
    assert report.missing_count == 0
    assert report.passed_cases == 1
    assert report.failed_cases == 0
    assert report.unscored_cases == 0

    assert [item.domain for item in report.domain_summaries] == [
        "sql",
        "analytics",
        "evidence",
        "answer",
    ]

    assert all(
        item.score == 1.0
        for item in report.domain_summaries
    )


def test_report_builder_preserves_dataset_metadata():
    report = EvaluationReportBuilder().build(
        _run([], [])
    )

    assert report.run_id == "run-001"
    assert report.dataset_name == "sales-benchmark"
    assert report.dataset_version == "1.0"


def test_report_builder_counts_missing_observations():
    cases = [
        _case(
            "case-001",
            EvaluationExpectation(
                expected_status="completed",
                expected_answer="Revenue increased.",
            ),
        ),
        _case(
            "case-002",
            EvaluationExpectation(
                expected_status="completed",
            ),
        ),
    ]

    report = EvaluationReportBuilder().build(
        _run(cases, [])
    )

    assert report.case_count == 2
    assert report.observed_count == 0
    assert report.missing_count == 2
    assert report.missing_case_ids == (
        "case-001",
        "case-002",
    )
    assert report.unscored_cases == 2


def test_report_builder_keeps_missing_metrics_unassessed():
    case = _case(
        "case-001",
        EvaluationExpectation(
            expected_status="completed",
            expected_analytics={"analysis_type": "trend"},
            required_fact_ids=("fact-001",),
            expected_answer="Revenue increased.",
        ),
    )

    report = EvaluationReportBuilder().build(
        _run([case], [])
    )

    assert report.metric_count == 4
    assert report.assessed_metric_count == 0
    assert report.unassessed_metric_count == 4
    assert report.overall_score is None
    assert report.passed_metric_count == 0
    assert report.failed_metric_count == 0


def test_report_builder_does_not_count_unassessed_as_passed():
    case = _case(
        "case-001",
        EvaluationExpectation(
            expected_status="completed",
            expected_answer="Revenue increased.",
        ),
    )

    report = EvaluationReportBuilder().build(
        _run([case], [])
    )

    assert report.passed_metric_count == 0
    assert report.failed_metric_count == 0
    assert report.unassessed_metric_count == 2
    assert report.overall_score is None


def test_report_builder_excludes_unassessed_metrics_from_score():
    cases = [
        _case(
            "case-001",
            EvaluationExpectation(
                expected_status="completed",
            ),
        ),
        _case(
            "case-002",
            EvaluationExpectation(
                expected_status="completed",
            ),
        ),
        _case(
            "case-003",
            EvaluationExpectation(
                expected_status="completed",
            ),
        ),
    ]

    observations = [
        RecordedEvaluationObservation(
            case_id="case-001",
            observation=_observation(status="completed"),
        ),
        RecordedEvaluationObservation(
            case_id="case-002",
            observation=_observation(status="failed"),
        ),
    ]

    report = EvaluationReportBuilder().build(
        _run(cases, observations)
    )

    sql_summary = next(
        item
        for item in report.domain_summaries
        if item.domain == "sql"
    )

    assert sql_summary.metric_count == 3
    assert sql_summary.assessed_metric_count == 2
    assert sql_summary.unassessed_metric_count == 1
    assert sql_summary.passed_metric_count == 1
    assert sql_summary.failed_metric_count == 1
    assert sql_summary.score == 0.5
    assert report.overall_score == 0.5


def test_report_builder_reports_failed_metrics():
    case = _case(
        "case-001",
        EvaluationExpectation(
            expected_status="completed",
            expected_sql="SELECT 1",
        ),
    )
    observation = _observation(
        status="failed",
        sql="SELECT 2",
    )

    report = EvaluationReportBuilder().build(
        _run(
            [case],
            [
                RecordedEvaluationObservation(
                    case_id="case-001",
                    observation=observation,
                )
            ],
        )
    )

    assert report.failed_metric_count == 2
    assert len(report.failed_metrics) == 2
    assert {
        item["metric_name"]
        for item in report.failed_metrics
    } == {
        "sql_execution_status",
        "sql_text_match",
    }


def test_report_builder_handles_empty_run():
    report = EvaluationReportBuilder().build(
        _run([], [])
    )

    assert report.case_count == 0
    assert report.observed_count == 0
    assert report.missing_count == 0
    assert report.overall_score is None
    assert report.domain_summaries
    assert all(
        summary.metric_count == 0
        and summary.score is None
        for summary in report.domain_summaries
    )


def test_report_builder_rejects_invalid_run():
    with pytest.raises(ValueError, match="EvaluationRunResult"):
        EvaluationReportBuilder().build({})


# Report serialization


def test_serializer_returns_expected_top_level_sections():
    report = EvaluationReportBuilder().build(
        _run([], [])
    )

    payload = EvaluationReportSerializer.to_dict(report)

    assert payload["schema_version"] == "1.0"
    assert set(payload) == {
        "schema_version",
        "run",
        "summary",
        "domains",
        "failures",
        "cases",
    }


def test_serializer_includes_run_metadata():
    report = EvaluationReportBuilder().build(
        _run([], [])
    )

    payload = EvaluationReportSerializer.to_dict(report)

    assert payload["run"] == {
        "run_id": "run-001",
        "dataset_name": "sales-benchmark",
        "dataset_version": "1.0",
    }


def test_serializer_includes_domain_summaries():
    case = _case(
        "case-001",
        EvaluationExpectation(
            expected_status="completed",
        ),
    )
    observation = _observation(status="completed")

    report = EvaluationReportBuilder().build(
        _run(
            [case],
            [
                RecordedEvaluationObservation(
                    case_id="case-001",
                    observation=observation,
                )
            ],
        )
    )

    payload = EvaluationReportSerializer.to_dict(report)

    sql_domain = next(
        item
        for item in payload["domains"]
        if item["domain"] == "sql"
    )

    assert sql_domain["metric_count"] == 1
    assert sql_domain["assessed_metric_count"] == 1
    assert sql_domain["unassessed_metric_count"] == 0
    assert sql_domain["passed_metric_count"] == 1
    assert sql_domain["failed_metric_count"] == 0
    assert sql_domain["score"] == 1.0


def test_serializer_includes_case_metric_details():
    case = _case(
        "case-001",
        EvaluationExpectation(
            expected_status="completed",
            expected_sql="SELECT 1",
        ),
    )
    observation = _observation(
        status="failed",
        sql="SELECT 2",
    )

    report = EvaluationReportBuilder().build(
        _run(
            [case],
            [
                RecordedEvaluationObservation(
                    case_id="case-001",
                    observation=observation,
                )
            ],
        )
    )

    payload = EvaluationReportSerializer.to_dict(report)
    case_payload = payload["cases"][0]

    assert case_payload["case_id"] == "case-001"
    assert case_payload["passed"] is False
    assert case_payload["metric_count"] == 2
    assert case_payload["assessed_metric_count"] == 2
    assert case_payload["unassessed_metric_count"] == 0
    assert set(case_payload["failed_metrics"]) == {
        "sql_execution_status",
        "sql_text_match",
    }
    assert len(case_payload["metrics"]) == 2


def test_serializer_includes_missing_case_ids():
    case = _case(
        "case-001",
        EvaluationExpectation(
            expected_status="completed",
        ),
    )

    report = EvaluationReportBuilder().build(
        _run([case], [])
    )

    payload = EvaluationReportSerializer.to_dict(report)

    assert payload["summary"]["missing_count"] == 1
    assert payload["summary"]["missing_case_ids"] == [
        "case-001"
    ]


def test_serializer_preserves_unassessed_metric_state():
    case = _case(
        "case-001",
        EvaluationExpectation(
            expected_status="completed",
        ),
    )

    report = EvaluationReportBuilder().build(
        _run([case], [])
    )

    payload = EvaluationReportSerializer.to_dict(report)
    metric = payload["cases"][0]["metrics"][0]

    assert metric["passed"] is None
    assert metric["score"] == 0.0
    assert payload["summary"]["unassessed_metric_count"] == 1
    assert payload["summary"]["passed_metric_count"] == 0
    assert payload["summary"]["overall_score"] is None


def test_serializer_produces_valid_json():
    report = EvaluationReportBuilder().build(
        _run([], [])
    )

    serialized = EvaluationReportSerializer.to_json(report)
    payload = json.loads(serialized)

    assert payload["schema_version"] == "1.0"


def test_serializer_produces_deterministic_json():
    report = EvaluationReportBuilder().build(
        _run([], [])
    )

    first = EvaluationReportSerializer.to_json(report)
    second = EvaluationReportSerializer.to_json(report)

    assert first == second


def test_serializer_supports_custom_indentation():
    report = EvaluationReportBuilder().build(
        _run([], [])
    )

    serialized = EvaluationReportSerializer.to_json(
        report,
        indent=4,
    )

    assert "\n    " in serialized


def test_serializer_rejects_negative_indentation():
    report = EvaluationReportBuilder().build(
        _run([], [])
    )

    with pytest.raises(ValueError, match="Indent"):
        EvaluationReportSerializer.to_json(
            report,
            indent=-1,
        )


def test_serializer_rejects_boolean_indentation():
    report = EvaluationReportBuilder().build(
        _run([], [])
    )

    with pytest.raises(ValueError, match="Indent"):
        EvaluationReportSerializer.to_json(
            report,
            indent=True,
        )


def test_serializer_rejects_invalid_report():
    with pytest.raises(ValueError, match="EvaluationRunReport"):
        EvaluationReportSerializer.to_dict({})


# Report validation


def test_run_report_rejects_invalid_evaluation_report():
    with pytest.raises(ValueError, match="EvaluationReport"):
        EvaluationRunReport(
            evaluation_report={},
            domain_summaries=(),
            observed_count=0,
            missing_count=0,
            missing_case_ids=(),
        )


def test_run_report_rejects_inconsistent_missing_count():
    report = EvaluationReportBuilder().build(
        _run([], [])
    )

    with pytest.raises(ValueError, match="Missing count"):
        EvaluationRunReport(
            evaluation_report=report.evaluation_report,
            domain_summaries=report.domain_summaries,
            observed_count=0,
            missing_count=1,
            missing_case_ids=(),
        )


def test_run_report_rejects_duplicate_domain_summaries():
    report = EvaluationReportBuilder().build(
        _run([], [])
    )

    with pytest.raises(ValueError, match="duplicate domain"):
        EvaluationRunReport(
            evaluation_report=report.evaluation_report,
            domain_summaries=(
                report.domain_summaries[0],
                report.domain_summaries[0],
            ),
            observed_count=0,
            missing_count=0,
            missing_case_ids=(),
        )