import pytest

from datapilot.evaluation import (
    EvaluationCase,
    EvaluationCaseResult,
    EvaluationExpectation,
    EvaluationMetricScore,
    EvaluationObservation,
    EvaluationReport,
)


def test_evaluation_expectation_accepts_structured_outputs():
    expectation = EvaluationExpectation(
        expected_status="completed",
        expected_sql="SELECT SUM(revenue) FROM fact_sales",
        expected_rows=({"revenue": 1500},),
        expected_analytics={"analysis_type": "trend"},
        required_fact_ids=("fact-001",),
        expected_answer="Revenue increased.",
        expected_visualization={"chart_type": "line"},
    )

    assert expectation.expected_status == "completed"
    assert expectation.required_fact_ids == ("fact-001",)
    assert expectation.expected_rows == ({"revenue": 1500},)


def test_evaluation_expectation_rejects_invalid_rows():
    with pytest.raises(ValueError, match="Expected rows"):
        EvaluationExpectation(
            expected_rows=("not-a-mapping",),
        )


def test_evaluation_case_accepts_valid_case():
    case = EvaluationCase(
        case_id="trend-001",
        question="How did revenue change?",
        expected=EvaluationExpectation(
            expected_status="completed",
        ),
        input_data={"region": "West"},
        category="analytics",
        tags=("trend", "revenue"),
        dataset_version="1.0",
    )

    assert case.case_id == "trend-001"
    assert case.category == "analytics"
    assert case.tags == ("trend", "revenue")


def test_evaluation_case_rejects_empty_question():
    with pytest.raises(ValueError, match="Question"):
        EvaluationCase(
            case_id="case-001",
            question=" ",
            expected=EvaluationExpectation(),
        )


def test_evaluation_case_rejects_invalid_expected_type():
    with pytest.raises(
        ValueError,
        match="EvaluationExpectation",
    ):
        EvaluationCase(
            case_id="case-001",
            question="Test question",
            expected={},
        )


def test_evaluation_observation_accepts_recorded_outputs():
    observation = EvaluationObservation(
        status="completed",
        sql="SELECT SUM(revenue) FROM fact_sales",
        rows=({"revenue": 1500},),
        analytics={"analysis_type": "trend"},
        evidence_facts=(
            {
                "fact_id": "fact-001",
                "metric": "revenue",
                "value": 1500,
            },
        ),
        answer="Revenue increased.",
        answer_validation={"valid": True},
        claim_grounding={"assessment_status": "valid"},
        visualization={"chart_type": "line"},
        runtime_ms=125.5,
    )

    assert observation.status == "completed"
    assert observation.rows[0]["revenue"] == 1500
    assert observation.runtime_ms == 125.5


@pytest.mark.parametrize(
    "runtime_ms",
    [-1, float("inf"), float("nan"), True, "100"],
)
def test_evaluation_observation_rejects_invalid_runtime(runtime_ms):
    with pytest.raises(ValueError, match="Runtime"):
        EvaluationObservation(
            status="completed",
            runtime_ms=runtime_ms,
        )


def test_evaluation_observation_rejects_invalid_evidence_facts():
    with pytest.raises(ValueError, match="Observed evidence facts"):
        EvaluationObservation(
            status="completed",
            evidence_facts=("invalid",),
        )


def test_metric_score_accepts_valid_score():
    score = EvaluationMetricScore(
        metric_name="answer_accuracy",
        score=0.9,
        passed=True,
        details="Expected and observed answers match.",
        weight=2.0,
    )

    assert score.metric_name == "answer_accuracy"
    assert score.score == 0.9
    assert score.passed is True
    assert score.weight == 2.0


@pytest.mark.parametrize(
    "score",
    [-0.1, 1.1, float("inf"), float("nan"), True],
)
def test_metric_score_rejects_invalid_score(score):
    with pytest.raises(ValueError, match="between 0 and 1"):
        EvaluationMetricScore(
            metric_name="accuracy",
            score=score,
            passed=True,
        )


@pytest.mark.parametrize(
    "weight",
    [0, -1, float("inf"), float("nan"), True],
)
def test_metric_score_rejects_invalid_weight(weight):
    with pytest.raises(ValueError, match="greater than zero"):
        EvaluationMetricScore(
            metric_name="accuracy",
            score=0.8,
            passed=True,
            weight=weight,
        )


def test_case_result_passes_when_all_metrics_pass():
    result = EvaluationCaseResult(
        case_id="case-001",
        scores=(
            EvaluationMetricScore("sql", 1.0, True),
            EvaluationMetricScore("answer", 0.9, True),
        ),
    )

    assert result.passed is True


def test_case_result_fails_when_any_metric_fails():
    result = EvaluationCaseResult(
        case_id="case-001",
        scores=(
            EvaluationMetricScore("sql", 1.0, True),
            EvaluationMetricScore("answer", 0.4, False),
        ),
    )

    assert result.passed is False


def test_case_result_is_unassessed_without_scores():
    result = EvaluationCaseResult(
        case_id="case-001",
        scores=(),
    )

    assert result.passed is None
    assert result.weighted_score is None


def test_case_result_is_unassessed_when_metric_is_unassessed():
    result = EvaluationCaseResult(
        case_id="case-001",
        scores=(
            EvaluationMetricScore("sql", 1.0, True),
            EvaluationMetricScore("answer", 0.0, None),
        ),
    )

    assert result.passed is None


def test_case_result_calculates_weighted_score():
    result = EvaluationCaseResult(
        case_id="case-001",
        scores=(
            EvaluationMetricScore(
                metric_name="sql",
                score=1.0,
                passed=True,
                weight=1.0,
            ),
            EvaluationMetricScore(
                metric_name="answer",
                score=0.5,
                passed=False,
                weight=3.0,
            ),
        ),
    )

    assert result.weighted_score == pytest.approx(0.625)


def test_report_aggregates_case_results():
    report = EvaluationReport(
        run_id="run-001",
        dataset_name="initial-benchmark",
        dataset_version="1.0",
        case_results=(
            EvaluationCaseResult(
                case_id="case-001",
                scores=(
                    EvaluationMetricScore("sql", 1.0, True),
                    EvaluationMetricScore("answer", 0.8, True),
                ),
            ),
            EvaluationCaseResult(
                case_id="case-002",
                scores=(
                    EvaluationMetricScore("sql", 0.0, False),
                    EvaluationMetricScore("answer", 0.5, False),
                ),
            ),
            EvaluationCaseResult(
                case_id="case-003",
                scores=(),
            ),
        ),
    )

    assert report.case_count == 3
    assert report.passed_cases == 1
    assert report.failed_cases == 1
    assert report.unscored_cases == 1
    assert report.overall_score == pytest.approx(0.575)


def test_report_returns_none_when_no_metrics_are_scored():
    report = EvaluationReport(
        run_id="run-001",
        dataset_name="empty-benchmark",
        dataset_version="1.0",
        case_results=(
            EvaluationCaseResult(
                case_id="case-001",
                scores=(),
            ),
        ),
    )

    assert report.overall_score is None
    assert report.unscored_cases == 1


def test_report_rejects_duplicate_case_ids():
    result = EvaluationCaseResult(
        case_id="case-001",
        scores=(),
    )

    with pytest.raises(ValueError, match="duplicate case IDs"):
        EvaluationReport(
            run_id="run-001",
            dataset_name="benchmark",
            dataset_version="1.0",
            case_results=(result, result),
        )


def test_report_rejects_invalid_case_result():
    with pytest.raises(ValueError, match="EvaluationCaseResult"):
        EvaluationReport(
            run_id="run-001",
            dataset_name="benchmark",
            dataset_version="1.0",
            case_results=({},),
        )