import pytest

from datapilot.evaluation import (
    AnalyticsEvaluator,
    AnswerEvaluator,
    EvaluationCase,
    EvaluationExpectation,
    EvaluationObservation,
    EvidenceEvaluator,
    SQLEvaluator,
)


def _case(
    expected: EvaluationExpectation,
    case_id: str = "case-001",
) -> EvaluationCase:
    return EvaluationCase(
        case_id=case_id,
        question="Evaluate this DataPilot result.",
        expected=expected,
    )


def _observation(**kwargs) -> EvaluationObservation:
    return EvaluationObservation(
        status=kwargs.pop("status", "completed"),
        **kwargs,
    )


# SQL evaluator


def test_sql_evaluator_scores_expected_sql_status_and_rows():
    case = _case(
        EvaluationExpectation(
            expected_status="completed",
            expected_sql="SELECT SUM(revenue) FROM fact_sales",
            expected_rows=({"revenue": 1500},),
        )
    )
    observation = _observation(
        sql="SELECT SUM(revenue) FROM fact_sales",
        rows=({"revenue": 1500.0},),
    )

    scores = SQLEvaluator().evaluate(case, observation)

    assert [score.metric_name for score in scores] == [
        "sql_execution_status",
        "sql_text_match",
        "sql_result_match",
    ]
    assert all(score.passed is True for score in scores)


def test_sql_evaluator_detects_sql_text_mismatch():
    case = _case(
        EvaluationExpectation(
            expected_sql="SELECT SUM(revenue) FROM fact_sales",
        )
    )
    observation = _observation(
        sql="SELECT AVG(revenue) FROM fact_sales",
    )

    scores = SQLEvaluator().evaluate(case, observation)

    assert len(scores) == 1
    assert scores[0].metric_name == "sql_text_match"
    assert scores[0].passed is False


def test_sql_evaluator_detects_result_mismatch():
    case = _case(
        EvaluationExpectation(
            expected_rows=({"revenue": 1500},),
        )
    )
    observation = _observation(
        rows=({"revenue": 1200},),
    )

    scores = SQLEvaluator().evaluate(case, observation)

    assert scores[0].metric_name == "sql_result_match"
    assert scores[0].passed is False


def test_sql_evaluator_marks_missing_observation_not_assessed():
    case = _case(
        EvaluationExpectation(
            expected_status="completed",
            expected_sql="SELECT 1",
            expected_rows=({"value": 1},),
        )
    )

    scores = SQLEvaluator().evaluate(case, None)

    assert len(scores) == 3
    assert all(score.passed is None for score in scores)


def test_sql_evaluator_returns_no_scores_without_expectations():
    case = _case(EvaluationExpectation())

    assert SQLEvaluator().evaluate(
        case,
        _observation(),
    ) == ()


def test_sql_evaluator_rejects_invalid_case():
    with pytest.raises(ValueError, match="EvaluationCase"):
        SQLEvaluator().evaluate({}, None)


def test_sql_evaluator_rejects_invalid_observation():
    case = _case(EvaluationExpectation())

    with pytest.raises(ValueError, match="EvaluationObservation"):
        SQLEvaluator().evaluate(case, {})


# Analytics evaluator


def test_analytics_evaluator_scores_matching_analytics():
    expected = {
        "analysis_type": "trend",
        "metric": "revenue",
        "aggregation": "sum",
        "current_value": 1500,
    }
    case = _case(
        EvaluationExpectation(
            expected_analytics=expected,
        )
    )
    observation = _observation(
        analytics={
            "analysis_type": "trend",
            "metric": "revenue",
            "aggregation": "sum",
            "current_value": 1500.0,
        }
    )

    scores = AnalyticsEvaluator().evaluate(case, observation)

    assert len(scores) == 1
    assert scores[0].metric_name == "analytics_result_match"
    assert scores[0].passed is True


def test_analytics_evaluator_detects_aggregation_mismatch():
    case = _case(
        EvaluationExpectation(
            expected_analytics={
                "analysis_type": "trend",
                "aggregation": "sum",
            }
        )
    )
    observation = _observation(
        analytics={
            "analysis_type": "trend",
            "aggregation": "mean",
        }
    )

    scores = AnalyticsEvaluator().evaluate(case, observation)

    assert scores[0].passed is False


def test_analytics_evaluator_marks_missing_output_not_assessed():
    case = _case(
        EvaluationExpectation(
            expected_analytics={"analysis_type": "trend"},
        )
    )

    scores = AnalyticsEvaluator().evaluate(case, None)

    assert scores[0].passed is None


def test_analytics_evaluator_skips_unspecified_expectation():
    case = _case(EvaluationExpectation())

    assert AnalyticsEvaluator().evaluate(
        case,
        _observation(),
    ) == ()


def test_analytics_evaluator_rejects_invalid_case():
    with pytest.raises(ValueError, match="EvaluationCase"):
        AnalyticsEvaluator().evaluate({}, None)


def test_analytics_evaluator_rejects_invalid_observation():
    case = _case(EvaluationExpectation())

    with pytest.raises(ValueError, match="EvaluationObservation"):
        AnalyticsEvaluator().evaluate(case, {})


# Evidence evaluator


def test_evidence_evaluator_scores_full_fact_coverage():
    case = _case(
        EvaluationExpectation(
            required_fact_ids=("fact-001", "fact-002"),
        )
    )
    observation = _observation(
        evidence_facts=(
            {"fact_id": "fact-001", "source": "analytics"},
            {"fact_id": "fact-002", "source": "analytics"},
        )
    )

    scores = EvidenceEvaluator().evaluate(case, observation)

    assert len(scores) == 2
    assert scores[0].metric_name == "evidence_fact_coverage"
    assert scores[0].score == 1.0
    assert scores[0].passed is True
    assert scores[1].metric_name == "evidence_provenance_integrity"
    assert scores[1].passed is True


def test_evidence_evaluator_scores_partial_fact_coverage():
    case = _case(
        EvaluationExpectation(
            required_fact_ids=(
                "fact-001",
                "fact-002",
                "fact-003",
                "fact-004",
            ),
        )
    )
    observation = _observation(
        evidence_facts=(
            {"fact_id": "fact-001", "source": "analytics"},
            {"fact_id": "fact-003", "source": "analytics"},
        )
    )

    scores = EvidenceEvaluator().evaluate(case, observation)

    coverage = scores[0]

    assert coverage.score == 0.5
    assert coverage.passed is False
    assert "fact-002" in coverage.details
    assert "fact-004" in coverage.details


def test_evidence_evaluator_detects_missing_provenance():
    case = _case(
        EvaluationExpectation(
            required_fact_ids=("fact-001",),
        )
    )
    observation = _observation(
        evidence_facts=(
            {"fact_id": "fact-001"},
        )
    )

    scores = EvidenceEvaluator().evaluate(case, observation)

    provenance = scores[1]

    assert provenance.metric_name == "evidence_provenance_integrity"
    assert provenance.score == 0.0
    assert provenance.passed is False


def test_evidence_evaluator_detects_duplicate_fact_ids():
    case = _case(
        EvaluationExpectation(
            required_fact_ids=("fact-001",),
        )
    )
    observation = _observation(
        evidence_facts=(
            {"fact_id": "fact-001", "source": "analytics"},
            {"fact_id": "fact-001", "source": "analytics"},
        )
    )

    scores = EvidenceEvaluator().evaluate(case, observation)

    provenance = scores[1]

    assert provenance.passed is False
    assert "duplicate fact IDs" in provenance.details


def test_evidence_evaluator_marks_missing_observation_not_assessed():
    case = _case(
        EvaluationExpectation(
            required_fact_ids=("fact-001",),
        )
    )

    scores = EvidenceEvaluator().evaluate(case, None)

    assert len(scores) == 1
    assert scores[0].metric_name == "evidence_fact_coverage"
    assert scores[0].passed is None


def test_evidence_evaluator_skips_unspecified_expectations_without_facts():
    case = _case(EvaluationExpectation())

    assert EvidenceEvaluator().evaluate(
        case,
        _observation(),
    ) == ()


def test_evidence_evaluator_can_check_provenance_without_required_ids():
    case = _case(EvaluationExpectation())
    observation = _observation(
        evidence_facts=(
            {"fact_id": "fact-001", "source": "analytics"},
        )
    )

    scores = EvidenceEvaluator().evaluate(case, observation)

    assert len(scores) == 1
    assert scores[0].metric_name == "evidence_provenance_integrity"
    assert scores[0].passed is True


def test_evidence_evaluator_rejects_invalid_case():
    with pytest.raises(ValueError, match="EvaluationCase"):
        EvidenceEvaluator().evaluate({}, None)


def test_evidence_evaluator_rejects_invalid_observation():
    case = _case(EvaluationExpectation())

    with pytest.raises(ValueError, match="EvaluationObservation"):
        EvidenceEvaluator().evaluate(case, {})


# Answer evaluator


def test_answer_evaluator_scores_expected_answer():
    case = _case(
        EvaluationExpectation(
            expected_answer="Revenue increased by 10%.",
        )
    )
    observation = _observation(
        answer="Revenue increased by 10%.",
    )

    scores = AnswerEvaluator().evaluate(case, observation)

    assert len(scores) == 1
    assert scores[0].metric_name == "answer_text_match"
    assert scores[0].passed is True


def test_answer_evaluator_detects_answer_mismatch():
    case = _case(
        EvaluationExpectation(
            expected_answer="Revenue increased by 10%.",
        )
    )
    observation = _observation(
        answer="Revenue increased by 20%.",
    )

    scores = AnswerEvaluator().evaluate(case, observation)

    assert scores[0].passed is False


def test_answer_evaluator_scores_answer_validation():
    expected_validation = {
        "valid": True,
        "errors": [],
    }
    case = _case(
        EvaluationExpectation(
            expected_answer_validation=expected_validation,
        )
    )
    observation = _observation(
        answer_validation={
            "valid": True,
            "errors": [],
        }
    )

    scores = AnswerEvaluator().evaluate(case, observation)

    assert len(scores) == 1
    assert scores[0].metric_name == "answer_validation_match"
    assert scores[0].passed is True


def test_answer_evaluator_detects_validation_mismatch():
    case = _case(
        EvaluationExpectation(
            expected_answer_validation={"valid": True},
        )
    )
    observation = _observation(
        answer_validation={"valid": False},
    )

    scores = AnswerEvaluator().evaluate(case, observation)

    assert scores[0].passed is False


def test_answer_evaluator_scores_claim_grounding():
    expected_grounding = {
        "assessment_status": "valid",
    }
    case = _case(
        EvaluationExpectation(
            expected_claim_grounding=expected_grounding,
        )
    )
    observation = _observation(
        claim_grounding={
            "assessment_status": "valid",
        }
    )

    scores = AnswerEvaluator().evaluate(case, observation)

    assert len(scores) == 1
    assert scores[0].metric_name == "claim_grounding_match"
    assert scores[0].passed is True


def test_answer_evaluator_detects_claim_grounding_mismatch():
    case = _case(
        EvaluationExpectation(
            expected_claim_grounding={
                "assessment_status": "valid",
            }
        )
    )
    observation = _observation(
        claim_grounding={
            "assessment_status": "invalid",
        }
    )

    scores = AnswerEvaluator().evaluate(case, observation)

    assert scores[0].passed is False


def test_answer_evaluator_scores_all_answer_dimensions():
    case = _case(
        EvaluationExpectation(
            expected_answer="Revenue increased.",
            expected_answer_validation={"valid": True},
            expected_claim_grounding={
                "assessment_status": "valid",
            },
        )
    )
    observation = _observation(
        answer="Revenue increased.",
        answer_validation={"valid": True},
        claim_grounding={
            "assessment_status": "valid",
        },
    )

    scores = AnswerEvaluator().evaluate(case, observation)

    assert len(scores) == 3
    assert all(score.passed is True for score in scores)


def test_answer_evaluator_marks_missing_observation_not_assessed():
    case = _case(
        EvaluationExpectation(
            expected_answer="Revenue increased.",
            expected_answer_validation={"valid": True},
            expected_claim_grounding={
                "assessment_status": "valid",
            },
        )
    )

    scores = AnswerEvaluator().evaluate(case, None)

    assert len(scores) == 3
    assert all(score.passed is None for score in scores)


def test_answer_evaluator_skips_unspecified_expectations():
    case = _case(EvaluationExpectation())

    assert AnswerEvaluator().evaluate(
        case,
        _observation(),
    ) == ()


def test_answer_evaluator_rejects_invalid_case():
    with pytest.raises(ValueError, match="EvaluationCase"):
        AnswerEvaluator().evaluate({}, None)


def test_answer_evaluator_rejects_invalid_observation():
    case = _case(EvaluationExpectation())

    with pytest.raises(ValueError, match="EvaluationObservation"):
        AnswerEvaluator().evaluate(case, {})