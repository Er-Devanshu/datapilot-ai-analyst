from dataclasses import FrozenInstanceError

import pytest

from datapilot.evaluation import (
    BENCHMARK_DATASET_NAME,
    BENCHMARK_DATASET_VERSION,
    AnalyticsEvaluator,
    AnswerEvaluator,
    EvaluationDataset,
    EvaluationObservation,
    EvaluationRunner,
    EvidenceEvaluator,
    RecordedEvaluationObservation,
    SQLEvaluator,
    load_core_benchmark,
)


@pytest.fixture
def benchmark() -> EvaluationDataset:
    return load_core_benchmark()


def test_benchmark_has_expected_metadata(
    benchmark: EvaluationDataset,
) -> None:
    assert benchmark.name == BENCHMARK_DATASET_NAME
    assert benchmark.version == BENCHMARK_DATASET_VERSION
    assert benchmark.case_count == 20


def test_benchmark_has_expected_category_distribution(
    benchmark: EvaluationDataset,
) -> None:
    counts = {
        category: sum(
            case.category == category
            for case in benchmark.cases
        )
        for category in benchmark.categories
    }

    assert counts == {
        "sql": 5,
        "analytics": 5,
        "evidence": 4,
        "answer": 6,
    }


def test_benchmark_case_ids_are_unique(
    benchmark: EvaluationDataset,
) -> None:
    case_ids = [case.case_id for case in benchmark.cases]

    assert len(case_ids) == len(set(case_ids))


def test_all_cases_use_dataset_version(
    benchmark: EvaluationDataset,
) -> None:
    assert all(
        case.dataset_version == benchmark.version
        for case in benchmark.cases
    )


def test_benchmark_cases_are_immutable(
    benchmark: EvaluationDataset,
) -> None:
    with pytest.raises(FrozenInstanceError):
        benchmark.name = "modified_dataset"  # type: ignore[misc]


def test_get_case_returns_matching_case(
    benchmark: EvaluationDataset,
) -> None:
    case = benchmark.get_case("sql-001")

    assert case.case_id == "sql-001"
    assert case.category == "sql"
    assert case.expected.expected_status == "success"


def test_get_case_rejects_unknown_case(
    benchmark: EvaluationDataset,
) -> None:
    with pytest.raises(KeyError, match="Unknown benchmark case ID"):
        benchmark.get_case("unknown-001")


@pytest.mark.parametrize(
    "case_id",
    [
        "",
        "   ",
    ],
)
def test_get_case_rejects_empty_case_id(
    benchmark: EvaluationDataset,
    case_id: str,
) -> None:
    with pytest.raises(ValueError, match="Case ID"):
        benchmark.get_case(case_id)


def test_dataset_rejects_duplicate_case_ids(
    benchmark: EvaluationDataset,
) -> None:
    duplicate_cases = benchmark.cases + (benchmark.cases[0],)

    with pytest.raises(ValueError, match="duplicate case IDs"):
        EvaluationDataset(
            name=benchmark.name,
            version=benchmark.version,
            cases=duplicate_cases,
        )


def test_dataset_rejects_cases_with_different_versions(
    benchmark: EvaluationDataset,
) -> None:
    from datapilot.evaluation.models import (
        EvaluationCase,
        EvaluationExpectation,
    )

    mismatched_case = EvaluationCase(
        case_id="version-mismatch",
        question="Test version mismatch.",
        expected=EvaluationExpectation(),
        dataset_version="2.0",
    )

    with pytest.raises(ValueError, match="dataset version"):
        EvaluationDataset(
            name=benchmark.name,
            version=benchmark.version,
            cases=(mismatched_case,),
        )


def test_dataset_rejects_non_tuple_cases() -> None:
    with pytest.raises(ValueError, match="tuple"):
        EvaluationDataset(
            name="invalid",
            version="1.0",
            cases=[],  # type: ignore[arg-type]
        )


def test_dataset_rejects_non_evaluation_case_items() -> None:
    with pytest.raises(ValueError, match="EvaluationCase"):
        EvaluationDataset(
            name="invalid",
            version="1.0",
            cases=("not-a-case",),  # type: ignore[arg-type]
        )


def test_loading_benchmark_is_deterministic() -> None:
    first = load_core_benchmark()
    second = load_core_benchmark()

    assert first == second
    assert first.cases == second.cases


def test_benchmark_cases_can_be_passed_to_evaluation_runner(
    benchmark: EvaluationDataset,
) -> None:
    result = EvaluationRunner().run(
        run_id="benchmark-test-run",
        dataset_name=benchmark.name,
        dataset_version=benchmark.version,
        cases=benchmark.cases,
        observations=(),
    )

    assert result.case_count == 20
    assert result.observed_count == 0
    assert result.missing_count == 20
    assert result.missing_case_ids == tuple(
        case.case_id for case in benchmark.cases
    )


def test_runner_matches_recorded_benchmark_observation(
    benchmark: EvaluationDataset,
) -> None:
    case = benchmark.get_case("sql-001")

    observation = EvaluationObservation(
        status="success",
        sql=case.expected.expected_sql,
        rows=(
            {"total_revenue": 125000.0},
        ),
    )

    result = EvaluationRunner().run(
        run_id="benchmark-sql-test",
        dataset_name=benchmark.name,
        dataset_version=benchmark.version,
        cases=(case,),
        observations=(
            RecordedEvaluationObservation(
                case_id=case.case_id,
                observation=observation,
            ),
        ),
    )

    assert result.case_count == 1
    assert result.observed_count == 1
    assert result.missing_count == 0
    assert result.observed_case_ids == ("sql-001",)


def test_sql_benchmark_case_is_compatible_with_sql_evaluator(
    benchmark: EvaluationDataset,
) -> None:
    case = benchmark.get_case("sql-001")

    observation = EvaluationObservation(
        status="success",
        sql="SELECT SUM(revenue) AS total_revenue FROM sales",
        rows=(
            {"total_revenue": 125000.0},
        ),
    )

    scores = SQLEvaluator().evaluate(case, observation)

    assert len(scores) == 3
    assert all(score.passed is True for score in scores)


def test_analytics_benchmark_case_is_compatible_with_analytics_evaluator(
    benchmark: EvaluationDataset,
) -> None:
    case = benchmark.get_case("analytics-001")

    observation = EvaluationObservation(
        status="success",
        analytics={
            "analysis_type": "trend",
            "metric": "revenue",
            "periods": ["2026-01", "2026-02", "2026-03"],
            "values": [100000.0, 110000.0, 125000.0],
            "direction": "increasing",
        },
    )

    scores = AnalyticsEvaluator().evaluate(case, observation)

    assert len(scores) == 1
    assert scores[0].passed is True


def test_evidence_benchmark_case_is_compatible_with_evidence_evaluator(
    benchmark: EvaluationDataset,
) -> None:
    case = benchmark.get_case("evidence-001")

    observation = EvaluationObservation(
        status="success",
        evidence_facts=(
            {
                "fact_id": "fact-revenue-march",
                "source": "sales_summary",
            },
        ),
    )

    scores = EvidenceEvaluator().evaluate(case, observation)

    assert len(scores) == 2
    assert all(score.passed is True for score in scores)


def test_answer_benchmark_case_is_compatible_with_answer_evaluator(
    benchmark: EvaluationDataset,
) -> None:
    case = benchmark.get_case("answer-002")

    observation = EvaluationObservation(
        status="success",
        answer="Revenue increased by 25%.",
        answer_validation={
            "valid": True,
            "issues": [],
        },
    )

    scores = AnswerEvaluator().evaluate(case, observation)

    assert len(scores) == 2
    assert all(score.passed is True for score in scores)


def test_benchmark_contains_positive_and_negative_sql_cases(
    benchmark: EvaluationDataset,
) -> None:
    sql_cases = [
        case for case in benchmark.cases
        if case.category == "sql"
    ]

    assert any(
        case.expected.expected_status == "success"
        for case in sql_cases
    )
    assert any(
        case.expected.expected_status == "rejected"
        for case in sql_cases
    )


def test_benchmark_contains_required_evidence_scenarios(
    benchmark: EvaluationDataset,
) -> None:
    evidence_cases = [
        case for case in benchmark.cases
        if case.category == "evidence"
    ]

    assert len(evidence_cases) == 4
    assert all(
        case.expected.required_fact_ids
        for case in evidence_cases
    )


def test_benchmark_contains_answer_grounding_scenarios(
    benchmark: EvaluationDataset,
) -> None:
    answer_cases = [
        case for case in benchmark.cases
        if case.category == "answer"
    ]

    assert len(answer_cases) == 6

    assert any(
        case.expected.expected_claim_grounding is not None
        for case in answer_cases
    )
    assert any(
        case.expected.expected_answer_validation is not None
        for case in answer_cases
    )