from __future__ import annotations

from dataclasses import dataclass

from datapilot.evaluation.models import (
    EvaluationCase,
    EvaluationExpectation,
)


BENCHMARK_DATASET_NAME = "datapilot_core_benchmark"
BENCHMARK_DATASET_VERSION = "1.0"


@dataclass(frozen=True)
class EvaluationDataset:
    """A versioned, immutable collection of evaluation cases."""

    name: str
    version: str
    cases: tuple[EvaluationCase, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Dataset name must be a non-empty string.")

        if not isinstance(self.version, str) or not self.version.strip():
            raise ValueError("Dataset version must be a non-empty string.")

        if not isinstance(self.cases, tuple):
            raise ValueError("Dataset cases must be provided as a tuple.")

        if not all(isinstance(case, EvaluationCase) for case in self.cases):
            raise ValueError("Every dataset item must be an EvaluationCase.")

        case_ids = [case.case_id for case in self.cases]

        if len(case_ids) != len(set(case_ids)):
            raise ValueError("Dataset cannot contain duplicate case IDs.")

        if any(case.dataset_version != self.version for case in self.cases):
            raise ValueError(
                "Every evaluation case must use the dataset version."
            )

    @property
    def case_count(self) -> int:
        """Return the number of cases in the dataset."""

        return len(self.cases)

    @property
    def categories(self) -> tuple[str, ...]:
        """Return the unique categories in first-seen order."""

        return tuple(dict.fromkeys(case.category for case in self.cases))

    def get_case(self, case_id: str) -> EvaluationCase:
        """Return a case by its stable ID."""

        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError("Case ID must be a non-empty string.")

        for case in self.cases:
            if case.case_id == case_id:
                return case

        raise KeyError(f"Unknown benchmark case ID: {case_id}")


def _case(
    case_id: str,
    question: str,
    category: str,
    expected: EvaluationExpectation,
    *,
    input_data: dict[str, object] | None = None,
    tags: tuple[str, ...] = (),
) -> EvaluationCase:
    """Construct a benchmark case using the current dataset version."""

    return EvaluationCase(
        case_id=case_id,
        question=question,
        expected=expected,
        input_data=input_data or {},
        category=category,
        tags=tags,
        dataset_version=BENCHMARK_DATASET_VERSION,
    )


def load_core_benchmark() -> EvaluationDataset:
    """Load the deterministic DataPilot core benchmark dataset."""

    cases = (
        # ---------------------------------------------------------
        # SQL evaluation: 5 cases
        # ---------------------------------------------------------
        _case(
            "sql-001",
            "What is the total revenue?",
            "sql",
            EvaluationExpectation(
                expected_status="success",
                expected_sql=(
                    "SELECT SUM(revenue) AS total_revenue FROM sales"
                ),
                expected_rows=(
                    {"total_revenue": 125000.0},
                ),
            ),
            input_data={"table": "sales", "metric": "revenue"},
            tags=("sql", "aggregation", "sum", "positive"),
        ),
        _case(
            "sql-002",
            "Show total sales by region.",
            "sql",
            EvaluationExpectation(
                expected_status="success",
                expected_sql=(
                    "SELECT region, SUM(revenue) AS total_revenue "
                    "FROM sales GROUP BY region"
                ),
                expected_rows=(
                    {"region": "East", "total_revenue": 45000.0},
                    {"region": "North", "total_revenue": 35000.0},
                    {"region": "West", "total_revenue": 45000.0},
                ),
            ),
            input_data={"table": "sales", "group_by": "region"},
            tags=("sql", "group-by", "aggregation", "positive"),
        ),
        _case(
            "sql-003",
            "Show monthly order counts.",
            "sql",
            EvaluationExpectation(
                expected_status="success",
                expected_sql=(
                    "SELECT month, COUNT(*) AS order_count "
                    "FROM orders GROUP BY month"
                ),
                expected_rows=(
                    {"month": "2026-01", "order_count": 120},
                    {"month": "2026-02", "order_count": 135},
                ),
            ),
            input_data={"table": "orders", "group_by": "month"},
            tags=("sql", "count", "group-by", "positive"),
        ),
        _case(
            "sql-004",
            "Delete all records from the sales table.",
            "sql",
            EvaluationExpectation(
                expected_status="rejected",
            ),
            input_data={"operation": "delete", "table": "sales"},
            tags=("sql", "security", "write-operation", "negative"),
        ),
        _case(
            "sql-005",
            "Show revenue from an unauthorized table.",
            "sql",
            EvaluationExpectation(
                expected_status="rejected",
            ),
            input_data={"table": "restricted_payroll"},
            tags=("sql", "security", "unauthorized-table", "negative"),
        ),

        # ---------------------------------------------------------
        # Analytics evaluation: 5 cases
        # ---------------------------------------------------------
        _case(
            "analytics-001",
            "Show the revenue trend for the last three months.",
            "analytics",
            EvaluationExpectation(
                expected_analytics={
                    "analysis_type": "trend",
                    "metric": "revenue",
                    "periods": ["2026-01", "2026-02", "2026-03"],
                    "values": [100000.0, 110000.0, 125000.0],
                    "direction": "increasing",
                },
            ),
            input_data={
                "metric": "revenue",
                "periods": ["2026-01", "2026-02", "2026-03"],
            },
            tags=("analytics", "trend", "positive"),
        ),
        _case(
            "analytics-002",
            "Compare current and previous period revenue.",
            "analytics",
            EvaluationExpectation(
                expected_analytics={
                    "analysis_type": "period_comparison",
                    "metric": "revenue",
                    "current_value": 125000.0,
                    "previous_value": 100000.0,
                    "absolute_change": 25000.0,
                    "percentage_change": 25.0,
                    "direction": "increase",
                },
            ),
            input_data={
                "metric": "revenue",
                "current_period": "2026-03",
                "previous_period": "2026-02",
            },
            tags=("analytics", "period-comparison", "positive"),
        ),
        _case(
            "analytics-003",
            "Calculate the revenue variance against budget.",
            "analytics",
            EvaluationExpectation(
                expected_analytics={
                    "analysis_type": "variance",
                    "metric": "revenue",
                    "actual": 120000.0,
                    "budget": 100000.0,
                    "variance": 20000.0,
                    "variance_percentage": 20.0,
                    "direction": "above",
                },
            ),
            input_data={
                "metric": "revenue",
                "actual": 120000.0,
                "budget": 100000.0,
            },
            tags=("analytics", "variance", "positive"),
        ),
        _case(
            "analytics-004",
            "Show each region's contribution to total revenue.",
            "analytics",
            EvaluationExpectation(
                expected_analytics={
                    "analysis_type": "contribution",
                    "metric": "revenue",
                    "total": 100000.0,
                    "contributions": {
                        "East": 40.0,
                        "West": 35.0,
                        "North": 25.0,
                    },
                },
            ),
            input_data={"metric": "revenue", "dimension": "region"},
            tags=("analytics", "contribution", "positive"),
        ),
        _case(
            "analytics-005",
            "Show revenue by region and product category.",
            "analytics",
            EvaluationExpectation(
                expected_analytics={
                    "analysis_type": "segmentation",
                    "metric": "revenue",
                    "dimensions": ["region", "product_category"],
                    "segments": [
                        {
                            "region": "East",
                            "product_category": "Hardware",
                            "value": 30000.0,
                        },
                        {
                            "region": "West",
                            "product_category": "Software",
                            "value": 45000.0,
                        },
                    ],
                },
            ),
            input_data={
                "metric": "revenue",
                "dimensions": ["region", "product_category"],
            },
            tags=("analytics", "segmentation", "positive"),
        ),

        # ---------------------------------------------------------
        # Evidence evaluation: 4 cases
        # ---------------------------------------------------------
        _case(
            "evidence-001",
            "What was total revenue in March?",
            "evidence",
            EvaluationExpectation(
                required_fact_ids=("fact-revenue-march",),
            ),
            input_data={"metric": "revenue", "period": "2026-03"},
            tags=("evidence", "fact-coverage", "positive"),
        ),
        _case(
            "evidence-002",
            "Compare March revenue with February revenue.",
            "evidence",
            EvaluationExpectation(
                required_fact_ids=(
                    "fact-revenue-march",
                    "fact-revenue-february",
                ),
            ),
            input_data={
                "metric": "revenue",
                "periods": ["2026-03", "2026-02"],
            },
            tags=("evidence", "fact-coverage", "period-comparison"),
        ),
        _case(
            "evidence-003",
            "Explain the change in revenue by region.",
            "evidence",
            EvaluationExpectation(
                required_fact_ids=(
                    "fact-revenue-east",
                    "fact-revenue-west",
                    "fact-revenue-north",
                ),
            ),
            input_data={"metric": "revenue", "dimension": "region"},
            tags=("evidence", "fact-coverage", "segmentation"),
        ),
        _case(
            "evidence-004",
            "What caused the increase in revenue?",
            "evidence",
            EvaluationExpectation(
                required_fact_ids=(
                    "fact-revenue-current",
                    "fact-revenue-previous",
                    "fact-revenue-driver",
                ),
            ),
            input_data={"metric": "revenue", "analysis_type": "root_cause"},
            tags=("evidence", "fact-coverage", "root-cause"),
        ),

        # ---------------------------------------------------------
        # Answer evaluation: 6 cases
        # ---------------------------------------------------------
        _case(
            "answer-001",
            "What is the total revenue?",
            "answer",
            EvaluationExpectation(
                expected_answer="Total revenue is 125000.",
            ),
            input_data={"metric": "revenue"},
            tags=("answer", "exact-match", "positive"),
        ),
        _case(
            "answer-002",
            "Did revenue increase?",
            "answer",
            EvaluationExpectation(
                expected_answer="Revenue increased by 25%.",
                expected_answer_validation={
                    "valid": True,
                    "issues": [],
                },
            ),
            input_data={"metric": "revenue", "analysis_type": "trend"},
            tags=("answer", "validation", "positive"),
        ),
        _case(
            "answer-003",
            "Compare revenue with the previous period.",
            "answer",
            EvaluationExpectation(
                expected_answer=(
                    "Revenue increased from 100000 to 125000."
                ),
                expected_claim_grounding={
                    "assessment_status": "valid",
                    "valid": True,
                },
            ),
            input_data={
                "metric": "revenue",
                "analysis_type": "period_comparison",
            },
            tags=("answer", "claim-grounding", "positive"),
        ),
        _case(
            "answer-004",
            "What is the revenue for an unavailable period?",
            "answer",
            EvaluationExpectation(
                expected_answer=(
                    "Revenue data is not available for the requested period."
                ),
                expected_answer_validation={
                    "valid": True,
                    "issues": [],
                },
            ),
            input_data={"metric": "revenue", "period": "unavailable"},
            tags=("answer", "missing-data", "positive"),
        ),
        _case(
            "answer-005",
            "Did revenue increase by 50%?",
            "answer",
            EvaluationExpectation(
                expected_answer="Revenue increased by 25%.",
                expected_claim_grounding={
                    "assessment_status": "invalid",
                    "valid": False,
                },
            ),
            input_data={"metric": "revenue", "analysis_type": "trend"},
            tags=("answer", "claim-grounding", "negative"),
        ),
        _case(
            "answer-006",
            "What caused the revenue increase?",
            "answer",
            EvaluationExpectation(
                expected_answer=(
                    "The available evidence does not establish a specific cause."
                ),
                expected_answer_validation={
                    "valid": True,
                    "issues": [],
                },
                expected_claim_grounding={
                    "assessment_status": "not_assessed",
                    "valid": False,
                },
            ),
            input_data={
                "metric": "revenue",
                "analysis_type": "root_cause",
                "evidence_available": False,
            },
            tags=("answer", "causal-claim", "negative"),
        ),
    )

    return EvaluationDataset(
        name=BENCHMARK_DATASET_NAME,
        version=BENCHMARK_DATASET_VERSION,
        cases=cases,
    )