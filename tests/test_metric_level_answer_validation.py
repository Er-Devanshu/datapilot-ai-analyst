
from decimal import Decimal

import pandas as pd
import pytest

from datapilot.analytics.answer_validation import AnswerValidator
from datapilot.analytics.evidence import EvidenceBuilder
from datapilot.analytics.facts import (
    EvidenceFact,
    EvidenceFactRegistry,
    EvidenceFactType,
)


def _fact(
    fact_id: str,
    metric: str,
    value: str,
    fact_type: EvidenceFactType = EvidenceFactType.TOTAL,
) -> EvidenceFact:
    return EvidenceFact(
        fact_id=fact_id,
        metric=metric,
        value=Decimal(value),
        fact_type=fact_type,
        currency=None,
        unit=None,
        dimension=None,
        category=None,
        period=None,
        comparison_role=None,
        analysis_type="test",
        request_id=f"request-{fact_id}",
        source="test",
    )


def _evidence_with_facts(
    monkeypatch: pytest.MonkeyPatch,
    facts: tuple[EvidenceFact, ...],
):
    evidence = EvidenceBuilder().build(
        dataframe=pd.DataFrame(
            {
                "revenue": [850],
                "profit": [120],
            }
        )
    )

    registry = EvidenceFactRegistry(facts=facts)

    monkeypatch.setattr(
        EvidenceFactRegistry,
        "from_executions",
        classmethod(lambda cls, executions: registry),
    )

    return evidence


def _issue_codes(result) -> set[str]:
    return {issue.code for issue in result.issues}


def test_correct_metric_value_is_accepted(monkeypatch):
    evidence = _evidence_with_facts(
        monkeypatch,
        (
            _fact("revenue", "revenue", "850"),
            _fact("profit", "profit", "120"),
        ),
    )

    result = AnswerValidator().validate("Revenue was 850.", evidence)

    assert result.valid is True
    assert result.issues == ()


def test_value_belonging_to_another_metric_is_rejected(monkeypatch):
    evidence = _evidence_with_facts(
        monkeypatch,
        (
            _fact("revenue", "revenue", "850"),
            _fact("profit", "profit", "120"),
        ),
    )

    result = AnswerValidator().validate("Revenue was 120.", evidence)

    assert result.valid is False
    assert "metric_value_mismatch" in _issue_codes(result)


def test_unsupported_value_for_known_metric_is_rejected(monkeypatch):
    evidence = _evidence_with_facts(
        monkeypatch,
        (
            _fact("revenue", "revenue", "850"),
            _fact("profit", "profit", "120"),
        ),
    )

    result = AnswerValidator().validate("Revenue was 999.", evidence)

    assert result.valid is False
    assert "unsupported_metric_value" in _issue_codes(result)


def test_multiple_metrics_are_validated_independently(monkeypatch):
    evidence = _evidence_with_facts(
        monkeypatch,
        (
            _fact("revenue", "revenue", "850"),
            _fact("profit", "profit", "120"),
        ),
    )

    result = AnswerValidator().validate(
        "Revenue was 850. Profit was 120.",
        evidence,
    )

    assert result.valid is True


def test_multiple_metrics_in_one_sentence_are_ambiguous(monkeypatch):
    evidence = _evidence_with_facts(
        monkeypatch,
        (
            _fact("revenue", "revenue", "850"),
            _fact("profit", "profit", "120"),
        ),
    )

    result = AnswerValidator().validate(
        "Revenue was 850 and profit was 120.",
        evidence,
    )

    # Both values are globally supported. The validator must not guess
    # which metric each value belongs to when both occur in one clause.
    assert result.valid is True


def test_metric_names_are_case_insensitive(monkeypatch):
    evidence = _evidence_with_facts(
        monkeypatch,
        (_fact("revenue", "revenue", "850"),),
    )

    result = AnswerValidator().validate("REVENUE was 850.", evidence)

    assert result.valid is True


def test_metric_names_support_underscores_and_spaces(monkeypatch):
    evidence = _evidence_with_facts(
        monkeypatch,
        (_fact("net-sales", "net_sales", "850"),),
    )

    result = AnswerValidator().validate("Net Sales was 850.", evidence)

    assert result.valid is True


def test_percentage_facts_are_kept_separate_from_absolute_facts(
    monkeypatch,
):
    evidence = _evidence_with_facts(
        monkeypatch,
        (
            _fact(
                "revenue-total",
                "revenue",
                "850",
                EvidenceFactType.TOTAL,
            ),
            _fact(
                "revenue-change",
                "revenue",
                "20",
                EvidenceFactType.PERCENTAGE_CHANGE,
            ),
        ),
    )

    valid_result = AnswerValidator().validate(
        "Revenue was 850 and revenue percentage change was 20%.",
        evidence,
    )

    assert valid_result.valid is True

    invalid_result = AnswerValidator().validate(
        "Revenue was 20%.",
        evidence,
    )

    assert invalid_result.valid is False
    assert "unsupported_metric_value" in _issue_codes(invalid_result)


def test_same_value_supported_by_two_metrics_is_not_misclassified(
    monkeypatch,
):
    evidence = _evidence_with_facts(
        monkeypatch,
        (
            _fact("revenue", "revenue", "850"),
            _fact("profit", "profit", "850"),
        ),
    )

    result = AnswerValidator().validate("Revenue was 850.", evidence)

    assert result.valid is True


def test_metric_without_metric_level_facts_uses_global_validation(
    monkeypatch,
):
    evidence = _evidence_with_facts(
        monkeypatch,
        (_fact("profit", "profit", "120"),),
    )

    result = AnswerValidator().validate("Revenue was 999.", evidence)

    # Revenue has no registry facts. Its value is checked using the
    # pre-existing global evidence validation.
    assert result.valid is False
    assert "unsupported_number" in _issue_codes(result)


def test_unidentified_metric_claim_uses_global_validation(monkeypatch):
    evidence = _evidence_with_facts(
        monkeypatch,
        (
            _fact("revenue", "revenue", "850"),
            _fact("profit", "profit", "120"),
        ),
    )

    result = AnswerValidator().validate(
        "The result was 850.",
        evidence,
    )

    assert result.valid is True


def test_metric_specific_percentage_mismatch_is_detected(monkeypatch):
    evidence = _evidence_with_facts(
        monkeypatch,
        (
            _fact(
                "revenue-change",
                "revenue",
                "20",
                EvidenceFactType.PERCENTAGE_CHANGE,
            ),
            _fact(
                "profit-change",
                "profit",
                "12",
                EvidenceFactType.PERCENTAGE_CHANGE,
            ),
        ),
    )

    result = AnswerValidator().validate(
        "Revenue increased by 12%.",
        evidence,
    )

    assert result.valid is False
    assert "metric_value_mismatch" in _issue_codes(result)


def test_metric_matching_does_not_match_partial_names(monkeypatch):
    evidence = _evidence_with_facts(
        monkeypatch,
        (_fact("net-revenue", "net revenue", "850"),),
    )

    result = AnswerValidator().validate("Revenue was 999.", evidence)

    # "Revenue" is not treated as an alias for "Net Revenue".
    assert result.valid is False
    assert "unsupported_number" in _issue_codes(result)


def test_different_metric_claims_in_one_sentence_are_associated_by_clause(
    monkeypatch,
):
    evidence = _evidence_with_facts(
        monkeypatch,
        (
            _fact("revenue", "revenue", "850"),
            _fact("profit", "profit", "120"),
        ),
    )

    result = AnswerValidator().validate(
        "Revenue was 850 and profit was 999.",
        evidence,
    )

    assert result.valid is False
    assert "unsupported_metric_value" in _issue_codes(result)
    assert any(
        issue.offending_text == "999"
        for issue in result.issues
    )


def test_unregistered_metric_in_second_clause_uses_global_validation(
    monkeypatch,
):
    evidence = _evidence_with_facts(
        monkeypatch,
        (
            _fact("revenue", "revenue", "700"),
        ),
    )

    result = AnswerValidator().validate(
        "Revenue was 700 and profit was 999.",
        evidence,
    )

    assert result.valid is False
    assert "unsupported_number" in _issue_codes(result)
    assert any(
        issue.offending_text == "999"
        for issue in result.issues
    )


def test_decimal_value_does_not_break_claim_clause_matching(monkeypatch):
    evidence = _evidence_with_facts(
        monkeypatch,
        (
            _fact("revenue", "revenue", "850.25"),
            _fact("profit", "profit", "120.50"),
        ),
    )

    result = AnswerValidator().validate(
        "Revenue was 850.25 and profit was 120.50.",
        evidence,
    )

    assert result.valid is True
