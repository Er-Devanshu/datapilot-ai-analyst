
from __future__ import annotations

import re
from dataclasses import dataclass, fields, is_dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

from datapilot.analytics.evidence import Evidence
from datapilot.analytics.facts import (
    EvidenceFact,
    EvidenceFactRegistry,
    EvidenceFactType,
)
from datapilot.analytics.period import PeriodComparison
from datapilot.analytics.root_cause import RootCauseResult
from datapilot.analytics.trend import TrendResult
from datapilot.analytics.variance import VarianceResult


@dataclass(frozen=True)
class AnswerValidationIssue:
    """One deterministic finding raised while validating an answer."""

    code: str
    message: str
    severity: str = "warning"
    offending_text: str | None = None

    def __post_init__(self) -> None:
        if not self.code.strip():
            raise ValueError("Validation issue code cannot be empty.")
        if not self.message.strip():
            raise ValueError("Validation issue message cannot be empty.")
        if self.severity not in {"warning", "error"}:
            raise ValueError("Severity must be warning or error.")


@dataclass(frozen=True)
class AnswerValidationResult:
    """Immutable outcome of deterministic answer validation."""

    valid: bool
    issues: tuple[AnswerValidationIssue, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.issues, tuple):
            raise TypeError("Validation issues must be provided as a tuple.")
        if not all(
            isinstance(issue, AnswerValidationIssue)
            for issue in self.issues
        ):
            raise TypeError(
                "Validation issues must contain AnswerValidationIssue values."
            )
        if self.valid and self.issues:
            raise ValueError("A valid result cannot contain validation issues.")

    @classmethod
    def success(cls) -> AnswerValidationResult:
        return cls(valid=True, issues=())

    @classmethod
    def with_issues(
        cls,
        issues: tuple[AnswerValidationIssue, ...],
    ) -> AnswerValidationResult:
        return cls(valid=not issues, issues=issues)


@dataclass(frozen=True)
class EvidenceNumericValues:
    """Numeric evidence separated by semantic type."""

    absolute_values: frozenset[Decimal]
    percentage_values: frozenset[Decimal]


_PERCENT_FIELD_PATTERN = re.compile(r"percent|percentage", re.IGNORECASE)

_PERCENT_FACT_TYPES = {
    EvidenceFactType.PERCENTAGE_CHANGE,
    EvidenceFactType.PERCENTAGE_VARIANCE,
    EvidenceFactType.CONTRIBUTION_PERCENTAGE,
}

_IGNORED_NUMERIC_FIELDS = {
    "row_count",
    "count",
    "request_id",
    "limit",
}

_DATE_PATTERN = re.compile(
    r"\b(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}"
    r"|\d{1,2}[-/]\d{1,2}[-/]\d{2,4})\b"
)

_NUMBER_PATTERN = re.compile(
    r"(?<![\w.-])"
    r"[-+]?"
    r"(?:"
    r"\d{1,2}(?:,\d{2})*,\d{3}"
    r"|"
    r"\d{1,3}(?:,\d{3})+"
    r"|"
    r"\d+"
    r")"
    r"(?:\.\d+)?"
    r"(?![\w,])"
    r"(?:\s*%)?"
)

_CURRENCY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "INR",
        re.compile(
            r"₹|(?<![A-Za-z])INR(?![A-Za-z])|"
            r"(?<![A-Za-z])Rs\.?(?![A-Za-z])|"
            r"(?<![A-Za-z])rupees?(?![A-Za-z])",
            re.IGNORECASE,
        ),
    ),
    (
        "CAD",
        re.compile(
            r"(?<![A-Za-z])C\$(?![A-Za-z])|"
            r"(?<![A-Za-z])CAD(?![A-Za-z])",
            re.IGNORECASE,
        ),
    ),
    (
        "AUD",
        re.compile(
            r"(?<![A-Za-z])A\$(?![A-Za-z])|"
            r"(?<![A-Za-z])AUD(?![A-Za-z])",
            re.IGNORECASE,
        ),
    ),
    (
        "USD",
        re.compile(
            r"(?<![A-Za-z])US\$(?![A-Za-z])|"
            r"(?<![A-Za-z])USD(?![A-Za-z])",
            re.IGNORECASE,
        ),
    ),
    (
        "EUR",
        re.compile(r"€|(?<![A-Za-z])EUR(?![A-Za-z])", re.IGNORECASE),
    ),
    (
        "GBP",
        re.compile(r"£|(?<![A-Za-z])GBP(?![A-Za-z])", re.IGNORECASE),
    ),
    (
        "JPY",
        re.compile(r"(?<![A-Za-z])JPY(?![A-Za-z])", re.IGNORECASE),
    ),
)

_DIRECTION_GROUPS = {
    "positive": (
        re.compile(
            r"\b(?:increas(?:e|ed|es|ing)|ris(?:e|es|en|ing)|"
            r"grew|growth|up|higher|above|positive)\b",
            re.IGNORECASE,
        ),
    ),
    "negative": (
        re.compile(
            r"\b(?:decreas(?:e|ed|es|ing)|declin(?:e|ed|es|ing)|"
            r"fell|fall(?:s|en|ing)?|drop(?:ped|s|ping)?|"
            r"down|lower|below|negative)\b",
            re.IGNORECASE,
        ),
    ),
    "neutral": (
        re.compile(
            r"\b(?:stable|unchanged|no change|at reference|"
            r"remained constant)\b",
            re.IGNORECASE,
        ),
    ),
}

_CAUSAL_PATTERNS = (
    re.compile(r"\bcaused by\b", re.IGNORECASE),
    re.compile(r"\bcaused\b", re.IGNORECASE),
    re.compile(r"\b(?:led|leads|leading) to\b", re.IGNORECASE),
    re.compile(r"\bresulted in\b", re.IGNORECASE),
    re.compile(r"\bresulting in\b", re.IGNORECASE),
    re.compile(r"\bbecause of\b", re.IGNORECASE),
    re.compile(r"\bdue to\b", re.IGNORECASE),
    re.compile(r"\b(?:the )?root cause\b", re.IGNORECASE),
    re.compile(r"\b(?:was|were) responsible for\b", re.IGNORECASE),
    re.compile(r"\b(?:is|are) responsible for\b", re.IGNORECASE),
)

_NEGATION_PATTERN = re.compile(
    r"\b(?:not|never|no|"
    r"didn't|doesn't|don't|"
    r"wasn't|weren't|isn't|aren't|"
    r"hasn't|haven't|hadn't|"
    r"cannot|can't|couldn't|wouldn't|shouldn't)"
    r"(?:\s+\w+){0,2}\s*$",
    re.IGNORECASE,
)

_QUOTE_PAIRS = (
    ('"', '"'),
    ("“", "”"),
    ("‘", "’"),
)


def _mask_quoted_text(text: str) -> str:
    """Mask quoted spans while preserving character positions."""

    characters = list(text)

    for opening, closing in _QUOTE_PAIRS:
        index = 0

        while index < len(text):
            start = text.find(opening, index)
            if start == -1:
                break

            end = text.find(closing, start + len(opening))
            if end == -1:
                break

            for position in range(start, end + len(closing)):
                characters[position] = " "

            index = end + len(closing)

    return "".join(characters)


def _is_negated_claim(text: str, match_start: int) -> bool:
    """Check for a nearby negation preceding a matched claim."""

    prefix = text[max(0, match_start - 60):match_start]
    return _NEGATION_PATTERN.search(prefix) is not None


def _to_decimal(value: Any) -> Decimal | None:
    """Convert supported numeric values to finite Decimal values."""

    if isinstance(value, bool):
        return None

    if not isinstance(value, (int, float, Decimal)):
        return None

    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None

    if not result.is_finite():
        return None

    return result


def _collect_numeric_fields(
    value: Any,
    absolute_values: set[Decimal],
    percentage_values: set[Decimal],
    field_name: str = "",
) -> None:
    """Recursively collect numeric dataclass fields by semantic name."""

    if field_name.casefold() in _IGNORED_NUMERIC_FIELDS:
        return

    if is_dataclass(value) and not isinstance(value, type):
        for item in fields(value):
            _collect_numeric_fields(
                getattr(value, item.name),
                absolute_values,
                percentage_values,
                item.name,
            )
        return

    if isinstance(value, (tuple, list)):
        for item in value:
            _collect_numeric_fields(
                item,
                absolute_values,
                percentage_values,
                field_name,
            )
        return

    number = _to_decimal(value)
    if number is None:
        return

    if _PERCENT_FIELD_PATTERN.search(field_name):
        percentage_values.add(number)
    else:
        absolute_values.add(number)


def extract_evidence_numeric_values(
    evidence: Evidence,
) -> EvidenceNumericValues:
    """Extract typed numeric values from structured evidence."""

    if not isinstance(evidence, Evidence):
        raise TypeError("Evidence must be an Evidence instance.")

    absolute_values: set[Decimal] = set()
    percentage_values: set[Decimal] = set()

    sources = (
        evidence.numeric_summaries,
        evidence.category_summaries,
        evidence.analytics_executions,
        evidence.trend,
        evidence.period_comparison,
        evidence.variance,
        evidence.contribution,
        evidence.segmentation,
        evidence.root_cause,
    )

    for source in sources:
        _collect_numeric_fields(
            source,
            absolute_values,
            percentage_values,
        )

    return EvidenceNumericValues(
        absolute_values=frozenset(absolute_values),
        percentage_values=frozenset(percentage_values),
    )


def extract_answer_numbers(
    answer: str,
) -> tuple[tuple[str, Decimal, bool], ...]:
    """Extract numeric mentions while excluding dates and identifiers."""

    if not isinstance(answer, str):
        raise TypeError("Answer must be a string.")

    date_spans = [
        match.span()
        for match in _DATE_PATTERN.finditer(answer)
    ]

    extracted: list[tuple[str, Decimal, bool]] = []

    for match in _NUMBER_PATTERN.finditer(answer):
        start, end = match.span()

        if any(
            start < date_end and end > date_start
            for date_start, date_end in date_spans
        ):
            continue

        original = match.group().strip()
        is_percentage = original.endswith("%")
        normalized = original.removesuffix("%").strip().replace(",", "")

        try:
            number = Decimal(normalized)
        except InvalidOperation:
            continue

        if not number.is_finite():
            continue

        extracted.append((original, number, is_percentage))

    return tuple(extracted)


def _normalize_currency(currency: str) -> str:
    """Normalize supported currency codes and common names."""

    normalized = currency.strip().upper()

    aliases = {
        "₹": "INR",
        "RS": "INR",
        "RUPEE": "INR",
        "RUPEES": "INR",
        "$": "USD",
        "US$": "USD",
        "€": "EUR",
        "£": "GBP",
        "¥": "JPY",
        "C$": "CAD",
        "A$": "AUD",
    }

    return aliases.get(normalized, normalized)


def _extract_currency_codes(answer: str) -> frozenset[str]:
    """Identify only unambiguous supported currency notation."""

    return frozenset(
        currency
        for currency, pattern in _CURRENCY_PATTERNS
        if pattern.search(answer)
    )


def _direction_from_value(direction: str) -> str | None:
    """Normalize a structured analytics direction."""

    normalized = direction.casefold().strip()

    if normalized in {
        "increasing",
        "increased",
        "above_reference",
        "positive",
    }:
        return "positive"

    if normalized in {
        "decreasing",
        "decreased",
        "below_reference",
        "negative",
    }:
        return "negative"

    if normalized in {
        "stable",
        "unchanged",
        "at_reference",
        "neutral",
    }:
        return "neutral"

    return None


def _get_directional_evidence(evidence: Evidence) -> set[str]:
    """Collect recognized directions from structured analytics results."""

    directions: set[str] = set()

    sources: list[Any] = [
        evidence.trend,
        evidence.period_comparison,
        evidence.variance,
        evidence.root_cause,
    ]

    sources.extend(
        execution.result
        for execution in evidence.analytics_executions
    )

    for source in sources:
        direction: str | None = None

        if isinstance(source, TrendResult):
            direction = source.direction
        elif isinstance(source, PeriodComparison):
            direction = source.direction
        elif isinstance(source, VarianceResult):
            direction = source.direction
        elif isinstance(source, RootCauseResult):
            direction = source.overall_direction

        if direction is None:
            continue

        normalized = _direction_from_value(direction)
        if normalized is not None:
            directions.add(normalized)

    return directions


def _is_root_cause_evidence_present(evidence: Evidence) -> bool:
    """Check whether root-cause contribution decomposition is available."""

    if evidence.root_cause is not None:
        return True

    return any(
        isinstance(execution.result, RootCauseResult)
        for execution in evidence.analytics_executions
    )


def _normalize_metric_name(metric: str) -> str:
    """Normalize a metric name without inventing aliases."""

    return " ".join(re.findall(r"[a-z0-9]+", metric.casefold()))


def _metric_pattern(metric: str) -> re.Pattern[str] | None:
    """Build a boundary-aware pattern for an exact normalized metric name."""

    normalized = _normalize_metric_name(metric)
    if not normalized:
        return None

    tokens = normalized.split()
    body = r"[\W_]+".join(re.escape(token) for token in tokens)

    return re.compile(
        rf"(?<![A-Za-z0-9]){body}(?![A-Za-z0-9])",
        re.IGNORECASE,
    )


def _claim_spans(text: str) -> tuple[tuple[int, int], ...]:
    """Split text into claim clauses without splitting decimal numbers."""

    boundary_pattern = re.compile(
        r"(?<!\d)[.!?;]+"
        r"|[.!?](?!\d)"
        r"|\n+"
        r"|\s+\b(?:and|but|while|whereas)\b\s+"
        r"|,\s+(?=[A-Za-z])",
        re.IGNORECASE,
    )

    spans: list[tuple[int, int]] = []
    start = 0

    for match in boundary_pattern.finditer(text):
        end = match.start()
        if text[start:end].strip():
            spans.append((start, end))
        start = match.end()

    if text[start:].strip():
        spans.append((start, len(text)))

    return tuple(spans)


def _clause_for_position(
    answer: str,
    position: int,
) -> str:
    """Return the claim clause containing a character position."""

    for start, end in _claim_spans(answer):
        if start <= position < end:
            return answer[start:end]

    return answer


def _metrics_in_clause(
    clause: str,
    metric_names: tuple[str, ...],
) -> tuple[str, ...]:
    """Find exact metric names mentioned in one claim clause."""

    matched: list[str] = []

    for metric in metric_names:
        pattern = _metric_pattern(metric)
        if pattern is not None and pattern.search(clause):
            matched.append(metric)

    return tuple(matched)


def _fact_is_percentage(fact: EvidenceFact) -> bool:
    """Determine whether a registry fact represents a percentage."""

    return fact.fact_type in _PERCENT_FACT_TYPES


def _percentage_roles_in_claim(
    clause: str,
) -> frozenset[EvidenceFactType]:
    """Identify percentage fact roles explicitly expressed by a claim."""

    roles: set[EvidenceFactType] = set()

    if re.search(
        r"\b(?:percentage|percent)\s+change\b"
        r"|\b(?:increas|decreas|ris|grew|growth|declin|fell|drop)",
        clause,
        re.IGNORECASE,
    ):
        roles.add(EvidenceFactType.PERCENTAGE_CHANGE)

    if re.search(
        r"\b(?:percentage|percent)\s+variance\b|\bvariance\b",
        clause,
        re.IGNORECASE,
    ):
        roles.add(EvidenceFactType.PERCENTAGE_VARIANCE)

    if re.search(
        r"\bcontribution\b|\bshare\b|\baccounted for\b|\bcontributed\b",
        clause,
        re.IGNORECASE,
    ):
        roles.add(EvidenceFactType.CONTRIBUTION_PERCENTAGE)

    return frozenset(roles)


def _facts_for_metric(
    registry: EvidenceFactRegistry,
    metric: str,
    is_percentage: bool,
    percentage_roles: frozenset[EvidenceFactType] | None = None,
) -> tuple[EvidenceFact, ...]:
    """Return facts for one metric and the claimed semantic type."""

    normalized_metric = _normalize_metric_name(metric)

    facts = tuple(
        fact
        for fact in registry.facts
        if fact.metric is not None
        and _normalize_metric_name(fact.metric) == normalized_metric
    )

    if not is_percentage:
        return tuple(
            fact for fact in facts
            if not _fact_is_percentage(fact)
        )

    if percentage_roles is None:
        return tuple(
            fact for fact in facts
            if _fact_is_percentage(fact)
        )

    return tuple(
        fact
        for fact in facts
        if fact.fact_type in percentage_roles
    )


def _validate_metric_number(
    *,
    metric: str,
    original: str,
    number: Decimal,
    is_percentage: bool,
    registry: EvidenceFactRegistry,
    percentage_roles: frozenset[EvidenceFactType] | None = None,
) -> AnswerValidationIssue | None:
    """Validate a numeric claim against facts for its identified metric."""

    own_facts = _facts_for_metric(
        registry,
        metric,
        is_percentage,
        percentage_roles,
    )

    all_metric_facts = tuple(
        fact
        for fact in registry.facts
        if fact.metric is not None
        and _normalize_metric_name(fact.metric)
        == _normalize_metric_name(metric)
    )

    # A percentage claim must identify its semantic role when the metric
    # has percentage facts. Absolute facts do not remove this requirement.
    if (
        is_percentage
        and any(_fact_is_percentage(fact) for fact in all_metric_facts)
        and not percentage_roles
    ):
        return AnswerValidationIssue(
            code="unsupported_metric_value",
            message=(
                f"The percentage {original} does not identify a supported "
                f"percentage measure for metric {metric}."
            ),
            offending_text=original,
        )

    # No matching metric-level facts: retain legacy global validation.
    if not own_facts:
        return None

    own_values = {fact.value for fact in own_facts}
    if number in own_values:
        return None

    other_metric_values = {
        fact.value
        for fact in registry.facts
        if fact.metric is not None
        and _normalize_metric_name(fact.metric)
        != _normalize_metric_name(metric)
        and (
            fact.fact_type in (percentage_roles or frozenset())
            if is_percentage
            else not _fact_is_percentage(fact)
        )
    }

    semantic_type = "percentage" if is_percentage else "absolute value"

    if number in other_metric_values:
        return AnswerValidationIssue(
            code="metric_value_mismatch",
            message=(
                f"The {semantic_type} {original} is supported by a different "
                f"metric, but not by {metric}."
            ),
            offending_text=original,
        )

    return AnswerValidationIssue(
        code="unsupported_metric_value",
        message=(
            f"The {semantic_type} {original} is not supported by the "
            f"available evidence for metric {metric}."
        ),
        offending_text=original,
    )


def _metric_claim_for_number(
    answer: str,
    number_start: int,
    metric_names: tuple[str, ...],
) -> tuple[str | None, str]:
    """Identify a metric only when exactly one occurs in the number's clause."""

    clause = _clause_for_position(answer, number_start)
    matches = _metrics_in_clause(clause, metric_names)

    if len(matches) != 1:
        return None, clause

    return matches[0], clause


class AnswerValidator:
    """Validate numerical, metric-level, directional, currency, and causal claims."""

    def validate(
        self,
        answer: str,
        evidence: Evidence,
    ) -> AnswerValidationResult:
        """Return non-blocking findings without modifying the answer."""

        if not isinstance(answer, str):
            raise TypeError("Answer must be a string.")

        if not isinstance(evidence, Evidence):
            raise TypeError("Evidence must be an Evidence instance.")

        if not answer.strip():
            return AnswerValidationResult.success()

        issues: list[AnswerValidationIssue] = []
        numeric_evidence = extract_evidence_numeric_values(evidence)
        registry = EvidenceFactRegistry.from_executions(
            evidence.analytics_executions
        )

        metric_names = tuple(
            dict.fromkeys(
                fact.metric
                for fact in registry.facts
                if fact.metric is not None
            )
        )

        seen_numeric: set[tuple[str, ...]] = set()
        date_spans = [
            match.span()
            for match in _DATE_PATTERN.finditer(answer)
        ]

        for match in _NUMBER_PATTERN.finditer(answer):
            start, end = match.span()

            if any(
                start < date_end and end > date_start
                for date_start, date_end in date_spans
            ):
                continue

            original = match.group().strip()
            is_percentage = original.endswith("%")
            normalized = original.removesuffix("%").strip().replace(",", "")

            try:
                number = Decimal(normalized)
            except InvalidOperation:
                continue

            if not number.is_finite():
                continue

            metric, clause = _metric_claim_for_number(
                answer,
                start,
                metric_names,
            )

            if metric is not None:
                percentage_roles = (
                    _percentage_roles_in_claim(clause)
                    if is_percentage
                    else None
                )

                metric_issue = _validate_metric_number(
                    metric=metric,
                    original=original,
                    number=number,
                    is_percentage=is_percentage,
                    registry=registry,
                    percentage_roles=percentage_roles,
                )

                if metric_issue is not None:
                    issue_key = (
                        metric_issue.code,
                        original,
                        metric,
                    )
                    if issue_key not in seen_numeric:
                        seen_numeric.add(issue_key)
                        issues.append(metric_issue)
                    continue

                # A metric-specific fact has already validated this number.
                if _facts_for_metric(
                    registry,
                    metric,
                    is_percentage,
                    percentage_roles,
                ):
                    continue

                # A percentage with known metric-level percentage facts but
                # no explicit semantic role is not eligible for global fallback.
                metric_has_percentage_facts = any(
                    fact.metric is not None
                    and _normalize_metric_name(fact.metric)
                    == _normalize_metric_name(metric)
                    and _fact_is_percentage(fact)
                    for fact in registry.facts
                )

                if is_percentage and metric_has_percentage_facts:
                    continue

            evidence_values = (
                numeric_evidence.percentage_values
                if is_percentage
                else numeric_evidence.absolute_values
            )

            if number in evidence_values:
                continue

            code = (
                "unsupported_percentage"
                if is_percentage
                else "unsupported_number"
            )
            semantic_type = (
                "percentage" if is_percentage else "absolute value"
            )
            issue_key = (code, original)

            if issue_key in seen_numeric:
                continue

            seen_numeric.add(issue_key)
            issues.append(
                AnswerValidationIssue(
                    code=code,
                    message=(
                        f"The {semantic_type} {original} was not found "
                        "in the structured evidence."
                    ),
                    offending_text=original,
                )
            )

        expected_currency = _normalize_currency(evidence.currency)
        answer_currencies = _extract_currency_codes(answer)

        for currency in sorted(answer_currencies):
            if currency == expected_currency:
                continue

            issues.append(
                AnswerValidationIssue(
                    code="currency_mismatch",
                    message=(
                        f"The answer uses {currency} notation, but the "
                        f"evidence currency is {expected_currency}."
                    ),
                    offending_text=currency,
                )
            )

        unquoted_answer = _mask_quoted_text(answer)
        directional_evidence = _get_directional_evidence(evidence)

        if len(directional_evidence) == 1:
            expected_direction = next(iter(directional_evidence))
            opposite_directions = {
                "positive": {"negative"},
                "negative": {"positive"},
                "neutral": {"positive", "negative"},
            }[expected_direction]

            for claimed_direction, patterns in _DIRECTION_GROUPS.items():
                if claimed_direction not in opposite_directions:
                    continue

                for pattern in patterns:
                    for match in pattern.finditer(unquoted_answer):
                        if _is_negated_claim(
                            unquoted_answer,
                            match.start(),
                        ):
                            continue

                        issues.append(
                            AnswerValidationIssue(
                                code="direction_mismatch",
                                message=(
                                    "The answer's directional wording may "
                                    "contradict the unambiguous direction "
                                    "reported by structured analytics evidence."
                                ),
                                offending_text=match.group(),
                            )
                        )
                        break

        if _is_root_cause_evidence_present(evidence):
            for pattern in _CAUSAL_PATTERNS:
                for match in pattern.finditer(unquoted_answer):
                    if _is_negated_claim(
                        unquoted_answer,
                        match.start(),
                    ):
                        continue

                    issues.append(
                        AnswerValidationIssue(
                            code="unsupported_causal_claim",
                            message=(
                                "Root-cause evidence provides a deterministic "
                                "contribution decomposition, not proof of "
                                "causation. Review this causal wording."
                            ),
                            offending_text=match.group(),
                        )
                    )

        return AnswerValidationResult.with_issues(tuple(issues))
