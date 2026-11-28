
from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum

from datapilot.analytics.facts import (
    EvidenceFact,
    EvidenceFactRegistry,
)


class AnalyticalClaimType(StrEnum):
    """Analytical interpretation expressed by an answer clause."""

    TREND = "trend"
    PERIOD_COMPARISON = "period_comparison"
    VARIANCE = "variance"
    CONTRIBUTION = "contribution"
    SEGMENTATION = "segmentation"
    ROOT_CAUSE = "root_cause"


@dataclass(frozen=True)
class AnalyticalClaimContext:
    """Extracted analytical claim and its evidence provenance candidates."""

    claim_type: AnalyticalClaimType
    text: str
    start: int
    end: int
    metrics: tuple[str, ...]
    dimensions: tuple[str, ...]
    categories: tuple[str, ...]
    periods: tuple[str, ...]
    request_ids: tuple[str, ...]
    fact_ids: tuple[str, ...]
    ambiguous: bool

    def __post_init__(self) -> None:
        if not isinstance(self.claim_type, AnalyticalClaimType):
            raise ValueError(
                "Claim type must be an AnalyticalClaimType value."
            )

        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("Claim text must be a non-empty string.")

        if (
            not isinstance(self.start, int)
            or isinstance(self.start, bool)
            or self.start < 0
        ):
            raise ValueError("Claim start must be a non-negative integer.")

        if (
            not isinstance(self.end, int)
            or isinstance(self.end, bool)
            or self.end <= self.start
        ):
            raise ValueError("Claim end must be greater than claim start.")

        if self.end - self.start != len(self.text):
            raise ValueError(
                "Claim span must match the claim text length."
            )

        for field_name in (
            "metrics",
            "dimensions",
            "categories",
            "periods",
            "request_ids",
            "fact_ids",
        ):
            value = getattr(self, field_name)
            if not isinstance(value, tuple):
                raise ValueError(
                    f"{field_name} must be provided as a tuple."
                )
            if not all(
                isinstance(item, str) and item.strip()
                for item in value
            ):
                raise ValueError(
                    f"{field_name} must contain non-empty strings."
                )

        if not isinstance(self.ambiguous, bool):
            raise ValueError("Ambiguous must be a boolean value.")


_CLAIM_CUES: tuple[
    tuple[AnalyticalClaimType, tuple[re.Pattern[str], ...]],
    ...
] = (
    (
        AnalyticalClaimType.ROOT_CAUSE,
        (
            re.compile(
                r"\broot cause\b|\bdriver(?:s)? of\b|"
                r"\b(?:caused|causes|causing)\b|"
                r"\b(?:led|leads|leading) to\b|"
                r"\b(?:resulted|results) in\b",
                re.IGNORECASE,
            ),
        ),
    ),
    (
        AnalyticalClaimType.CONTRIBUTION,
        (
            re.compile(
                r"\bcontribut(?:e|ed|es|ing|ion|ions)\b|"
                r"\baccounted for\b|\bshare of\b|"
                r"\bcontribution percentage\b",
                re.IGNORECASE,
            ),
        ),
    ),
    (
        AnalyticalClaimType.SEGMENTATION,
        (
            re.compile(
                r"\bsegment(?:s|ed|ation)?\b|"
                r"\bgroup(?:s|ed)?\b|"
                r"\bcategory(?:-level)?\b|"
                r"\bby\s+[A-Za-z][A-Za-z0-9 _-]*",
                re.IGNORECASE,
            ),
        ),
    ),
    (
        AnalyticalClaimType.VARIANCE,
        (
            re.compile(
                r"\bvariance\b|\bdeviation\b|"
                r"\babove reference\b|\bbelow reference\b|"
                r"\bactual versus? reference\b",
                re.IGNORECASE,
            ),
        ),
    ),
    (
        AnalyticalClaimType.PERIOD_COMPARISON,
        (
            re.compile(
                r"\bcompared with\b|\bcompared to\b|"
                r"\bversus\b|\bvs\.?\b|"
                r"\bperiod[- ]over[- ]period\b",
                re.IGNORECASE,
            ),
        ),
    ),
    (
        AnalyticalClaimType.TREND,
        (
            re.compile(
                r"\btrend\b|\bincreas(?:e|ed|es|ing)\b|"
                r"\bdecreas(?:e|ed|es|ing)\b|"
                r"\bdeclin(?:e|ed|es|ing)\b|"
                r"\bgrow(?:s|th|ing)?\b|"
                r"\brose\b|\bfell\b|\bfluctuat(?:e|ed|es|ing)\b|"
                r"\bstable\b|\bunchanged\b",
                re.IGNORECASE,
            ),
        ),
    ),
)

_ANALYSIS_TYPE_BY_CLAIM: dict[AnalyticalClaimType, str] = {
    AnalyticalClaimType.TREND: "trend",
    AnalyticalClaimType.PERIOD_COMPARISON: "period_comparison",
    AnalyticalClaimType.VARIANCE: "variance",
    AnalyticalClaimType.CONTRIBUTION: "contribution",
    AnalyticalClaimType.SEGMENTATION: "segmentation",
    AnalyticalClaimType.ROOT_CAUSE: "root_cause",
}


def _normalize_name(value: str) -> str:
    """Normalize names for exact token-based matching."""

    return " ".join(re.findall(r"[a-z0-9]+", value.casefold()))


def _name_pattern(value: str) -> re.Pattern[str] | None:
    """Build a boundary-aware pattern for a normalized name."""

    normalized = _normalize_name(value)
    if not normalized:
        return None

    body = r"[\W_]+".join(
        re.escape(token)
        for token in normalized.split()
    )

    return re.compile(
        rf"(?<![A-Za-z0-9]){body}(?![A-Za-z0-9])",
        re.IGNORECASE,
    )


def _contains_name(text: str, name: str) -> bool:
    pattern = _name_pattern(name)
    return pattern is not None and pattern.search(text) is not None


def _claim_type_for_clause(
    clause: str,
) -> AnalyticalClaimType | None:
    """Select the most specific claim type expressed by a clause."""

    for claim_type, patterns in _CLAIM_CUES:
        if any(pattern.search(clause) for pattern in patterns):
            return claim_type

    return None


def _claim_spans(text: str) -> tuple[tuple[int, int], ...]:
    """Split answer text into clauses while preserving original offsets."""

    boundaries = re.compile(
        r"(?<!\d)[.!?;]+"
        r"|[.!?](?!\d)"
        r"|\n+"
        r"|\s+\b(?:but|while|whereas)\b\s+"
        r"|,\s+(?=[A-Za-z])",
        re.IGNORECASE,
    )

    spans: list[tuple[int, int]] = []
    start = 0

    for match in boundaries.finditer(text):
        end = match.start()
        if text[start:end].strip():
            spans.append((start, end))
        start = match.end()

    if text[start:].strip():
        spans.append((start, len(text)))

    return tuple(spans)


def _unique_values(values: list[str]) -> tuple[str, ...]:
    """Return non-empty values in first-seen order without duplicates."""

    return tuple(dict.fromkeys(value for value in values if value.strip()))


def _facts_for_claim_type(
    registry: EvidenceFactRegistry,
    claim_type: AnalyticalClaimType,
) -> tuple[EvidenceFact, ...]:
    """Select facts originating from the relevant analytical operation."""

    expected_type = _ANALYSIS_TYPE_BY_CLAIM[claim_type]

    return tuple(
        fact
        for fact in registry.facts
        if fact.analysis_type == expected_type
    )


def _root_cause_request_ids(
    registry: EvidenceFactRegistry,
) -> tuple[str, ...]:
    """Return root-cause request IDs and their declared dependencies."""

    request_ids: list[str] = []

    for fact in registry.facts:
        if fact.analysis_type != "root_cause":
            continue

        request_ids.append(fact.request_id)
        request_ids.extend(fact.depends_on)

    return _unique_values(request_ids)


def _related_facts(
    registry: EvidenceFactRegistry,
    claim_type: AnalyticalClaimType,
) -> tuple[EvidenceFact, ...]:
    """Resolve facts to the claim's operation and root-cause dependencies."""

    if claim_type != AnalyticalClaimType.ROOT_CAUSE:
        return _facts_for_claim_type(registry, claim_type)

    request_ids = set(_root_cause_request_ids(registry))
    if not request_ids:
        return ()

    return tuple(
        fact
        for fact in registry.facts
        if fact.request_id in request_ids
    )


def _context_values(
    clause: str,
    facts: tuple[EvidenceFact, ...],
    attribute: str,
) -> tuple[str, ...]:
    """Find exact context values represented in a claim clause."""

    candidates = _unique_values(
        [
            value
            for fact in facts
            if isinstance((value := getattr(fact, attribute)), str)
        ]
    )

    return tuple(
        candidate
        for candidate in candidates
        if _contains_name(clause, candidate)
    )


class AnalyticalClaimContextExtractor:
    """Identify analytical claim types and their evidence context."""

    def extract(
        self,
        answer: str,
        registry: EvidenceFactRegistry,
    ) -> tuple[AnalyticalClaimContext, ...]:
        """Extract claims and associate exact evidence context candidates."""

        if not isinstance(answer, str):
            raise TypeError("Answer must be a string.")

        if not isinstance(registry, EvidenceFactRegistry):
            raise TypeError(
                "Registry must be an EvidenceFactRegistry instance."
            )

        if not answer.strip():
            return ()

        claims: list[AnalyticalClaimContext] = []

        for start, end in _claim_spans(answer):
            clause = answer[start:end].strip()
            if not clause:
                continue

            leading_offset = len(answer[start:end]) - len(
                answer[start:end].lstrip()
            )
            claim_start = start + leading_offset
            claim_end = claim_start + len(clause)

            # Remove common introductory labels without losing alignment
            # with the original answer text.
            prefix_match = re.match(
                r"(?:summary|overview|analysis|result|answer)\s*:\s*",
                clause,
                re.IGNORECASE,
            )
            if prefix_match:
                prefix_length = prefix_match.end()
                clause = clause[prefix_length:]
                claim_start += prefix_length
                claim_end = claim_start + len(clause)

            claim_type = _claim_type_for_clause(clause)
            if claim_type is None:
                continue

            related_facts = _related_facts(
                registry,
                claim_type,
            )

            metric_candidates = _unique_values(
                [
                    fact.metric
                    for fact in related_facts
                    if fact.metric is not None
                ]
            )
            metrics = tuple(
                metric
                for metric in metric_candidates
                if _contains_name(clause, metric)
            )

            if metrics:
                matching_facts = tuple(
                    fact
                    for fact in related_facts
                    if fact.metric in metrics
                )
            else:
                matching_facts = related_facts

            categories = _context_values(
                clause,
                matching_facts,
                "category",
            )
            dimensions = _context_values(
                clause,
                matching_facts,
                "dimension",
            )

            # A matched category identifies its associated dimension even
            # when the answer does not explicitly name the dimension.
            if not dimensions and categories:
                dimensions = _unique_values(
                    [
                        fact.dimension
                        for fact in matching_facts
                        if fact.category in categories
                        and fact.dimension is not None
                    ]
                )

            periods = _context_values(
                clause,
                matching_facts,
                "period",
            )

            # Once a claim identifies a period, retain the complete period
            # context from the same matched analytical operation.
            if periods:
                periods = _unique_values(
                    [
                        fact.period
                        for fact in matching_facts
                        if fact.period is not None
                    ]
                )

            fact_ids = _unique_values(
                [fact.fact_id for fact in matching_facts]
            )

            request_ids = _unique_values(
                [fact.request_id for fact in matching_facts]
            )

            if claim_type == AnalyticalClaimType.ROOT_CAUSE:
                request_ids = _unique_values(
                    list(request_ids)
                    + list(_root_cause_request_ids(registry))
                )

            ambiguity_count = sum(
                len(values) > 1
                for values in (
                    metrics,
                    dimensions,
                    categories,
                    periods,
                )
            )

            claims.append(
                AnalyticalClaimContext(
                    claim_type=claim_type,
                    text=clause,
                    start=claim_start,
                    end=claim_end,
                    metrics=metrics,
                    dimensions=dimensions,
                    categories=categories,
                    periods=periods,
                    request_ids=request_ids,
                    fact_ids=fact_ids,
                    ambiguous=ambiguity_count > 0,
                )
            )

        return tuple(claims)
