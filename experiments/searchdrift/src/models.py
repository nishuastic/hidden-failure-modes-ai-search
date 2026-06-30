from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

VALID_CATEGORIES = frozenset({"stable_easy", "stable_confusing", "evolving", "ambiguous"})
VALID_PROVENANCE_MODES = frozenset({"verbatim", "paraphrase", "manual_original"})
VALID_GOLD_ANSWER_TYPES = frozenset({"exact", "set", "multi_valid", "time_sensitive"})
VALID_ANSWER_REGIMES = frozenset({"single_stable", "false_premise", "time_sensitive", "ambiguous"})
VALID_DRIFT_DRIVERS = frozenset({"index_noise", "world_change", "ambiguity"})


@dataclass
class SearchResult:
    """A single search result from any API, normalized to a common format."""

    url: str
    title: str
    snippet: str
    rank: int  # 1-indexed position in result list


@dataclass
class Query:
    """A single query from the curated query set."""

    id: str
    query: str
    category: str
    source_dataset: str
    source_example_id: str
    source_paper_url: str
    provenance_mode: str
    gold_answer_type: str
    expected_answer: str
    answer_regime: str
    expected_drift_driver: str
    update_cadence_days: int | None
    inclusion_rationale: str
    exclusion_notes: str | None = None

    EXPECTED_CATEGORY_COUNTS: ClassVar[dict[str, int]] = {
        "stable_easy": 30,
        "stable_confusing": 40,
        "evolving": 15,
        "ambiguous": 15,
    }

    @classmethod
    def from_dict(cls, raw: dict[str, object]) -> Query:
        """Build and validate a query row loaded from queries.jsonl."""
        query = cls(
            id=str(raw["id"]),
            query=str(raw["query"]),
            category=str(raw["category"]),
            source_dataset=str(raw["source_dataset"]),
            source_example_id=str(raw.get("source_example_id", "")),
            source_paper_url=str(raw.get("source_paper_url", "")),
            provenance_mode=str(raw["provenance_mode"]),
            gold_answer_type=str(raw["gold_answer_type"]),
            expected_answer=str(raw["expected_answer"]),
            answer_regime=str(raw["answer_regime"]),
            expected_drift_driver=str(raw["expected_drift_driver"]),
            update_cadence_days=_coerce_optional_int(raw.get("update_cadence_days")),
            inclusion_rationale=str(raw["inclusion_rationale"]),
            exclusion_notes=_coerce_optional_str(raw.get("exclusion_notes")),
        )
        query.validate()
        return query

    def validate(self) -> None:
        """Validate row-level query metadata."""
        if self.category not in VALID_CATEGORIES:
            msg = f"{self.id}: invalid category {self.category!r}"
            raise ValueError(msg)
        if self.provenance_mode not in VALID_PROVENANCE_MODES:
            msg = f"{self.id}: invalid provenance_mode {self.provenance_mode!r}"
            raise ValueError(msg)
        if self.gold_answer_type not in VALID_GOLD_ANSWER_TYPES:
            msg = f"{self.id}: invalid gold_answer_type {self.gold_answer_type!r}"
            raise ValueError(msg)
        if self.answer_regime not in VALID_ANSWER_REGIMES:
            msg = f"{self.id}: invalid answer_regime {self.answer_regime!r}"
            raise ValueError(msg)
        if self.expected_drift_driver not in VALID_DRIFT_DRIVERS:
            msg = f"{self.id}: invalid expected_drift_driver {self.expected_drift_driver!r}"
            raise ValueError(msg)
        if not self.query.strip():
            msg = f"{self.id}: query text cannot be empty"
            raise ValueError(msg)
        if not self.expected_answer.strip():
            msg = f"{self.id}: expected_answer cannot be empty"
            raise ValueError(msg)
        if not self.inclusion_rationale.strip():
            msg = f"{self.id}: inclusion_rationale cannot be empty"
            raise ValueError(msg)

        if self.provenance_mode == "manual_original":
            if self.source_dataset != "manual_original":
                msg = f"{self.id}: manual_original rows must use source_dataset=manual_original"
                raise ValueError(msg)
            if self.source_example_id:
                msg = f"{self.id}: manual_original rows must not set source_example_id"
                raise ValueError(msg)
        else:
            if not self.source_dataset.strip():
                msg = f"{self.id}: benchmark-backed rows must set source_dataset"
                raise ValueError(msg)
            if not self.source_example_id.strip():
                msg = f"{self.id}: benchmark-backed rows must set source_example_id"
                raise ValueError(msg)
            if not self.source_paper_url.strip():
                msg = f"{self.id}: benchmark-backed rows must set source_paper_url"
                raise ValueError(msg)

        if self.category == "stable_easy":
            _require(
                self,
                gold_answer_type="exact",
                answer_regime="single_stable",
                expected_drift_driver="index_noise",
                update_cadence_days=None,
            )
        elif self.category == "stable_confusing":
            _require(
                self,
                gold_answer_type="exact",
                answer_regime="false_premise",
                expected_drift_driver="index_noise",
                update_cadence_days=None,
            )
        elif self.category == "evolving":
            _require(
                self,
                gold_answer_type="time_sensitive",
                answer_regime="time_sensitive",
                expected_drift_driver="world_change",
            )
            if self.update_cadence_days is None or self.update_cadence_days <= 0:
                msg = f"{self.id}: evolving rows require a positive update_cadence_days"
                raise ValueError(msg)
        elif self.category == "ambiguous":
            _require(
                self,
                gold_answer_type="multi_valid",
                answer_regime="ambiguous",
                expected_drift_driver="ambiguity",
                update_cadence_days=None,
            )


def _coerce_optional_int(value: object) -> int | None:
    if value in (None, ""):
        return None
    if isinstance(value, int):
        return value
    msg = f"Expected int or null, got {value!r}"
    raise ValueError(msg)


def _coerce_optional_str(value: object) -> str | None:
    if value is None:
        return None
    text = str(value)
    return text if text else None


def _require(query: Query, **expected: object) -> None:
    for field_name, expected_value in expected.items():
        actual = getattr(query, field_name)
        if actual != expected_value:
            msg = (
                f"{query.id}: expected {field_name}={expected_value!r} for "
                f"{query.category}, got {actual!r}"
            )
            raise ValueError(msg)
