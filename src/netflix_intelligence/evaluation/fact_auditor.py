"""Verified fact-sheet generation and numeric claim grounding auditor."""

from __future__ import annotations

import re
from collections.abc import Mapping

from netflix_intelligence.domain.models import AuditSentenceResult, PipelineReport
from netflix_intelligence.exceptions import AuditError


class FactSheetBuilder:
    """Builds verifiable numeric fact dictionaries from a PipelineReport."""

    @staticmethod
    def build_facts(report: PipelineReport) -> dict[str, float | int]:
        """Extract verified integer and float metrics from pipeline outputs."""
        if not report.profiles:
            raise AuditError("Cannot build facts from an empty profile list")

        largest = max(report.profiles, key=lambda p: p.size)
        smallest = min(report.profiles, key=lambda p: p.size)
        kids_profile = min(
            report.profiles,
            key=lambda p: p.feature_means.get("maturity", float("inf")),
        )

        facts: dict[str, float | int] = {
            "titles_clustered": report.kept_count,
            "groups": report.chosen_k,
            "features_used": len(report.feature_names),
            "largest_group_size": largest.size,
            "smallest_group_size": smallest.size,
            "lowest_maturity_group_size": kids_profile.size,
            "lowest_maturity_score": round(kids_profile.feature_means.get("maturity", 0.0), 1),
            "age_level_scale_max": 3,
        }
        if kids_profile.highlight_tag_pct is not None:
            facts["lowest_maturity_highlight_tag_pct"] = round(kids_profile.highlight_tag_pct, 1)
        if report.dendrogram is not None:
            facts["last_join_height"] = round(report.dendrogram.last_join_height, 2)
        return facts

    @staticmethod
    def format_fact_sheet(report: PipelineReport) -> str:
        """Render a concise plain-text verified summary for human or LLM consumption."""
        facts = FactSheetBuilder.build_facts(report)
        lines = [
            (
                f"Verified results from grouping {facts['titles_clustered']:,} "
                f"{report.media_type.csv_label} titles into {facts['groups']} groups "
                f"using {facts['features_used']} numeric features "
                f"({', '.join(report.feature_names)})."
            ),
            "Genre tags were NOT used to build clusters; they were used only post-hoc.",
            f"- Largest group: {facts['largest_group_size']:,} titles.",
            f"- Smallest group: {facts['smallest_group_size']:,} titles.",
            (
                f"- Lowest-maturity group: {facts['lowest_maturity_group_size']:,} titles, "
                f"mean maturity={facts['lowest_maturity_score']}"
            ),
            "Not observed: viewer watch history, user ratings, or internal streaming algorithms.",
        ]
        return "\n".join(lines)


class ClaimNumberAuditor:
    """Checks narrative text tokens against verified numeric facts."""

    _NUMBER_PATTERN = re.compile(r"\d[\d,]*\.?\d*%?")

    def __init__(
        self,
        *,
        rel_tolerance: float = 0.005,
        abs_tolerance: float = 0.05,
    ) -> None:
        if rel_tolerance < 0 or abs_tolerance < 0:
            raise AuditError(
                "Tolerances must be non-negative",
                context={"rel_tolerance": rel_tolerance, "abs_tolerance": abs_tolerance},
            )
        self._rel_tolerance = rel_tolerance
        self._abs_tolerance = abs_tolerance

    def audit_text(
        self,
        text: str,
        facts: Mapping[str, float | int],
    ) -> AuditSentenceResult:
        """Flag numeric tokens in text that do not match any allowed verified fact."""
        if not facts:
            raise AuditError("Verified facts mapping cannot be empty")

        allowed_base = [abs(float(v)) for v in facts.values()]
        allowed_percent = [abs(float(v)) * 100.0 for v in facts.values() if 0.0 <= float(v) <= 1.0]
        allowed_all = allowed_base + allowed_percent

        unsupported: list[str] = []
        for raw_token in self._NUMBER_PATTERN.findall(text):
            is_pct = raw_token.endswith("%")
            cleaned = raw_token.rstrip("%").replace(",", "").rstrip(".")
            if not cleaned:
                continue
            value = float(cleaned)
            candidates = allowed_all if is_pct else allowed_base

            matched = any(
                abs(value - ref) <= max(self._rel_tolerance * abs(ref), self._abs_tolerance)
                for ref in candidates
            )
            if not matched:
                unsupported.append(raw_token)

        return AuditSentenceResult(sentence=text, unsupported_tokens=tuple(unsupported))

    def audit_sentences(
        self,
        sentences: list[str] | tuple[str, ...],
        facts: Mapping[str, float | int],
    ) -> tuple[AuditSentenceResult, ...]:
        """Audit a sequence of sentences independently."""
        return tuple(self.audit_text(sentence, facts) for sentence in sentences)
