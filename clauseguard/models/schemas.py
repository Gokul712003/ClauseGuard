"""
ClauseGuard — Pydantic v2 data model.

Single source of truth for every structured object that moves through the
4-agent pipeline (Extractor -> Scorer -> Absence -> Power) plus the
configuration, metadata, and final report objects used by the CLI,
renderer, cache, and exporters.

Design notes:
- Every agent returns a Pydantic model (never raw LLM text). List outputs
  are wrapped in a holder model (e.g. ExtractedClauseList) so litellm
  structured-output receives a single JSON object, not a bare array.
- Field `description=` strings are forwarded by litellm into the JSON
  schema the LLM sees; they double as mini-prompts and must stay crisp.
- Project-wide model config: reject extra fields, auto-strip whitespace,
  keep enums typed (not coerced to their string values) so the renderer
  can branch on enum identity.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


# ---------------------------------------------------------------------------
# Shared model config
# ---------------------------------------------------------------------------

_BASE_CONFIG = ConfigDict(
    extra="forbid",
    str_strip_whitespace=True,
    use_enum_values=False,
    validate_assignment=True,
)


class _Base(BaseModel):
    """Project-wide Pydantic base. All ClauseGuard models inherit from this."""

    model_config = _BASE_CONFIG


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class ClauseType(str, Enum):
    """The fixed taxonomy Agent 1 must classify every extracted clause into."""

    TERMINATION = "TERMINATION"
    LIABILITY = "LIABILITY"
    IP_OWNERSHIP = "IP_OWNERSHIP"
    NON_COMPETE = "NON_COMPETE"
    PAYMENT_TERMS = "PAYMENT_TERMS"
    DISPUTE_RESOLUTION = "DISPUTE_RESOLUTION"
    CONFIDENTIALITY = "CONFIDENTIALITY"
    INDEMNIFICATION = "INDEMNIFICATION"
    GOVERNING_LAW = "GOVERNING_LAW"
    FORCE_MAJEURE = "FORCE_MAJEURE"
    EXCLUSIVITY = "EXCLUSIVITY"
    WARRANTY = "WARRANTY"
    OTHER = "OTHER"


class ContractType(str, Enum):
    """High-level contract category; drives which StandardClauseSet and
    CRITICAL_CLAUSES_BY_TYPE checklist the pipeline loads."""

    SPONSORSHIP = "SPONSORSHIP"
    MANUFACTURING = "MANUFACTURING"
    LICENSE = "LICENSE"
    FRANCHISE = "FRANCHISE"
    EMPLOYMENT = "EMPLOYMENT"
    NDA = "NDA"
    SERVICE = "SERVICE"
    OTHER = "OTHER"


class DocumentType(str, Enum):
    """Classification produced by the PDF parser before the pipeline runs."""

    STANDALONE = "STANDALONE"
    AMENDMENT = "AMENDMENT"
    REDACTED = "REDACTED"


class Confidence(str, Enum):
    """Confidence band used by Agent 2 when scoring a clause."""

    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class RiskLevel(str, Enum):
    """Risk band used by Agent 3 for missing clauses."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class PipelineMode(str, Enum):
    """CLI --mode flag. QUICK filters to HIGH/CRITICAL findings only."""

    FULL = "full"
    QUICK = "quick"


class ExportFormat(str, Enum):
    """CLI --export flag."""

    MARKDOWN = "markdown"
    JSON = "json"


class ModelChoice(str, Enum):
    """CLI --model flag. Values are the exact strings litellm expects when
    routing to each provider. Extend here (not inside llm_client.py).

    ``KIMI_K2_5`` is the current ClauseGuard default: Moonshot's flagship
    Kimi K2.5 model with a large native output budget, which is what the
    agent stages actually need (the legacy ``moonshot-v1-32k`` truncates
    structured JSON output aggressively even with an explicit ``max_tokens``
    on typical Moonshot API tiers). The older ``MOONSHOT_32K`` /
    ``MOONSHOT_128K`` values are kept as fallbacks but should not be the
    default for any agent stage.
    """

    GPT5_MINI = "gpt-5-mini"
    KIMI_K2_5 = "moonshot/kimi-k2.5"
    MOONSHOT_32K = "moonshot/moonshot-v1-32k"
    MOONSHOT_128K = "moonshot/moonshot-v1-128k"
    GEMINI = "gemini/gemini-1.5-pro"
    GPT4O_MINI = "gpt-4o-mini"
    OLLAMA_LLAMA3 = "ollama/llama3"


# ---------------------------------------------------------------------------
# Document metadata + pipeline configuration
# ---------------------------------------------------------------------------


class DocumentMetadata(_Base):
    """Everything the PDF parser and CLI know about the input document
    before any LLM call is made."""

    file_path: str = Field(..., description="Absolute or relative path to the source PDF.")
    file_hash_md5: str = Field(
        ...,
        description="MD5 of the PDF bytes; used as the cache key under .clauseguard_cache/.",
        min_length=32,
        max_length=32,
    )
    page_count: int = Field(..., ge=0, description="Number of pages in the PDF.")
    word_count: int = Field(..., ge=0, description="Whitespace-tokenised word count of cleaned text.")
    document_type: DocumentType = Field(
        ...,
        description="STANDALONE (full contract), AMENDMENT (modifies an earlier contract), "
        "or REDACTED (contains [REDACTED_CLAUSE] markers).",
    )
    contract_type: ContractType = Field(
        ...,
        description="High-level category: sponsorship, manufacturing, license, franchise, "
        "employment, nda, service, or other. Supplied by the CLI flag or auto-detected.",
    )
    party_perspective: str = Field(
        "",
        description="Name of the party the analysis is written from the perspective of. "
        "Empty string means not yet resolved by the CLI.",
    )
    counterparty: Optional[str] = Field(
        None,
        description="Detected counterparty name, if any. None if not confidently detected.",
    )
    redaction_count: int = Field(
        0,
        ge=0,
        description="Number of [REDACTED_CLAUSE] tokens found after normalisation.",
    )
    is_amendment: bool = Field(
        False,
        description="True if the parser detected amendment language in the first 500 words.",
    )
    title: Optional[str] = Field(
        None,
        description="Best-effort document title extracted from the first non-empty line.",
        max_length=200,
    )


class PipelineConfig(_Base):
    """Fully-resolved CLI flags. Snapshotted into the report so runs are reproducible."""

    model: ModelChoice = Field(..., description="LLM backend selected for this run.")
    mode: PipelineMode = Field(
        ...,
        description="full = include all findings; quick = filter to HIGH/CRITICAL only.",
    )
    party: Optional[str] = Field(
        None,
        description="Raw --party flag value. None if the CLI auto-detected and asked the user.",
    )
    contract_type: Optional[ContractType] = Field(
        None,
        description="Raw --contract-type flag value. None means auto-detect from content.",
    )
    export: Optional[ExportFormat] = Field(
        None,
        description="markdown or json if --export was supplied, else None (terminal-only).",
    )
    no_cache: bool = Field(
        False,
        description="If True, force a fresh run and ignore .clauseguard_cache/<hash>/.",
    )


# ---------------------------------------------------------------------------
# Agent 1 — ClauseExtractor
# ---------------------------------------------------------------------------


class ExtractedClause(_Base):
    """One clause identified by Agent 1. No scoring yet; Agent 2 enriches."""

    clause_type: ClauseType = Field(
        ...,
        description="The taxonomy label for this clause. Use OTHER only if no category fits.",
    )
    raw_text: str = Field(
        ...,
        min_length=1,
        description="The verbatim clause text as it appears in the contract. Preserve "
        "any [REDACTED_CLAUSE] tokens as-is; do not speculate about their content.",
    )
    page_number: int = Field(
        ...,
        ge=1,
        description="1-indexed page number where this clause starts, recovered from the "
        "[PAGE n] markers the parser injects.",
    )
    word_count: int = Field(..., ge=1, description="Whitespace-tokenised word count of raw_text.")
    has_redactions: bool = Field(
        ...,
        description="True if raw_text contains one or more [REDACTED_CLAUSE] tokens.",
    )
    section_reference: Optional[str] = Field(
        None,
        description="Section identifier as cited in the contract, e.g. '§4.2' or "
        "'Section 7(b)'. None if no explicit section label exists. Used by Agent 4 "
        "to ground evidence points in real citations.",
        max_length=64,
    )


class ExtractedClauseList(_Base):
    """Holder for Agent 1's list output (structured output wants a single object)."""

    clauses: list[ExtractedClause] = Field(
        default_factory=list,
        description="Every clause found in the contract, ordered by page then section.",
    )


# ---------------------------------------------------------------------------
# Agent 2 — DeviationScorer
# ---------------------------------------------------------------------------


class ScoredClause(ExtractedClause):
    """Agent 2 output: an ExtractedClause enriched with deviation scoring."""

    deviation_score: int = Field(
        ...,
        ge=1,
        le=10,
        description="1 = industry standard for this clause_type within this contract_type, "
        "10 = extremely unusual / risky FROM the perspective of party_perspective.",
    )
    deviation_reason: str = Field(
        ...,
        min_length=1,
        description="One- to two-sentence explanation of what makes this clause deviate "
        "(or not) from the standard, framed against party_perspective.",
    )
    standard_comparison: str = Field(
        ...,
        min_length=1,
        description="A concise quote or paraphrase of the industry-standard equivalent "
        "clause from the StandardClauseSet, for side-by-side comparison.",
    )
    score_confidence: Confidence = Field(
        ...,
        description="HIGH when clause text is complete and clearly analogous to a standard; "
        "MEDIUM when partial context; LOW when has_redactions=True or text is ambiguous.",
    )


class ScoredClauseList(_Base):
    """Holder for Agent 2's list output."""

    scored_clauses: list[ScoredClause] = Field(
        default_factory=list,
        description="Every extracted clause after deviation scoring.",
    )


# ---------------------------------------------------------------------------
# Agent 3 — AbsenceDetector
# ---------------------------------------------------------------------------


class MissingClause(_Base):
    """A clause type that CRITICAL_CLAUSES_BY_TYPE says should be present for
    this contract_type but was not emitted by Agent 1."""

    missing_clause_type: ClauseType = Field(
        ...,
        description="The clause type that is absent from the contract.",
    )
    risk_level: RiskLevel = Field(
        ...,
        description="How dangerous this omission is for party_perspective specifically.",
    )
    risk_explanation: str = Field(
        ...,
        min_length=1,
        description="One- to three-sentence explanation of what could go wrong for "
        "party_perspective if this clause remains absent.",
    )
    recommended_language: str = Field(
        ...,
        min_length=1,
        max_length=400,
        description="A single sentence of suggested contract language to insert. "
        "Must not contain newlines and must read as one sentence.",
    )

    @field_validator("recommended_language")
    @classmethod
    def _single_sentence(cls, v: str) -> str:
        """Enforce the 'one sentence' contract: strip newlines, reject multi-sentence text."""
        if "\n" in v:
            raise ValueError("recommended_language must be a single line (no newlines).")
        # A crude single-sentence check: at most one terminal punctuation mark in the
        # interior. We allow a trailing . ! or ? but not multiple sentence-enders
        # followed by more words.
        stripped = v.strip()
        interior = stripped[:-1] if stripped and stripped[-1] in ".!?" else stripped
        for terminator in (". ", "! ", "? "):
            if terminator in interior:
                raise ValueError(
                    "recommended_language must be a single sentence; found sentence "
                    f"break '{terminator.strip()}' inside the text."
                )
        return stripped


class MissingClauseList(_Base):
    """Holder for Agent 3's list output."""

    missing_clauses: list[MissingClause] = Field(
        default_factory=list,
        description="Every mandatory clause (per CRITICAL_CLAUSES_BY_TYPE) absent from "
        "the contract, with per-party risk analysis.",
    )


# ---------------------------------------------------------------------------
# Agent 4 — PowerBalanceAnalyser
# ---------------------------------------------------------------------------


class EvidencePoint(_Base):
    """One of exactly three evidence points grounding the power-balance score."""

    section_reference: str = Field(
        ...,
        min_length=1,
        max_length=64,
        description="The section identifier this evidence is drawn from, e.g. '§4.2' or "
        "'Section 7(b)'. Must be a real reference found in the contract.",
    )
    explanation: str = Field(
        ...,
        min_length=1,
        description="Why this clause evidences the power balance, framed from "
        "party_perspective (1-3 sentences).",
    )


class PowerBalanceReport(_Base):
    """Agent 4 synthesis: the final verdict plus the top three things to fix."""

    power_balance_score: int = Field(
        ...,
        ge=1,
        le=10,
        description="1 = heavily favours counterparty, 5 = balanced, "
        "10 = heavily favours party_perspective.",
    )
    favours_party: str = Field(
        ...,
        min_length=1,
        description="Plain-English statement of who the contract favours, e.g. "
        "'heavily favours counterparty' or 'slight tilt toward party_perspective'.",
    )
    evidence_list: list[EvidencePoint] = Field(
        ...,
        min_length=3,
        max_length=3,
        description="Exactly three evidence points, each citing a real section_reference.",
    )
    executive_summary: str = Field(
        ...,
        min_length=1,
        description="At most three sentences summarising the overall balance for the "
        "renderer's executive-summary panel.",
    )
    top_3_urgent_actions: list[str] = Field(
        ...,
        min_length=3,
        max_length=3,
        description="Exactly three concrete actions party_perspective should negotiate "
        "or fix before signing, ordered by urgency.",
    )

    @field_validator("executive_summary")
    @classmethod
    def _max_three_sentences(cls, v: str) -> str:
        """Hard cap the executive summary at three sentences."""
        cleaned = v.strip()
        trailing = cleaned[-1] if cleaned else ""
        body = cleaned[:-1] if trailing in ".!?" else cleaned
        # Count sentence breaks inside `body` (terminator followed by whitespace).
        sentence_breaks = 0
        for terminator in (". ", "! ", "? "):
            sentence_breaks += body.count(terminator)
        if sentence_breaks > 2:
            raise ValueError("executive_summary must be at most 3 sentences.")
        return cleaned

    @field_validator("top_3_urgent_actions")
    @classmethod
    def _non_empty_actions(cls, v: list[str]) -> list[str]:
        """Reject empty / whitespace-only action strings slipping past min_length."""
        cleaned = [action.strip() for action in v]
        if any(not action for action in cleaned):
            raise ValueError("top_3_urgent_actions entries must be non-empty.")
        return cleaned


# ---------------------------------------------------------------------------
# Final aggregate — ClauseGuardReport
# ---------------------------------------------------------------------------


class ClauseGuardReport(_Base):
    """The one object everything downstream (renderer, markdown export,
    json export, cache) consumes. Fully reproducible from its own JSON."""

    metadata: DocumentMetadata = Field(
        ...,
        description="Everything known about the source document.",
    )
    config: PipelineConfig = Field(
        ...,
        description="Resolved CLI flags snapshot for reproducibility.",
    )
    scored_clauses: list[ScoredClause] = Field(
        default_factory=list,
        description="Agent 2 output: every clause with deviation score + confidence.",
    )
    missing_clauses: list[MissingClause] = Field(
        default_factory=list,
        description="Agent 3 output: mandatory clauses absent from the contract.",
    )
    power_balance: PowerBalanceReport = Field(
        ...,
        description="Agent 4 synthesis: final score, evidence, summary, urgent actions.",
    )
    generated_at: datetime = Field(
        default_factory=datetime.now,
        description="Local-time timestamp when this report was assembled.",
    )
    cache_hits: list[str] = Field(
        default_factory=list,
        description="Names of pipeline stages loaded from .clauseguard_cache/ on this "
        "run (e.g. ['agent1', 'agent3']). Empty on a fully fresh run.",
    )
    amendment_warning: Optional[str] = Field(
        None,
        description="Populated when metadata.document_type == AMENDMENT. Explains that "
        "the analysis is incomplete without the original contract and that only the "
        "modified clauses were reviewed. Rendered as a yellow warning panel and "
        "included verbatim in markdown / json exports.",
    )


__all__ = [
    "ClauseType",
    "ContractType",
    "DocumentType",
    "Confidence",
    "RiskLevel",
    "PipelineMode",
    "ExportFormat",
    "ModelChoice",
    "DocumentMetadata",
    "PipelineConfig",
    "ExtractedClause",
    "ExtractedClauseList",
    "ScoredClause",
    "ScoredClauseList",
    "MissingClause",
    "MissingClauseList",
    "EvidencePoint",
    "PowerBalanceReport",
    "ClauseGuardReport",
]
