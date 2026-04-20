"""
ClauseGuard — Agent 2 (DeviationScorer).

Responsibility: turn Agent 1's ``ExtractedClauseList`` into a
``ScoredClauseList`` by comparing every clause against the
industry-standard reference for its ``clause_type`` within the
contract's ``contract_type``.

Contract with the rest of the pipeline:
- Input: ``ExtractedClauseList`` (Agent 1), ``DocumentMetadata``
  (provides ``contract_type`` + ``party_perspective``), ``PipelineConfig``
  (provides ``model``).
- Output: ``ScoredClauseList`` (Pydantic-validated).
- Side effects: none — caching is the caller's responsibility.

Design notes:

- Standards are loaded from :data:`clauseguard.knowledge.standards.STANDARDS`
  at call time. If no ``StandardClauseSet`` exists for the document's
  ``contract_type`` (should not happen — STANDARDS covers every
  ``ContractType`` — but defensive-coded anyway), every clause falls
  through to the deterministic no-standard branch.
- Clauses whose ``clause_type`` has no entry in the loaded
  ``StandardClauseSet`` (e.g. ``WARRANTY`` inside an ``NDA``) get a
  deterministic fallback (``deviation_score=5``, ``score_confidence=LOW``,
  ``standard_comparison="N/A"``) — no LLM call burned.
- Clauses that DO have a matching standard are batched in groups of
  :data:`BATCH_SIZE` (default 5) and scored by a single LLM call per
  batch, to keep latency / cost manageable on long contracts.
- After the LLM returns, a post-processing pass enforces the
  hard rule: ``has_redactions=True`` forces ``score_confidence=LOW``
  regardless of what the model said.

The prompt lives at module scope as :data:`SCORER_PROMPT`.
"""

from __future__ import annotations

import argparse
import sys
import textwrap

from pydantic import BaseModel, ConfigDict, Field
from rich.console import Console
from rich.table import Table

from clauseguard.knowledge.standards import (
    CONTRACT_TYPE_KEYWORDS,
    STANDARDS,
    StandardClause,
    StandardClauseSet,
)
from clauseguard.models.schemas import (
    ClauseType,
    Confidence,
    ContractType,
    DocumentMetadata,
    ExtractedClause,
    ExtractedClauseList,
    ModelChoice,
    PipelineConfig,
    PipelineMode,
    ScoredClause,
    ScoredClauseList,
)
from clauseguard.utils.env import load_env
from clauseguard.utils.llm_client import call_llm
from clauseguard.utils.pdf_parser import REDACTION_TOKEN, parse_pdf


# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------


SCORER_PROMPT = """You are ClauseGuard's deviation-scoring agent. For every clause in the batch the user sends you, you compare it against the industry-standard reference clause supplied WITH that clause and return a deviation score from the perspective of `party_perspective`.

INPUT SHAPE

The user message contains:
- party_perspective: the party whose perspective drives scoring. Higher deviation_score = worse FOR this party.
- contract_type: the overall contract category (e.g. SPONSORSHIP, LICENSE).
- A numbered list of clause blocks. Each block contains, in plain-text form:
    clause_index: 0-based integer unique within the batch.
    clause_type: taxonomy label (e.g. TERMINATION).
    section_reference: label as cited in the contract (e.g. §14.4) — may be "(none)".
    page: 1-indexed page number.
    has_redactions: true / false.
    raw_text: the verbatim clause text (may contain [REDACTED_CLAUSE] tokens).
    fair_standard: a description of what a balanced clause of this clause_type looks like for this contract category.
    red_flags: a list of phrases that signal risk in a clause of this clause_type.

TASK

For every clause block, emit EXACTLY ONE ScoringEntry with these fields:

- clause_index:
  Echo the input clause_index exactly. Do not renumber, reorder, or skip.

- deviation_score: integer 1-10, where:
    1-2  = closely matches fair_standard; balanced, or slightly favours party_perspective.
    3-4  = mild, commercially common deviation against party_perspective.
    5    = mixed / unclear / middle ground.
    6-7  = meaningful deviation against party_perspective — worth flagging.
    8-10 = extreme, highly unusual, one-sided deviation against party_perspective.

- deviation_reason:
  One or two sentences explaining WHY you scored it this way, framed from
  party_perspective. You MUST cite at least one short exact quote from raw_text
  (inside double quotes) that drives the score. If you cannot ground your reason
  in a quote from raw_text, return deviation_score=5 and score_confidence=LOW.

- standard_comparison:
  A short paraphrase or a concise quote of fair_standard so a human reader can
  compare side-by-side. Do not copy the entire fair_standard verbatim.

- score_confidence: HIGH / MEDIUM / LOW
    HIGH   = clause text is complete and clearly analogous to the standard.
    MEDIUM = partial context, or unusual-but-not-necessarily-risky wording.
    LOW    = has_redactions=true, or text is too ambiguous to score confidently.

HARD RULES

1. If has_redactions=true for a clause, score_confidence MUST be LOW for that
   clause. No exceptions. Do not try to guess around the redactions.

2. Never speculate about the content of [REDACTED_CLAUSE] tokens. Treat them
   as an information gap.

3. When uncertain, prefer deviation_score=5 with score_confidence=LOW over
   inventing plausible-sounding risk. Do not invent language that is not
   actually in raw_text.

4. The scoring perspective is party_perspective's. A clause favouring the
   counterparty raises the deviation_score; a clause favouring
   party_perspective lowers it. If party_perspective is "(not specified)",
   score against a neutral, balanced commercial counterparty baseline.

5. Return EXACTLY one ScoringEntry per input clause block. The count of
   scorings MUST equal the count of clause blocks in the batch.

OUTPUT

Return ONLY a JSON object matching this shape:

{
  "scorings": [
    {
      "clause_index": 0,
      "deviation_score": 7,
      "deviation_reason": "...",
      "standard_comparison": "...",
      "score_confidence": "HIGH"
    },
    ...
  ]
}

No commentary, no markdown, no explanation outside the JSON.
"""


# Number of clauses packed into a single LLM call. 5 keeps the prompt
# comfortably under any provider's context window even for long verbatim
# raw_text values, and keeps the model's attention on each clause without
# letting them blur together.
BATCH_SIZE = 5

# Fallback values used when no StandardClause exists for a given
# clause_type within the document's contract_type. Kept as module
# constants so the wording stays consistent across runs and is easy to
# audit against exports.
_NO_STANDARD_REASON = (
    "No standard available for this clause type in this contract category"
)
_NO_STANDARD_COMPARISON = "N/A"
_NO_STANDARD_SCORE = 5
_NO_STANDARD_CONFIDENCE = Confidence.LOW

_console = Console(stderr=True)


# ---------------------------------------------------------------------------
# Internal Pydantic models (batch-scoring response)
# ---------------------------------------------------------------------------
#
# These are deliberately NOT in schemas.py: they are the wire-shape
# between Agent 2 and its LLM backend, nothing outside this module
# needs to see them. Keeping them local avoids polluting the public
# schema surface with transient batch-protocol objects.


_INTERNAL_MODEL_CONFIG = ConfigDict(
    extra="forbid",
    str_strip_whitespace=True,
    use_enum_values=False,
    validate_assignment=True,
)


class _ScoringEntry(BaseModel):
    """One scoring result produced by the LLM for one clause in a batch."""

    model_config = _INTERNAL_MODEL_CONFIG

    clause_index: int = Field(
        ...,
        ge=0,
        description="0-based index within the batch. MUST match the input "
        "clause_index of the clause this entry is scoring.",
    )
    deviation_score: int = Field(..., ge=1, le=10)
    deviation_reason: str = Field(..., min_length=1)
    standard_comparison: str = Field(..., min_length=1)
    score_confidence: Confidence


class _BatchScoringResponse(BaseModel):
    """Wire-format object the scoring LLM returns per batch."""

    model_config = _INTERNAL_MODEL_CONFIG

    scorings: list[_ScoringEntry] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Batch construction & LLM invocation
# ---------------------------------------------------------------------------


def _format_red_flags(red_flags: list[str]) -> str:
    """Render a StandardClause.red_flags list as a compact bullet string."""
    if not red_flags:
        return "  (none listed)"
    return "\n".join(f"  - {flag!r}" for flag in red_flags)


def _build_clause_block(
    clause_index: int,
    clause: ExtractedClause,
    standard: StandardClause,
) -> str:
    """Render one clause + its matching standard as a plain-text block
    suitable for pasting into the user message."""
    section_ref = clause.section_reference or "(none)"
    # Indent the raw_text so multi-paragraph clauses stay visually
    # inside their block when the LLM reads them.
    raw_body = textwrap.indent(clause.raw_text.strip(), "  ")
    fair_body = textwrap.indent(standard.fair_standard.strip(), "  ")
    return (
        f"=== CLAUSE {clause_index} ===\n"
        f"clause_index: {clause_index}\n"
        f"clause_type: {clause.clause_type.value}\n"
        f"section_reference: {section_ref}\n"
        f"page: {clause.page_number}\n"
        f"has_redactions: {'true' if clause.has_redactions else 'false'}\n"
        f"raw_text:\n{raw_body}\n"
        f"fair_standard:\n{fair_body}\n"
        f"red_flags:\n{_format_red_flags(standard.red_flags)}\n"
    )


def _build_batch_user_message(
    party_perspective: str,
    contract_type: ContractType,
    batch: list[tuple[ExtractedClause, StandardClause]],
) -> str:
    """Assemble the user-message text for one scoring batch."""
    party = party_perspective.strip() or "(not specified)"
    header = (
        f"party_perspective: {party}\n"
        f"contract_type: {contract_type.value}\n"
        f"batch_size: {len(batch)}\n"
        "\n"
    )
    blocks = [
        _build_clause_block(idx, clause, std)
        for idx, (clause, std) in enumerate(batch)
    ]
    return header + "\n".join(blocks)


def _score_batch(
    batch: list[tuple[ExtractedClause, StandardClause]],
    metadata: DocumentMetadata,
    config: PipelineConfig,
) -> list[_ScoringEntry]:
    """
    Call the LLM to score a single batch of (clause, standard) pairs.

    Returns the list of ``_ScoringEntry`` objects in clause_index order.
    Raises if the LLM returns a mismatched count, a duplicate index, or
    an out-of-range index — any of these indicates the model either
    dropped a clause or hallucinated one, which we refuse to paper over
    silently.
    """
    user_message = _build_batch_user_message(
        party_perspective=metadata.party_perspective,
        contract_type=metadata.contract_type,
        batch=batch,
    )
    # reasoning_effort="minimal" is correct for scoring:
    # the fair_standard + red_flags are given in-prompt, so the model
    # is doing targeted comparison, not open-ended reasoning. Higher
    # effort adds latency without measurable accuracy gain.
    response = call_llm(
        prompt=SCORER_PROMPT,
        response_model=_BatchScoringResponse,
        model=config.model,
        context=user_message,
        max_tokens=8_000,
        reasoning_effort="minimal",
    )

    if len(response.scorings) != len(batch):
        raise RuntimeError(
            f"agent2: LLM returned {len(response.scorings)} scorings for a "
            f"batch of {len(batch)} clauses. Expected one scoring per clause."
        )
    by_index: dict[int, _ScoringEntry] = {}
    for entry in response.scorings:
        if entry.clause_index in by_index:
            raise RuntimeError(
                f"agent2: LLM returned duplicate clause_index "
                f"{entry.clause_index} in batch response."
            )
        if entry.clause_index < 0 or entry.clause_index >= len(batch):
            raise RuntimeError(
                f"agent2: LLM returned clause_index {entry.clause_index} "
                f"outside valid range [0, {len(batch) - 1}] for this batch."
            )
        by_index[entry.clause_index] = entry
    return [by_index[i] for i in range(len(batch))]


# ---------------------------------------------------------------------------
# ScoredClause assembly + post-processing
# ---------------------------------------------------------------------------


def _build_fallback_scored(clause: ExtractedClause) -> ScoredClause:
    """Deterministic scoring used when no StandardClause is defined for
    ``clause.clause_type`` within the document's contract category."""
    return ScoredClause(
        **clause.model_dump(),
        deviation_score=_NO_STANDARD_SCORE,
        deviation_reason=_NO_STANDARD_REASON,
        standard_comparison=_NO_STANDARD_COMPARISON,
        score_confidence=_NO_STANDARD_CONFIDENCE,
    )


def _build_scored_from_entry(
    clause: ExtractedClause,
    entry: _ScoringEntry,
) -> ScoredClause:
    """Combine one ``ExtractedClause`` with one LLM ``_ScoringEntry`` into
    a ``ScoredClause``. Does NOT apply the redaction rule — that's done
    once over the full list in :func:`_apply_redaction_rule`."""
    return ScoredClause(
        **clause.model_dump(),
        deviation_score=entry.deviation_score,
        deviation_reason=entry.deviation_reason,
        standard_comparison=entry.standard_comparison,
        score_confidence=entry.score_confidence,
    )


def _apply_redaction_rule(scored: ScoredClauseList) -> ScoredClauseList:
    """
    Enforce the hard post-processing rule:
    ``has_redactions=True`` forces ``score_confidence=LOW``.

    Runs as a single pass over the final list so it catches both the
    LLM-scored branch and the deterministic-fallback branch (fallback
    is already LOW, so this is a no-op there). A canonical secondary
    check on the raw_text guards against ``has_redactions`` being out
    of sync with the actual text — if the token is present but the
    flag was somehow False, we still force LOW.
    """
    out: list[ScoredClause] = []
    for c in scored.scored_clauses:
        text_has_token = REDACTION_TOKEN in c.raw_text
        has_redactions = bool(c.has_redactions) or text_has_token
        if has_redactions and c.score_confidence is not Confidence.LOW:
            out.append(
                c.model_copy(
                    update={
                        "has_redactions": True,
                        "score_confidence": Confidence.LOW,
                    }
                )
            )
        elif text_has_token and not c.has_redactions:
            # Flag was stale; text-of-record wins. Keep confidence.
            out.append(c.model_copy(update={"has_redactions": True}))
        else:
            out.append(c)
    return ScoredClauseList(scored_clauses=out)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def score_clauses(
    clauses: ExtractedClauseList,
    metadata: DocumentMetadata,
    config: PipelineConfig,
    cached: ScoredClauseList | None = None,
) -> ScoredClauseList:
    """
    Run Agent 2 over an ``ExtractedClauseList`` and return a
    ``ScoredClauseList`` with deviation scores + confidences populated.

    Pipeline:
    1. If ``cached`` is supplied, return it immediately (no work done).
    2. Load ``STANDARDS[metadata.contract_type]``. If absent (should be
       impossible — STANDARDS covers every ``ContractType``) every
       clause is treated as "no standard" and falls through to the
       deterministic branch.
    3. Partition every clause into:
         - ``fallback``: no StandardClause for its clause_type.
         - ``to_score``: a StandardClause exists; passes to the LLM.
    4. Batch ``to_score`` in groups of :data:`BATCH_SIZE` and call
       :func:`_score_batch` once per batch.
    5. Merge fallback + LLM-scored results back into the original order.
    6. Apply :func:`_apply_redaction_rule` to force
       ``score_confidence=LOW`` on any redacted clause.
    """
    if cached is not None:
        _console.print("[dim]agent2: loaded from cache[/dim]")
        # The redaction rule is cheap and idempotent; apply it to
        # cached output too so legacy caches can never silently violate
        # the hard post-processing rule.
        return _apply_redaction_rule(cached)

    standard_set: StandardClauseSet | None = STANDARDS.get(metadata.contract_type)
    if standard_set is None:
        _console.print(
            f"[yellow]agent2 warning:[/yellow] no StandardClauseSet for "
            f"contract_type={metadata.contract_type.value}; every clause "
            f"will receive the no-standard deterministic fallback."
        )

    # `results` is ordered the same as clauses.clauses. We preallocate
    # and fill in to keep merge-back trivial.
    results: list[ScoredClause | None] = [None] * len(clauses.clauses)
    to_score: list[tuple[int, ExtractedClause, StandardClause]] = []

    for idx, clause in enumerate(clauses.clauses):
        standard = None if standard_set is None else standard_set.get(clause.clause_type)
        if standard is None:
            results[idx] = _build_fallback_scored(clause)
        else:
            to_score.append((idx, clause, standard))

    fallback_count = len(clauses.clauses) - len(to_score)
    _console.print(
        f"[dim]agent2:[/dim] "
        f"{len(to_score)} clause{'s' if len(to_score) != 1 else ''} to score "
        f"via LLM, {fallback_count} via deterministic fallback "
        f"(no standard available)."
    )

    # Batch loop.
    for start in range(0, len(to_score), BATCH_SIZE):
        window = to_score[start : start + BATCH_SIZE]
        batch_pairs = [(c, s) for (_, c, s) in window]
        batch_num = start // BATCH_SIZE + 1
        total_batches = (len(to_score) + BATCH_SIZE - 1) // BATCH_SIZE
        _console.print(
            f"[dim]agent2:[/dim] scoring batch "
            f"[bold]{batch_num}[/bold]/{total_batches} "
            f"({len(window)} clause{'s' if len(window) != 1 else ''})"
        )
        entries = _score_batch(batch_pairs, metadata, config)
        for (orig_idx, clause, _std), entry in zip(window, entries):
            results[orig_idx] = _build_scored_from_entry(clause, entry)

    # Every slot must be filled at this point. A None would mean a
    # bookkeeping bug in the loop above.
    if any(r is None for r in results):
        missing = [i for i, r in enumerate(results) if r is None]
        raise RuntimeError(
            f"agent2: internal bookkeeping error — no scored clause produced "
            f"for original indices {missing}."
        )

    merged = ScoredClauseList(scored_clauses=[r for r in results if r is not None])
    return _apply_redaction_rule(merged)


# ---------------------------------------------------------------------------
# CLI entry point for in-the-loop testing
# ---------------------------------------------------------------------------


_MODEL_ALIASES: dict[str, ModelChoice] = {
    "gpt5-mini": ModelChoice.GPT5_MINI,
    "kimi-k2.5": ModelChoice.KIMI_K2_5,
    "moonshot-32k": ModelChoice.MOONSHOT_32K,
    "moonshot-128k": ModelChoice.MOONSHOT_128K,
    "gemini": ModelChoice.GEMINI,
    "gpt4o-mini": ModelChoice.GPT4O_MINI,
    "ollama:llama3": ModelChoice.OLLAMA_LLAMA3,
}


def _resolve_model(alias: str) -> ModelChoice:
    try:
        return _MODEL_ALIASES[alias]
    except KeyError as exc:
        raise SystemExit(
            f"unknown --model {alias!r}. "
            f"Supported: {', '.join(sorted(_MODEL_ALIASES))}"
        ) from exc


def _detect_contract_type(text: str) -> ContractType:
    """Best-effort contract_type detection via CONTRACT_TYPE_KEYWORDS.

    Uses the first keyword whose lowercase form appears in the first
    ~500 words of text, on the assumption that the contract title and
    opening recitals name the agreement explicitly. Falls back to
    ``ContractType.OTHER`` if no keyword matches.
    """
    head_words = text.split()[:500]
    head = " ".join(head_words).lower()
    for phrase, ctype in CONTRACT_TYPE_KEYWORDS.items():
        if phrase in head:
            return ctype
    return ContractType.OTHER


def _score_colour(score: int) -> str:
    """Green / yellow / red banding for the deviation score column."""
    if score <= 3:
        return "green"
    if score <= 6:
        return "yellow"
    return "red"


def _confidence_colour(confidence: Confidence) -> str:
    if confidence is Confidence.HIGH:
        return "green"
    if confidence is Confidence.MEDIUM:
        return "yellow"
    return "red"


def _clause_type_colour(ct: ClauseType) -> str:
    red_ish = {
        ClauseType.LIABILITY,
        ClauseType.INDEMNIFICATION,
        ClauseType.NON_COMPETE,
    }
    yellow_ish = {
        ClauseType.TERMINATION,
        ClauseType.IP_OWNERSHIP,
        ClauseType.EXCLUSIVITY,
        ClauseType.PAYMENT_TERMS,
    }
    if ct in red_ish:
        return "red"
    if ct in yellow_ish:
        return "yellow"
    if ct is ClauseType.OTHER:
        return "dim"
    return "cyan"


def _render_table(result: ScoredClauseList) -> None:
    """Pretty-print the scored clauses as a rich Table on stdout."""
    console = Console()
    table = Table(title="Agent 2 — Deviation Scores", show_lines=False)
    table.add_column("clause_type", no_wrap=True)
    table.add_column("§", no_wrap=True)
    table.add_column("score", justify="center")
    table.add_column("confidence", justify="center")
    table.add_column("deviation_reason (first 60 chars)")

    for c in result.scored_clauses:
        ct_colour = _clause_type_colour(c.clause_type)
        sc_colour = _score_colour(c.deviation_score)
        cf_colour = _confidence_colour(c.score_confidence)
        reason = c.deviation_reason.replace("\n", " ")
        preview = reason[:60]
        if len(reason) > 60:
            preview = preview.rstrip() + "\u2026"
        table.add_row(
            f"[{ct_colour}]{c.clause_type.value}[/{ct_colour}]",
            c.section_reference or "[dim]-[/dim]",
            f"[{sc_colour}]{c.deviation_score}[/{sc_colour}]",
            f"[{cf_colour}]{c.score_confidence.value}[/{cf_colour}]",
            preview,
        )

    console.print(table)
    console.print(
        f"\n[bold]{len(result.scored_clauses)}[/bold] clauses scored."
    )

    # Quick distribution summary at the bottom — helps eyeball whether
    # scoring collapsed to a single band (sign of a lazy LLM run).
    bands = {"low (1-3)": 0, "mid (4-6)": 0, "high (7-10)": 0}
    for c in result.scored_clauses:
        if c.deviation_score <= 3:
            bands["low (1-3)"] += 1
        elif c.deviation_score <= 6:
            bands["mid (4-6)"] += 1
        else:
            bands["high (7-10)"] += 1
    dist = ", ".join(f"{k}={v}" for k, v in bands.items())
    console.print(f"[dim]distribution:[/dim] {dist}")


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m clauseguard.pipeline.scorer",
        description="Agent 2 smoke-test harness: load cached Agent 1 "
        "output and produce deviation scores.",
    )
    p.add_argument("pdf_path", help="Path to the same PDF Agent 1 was run on.")
    p.add_argument(
        "--model",
        default="gpt4o-mini",
        help=f"One of: {', '.join(sorted(_MODEL_ALIASES))}. Default: gpt4o-mini.",
    )
    p.add_argument(
        "--party",
        default="",
        help="Name of the party whose perspective drives scoring.",
    )
    p.add_argument(
        "--contract-type",
        default="auto",
        help="Override contract_type (sponsorship, manufacturing, license, "
        "franchise, employment, nda, service, other). Default: auto (detect "
        "from document text via CONTRACT_TYPE_KEYWORDS).",
    )
    p.add_argument(
        "--no-cache",
        action="store_true",
        help="Force a fresh Agent 2 run even if a cached agent2 result exists. "
        "Agent 1 is still loaded from cache.",
    )
    return p.parse_args(argv)


def _resolve_contract_type(flag: str, text: str) -> ContractType:
    if flag == "auto":
        return _detect_contract_type(text)
    try:
        return ContractType(flag.upper())
    except ValueError as exc:
        valid = ", ".join(ct.value.lower() for ct in ContractType)
        raise SystemExit(
            f"unknown --contract-type {flag!r}. Supported: auto, {valid}."
        ) from exc


def main(argv: list[str]) -> int:
    load_env(verbose=True)
    args = _parse_args(argv)
    model = _resolve_model(args.model)

    _console.print(f"[dim]parsing[/dim] {args.pdf_path}")
    metadata, text = parse_pdf(args.pdf_path)
    contract_type = _resolve_contract_type(args.contract_type, text)
    metadata = metadata.model_copy(
        update={
            "party_perspective": args.party,
            "contract_type": contract_type,
        }
    )
    _console.print(
        f"[dim]parsed:[/dim] pages={metadata.page_count} "
        f"words={metadata.word_count} "
        f"contract_type={metadata.contract_type.value} "
        f"party={metadata.party_perspective or '(not specified)'}"
    )

    config = PipelineConfig(
        model=model,
        mode=PipelineMode.FULL,
        party=args.party or None,
        contract_type=contract_type,
        export=None,
        no_cache=args.no_cache,
    )

    from clauseguard.utils import cache as cache_mod

    # Agent 1 cache is REQUIRED — per spec we must not re-run Agent 1
    # from this harness. If absent, tell the user to run the extractor.
    agent1 = cache_mod.load(
        metadata.file_hash_md5, "agent1", ExtractedClauseList
    )
    if agent1 is None:
        _console.print(
            "[red]agent2:[/red] no cached Agent 1 output for this PDF. "
            "Run [bold]python -m clauseguard.pipeline.extractor "
            f"{args.pdf_path}[/bold] first."
        )
        return 2
    _console.print(
        f"[dim]agent2: loaded Agent 1 cache ("
        f"{len(agent1.clauses)} clauses)[/dim]"
    )

    cached_scored: ScoredClauseList | None = None
    if not args.no_cache:
        cached_scored = cache_mod.load(
            metadata.file_hash_md5, "agent2", ScoredClauseList
        )

    result = score_clauses(agent1, metadata, config, cached=cached_scored)

    cache_mod.save(metadata.file_hash_md5, "agent2", result)
    _console.print(
        f"[dim]agent2: saved to "
        f".clauseguard_cache/{metadata.file_hash_md5}/agent2.json[/dim]"
    )

    _render_table(result)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
