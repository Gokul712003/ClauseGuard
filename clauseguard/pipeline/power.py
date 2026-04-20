"""
ClauseGuard — Agent 4 (PowerBalanceAnalyser).

Responsibility: synthesise the deviation scoring from Agent 2 and the
missing-clause analysis from Agent 3 into a single
``PowerBalanceReport``: a 1-10 score, a plain-English verdict, three
evidence points, a three-sentence executive summary, and three urgent
actions ``party_perspective`` should take before signing.

Contract with the rest of the pipeline:
- Input: ``ScoredClauseList`` (Agent 2), ``MissingClauseList`` (Agent 3),
  ``DocumentMetadata``, ``PipelineConfig``.
- Output: ``PowerBalanceReport`` (Pydantic-validated).
- Side effects: none — caching is the caller's responsibility.

Design notes:

- Context diet. We deliberately do NOT hand the LLM every scored
  clause. A ten-page contract routinely produces 60+ clauses of which
  most (OTHER / no-standard fallback) sit at the boring middle of
  the scale. We pass the LLM:

    * ``party_perspective`` + ``counterparty`` + ``contract_type``
    * The top N highest-deviation scored clauses (by score, then
      confidence) — enough to force the model to cite real section
      references.
    * Every CRITICAL and HIGH missing clause from Agent 3, plus any
      amendment notice.

  This keeps the power synthesis prompt under ~2k tokens even on
  large contracts, reducing cost and focusing the model on the
  actually-material findings.

- Wire model is relaxed. We use an internal ``_PowerReportLLM``
  model that keeps the list-length constraints (so the structured-
  output schema still forces EXACTLY 3 evidence points and EXACTLY 3
  urgent actions on the LLM side) but drops the custom
  ``executive_summary`` 3-sentence validator. A post-processing pass
  truncates the summary to 3 sentences deterministically before we
  promote the response to a validated ``PowerBalanceReport``. This
  avoids a class of retry-burning failures where the LLM writes a
  faithful 4-sentence summary and Pydantic rejects it.

- Defensive explicit checks. Even though the Pydantic promotion
  already enforces the "exactly 3" invariants, Agent 4 re-checks
  them explicitly and raises :class:`ValueError` with a specific
  message — so a schema regression upstream surfaces here loudly
  rather than as an opaque ValidationError deep inside litellm.

The prompt lives at module scope as :data:`POWER_PROMPT`.
"""

from __future__ import annotations

import argparse
import sys

from pydantic import BaseModel, ConfigDict, Field
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from clauseguard.knowledge.standards import CONTRACT_TYPE_KEYWORDS
from clauseguard.models.schemas import (
    ContractType,
    DocumentMetadata,
    DocumentType,
    EvidencePoint,
    MissingClause,
    MissingClauseList,
    ModelChoice,
    PipelineConfig,
    PipelineMode,
    PowerBalanceReport,
    RiskLevel,
    ScoredClause,
    ScoredClauseList,
)
from clauseguard.utils.env import load_env
from clauseguard.utils.llm_client import call_llm
from clauseguard.utils.pdf_parser import parse_pdf


# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------


POWER_PROMPT = """You are ClauseGuard's power-balance synthesis agent (Agent 4). You have already been given the highest-deviation scored clauses (Agent 2) and the critical / high-risk missing clauses (Agent 3). Your job is to combine those findings into a single balanced verdict written from party_perspective's point of view.

INPUT SHAPE

The user message contains, in plain text:
- party_perspective: the party whose side the analysis is written from.
- counterparty: the other named party, or "(unknown)".
- contract_type: the overall contract category.
- document_type: STANDALONE / AMENDMENT / REDACTED.
- TOP SCORED CLAUSES: a bulleted list of the clauses that deviate most from industry standard, each line carrying section_reference, clause_type, deviation_score, score_confidence, the deviation_reason (with its embedded quote from raw_text), and a short raw_text excerpt.
- MISSING CRITICAL/HIGH CLAUSES: a bulleted list of absent clause types at CRITICAL or HIGH risk, with a one-line risk explanation. May be empty.

TASK

Produce a single PowerBalanceReport JSON object with these fields:

- power_balance_score: integer 1-10.
    1-2  = heavily favours counterparty. party_perspective has almost no leverage.
    3-4  = favours counterparty. Multiple one-sided clauses tilt the contract away from party_perspective.
    5    = balanced. Roughly even give-and-take.
    6-7  = favours party_perspective. The contract leans in their direction.
    8-9  = heavily favours party_perspective.
    10   = extreme, one-sided favour to party_perspective.

- favours_party: a short plain-English statement consistent with the numeric score, e.g. "heavily favours counterparty" or "slight tilt toward Newegg".

- evidence_list: EXACTLY THREE EvidencePoint objects. Each MUST:
    * Use a section_reference copied verbatim from a TOP SCORED CLAUSE or MISSING CLAUSE entry. Do NOT invent section numbers. Do NOT paraphrase them (keep the "§" symbol if it was given).
    * Have a 1-3 sentence explanation framed from party_perspective. You MUST name party_perspective BY NAME (never "the party", "the customer"). Quote the actual contract language in double quotes when it strengthens the point.
    * Cover at least two distinct clause types across the three points (do not burn all three evidence points on the same section).

- executive_summary: at most THREE sentences. Plain prose. Must name party_perspective by name. State the overall verdict and the one or two biggest drivers of it.

- top_3_urgent_actions: EXACTLY THREE concrete actions party_perspective should take BEFORE signing, ordered by urgency (most urgent first). Each action must:
    * Be a single concrete instruction, not advice in the abstract. "Negotiate §14.4 to remove the fee-lock-in penalty" — not "review termination provisions".
    * Reference a specific section_reference OR a specific missing clause type where appropriate.
    * Be actionable by party_perspective's deal team at the negotiating table.

HARD RULES

1. The LIST-LENGTH RULE IS ABSOLUTE: evidence_list has EXACTLY three entries; top_3_urgent_actions has EXACTLY three entries. Not two, not four.
2. section_reference values in evidence_list MUST come from the inputs. If a TOP SCORED CLAUSE has section_reference="§14.4", your evidence can cite "§14.4" — never "Section 14" or "Clause 14.4".
3. Do not invent clauses. Everything you cite must trace back to an input line.
4. If document_type == AMENDMENT, acknowledge in the executive summary (one brief clause, not a separate sentence) that the analysis covers only the amendment, not the un-amended original.
5. Score the power balance from party_perspective's perspective. Low score = bad for party_perspective, high score = good for party_perspective. A contract that heavily favours the counterparty gets 1-3, not 8-10.

OUTPUT

Return ONLY a JSON object matching this shape:

{
  "power_balance_score": 3,
  "favours_party": "favours counterparty",
  "evidence_list": [
    {"section_reference": "§14.4", "explanation": "..."},
    {"section_reference": "§6.2", "explanation": "..."},
    {"section_reference": "§15.10", "explanation": "..."}
  ],
  "executive_summary": "...",
  "top_3_urgent_actions": [
    "...",
    "...",
    "..."
  ]
}

No commentary, no markdown, no explanation outside the JSON.
"""


# How many top-deviation scored clauses to include in the LLM context
# summary. Five is enough to force clause-type diversity in the
# evidence list without ballooning the prompt.
TOP_SCORED_CLAUSES_FOR_CONTEXT = 5

# How many characters of raw_text to show per top-scored clause in the
# context summary. Enough for the model to lift a short verbatim quote;
# short enough that five of these don't dominate the prompt.
RAW_TEXT_PREVIEW_CHARS = 300

_EXPECTED_EVIDENCE_COUNT = 3
_EXPECTED_ACTIONS_COUNT = 3

_console = Console(stderr=True)


# ---------------------------------------------------------------------------
# Internal Pydantic model (LLM wire-format)
# ---------------------------------------------------------------------------
#
# Mirrors PowerBalanceReport but intentionally OMITS the executive_summary
# 3-sentence validator. The list-length constraints are kept so that
# OpenAI structured output still enforces "exactly 3" at the schema level.


_INTERNAL_MODEL_CONFIG = ConfigDict(
    extra="forbid",
    str_strip_whitespace=True,
    use_enum_values=False,
    validate_assignment=True,
)


class _PowerReportLLM(BaseModel):
    """Loose version of :class:`PowerBalanceReport` used as the LLM wire-shape."""

    model_config = _INTERNAL_MODEL_CONFIG

    power_balance_score: int = Field(..., ge=1, le=10)
    favours_party: str = Field(..., min_length=1)
    evidence_list: list[EvidencePoint] = Field(
        ..., min_length=_EXPECTED_EVIDENCE_COUNT, max_length=_EXPECTED_EVIDENCE_COUNT
    )
    executive_summary: str = Field(..., min_length=1)
    top_3_urgent_actions: list[str] = Field(
        ..., min_length=_EXPECTED_ACTIONS_COUNT, max_length=_EXPECTED_ACTIONS_COUNT
    )


# ---------------------------------------------------------------------------
# Context assembly (what goes into the LLM user message)
# ---------------------------------------------------------------------------


_CONFIDENCE_SORT_RANK = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}


def _select_top_scored(
    scored: ScoredClauseList,
    limit: int = TOP_SCORED_CLAUSES_FOR_CONTEXT,
) -> list[ScoredClause]:
    """
    Pick the ``limit`` highest-deviation scored clauses.

    Sort key: (deviation_score DESC, confidence priority ASC). So a
    score=8 HIGH beats a score=8 LOW, which in turn beats a score=5
    deterministic fallback (all at score=5, most at LOW).
    """
    return sorted(
        scored.scored_clauses,
        key=lambda c: (
            -c.deviation_score,
            _CONFIDENCE_SORT_RANK.get(c.score_confidence.value, 3),
        ),
    )[:limit]


def _select_critical_and_high_missing(
    missing: MissingClauseList,
) -> list[MissingClause]:
    """Filter Agent 3 output to CRITICAL + HIGH entries only."""
    keep = {RiskLevel.CRITICAL, RiskLevel.HIGH}
    return [m for m in missing.missing_clauses if m.risk_level in keep]


def _format_scored_line(c: ScoredClause) -> str:
    """Render one top-scored clause as a multi-line bullet suitable for
    pasting into the context."""
    section_ref = c.section_reference or "(no section)"
    preview = c.raw_text.replace("\n", " ").strip()
    if len(preview) > RAW_TEXT_PREVIEW_CHARS:
        preview = preview[:RAW_TEXT_PREVIEW_CHARS].rstrip() + "\u2026"
    return (
        f"- {section_ref} {c.clause_type.value} "
        f"score={c.deviation_score}/10 confidence={c.score_confidence.value}\n"
        f"    reason: {c.deviation_reason}\n"
        f"    excerpt: {preview!r}"
    )


def _format_missing_line(m: MissingClause) -> str:
    """Render one missing-clause entry as a single bullet."""
    explanation = m.risk_explanation.replace("\n", " ").strip()
    if len(explanation) > 240:
        explanation = explanation[:240].rstrip() + "\u2026"
    return (
        f"- {m.missing_clause_type.value} ({m.risk_level.value}): "
        f"{explanation}"
    )


def _build_user_message(
    metadata: DocumentMetadata,
    top_scored: list[ScoredClause],
    critical_missing: list[MissingClause],
) -> str:
    """Assemble the user-message text for Agent 4's single LLM call."""
    party = metadata.party_perspective.strip() or "(not specified)"
    counterparty = metadata.counterparty or "(unknown)"
    lines = [
        f"party_perspective: {party}",
        f"counterparty: {counterparty}",
        f"contract_type: {metadata.contract_type.value}",
        f"document_type: {metadata.document_type.value}",
        "",
        "TOP SCORED CLAUSES (highest-deviation findings from Agent 2):",
    ]
    if top_scored:
        lines.extend(_format_scored_line(c) for c in top_scored)
    else:
        lines.append("- (none — no clauses were flagged as deviating)")
    lines.append("")
    lines.append("MISSING CRITICAL/HIGH CLAUSES (from Agent 3):")
    if critical_missing:
        lines.extend(_format_missing_line(m) for m in critical_missing)
    else:
        lines.append("- (none — every mandatory clause type is present)")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Post-processing (executive_summary truncation + list-count assertions)
# ---------------------------------------------------------------------------


def _truncate_summary_to_three_sentences(summary: str) -> str:
    """
    Enforce the :meth:`PowerBalanceReport._max_three_sentences` contract.

    Strips newlines (they are not forbidden here, but they break the
    rendered Panel), collapses whitespace, walks the string looking
    for sentence terminators, and keeps only the first three. If
    fewer than three terminators exist, returns the cleaned string
    unchanged (the validator allows a missing trailing period).
    """
    flattened = summary.replace("\r", " ").replace("\n", " ")
    cleaned = " ".join(flattened.split()).strip()
    if not cleaned:
        return cleaned

    # Walk the string, counting terminator-followed-by-space sentence
    # breaks. When we hit the third break, cut at the terminator.
    breaks_seen = 0
    for i in range(len(cleaned) - 1):
        if cleaned[i] in ".!?" and cleaned[i + 1] == " ":
            breaks_seen += 1
            if breaks_seen == _EXPECTED_ACTIONS_COUNT:  # i.e. 3
                # Keep up to and including the terminator itself.
                return cleaned[: i + 1].rstrip()
    return cleaned


def _verify_counts(report: _PowerReportLLM) -> None:
    """
    Explicit post-call sanity checks for list cardinality.

    Pydantic already enforces ``min_length=max_length=3`` on both
    fields, so this fires only on schema regressions; it exists to
    give the CLI a human-readable :class:`ValueError` in that case
    rather than an opaque :class:`pydantic.ValidationError` buried
    inside the litellm retry loop.
    """
    if len(report.evidence_list) != _EXPECTED_EVIDENCE_COUNT:
        raise ValueError(
            f"agent4: evidence_list must have exactly "
            f"{_EXPECTED_EVIDENCE_COUNT} entries, got {len(report.evidence_list)}."
        )
    if len(report.top_3_urgent_actions) != _EXPECTED_ACTIONS_COUNT:
        raise ValueError(
            f"agent4: top_3_urgent_actions must have exactly "
            f"{_EXPECTED_ACTIONS_COUNT} entries, got "
            f"{len(report.top_3_urgent_actions)}."
        )


def _promote_to_final(loose: _PowerReportLLM) -> PowerBalanceReport:
    """
    Convert the loose wire-format report into a validated
    :class:`PowerBalanceReport` after truncating the executive
    summary to three sentences.
    """
    safe_summary = _truncate_summary_to_three_sentences(loose.executive_summary)
    return PowerBalanceReport(
        power_balance_score=loose.power_balance_score,
        favours_party=loose.favours_party,
        evidence_list=list(loose.evidence_list),
        executive_summary=safe_summary,
        top_3_urgent_actions=list(loose.top_3_urgent_actions),
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def analyse_power(
    scored: ScoredClauseList,
    missing: MissingClauseList,
    metadata: DocumentMetadata,
    config: PipelineConfig,
    cached: PowerBalanceReport | None = None,
) -> PowerBalanceReport:
    """
    Run Agent 4 and return a :class:`PowerBalanceReport`.

    Pipeline:
      1. If ``cached`` is supplied, return it verbatim.
      2. Select the top-N highest-deviation scored clauses and the
         CRITICAL + HIGH missing clauses. Feed ONLY those to the LLM
         (not the full :class:`ScoredClauseList`).
      3. Single LLM call, response_model=:class:`_PowerReportLLM`.
      4. Verify list counts explicitly, truncate executive summary to
         three sentences, promote to :class:`PowerBalanceReport`.
    """
    if cached is not None:
        _console.print("[dim]agent4: loaded from cache[/dim]")
        return cached

    top_scored = _select_top_scored(scored)
    critical_missing = _select_critical_and_high_missing(missing)
    _console.print(
        f"[dim]agent4:[/dim] context = {len(top_scored)} top-deviation "
        f"scored clause{'s' if len(top_scored) != 1 else ''} + "
        f"{len(critical_missing)} CRITICAL/HIGH missing."
    )

    user_message = _build_user_message(
        metadata=metadata,
        top_scored=top_scored,
        critical_missing=critical_missing,
    )
    loose = call_llm(
        prompt=POWER_PROMPT,
        response_model=_PowerReportLLM,
        model=config.model,
        context=user_message,
        max_tokens=8_000,
        reasoning_effort="minimal",
    )

    _verify_counts(loose)
    return _promote_to_final(loose)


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
    """Best-effort contract_type detection mirroring scorer.py / absence.py."""
    head_words = text.split()[:500]
    head = " ".join(head_words).lower()
    for phrase, ctype in CONTRACT_TYPE_KEYWORDS.items():
        if phrase in head:
            return ctype
    return ContractType.OTHER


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


# ---------------------------------------------------------------------------
# Rendering helpers (ASCII meter, evidence table, action list, summary panel)
# ---------------------------------------------------------------------------


def _meter_colour(score: int) -> str:
    """Map power-balance score to a rich colour for the meter cells."""
    if score <= 3:
        return "red"
    if score <= 5:
        return "yellow"
    if score <= 7:
        return "cyan"
    return "green"


def _render_power_meter(score: int, favours_party: str) -> str:
    """
    Build an ASCII power meter as a rich markup string.

    Low scores render as red (heavily favours counterparty), 4-5 as
    yellow (near-balanced), 6-7 as cyan (tilts toward party), 8-10
    as green (heavily favours party_perspective).
    """
    filled = "=" * score
    empty = "-" * (10 - score)
    colour = _meter_colour(score)
    # Rich treats '[' as the start of a markup tag. Escape the outer
    # brackets with '\[' and ']' so only the inner bar cells are
    # coloured and the brackets render literally.
    return (
        f"\\[[{colour}]{filled}{empty}[/{colour}]] "
        f"[bold]{score}/10[/bold] \u2014 {favours_party}"
    )


def _render_evidence_table(evidence: list[EvidencePoint]) -> Table:
    table = Table(title="Evidence", show_lines=True)
    table.add_column("§ref", no_wrap=True, style="cyan")
    table.add_column("explanation")
    for ep in evidence:
        table.add_row(ep.section_reference, ep.explanation)
    return table


def _render_actions(actions: list[str]) -> str:
    """Format the top-3 urgent actions as a numbered markdown-ish list."""
    return "\n".join(f"  {i}. {action}" for i, action in enumerate(actions, 1))


def _render_report(report: PowerBalanceReport) -> None:
    """Print every section of a :class:`PowerBalanceReport` to stdout."""
    console = Console()

    console.print()
    console.print("[bold underline]Power Balance[/bold underline]")
    console.print(
        _render_power_meter(report.power_balance_score, report.favours_party)
    )

    console.print()
    console.print(_render_evidence_table(report.evidence_list))

    console.print()
    console.print("[bold underline]Top 3 Urgent Actions[/bold underline]")
    console.print(_render_actions(report.top_3_urgent_actions))

    console.print()
    console.print(
        Panel(
            report.executive_summary,
            title="Executive Summary",
            border_style="magenta",
            expand=True,
        )
    )


# ---------------------------------------------------------------------------
# CLI main
# ---------------------------------------------------------------------------


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m clauseguard.pipeline.power",
        description="Agent 4 smoke-test harness: synthesise a "
        "PowerBalanceReport from cached Agent 2 + Agent 3 output.",
    )
    p.add_argument("pdf_path", help="Path to the same PDF Agents 1-3 were run on.")
    p.add_argument(
        "--model",
        default="gpt4o-mini",
        help=f"One of: {', '.join(sorted(_MODEL_ALIASES))}. Default: gpt4o-mini.",
    )
    p.add_argument(
        "--party",
        default="",
        help="Name of the party whose perspective drives the synthesis.",
    )
    p.add_argument(
        "--contract-type",
        default="auto",
        help="Override contract_type. Default: auto (detect from text).",
    )
    p.add_argument(
        "--no-cache",
        action="store_true",
        help="Force a fresh Agent 4 run even if a cached agent4 result exists. "
        "Agent 2 / Agent 3 caches are still loaded.",
    )
    return p.parse_args(argv)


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
        f"doc_type={metadata.document_type.value} "
        f"party={metadata.party_perspective or '(not specified)'}"
    )

    if metadata.document_type is DocumentType.AMENDMENT:
        _console.print(
            "[yellow]\u26a0 amendment:[/yellow] this document is an "
            "AMENDMENT. Power-balance synthesis covers only the amendment "
            "text; the un-amended original is not in scope."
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

    scored = cache_mod.load(
        metadata.file_hash_md5, "agent2", ScoredClauseList
    )
    if scored is None:
        _console.print(
            "[red]agent4:[/red] no cached Agent 2 output for this PDF. "
            "Run [bold]python -m clauseguard.pipeline.scorer "
            f"{args.pdf_path}[/bold] first."
        )
        return 2
    missing = cache_mod.load(
        metadata.file_hash_md5, "agent3", MissingClauseList
    )
    if missing is None:
        _console.print(
            "[red]agent4:[/red] no cached Agent 3 output for this PDF. "
            "Run [bold]python -m clauseguard.pipeline.absence "
            f"{args.pdf_path}[/bold] first."
        )
        return 2
    _console.print(
        f"[dim]agent4:[/dim] loaded "
        f"{len(scored.scored_clauses)} scored clause"
        f"{'s' if len(scored.scored_clauses) != 1 else ''} and "
        f"{len(missing.missing_clauses)} missing clause"
        f"{'s' if len(missing.missing_clauses) != 1 else ''} from cache."
    )

    cached_report: PowerBalanceReport | None = None
    if not args.no_cache:
        cached_report = cache_mod.load(
            metadata.file_hash_md5, "agent4", PowerBalanceReport
        )

    report = analyse_power(
        scored=scored,
        missing=missing,
        metadata=metadata,
        config=config,
        cached=cached_report,
    )

    cache_mod.save(metadata.file_hash_md5, "agent4", report)
    _console.print(
        f"[dim]agent4: saved to "
        f".clauseguard_cache/{metadata.file_hash_md5}/agent4.json[/dim]"
    )

    _render_report(report)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
