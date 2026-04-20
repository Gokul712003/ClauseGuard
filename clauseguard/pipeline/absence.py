"""
ClauseGuard — Agent 3 (AbsenceDetector).

Responsibility: given Agent 1's ``ExtractedClauseList`` and the
document's ``contract_type``, decide which *mandatory* clause types
are missing and explain, per-party, what the exposure is.

Contract with the rest of the pipeline:
- Input: ``ExtractedClauseList`` (Agent 1), ``DocumentMetadata``
  (provides ``contract_type``, ``party_perspective``, ``counterparty``,
  ``document_type``), ``PipelineConfig`` (provides ``model``).
- Output: ``MissingClauseList`` (Pydantic-validated).
- Side effects: none — caching is the caller's responsibility.

Design notes:

- The set of mandatory clause types per contract category lives in
  :data:`clauseguard.knowledge.standards.CRITICAL_CLAUSES_BY_TYPE`.
  Agent 3 does a pure set subtraction against the extractor output,
  then hands the *residual* (still-missing) set to the LLM for
  narrative risk framing.
- If the residual set is empty, Agent 3 returns
  ``MissingClauseList(missing_clauses=[])`` *without* calling the LLM.
  This is a deliberate production-thinking choice: well-drafted
  contracts should cost zero tokens here.
- The LLM is called exactly once per run, with every missing type
  in a single batched prompt — never once per type.
- Post-processing forces :class:`MissingClause.recommended_language`
  through a single-sentence normaliser before Pydantic validation,
  so an LLM that accidentally emits two sentences does not blow up
  the whole agent run. The canonical single-sentence rule is owned
  by :meth:`MissingClause._single_sentence`; this module only
  performs mechanical truncation to land inside that contract.

The prompt lives at module scope as :data:`ABSENCE_PROMPT`.
"""

from __future__ import annotations

import argparse
import sys

from pydantic import BaseModel, ConfigDict, Field
from rich.console import Console
from rich.table import Table

from clauseguard.knowledge.standards import (
    CONTRACT_TYPE_KEYWORDS,
    CRITICAL_CLAUSES_BY_TYPE,
)
from clauseguard.models.schemas import (
    ClauseType,
    ContractType,
    DocumentMetadata,
    DocumentType,
    ExtractedClauseList,
    MissingClause,
    MissingClauseList,
    ModelChoice,
    PipelineConfig,
    PipelineMode,
    RiskLevel,
)
from clauseguard.utils.env import load_env
from clauseguard.utils.llm_client import call_llm
from clauseguard.utils.pdf_parser import parse_pdf


# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------


ABSENCE_PROMPT = """You are ClauseGuard's absence-detection agent (Agent 3). The user has already identified which mandatory clause types are ABSENT from a contract. Your only job is to turn that list into per-party risk narrative and a concrete clause suggestion for each missing type.

INPUT SHAPE

The user message contains:
- party_perspective: the party whose perspective drives risk framing. Risk is scored FOR THIS PARTY.
- counterparty: the other named party, or "(unknown)".
- contract_type: the overall contract category (e.g. SPONSORSHIP, MANUFACTURING).
- document_type: STANDALONE / AMENDMENT / REDACTED.
- present_types: a comma-separated list of clause types the contract DOES contain (for context; do not argue these are missing).
- missing_types: a comma-separated list of clause types the contract is MISSING. This is an authoritative list from deterministic set subtraction. You MUST produce one entry per missing type, in the same order.

TASK

For every type in missing_types, emit exactly ONE MissingClause entry:

- missing_clause_type:
  Echo the type string EXACTLY (e.g. "TERMINATION"). Do not substitute a related type.

- risk_level: one of CRITICAL / HIGH / MEDIUM / LOW, per the scale below:
    CRITICAL = absence creates unrecoverable legal exposure for party_perspective. No contractual recourse, uncapped damages, personal liability, or inability to exit.
    HIGH     = significant exposure. Recoverable but costly to renegotiate or litigate.
    MEDIUM   = meaningful gap. Could be worked around commercially but weakens the party's position.
    LOW      = housekeeping. Useful to add but not a dealbreaker.

- risk_explanation: 1-3 sentences. You MUST:
  * Name party_perspective BY NAME (never "Party A", "the party", "the customer" if a real name was given).
  * Reference counterparty by name when it clarifies the exposure.
  * Explain the SPECIFIC real-world exposure this absence creates for party_perspective within this contract_type (not generic legal theory).
  * If document_type == AMENDMENT, add one short sentence acknowledging that the absence may reflect reliance on the un-amended original contract, but you STILL score risk as if the original is unavailable (this analysis does not see it).

- recommended_language: EXACTLY ONE sentence.
  * At most 400 characters.
  * No newlines. No semicolons chaining into a second clause-that-reads-as-a-sentence.
  * Name the parties explicitly. Draft a concrete substantive provision that could be pasted into the contract to close the gap. Do NOT write meta-language like "The parties agree to negotiate a termination clause" — write the actual clause wording.

HARD RULES

1. Emit one and only one entry per item in missing_types. Do not invent types. Do not skip. Do not merge.
2. Never emit an entry for a type in present_types.
3. If party_perspective is blank or "(not specified)", frame risk against a neutral, balanced commercial counterparty baseline and still write a concrete clause — just omit the named party.
4. Be specific to this contract and contract_type. A MANUFACTURING force-majeure absence is not the same risk as a SERVICE one — phrase accordingly.

OUTPUT

Return ONLY a JSON object matching this shape:

{
  "missing_clauses": [
    {
      "missing_clause_type": "TERMINATION",
      "risk_level": "HIGH",
      "risk_explanation": "...",
      "recommended_language": "..."
    },
    ...
  ]
}

No commentary, no markdown, no explanation outside the JSON.
"""


# Recommended-language hard limit, mirrored from MissingClause's Field.
# Kept as a module constant so the truncator stays in sync if schemas.py
# ever relaxes or tightens it.
_RECOMMENDED_LANGUAGE_MAX_LEN = 400

_console = Console(stderr=True)


# ---------------------------------------------------------------------------
# Internal Pydantic models (LLM wire-format)
# ---------------------------------------------------------------------------
#
# These mirror MissingClause / MissingClauseList but intentionally OMIT
# the single-sentence and newline validators. That lets us accept a
# slightly-malformed LLM response and fix it up in post-processing,
# rather than burning retries because the model emitted two sentences.


_INTERNAL_MODEL_CONFIG = ConfigDict(
    extra="forbid",
    str_strip_whitespace=True,
    use_enum_values=False,
    validate_assignment=True,
)


class _MissingEntry(BaseModel):
    """Loose version of ``MissingClause`` used as the LLM wire-shape."""

    model_config = _INTERNAL_MODEL_CONFIG

    missing_clause_type: ClauseType
    risk_level: RiskLevel
    risk_explanation: str = Field(..., min_length=1)
    recommended_language: str = Field(..., min_length=1)


class _MissingResponse(BaseModel):
    """Batched response returned by Agent 3's single LLM call."""

    model_config = _INTERNAL_MODEL_CONFIG

    missing_clauses: list[_MissingEntry] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Deterministic set subtraction
# ---------------------------------------------------------------------------


def _compute_missing_types(
    clauses: ExtractedClauseList,
    contract_type: ContractType,
) -> list[ClauseType]:
    """
    Pure set-subtraction: which clause types in
    :data:`CRITICAL_CLAUSES_BY_TYPE[contract_type]` are NOT present in
    ``clauses.clauses``?

    Returns the missing types in the original CRITICAL_CLAUSES_BY_TYPE
    order (which is curated by importance — most-important-first), so
    the LLM emits entries in a predictable, humans-can-scan-it order.
    """
    required = CRITICAL_CLAUSES_BY_TYPE.get(contract_type, [])
    present_types = {c.clause_type for c in clauses.clauses}
    return [t for t in required if t not in present_types]


# ---------------------------------------------------------------------------
# LLM batch call
# ---------------------------------------------------------------------------


def _build_batch_user_message(
    metadata: DocumentMetadata,
    present_types: list[ClauseType],
    missing_types: list[ClauseType],
) -> str:
    """Assemble the user-message text for the single absence-detection call."""
    party = metadata.party_perspective.strip() or "(not specified)"
    counterparty = metadata.counterparty or "(unknown)"
    present_str = (
        ", ".join(sorted(t.value for t in present_types)) or "(none)"
    )
    missing_str = ", ".join(t.value for t in missing_types)
    return (
        f"party_perspective: {party}\n"
        f"counterparty: {counterparty}\n"
        f"contract_type: {metadata.contract_type.value}\n"
        f"document_type: {metadata.document_type.value}\n"
        f"present_types: {present_str}\n"
        f"missing_types: {missing_str}\n"
    )


def _call_llm_for_missing(
    missing_types: list[ClauseType],
    metadata: DocumentMetadata,
    clauses: ExtractedClauseList,
    config: PipelineConfig,
) -> list[_MissingEntry]:
    """
    Call the LLM ONCE with every missing type in one batched prompt.

    Returns the raw list of ``_MissingEntry`` objects re-ordered to
    match ``missing_types`` input order (and de-duplicated).

    Raises if the LLM omits a type, duplicates a type, or adds a type
    we did not ask for — any of these would silently corrupt Agent 3's
    invariant of "one entry per missing type".
    """
    present_types = [c.clause_type for c in clauses.clauses]
    user_message = _build_batch_user_message(
        metadata=metadata,
        present_types=present_types,
        missing_types=missing_types,
    )
    response = call_llm(
        prompt=ABSENCE_PROMPT,
        response_model=_MissingResponse,
        model=config.model,
        context=user_message,
        max_tokens=8_000,
        reasoning_effort="minimal",
    )

    requested = list(missing_types)
    requested_set = set(requested)
    by_type: dict[ClauseType, _MissingEntry] = {}
    for entry in response.missing_clauses:
        if entry.missing_clause_type not in requested_set:
            raise RuntimeError(
                f"agent3: LLM returned entry for "
                f"{entry.missing_clause_type.value!r} which was not in the "
                f"requested missing list."
            )
        if entry.missing_clause_type in by_type:
            raise RuntimeError(
                f"agent3: LLM returned duplicate entry for "
                f"{entry.missing_clause_type.value!r}."
            )
        by_type[entry.missing_clause_type] = entry
    missing_from_response = [t for t in requested if t not in by_type]
    if missing_from_response:
        raise RuntimeError(
            "agent3: LLM response is missing entries for: "
            + ", ".join(t.value for t in missing_from_response)
        )
    return [by_type[t] for t in requested]


# ---------------------------------------------------------------------------
# Post-processing (single-sentence normaliser + Pydantic promotion)
# ---------------------------------------------------------------------------


def _truncate_to_first_sentence(text: str) -> str:
    """
    Normalise ``text`` so it satisfies :meth:`MissingClause._single_sentence`
    and the ``max_length=400`` contract.

    Steps:
      1. Strip newlines / collapse whitespace so the no-newlines rule holds.
      2. Cut at the earliest ". ", "! ", or "? " (interior sentence break)
         and keep the terminating character.
      3. If the result still exceeds :data:`_RECOMMENDED_LANGUAGE_MAX_LEN`
         characters, cut at the last whitespace before the limit and
         append a period so it still reads as a sentence.
    """
    flattened = text.replace("\r", " ").replace("\n", " ")
    collapsed = " ".join(flattened.split()).strip()
    if not collapsed:
        return collapsed

    # Find the EARLIEST interior sentence break (". ", "! ", "? ").
    # We search in the full string; if the terminator appears only at
    # the very end (no trailing text), there's nothing to cut.
    earliest = -1
    for term in (". ", "! ", "? "):
        idx = collapsed.find(term)
        if idx != -1 and (earliest == -1 or idx < earliest):
            earliest = idx
    if earliest != -1:
        collapsed = collapsed[: earliest + 1].rstrip()

    # Hard length cap: the schema allows 400, but long sentences break
    # the single-line UX of the CLI table and are usually a sign the
    # LLM fused two suggestions with a comma.
    if len(collapsed) > _RECOMMENDED_LANGUAGE_MAX_LEN:
        cut = collapsed.rfind(" ", 0, _RECOMMENDED_LANGUAGE_MAX_LEN - 1)
        if cut == -1:
            cut = _RECOMMENDED_LANGUAGE_MAX_LEN - 1
        collapsed = collapsed[:cut].rstrip()
        if collapsed and collapsed[-1] not in ".!?":
            collapsed = collapsed + "."

    return collapsed


def _promote_entries(entries: list[_MissingEntry]) -> MissingClauseList:
    """
    Turn a list of loose ``_MissingEntry`` objects into a validated
    :class:`MissingClauseList` by:

    - Running ``recommended_language`` through the truncator.
    - Letting :class:`MissingClause`'s own validator double-check the
      result. If it still fails (e.g. because the truncator produced
      an empty string from pathological input), we re-raise with a
      clear error — Agent 3 should not hide data corruption.
    """
    promoted: list[MissingClause] = []
    for e in entries:
        safe_language = _truncate_to_first_sentence(e.recommended_language)
        promoted.append(
            MissingClause(
                missing_clause_type=e.missing_clause_type,
                risk_level=e.risk_level,
                risk_explanation=e.risk_explanation,
                recommended_language=safe_language,
            )
        )
    return MissingClauseList(missing_clauses=promoted)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def detect_missing(
    clauses: ExtractedClauseList,
    metadata: DocumentMetadata,
    config: PipelineConfig,
    cached: MissingClauseList | None = None,
) -> MissingClauseList:
    """
    Run Agent 3 and return a :class:`MissingClauseList`.

    Pipeline:
      1. If ``cached`` is supplied, return it verbatim.
      2. Load ``CRITICAL_CLAUSES_BY_TYPE[metadata.contract_type]`` and
         subtract the clause types already present in ``clauses``.
      3. If the residual set is empty, return an empty
         ``MissingClauseList`` **without calling the LLM**.
      4. Otherwise, call the LLM ONCE with every missing type in one
         batched prompt, and promote the response into a validated
         ``MissingClauseList`` via the single-sentence normaliser.
    """
    if cached is not None:
        _console.print("[dim]agent3: loaded from cache[/dim]")
        return cached

    missing_types = _compute_missing_types(clauses, metadata.contract_type)
    if not missing_types:
        _console.print(
            "[green]agent3:[/green] every mandatory clause type for "
            f"contract_type=[bold]{metadata.contract_type.value}[/bold] "
            "is already present in the extracted clauses. "
            "[dim](no LLM call required)[/dim]"
        )
        return MissingClauseList(missing_clauses=[])

    _console.print(
        f"[dim]agent3:[/dim] "
        f"{len(missing_types)} mandatory clause type"
        f"{'s' if len(missing_types) != 1 else ''} absent: "
        + ", ".join(t.value for t in missing_types)
    )
    entries = _call_llm_for_missing(missing_types, metadata, clauses, config)
    return _promote_entries(entries)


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
    """Best-effort contract_type detection mirroring scorer.py."""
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


def _risk_colour(level: RiskLevel) -> str:
    if level is RiskLevel.CRITICAL:
        return "red"
    if level is RiskLevel.HIGH:
        return "yellow"
    if level is RiskLevel.MEDIUM:
        return "cyan"
    return "dim"


def _render_table(result: MissingClauseList) -> None:
    """Pretty-print the missing clauses as a rich Table on stdout."""
    console = Console()
    if not result.missing_clauses:
        console.print(
            "\n[green]\u2714 Agent 3: no mandatory clauses missing.[/green] "
            "[dim](deterministic result, no LLM call was made)[/dim]"
        )
        return

    table = Table(title="Agent 3 — Missing Clauses", show_lines=True)
    table.add_column("missing_clause_type", no_wrap=True)
    table.add_column("risk", justify="center")
    table.add_column("risk_explanation (first 80 chars)")
    table.add_column("recommended_language")

    for m in result.missing_clauses:
        rcol = _risk_colour(m.risk_level)
        reason = m.risk_explanation.replace("\n", " ")
        preview = reason[:80]
        if len(reason) > 80:
            preview = preview.rstrip() + "\u2026"
        table.add_row(
            m.missing_clause_type.value,
            f"[{rcol}]{m.risk_level.value}[/{rcol}]",
            preview,
            m.recommended_language,
        )

    console.print(table)
    console.print(
        f"\n[bold]{len(result.missing_clauses)}[/bold] missing clause"
        f"{'s' if len(result.missing_clauses) != 1 else ''}."
    )

    # Risk-band summary at the bottom.
    bands = {"CRITICAL": 0, "HIGH": 0, "MEDIUM": 0, "LOW": 0}
    for m in result.missing_clauses:
        bands[m.risk_level.value] += 1
    summary = ", ".join(f"{k}={v}" for k, v in bands.items())
    console.print(f"[dim]risk breakdown:[/dim] {summary}")


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m clauseguard.pipeline.absence",
        description="Agent 3 smoke-test harness: detect missing mandatory "
        "clauses against CRITICAL_CLAUSES_BY_TYPE using Agent 1's cache.",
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
        help="Name of the party whose perspective drives risk framing.",
    )
    p.add_argument(
        "--contract-type",
        default="auto",
        help="Override contract_type (sponsorship, manufacturing, license, "
        "franchise, employment, nda, service, other). Default: auto.",
    )
    p.add_argument(
        "--no-cache",
        action="store_true",
        help="Force a fresh Agent 3 run even if a cached agent3 result exists. "
        "Agent 1 is still loaded from cache.",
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
        f"redactions={metadata.redaction_count} "
        f"party={metadata.party_perspective or '(not specified)'}"
    )

    # Surface the amendment warning early so it sits alongside the
    # missing-clause table in the same run. (The final CLI bundles this
    # into ClauseGuardReport.amendment_warning; here we just print it.)
    if metadata.document_type is DocumentType.AMENDMENT:
        _console.print(
            "[yellow]\u26a0 amendment:[/yellow] this document is an "
            "AMENDMENT. Analysis is incomplete without the un-amended "
            "original contract; Agent 3 treats any absence as if the "
            "original is unavailable."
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

    agent1 = cache_mod.load(
        metadata.file_hash_md5, "agent1", ExtractedClauseList
    )
    if agent1 is None:
        _console.print(
            "[red]agent3:[/red] no cached Agent 1 output for this PDF. "
            "Run [bold]python -m clauseguard.pipeline.extractor "
            f"{args.pdf_path}[/bold] first."
        )
        return 2
    _console.print(
        f"[dim]agent3: loaded Agent 1 cache ("
        f"{len(agent1.clauses)} clauses)[/dim]"
    )

    cached_missing: MissingClauseList | None = None
    if not args.no_cache:
        cached_missing = cache_mod.load(
            metadata.file_hash_md5, "agent3", MissingClauseList
        )

    result = detect_missing(agent1, metadata, config, cached=cached_missing)

    cache_mod.save(metadata.file_hash_md5, "agent3", result)
    _console.print(
        f"[dim]agent3: saved to "
        f".clauseguard_cache/{metadata.file_hash_md5}/agent3.json[/dim]"
    )

    _render_table(result)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
