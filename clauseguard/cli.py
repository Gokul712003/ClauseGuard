"""
ClauseGuard — single-entry CLI.

Invocation::

    python -m clauseguard review <pdf_path> \\
        --model gpt4o-mini \\
        --party "Newegg" \\
        --contract-type sponsorship \\
        --mode full \\
        --export markdown

Responsibilities (and nothing else):

- Parse argv into a resolved :class:`PipelineConfig` and
  :class:`DocumentMetadata`.
- Drive the four agents sequentially with cache-aware execution.
  Each agent writes its stage to
  ``.clauseguard_cache/<md5>/agent{n}.json`` immediately after
  completing so a crash mid-pipeline does not lose earlier work.
- Assemble the final :class:`ClauseGuardReport` (with
  ``amendment_warning`` populated when the input is an AMENDMENT,
  and ``cache_hits`` listing which stages were served from cache).
- Hand the report off to the terminal renderer and, optionally, an
  export backend (markdown / json).

This module intentionally contains **no** agent logic, **no** prompt
text, and **no** rendering code. Its job is plumbing.

Renderer / exporter imports are guarded by ``try: ... except
ImportError`` so cli.py is usable before Steps 2 / 3 land and will
automatically pick up the real implementations as soon as those
modules exist.
"""

from __future__ import annotations

import argparse
import sys
from typing import Optional

from rich.console import Console
from rich.prompt import Prompt

from clauseguard.knowledge.standards import CONTRACT_TYPE_KEYWORDS
from clauseguard.models.schemas import (
    ClauseGuardReport,
    ContractType,
    DocumentMetadata,
    DocumentType,
    ExportFormat,
    ExtractedClauseList,
    MissingClauseList,
    ModelChoice,
    PipelineConfig,
    PipelineMode,
    PowerBalanceReport,
    ScoredClauseList,
)
from clauseguard.pipeline.absence import detect_missing
from clauseguard.pipeline.extractor import extract_clauses
from clauseguard.pipeline.power import analyse_power
from clauseguard.pipeline.scorer import score_clauses
from clauseguard.utils import cache as cache_mod
from clauseguard.utils.env import load_env
from clauseguard.utils.pdf_parser import parse_pdf


# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------


# Canonical amendment notice inserted into ``ClauseGuardReport.amendment_warning``
# whenever ``metadata.document_type is DocumentType.AMENDMENT``. Kept as a
# module constant so the wording stays consistent between terminal, markdown,
# and json outputs.
AMENDMENT_WARNING_TEXT = (
    "This document is classified as an AMENDMENT. The analysis covers only "
    "the clauses added or modified by this amendment; the un-amended "
    "original contract has not been supplied. Findings, missing-clause "
    "detection, and power-balance scoring are incomplete without the "
    "original in view."
)


_MODEL_ALIASES: dict[str, ModelChoice] = {
    "gpt5-mini": ModelChoice.GPT5_MINI,
    "kimi-k2.5": ModelChoice.KIMI_K2_5,
    "moonshot-32k": ModelChoice.MOONSHOT_32K,
    "moonshot-128k": ModelChoice.MOONSHOT_128K,
    "gemini": ModelChoice.GEMINI,
    "gpt4o-mini": ModelChoice.GPT4O_MINI,
    "ollama:llama3": ModelChoice.OLLAMA_LLAMA3,
}


_console = Console()
_stderr = Console(stderr=True)


# ---------------------------------------------------------------------------
# Renderer / exporter import guards (Steps 2 & 3 land later)
# ---------------------------------------------------------------------------


try:
    from clauseguard.renderer import render_report as _render_report
except ImportError:  # pragma: no cover — renderer always ships with cli
    def _render_report(
        report: ClauseGuardReport,
        export_path: Optional[str] = None,
    ) -> None:
        _console.print(
            "[dim](renderer not available — fallback stub. "
            f"Power score = {report.power_balance.power_balance_score}/10, "
            f"favours = {report.power_balance.favours_party!r}, "
            f"{len(report.scored_clauses)} scored clauses, "
            f"{len(report.missing_clauses)} missing clauses.)[/dim]"
        )
        if export_path:
            _console.print(f"[dim]Export saved to:[/dim] [bold]{export_path}[/bold]")


def _export_markdown_stub(report: ClauseGuardReport, pdf_path: str) -> Optional[str]:  # pragma: no cover
    _console.print(
        "[dim](markdown exporter not yet implemented — Step 3 stub; "
        "nothing was written)[/dim]"
    )
    return None


def _export_json_stub(report: ClauseGuardReport, pdf_path: str) -> Optional[str]:  # pragma: no cover
    _console.print(
        "[dim](json exporter not yet implemented — Step 3 stub; "
        "nothing was written)[/dim]"
    )
    return None


try:
    from clauseguard.exports.markdown import export_markdown as _export_markdown
except ImportError:  # pragma: no cover — Step 3 fills this in
    _export_markdown = _export_markdown_stub

try:
    from clauseguard.exports.json_export import export_json as _export_json
except ImportError:  # pragma: no cover — Step 3 fills this in
    _export_json = _export_json_stub


# ---------------------------------------------------------------------------
# Flag resolution helpers
# ---------------------------------------------------------------------------


def _resolve_model(alias: str) -> ModelChoice:
    try:
        return _MODEL_ALIASES[alias]
    except KeyError as exc:
        raise SystemExit(
            f"unknown --model {alias!r}. "
            f"Supported: {', '.join(sorted(_MODEL_ALIASES))}"
        ) from exc


def _auto_detect_contract_type(text: str) -> ContractType:
    """Best-effort contract_type detection using CONTRACT_TYPE_KEYWORDS
    against the first ~500 words. Falls back to ``ContractType.OTHER``."""
    head_words = text.split()[:500]
    head = " ".join(head_words).lower()
    for phrase, ctype in CONTRACT_TYPE_KEYWORDS.items():
        if phrase in head:
            return ctype
    return ContractType.OTHER


def _resolve_contract_type(flag: Optional[str], text: str) -> ContractType:
    """Resolve ``--contract-type`` per spec: explicit flag → auto-detect → OTHER.

    A missing flag or the literal "auto" triggers keyword-based detection.
    """
    if flag is None or flag == "auto":
        return _auto_detect_contract_type(text)
    try:
        return ContractType(flag.upper())
    except ValueError as exc:
        valid = ", ".join(ct.value.lower() for ct in ContractType)
        raise SystemExit(
            f"unknown --contract-type {flag!r}. Supported: auto, {valid}."
        ) from exc


def _resolve_mode(flag: str) -> PipelineMode:
    try:
        return PipelineMode(flag)
    except ValueError as exc:
        raise SystemExit(
            f"unknown --mode {flag!r}. Supported: "
            f"{', '.join(m.value for m in PipelineMode)}"
        ) from exc


def _resolve_export(flag: Optional[str]) -> Optional[ExportFormat]:
    if flag is None:
        return None
    try:
        return ExportFormat(flag)
    except ValueError as exc:
        raise SystemExit(
            f"unknown --export {flag!r}. Supported: "
            f"{', '.join(e.value for e in ExportFormat)}"
        ) from exc


def _resolve_party(flag: str) -> str:
    """Resolve ``--party`` per spec: explicit flag, else interactive prompt.

    The returned string is normalised (whitespace-stripped). An empty
    prompt response is treated as "not specified" and returns "" — every
    agent is already wired to handle an unset perspective.
    """
    if flag:
        return flag.strip()
    _stderr.print(
        "[yellow]No --party provided.[/yellow] "
        "Agents score deviation FROM this party's perspective. "
        "Leave blank to score from a neutral commercial baseline."
    )
    answer = Prompt.ask("Party to analyse from", default="")
    return (answer or "").strip()


# ---------------------------------------------------------------------------
# Stage runners — thin wrappers that track cache hits and print progress
# ---------------------------------------------------------------------------


def _print_stage_start(label: str) -> None:
    _console.print(f"[bold cyan]\u25b6[/bold cyan] {label}...")


def _print_stage_done(label: str, detail: str = "") -> None:
    tail = f" [dim]({detail})[/dim]" if detail else ""
    _console.print(f"[green]\u2714[/green] {label}{tail}")


def _run_agent1(
    text: str,
    metadata: DocumentMetadata,
    config: PipelineConfig,
    cache_hits: list[str],
) -> ExtractedClauseList:
    """Drive Agent 1 (ClauseExtractor) with cache awareness."""
    _print_stage_start("Extracting clauses (Agent 1)")
    cached = None
    if not config.no_cache:
        cached = cache_mod.load(
            metadata.file_hash_md5, "agent1", ExtractedClauseList
        )
        if cached is not None:
            cache_hits.append("agent1")
    clauses, warnings = extract_clauses(text, metadata, config, cached=cached)
    if warnings:
        for w in warnings:
            _stderr.print(f"[yellow]{w}[/yellow]")
    cache_mod.save(metadata.file_hash_md5, "agent1", clauses)
    _print_stage_done(
        "Extracting clauses (Agent 1)",
        f"{len(clauses.clauses)} clauses"
        + (" — from cache" if "agent1" in cache_hits else ""),
    )
    return clauses


def _run_agent2(
    clauses: ExtractedClauseList,
    metadata: DocumentMetadata,
    config: PipelineConfig,
    cache_hits: list[str],
) -> ScoredClauseList:
    """Drive Agent 2 (DeviationScorer)."""
    _print_stage_start("Scoring deviations (Agent 2)")
    cached = None
    if not config.no_cache:
        cached = cache_mod.load(
            metadata.file_hash_md5, "agent2", ScoredClauseList
        )
        if cached is not None:
            cache_hits.append("agent2")
    scored = score_clauses(clauses, metadata, config, cached=cached)
    cache_mod.save(metadata.file_hash_md5, "agent2", scored)
    _print_stage_done(
        "Scoring deviations (Agent 2)",
        f"{len(scored.scored_clauses)} clauses scored"
        + (" — from cache" if "agent2" in cache_hits else ""),
    )
    return scored


def _run_agent3(
    clauses: ExtractedClauseList,
    metadata: DocumentMetadata,
    config: PipelineConfig,
    cache_hits: list[str],
) -> MissingClauseList:
    """Drive Agent 3 (AbsenceDetector)."""
    _print_stage_start("Detecting missing clauses (Agent 3)")
    cached = None
    if not config.no_cache:
        cached = cache_mod.load(
            metadata.file_hash_md5, "agent3", MissingClauseList
        )
        if cached is not None:
            cache_hits.append("agent3")
    missing = detect_missing(clauses, metadata, config, cached=cached)
    cache_mod.save(metadata.file_hash_md5, "agent3", missing)
    _print_stage_done(
        "Detecting missing clauses (Agent 3)",
        f"{len(missing.missing_clauses)} missing"
        + (" — from cache" if "agent3" in cache_hits else ""),
    )
    return missing


def _run_agent4(
    scored: ScoredClauseList,
    missing: MissingClauseList,
    metadata: DocumentMetadata,
    config: PipelineConfig,
    cache_hits: list[str],
) -> PowerBalanceReport:
    """Drive Agent 4 (PowerBalanceAnalyser)."""
    _print_stage_start("Analysing power balance (Agent 4)")
    cached = None
    if not config.no_cache:
        cached = cache_mod.load(
            metadata.file_hash_md5, "agent4", PowerBalanceReport
        )
        if cached is not None:
            cache_hits.append("agent4")
    power = analyse_power(
        scored=scored,
        missing=missing,
        metadata=metadata,
        config=config,
        cached=cached,
    )
    cache_mod.save(metadata.file_hash_md5, "agent4", power)
    _print_stage_done(
        "Analysing power balance (Agent 4)",
        f"score {power.power_balance_score}/10"
        + (" — from cache" if "agent4" in cache_hits else ""),
    )
    return power


# ---------------------------------------------------------------------------
# Final report assembly
# ---------------------------------------------------------------------------


def _assemble_report(
    metadata: DocumentMetadata,
    config: PipelineConfig,
    scored: ScoredClauseList,
    missing: MissingClauseList,
    power: PowerBalanceReport,
    cache_hits: list[str],
) -> ClauseGuardReport:
    """Build the final :class:`ClauseGuardReport`.

    Populates ``amendment_warning`` whenever
    ``metadata.document_type is DocumentType.AMENDMENT`` and records the
    full ``cache_hits`` list for reproducibility / auditing.
    """
    amendment_warning = None
    if metadata.document_type is DocumentType.AMENDMENT:
        amendment_warning = AMENDMENT_WARNING_TEXT

    return ClauseGuardReport(
        metadata=metadata,
        config=config,
        scored_clauses=list(scored.scored_clauses),
        missing_clauses=list(missing.missing_clauses),
        power_balance=power,
        cache_hits=list(cache_hits),
        amendment_warning=amendment_warning,
    )


# ---------------------------------------------------------------------------
# Top-level run function — what the subcommand dispatches to
# ---------------------------------------------------------------------------


def run_review(args: argparse.Namespace) -> int:
    """Execute the ``review`` subcommand end-to-end."""
    load_env(verbose=True)
    model = _resolve_model(args.model)
    mode = _resolve_mode(args.mode)
    export_format = _resolve_export(args.export)

    # Step 1: parse the PDF.
    _print_stage_start("Parsing PDF")
    metadata, text = parse_pdf(args.pdf_path)
    contract_type = _resolve_contract_type(args.contract_type, text)
    party = _resolve_party(args.party or "")
    metadata = metadata.model_copy(
        update={
            "party_perspective": party,
            "contract_type": contract_type,
        }
    )
    _print_stage_done(
        "Parsing PDF",
        f"{metadata.page_count} pages, {metadata.word_count} words, "
        f"contract_type={metadata.contract_type.value}, "
        f"doc_type={metadata.document_type.value}, "
        f"redactions={metadata.redaction_count}",
    )

    # Surface the amendment notice as early as possible so the operator
    # sees it even if the run is aborted before the report is rendered.
    if metadata.document_type is DocumentType.AMENDMENT:
        _console.print(
            "[yellow]\u26a0 amendment:[/yellow] this document is an "
            "AMENDMENT. The analysis covers only the amendment text; the "
            "un-amended original is not in scope."
        )

    config = PipelineConfig(
        model=model,
        mode=mode,
        party=party or None,
        contract_type=contract_type,
        export=export_format,
        no_cache=args.no_cache,
    )

    cache_hits: list[str] = []

    # Steps 2-5: the four agents, in order. Each one persists its own
    # cache file before returning, so a crash in a later stage never
    # loses earlier progress.
    clauses = _run_agent1(text, metadata, config, cache_hits)
    scored = _run_agent2(clauses, metadata, config, cache_hits)
    missing = _run_agent3(clauses, metadata, config, cache_hits)
    power = _run_agent4(scored, missing, metadata, config, cache_hits)

    # Step 6: assemble + render + (optionally) export.
    _print_stage_start("Generating report")
    report = _assemble_report(
        metadata=metadata,
        config=config,
        scored=scored,
        missing=missing,
        power=power,
        cache_hits=cache_hits,
    )
    _print_stage_done(
        "Generating report",
        f"cache_hits: {', '.join(cache_hits) or 'none'}",
    )

    # Export BEFORE render so the footer can announce the saved path.
    # If the exporter hasn't been wired yet (Step 3 stub) or --export
    # wasn't supplied, ``export_path`` stays ``None`` and the footer
    # simply omits the line.
    export_path: Optional[str] = None
    if export_format is ExportFormat.MARKDOWN:
        export_path = _export_markdown(report, args.pdf_path)
    elif export_format is ExportFormat.JSON:
        export_path = _export_json(report, args.pdf_path)

    _render_report(report, export_path=export_path)

    return 0


# ---------------------------------------------------------------------------
# argparse wiring
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="clauseguard",
        description="ClauseGuard: multi-layer contract risk analysis.",
    )
    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
        metavar="<command>",
    )

    review = subparsers.add_parser(
        "review",
        help="Run the full 4-agent pipeline on a contract PDF.",
        description="Parse a contract PDF, run Agents 1-4 end-to-end, "
        "render a terminal report, and optionally export markdown / json.",
    )
    review.add_argument(
        "pdf_path",
        help="Path to the contract PDF to analyse.",
    )
    review.add_argument(
        "--model",
        default="gpt4o-mini",
        help=f"LLM backend. One of: {', '.join(sorted(_MODEL_ALIASES))}. "
        "Default: gpt4o-mini.",
    )
    review.add_argument(
        "--party",
        default="",
        help="Party whose perspective drives scoring. If omitted, the CLI "
        "will prompt interactively.",
    )
    review.add_argument(
        "--contract-type",
        default=None,
        help="Contract category override (sponsorship, manufacturing, "
        "license, franchise, employment, nda, service, other). Default: "
        "auto-detect via keywords.",
    )
    review.add_argument(
        "--mode",
        default=PipelineMode.FULL.value,
        choices=[m.value for m in PipelineMode],
        help="full = all findings; quick = HIGH/CRITICAL filter applied "
        "by the renderer. Default: full.",
    )
    review.add_argument(
        "--export",
        default=None,
        choices=[e.value for e in ExportFormat],
        help="Optionally write a markdown or json report to ./outputs/.",
    )
    review.add_argument(
        "--no-cache",
        action="store_true",
        help="Ignore every cached agent stage and force a fresh end-to-end "
        "run. Stage caches are still written on success.",
    )
    review.set_defaults(func=run_review)

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
