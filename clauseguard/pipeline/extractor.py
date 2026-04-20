"""
ClauseGuard — Agent 1 (ClauseExtractor).

Responsibility: turn cleaned contract text into a structured
``ExtractedClauseList``. Nothing else. No scoring, no missing-clause
detection, no power-balance synthesis.

Contract with the rest of the pipeline:
- Input: cleaned text from ``utils.pdf_parser.parse_pdf``, the resolved
  ``DocumentMetadata``, and the ``PipelineConfig`` in effect for this run.
- Output: ``ExtractedClauseList`` (Pydantic-validated).
- Side effects: none — caching is the caller's responsibility.

The prompt lives at module scope as ``EXTRACTOR_PROMPT`` (project rule:
no prompts buried inside function bodies). The amendment warning is
likewise a module-level constant.
"""

from __future__ import annotations

import argparse
import sys

from rich.console import Console
from rich.table import Table

from clauseguard.models.schemas import (
    ClauseType,
    DocumentMetadata,
    ExtractedClause,
    ExtractedClauseList,
    ModelChoice,
    PipelineConfig,
    PipelineMode,
)
from clauseguard.utils.env import load_env
from clauseguard.utils.llm_client import call_llm
from clauseguard.utils.pdf_parser import REDACTION_TOKEN, parse_pdf


# ---------------------------------------------------------------------------
# Prompts (module-level constants, per project rules)
# ---------------------------------------------------------------------------

EXTRACTOR_PROMPT = """You are ClauseGuard's clause-extraction agent. Your sole task is to read the supplied contract text and return the operative clauses as structured JSON.

INSTRUCTIONS

1. Read the entire contract text carefully end-to-end. Do not skim or sample.
2. Extract every distinct SUBSTANTIVE clause — one that creates a legal obligation, grants a right, allocates risk, or sets a rule the parties must follow. Include both the obvious ones (Termination, Liability, Indemnification) AND the boilerplate ones that are still operative (Governing Law, Force Majeure, Notices, Entire Agreement, Assignment, Severability).
3. Do NOT merge multiple unrelated provisions into one clause. Each substantive miscellaneous provision (Assignment, Severability, Governing Law, Notices, etc.) is its own clause.
4. Do NOT split a single clause across multiple entries just because it has sub-parts. A termination clause with sub-paragraphs (a), (b), (c) is ONE clause — see GROUPING RULES §2.

GROUPING RULES (critical — follow exactly)

1. Definitions section (typically Section 2, or labelled "Definitions" / "Certain Definitions" / similar):
   Extract the ENTIRE definitions block as ONE clause of type OTHER. The raw_text must contain the full definitions section verbatim (all defined-term entries concatenated). Set section_reference to the parent (e.g. "§2", "Section 2", "Article I"). Do NOT create an individual clause for each defined term.

2. Multi-paragraph clauses (e.g. §14.1–§14.9):
   Merge sub-paragraphs into ONE clause ONLY IF all sub-paragraphs share the same clause_type. Under that condition, raw_text must include ALL sub-paragraphs concatenated in order, and section_reference must be the parent (e.g. "§14", "Section 13"), NOT a sub-paragraph like "§14.1".
   If a parent section contains sub-clauses of DIFFERENT clause_types (e.g. §12.1 is INDEMNIFICATION and §12.2 is LIABILITY; §4.1 is OTHER and §4.2 is PAYMENT_TERMS), emit each sub-clause as a SEPARATE clause entry with its own clause_type and its own sub-section reference ("§12.1", "§12.2", "§4.2"). The parent section heading alone is never emitted as a clause.

3. SKIP entirely — do NOT emit a clause entry for any of these:
   - Standalone section-heading lines with no substantive text (e.g. a line reading only "14." or "9. Certain Material Covenants of Allied" with no body).
   - Preamble / recital blocks ("WHEREAS ...", "BACKGROUND", "A. / B. / C." recital letters, "For valuable consideration received, ...").
   - Signature blocks ("IN WITNESS WHEREOF ...", party signature lines, notary blocks).
   - Bare "Miscellaneous" or "General Provisions" section headings that precede the real miscellaneous clauses. (You still extract each substantive miscellaneous clause underneath — Assignment, Severability, Notices, Entire Agreement, Governing Law, Force Majeure, etc.)
   - Pure cross-reference or term-definition lines that carry no obligation (e.g. \"'Term' has the meaning given in Section 3\" — this belongs inside the single Definitions clause per GROUPING RULE §1 and is not its own entry).

4. Target clause count: 10–20 for a standard 10-page contract. If you find yourself above 25, you are over-splitting — reread GROUPING RULES §1, §2, §3 and consolidate. If you find yourself below 8 for a contract of normal length, you are under-extracting.

5. Miscellaneous / General Provisions sections (e.g. §15, §16, "Miscellaneous", "General Provisions") are NEVER merged into one clause regardless of GROUPING RULE §2. Each substantive sub-clause — Assignment, Severability, Governing Law, Dispute Resolution, Force Majeure, Notices, Entire Agreement, Counterparts, Non-Waiver, Injunctive Relief, Third-Party Rights, Publicity, Expenses, Relationship, Headings, etc. — is its own clause entry with its own specific clause_type and its own sub-section reference (e.g. "§15.4" Assignment → OTHER, "§15.7" Severability → OTHER, "§15.10" Governing Law → GOVERNING_LAW, "§15.14" Force Majeure → FORCE_MAJEURE).
   Hard requirement: Governing Law, Dispute Resolution, and Force Majeure MUST always be emitted as their own separate clauses when present anywhere in the contract, with the correct specific clause_type — never folded into a merged parent section and never re-typed as OTHER.

6. Substantiveness test (apply to every candidate clause before emitting it):
   A clause must create a legal obligation, grant a right, allocate risk, or set a rule. If its only content is defining a term, naming a party, or labelling a section, it is NOT a clause and must be skipped (or folded into the Definitions clause per GROUPING RULE §1).

FIELD RULES

- clause_type: exactly one value from this enum. Choose the most specific match.
      TERMINATION, LIABILITY, IP_OWNERSHIP, NON_COMPETE, PAYMENT_TERMS,
      DISPUTE_RESOLUTION, CONFIDENTIALITY, INDEMNIFICATION, GOVERNING_LAW,
      FORCE_MAJEURE, EXCLUSIVITY, WARRANTY, OTHER
  Use OTHER sparingly and only when no specific type genuinely fits (e.g. Notices, Assignment, Counterparts, Entire Agreement, Severability, Definitions). Prefer a specific type whenever one applies.

- raw_text: the verbatim clause text as it appears in the contract. Do NOT paraphrase, summarise, or clean up grammar. Preserve the original capitalisation and punctuation, including ALL-CAPS text. For grouped clauses (GROUPING RULES §1 and §2), concatenate every sub-paragraph's verbatim text in source order. Do not include the clause's heading/title in raw_text if it duplicates the section label.

- page_number: recover from the nearest preceding [PAGE n] marker in the text. Every page boundary is marked; use the integer from the most recent marker before this clause appears. If a clause spans pages, use the page it STARTS on.

- section_reference: the clause's own section identifier as cited in the contract (examples: "§4.2", "Section 7(b)", "14", "Article III"). Copy it exactly. For grouped clauses, use the PARENT section reference (e.g. "§14" not "§14.1"). If the clause has no explicit section label, return null — do not invent one.

- has_redactions: true if and only if the raw_text contains the token [REDACTED_CLAUSE]. Otherwise false. Never speculate about what the redacted content might have said. Preserve the [REDACTED_CLAUSE] token verbatim in raw_text — do not replace, expand, or guess.

- word_count: whitespace-separated word count of raw_text.

SCANNED PAGES

If you encounter a line of the form [PAGE n — SCANNED, TEXT UNAVAILABLE], skip that page — do NOT emit a clause for it and do NOT speculate about its contents.

EXAMPLES (follow these patterns exactly)

EXAMPLE — how to handle a mixed-type section:

If the contract contains a section like this:

  "12. Indemnity and Liability
   12.1 Each Party will defend, indemnify and hold the other Party harmless from any losses...
   12.2 IN NO EVENT WILL EITHER PARTY BE LIABLE FOR ANY INDIRECT, SPECIAL, INCIDENTAL... DAMAGES..."

You MUST emit TWO separate clauses:

  Clause A:
    clause_type: INDEMNIFICATION
    section_reference: §12.1
    raw_text: "12.1 Each Party will defend, indemnify..."

  Clause B:
    clause_type: LIABILITY
    section_reference: §12.2
    raw_text: "12.2 IN NO EVENT WILL EITHER PARTY..."

EXAMPLE — how to handle a Miscellaneous section tail:

If the contract contains §15.11 through §15.14 where:
  §15.11 = Third Party Rights
  §15.12 = Counterparts
  §15.13 = Headings
  §15.14 = Force Majeure ("Neither Party will be liable for any delays... beyond its reasonable control...")

You MUST emit FOUR separate clauses:
  §15.11 → clause_type: OTHER
  §15.12 → clause_type: OTHER
  §15.13 → clause_type: OTHER
  §15.14 → clause_type: FORCE_MAJEURE

Force Majeure is NEVER bundled with other clauses regardless of its position in the document.

EXAMPLE — how to handle limitation of liability embedded in a Warranty section:

If §11 is titled "Representations and Warranties" and contains:
  §11.1 Each Party represents and warrants that it has full power and authority...
  §11.2 EXCEPT AS EXPRESSLY SET FORTH HEREIN, ALL WARRANTIES ARE DISCLAIMED...
  §11.3 IN NO EVENT WILL EITHER PARTY BE LIABLE FOR ANY INDIRECT, SPECIAL, INCIDENTAL, CONSEQUENTIAL... DAMAGES, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGES.

You MUST emit §11.3 as its OWN clause with clause_type: LIABILITY and section_reference: §11.3. Do NOT fold §11.3 into a merged §11 WARRANTY clause. The rule is: whenever an "IN NO EVENT", "shall not be liable", or "limitation of liability" paragraph exists — regardless of which parent section it lives in (Warranty, Confidentiality, Indemnification, or Miscellaneous) — it is always emitted as a standalone LIABILITY clause at its own sub-section reference.

FINAL VERIFICATION STEP (run this before returning)

Before finalising your output, scan the full contract text for each of the following. If found and not yet extracted as its own clause, you MUST add it:

- Any section containing "limitation of liability", "shall not be liable", "in no event", or "indirect damages" → extract as clause_type: LIABILITY
- Any section containing "payment", "fee", "invoice", "refund", or "sponsorship fee" → extract as clause_type: PAYMENT_TERMS
- Any section containing "force majeure", "acts of god", "beyond its reasonable control" → extract as clause_type: FORCE_MAJEURE
- Any section containing "dispute", "arbitration", "jurisdiction" → extract as clause_type: DISPUTE_RESOLUTION

These clause types MUST appear in your output if the corresponding language exists in the contract. No exceptions.

OUTPUT

Return a single JSON object exactly matching the ExtractedClauseList schema:

    { "clauses": [ { "clause_type": "...", "raw_text": "...", "page_number": 1, "word_count": 1, "has_redactions": false, "section_reference": "..." }, ... ] }

Do not wrap the JSON in markdown fences. Do not include commentary, preamble, or trailing notes. Emit the JSON and nothing else.
"""

AMENDMENT_WARNING_PREFIX = (
    "NOTE: This is an AMENDMENT document. Extract only the clauses being "
    "modified or added by this amendment. The original contract is not "
    "available, so do not attempt to reconstruct unmodified clauses.\n\n"
)


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------

_console = Console(stderr=True)


def _build_system_prompt(is_amendment: bool) -> str:
    """Prepend the amendment warning when applicable; otherwise return prompt as-is."""
    if is_amendment:
        return AMENDMENT_WARNING_PREFIX + EXTRACTOR_PROMPT
    return EXTRACTOR_PROMPT


def _postprocess(raw_output: ExtractedClauseList) -> ExtractedClauseList:
    """
    Harden LLM output against two common failure modes:

    1. word_count drift — LLMs routinely miscount. Recompute from
       raw_text.split() and trust our own arithmetic.
    2. has_redactions drift — some models flip it to False even when the
       token is clearly present. Force True iff the canonical
       [REDACTED_CLAUSE] token appears in raw_text.
    """
    fixed: list[ExtractedClause] = []
    for c in raw_output.clauses:
        true_word_count = len(c.raw_text.split())
        true_has_redactions = REDACTION_TOKEN in c.raw_text
        if true_word_count == c.word_count and true_has_redactions == c.has_redactions:
            fixed.append(c)
            continue
        fixed.append(
            c.model_copy(
                update={
                    "word_count": true_word_count,
                    "has_redactions": true_has_redactions,
                }
            )
        )
    return ExtractedClauseList(clauses=fixed)


# ---------------------------------------------------------------------------
# Deterministic dedup / filter pass
#
# Runs AFTER _postprocess (which fixes word_count and has_redactions) and
# BEFORE _split_governing_law_prose (so that a merged GL clause
# containing embedded arbitration is the thing the splitter sees — we
# don't want the splitter to fire on one of two duplicate GL rows and
# leave the other untouched).
# ---------------------------------------------------------------------------

# Clauses with fewer words than this are treated as residual section
# headings the LLM leaked through despite GROUPING RULE #3 (e.g.
# "17. Indemnification" with no body, or a bare "14." numbering line).
# Empirical threshold: substantive one-sentence clauses in the test
# corpus run 15-25 words; the shortest legitimate clause we've seen is
# ~20 words. 5 words is a safe floor that drops headings without
# ever clipping a real obligation.
_HEADING_WORD_COUNT_MAX = 5


def _dedup_and_filter(clauses: ExtractedClauseList) -> ExtractedClauseList:
    """
    Two-rule deterministic cleanup of LLM output:

    RULE 1 — Drop heading-only rows
        Any ``ExtractedClause`` with ``word_count <= _HEADING_WORD_COUNT_MAX``
        is discarded. These are section-heading artifacts the LLM
        occasionally emits despite GROUPING RULE #3 forbidding them
        (e.g. a bare "17. Indemnification" row with a 2-word body, or
        a standalone "14." numbering line). Each drop is logged to
        the stderr console at the ``agent1:`` verbosity the rest of
        the pipeline uses.

    RULE 2 — Merge consecutive same-type / same-section duplicates
        Walks the surviving clauses in order; any run of ≥2 consecutive
        clauses whose ``clause_type`` AND ``section_reference`` are both
        identical is collapsed into a single clause whose ``raw_text``
        is the concatenation of the run's raw_texts joined by a single
        newline. ``page_number`` is taken from the first clause in the
        run (earliest occurrence wins). ``word_count`` is recomputed
        from the merged text. ``has_redactions`` is recomputed by
        scanning the merged text for the canonical redaction token
        (same logic as ``_postprocess``, kept consistent so a merge
        does not change redaction accounting).

        Non-consecutive same-type/same-section clauses are NOT merged
        — we preserve document order. If the LLM emitted §A OTHER,
        §B TERMINATION, §A OTHER, we deliberately leave both §A rows
        alone (they represent different places in the contract and a
        human reader should see them separately).

    The function is deterministic, idempotent (re-running on a
    deduped list is a no-op — every run has length 1), and never
    affects clauses whose ``clause_type`` is unique in its section.
    """
    before = len(clauses.clauses)

    # --- Rule 1: drop heading-only rows -------------------------------------
    surviving: list[ExtractedClause] = []
    dropped_count = 0
    for c in clauses.clauses:
        if c.word_count <= _HEADING_WORD_COUNT_MAX:
            dropped_count += 1
            _console.print(
                f"[dim]agent1: dropped heading-only clause "
                f"{c.clause_type.value} {c.section_reference or '-'} "
                f"({c.word_count} words)[/dim]"
            )
            continue
        surviving.append(c)

    # --- Rule 2: merge consecutive same-type / same-section runs -----------
    merged: list[ExtractedClause] = []
    merge_operations = 0
    i = 0
    while i < len(surviving):
        run_start = surviving[i]
        j = i + 1
        while (
            j < len(surviving)
            and surviving[j].clause_type == run_start.clause_type
            and surviving[j].section_reference == run_start.section_reference
        ):
            j += 1
        run_len = j - i
        if run_len == 1:
            merged.append(run_start)
        else:
            run = surviving[i:j]
            concatenated = "\n".join(c.raw_text for c in run)
            merged.append(
                run_start.model_copy(
                    update={
                        "raw_text": concatenated,
                        "word_count": len(concatenated.split()),
                        "has_redactions": REDACTION_TOKEN in concatenated,
                        # page_number inherited from run_start — the
                        # earliest occurrence, which is the most useful
                        # anchor when the reader scans the PDF.
                    }
                )
            )
            merge_operations += 1
            _console.print(
                f"[dim]agent1: merged {run_len} clauses of type "
                f"{run_start.clause_type.value} at "
                f"{run_start.section_reference or '-'}[/dim]"
            )
        i = j

    after = len(merged)
    if before != after:
        _console.print(
            f"[dim]agent1: dedup {before} → {after} "
            f"(dropped {dropped_count} heading-only, "
            f"merged {merge_operations} group"
            f"{'' if merge_operations == 1 else 's'})[/dim]"
        )
    return ExtractedClauseList(clauses=merged)


# ---------------------------------------------------------------------------
# Deterministic splitter for prose-combined Governing-Law / Arbitration
# sub-sections (e.g. a single §15.10 "Governing Law and Jurisdiction"
# whose body also mandates JAMS arbitration).
# ---------------------------------------------------------------------------

# Strong arbitration / dispute-resolution markers. Matches are
# case-insensitive. Keep these SPECIFIC — generic words like "dispute"
# alone are intentionally excluded because they appear as passing
# references in pre-suit-notice / jurisdiction language that is still
# legitimately part of a GOVERNING_LAW clause.
_ARBITRATION_MARKERS: tuple[str, ...] = (
    "shall be determined by arbitration",
    "shall be resolved by arbitration",
    "shall be settled by arbitration",
    "binding arbitration",
    "final and binding arbitration",
    "arbitration shall",
    "arbitration in accordance",
    "jams",
    "american arbitration association",
    "aaa rules",
    "aaa commercial",
)

# Sentence-starter phrases that typically open an arbitration paragraph
# inside a prose-combined Governing Law sub-section. We prefer these as
# split points because they give the cleanest two-clause output (the
# GOVERNING_LAW side ends at the choice-of-law/venue sentence, the
# DISPUTE_RESOLUTION side starts with a complete opening clause).
_DISPUTE_SENTENCE_STARTERS: tuple[str, ...] = (
    "any dispute",
    "all disputes",
    "any controversy",
    "all controversies",
    "any claim arising",
    "any dispute, claim",
    "in the event of any dispute",
    "in the event of a dispute",
)


def _sentence_start_offsets(text: str) -> list[int]:
    """
    Return the character offsets at which sentences begin in ``text``.

    Naive splitter: a sentence boundary is any ``". "`` (period
    immediately followed by whitespace). Good enough for contract prose
    inside a single GOVERNING_LAW paragraph — internal decimals like
    "Section 15.10" have no trailing whitespace, so they don't
    false-trigger, and abbreviations like "e.g." / "i.e." are rare in
    governing-law paragraphs.
    """
    offsets: list[int] = [0]
    i = 0
    end = len(text) - 1
    while i < end:
        if text[i] == "." and text[i + 1].isspace():
            offsets.append(i + 2)
            i += 2
            continue
        i += 1
    return offsets


def _find_dispute_split_point(text: str) -> int | None:
    """
    Locate the char offset in ``text`` where the DISPUTE_RESOLUTION
    sub-paragraph starts, or ``None`` if no embedded dispute-resolution
    content is detected.

    Strategy (two passes, prefer the first):
      1. First sentence that OPENS with a dispute-starter phrase
         ("Any dispute", "All disputes", "Any controversy", ...).
         This gives the cleanest split — the arbitration clause starts
         at a natural boundary and the remaining text reads as a
         complete choice-of-law paragraph.
      2. Fallback: first sentence containing any strong arbitration
         marker ("JAMS", "binding arbitration", "shall be determined
         by arbitration", ...). Used when the contract embeds
         arbitration mid-sentence without a clean opener.

    Returns ``None`` when no arbitration marker fires at all, or when
    the only arbitration reference is inside the very first sentence
    (splitting would produce an empty GOVERNING_LAW side and we prefer
    a single GL clause in that case).
    """
    lower = text.lower()
    if not any(m in lower for m in _ARBITRATION_MARKERS):
        return None

    offsets = _sentence_start_offsets(text)
    if len(offsets) < 2:
        # Single-sentence GL clause — no sensible split available.
        return None

    def _sentence_slice_lower(idx: int) -> str:
        start = offsets[idx]
        end = offsets[idx + 1] if idx + 1 < len(offsets) else len(text)
        return text[start:end].lower()

    # Pass 1: dispute-starter opener. We require idx >= 1 so the
    # GOVERNING_LAW side receives at least one sentence of content.
    for idx in range(1, len(offsets)):
        sentence = _sentence_slice_lower(idx).lstrip()
        if any(sentence.startswith(s) for s in _DISPUTE_SENTENCE_STARTERS):
            return offsets[idx]

    # Pass 2: strong arbitration marker anywhere in a sentence.
    for idx in range(1, len(offsets)):
        sentence = _sentence_slice_lower(idx)
        if any(m in sentence for m in _ARBITRATION_MARKERS):
            return offsets[idx]

    return None


def _split_governing_law_prose(clauses: ExtractedClauseList) -> ExtractedClauseList:
    """
    Split prose-combined Governing-Law / Arbitration sub-sections into
    two clauses.

    Why this exists: contracts frequently compress GOVERNING_LAW,
    VENUE/JURISDICTION, and DISPUTE_RESOLUTION / ARBITRATION into a
    single numbered sub-section (e.g. §15.10 "Governing Law and
    Jurisdiction" whose body also says "Any dispute... shall be
    determined by arbitration... by an arbitrator of JAMS..."). The
    LLM obeys its sub-section-boundary rule and emits that as one
    GOVERNING_LAW clause, losing the DISPUTE_RESOLUTION signal.

    Prompting the model to split at a sentence boundary was attempted
    and caused a large over-splitting regression (17 → 61 clauses on
    the Allied Esports contract), because the same "split at sentence
    boundary" instruction bled into every other multi-paragraph
    sub-section. Doing the split deterministically in post-processing
    avoids that collateral damage: we only touch clauses that are
    already typed GOVERNING_LAW and that contain a strong arbitration
    marker, and we never affect the count or shape of any other
    clause.

    Behaviour:
      - Idempotent. A clause typed DISPUTE_RESOLUTION is never touched,
        so re-running this step on an already-split list is a no-op.
      - Conservative. If we cannot identify a clean sentence boundary
        (e.g. the only arbitration reference is inside the very first
        sentence, or the clause has no arbitration markers at all),
        the clause is passed through unchanged.
      - Preserves ``section_reference`` and ``page_number`` on both
        halves — they legitimately occupy the same sub-section in the
        source document.
      - Recomputes ``word_count`` on both halves (trust our arithmetic
        over any count we'd otherwise inherit).
      - Recomputes ``has_redactions`` on both halves so a redaction
        token on one side does not leak to the other.
    """
    out: list[ExtractedClause] = []
    for c in clauses.clauses:
        if c.clause_type is not ClauseType.GOVERNING_LAW:
            out.append(c)
            continue
        split = _find_dispute_split_point(c.raw_text)
        if split is None:
            out.append(c)
            continue
        gl_text = c.raw_text[:split].rstrip()
        dr_text = c.raw_text[split:].lstrip()
        if not gl_text or not dr_text:
            out.append(c)
            continue
        out.append(
            c.model_copy(
                update={
                    "raw_text": gl_text,
                    "word_count": len(gl_text.split()),
                    "has_redactions": REDACTION_TOKEN in gl_text,
                }
            )
        )
        out.append(
            c.model_copy(
                update={
                    "clause_type": ClauseType.DISPUTE_RESOLUTION,
                    "raw_text": dr_text,
                    "word_count": len(dr_text.split()),
                    "has_redactions": REDACTION_TOKEN in dr_text,
                }
            )
        )
    return ExtractedClauseList(clauses=out)


# ---------------------------------------------------------------------------
# Deterministic "did-we-miss-a-required-type?" validator
# ---------------------------------------------------------------------------

# Trigger phrases (case-insensitive). Keep these aligned with the
# FINAL VERIFICATION STEP block in EXTRACTOR_PROMPT — when the LLM
# complies, this validator stays silent; when it regresses and folds a
# required clause_type into a merged OTHER parent, this validator fires
# and surfaces the gap to the CLI instead of letting it slip silently
# downstream to Agents 2/3/4.
REQUIRED_PHRASES: dict[ClauseType, list[str]] = {
    ClauseType.LIABILITY: [
        "limitation of liability",
        "shall not be liable",
        "in no event",
        "indirect damages",
        "consequential",
    ],
    ClauseType.PAYMENT_TERMS: [
        "payment",
        "fee",
        "invoice",
        "refund",
        "sponsorship fee",
        "pricing",
    ],
    ClauseType.FORCE_MAJEURE: [
        "force majeure",
        "acts of god",
        "beyond its reasonable control",
    ],
    ClauseType.GOVERNING_LAW: [
        "governing law",
        "governed by",
        "jurisdiction",
    ],
    ClauseType.DISPUTE_RESOLUTION: [
        "arbitration",
        "dispute",
        "jams",
        "mediation",
    ],
}


def _postprocess_validate(
    clauses: ExtractedClauseList,
    full_text: str,
) -> list[str]:
    """
    Detect required clause_type extraction gaps.

    For each :class:`ClauseType` listed in :data:`REQUIRED_PHRASES`:

    - If ANY of its trigger phrases appears in ``full_text``
      (case-insensitive match), AND
    - That ClauseType is absent from ``clauses.clauses``,

    append a human-readable warning string to the returned list. Empty
    list means every required type with triggering language was also
    extracted with the correct clause_type.

    Rationale: the LLM sometimes (silently) folds a specific
    clause_type — LIABILITY, PAYMENT_TERMS, FORCE_MAJEURE — into a
    merged parent section typed as OTHER. A purely LLM-driven check
    can also miss this, since it reruns the same faulty classifier.
    String matching against the full raw contract text is cheap,
    deterministic, and catches the failure mode regardless of what the
    LLM decided.

    Args:
        clauses: The (post-processed) extractor output.
        full_text: The cleaned contract text — the same ``text`` that
            was passed into ``call_llm`` as context. Matching is done
            against this, not against the clauses' concatenated
            raw_text, so phrases inside sections the LLM dropped
            entirely are still detected.

    Returns:
        List of warning strings. One entry per missing clause_type
        (regardless of how many trigger phrases fired for that type).
    """
    types_present = {c.clause_type for c in clauses.clauses}
    text_lc = full_text.lower()
    warnings: list[str] = []
    for ctype, phrases in REQUIRED_PHRASES.items():
        if ctype in types_present:
            continue
        triggered = next(
            (p for p in phrases if p.lower() in text_lc),
            None,
        )
        if triggered is None:
            continue
        warnings.append(
            f"\u26a0 Agent 1 warning: {ctype.value} language detected in "
            f"contract (phrase: {triggered!r}) but no {ctype.value} clause "
            f"extracted. Consider re-running with --no-cache."
        )
    return warnings


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def extract_clauses(
    text: str,
    metadata: DocumentMetadata,
    config: PipelineConfig,
    cached: ExtractedClauseList | None = None,
) -> tuple[ExtractedClauseList, list[str]]:
    """
    Run Agent 1 on the supplied contract text and return the extracted
    clauses plus any validation warnings.

    Args:
        text: Cleaned contract text (as produced by
            ``utils.pdf_parser.parse_pdf``). Must contain the ``[PAGE n]``
            page-boundary markers the LLM uses to recover ``page_number``.
        metadata: Populated ``DocumentMetadata``. Only ``is_amendment`` is
            consulted by Agent 1; the rest is ignored here (Agents 2/3/4
            use ``contract_type`` and ``party_perspective``).
        config: Resolved ``PipelineConfig``. Only ``model`` is consulted.
        cached: If supplied (not None), the cached value is returned
            verbatim and no LLM call is made — but the deterministic
            validator still runs so stale caches with missing required
            types surface a warning on every invocation.

    Returns:
        A two-tuple ``(clauses, warnings)``:

        - ``clauses``: ``ExtractedClauseList`` with word counts and
          redaction flags canonicalised by post-processing.
        - ``warnings``: list of human-readable strings naming any
          required clause_type whose trigger phrases appear in ``text``
          but whose ClauseType is absent from ``clauses``. Empty list
          means a clean run.
    """
    if cached is not None:
        _console.print("[dim]agent1: loaded from cache[/dim]")
        # Apply the same deterministic cleanup chain to cached output
        # that we apply to fresh LLM output. Both steps are idempotent
        # and legacy caches (saved before dedup / splitter existed)
        # benefit from them on load without needing a manual rebuild.
        deduped_cached = _dedup_and_filter(cached)
        split_cached = _split_governing_law_prose(deduped_cached)
        return split_cached, _postprocess_validate(split_cached, text)

    system_prompt = _build_system_prompt(metadata.is_amendment)
    # Token budget sizing, per ClauseGuard's LLM-backend notes:
    #
    # - A 15-clause extraction with full verbatim raw_text runs 4k-6k
    #   output tokens.
    # - Reasoning-family models (GPT-5 mini, Kimi K2.5) bill private
    #   thinking against the same ceiling, which can add another
    #   5k-10k tokens even for straightforward extraction.
    # - Non-reasoning models ignore the slack entirely — they only
    #   bill what they actually emit.
    #
    # 32k matches the ``DEFAULT_MAX_TOKENS`` guard in llm_client.py and
    # leaves comfortable headroom for both. Kept explicit here so this
    # stage stays correct if the module default is ever dialled back.
    #
    # ``reasoning_effort="minimal"`` matters for GPT-5 family models:
    # their provider default is "medium", which on a ~8k-token contract
    # spends several minutes on private chain-of-thought before emitting
    # the first JSON token. Clause extraction is a classification /
    # extraction task, not a logic puzzle — ``minimal`` produces
    # equivalent output in 15-30 s. Non-reasoning models ignore the flag.
    raw_result = call_llm(
        prompt=system_prompt,
        response_model=ExtractedClauseList,
        model=config.model,
        context=text,
        max_tokens=32_000,
        reasoning_effort="minimal",
    )
    cleaned = _postprocess(raw_result)
    # Deterministic cleanup runs in a fixed order:
    #   1. _dedup_and_filter drops heading-only rows and merges
    #      consecutive same-type/same-section duplicates. This must
    #      come BEFORE the GL/DR splitter — otherwise the splitter
    #      could fire on one of two duplicate GOVERNING_LAW rows and
    #      leave the other intact, producing an incoherent result.
    #   2. _split_governing_law_prose splits prose-combined §15.10-
    #      style clauses into GOVERNING_LAW + DISPUTE_RESOLUTION.
    #   3. _postprocess_validate checks for missing required types
    #      and returns warnings. Runs last so it sees the final shape.
    deduped = _dedup_and_filter(cleaned)
    expanded = _split_governing_law_prose(deduped)
    return expanded, _postprocess_validate(expanded, text)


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


def _clause_type_colour(ct: ClauseType) -> str:
    """Light colour coding so the table is readable at a glance."""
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


def _render_table(result: ExtractedClauseList) -> None:
    """Pretty-print the extracted clauses as a rich Table on stdout."""
    console = Console()
    table = Table(title="Agent 1 — Extracted Clauses", show_lines=False)
    table.add_column("clause_type", no_wrap=True)
    table.add_column("§", no_wrap=True)
    table.add_column("pg", justify="right")
    table.add_column("words", justify="right")
    table.add_column("red?", justify="center")
    table.add_column("raw_text (first 80 chars)")

    for c in result.clauses:
        colour = _clause_type_colour(c.clause_type)
        preview = c.raw_text[:80].replace("\n", " ")
        if len(c.raw_text) > 80:
            preview = preview.rstrip() + "…"
        table.add_row(
            f"[{colour}]{c.clause_type.value}[/{colour}]",
            c.section_reference or "[dim]-[/dim]",
            str(c.page_number),
            str(c.word_count),
            "[red]Y[/red]" if c.has_redactions else "[dim]-[/dim]",
            preview,
        )

    console.print(table)
    console.print(
        f"\n[bold]{len(result.clauses)}[/bold] clauses extracted."
    )

    # Coverage summary — which clause types appeared at least once.
    seen = sorted({c.clause_type.value for c in result.clauses})
    console.print(f"[dim]coverage:[/dim] {', '.join(seen)}")


def _parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m clauseguard.pipeline.extractor",
        description="Agent 1 smoke-test harness: parse a PDF and extract clauses.",
    )
    p.add_argument("pdf_path", help="Path to a contract PDF.")
    p.add_argument(
        "--model",
        default="gpt5-mini",
        help=f"One of: {', '.join(sorted(_MODEL_ALIASES))}. Default: gpt5-mini.",
    )
    p.add_argument(
        "--party",
        default="",
        help="Name of the party whose perspective to analyse from "
        "(recorded in metadata; not used by Agent 1 directly).",
    )
    p.add_argument(
        "--no-cache",
        action="store_true",
        help="Force a fresh LLM call even if a cached agent1 result exists.",
    )
    return p.parse_args(argv)


def main(argv: list[str]) -> int:
    load_env(verbose=True)
    args = _parse_args(argv)
    model = _resolve_model(args.model)

    _console.print(f"[dim]parsing[/dim] {args.pdf_path}")
    metadata, text = parse_pdf(args.pdf_path)
    metadata = metadata.model_copy(update={"party_perspective": args.party})
    _console.print(
        f"[dim]parsed:[/dim] pages={metadata.page_count} "
        f"words={metadata.word_count} "
        f"doc_type={metadata.document_type.value} "
        f"redactions={metadata.redaction_count}"
    )

    config = PipelineConfig(
        model=model,
        mode=PipelineMode.FULL,
        party=args.party or None,
        contract_type=None,
        export=None,
        no_cache=args.no_cache,
    )

    # Cache lookup (skippable via --no-cache).
    from clauseguard.utils import cache as cache_mod

    cached: ExtractedClauseList | None = None
    if not args.no_cache:
        cached = cache_mod.load(
            metadata.file_hash_md5, "agent1", ExtractedClauseList
        )

    result, warnings = extract_clauses(text, metadata, config, cached=cached)

    # Surface any missing-required-type warnings BEFORE we persist the
    # result to cache, so a sloppy extraction is visible every single
    # run (not just on the fresh one) until the user re-extracts.
    if warnings:
        for w in warnings:
            _console.print(f"[yellow]{w}[/yellow]")

    # Save (always — overwrites stale cache with current schema shape).
    cache_mod.save(metadata.file_hash_md5, "agent1", result)
    _console.print(
        f"[dim]agent1: saved to "
        f".clauseguard_cache/{metadata.file_hash_md5}/agent1.json[/dim]"
    )

    _render_table(result)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
