# ClauseGuard

![Python](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![Pydantic](https://img.shields.io/badge/pydantic-v2-E92063?logo=pydantic&logoColor=white)
![LiteLLM](https://img.shields.io/badge/litellm-model--agnostic-5E3BFF)
![Rich](https://img.shields.io/badge/rich-terminal-FC6D26)
![pdfplumber](https://img.shields.io/badge/pdfplumber-PDF-4B8BBE)

Multi-layer contract-risk analysis as a single command.

## What it does

ClauseGuard takes a contract PDF and runs a four-agent pipeline that extracts every clause, scores how far each one deviates from the industry standard for that contract category, detects mandatory clauses that are missing entirely, and synthesises a final power-balance verdict written from a specified party's perspective. Unlike a naive "summarise this contract" LLM wrapper, each stage emits strict Pydantic-validated JSON; outputs are compared against a curated standards knowledge base (not the model's prior); redaction-bearing clauses are forced to LOW confidence; and a deterministic post-processing layer (heading-row drops, same-type/same-section merges, governing-law/dispute-resolution prose-splitting) corrects for the systematic shapes LLMs get wrong, so the final report is reproducible and auditable instead of run-to-run vibes.

## Installation

ClauseGuard targets Python 3.11+. A conda environment is recommended because it isolates the PDF/LLM stack cleanly:

```bash
# create and activate the environment
conda env create -f environment.yml
conda activate clauseguard

# supply API keys for whichever model backend you'll use
cp .env.example .env
# then edit .env and fill in OPENAI_API_KEY, MOONSHOT_API_KEY, and/or GEMINI_API_KEY
```

If you prefer plain pip:

```bash
python -m venv .venv && .venv\Scripts\activate    # PowerShell
pip install -r requirements.txt
```

## Usage

The CLI is a single subcommand, `review`, invoked as `python -m clauseguard` (or just `clauseguard` after `pip install -e .`):

**Full review of a sponsorship contract from the sponsor's perspective, markdown export:**

```bash
python -m clauseguard review "contracts/AlliedEsports_Sponsorship.pdf" ^
  --model gpt4o-mini --party "Newegg" ^
  --contract-type sponsorship --mode full --export markdown
```

```
▶ Parsing PDF...                         ✔ 10 pages, 5861 words, SPONSORSHIP, STANDALONE, 0 redactions
▶ Extracting clauses (Agent 1)...        ✔ 17 clauses
▶ Scoring deviations (Agent 2)...        ✔ 17 clauses scored (8 LLM + 9 deterministic fallback)
▶ Detecting missing clauses (Agent 3)... ✔ 1 missing
▶ Analysing power balance (Agent 4)...   ✔ score 3/10
Power Balance
[===-------] 3/10 — favours counterparty
Export saved to: outputs/AlliedEsports_Sponsorship_2026-04-21.md
```

**Quick-mode scan (HIGH/CRITICAL findings only) of an amendment, JSON export:**

```bash
python -m clauseguard review "contracts/manufacturing_amendment.pdf" ^
  --model gpt5-mini --party "Acme" --mode quick --export json
```

Prints a yellow amendment notice (the pipeline knows some clauses are absent only because the un-amended parent contract isn't in scope), filters the clause table to `score >= 7` rows, and writes a round-trippable `.json` artifact.

**Re-run from cache on a freshly updated renderer / exporter (zero LLM cost):**

```bash
python -m clauseguard review contracts/sponsorship.pdf --model gpt4o-mini --party "Newegg"
```

Every agent stage is keyed by the PDF's MD5 under `.clauseguard_cache/`; subsequent runs skip the LLM entirely and produce the same report in ~1 second. Pass `--no-cache` to force a fresh end-to-end run.

## Architecture

One PDF flows through four sequential agents, each with its own Pydantic schema, prompt, and deterministic post-processing:

- **Agent 1 — ClauseExtractor** pulls every clause out of cleaned PDF text and labels it against a fixed taxonomy. Interesting bit: an LLM-plus-deterministic hybrid — heading-only rows are dropped, consecutive same-type/same-section clauses are merged, and combined "Governing Law and Jurisdiction" sections are programmatically split at sentence boundaries so prose that mixes `GOVERNING_LAW` and `DISPUTE_RESOLUTION` always emits as two separate clauses regardless of LLM whim.

- **Agent 2 — DeviationScorer** scores each clause 1–10 against a curated `StandardClauseSet` for that contract category. Interesting bit: a hybrid router — clauses with a known standard are batched in groups of 5 into a single LLM call per batch (not one call per clause), clauses without a standard take a deterministic score-5 / LOW-confidence fallback with no LLM spend, and a post-pass forces `has_redactions=True → LOW` confidence regardless of what the model said.

- **Agent 3 — AbsenceDetector** compares the extracted clause types against `CRITICAL_CLAUSES_BY_TYPE` for the contract category and explains why each missing clause is risky for the specified party. Interesting bit: set subtraction runs first — if every mandatory clause is present, Agent 3 returns an empty list with zero LLM calls, making well-drafted contracts essentially free to verify.

- **Agent 4 — PowerBalanceAnalyser** synthesises Agents 2 and 3 into a final 1–10 power-balance score, three cited evidence points, three urgent actions, and an executive summary. Interesting bit: a context diet — instead of dumping 20+ clauses on the model, Agent 4 feeds only the top 5 highest-deviation scored clauses plus CRITICAL/HIGH missing types, keeping the prompt tight and the reasoning focused on the strongest signals.

All four agents share one `llm_client.call_llm()` wrapper with retry-with-exponential-backoff, per-model `max_tokens` ceilings (gpt-4o-mini capped at 16k, others use the 32k default for reasoning-budget headroom), auto-upgrade from `moonshot-32k` to `moonshot-128k` on long contexts, and `temperature=0` for reproducibility. Outputs land in a `ClauseGuardReport` that is rendered to the terminal by `renderer.py` and optionally exported via `exports/markdown.py` or `exports/json_export.py`.

## Supported contract types

Auto-detected from keyword matches in the first ~500 words, overridable with `--contract-type`:

- `sponsorship`
- `manufacturing`
- `license`
- `franchise`
- `employment`
- `nda`
- `service`
- `other` (fallback — uses generic standards / critical-clause lists)

Each category has its own `StandardClauseSet` (fair-standard language + red-flag phrases per clause type) and its own `CRITICAL_CLAUSES_BY_TYPE` list so both the scorer and the absence detector reason against a contract-category-specific baseline.

## Limitations

Be aware of these before trusting a ClauseGuard report for anything that matters:

- **LLM variance in clause count.** The same PDF with `--no-cache` can produce anywhere from ~17 to ~62 clauses across runs depending on how aggressively the model splits sub-clauses. The deterministic post-processing (dedup, merge, split) stabilises the *shapes* you care about (Governing Law separate from Dispute Resolution, Force Majeure always its own clause, no heading-only rows) but the exact count is model-dependent. Cache a run you trust and commit the cache if reproducibility matters.
- **Not legal advice.** Every LLM output in this pipeline is a machine-generated opinion. Deviation scores, risk levels, and urgent actions are starting points for a human review, not replacements for one. The footer on every report reminds you of this.
- **Best results on English-language contracts** with typical Western commercial boilerplate. Standards and critical-clause lists are curated for U.S.-style sponsorship / manufacturing / license / franchise / employment / NDA / service agreements; contracts from other legal traditions or in other languages will fall through to `OTHER` and lose most of the contract-category-specific comparison power.
- **PDF parsing assumes selectable text.** Scanned image-only PDFs will emit `[PAGE n — SCANNED, TEXT UNAVAILABLE]` markers and the pipeline will still run, but the agents have nothing to work with on those pages. Pre-OCR your PDFs if this is your corpus.
- **Cache is filename/hash keyed, not prompt-version keyed.** If you change an agent prompt and want a fresh run, pass `--no-cache` or delete the relevant stage file under `.clauseguard_cache/<md5>/`.

## Acknowledgements

The standards knowledge base and the contract corpus used to validate the four agents draw on the [Atticus Open Contract Dataset (AOK beta)](https://www.kaggle.com/datasets/konradb/atticus-open-contract-dataset-aok-beta) published on Kaggle by Konrad Banachewicz. ClauseGuard's `CONTRACT_TYPE_KEYWORDS`, `StandardClauseSet`, and `CRITICAL_CLAUSES_BY_TYPE` tables were iterated against sponsorship, manufacturing, franchise, employment, NDA, IP-licence, and service contracts drawn from that corpus; the AOK authors' clause-taxonomy work made the deterministic post-processing in Agents 1–3 tractable.
