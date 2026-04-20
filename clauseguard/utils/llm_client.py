"""
ClauseGuard — litellm wrapper.

Single public function::

    call_llm(prompt, response_model, model, context="") -> response_model

Keeps every LLM concern in one place:

- All providers go through ``litellm.completion()`` — never import
  ``openai`` / ``google.generativeai`` / etc. directly elsewhere in the
  codebase.
- Pydantic structured output: we pass ``response_format=response_model``
  so every result is a validated instance, never raw text.
- Exponential backoff retry with max 3 attempts and 1s / 2s / 4s delays,
  each attempt logged to stderr via rich.
- On complete failure raises :class:`LLMCallError` carrying the stage
  label (derived from the response model), the model that failed, and
  the last underlying exception — so the CLI can render a clean panel
  instead of dumping a traceback.
- API key policy: Moonshot models require ``MOONSHOT_API_KEY``. Missing
  the key raises immediately (before burning a retry) with an
  actionable message.
- Context-length policy: if ``context`` exceeds 20 000 words and the
  caller selected moonshot-32k, we silently upgrade to moonshot-128k
  and log the upgrade, so a large contract never blows the context
  window just because the CLI default wasn't overridden.

This module never constructs prompts. Prompts live as module-level
constants inside each agent file (EXTRACTOR_PROMPT, SCORER_PROMPT, ...)
and are passed in as the ``prompt`` argument.
"""

from __future__ import annotations

import os
import time
from typing import Type, TypeVar

import litellm
from pydantic import BaseModel, ValidationError
from rich.console import Console

from clauseguard.models.schemas import ModelChoice


# Global litellm policy: silently drop provider-unsupported kwargs
# instead of raising ``UnsupportedParamsError``. ClauseGuard routinely
# hands in hints that only some backends understand — e.g. a
# ``reasoning_effort`` pass-through intended for the GPT-5 / o-series
# reasoning families is meaningless to gpt-4o-mini, and a
# ``temperature`` override is meaningless to reasoning models that pin
# an internal temperature. In either case the *correct* behaviour is
# for the non-supporting provider to ignore the flag and proceed, not
# to abort the whole call. This flag makes that the default.
litellm.drop_params = True


# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------

MAX_ATTEMPTS = 3

# attempt index (0-based) -> seconds to sleep *before* that attempt.
# Attempt 0 runs immediately; attempts 1 and 2 wait 1s and 2s respectively.
# We still wait 4s *after* the third failure only if we were going to try
# again; in practice only _RETRY_DELAYS[1] and [2] are ever consumed.
_RETRY_DELAYS: tuple[float, ...] = (0.0, 1.0, 2.0)
# Extra delay the caller would see if we had a 4th attempt — kept as a
# named constant so the 1 -> 2 -> 4 progression stays visible even though
# MAX_ATTEMPTS caps us at three.
_NEXT_DELAY_AFTER_MAX = 4.0

# Large-context threshold (words). Above this, moonshot-32k is forcibly
# upgraded to moonshot-128k to avoid truncation.
LARGE_CONTEXT_WORD_THRESHOLD = 20_000

# Default output-token ceiling for an agent call.
#
# Sized for *reasoning models*: Kimi K2.5 (our default) emits its chain
# of thought via ``reasoning_content`` and the structured JSON via
# ``content``, and both share the same ``max_tokens`` budget. On the
# Allied Esports sponsorship agreement a single Agent-1 extraction
# burned ~30 000 characters (~9–10k tokens) of reasoning *before* any
# JSON was produced, so a tight budget (e.g. 8k) would finish with
# ``finish_reason='length'`` and an empty content string — the classic
# failure mode for reasoning models with undersized caps.
#
# 32k gives comfortable headroom for reasoning + a 15-clause JSON
# response and still fits well inside the provider's hard ceiling.
# Non-reasoning models ignore the slack and bill only what they emit,
# so there's no downside to keeping this generous.
DEFAULT_MAX_TOKENS = 32_000

# Per-model hard ceiling on ``max_tokens``.
#
# Some providers reject the request outright if ``max_tokens`` exceeds
# their advertised completion-token limit — gpt-4o-mini caps at 16 384
# and returns ``BadRequestError: max_tokens is too large`` if we send
# the full 32 k default. Rather than force every call site to know the
# per-model limit, we clamp here: the caller requests whatever budget
# they think they need and we silently cap it against the model's
# known ceiling. Models without an entry keep the caller-supplied
# value (and, by extension, :data:`DEFAULT_MAX_TOKENS`).
_MODEL_MAX_TOKEN_CEILING: dict[ModelChoice, int] = {
    ModelChoice.GPT4O_MINI: 16_000,
}

# Default sampling temperature for every ClauseGuard LLM call.
#
# ClauseGuard is an extraction / classification / scoring pipeline whose
# outputs are consumed by deterministic post-processing and by humans
# making go / no-go decisions on a contract. Run-to-run variance in
# clause boundaries or deviation scores is actively harmful here — it
# makes cached outputs inconsistent with fresh runs and makes scoring
# disagreements hard to reproduce. Temperature 0 (or the provider's
# closest equivalent to greedy decoding) gives us the most stable
# behaviour across providers.
#
# Providers that don't accept a temperature parameter (or that pin
# reasoning models to a fixed internal temperature) silently ignore
# this; litellm does not error on unknown kwargs.
DEFAULT_TEMPERATURE = 0.0

_console = Console(stderr=True)

T = TypeVar("T", bound=BaseModel)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class LLMCallError(RuntimeError):
    """Raised when ``call_llm`` exhausts all retries.

    Attributes:
        stage: Human-readable label for *what* we were calling the LLM for
            (e.g. ``"ExtractedClauseList"`` — derived from the response
            model's class name).
        model: The :class:`ModelChoice` that was in effect on the final
            failing attempt (may differ from the caller's original choice
            if auto-upgrade fired).
        last_exception: The exception raised by the final attempt. May be
            a litellm error, a :class:`pydantic.ValidationError`, or
            anything the underlying provider surfaced.
    """

    def __init__(
        self,
        stage: str,
        model: ModelChoice,
        last_exception: BaseException,
    ) -> None:
        self.stage = stage
        self.model = model
        self.last_exception = last_exception
        super().__init__(
            f"LLM call failed for stage={stage!r} model={model.value!r} "
            f"after {MAX_ATTEMPTS} attempts: "
            f"{last_exception.__class__.__name__}: {last_exception}"
        )


class MissingAPIKeyError(RuntimeError):
    """Raised pre-flight when a selected model needs a key that isn't set."""


# ---------------------------------------------------------------------------
# Pre-flight helpers
# ---------------------------------------------------------------------------


def _require_api_key(model: ModelChoice) -> None:
    """
    Validate that the environment holds the API key the selected model needs.

    Raises :class:`MissingAPIKeyError` with an actionable message if not.
    Ollama is a local endpoint and requires no key.
    """
    if model in (
        ModelChoice.KIMI_K2_5,
        ModelChoice.MOONSHOT_32K,
        ModelChoice.MOONSHOT_128K,
    ):
        if not os.environ.get("MOONSHOT_API_KEY"):
            raise MissingAPIKeyError(
                "MOONSHOT_API_KEY is not set in the environment. "
                "Set it before running ClauseGuard with a Moonshot model:\n"
                "  PowerShell:  $env:MOONSHOT_API_KEY = '<your-key>'\n"
                "  bash:        export MOONSHOT_API_KEY='<your-key>'"
            )
    elif model is ModelChoice.GEMINI:
        if not os.environ.get("GEMINI_API_KEY"):
            raise MissingAPIKeyError(
                "GEMINI_API_KEY is not set in the environment."
            )
    elif model in (ModelChoice.GPT5_MINI, ModelChoice.GPT4O_MINI):
        if not os.environ.get("OPENAI_API_KEY"):
            raise MissingAPIKeyError(
                "OPENAI_API_KEY is not set in the environment."
            )
    # ModelChoice.OLLAMA_LLAMA3: local endpoint; no key required.


def _maybe_upgrade_for_context(
    model: ModelChoice,
    context: str,
) -> ModelChoice:
    """
    Auto-upgrade moonshot-32k -> moonshot-128k when ``context`` is long.

    Only the 32k -> 128k hop is automatic. If the caller explicitly chose
    a non-moonshot model we respect that even on giant contracts, because
    we have no generic mapping to larger-window alternatives.
    """
    if model is not ModelChoice.MOONSHOT_32K:
        return model
    words = len(context.split())
    if words <= LARGE_CONTEXT_WORD_THRESHOLD:
        return model
    _console.print(
        f"[yellow]context upgrade:[/yellow] {words:,} words exceeds "
        f"{LARGE_CONTEXT_WORD_THRESHOLD:,}-word threshold; "
        f"upgrading [bold]{ModelChoice.MOONSHOT_32K.value}[/bold] -> "
        f"[bold]{ModelChoice.MOONSHOT_128K.value}[/bold] for this call."
    )
    return ModelChoice.MOONSHOT_128K


def _build_messages(prompt: str, context: str) -> list[dict[str, str]]:
    """Shape the (prompt, context) pair into the role/content format
    litellm expects. Empty ``context`` is silently omitted."""
    messages: list[dict[str, str]] = [{"role": "system", "content": prompt}]
    if context:
        messages.append({"role": "user", "content": context})
    return messages


def _parse_response(raw_content: str, response_model: Type[T]) -> T:
    """Validate the LLM's JSON string against ``response_model``.
    Raises ``ValidationError`` on mismatch (caught by the retry loop)."""
    return response_model.model_validate_json(raw_content)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def call_llm(
    prompt: str,
    response_model: Type[T],
    model: ModelChoice,
    context: str = "",
    max_tokens: int = DEFAULT_MAX_TOKENS,
    reasoning_effort: str | None = None,
    temperature: float = DEFAULT_TEMPERATURE,
) -> T:
    """
    Call an LLM through litellm and return a validated ``response_model`` instance.

    Args:
        prompt: The system-level instructions for this call (e.g.
            ``EXTRACTOR_PROMPT``). Never constructed here.
        response_model: A Pydantic model class that the response must
            validate against. Also used as the structured-output schema
            we send to the provider.
        model: Which backend to route to. See :class:`ModelChoice`.
        context: Optional user-message payload (e.g. the contract text).
            Triggers the moonshot-32k -> 128k auto-upgrade if long.
        max_tokens: Upper bound on the provider's generated response in
            tokens. Defaults to :data:`DEFAULT_MAX_TOKENS` (32 000), which
            is large enough for every ClauseGuard agent output plus a
            reasoning model's private chain of thought. Agents with
            unusually small responses may pass a smaller value to save
            latency, but no agent should silently rely on the provider-
            side default — Moonshot's is ~1024 and truncates structured
            outputs mid-string.
        reasoning_effort: For reasoning-capable models (GPT-5 family,
            o-series), controls how much private thinking the model does
            before emitting output. One of ``"minimal"``, ``"low"``,
            ``"medium"``, ``"high"``. None (the default) keeps the
            provider default — which for GPT-5 is ``"medium"`` and is
            unnecessarily slow for ClauseGuard's agent tasks (they are
            extraction / classification workloads, not logic puzzles).
            Ignored by non-reasoning models.
        temperature: Sampling temperature forwarded to the provider.
            Defaults to :data:`DEFAULT_TEMPERATURE` (0.0) so every
            ClauseGuard agent call is as close to greedy / deterministic
            as the backend allows. Providers that pin a fixed internal
            temperature for reasoning models silently ignore the flag.

    Returns:
        An instance of ``response_model`` validated from the LLM's JSON.

    Raises:
        MissingAPIKeyError: If the selected model needs an API key that
            isn't set. Raised *before* the first attempt (no retries
            wasted on a missing key).
        LLMCallError: If all :data:`MAX_ATTEMPTS` attempts fail.
    """
    _require_api_key(model)
    effective_model = _maybe_upgrade_for_context(model, context)
    stage = response_model.__name__
    messages = _build_messages(prompt, context)

    # Clamp ``max_tokens`` to the per-model ceiling if we know one. This
    # turns a provider-side BadRequestError into a silent no-op, which
    # is strictly better than a failed retry cascade.
    model_ceiling = _MODEL_MAX_TOKEN_CEILING.get(effective_model)
    if model_ceiling is not None and max_tokens > model_ceiling:
        max_tokens = model_ceiling

    last_exc: BaseException | None = None
    for attempt in range(MAX_ATTEMPTS):
        if _RETRY_DELAYS[attempt]:
            time.sleep(_RETRY_DELAYS[attempt])
        _console.print(
            f"[cyan]LLM[/cyan] stage=[bold]{stage}[/bold] "
            f"model=[bold]{effective_model.value}[/bold] "
            f"attempt [bold]{attempt + 1}[/bold]/{MAX_ATTEMPTS}"
        )
        try:
            completion_kwargs: dict = {
                "model": effective_model.value,
                "messages": messages,
                "response_format": response_model,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
            if reasoning_effort is not None:
                # litellm threads this into the OpenAI Responses API as
                # reasoning.effort for the GPT-5 family, and silently
                # drops it for providers that don't understand it.
                completion_kwargs["reasoning_effort"] = reasoning_effort
            response = litellm.completion(**completion_kwargs)
            raw = response.choices[0].message.content or ""
            return _parse_response(raw, response_model)
        except (ValidationError, Exception) as exc:  # noqa: BLE001 — retry loop
            last_exc = exc
            remaining = MAX_ATTEMPTS - (attempt + 1)
            if remaining > 0:
                next_delay = _RETRY_DELAYS[attempt + 1]
                _console.print(
                    f"[yellow]LLM attempt {attempt + 1} failed[/yellow] "
                    f"({exc.__class__.__name__}: {exc}); "
                    f"retrying in {next_delay:g}s "
                    f"({remaining} attempt{'s' if remaining != 1 else ''} left)."
                )
            else:
                _console.print(
                    f"[red]LLM attempt {attempt + 1} failed[/red] "
                    f"({exc.__class__.__name__}: {exc}); "
                    f"no attempts left "
                    f"(would have waited {_NEXT_DELAY_AFTER_MAX:g}s for a 4th)."
                )

    assert last_exc is not None  # loop always assigns on failure
    raise LLMCallError(stage=stage, model=effective_model, last_exception=last_exc)


__all__ = [
    "LLMCallError",
    "MissingAPIKeyError",
    "MAX_ATTEMPTS",
    "LARGE_CONTEXT_WORD_THRESHOLD",
    "DEFAULT_MAX_TOKENS",
    "DEFAULT_TEMPERATURE",
    "call_llm",
]
