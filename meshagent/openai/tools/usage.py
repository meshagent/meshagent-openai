from __future__ import annotations

from typing import Any
import logging

from opentelemetry import metrics
from pydantic import BaseModel

logger = logging.getLogger("openai_agent")
_usage_meters: dict[str, object] = {}


def _to_float(value: Any) -> float | None:
    if value is None:
        return None

    try:
        return float(value)
    except Exception:
        return None


def _flatten_usage(usage: dict[str, Any]) -> dict[str, float]:
    flattened: dict[str, float] = {}

    for key, value in usage.items():
        try:
            if isinstance(value, dict):
                for nested_key, nested_value in value.items():
                    if isinstance(nested_value, dict):
                        continue
                    nested_number = _to_float(nested_value)
                    if nested_number is not None:
                        flattened[nested_key] = nested_number
                continue

            number = _to_float(value)
            if number is not None:
                flattened[key] = number
        except Exception as error:
            logger.warning("unexpected usage key %s:%s", key, value, exc_info=error)

    return flattened


def normalize_openai_usage(usage: object) -> dict[str, Any] | None:
    if usage is None:
        return None

    if isinstance(usage, BaseModel):
        try:
            return usage.model_dump(mode="json")
        except Exception:
            return None

    if isinstance(usage, dict):
        return usage

    return None


def preprocess_openai_usage(
    *, model: str, usage: dict[str, Any]
) -> dict[str, float] | None:
    del model

    if not isinstance(usage, dict):
        return None

    flattened = _flatten_usage(usage)

    input_details = usage.get("input_token_details")
    if not isinstance(input_details, dict):
        input_details = usage.get("input_tokens_details")
        if not isinstance(input_details, dict):
            input_details = usage.get("prompt_tokens_details")
            if not isinstance(input_details, dict):
                input_details = None

    output_details = usage.get("output_token_details")
    if not isinstance(output_details, dict):
        output_details = usage.get("output_tokens_details")
        if not isinstance(output_details, dict):
            output_details = usage.get("completion_tokens_details")
            if not isinstance(output_details, dict):
                output_details = None

    out: dict[str, float] = {}
    saw_modal_details = False
    output_tokens_from_aggregate = False
    aggregate_input = _to_float(usage.get("input_tokens"))
    if aggregate_input is None:
        aggregate_input = _to_float(usage.get("prompt_tokens"))

    if input_details is not None:
        cached_details = input_details.get("cached_tokens_details")
        if not isinstance(cached_details, dict):
            cached_details = {}

        cached_text = _to_float(cached_details.get("text_tokens")) or 0.0
        cached_audio = _to_float(cached_details.get("audio_tokens")) or 0.0
        cached_image = _to_float(cached_details.get("image_tokens")) or 0.0
        cached_total = _to_float(input_details.get("cached_tokens")) or 0.0
        cache_write_total = _to_float(input_details.get("cache_write_tokens")) or 0.0
        if cache_write_total > 0:
            # The aggregate includes both lifetimes. Older responses only report
            # the aggregate, which uses the default 30-minute write rate.
            write_details = input_details.get("cache_write_tokens_details")
            written_12h = (
                _to_float(write_details.get("ttl_12h_tokens"))
                if isinstance(write_details, dict)
                else None
            )
            written_12h = min(cache_write_total, max(0.0, written_12h or 0.0))
            if written_12h:
                out["cache_write_tokens_12h"] = written_12h
            if cache_write_total > written_12h:
                out["cache_write_tokens"] = cache_write_total - written_12h
            flattened.pop("cache_write_tokens", None)

        text_total = _to_float(input_details.get("text_tokens"))
        audio_total = _to_float(input_details.get("audio_tokens"))
        image_total = _to_float(input_details.get("image_tokens"))

        saw_modal_details = any(
            count is not None for count in (text_total, audio_total, image_total)
        )
        if text_total is None and aggregate_input is not None:
            # Chat Completions may include the audio count without a text count.
            text_total = (
                aggregate_input
                - (audio_total or cached_audio)
                - (image_total or cached_image)
            )
        if text_total is not None:
            # A fully cached prompt has no ordinary input to recover below.
            flattened.pop("input_tokens", None)
            flattened.pop("prompt_tokens", None)
        if cached_total > 0:
            flattened.pop("cached_tokens", None)

        # Apply explicit cache hits first. Aggregate reads and writes can span
        # modalities, so carry any excess past the text portion of the prompt.
        reads_left = max(0.0, cached_total - cached_text - cached_audio - cached_image)
        writes_left = max(0.0, cache_write_total)
        for key, cached_key, total, cached in (
            ("input_tokens", "cached_tokens", text_total, cached_text),
            ("audio_input_tokens", "audio_cached_tokens", audio_total, cached_audio),
            ("image_input_tokens", "image_cached_tokens", image_total, cached_image),
        ):
            available = max(0.0, (total or 0.0) - cached)
            reads = min(available, reads_left)
            writes = min(available - reads, writes_left)
            reads_left -= reads
            writes_left -= writes
            if cached + reads > 0:
                out[cached_key] = cached + reads
            if available > reads + writes:
                out[key] = available - reads - writes
        if reads_left:
            # Usage without an input total can still report cache hits.
            out["cached_tokens"] = out.get("cached_tokens", 0.0) + reads_left

    if output_details is not None:
        text_output = _to_float(output_details.get("text_tokens"))
        audio_output = _to_float(output_details.get("audio_tokens"))
        image_output = _to_float(output_details.get("image_tokens"))

        if text_output is not None:
            saw_modal_details = True
            if text_output > 0:
                out["output_tokens"] = text_output
        if audio_output is not None:
            saw_modal_details = True
            if audio_output > 0:
                out["audio_output_tokens"] = audio_output
        if image_output is not None:
            saw_modal_details = True
            if image_output > 0:
                out["image_output_tokens"] = image_output

    if saw_modal_details:
        if (
            input_details is None
            and aggregate_input is not None
            and aggregate_input > 0
        ):
            out["input_tokens"] = aggregate_input
        if "output_tokens" not in out:
            aggregate_output = _to_float(usage.get("output_tokens"))
            if aggregate_output is None:
                aggregate_output = _to_float(usage.get("completion_tokens"))
            if aggregate_output is not None and aggregate_output > 0:
                text_output = (
                    aggregate_output
                    - out.get("audio_output_tokens", 0.0)
                    - out.get("image_output_tokens", 0.0)
                )
                if text_output > 0:
                    out["output_tokens"] = text_output
                output_tokens_from_aggregate = True

        if "reasoning_tokens" in flattened and not output_tokens_from_aggregate:
            out["reasoning_tokens"] = float(flattened["reasoning_tokens"])

        return out

    has_aggregate_output = (
        _to_float(usage.get("output_tokens")) is not None
        or _to_float(usage.get("completion_tokens")) is not None
    )
    for key, value in flattened.items():
        normalized_key = key
        if normalized_key == "prompt_tokens":
            normalized_key = "input_tokens"
        if normalized_key == "completion_tokens":
            normalized_key = "output_tokens"
        if normalized_key == "reasoning_tokens" and has_aggregate_output:
            continue
        if normalized_key in out:
            continue
        out[normalized_key] = float(value)

    return out


def openai_context_used_tokens(usage: dict[str, float]) -> int:
    """Sum normalized counters once, excluding aggregate and reasoning totals."""
    fields = (
        "input_tokens",
        "cached_tokens",
        "cache_write_tokens",
        "cache_write_tokens_12h",
        "output_tokens",
        "audio_input_tokens",
        "audio_cached_tokens",
        "audio_output_tokens",
        "image_input_tokens",
        "image_cached_tokens",
        "image_output_tokens",
    )
    return max(0, int(sum(usage.get(field, 0.0) for field in fields)))


def preprocess_openai_image_generation_usage(
    *, model: str, usage: dict[str, Any]
) -> dict[str, float] | None:
    del model

    if not isinstance(usage, dict):
        return None

    out: dict[str, float] = {}
    input_details = usage.get("input_tokens_details")
    if not isinstance(input_details, dict):
        input_details = usage.get("input_token_details")
        if not isinstance(input_details, dict):
            input_details = None

    if input_details is not None:
        text_input = _to_float(input_details.get("text_tokens"))
        image_input = _to_float(input_details.get("image_tokens"))
        if text_input is not None and text_input > 0:
            out["input_tokens"] = text_input
        if image_input is not None and image_input > 0:
            out["image_input_tokens"] = image_input
    else:
        aggregate_input = _to_float(usage.get("input_tokens"))
        if aggregate_input is not None and aggregate_input > 0:
            out["input_tokens"] = aggregate_input

    output_details = usage.get("output_tokens_details")
    if not isinstance(output_details, dict):
        output_details = usage.get("output_token_details")
        if not isinstance(output_details, dict):
            output_details = None

    if output_details is not None:
        text_output = _to_float(output_details.get("text_tokens"))
        image_output = _to_float(output_details.get("image_tokens"))
        if text_output is not None and text_output > 0:
            out["output_tokens"] = text_output
        if image_output is not None and image_output > 0:
            out["image_output_tokens"] = image_output
    else:
        image_output = _to_float(usage.get("output_tokens"))
        if image_output is not None and image_output > 0:
            out["image_output_tokens"] = image_output

    total = _to_float(usage.get("total_tokens"))
    if total is not None and total > 0:
        out["total_tokens"] = total

    return out if len(out) > 0 else None


def add_usage_metrics(*, totals: dict[str, float], usage: dict[str, float]) -> None:
    for key, value in usage.items():
        totals[key] = float(totals.get(key, 0.0)) + float(value)


def _get_counter_meter(name: str):
    meter = _usage_meters.get(name)
    if meter is None:
        usage_meter = metrics.get_meter("meshagent.usage")
        meter = usage_meter.create_counter(name, "tokens")
        _usage_meters[name] = meter
    return meter


def track_otel_usage_metrics(
    *,
    model: str,
    provider: str,
    tokens: dict[str, float],
    annotations: dict[str, str] | None = None,
) -> None:
    attributes = {"model": model, "provider": provider}
    for name, value in (annotations or {}).items():
        attributes[f"annotation.{name}"] = value
    for token_name, total in tokens.items():
        meter = _get_counter_meter(token_name)
        meter.add(total, attributes)


# Backwards compatibility for older imports.
_preprocess_openai = preprocess_openai_usage
