"""Local preflight checks for configuration that would otherwise fail late."""

import math
import os
from collections.abc import Mapping


_ENVIRONMENT_VALUE = object()

_PLACEHOLDER_KEYS = {
    "your_google_api_key",
    "your_api_key",
    "replace_me",
    "changeme",
}


def validate_google_api_key(value=_ENVIRONMENT_VALUE):

    if value is _ENVIRONMENT_VALUE:
        key = os.getenv("GOOGLE_API_KEY")
    else:
        key = value

    if not isinstance(key, str) or not key.strip():
        raise ValueError("GOOGLE_API_KEY is missing or empty.")

    if key.strip().lower() in _PLACEHOLDER_KEYS:
        raise ValueError("GOOGLE_API_KEY contains a placeholder value.")


def _positive_integer(value, label):

    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{label} must be a positive integer.")


def validate_embedding_config(config):

    model = config.get("model")

    if not isinstance(model, str) or not model.strip():
        raise ValueError("GEMINI_EMBEDDING_MODEL is missing or empty.")

    _positive_integer(config.get("dimensions"), "Embedding dimensions")
    _positive_integer(config.get("batch_size"), "Embedding batch size")


def validate_generation_config(config):

    unsupported_options = {"include_sources", "streaming"}.intersection(config)
    if unsupported_options:
        names = ", ".join(sorted(unsupported_options))
        raise ValueError(
            f"Unsupported generation configuration option(s): {names}. "
            "Source inclusion is managed by context and citation components; "
            "streaming generation is not supported."
        )

    model = config.get("model")

    if not isinstance(model, str) or not model.strip():
        raise ValueError("GEMINI_MODEL is missing or empty.")

    temperature = config.get("temperature")

    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(temperature)
        or not 0 <= temperature <= 2
    ):
        raise ValueError(
            "Generation temperature must be a finite number from 0 to 2."
        )

    top_p = config.get("top_p")

    if (
        isinstance(top_p, bool)
        or not isinstance(top_p, (int, float))
        or not math.isfinite(top_p)
        or not 0 < top_p <= 1
    ):
        raise ValueError(
            "Generation top_p must be a finite number greater than 0 and at most 1."
        )

    for key, label in (
        ("max_output_tokens", "Maximum output tokens"),
        ("top_k", "Generation top_k"),
        ("max_context_chunks", "Maximum context chunks"),
        ("max_context_characters", "Maximum context characters"),
    ):
        _positive_integer(config.get(key), label)


def validate_evaluation_config(config):

    if not isinstance(config, Mapping):
        raise ValueError("Evaluation configuration must be a mapping.")

    if "enable_cost_tracking" in config:
        raise ValueError(
            "Cost tracking is unsupported; remove 'enable_cost_tracking' "
            "from evaluation configuration."
        )

    if "minimum_dataset_size" in config:
        _positive_integer(
            config["minimum_dataset_size"],
            "Evaluation minimum dataset size",
        )
