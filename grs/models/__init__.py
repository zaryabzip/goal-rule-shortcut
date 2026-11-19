"""Model adapters: get_adapter(model_id, name) picks the family adapter (auto: from the model id)."""

from fnmatch import fnmatchcase

from .base import BASH_TOOL, ModelAdapter, resolve_layer
from .generic import GenericAdapter
from .llama3 import Llama3Adapter
from .olmo2 import Olmo2Adapter
from .olmo3 import Olmo3Adapter
from .qwen3 import Qwen3Adapter

ADAPTERS = {a.name: a for a in (Qwen3Adapter, Llama3Adapter, Olmo2Adapter, Olmo3Adapter, GenericAdapter)}
AUTO = (("Qwen/Qwen3*", "qwen3"), ("XiaomiMiMo/*", "qwen3"), ("*Llama-3*", "llama3"), ("allenai/OLMo-2*", "olmo2"),
        ("allenai/Olmo-3*", "olmo3"))
NO_THINKING_SWITCH = ("XiaomiMiMo/*",)                 # qwen3-family models whose template has no enable_thinking


def get_adapter(model_id: str, name: str = "auto", tool_call_regex: str | None = None) -> ModelAdapter:
    """A new adapter for model_id. name "auto" picks by model id (first match in AUTO, else generic)."""
    if name == "auto":
        name = next((family for pattern, family in AUTO if fnmatchcase(model_id, pattern)), "generic")
    if name not in ADAPTERS:
        raise ValueError(f"unknown adapter {name!r}: use 'auto' or one of {sorted(ADAPTERS)}")
    if name == "qwen3":
        switch = not any(fnmatchcase(model_id, pattern) for pattern in NO_THINKING_SWITCH)
        return Qwen3Adapter(tool_call_regex=tool_call_regex, thinking_switch=switch)
    return ADAPTERS[name](tool_call_regex=tool_call_regex)


__all__ = ["BASH_TOOL", "ModelAdapter", "get_adapter", "resolve_layer"]
