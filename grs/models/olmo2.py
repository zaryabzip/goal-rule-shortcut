"""OLMo 2 adapter (allenai/OLMo-2*): the generic adapter under its own name. Untested until smoke test (Task 12).

The allenai/OLMo-2-1124-7B-Instruct chat template ignores tools and tool calls, so prompt building raises
ValueError("chat template ignores tools"): OLMo 2 cannot do own runs with its own template. No manual tool prompt is
added here; supporting it (a tool-aware template) is a decision for the user.
"""

from .generic import GenericAdapter


class Olmo2Adapter(GenericAdapter):
    name = "olmo2"
