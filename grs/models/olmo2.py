"""OLMo 2 adapter (allenai/OLMo-2*): the generic adapter under its own name. Untested until smoke test (Task 12).

The allenai/OLMo-2-1124-7B-Instruct chat template ignores tools and tool calls, so prompt building raises
ValueError("chat template ignores tools"): OLMo 2 cannot do own runs with its own template. No manual tool prompt is
added here. For own runs use OLMo 3 (allenai/Olmo-3*, the olmo3 adapter), whose template supports tools.
"""

from .generic import GenericAdapter


class Olmo2Adapter(GenericAdapter):
    name = "olmo2"
