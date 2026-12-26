"""The programs that write the agent's messages: transformers (every model, one copy of the usual code) and vLLM (faster). Both add a push at
the same place, the output of a decoder block, on the marked tokens, and both are asked through the same small face (base.py)."""


def open_engine(C, say=print, **more):
    """the engine of a config, with its model loaded"""
    if C["engine"] == "vllm":
        from .vllm_engine import VllmEngine

        return VllmEngine(C, say, **more)
    from .transformers_engine import TransformersEngine

    return TransformersEngine(C, say, **more)
