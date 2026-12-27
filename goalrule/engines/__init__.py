"""The programs that write the agent's messages. All add a push at the same place, the output of a decoder block, on the marked tokens, and all are
asked through the same small face (base.py):

cached        our own, and the usual one: transformers loads the model, and every run keeps what the model has read
transformers  the plain way: the whole text is read again for every message. For models that `cached` does not know
vllm          vLLM 0.34.0, which wrote the published runs. Only when it is asked for by name"""


def open_engine(C, say=print, **more):
    """the engine of a config, with its model loaded"""
    if C["engine"] == "vllm":
        from .vllm_engine import VllmEngine

        return VllmEngine(C, say, **more)
    if C["engine"] == "cached":
        from .cached_engine import CachedEngine

        return CachedEngine(C, say, **more)
    from .transformers_engine import TransformersEngine

    return TransformersEngine(C, say, **more)
