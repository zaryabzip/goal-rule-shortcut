"""What the engines have in common: a request, finding the decoder blocks of a model, and the settings for drawing words."""

import dataclasses
import os

import numpy as np


@dataclasses.dataclass(eq=False)  # two runs with the same text are two requests; compared field by field they would stop the program
class Request:
    """one message to write. marks: for each token of ids, is it pushed? Every new token is pushed when there is a push"""

    ids: list
    marks: np.ndarray
    vec: dict  # {block: vector}; empty: no push
    seed: int
    most: int  # new tokens at most
    run: dict | None = None
    out: list = dataclasses.field(default_factory=list)  # the new tokens, without the one that ends the message
    ended: bool = False  # the model ended the message itself
    pushed: int = 0  # tokens that got the push

    def __post_init__(self):
        assert len(self.ids) == len(self.marks) > 0 and self.most > 0


class NotEnoughMemory(RuntimeError):
    pass


def text_config(config):
    """the part of a model's config that describes the language model"""
    get = getattr(config, "get_text_config", None)
    return get() if get else getattr(config, "text_config", None) or config


def ropes(config):
    """how the places of the tokens are counted: the names of the ropes in a model's config. longrope and dynamic change for all tokens of a text
    when it gets longer than `original_max_position_embeddings`"""
    return {x[k] for x in _rope_blocks(config) for k in ("rope_type", "type") if isinstance(x.get(k), str)}


def turning(config):
    """the length of a text beyond which a model with longrope counts all its tokens in another way; None for every other model"""
    if "longrope" not in ropes(config):
        return None
    found = {x["original_max_position_embeddings"] for x in _rope_blocks(config) if x.get("original_max_position_embeddings")}
    found = found or {getattr(config, "original_max_position_embeddings", None)}
    if len(found) != 1 or None in found:
        raise ValueError(f"the places of this model turn at a length that its config does not say clearly ({sorted(map(str, found))}), so its runs would be wrong")
    return int(found.pop())


def _rope_blocks(config):
    """the settings of the ropes; some models have one for each kind of block"""
    out, todo = [], [getattr(config, k, None) for k in ("rope_parameters", "rope_scaling")]
    while todo:
        x = todo.pop()
        if isinstance(x, dict):
            out.append(x)
            todo += x.values()
    return out


def find_blocks(model, config=None):
    """-> (the decoder blocks in order, their name). A model may hold other stacks (pictures, sound); those are passed over"""
    c = text_config(config if config is not None else model.config)
    n = c.num_hidden_layers
    found = []
    for name, m in model.named_modules():
        parts = name.lower().split(".")
        if type(m).__name__.endswith("ModuleList") and len(m) == n and parts[-1] in ("layers", "h", "blocks"):
            if not any(w in p for p in parts for w in ("vision", "visual", "audio", "image", "encoder", "mtp")):
                found.append((name, m))
    if len(found) != 1:
        raise ValueError(f"the decoder blocks of {type(model).__name__} were not found: {[x for x, _ in found] or 'no list'} with {n} blocks")
    return list(found[0][1]), found[0][0]


def hidden(out):
    """what the push is added to: the states in the output of a block (some blocks return them as the first of several things)"""
    return out[0] if isinstance(out, tuple) else out


def entering(args, kwargs, width):
    """the states that a block gets, wherever they stand among its arguments"""
    import torch

    for x in (kwargs.get("hidden_states"), *args, *kwargs.values()):
        if isinstance(x, torch.Tensor) and x.is_floating_point() and x.shape[-1] == width:
            return x
    raise ValueError("a decoder block that takes no hidden states")


def sampling_of(C, generation_config=None):
    """-> dict(temperature, top_p, top_k, min_p, presence_penalty, repetition_penalty)"""
    s = dict(temperature=1.0, top_p=1.0, top_k=0, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0)
    if C["sampling"] == "model":
        g = generation_config
        for k in ("temperature", "top_p", "top_k", "min_p", "repetition_penalty"):
            v = getattr(g, k, None) if g is not None else None
            if v is not None:
                s[k] = v
    else:
        s.update({k: v for k, v in C["sampling"].items() if v is not None})
    s["top_k"] = max(0, int(s["top_k"]))
    if not (s["temperature"] >= 0 and 0 < s["top_p"] <= 1 and 0 <= s["min_p"] < 1 and s["repetition_penalty"] > 0):
        raise ValueError(f"impossible sampling settings: {s}")
    return s


def load_tokenizer(C):
    """-> (tokenizer, Chat). Python code that comes with a model is not run, unless the config allows it"""
    from transformers import AutoTokenizer

    from ..models import chat_for

    m = C["model"]
    try:
        tok = AutoTokenizer.from_pretrained(m["id"], revision=m["revision"], trust_remote_code=bool(m["trust_remote_code"]))
        if "MistralCommon" in type(tok).__name__:  # where Mistral's own package is installed. It cannot say where a token stands in the text, and we have to know that
            from transformers import PreTrainedTokenizerFast

            tok = PreTrainedTokenizerFast.from_pretrained(m["id"], revision=m["revision"])
    except (OSError, ValueError, ImportError) as e:
        raise ValueError(f"the tokenizer of {m['id']} cannot be loaded: {first_line(e)}{hint(e)}") from e
    return tok, chat_for(m["id"], tok, m["thinking"], m["tool_call_regex"])


def first_line(e):
    return next((x.strip() for x in str(e).split("\n") if x.strip()), type(e).__name__)


def hint(e):
    t = str(e).lower()
    if "bitsandbytes" in t and "requires" in t or "pip install" in t:
        return ""
    if "gated" in t or "401" in t or "403" in t or "restricted" in t:
        return ". The model needs a permission: accept its licence on huggingface.co and set HF_TOKEN in the environment (never in a config)"
    if "trust_remote_code" in t:
        return ". This model brings its own Python code. Only if you trust it: model.trust_remote_code: true"
    if "does not recognize this architecture" in t or "model type" in t:
        return ". The installed transformers does not know this model: see requirements.txt"
    return ""


def versions():
    """package versions, written into every result"""
    import importlib.metadata as md
    import platform

    out = {"python": platform.python_version()}
    for p in ("torch", "transformers", "tokenizers", "numpy", "accelerate", "bitsandbytes", "gptqmodel", "optimum", "compressed-tensors", "torchao"):
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            pass
    return out


def revision_of(C, config=None):
    """the exact version of the model that was loaded, or None for a folder"""
    return getattr(config, "_commit_hash", None) or C["model"]["revision"] or (None if os.path.isdir(str(C["model"]["id"])) else "unknown")
