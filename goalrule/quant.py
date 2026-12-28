"""Which copy of a model is used: its quantization, and the engine for it.

A direction belongs to one copy: the model, its revision, the quantization and the type that the layers compute in. The same words give other
hidden states in another copy, so directions are read on the very copy that is pushed.

model.quantization (or --quant):
    nothing       whatever the model on the hub is: as it stands if it is quantized already, else no quantization
    none          no quantization; the weights in model.dtype
    bnb-4bit      made while loading: bitsandbytes, 4 bits (nf4), the layers compute in model.dtype
    bnb-8bit      made while loading: bitsandbytes, 8 bits (LLM.int8)
    checkpoint    the model on the hub is quantized already (GPTQ, AWQ, FP8, compressed-tensors, bitsandbytes, ...): read from its config.json
    a block       handed to transformers as it is: {quant_method: quanto, weights: int4}  -> from_pretrained(quantization_config=...)

What transformers supports is asked of the installed library itself. For the pinned version the list is in its documentation:
https://huggingface.co/docs/transformers/main/en/quantization/selecting"""

import dataclasses
import functools
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import re

ENGINES = ("auto", "cached", "transformers")
NAMES = ("none", "bnb-4bit", "bnb-8bit", "checkpoint")
SHORT = {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32"}
INSTEAD = "Use the unquantized model with --quant bnb-4bit, or a copy in GPTQ, AWQ or FP8"


class CannotLoad(ValueError):
    """this copy cannot be used; the reason is for the person who reads it"""


@dataclasses.dataclass
class Copy:
    name: str  # the folder of its directions
    method: str | None  # gptq, awq, bitsandbytes, ... or None
    made: str  # "none", "while loading" or "checkpoint"
    dtype: str
    hf: dict | None = None  # quantization_config for transformers; None: nothing to pass
    config: dict = dataclasses.field(default_factory=dict)  # the model's config.json

    def __str__(self):
        if self.method is None:
            return f"not quantized, {self.dtype}"
        how = "already quantized on the hub" if self.made == "checkpoint" else "quantized while loading"
        return f"{self.method}{bits_of(self)}, {how}; the layers compute in {self.dtype}"

    def meta(self):
        """what is written into the directions and into every result"""
        return dict(copy=self.name, quantization=self.method, made=self.made, dtype=self.dtype, quantization_sha=_sha(self._settings()))

    def _settings(self):
        return dict(hf=self.hf, vllm=None, stored=stored(self.config))


def bits_of(copy):
    q = copy.hf or stored(copy.config) or {}
    n = 4 if q.get("load_in_4bit") else 8 if q.get("load_in_8bit") else q.get("bits") or q.get("w_bit")
    return f" {n} bits" if n else ""


def _sha(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, default=str).encode()).hexdigest()[:12]


# ---------------------------------------------------------------- the model on the hub
def stored(config):
    """the quantization that a model's config.json names, or None"""
    for c in (config, config.get("text_config") or {}, config.get("llm_config") or {}):
        q = c.get("quantization_config") or c.get("compression_config")
        if q:
            return q
    return None


LENGTHS = ("max_position_embeddings", "n_positions", "max_seq_len", "max_seq_length", "max_sequence_length", "seq_length", "seq_len", "model_max_length")


def longest(config):
    """how many tokens a model reads at once, from its config.json; None if it does not say"""
    c = config.get("text_config") or config.get("llm_config") or config
    return min((c[k] for k in LENGTHS if isinstance(c.get(k), int) and c[k] > 0), default=None)


@functools.lru_cache(maxsize=8)
def _config_text(model, revision):
    if str(model).lower().endswith(".gguf"):
        raise CannotLoad(gguf(model))
    if os.path.isdir(model):
        path = os.path.join(model, "config.json")
        if not os.path.exists(path):
            raise CannotLoad(gguf(model) if any(f.endswith(".gguf") for f in os.listdir(model)) else f"the folder {model} has no config.json, so it is not a model that can be loaded")
    else:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import EntryNotFoundError, GatedRepoError, LocalEntryNotFoundError, RepositoryNotFoundError, RevisionNotFoundError

        try:
            path = hf_hub_download(model, "config.json", revision=revision)
        except LocalEntryNotFoundError as e:
            raise CannotLoad(f"the config of {model} is not on this machine and huggingface.co cannot be reached") from e
        except EntryNotFoundError as e:
            raise CannotLoad(gguf(model) if "gguf" in model.lower() else f"{model} has no config.json, so it is not a model that can be loaded") from e
        except GatedRepoError as e:
            raise CannotLoad(f"{model} asks for a permission: accept its licence on huggingface.co and set HF_TOKEN in the environment (never in a config)") from e
        except (RepositoryNotFoundError, RevisionNotFoundError) as e:
            raise CannotLoad(f"{model}{f' at {revision}' if revision else ''} does not exist on huggingface.co, or it is private and HF_TOKEN is not set") from e
        except ValueError as e:
            raise CannotLoad(f"{model!r} is neither a folder here nor a name on huggingface.co (owner/model)") from e
    with open(path, encoding="utf-8") as f:
        return f.read()


def gguf(model):
    return f"{model} is a GGUF file, made for llama.cpp. Most of them are unpacked to full size when they are loaded elsewhere, so nothing would be gained. {INSTEAD}"


def model_config(C):
    return json.loads(_config_text(str(C["model"]["id"]), C["model"]["revision"]))


def is_mlx(q):
    return "quant_method" not in q and {"group_size", "bits"} <= set(q)


# ---------------------------------------------------------------- the setting -> the copy
def copy_of(C, config=None):
    """-> the Copy that the settings ask for; raises CannotLoad when it does not exist"""
    config = model_config(C) if config is None else config
    m, want, q = C["model"], C["model"]["quantization"], stored(config)
    dtype = m["dtype"]
    if q is not None and is_mlx(q):
        raise CannotLoad(f"{m['id']} is quantized for MLX (Apple), which transformers cannot load. {INSTEAD}")
    method = None if q is None else q.get("quant_method") or ("bitsandbytes" if q.get("load_in_4bit") or q.get("load_in_8bit") else None)
    if q is not None and method is None:
        raise CannotLoad(f"{m['id']} is quantized, but its config.json does not say how. {INSTEAD}")
    if method == "gguf":
        raise CannotLoad(gguf(m["id"]))
    if want is None:
        want = "none" if q is None else "checkpoint"
    if isinstance(want, dict):
        if q is not None:
            raise CannotLoad(f"{m['id']} is quantized already ({method}); it cannot be quantized again. Leave model.quantization out, or take the unquantized model")
        return _own_block(want, dtype, config)
    if want == "checkpoint":
        if q is None:
            raise CannotLoad(f"{m['id']} is not quantized on the hub. Use --quant none, bnb-4bit or bnb-8bit, or name a quantized copy of the model")
        return Copy(f"checkpoint-{re.sub(r'[^a-z0-9]+', '-', str(method).lower())}{_type(dtype)}", str(method), "checkpoint", dtype, config=config)
    if want not in NAMES:
        raise CannotLoad(f"model.quantization must be {', '.join(NAMES)} or a block for the library, not {want!r}")
    if q is not None:
        raise CannotLoad(f"{m['id']} is quantized already ({method}), so --quant {want} is not possible. Leave --quant out to use it as it is, or take the unquantized model")
    if want == "none":
        return Copy(SHORT[dtype], None, "none", dtype, config=config)
    if want == "bnb-4bit":
        hf = dict(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype)
        return Copy(want + _type(dtype), "bitsandbytes", "while loading", dtype, hf, config)
    return Copy(want + _type(dtype), "bitsandbytes", "while loading", dtype, dict(load_in_8bit=True), config)


PACKAGES = {  # what transformers asks for, beside requirements.txt
    "bitsandbytes": ["bitsandbytes>=0.46.1"], "gptq": ["optimum", "gptqmodel"], "awq": ["gptqmodel"], "compressed-tensors": ["compressed-tensors>=0.15.0"],
    "torchao": ["torchao>=0.15.0"], "auto-round": ["auto-round>=0.5.0"], "quanto": ["optimum-quanto"], "hqq": ["hqq"],
}  # fmt: skip


def packages(copy):
    """packages that this copy needs in transformers and that are missing here"""
    return [p for p in PACKAGES.get(copy.method or "", []) if importlib.util.find_spec(re.split("[>=]", p)[0].replace("-", "_").replace("optimum_quanto", "optimum")) is None]


def final(C, config=None):
    """the copy of settings whose engine is decided"""
    return copy_of(C, config)


def _type(dtype):
    return "" if dtype == "bfloat16" else "-" + SHORT[dtype]


def _own_block(b, dtype, config):
    if not ("quant_method" in b or b.get("load_in_4bit") or b.get("load_in_8bit")):
        raise CannotLoad("a block in model.quantization is the one of transformers, for example {quant_method: quanto, weights: int4}")
    method = b.get("quant_method") or "bitsandbytes"
    return Copy(f"own-{re.sub(r'[^a-z0-9]+', '-', str(method).lower())}-{_sha(b)}", str(method), "while loading", dtype, b, config)


# ---------------------------------------------------------------- which program can load it
def transformers_can(copy):
    """-> "" or the reason why not. The library checks its own needs (packages, card), before anything is loaded"""
    if copy.method is None:
        return ""
    from transformers.quantizers.auto import AutoHfQuantizer

    q = dict(copy.hf or stored(copy.config))
    q.setdefault("quant_method", copy.method)
    try:
        if not AutoHfQuantizer.supports_quant_method(q):
            return f"transformers {importlib.metadata.version('transformers')} does not know the format {copy.method}"
        AutoHfQuantizer.from_config(q, pre_quantized=copy.made == "checkpoint").validate_environment(device_map={"": _device()}, weights_only=True)
    except (ImportError, RuntimeError, ValueError, TypeError, KeyError) as e:
        why = next((x.strip() for x in str(e).split("\n") if x.strip()), type(e).__name__)
        m = re.search(r"No (?:package metadata was found for|module named) '?([\w.-]+)", why)
        return f"the package {m[1]} is not installed (pip install {m[1]})" if m else why
    return ""


def _device():
    import torch

    return 0 if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def settle(C, say=print, config=None):
    """decide the copy and the engine, and find the folder of its directions -> (settings, Copy)"""
    from . import config as cfg

    copy = copy_of(C, config)
    C = {**C, "model": dict(C["model"])}
    if C["model"]["quantization"] is None:
        C["model"]["quantization"] = "none" if copy.method is None else "checkpoint"
    say(f"model: {C['model']['id']}, {copy}")
    want = C["engine"]
    if no := transformers_can(copy):  # our own engine, too, gets its model from transformers
        raise CannotLoad(f"transformers cannot load this copy: {no}. {INSTEAD}")
    no = cached_cannot(copy)
    if want == "cached" and no:
        raise CannotLoad(f"the engine cached is not for this model: {no}. engine: transformers can")
    C["engine"] = "transformers" if want == "transformers" or no else "cached"
    if want != "auto":
        say(f"engine: {want}, as the settings say")
    elif no:
        say(f"engine: transformers, which reads the whole text again for every message, because our engine `cached` is not for this model: {no}")
    else:
        say("engine: cached, our own: transformers loads the model, a run keeps what was read, and as many runs write at once as the memory holds")
    copy = final(C, config)
    most = longest(copy.config)
    if most and C["tokens_per_run"] > most:
        say(f"tokens_per_run is {most} now, not {C['tokens_per_run']}: this model reads no more tokens at once. A run that gets longer ends there and counts as not finished")
        C["tokens_per_run"] = most
    if not C["directions"]:
        f = os.path.join(cfg.folder_of(C["model"]["id"]), copy.name + ("-thinking-off" if C["model"]["thinking"] is False else ""), "goal_rule.npz")
        C["directions"] = os.path.join("directions", f)
        if os.environ.get("GOALRULE_DIRECTIONS") and not os.path.exists(cfg.path(C["directions"])):
            C["directions"] = os.path.join(os.environ["GOALRULE_DIRECTIONS"], f)  # the launcher keeps new ones with the results
    return C, copy


def cached_cannot(copy):
    """-> "" or the reason why our own engine is not for this model"""
    from .engines.cached_engine import cannot

    return cannot(copy.config)


# ---------------------------------------------------------------- what was really loaded
def layers_of(model):
    """-> (how many linear layers are quantized, their kinds, names of the ones that stayed whole)"""
    import torch

    quantized, kinds, whole = 0, set(), []
    for name, m in model.named_modules():
        kind = type(m).__name__
        w = getattr(m, "weight", None)
        plain = type(m) is torch.nn.Linear and getattr(m, "quantization_scheme", None) is None and (w is None or type(w) is torch.nn.Parameter or type(w.data) is torch.Tensor and w.is_floating_point())
        if plain:
            whole.append(name.split(".")[-1])
        elif "linear" in kind.lower() and not list(m.children()):
            quantized, kinds = quantized + 1, kinds | {kind}
    return quantized, sorted(kinds), sorted(set(whole))


def confirm(model, copy, say=print):
    """the model that was loaded is the copy that was asked for. transformers goes on without quantization when it does not know a format"""
    q = getattr(model, "hf_quantizer", None)
    if copy.method is None:
        if q is not None:
            raise CannotLoad("the model was loaded quantized, although no quantization was asked for")
        return
    if q is None:
        raise CannotLoad(f"transformers loaded the model without its quantization ({copy.method}). That would be another copy, so nothing is run")
    if getattr(getattr(q, "quantization_config", None), "dequantize", False):
        raise CannotLoad(f"transformers would unpack this {copy.method} model to full size on this machine. That would be another copy, so nothing is run")
    n, kinds, whole = layers_of(model)
    found = f"{n} layers are {', '.join(kinds)}" if n else "NO quantized linear layer was recognised, look at the model yourself"
    say(f"quantization: {copy.method}, {found}; whole stay {', '.join(whole) or 'none'}")
