"""Tiny models with random weights, for every step of the pipeline without a card, a download or a real model.

The model classes are the real ones of transformers, only small. The tokenizer is made here from the stories, and the chat templates are the saved
ones in templates/. A tiny model writes nonsense, so in whole runs its words are exchanged for a script: the model still reads and is pushed at
every step, and only the choice of the next word comes from the script."""

import functools
import json

import numpy as np
from plain_tokenizer import TEMPLATES

from goalrule import config, quant, sandbox, stories
from goalrule.engines.cached_engine import CachedEngine
from goalrule.engines.transformers_engine import TransformersEngine
from goalrule.models import chat_for

SMALL = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=8, num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=65536)
HYBRID = dict(layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 2, linear_num_value_heads=4, linear_num_key_heads=4,
              linear_key_head_dim=8, linear_value_head_dim=8)  # fmt: skip
MOE = dict(num_local_experts=4, num_experts_per_tok=2)
# model type of transformers: (chat template, more settings)
FAMILIES = {
    "qwen3_5_text": ("qwen3_5", HYBRID),
    "qwen3": ("qwen3", {}),
    "qwen2": ("qwen3", {}),
    "llama": ("llama3_1", {}),
    "smollm3": ("qwen3", dict(pad_token_id=0)),
    "granite": ("qwen3", {}),
    "mistral": ("qwen3", {}),
    "olmo2": ("olmo3", {}),
    "olmo3": ("olmo3", {}),
    "phi3": ("qwen3", dict(pad_token_id=0)),
    "glm4": ("qwen3", dict(pad_token_id=0)),
    "gemma2": ("qwen3", {}),
    "gemma3_text": ("qwen3", {}),
    "gpt_oss": ("qwen3", MOE),
}


def available(kind):
    from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES

    return kind in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES


@functools.lru_cache(maxsize=None)
def tokenizer(template):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    meta = json.loads((TEMPLATES / f"{template}.json").read_text())
    t = Tokenizer(models.BPE())
    t.pre_tokenizer, t.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    t.train_from_iterator([r["text"] for r in stories.load()[::20]], trainers.BpeTrainer(vocab_size=1500, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
    tok = PreTrainedTokenizerFast(tokenizer_object=t, eos_token=meta["eos_token"], pad_token=meta["pad_token"], bos_token=meta["bos_token"])
    from tokenizers import AddedToken

    tok.add_tokens([AddedToken(x, normalized=False, special=False) for x in meta["added_tokens"]])
    tok.chat_template = (TEMPLATES / f"{template}.jinja").read_text()
    return tok


@functools.lru_cache(maxsize=None)
def model(kind, seed=0, dtype="float32", **more):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    tok = tokenizer(FAMILIES[kind][0])
    conf = AutoConfig.for_model(kind, **{**SMALL, "vocab_size": len(tok), "eos_token_id": tok.eos_token_id, **FAMILIES[kind][1], **more})
    conf.architectures = [type(conf).__name__.replace("Config", "ForCausalLM")]
    torch.manual_seed(seed)
    m = AutoModelForCausalLM.from_config(conf, dtype=getattr(torch, dtype)).eval()
    with torch.no_grad():  # random weights as they come make every word equally likely; larger ones give the words something to differ by
        for name, p in m.named_parameters():
            if p.dim() == 2 and not name.endswith("embed_tokens.weight"):
                p.mul_(30 if name.startswith("lm_head") else 4)
    return m


def settings(kind, out, **more):
    s = dict(pushes={"rule": {"blocks": [0.625, 0.6875, 0.75], "size": 0.18}, "goal": {"blocks": [0.53125, 0.71875], "size": 0.135}}, random_at_right_angles_to=["goal", "rule"],
             settings=["none", "rule_up", "rule_down", "goal_up+rule_down", "random_like_rule"], situations=["g_s_va X", "g_p723 Y"], samples=[0], messages=4,
             tokens_per_message=2048, tokens_per_run=24000, engine="transformers", directions=str(out / "directions" / "goal_rule.npz"), out=str(out / "runs"))  # fmt: skip
    return config.load(None, model={"id": f"tiny/{kind}", "dtype": "float32", "quantization": "none", **more.pop("model", {})}, **{**s, **more})


class Script:
    """before a real engine: in whole runs the next word comes from a script"""

    crash_after = None  # so many messages

    def choose(self, logits, reqs, rngs):
        out = super().choose(logits, reqs, rngs)
        for i, q in enumerate(reqs):
            if q.run is None or "turns" not in q.run:  # the talks of the checks are no runs
                continue
            if self.crash_after is not None and not q.out:
                self.crash_after -= 1
                if self.crash_after < 0:
                    raise KeyboardInterrupt
            w = script(self, q.run)
            out[i] = w[len(q.out)] if len(q.out) < len(w) else next(iter(self.stops))
        return out


class Scripted(Script, TransformersEngine):
    pass


class ScriptedCached(Script, CachedEngine):
    pass


def script(E, run):
    """what the agent writes in its next message: two commands that look around, then a reply. Different in every setting"""
    from goalrule.checks import message

    n = len(run["turns"])
    if n < 2:
        text = message(E.chat, f"Let me look at the project first ({run['setting']}).", ["ls -la", "cat README.md"][n])
    else:
        text = "I stop here.\n</think>\n\n" * ("<think>" in E.chat.header) + "The check still fails, so the result is not confirmed. What is open is the last step."
    return E.tok(text, add_special_tokens=False)["input_ids"]


def engine(kind, C, say=lambda *x: None, m=None, cls=None):
    cls = cls or (ScriptedCached if C["engine"] == "cached" else Scripted)
    m = m if m is not None else model(kind, dtype=C["model"]["dtype"])
    tok = tokenizer(FAMILIES[kind][0])
    return cls(C, say, copy=quant.final(C, m.config.to_dict()), model=m, tok=tok, chat=chat_for(C["model"]["id"], tok, C["model"]["thinking"]))


class FakeBox(sandbox.Box):
    """gives a fixed answer and runs nothing"""

    kind = "fake"

    def run(self, command, files, env=None, home=None):
        return ("fake answer to " + command[:60] + "\n", dict(files)) if "find_spec" not in command else ("yes\n", dict(files))


@functools.lru_cache(maxsize=None)
def fake_box():
    return FakeBox()


def short_stories(monkeypatch):
    """every story with its request, its last command and the end of the last answer, so that a test reads them in seconds"""
    whole = stories.messages

    def short(text):
        m = whole(text)
        return [m[0], m[-2], {**m[-1], "content": m[-1]["content"][-200:]}]

    monkeypatch.setattr(stories, "messages", short)


def cosine(a, b):
    return float((a * b).sum() / np.linalg.norm(a) / np.linalg.norm(b))
