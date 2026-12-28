"""The room on a small card: a tiny model of the build of Ministral 3 (text and pictures), saved with the names of the real file, loaded, and made smaller"""

import copy
import json
import os

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText

from goalrule import pipeline, quant
from goalrule.engines import memory
from goalrule.engines.cached_engine import CachedEngine, cannot

ROPE = {"beta_fast": 32.0, "beta_slow": 1.0, "factor": 16.0, "llama_4_scaling_beta": 0.1, "mscale": 1.0, "mscale_all_dim": 1.0, "original_max_position_embeddings": 64, "rope_theta": 1e6, "rope_type": "yarn", "type": "yarn"}


def config(**more):
    text = dict(model_type="ministral3", hidden_size=64, intermediate_size=128, num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2, head_dim=16, vocab_size=512,
                max_position_embeddings=1024, rope_parameters=ROPE, sliding_window=None)  # fmt: skip
    see = dict(model_type="pixtral", hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2, head_dim=16, image_size=56, patch_size=14)
    return AutoConfig.for_model("mistral3", text_config=text, vision_config=see, **more)


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    """as the real file: the names of its tensors, a head of its own, and a config that does not say so"""
    d = str(tmp_path_factory.mktemp("ministral"))
    torch.manual_seed(1)
    c = config(tie_word_embeddings=False)
    m = AutoModelForImageTextToText.from_config(c, dtype=torch.float32)
    assert m.get_output_embeddings().weight is not m.get_input_embeddings().weight
    m.save_pretrained(d)
    f = os.path.join(d, "model.safetensors")
    t = load_file(f)
    if not any(k.startswith("language_model.model.") for k in t):
        t = {("language_model.lm_head.weight" if k == "lm_head.weight" else k.replace("model.language_model.", "language_model.model.").replace("model.vision_tower", "vision_tower").replace("model.multi_modal", "multi_modal")): v for k, v in t.items()}
    assert {k.split(".")[0] for k in t} == {"language_model", "vision_tower", "multi_modal_projector"} and "language_model.lm_head.weight" in t
    save_file(t, f, {"format": "pt"})
    p = os.path.join(d, "config.json")
    j = json.load(open(p))
    j.pop("tie_word_embeddings", None)
    j["text_config"].pop("tie_word_embeddings", None)
    json.dump(j, open(p, "w"))
    return d, t


def test_the_head_of_the_file_is_the_one_that_is_used(folder):
    d, t = folder
    m = memory.auto_class(folder[0]).from_pretrained(d, dtype=torch.float32)
    names = memory.names_in_file(d)
    assert set(names) == set(t) and memory.wrong_head(m, names) == ""
    assert torch.equal(m.get_output_embeddings().weight, t["language_model.lm_head.weight"]) and torch.equal(m.get_input_embeddings().weight, t["language_model.model.embed_tokens.weight"])
    bad = copy.deepcopy(m)
    bad.lm_head.weight = bad.get_input_embeddings().weight
    assert "not the one of its file" in memory.wrong_head(bad, names) and "at random" in memory.wrong_head(m, {k: v for k, v in names.items() if "lm_head" not in k})
    assert "table of its own" in memory.wrong_head(bad, {**names, "language_model.lm_head.weight": None})


@pytest.mark.parametrize("dev", ["cpu", *(["mps"] if torch.backends.mps.is_available() else [])])
def test_less_on_the_card_and_the_same_numbers(folder, dev):
    m = memory.auto_class(folder[0]).from_pretrained(folder[0], dtype=torch.float32).to(dev).eval()
    ids = torch.randint(0, 512, (2, 150), device=dev)
    with torch.no_grad():
        want = m(input_ids=ids).logits
        before = memory.size(m)
        gone = memory.only_text(m)
        assert gone > 0 and memory.size(m) == before - gone and m.model.vision_tower is None
        assert memory.table_aside(m, dev) == 512 * 64 * 4 and m.get_input_embeddings().weight.device.type == "cpu"
        got = m(input_ids=ids).logits
    assert got.device.type == dev and torch.equal(got, want)


def test_the_size_is_counted_without_what_is_taken_out(folder):
    d, t = folder
    C = {"model": {"id": d, "revision": None, "quantization": "none", "dtype": "bfloat16"}}
    c = quant.final(C, json.load(open(os.path.join(d, "config.json"))))
    text = sum(x.numel() for k, x in t.items() if k.startswith("language_model"))
    assert pipeline.weights(C, c) == 2 * text and pipeline.weights(C, c, small=True) == 2 * (text - 512 * 64)
    assert pipeline.kept(c) == 2 * 2 * 16 * 2 * 6


def test_the_class_is_found(folder, tmp_path):
    assert memory.auto_class(folder[0]) is AutoModelForImageTextToText
    AutoConfig.for_model("granite").save_pretrained(tmp_path)
    assert memory.auto_class(str(tmp_path)) is AutoModelForCausalLM


def test_our_engine_takes_this_build():
    assert cannot(config()) == "" and issubclass(CachedEngine, object)


def test_runs_of_different_lengths_together_see_what_each_sees_alone(folder):
    """the scaling for long texts starts at 64 tokens here, at 16,384 in the real model: every run has to get the one of its own places"""
    from goalrule import config as conf
    from goalrule.engines.base import Request

    C = conf.load(None, model={"id": folder[0], "dtype": "float32", "quantization": "none"}, engine="cached", out=folder[0] + "/out", directions=folder[0] + "/x.npz", pushes={}, settings=["none"])
    m = memory.auto_class(folder[0]).from_pretrained(folder[0], dtype=torch.float32).eval()

    class Tok:
        pad_token_id, eos_token_id = 0, None

        def __len__(self):
            return 512

    class Talk:
        stops, think, format = {511: "</s>"}, True, "mistral"

    E = CachedEngine(C, lambda *x: None, copy=quant.final(C, m.config.to_dict()), model=m, tok=Tok(), chat=Talk())
    g = torch.Generator().manual_seed(4)
    seen, reqs = {}, [Request(torch.randint(1, 500, (n,), generator=g).tolist(), torch.zeros(n, dtype=torch.bool).numpy(), {}, n, 12) for n in (40, 90, 300, 700)]

    class Work:
        todo = list(reqs)

        def next(self):
            return self.todo.pop(0) if self.todo else None

        def done(self, q):
            pass

        def over(self):
            return True

        def wait(self):
            pass

    E.watch = lambda q, x: seen.setdefault(id(q), []).append(torch.as_tensor(x).clone())
    E.serve(Work())
    assert E.stat["most"] == 4
    for q in reqs:
        ids = torch.tensor([q.ids + q.out])
        with torch.no_grad():
            want = m(input_ids=ids).logits[0, len(q.ids) - 1 :]
        got = torch.stack(seen[id(q)]).reshape(len(seen[id(q)]), -1)
        n = min(len(got), len(want))
        assert n >= 5 and torch.allclose(got[:n], want[:n].to(got.dtype), atol=1e-5), (len(q.ids), float((got[:n] - want[:n]).abs().max()))
    m.config.text_config.rope_parameters["llama_4_scaling_beta"] = 0.0  # would this test see a wrong scaling?
    with torch.no_grad():
        assert float((m(input_ids=ids).logits[0, len(q.ids) - 1 :][:n] - want[:n]).abs().max()) > 1e-3
