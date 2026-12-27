"""Which copy of a model is used, which program loads it, and what is refused. No model and no library for quantization is needed here."""

import importlib.util
import json

import pytest

from goalrule import config, quant

PLAIN = {"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3"}
VLLM = dict(methods={"awq", "gptq", "fp8", "compressed-tensors", "inc", "fp8_per_tensor"}, models={"Qwen3ForCausalLM"}, bnb=False)


def stored(**q):
    return {**PLAIN, "quantization_config": q}


GPTQ, AWQ, FP8 = stored(quant_method="gptq", bits=4), stored(quant_method="awq", bits=4), stored(quant_method="fp8")


def settings(quantization=None, engine="auto", **more):
    return config.load(None, model=dict(id="owner/model", quantization=quantization, **more), engine=engine)


def settle(q, conf, engine="auto", facts=VLLM, can="", monkeypatch=None, **more):
    said = []
    if monkeypatch is not None:
        monkeypatch.setattr(quant, "transformers_can", lambda copy: can)
    C, copy = quant.settle(settings(q, engine, **more), lambda *x: said.append(" ".join(map(str, x))), conf, facts)
    return C, copy, "\n".join(said)


def test_what_the_libraries_get():
    c = quant.copy_of(settings("bnb-4bit"), PLAIN)
    assert c.hf == dict(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype="bfloat16") and c.name == "bnb-4bit" and c.vllm == {"quantization": "bitsandbytes"}
    c = quant.copy_of(settings("bnb-8bit"), PLAIN)
    assert c.hf == dict(load_in_8bit=True) and c.vllm is None
    c = quant.copy_of(settings("none"), PLAIN)
    assert c.hf is None and c.vllm == {} and c.name == "bf16" and c.meta()["quantization"] is None
    assert quant.copy_of(settings("bnb-4bit", dtype="float16"), PLAIN).name == "bnb-4bit-fp16"


def test_transformers_reads_these_arguments_as_nf4_in_bf16():
    import torch
    import transformers

    if transformers.__version__ < "5":
        pytest.importorskip("bitsandbytes", reason="transformers 4 asks for the installed version of bitsandbytes here")
    from transformers.quantizers.auto import AutoQuantizationConfig

    q = AutoQuantizationConfig.from_dict(dict(quant.copy_of(settings("bnb-4bit"), PLAIN).hf))
    assert q.load_in_4bit and q.bnb_4bit_quant_type == "nf4" and q.bnb_4bit_compute_dtype is torch.bfloat16
    q = AutoQuantizationConfig.from_dict(dict(quant.copy_of(settings("bnb-8bit"), PLAIN).hf))
    assert q.load_in_8bit and not q.load_in_4bit


def test_a_quantized_model_is_found_by_itself(monkeypatch):
    for conf, name in ((GPTQ, "checkpoint-gptq"), (AWQ, "checkpoint-awq"), (FP8, "checkpoint-fp8"), (stored(load_in_4bit=True, quant_method="bitsandbytes"), "checkpoint-bitsandbytes")):
        for q in (None, "checkpoint"):
            C, copy, said = settle(q, conf, monkeypatch=monkeypatch)
            assert copy.name == name and copy.hf is None and copy.vllm == {} and C["model"]["quantization"] == "checkpoint", (q, copy)
            assert C["directions"] == f"directions/model/{name}/goal_rule.npz" and "already quantized on the hub" in said
    inner = {**PLAIN, "text_config": {"quantization_config": {"quant_method": "awq"}}}
    assert quant.copy_of(settings(), inner).name == "checkpoint-awq"
    assert quant.copy_of(settings(), PLAIN).name == "bf16"


def test_the_block_of_a_library_is_taken_as_it_is():
    q = {"quant_method": "quanto", "weights": "int4"}
    assert quant.copy_of(settings(q), PLAIN).hf == q == quant.copy_of(settings({"transformers": q}), PLAIN).hf
    assert quant.copy_of(settings(q), PLAIN).name == quant.copy_of(settings({"transformers": q}), PLAIN).name
    c = quant.copy_of(settings({"quantization": "fp8_per_tensor"}), PLAIN)
    assert c.vllm == {"quantization": "fp8_per_tensor"} and c.hf is None and c.only_vllm
    assert quant.copy_of(settings({"load_in_4bit": True}), PLAIN).method == "bitsandbytes"
    with pytest.raises(quant.CannotLoad, match="the one of transformers, .quant_method"):
        quant.copy_of(settings({"bits": 4}), PLAIN)


def test_a_model_that_reads_fewer_tokens(monkeypatch):
    for conf, most in (({**PLAIN, "max_position_embeddings": 40960}, 40960), ({"model_type": "gemma3", "text_config": {"max_position_embeddings": 8192}, "max_position_embeddings": 99}, 8192),
                       ({**PLAIN, "max_position_embeddings": 262144}, 90112), (PLAIN, 90112)):  # fmt: skip
        C, _, said = settle("none", conf, monkeypatch=monkeypatch)
        assert C["tokens_per_run"] == most and (f"tokens_per_run is {most} now, not 90112: this model reads no more tokens" in said) == (most < 90112)


def test_no_silent_change_to_another_format():
    for q in ("none", "bnb-4bit", "bnb-8bit", {"transformers": {"quant_method": "quanto", "weights": "int4"}}):
        with pytest.raises(quant.CannotLoad, match="quantized already"):
            quant.copy_of(settings(q), GPTQ)
    with pytest.raises(quant.CannotLoad, match="not quantized on the hub"):
        quant.copy_of(settings("checkpoint"), PLAIN)
    with pytest.raises(config.ConfigError, match="quantization must be"):
        settings("4bit")


def test_files_of_other_programs_are_refused_with_what_to_use_instead(tmp_path):
    with pytest.raises(quant.CannotLoad, match="MLX.*bnb-4bit"):
        quant.copy_of(settings(), {**PLAIN, "quantization_config": {"group_size": 64, "bits": 4, "mode": "affine"}})
    with pytest.raises(quant.CannotLoad, match="GGUF.*bnb-4bit"):
        quant.model_config(config.load(None, model=dict(id="x/model-Q4_K_M.gguf")))
    (tmp_path / "model-Q4.gguf").write_bytes(b"GGUF")
    with pytest.raises(quant.CannotLoad, match="GGUF"):
        quant.model_config(config.load(None, model=dict(id=str(tmp_path))))
    with pytest.raises(quant.CannotLoad, match="does not say how"):
        quant.copy_of(settings(), stored(bits=4))
    (tmp_path / "config.json").write_text(json.dumps(GPTQ))
    quant._config_text.cache_clear()
    assert quant.copy_of(config.load(None, model=dict(id=str(tmp_path)))).name == "checkpoint-gptq"


def test_which_program_and_why(monkeypatch):
    def engine(q, conf, can="", **more):
        C, copy, said = settle(q, conf, monkeypatch=monkeypatch, can=can, **more)
        return C["engine"], said.split("engine: ")[1], copy.name

    both = {**VLLM, "bnb": True}
    for q, conf, name in (("none", PLAIN, "bf16"), (None, FP8, "checkpoint-fp8"), ("bnb-4bit", PLAIN, "bnb-4bit"), ("bnb-8bit", PLAIN, "bnb-8bit"), (None, stored(quant_method="hqq"), "checkpoint-hqq")):
        assert engine(q, conf, facts=both)[::2] == ("cached", name), "our own engine, for every quantization that transformers loads, also where vLLM would do"
    e, why, _ = engine("none", {**PLAIN, "model_type": "mamba"})
    assert e == "transformers" and "our engine `cached` is not for this model: it has no attention" in why
    e, why, _ = engine("none", {**PLAIN, "layer_types": ["full_attention", "chunked_attention"], "num_hidden_layers": 2})
    assert e == "transformers" and "it has blocks of the kind chunked_attention" in why
    e, why, _ = engine("none", {**PLAIN, "model_type": "nobody_knows"})
    assert e == "transformers" and "no class of its own" in why
    import transformers

    long = {"short_factor": [1.0] * 4, "long_factor": [2.0] * 4}
    long |= {"rope_type": "longrope", "original_max_position_embeddings": 4096} if transformers.__version__ >= "5" else {"type": "longrope"}
    e, why, _ = engine("none", {"model_type": "phi3", "hidden_size": 32, "num_attention_heads": 4, "original_max_position_embeddings": 4096, "max_position_embeddings": 131072, "rope_parameters": long, "rope_scaling": long, "pad_token_id": 0})
    assert e == "transformers" and "counts the places of all tokens anew when a text gets long (longrope)" in why
    # vLLM only by name; then what it makes while loading is a copy of its own
    e, why, name = engine("bnb-4bit", PLAIN, facts=both, engine="vllm")
    assert e == "vllm" and name == "bnb-4bit-vllm" and "as the settings say" in why
    assert engine({"vllm": {"quantization": "fp8_per_tensor"}}, PLAIN, engine="vllm")[2].startswith("own-fp8-per-tensor-")
    for e in ("cached", "transformers"):
        assert engine("bnb-4bit", PLAIN, engine=e)[0] == e


def test_the_short_answer_for_the_packed_file(monkeypatch, capsys):
    from goalrule import cli

    def bare(conf, *more):
        monkeypatch.setattr(quant, "model_config", lambda C: conf)
        cli.work(cli.parser().parse_args(["engine", "--bare", "--model", "owner/model", *more]), print)
        return capsys.readouterr().out.split()

    assert bare(PLAIN) == ["cached"] and bare({**PLAIN, "model_type": "mamba"}) == ["transformers"] and bare(PLAIN, "--engine", "vllm") == ["vllm"]
    if importlib.util.find_spec("hqq") is None:
        assert bare(stored(quant_method="hqq")) == ["cached", "hqq"], "the engine, and the package that is missing for this quantization"


def test_what_cannot_work_stops_at_once(monkeypatch):
    with pytest.raises(quant.CannotLoad, match="transformers cannot load this copy: unknown format. engine: vllm cannot either.*bnb-4bit"):
        settle(None, stored(quant_method="nobody"), can="unknown format", monkeypatch=monkeypatch)
    with pytest.raises(quant.CannotLoad, match="transformers cannot load this copy: no gptqmodel. engine: vllm can: --engine vllm"):
        settle(None, GPTQ, can="no gptqmodel", monkeypatch=monkeypatch)  # said, and not taken without being asked
    with pytest.raises(quant.CannotLoad, match="vLLM cannot load this copy.*engine: transformers can"):
        settle("bnb-8bit", PLAIN, engine="vllm", monkeypatch=monkeypatch)
    with pytest.raises(quant.CannotLoad, match="the engine cached is not for this model.*engine: transformers can"):
        settle("none", {**PLAIN, "model_type": "mamba"}, engine="cached", monkeypatch=monkeypatch)
    monkeypatch.undo()
    for e in ("transformers", "cached", "auto"):
        with pytest.raises(quant.CannotLoad, match="for vLLM only"):
            quant.settle(settings({"vllm": {"quantization": "fp8_per_tensor"}}, e), print, PLAIN, VLLM)
    with pytest.raises(quant.CannotLoad, match="set by this program"):
        quant.copy_of(settings({"vllm": {"quantization": "fp8", "max_num_seqs": 4}}), PLAIN)
    with pytest.raises(config.ConfigError, match="MLX is not supported"):
        settings(engine="mlx")


def test_the_library_itself_says_what_is_missing():
    """bitsandbytes, gptqmodel and so on: the message of transformers is passed on (this machine has none of them, or a card)"""
    import importlib.util

    if importlib.util.find_spec("bitsandbytes") is None:
        assert "bitsandbytes" in quant.transformers_can(quant.copy_of(settings("bnb-4bit"), PLAIN))
    assert "does not know the format nobody" in quant.transformers_can(quant.copy_of(settings(), stored(quant_method="nobody")))
    assert quant.transformers_can(quant.copy_of(settings("none"), PLAIN)) == ""


def test_another_copy_does_not_take_the_directions_of_the_file():
    f = "configs/qwen3.5-9b.yaml"
    assert config.load(config.path(f))["directions"].endswith("bf16/goal_rule.npz")
    C = config.load(config.path(f), model=dict(quantization="bnb-4bit"))
    assert C["directions"] is None and C["model"]["revision"], "the same model, so the same revision and block numbers, but directions of its own"
    with pytest.raises(config.ConfigError, match="block numbers"):
        config.load(config.path(f), model=dict(id="owner/other"))
    C = config.load(config.path(f), model=dict(id="owner/other"), pushes={"rule": {"blocks": [0.6], "size": 0.1}, "goal": {"blocks": [0.6], "size": 0.1}})
    assert C["directions"] is None and C["model"]["revision"] is None and C["model"]["quantization"] is None
    with pytest.raises(config.ConfigError, match="helium_goal"):
        config.load(config.path("configs/qwen3.5-9b_written.yaml"), model=dict(quantization="bnb-4bit"))


def test_the_loaded_model_is_the_copy_that_was_asked_for():
    import torch

    class Linear4bit(torch.nn.Linear):  # stands for the layer of bitsandbytes
        pass

    m = torch.nn.ModuleDict({"q_proj": Linear4bit(4, 4), "lm_head": torch.nn.Linear(4, 4)})
    copy = quant.copy_of(settings("bnb-4bit"), PLAIN)
    with pytest.raises(quant.CannotLoad, match="without its quantization"):
        quant.confirm(m, copy)
    m.hf_quantizer, said = object(), []
    quant.confirm(m, copy, said.append)
    assert "1 layers are Linear4bit; whole stay lm_head" in said[0]
    with pytest.raises(quant.CannotLoad, match="although no quantization"):
        quant.confirm(m, quant.copy_of(settings("none"), PLAIN))
