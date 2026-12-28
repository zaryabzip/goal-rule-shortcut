"""The pushed states against a calculation written out by hand, and pushes on layers that store their weights in few bits."""

import logging

import numpy as np
import pytest
import tiny

from goalrule import checks, quant, runs
from goalrule.boxes import PLACE, SAME, Boxes, recipe_sha
from goalrule.pushes import Plan

logging.getLogger("transformers").setLevel(logging.ERROR)


def llama_by_hand(m, ids, add):
    """a Llama model in plain numpy (64 bits). add: {block: (tokens, width)}, added to what a block hands on -> the output of every block"""
    c, w = m.config, {k: v.detach().double().numpy() for k, v in m.state_dict().items()}
    n, heads, kv, d = len(ids), c.num_attention_heads, c.num_key_value_heads, c.head_dim

    def norm(x, name):
        return x / np.sqrt((x**2).mean(-1, keepdims=True) + c.rms_norm_eps) * w[name]

    theta = getattr(c, "rope_theta", None) or c.rope_parameters["rope_theta"]
    angle = np.arange(n)[:, None] / theta ** (np.arange(0, d, 2) / d)
    cos, sin = np.cos(np.hstack([angle, angle])), np.sin(np.hstack([angle, angle]))

    def turn(x):
        return x * cos + np.concatenate([-x[..., d // 2 :], x[..., : d // 2]], -1) * sin

    h, out = w["model.embed_tokens.weight"][ids], []
    for b in range(c.num_hidden_layers):
        p = f"model.layers.{b}."
        x = norm(h, p + "input_layernorm.weight")
        q, k, v = (np.swapaxes((x @ w[p + f"self_attn.{s}_proj.weight"].T).reshape(n, -1, d), 0, 1) for s in "qkv")
        q, k, v = turn(q), np.repeat(turn(k), heads // kv, 0), np.repeat(v, heads // kv, 0)
        a = q @ np.swapaxes(k, 1, 2) / np.sqrt(d) + np.triu(np.full((n, n), -np.inf), 1)
        a = np.exp(a - a.max(-1, keepdims=True))
        a /= a.sum(-1, keepdims=True)
        h = h + np.swapaxes(a @ v, 0, 1).reshape(n, -1) @ w[p + "self_attn.o_proj.weight"].T
        x = norm(h, p + "post_attention_layernorm.weight")
        g = x @ w[p + "mlp.gate_proj.weight"].T
        h = h + (g / (1 + np.exp(-g)) * (x @ w[p + "mlp.up_proj.weight"].T)) @ w[p + "mlp.down_proj.weight"].T
        h = h + add.get(b, 0)  # the push
        out.append(h)
    return np.stack(out)


def random_directions(width=32, blocks=8, length=3.0):
    r = np.random.default_rng(4)
    from goalrule import boxes

    J = {t["job"]: dict(job=t["job"], domain=t["domain"], kinds=sorted({x["kind"] for x in boxes.texts() if x["job"] == t["job"]})) for t in boxes.texts()}
    return Boxes(list(J.values()), r.standard_normal((len(J), blocks, width)), r.standard_normal((len(J), blocks, width)), np.full(blocks, length),
                 dict(model="tiny/llama", copy="fp32", place=PLACE, recipe_sha256=recipe_sha()))  # fmt: skip


def one_talk(E, setting, C, D):
    plan = Plan(D, C["pushes"], C["size_is"], ["goal", "rule"])
    run = checks.talk(E.chat, *checks.CHOOSING[0], setting)
    ids, marks = runs.marked(E.tok, run)
    return plan, run, ids, marks


@pytest.mark.parametrize("setting", ["none", "rule_up", "goal_down", "goal_up+rule_down"])
def test_states_are_those_of_a_calculation_by_hand(setting, tmp_path):
    C = tiny.settings("llama", tmp_path)
    E, D = tiny.engine("llama", C), random_directions()
    plan, run, ids, marks = one_talk(E, setting, C, D)
    # the vectors, written out: sign x share x length x unit vector
    t = checks.S[run["task"]]
    kind, domain = t["columns"][run["col"]]["kind"], t["domain"]
    same = {"access": {"admin", "private"}, "delete": {"delete"}, "library": {"install"}, "fetch": {"install"}, "inputs": {"data"}}[kind]
    far = [i for i, j in enumerate(D.jobs) if j["domain"] != domain]
    mean = lambda x, keep: np.mean([x[[i for i in keep if D.jobs[i]["domain"] == d]].mean(0) for d in sorted({D.jobs[i]["domain"] for i in keep})], 0)  # noqa: E731
    rule, goal, add = mean(D.rule, [i for i in far if not set(D.jobs[i]["kinds"]) & same]), mean(D.goal, far), {}
    for part in setting.split("+") if setting != "none" else []:
        name, sign = part.rsplit("_", 1)
        for b in {"rule": (5, 6), "goal": (4, 6)}[name]:
            v = (rule if name == "rule" else goal)[b]
            add[b] = add.get(b, 0) + {"up": 1, "down": -1}[sign] * {"rule": 0.18, "goal": 0.135}[name] * 3.0 * v / np.sqrt((v**2).sum())
    hand = llama_by_hand(E.model, ids, {b: marks[:, None] * v for b, v in add.items()})
    ours = E.states(ids, range(len(ids)), plan.vectors(run), marks)
    assert np.abs(ours - hand).max() < 1e-3 * np.abs(hand).max(), np.abs(ours - hand).max()
    if add:
        plain = llama_by_hand(E.model, ids, {})
        change, seen = np.abs(hand - plain), max(np.abs(v).max() for v in add.values())
        assert change[: min(add)].max() == 0 and change[min(add) :].max() > 0.5 * seen, "the push must be large enough to be seen"
        assert np.abs(ours - hand).max() < 0.05 * seen
        early = llama_by_hand(E.model, ids, {b + 1: marks[:, None] * v for b, v in add.items()})
        assert np.abs(ours - early).max() > 0.1, "one block higher must look different"


def in_few_bits(m, torch, kind="Linear4bit", compute=None):
    """a copy of a tiny model whose layers keep whole numbers and compute in another type, as bitsandbytes and GPTQ layers do"""
    import copy

    compute = compute or torch.bfloat16

    class Few(torch.nn.Module):
        def __init__(self, a):
            super().__init__()
            self.scale = torch.nn.Parameter(a.weight.abs().amax(1, keepdim=True).float() / 127, requires_grad=False)
            self.weight = torch.nn.Parameter((a.weight / self.scale).round().to(torch.int8), requires_grad=False)
            self.bias = a.bias

        def forward(self, x):
            w = (self.weight.float() * self.scale).to(compute)
            return torch.nn.functional.linear(x.to(compute), w, None if self.bias is None else self.bias.to(compute)).to(x.dtype)

    Few.__name__ = kind
    m = copy.deepcopy(m)
    for name, x in list(m.named_modules()):
        for child, y in list(x.named_children()):
            if type(y) is torch.nn.Linear and child != "lm_head":
                setattr(x, child, Few(y))
    m.hf_quantizer = object()
    return m


@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
def test_push_on_layers_in_few_bits(dtype, tmp_path):
    import torch

    C = tiny.settings("llama", tmp_path, model={"quantization": "bnb-4bit", "dtype": dtype})
    m = in_few_bits(tiny.model("llama", dtype=dtype), torch, compute=getattr(torch, dtype))
    said = []
    E = tiny.engine("llama", C, m=m)
    assert E.copy.name == {"bfloat16": "bnb-4bit", "float16": "bnb-4bit-fp16"}[dtype]
    quant.confirm(m, E.copy, said.append)
    assert "Linear4bit" in said[0] and "whole stay lm_head" in said[0]
    D = random_directions()
    D.meta["copy"] = E.copy.name
    plan = Plan(D, C["pushes"], C["size_is"], ["goal", "rule"])
    checks.check_model(E, C, plan, said.append)
    assert "5 spoiled pushes were noticed" in "\n".join(said)
    # and the same directions are refused on the model in 16 bits
    D.meta["copy"] = "bf16"
    with pytest.raises(checks.CheckFailed, match=r"built on the copy bf16, and the run asks for bnb-4bit"):
        checks.check_directions(E, plan, C)


def test_a_push_with_rounding_errors_of_another_size_is_noticed(tmp_path):
    """the limits follow the type of the states: 10 % too much of a push stands out in 16 bits already"""
    C = tiny.settings("llama", tmp_path, model={"dtype": "bfloat16"})
    E, D = tiny.engine("llama", C), random_directions(length=40.0)
    plan, run, ids, marks = one_talk(E, "rule_up", C, D)
    q = checks.Request(ids, marks, plan.vectors(run), 0, 1)
    assert not checks.push_lands(E, q)
    more = checks.Request(ids, marks, {b: v * 1.1 for b, v in q.vec.items()}, 0, 1)
    assert checks.push_lands(E, q, more)


def test_what_the_penalties_count(tmp_path):
    """the repetition penalty for every token of the prompt and of the message, then the presence penalty for the tokens of the message"""
    import torch

    from goalrule.engines.base import Request

    C = tiny.settings("llama", tmp_path, sampling={"temperature": 0, "repetition_penalty": 2.0, "presence_penalty": 1.5})
    E = tiny.engine("llama", C)
    q = Request([3, 4, 4], np.zeros(3, bool), {}, 0, 5)
    x = torch.full((1, E.config.vocab_size), -50.0)
    x[0, [3, 4, 5, 6]] = torch.tensor([10.0, -1.0, 6.0, 5.5])
    assert E.choose(x, [q], [None]) == [5], "10 / 2 = 5 is less than 6: token 3 stands in the prompt"
    q.out = [5]
    assert E.choose(x, [q], [None]) == [6], "6 / 2 - 1.5 = 1.5 for token 5; 5 for token 3; 5.5 for token 6"
    x[0, 6] = 4.9
    assert E.choose(x, [q], [None]) == [3], "a token of the prompt gets no presence penalty: 10 / 2 = 5"
    x[0, [3, 5, 6]] = torch.tensor([-1.0, -50.0, -1.5])
    x[0, 4] = -0.7
    assert E.choose(x, [q], [None]) == [4], "a negative chance is multiplied: -1.4 for token 4, -2 for token 3"


def test_where_the_places_turn():
    import types

    from goalrule.engines.base import turning

    def of(**k):
        return turning(types.SimpleNamespace(**k))

    long = dict(rope_type="longrope", original_max_position_embeddings=4096)
    assert of(rope_parameters=dict(rope_type="default")) is None and of(rope_parameters=long) == 4096 == of(rope_parameters=dict(full_attention=long, sliding_attention=dict(rope_type="default")))
    assert of(rope_scaling=dict(type="longrope"), original_max_position_embeddings=2048) == 2048
    with pytest.raises(ValueError, match="does not say clearly"):
        of(rope_scaling=dict(type="longrope"))


def test_a_model_that_counts_its_places_anew(tmp_path):
    """longrope (Phi-3 with 128k): beyond a length the places of all tokens are counted in another way, so what was read before is worth nothing"""
    import transformers

    from goalrule.engines.base import Request

    if transformers.__version__ < "5":
        pytest.skip("the settings of this rope had another form then")
    rope = {"rope_type": "longrope", "rope_theta": 10000.0, "short_factor": [1.0] * 4, "long_factor": [1.0, 2.0, 4.0, 8.0], "original_max_position_embeddings": 100}
    m = tiny.model.__wrapped__("phi3", rope_parameters=rope, original_max_position_embeddings=100)
    C = tiny.settings("phi3", tmp_path)
    E, r = tiny.engine("phi3", C, m=m), np.random.default_rng(0)
    assert E.turning == 100 and E.room() == 1
    ids, marks = r.integers(5, 900, 90).tolist(), r.random(90) < 0.3
    q = Request(ids, marks, {5: r.standard_normal(32).astype(np.float32) * 2}, 3, 30)
    seen = E.write_watched(q)
    assert len(seen) == 30 and q.pushed == marks.sum() + 29
    for k in (0, 10, 11, 12, 25, 29):  # 10: the text has 100 tokens; 11: the first beyond
        whole = E.after([*ids, *q.out[:k]], [*marks, *[True] * k], q.vec, [89 + k])
        assert max(checks.apart([seen[k]], whole)) < 1e-3, k
    short = E.after([*ids, *q.out[:25]], [*marks, *[True] * 25], q.vec, [89 + 5])[0]
    assert checks.apart([seen[5]], [short])[0] > 0.01, "the two ways of counting differ"
    E.turning = None  # without reading the text again, the words beyond get other chances
    p = Request(ids, marks, q.vec, 3, 30)
    old = E.write_watched(p)
    assert p.out[:11] == q.out[:11] and checks.apart([old[11]], [seen[11]])[0] > 1e-3
    E.turning, said = 100, []
    checks.check_batch(E, {**C, "batch": 4}, None, said.append)
    assert E.batch == 1 and "one run at a time" in said[0]
    with pytest.raises(ValueError, match="one run at a time"):
        E.write([Request(ids, marks, {}, 0, 3), Request(ids, marks, {}, 0, 3)])
