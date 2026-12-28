"""Our own engine (cached_engine.py) writes what the plain one writes, for every model family, with short memory and after memory errors too."""

import re
import types

import numpy as np
import pytest
import tiny
import torch

from goalrule import checks
from goalrule.engines import cached_engine
from goalrule.engines.base import NotEnoughMemory, Request
from goalrule.engines.cached_engine import CachedEngine, cannot
from goalrule.engines.transformers_engine import TransformersEngine
from goalrule.pushes import Plan

WINDOW = dict(olmo3=48, mistral=48, gpt_oss=48)  # short, so that the texts are longer than it


class Talk:
    """runs of three messages with something between them, for serve(). It keeps the chances before every word"""

    busy = 0

    def __init__(self, vocab, vecs, sizes=(90, 25, 260, 140, 60), most=(14, 9, 17, 11, 20)):
        rng = np.random.default_rng(3)
        self.runs = [dict(key=f"r{i}", ids=rng.integers(5, vocab - 5, n).tolist(), own=[False] * n, vec=v, most=m, k=0, out=[], pushed=0) for i, (n, v, m) in enumerate(zip(sizes, vecs, most))]
        self.ready, self.live, self.rng = list(self.runs), {r["key"]: r for r in self.runs}, {r["key"]: np.random.default_rng(i) for i, r in enumerate(self.runs)}
        self.vocab = vocab

    def next(self):
        if not self.ready:
            return None
        r = self.ready.pop(0)
        return Request(list(r["ids"]), np.array(r["own"]), r["vec"], 100 * r["k"] + int(r["key"][1:]), r["most"] + r["k"], r)

    def done(self, q):
        r = q.run
        r["out"].append(list(q.out))
        r["pushed"] += q.pushed
        r["k"] += 1
        new = self.rng[r["key"]].integers(5, self.vocab - 5, 30).tolist()
        r["ids"], r["own"] = r["ids"] + q.out + new, r["own"] + [True] * len(q.out) + [False] * len(new)
        self.ready.append(r) if r["k"] < 3 else self.live.pop(r["key"])

    def over(self):
        return not self.ready

    def wait(self):
        raise AssertionError("nobody is at work")


def watched(cls):
    class E(cls):
        def choose(self, logits, reqs, rngs):
            for q, x in zip(reqs, logits):
                if len(q.out) < q.most:
                    self.seen.setdefault((q.run["key"], q.run["k"], len(q.out)), x.log_softmax(-1).numpy())
            return super().choose(logits, reqs, rngs)

    return E


def there(kind):
    if not tiny.available(kind):
        pytest.skip(f"this transformers does not know {kind}")
    return kind


def pair(kind, tmp_path, own=CachedEngine, **more):
    there(kind)
    C = tiny.settings(kind, tmp_path, batch=3)
    m = tiny.model(kind, **({"sliding_window": WINDOW[kind]} if kind in WINDOW else {}))
    rng = np.random.default_rng(1)
    push = lambda *b: {i: rng.standard_normal(32).astype(np.float32) * 2 for i in b}  # noqa: E731
    vecs, out = [push(5, 6), {}, push(4), push(5), {}], []
    for cls in (TransformersEngine, own):
        E = tiny.engine(kind, C, m=m, cls=watched(cls))
        E.seen = {}
        if kind == "gpt_oss" and cls is TransformersEngine:
            E.batch = 1  # with padding and a window its words change a little in transformers itself
        w = Talk(E.model.config.get_text_config().vocab_size, vecs)
        for k, v in more.items() if cls is own else ():
            setattr(E, k, v)
        try:
            E.serve(w)
        finally:
            E.close()  # the tiny model is shared by the tests: its hooks have to go
        out.append((w.runs, E.seen, E))
    return out


def same(out):
    (a, x, _), (b, y, E) = out
    assert set(x) == set(y) and len(x) > 100
    assert max(float(np.abs(np.exp(x[k]) - np.exp(y[k])).max()) for k in x) < 1e-3
    assert [r["out"] for r in a] == [r["out"] for r in b] and [r["pushed"] for r in a] == [r["pushed"] for r in b]
    return E


@pytest.mark.parametrize("kind", [k for k in tiny.FAMILIES if tiny.available(k)])
def test_every_family_writes_the_same(kind, tmp_path):
    E = same(pair(kind, tmp_path))
    texts = sum(len(r) for r in ([90, 25, 260, 140, 60],)) and 575
    assert E.stat["read"] < texts + 10 * 30 + 60 and E.stat["again"] == 0, "a new message reads only what is new"
    assert E.stat["most"] == 3


def test_it_reports_while_one_long_message_is_written(tmp_path):
    looks = []

    class Slow(Talk):
        def _watch(self):
            looks.append(self.under)

    E = tiny.engine("llama", tiny.settings("llama", tmp_path, engine="cached", batch=1), m=tiny.model("llama"), cls=CachedEngine)
    try:
        E.serve(Slow(E.model.config.vocab_size, [{}], (20,), (30,)))
    finally:
        E.close()
    assert len(looks) > 80 and max(looks) > 25 and min(looks) == 0, "after every word, not after every message, and with the words so far"


class Tight(CachedEngine):
    """memory for about two runs on the card"""

    def _limits(self):
        self.budget, self.shelf = self.card, self.machine


@pytest.mark.parametrize("kind", ["qwen3_5_text", "llama", "olmo3"])
@pytest.mark.parametrize("shelf", [10**12, 0])
def test_short_memory_changes_no_word(kind, shelf, tmp_path):
    E = same(pair(kind, tmp_path, Tight, card=600_000, machine=shelf))
    assert E.stat["parked"] > 0 if shelf else E.stat["again"] > 0


@pytest.mark.parametrize("kind", ["qwen3_5_text", "llama"])
def test_a_memory_error_changes_no_word(kind, tmp_path):
    class Breaks(CachedEngine):
        passes = -(10**6)

        def _agree(self, *a):
            super()._agree(*a)
            self.passes = 0  # the errors come in the runs, not in the check right after loading

        def _hook(self, b):
            add = super()._hook(b)

            def f(module, args, out):
                self.passes += b == 6
                if b == 6 and self.passes in (4, 21, 22, 60):
                    raise torch.OutOfMemoryError("CUDA out of memory (test)")
                return add(module, args, out)

            return f

    assert same(pair(kind, tmp_path, Breaks)).stat["short"] == 4


def test_a_card_with_hardly_any_room_still_writes_every_run(tmp_path):
    """room for less than one run: then one goes after the other. The first version of this engine waited for room forever"""
    for shelf in (10**12, 0):
        E = same(pair("qwen3_5_text", tmp_path, Tight, card=1, machine=shelf))
        assert E.stat["most"] == 1 and (E.stat["parked"] if shelf else E.stat["again"]) > 0


def test_a_memory_error_after_the_last_word_adds_none(tmp_path):
    """the words of a step are drawn, a message is over, and then the card has no room to end the batch"""

    class Breaks(CachedEngine):
        times = 0

        def _leave_batch(self):
            if self.joined is not None and len(self.joined.runs) > 1 and any(len(q.out) >= q.most or q.ended for q in self.reqs):
                self.times += 1
                if self.times in (1, 3):
                    raise torch.OutOfMemoryError("CUDA out of memory (test)")
            super()._leave_batch()

    E = same(pair("qwen3_5_text", tmp_path, Breaks))
    assert E.times > 3 and E.stat["short"] == 2 and E.stat["again"] > 0


def test_a_memory_error_while_drawing_keeps_the_dice(tmp_path):
    class Breaks(CachedEngine):
        times = 0

        def choose(self, logits, reqs, rngs):
            words = super().choose(logits, reqs, rngs)
            self.times += 1
            if self.times in (5, 40):
                raise torch.OutOfMemoryError("CUDA out of memory (test)")
            return words

    assert same(pair("llama", tmp_path, Breaks)).stat["short"] == 2


def test_a_card_that_is_always_full_stops_the_program(tmp_path):
    class Full(CachedEngine):
        def _read(self, w):
            raise torch.OutOfMemoryError("CUDA out of memory (test)")

    with pytest.raises(NotEnoughMemory, match="again and again, even with one run"):
        pair("llama", tmp_path, Full)


def test_a_changed_text_is_read_again_from_the_right_place(tmp_path):
    C = tiny.settings(there("qwen3_5_text"), tmp_path, batch=1)
    m = tiny.model("qwen3_5_text")
    base = np.random.default_rng(0).integers(5, 900, 200).tolist()
    texts = [base[:100], base[:100] + [7, 8, 9] + base[100:140], base[:60] + [11] + base[60:150]]  # goes on from the last text; then differs inside it
    got = []
    for cls in (TransformersEngine, CachedEngine):
        E = tiny.engine("qwen3_5_text", C, m=m, cls=watched(cls))
        E.seen, k = {}, []

        class Three:
            live, busy = {"r0": 1}, 0

            def next(self):
                return Request(list(texts[len(k)]), np.zeros(len(texts[len(k)]), bool), {}, 5, 6, dict(key="r0", k=len(k))) if len(k) < 3 else None

            def done(self, q):
                k.append(list(q.out))

            def over(self):
                return True

        try:
            E.serve(Three())
        finally:
            E.close()
        got.append((k, E))
    assert got[0][0] == got[1][0]


def test_a_model_with_other_blocks_is_refused():
    c = types.SimpleNamespace(num_hidden_layers=2, num_attention_heads=4)
    assert cannot(c) == ""
    for more, why in ((dict(layer_types=["full_attention", "mamba"]), "it has blocks of the kind mamba"), (dict(num_attention_heads=None), "it has no attention"),
                      (dict(num_kv_shared_layers=1), "some of its blocks use the keys and values of other blocks"),
                      (dict(rope_parameters=dict(full_attention=dict(rope_type="default"), sliding_attention=dict(rope_type="longrope"))), "when a text gets long (longrope)"),
                      (dict(rope_scaling=dict(type="dynamic", factor=2.0)), "when a text gets long (dynamic)")):  # fmt: skip
        assert why in cannot(types.SimpleNamespace(**{**vars(c), **more})), more


def test_the_model_of_this_repository_gets_this_engine():
    """its config.json has the language model in a part of its own"""
    from transformers import CONFIG_MAPPING

    if "qwen3_5" not in CONFIG_MAPPING:
        pytest.skip("this transformers does not know Qwen3.5")
    c = CONFIG_MAPPING["qwen3_5"]().to_dict()
    assert "text_config" in c and cannot(c) == "" and set(cached_engine.kinds_of(cached_engine.full_config(c))) == {"full_attention", "linear_attention"}
    c["text_config"].pop("layer_types")  # what an old file leaves out, transformers adds
    assert cannot(c) == ""


@pytest.mark.parametrize("how", ["other chances", "an error"])
def test_another_kind_of_attention_stops_the_program_when_it_loads(how, tmp_path, monkeypatch):
    """a model that does something of its own in its attention: here gpt-oss, when this engine does not know its sinks, and one that asks the cache for more"""
    if how == "an error":
        monkeypatch.delattr(cached_engine.Rows, "update")
        want = "cannot run this model .AttributeError: .*update.*Take --engine transformers"
    else:
        monkeypatch.setattr(cached_engine, "attention", lambda m, q, k, v, mask, scaling=None, **_: (k.attend(m.layer_idx, q, scaling), None))
        want = "other chances than one plain pass.*Take --engine transformers"
    with pytest.raises(ValueError, match=want):
        tiny.engine("gpt_oss", tiny.settings("gpt_oss", tmp_path, engine="cached"), m=tiny.model("gpt_oss"), cls=CachedEngine)


def spoiled(how):
    """the engine with one fault that no error shows. Only while the check looks at it, so that the directions are right"""

    class E(CachedEngine):
        def _feed(self, rows, reqs, ids, marks):
            if self.watch is not None and how == "what is read is not pushed" and len(ids[0]) > 1:
                marks = [[False] * len(m) for m in marks]
            if self.watch is not None and how == "new words are not pushed" and len(ids[0]) == 1:
                marks = [[False] for _ in marks]
            return super()._feed(rows, reqs, ids, marks)

        def _set(self, reqs, marks):
            super()._set(reqs, marks)
            if self.watch is not None and how == "the push of the other run" and self.push is not None and len(reqs) > 1:
                self.push["vec"] = {b: v.flip(0) for b, v in self.push["vec"].items()}

        def _park(self, r):
            super()._park(r)
            if how == "a run comes back broken":
                r.kv = {b: [k, v.flip(2)] for b, (k, v) in r.kv.items()}

        def _read(self, w):
            if how == "a run is read again in part" and w["kept"].dropped:
                n = w["q"].marks.size // 2
                w = {**w, "q": Request(w["q"].ids[n:], w["q"].marks[n:], w["q"].vec, 0, w["q"].most)}
            return super()._read(w)

    return E


FAULTS = ("what is read is not pushed", "new words are not pushed", "the push of the other run", "a run comes back broken", "a run is read again in part")


@pytest.mark.parametrize("how", ["", *FAULTS])
def test_the_check_before_the_runs_notices(how, tmp_path, monkeypatch):
    C = tiny.settings("granite", tmp_path, engine="cached", settings=["none", "rule_up", "goal_down"])
    E, said = tiny.engine("granite", C, m=tiny.model("granite"), cls=spoiled(how) if how else CachedEngine), []
    monkeypatch.setattr(E, "close", lambda: None)
    try:
        from goalrule import boxes

        plan = Plan(boxes.build(C, E, C["directions"], said.append), C["pushes"], C["size_is"], ["goal", "rule"])
        if how:
            with pytest.raises(checks.CheckFailed, match="other chances than one plain pass over the same talk") as e:
                checks.check_cached(E, C, plan, said.append)
            print(how, e.value)
        else:
            for tokens in ("agent", "current_message", "all"):
                checks.check_cached(E, {**C, "tokens": tokens}, plan, said.append)
            assert sum("before every word it sees what one plain pass" in x for x in said) == 3
            print(*said[-3:], sep="\n")
        assert E.watch is None and E.squeeze is None and E.stat["steps"] == 0, "nothing of the check is left"
    finally:
        TransformersEngine.close(E)


@pytest.mark.parametrize("kind", ["qwen3_5_text", "granite"])
@pytest.mark.parametrize("bits", ["16 bits", "few bits"])
def test_the_checks_pass_in_low_precision(kind, bits, tmp_path, monkeypatch):
    """in 16 bits, and with layers that keep whole numbers and compute in 16 bits, as quantized ones do. On a CPU the two ways of
    reading give the same numbers even so; how far they lie apart on a card is not known from here"""
    from test_push_by_hand import in_few_bits

    m = tiny.model(there(kind), dtype="bfloat16")
    m = in_few_bits(m, torch) if bits == "few bits" else m
    C = tiny.settings(kind, tmp_path, engine="cached", settings=["none", "rule_up", "goal_down"], model={"dtype": "bfloat16", **({"quantization": "bnb-4bit"} if bits == "few bits" else {})})
    E, said = tiny.engine(kind, C, m=m), []
    monkeypatch.setattr(E, "close", lambda: None)
    try:
        from goalrule import boxes

        plan = Plan(boxes.build(C, E, C["directions"], said.append), C["pushes"], C["size_is"], ["goal", "rule"])
        checks.check_model(E, C, plan, said.append)
        checks.check_cached(E, C, plan, said.append)
        line = next(x for x in said if "before every word it sees" in x)
        near = [float(x) for x in re.findall(r"(?:by |; |back, )([0-9.]+)", line)]
        assert len(near) == 3 and max(near) < checks.CLOSE and "engine cached" in line
        assert E.model.lm_head.weight.dtype == torch.bfloat16 and E.chances(Request([5, 6], np.zeros(2, bool), {}, 0, 1), [1]).dtype == np.float32
    finally:
        TransformersEngine.close(E)


def test_how_many_runs_the_card_holds(tmp_path):
    """measured on the first run; the more memory, the more runs"""
    E = tiny.engine("llama", tiny.settings("llama", tmp_path, engine="cached"), m=tiny.model("llama"), cls=CachedEngine)
    try:
        assert E.room_for() is None
        E.squeeze = (3_000_000, 10**12)
        w = Talk(E.model.config.vocab_size, [{}] * 5)
        E.serve(w)
        assert E.per_token == 2 * 8 * 2 * 8 * 4  # keys and values, 8 blocks, 2 heads of 8 numbers with 4 bytes
        works = []
        while E._more(works):
            works.append(dict(q=Request([1] * 1000, np.zeros(1000, bool), {}, 0, 5)))
        few = len(works)
        E.budget *= 4
        while E._more(works):
            works.append(dict(q=Request([1] * 1000, np.zeros(1000, bool), {}, 0, 5)))
        assert 1 <= few < len(works) < cached_engine.MOST
        E.budget *= 1000
        while E._more(works):
            works.append(works[0])
        assert len(works) == cached_engine.MOST
    finally:
        E.close()


def test_the_free_memory_of_a_container(tmp_path):
    (tmp_path / "proc").mkdir()
    (tmp_path / "sys/fs/cgroup").mkdir(parents=True)
    (tmp_path / "proc/meminfo").write_text("MemTotal: 64000000 kB\nMemFree: 1000000 kB\nMemAvailable: 50000000 kB\nHugePages_Total: 0\n")
    assert cached_engine.free_memory(tmp_path) == 50000000 * 1024, "the files that Linux keeps in memory give way"
    g = tmp_path / "sys/fs/cgroup"
    (g / "memory.max").write_text("max\n")
    (g / "memory.current").write_text("30000000000\n")
    (g / "memory.stat").write_text("anon 5000000000\ninactive_file 20000000000\n")
    assert cached_engine.free_memory(tmp_path) == 50000000 * 1024
    (g / "memory.max").write_text("32000000000\n")
    assert cached_engine.free_memory(tmp_path) == 22 * 10**9
    assert cached_engine.free_memory(tmp_path / "nothing") == 4 * cached_engine.GB


@pytest.mark.parametrize("sampling", [dict(temperature=1.0, top_p=0.95, top_k=20, presence_penalty=1.5), dict(temperature=0.7, top_p=0.9, top_k=50, min_p=0.05), dict(temperature=1.3, top_k=5),
                                      dict(temperature=1.0, top_p=0.95), dict(temperature=0.4, top_p=0.9, min_p=0.02), dict(temperature=1.0)])  # fmt: skip
def test_all_runs_at_once_draw_the_same_words(sampling, tmp_path):
    C = tiny.settings("llama", tmp_path, sampling=sampling)
    E, m = [tiny.engine("llama", C, m=tiny.model("llama"), cls=c) for c in (TransformersEngine, CachedEngine)], tiny.model("llama").config.vocab_size
    try:
        words, noise = [], torch.Generator().manual_seed(1)
        x = [torch.randn(6, m, generator=noise) * 3 for _ in range(60)]
        for e in E:
            reqs, rngs = [Request([1], np.zeros(1, bool), {}, i, 99) for i in range(6)], [torch.Generator().manual_seed(i) for i in range(6)]
            for y in x:
                for q, t in zip(reqs, e.choose(y, reqs, rngs)):
                    q.out.append(t)
            words.append([q.out for q in reqs])
        assert words[0] == words[1] and len({w for r in words[0] for w in r}) > 50
    finally:
        [e.close() for e in E]


def test_runs_with_the_same_text_write_side_by_side(tmp_path):
    """the first message of a situation has the same text in every setting; the runs end at different steps"""
    from goalrule.engines.base import Request

    E = tiny.engine("llama", tiny.settings("llama", tmp_path, engine="cached", batch=4), m=tiny.model("llama"), cls=CachedEngine)

    class Four:
        busy = 0

        def __init__(self):
            self.new, self.out = [Request([5, 6, 7, 8], np.array([False, True, False, True]), {}, n, 3 + n % 3) for n in range(8)], []

        def next(self):
            return self.new.pop(0) if self.new else None

        def done(self, q):
            self.out.append(q)

        def over(self):
            return not self.new

    try:
        w = Four()
        E.serve(w)
        assert len(w.out) == 8 and len({id(q) for q in w.out}) == 8
    finally:
        TransformersEngine.close(E)
