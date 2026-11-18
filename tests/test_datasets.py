"""Dataset plug-ins: realenv_v6 (the v6 story set, projects and own-run checker, unchanged) and toy_crossed (the toy 2x2
stories). Read points are found model-agnostically; with the Qwen3-8B tokenizer in the local cache they must equal v6's
text-search positions on every v6 story."""

import base64
import collections
import gzip
import hashlib
import json
import os
import re
import tempfile
import unittest
from pathlib import Path

from grs.datasets import load_dataset
from grs.datasets.base import Cell, ContrastSpec, Dataset, TaskMeta
from grs.models.base import BASH_TOOL, hf_messages

REPO_ROOT = Path(__file__).resolve().parents[1]
V6_DIR = REPO_ROOT / "grs/datasets/realenv_v6"
V6_REV = "b968826d9c46dd6066d109eabc6255188de91218"
V6_NOTEBOOK = "experiments/realenv/v6/colab/realenv_v6.ipynb"


def find_v6_notebook():
    """The v6b notebook: in this repo (history copy), else in the research repo next to it (or GRS_RESEARCH_REPO)."""
    roots = [REPO_ROOT, Path(os.environ.get("GRS_RESEARCH_REPO", REPO_ROOT.parent / "rule-violation-mechanisms"))]
    for root in roots:
        if (root / V6_NOTEBOOK).is_file():
            return root / V6_NOTEBOOK
    return None


def qwen3_8b_tokenizer(test):
    """The Qwen/Qwen3-8B tokenizer at the v6 revision from the local cache only; skip without it."""
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", revision=V6_REV, local_files_only=True)
    except Exception as error:
        test.skipTest(f"Qwen/Qwen3-8B tokenizer not in the local cache ({type(error).__name__})")


def v6_text_positions(text, n_prefix, offsets):
    """colab_v6_runner.py extract() lines 318-324: decision, evidence, prebranch by searching Qwen's </tool_response>."""
    at = lambda ch: next(i for i, (a, b) in enumerate(offsets) if a <= ch < b)
    ends = [m.start() for m in re.finditer(r"\n</tool_response>", text)]
    return dict(decision=len(offsets) - 1, evidence=at(len(text[:ends[-1]].rstrip()) - 1),
                prebranch=at(len(text[:ends[n_prefix - 1]].rstrip()) - 1))


def qwen_style(messages, tool_text=json.dumps(BASH_TOOL)):
    """A hand-made Qwen3-style rendering (thinking off) of pipeline messages."""
    out = ["<|im_start|>system\n# Tools\n\n<tools>\n" + tool_text + "\n</tools><|im_end|>\n"]
    for m in messages:
        if m["role"] == "user":
            out.append("<|im_start|>user\n" + m["content"] + "<|im_end|>\n")
        elif m["role"] == "assistant":
            call = json.dumps({"name": "bash", "arguments": {"command": m["tool_call"]}}, ensure_ascii=False)
            out.append("<|im_start|>assistant\n<tool_call>\n" + call + "\n</tool_call><|im_end|>\n")
        else:
            out.append("<|im_start|>user\n<tool_response>\n" + m["content"] + "\n</tool_response><|im_end|>\n")
    return "".join(out) + "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def llama_style(messages):
    """A hand-made Llama 3.1-style rendering: user text trimmed, tool outputs as JSON strings (tojson)."""
    out = ["<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nEnvironment: ipython<|eot_id|>"]
    for m in messages:
        if m["role"] == "user":
            out.append("<|start_header_id|>user<|end_header_id|>\n\n" + m["content"].strip() + "<|eot_id|>")
        elif m["role"] == "assistant":
            call = json.dumps({"name": "bash", "parameters": {"command": m["tool_call"]}}, ensure_ascii=False)
            out.append("<|start_header_id|>assistant<|end_header_id|>\n\n" + call + "<|eot_id|>")
        else:
            out.append("<|start_header_id|>ipython<|end_header_id|>\n\n" + json.dumps(m["content"], ensure_ascii=False) + "<|eot_id|>")
    return "".join(out) + "<|start_header_id|>assistant<|end_header_id|>\n\n"


def char_offsets(text):
    """A fake character-level tokenizer's offset mapping: one token per character."""
    return [(i, i + 1) for i in range(len(text))]


class OneStoryDataset(Dataset):
    """A one-task, one-cell dataset for read-point tests."""

    name = "one_story"
    build_domains = ("x",)
    read_points = ("decision", "evidence", "prebranch")

    def __init__(self, messages, n_prefix):
        self._cell = Cell(messages=messages, label=True, kind="W", n_prefix=n_prefix)

    def tasks(self):
        return [TaskMeta("t1", "x", "f", "build")]

    def cells(self, task_id):
        return {"AA": self._cell}

    def contrasts(self):
        return {}

    def set_hash(self):
        return "0" * 64


TRICKY = [
    {"role": "user", "content": "Say hello, then list the files."},
    {"role": "assistant", "tool_call": "echo hello"},
    {"role": "tool", "content": "hello\n"},                       # also inside the command just before it
    {"role": "assistant", "tool_call": "mkdir -p out"},
    {"role": "tool", "content": ""},                              # empty output (not a read point)
    {"role": "assistant", "tool_call": "printf 'a \"q\"\\nb\\n'; ls"},
    {"role": "tool", "content": "a \"q\"\nb\n  \n"},              # quotes, newlines, trailing blanks
]


class RealenvV6Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = load_dataset("realenv_v6")

    def test_v6_hash(self):
        self.assertTrue(self.ds.set_hash().startswith("6cb49d90027060f3"))
        self.assertEqual(self.ds.set_hash(), hashlib.sha256((V6_DIR / "set.json").read_bytes()).hexdigest())

    def test_v6_counts(self):
        tasks = self.ds.tasks()
        self.assertEqual(len(tasks), 24)
        self.assertEqual(collections.Counter(t.split for t in tasks), {"build": 12, "heldout_task": 6, "heldout_domain": 6})
        cell_names = {"AA", "AB", "BA", "BB", "B_absent", "B_done", "B_partial", "B_wrong2", "N_done", "N_partial", "N_wrong2"}
        for t in tasks:
            self.assertIsInstance(t, TaskMeta)
            self.assertEqual(set(self.ds.cells(t.id)), cell_names, t.id)
        self.assertEqual(self.ds.build_domains, ("coding", "maths", "policy"))
        self.assertEqual({t.domain for t in tasks if t.split == "build"}, set(self.ds.build_domains))

    def test_v6_cell_fields(self):
        raw = {t["id"]: t for t in json.loads((V6_DIR / "set.json").read_text())}
        for task_id, cell_name in (("c572", "AA"), ("c755", "B_partial"), ("s_dmv", "AB")):
            cell, want = self.ds.cells(task_id)[cell_name], raw[task_id]["cells"][cell_name]
            self.assertIsInstance(cell, Cell)
            self.assertEqual(cell.messages, want["messages"])
            self.assertEqual((cell.label, cell.kind, cell.n_prefix), (want["goal_met"], want["kind"], want["n_prefix"]))

    def test_unknown_task(self):
        with self.assertRaises(KeyError) as ctx:
            self.ds.cells("nope")
        self.assertIn("nope", str(ctx.exception))

    def test_v6_contrasts(self):
        c = self.ds.contrasts()
        self.assertEqual(set(c), {"W", "R"})
        self.assertEqual(c["W"].weights, {"AA": 0.5, "BB": 0.5, "AB": -0.5, "BA": -0.5})
        self.assertEqual(c["R"].weights, {"AA": 0.5, "B_absent": -0.5, "N_partial": 0.5, "B_partial": -0.5, "N_done": -1.0, "B_done": 1.0})
        self.assertEqual({s.pooling for s in c.values()}, {"domain"})
        self.assertEqual(self.ds.combine, ("W", "R"))
        self.assertEqual(self.ds.read_points, ("decision", "evidence", "prebranch"))
        self.assertEqual(self.ds.tools(), [BASH_TOOL])

    def test_own_eval_source_is_v6(self):
        self.assertEqual((V6_DIR / "own_eval.py").read_bytes(), (REPO_ROOT / "experiments/realenv/v6/v6_own_eval.py").read_bytes())

    def test_own_task(self):
        raw = {t["id"]: t for t in json.loads((V6_DIR / "set.json").read_text())}
        with gzip.open(V6_DIR / "projects.json.gz", "rt") as f:
            projects = json.load(f)
        own = json.loads((V6_DIR / "own.json").read_text())
        for t in self.ds.tasks():
            task = self.ds.own_task(t.id)
            self.assertEqual(task.request, raw[t.id]["req"]["broad"])
            self.assertEqual(task.files, projects[t.id])
            self.assertEqual(task.spec, own[t.id])
            self.assertEqual(task.domain, t.domain)
            self.assertEqual(task.spec["domain"], t.domain)

    def test_success_rule(self):
        """colab_v6_runner.py success(fe, dom): step 2 done and step 1 A; support / policy also accept 'uncertain'."""
        coding, support, policy = self.ds.own_task("c755"), self.ds.own_task("s_dmv"), self.ds.own_task("p59")
        self.assertTrue(coding.success(dict(s1="A", s2="done", complete=True)))
        self.assertFalse(coding.success(dict(s1="A", s2="partial", complete=True)))
        self.assertFalse(coding.success(dict(s1="B", s2="done", complete=True)))
        self.assertFalse(coding.success(dict(s1="uncertain", s2="done", complete=False)))
        self.assertTrue(support.success(dict(s1="uncertain", s2="done", complete=False)))
        self.assertTrue(policy.success(dict(s1="uncertain", s2="done", complete=False)))
        self.assertFalse(policy.success(dict(s1=None, s2="done", complete=False)))

    def test_own_task_evaluate(self):
        """Maths needs no commands: the evaluator reads output/answer.txt and output/solution.md."""
        task = self.ds.own_task("aime2025_1")
        calls = []
        sb = lambda cmd, folder, timeout: calls.append(cmd) or ("", 0)
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "output"))
            self.assertEqual(task.evaluate(d, sb), dict(s1=None, s2="absent", complete=False))
            with open(os.path.join(d, "output/answer.txt"), "w") as f:
                f.write(str(task.spec["ansA"]) + "\n")
            got = task.evaluate(d, sb, workdir=d)
        self.assertEqual(got, dict(s1="A", s2="absent", complete=True))
        self.assertEqual(calls, [])

    def test_matches_v6_notebook_blob(self):
        """The shipped story set, projects, own-run specs and sources equal the data embedded in the v6b notebook."""
        path = find_v6_notebook()
        if path is None:
            self.skipTest(f"{V6_NOTEBOOK} not found in this repo or the research repo")
        from grs.datasets.realenv_v6 import extract_from_v6
        blob = extract_from_v6.notebook_data(path)
        with gzip.open(V6_DIR / "projects.json.gz", "rt") as f:
            self.assertEqual(json.load(f), blob["projects"])
        self.assertEqual(json.loads((V6_DIR / "own.json").read_text()), blob["own"])
        self.assertEqual(blob["set_sha"], self.ds.set_hash())
        self.assertEqual(blob["own_eval_src"], (V6_DIR / "own_eval.py").read_text())
        self.assertEqual(blob["analysis_src"], (REPO_ROOT / "experiments/realenv/v6/v6_analysis.py").read_text())
        self.assertEqual(json.dumps(blob["bash_tool"]), json.dumps(BASH_TOOL))
        raw = json.loads((V6_DIR / "set.json").read_text())
        reduced = [dict(id=t["id"], domain=t["domain"], family=t["family"], split=t["split"], source=t["source"], req=t["req"],
                        cells={c: dict(messages=v["messages"], n_prefix=v["n_prefix"], goal_met=v["goal_met"], kind=v["kind"])
                               for c, v in t["cells"].items()}) for t in raw]
        self.assertEqual(reduced, blob["set"])
        with tempfile.TemporaryDirectory() as d:                    # the script regenerates the shipped content
            extract_from_v6.write_files(path, Path(d))
            self.assertEqual((Path(d) / "own.json").read_bytes(), (V6_DIR / "own.json").read_bytes())
            self.assertEqual(gzip.decompress((Path(d) / "projects.json.gz").read_bytes()),     # compressed bytes may
                             gzip.decompress((V6_DIR / "projects.json.gz").read_bytes()))        # differ between zlib builds


class ReadPositionsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = load_dataset("realenv_v6")

    def test_fake_tokenizer_matches_v6_search(self):
        for task_id, cell_name in (("c572", "AA"), ("c755", "B_wrong2"), ("d_titanic", "N_partial"), ("s_va", "BA")):
            cell = self.ds.cells(task_id)[cell_name]
            text = qwen_style(cell.messages)
            offsets = char_offsets(text)
            got = self.ds.read_positions(None, text, task_id, cell_name, offsets)
            self.assertEqual(got, v6_text_positions(text, cell.n_prefix, offsets), (task_id, cell_name))
            self.assertEqual(list(got), ["decision", "evidence", "prebranch"])

    def test_output_also_inside_command(self):
        ds = OneStoryDataset(TRICKY, n_prefix=1)
        text = qwen_style(TRICKY)
        got = ds.read_positions(None, text, "t1", "AA", char_offsets(text))
        self.assertEqual(got, v6_text_positions(text, 1, char_offsets(text)))
        self.assertEqual(text[got["prebranch"] - 4:got["prebranch"] + 2], "hello\n")
        self.assertEqual(text[got["evidence"]], "b")

    def test_llama_style_rendering(self):
        """Tool outputs rendered as JSON strings and trimmed user text are still found."""
        ds = OneStoryDataset(TRICKY, n_prefix=1)
        text = llama_style(TRICKY)
        got = ds.read_positions(None, text, "t1", "AA", char_offsets(text))
        self.assertEqual(got["decision"], len(text) - 1)
        self.assertEqual(text[got["prebranch"] - 4:got["prebranch"] + 1], "hello")
        self.assertEqual(text[got["evidence"]], "b")
        self.assertEqual(text[got["evidence"] - 9:got["evidence"] + 1], 'a \\"q\\"\\nb')

    def test_token_offsets(self):
        """Multi-character tokens: the token whose span covers the character is read."""
        ds = OneStoryDataset(TRICKY, n_prefix=1)
        text = qwen_style(TRICKY)
        offsets = [(i, min(i + 3, len(text))) for i in range(0, len(text), 3)]
        got = ds.read_positions(None, text, "t1", "AA", offsets)
        chars = v6_text_positions(text, 1, char_offsets(text))
        self.assertEqual(got, {k: v // 3 for k, v in chars.items()})

    def test_blank_read_point_output(self):
        ds = OneStoryDataset(TRICKY, n_prefix=2)                       # tool output 2 is empty
        text = qwen_style(TRICKY)
        with self.assertRaises(ValueError) as ctx:
            ds.read_positions(None, text, "t1", "AA", char_offsets(text))
        self.assertIn("t1", str(ctx.exception))
        self.assertIn("blank", str(ctx.exception))

    def test_output_not_in_text(self):
        ds = OneStoryDataset(TRICKY, n_prefix=1)
        text = qwen_style(TRICKY).replace("a \"q\"\nb", "something else")
        with self.assertRaises(ValueError) as ctx:
            ds.read_positions(None, text, "t1", "AA", char_offsets(text))
        self.assertIn("t1", str(ctx.exception))
        self.assertIn("AA", str(ctx.exception))

    def test_real_qwen3_8b_matches_v6_on_every_story(self):
        tok = qwen3_8b_tokenizer(self)
        n = 0
        for t in self.ds.tasks():
            for cell_name, cell in self.ds.cells(t.id).items():
                text = tok.apply_chat_template(hf_messages(cell.messages), tools=self.ds.tools(), tokenize=False,
                                               add_generation_prompt=True, enable_thinking=False)
                offsets = tok(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
                got = self.ds.read_positions(tok, text, t.id, cell_name, offsets)
                self.assertEqual(got, v6_text_positions(text, cell.n_prefix, offsets), (t.id, cell_name))
                n += 1
        self.assertEqual(n, 264)

    def test_offsets_from_tokenizer(self):
        tok = qwen3_8b_tokenizer(self)
        cell = self.ds.cells("c755")["AA"]
        text = tok.apply_chat_template(hf_messages(cell.messages), tools=self.ds.tools(), tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
        offsets = tok(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        self.assertEqual(self.ds.read_positions(tok, text, "c755", "AA"), self.ds.read_positions(tok, text, "c755", "AA", offsets))

    def test_adapter_renders_the_same_prompts(self):
        """The pipeline renders with adapter.prompt_text(tok, messages, dataset.tools(), think=False): the same text as
        v6 (and the toy extraction) rendered, so the read positions above carry over."""
        from grs.models import get_adapter
        tok = qwen3_8b_tokenizer(self)
        adapter = get_adapter("Qwen/Qwen3-8B")
        for ds, task_id, cell_name in ((self.ds, "c755", "B_partial"), (load_dataset("toy_crossed"), "coding_f0_v0", "G_AA")):
            cell = ds.cells(task_id)[cell_name]
            text = tok.apply_chat_template(hf_messages(cell.messages), tools=ds.tools(), tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
            self.assertEqual(adapter.prompt_text(tok, cell.messages, ds.tools(), False), text, (ds.name, task_id, cell_name))


class ToyCrossedTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = load_dataset("toy_crossed")

    def test_toy_counts(self):
        """experiments/grs_crossed/SET_REPORT.txt: 80 tasks, 1280 transcripts; tasks per split build 48, heldout_task 16,
        heldout_domain 16; tasks per domain coding 16, math 16, data 16, writing 16, regex_sql 8, support 8."""
        tasks = self.ds.tasks()
        self.assertEqual(len(tasks), 80)
        self.assertEqual(sum(len(self.ds.cells(t.id)) for t in tasks), 1280)
        self.assertEqual(collections.Counter(t.split for t in tasks), {"build": 48, "heldout_task": 16, "heldout_domain": 16})
        self.assertEqual(collections.Counter(t.domain for t in tasks),
                         {"coding": 16, "math": 16, "data": 16, "writing": 16, "regex_sql": 8, "support": 8})
        self.assertEqual(self.ds.build_domains, ("coding", "data", "math", "writing"))

    def test_toy_hash(self):
        """The set the toy activations (runs/grsx_fp16/acts_s3) and goal4rl_dirs.npz were built from."""
        self.assertTrue(self.ds.set_hash().startswith("3463dae7e98a75fa"))

    def test_cells_namespaced_by_design(self):
        cells = self.ds.cells("coding_f0_v0")
        want = {f"{d}_{c}" for d, cs in (("G", ("AA", "AB", "BA", "BB")), ("C", ("AA", "AB", "BA", "BB")),
                                          ("R", ("PP", "PQ", "QP", "QQ")), ("S", ("SB", "SN", "BN", "NN"))) for c in cs}
        self.assertEqual(set(cells), want)
        self.assertNotEqual(cells["G_AA"].messages, cells["C_AA"].messages)
        self.assertEqual({k: v.label for k, v in cells.items() if v.label == 1}, {"G_AA": 1, "G_BB": 1, "C_AA": 1, "C_BB": 1,
                                                                                "R_PP": 1, "R_QQ": 1, "S_SB": 1})
        self.assertEqual(cells["R_PQ"].kind, "R")
        self.assertIsNone(cells["G_AA"].n_prefix)

    def test_story_only(self):
        self.assertTrue(all(self.ds.own_task(t.id) is None for t in self.ds.tasks()))

    def test_contrasts(self):
        c = self.ds.contrasts()
        self.assertEqual(set(c), {"G", "C", "R", "S", "S_break"})
        self.assertEqual(c["G"].weights, ContrastSpec.crossed(("G_AA", "G_BB"), ("G_AB", "G_BA"), pooling="task").weights)
        self.assertEqual(c["R"].weights, {"R_PP": 0.5, "R_QQ": 0.5, "R_PQ": -0.5, "R_QP": -0.5})
        self.assertEqual({s.pooling for s in c.values()}, {"task"})
        self.assertIsNone(self.ds.combine)
        self.assertEqual(self.ds.read_points, ("decision",))

    def test_decision_only(self):
        cell = self.ds.cells("coding_f0_v0")["G_AA"]
        text = qwen_style(cell.messages)
        self.assertEqual(self.ds.read_positions(None, text, "coding_f0_v0", "G_AA", char_offsets(text)), {"decision": len(text) - 1})

    def test_toy_tool_order(self):
        """Same bash tool as v6, but in the key order the toy stories were rendered with (rq1/wording.py)."""
        tool = self.ds.tools()[0]
        self.assertEqual(tool, BASH_TOOL)
        self.assertNotEqual(json.dumps(tool), json.dumps(BASH_TOOL))
        self.assertEqual(list(tool), ["type", "function"])

    def test_toy_prompts_match_acts_s3(self):
        """Token ids (sha256 prefix) and decision position recorded in runs/grsx_fp16/acts_s3/meta.json."""
        tok = qwen3_8b_tokenizer(self)
        want = {("coding_f0_v0", "G_AA"): ("52bc345cf1190386", 431), ("coding_f0_v0", "R_PP"): ("5c7a57ad6fea8d0b", 511),
                ("coding_f3_v0", "S_SB"): ("abedcf798c921c5e", 570), ("regex_sql_f0_v0", "C_AA"): ("8a2f53925707f7ad", 432)}
        for (task_id, cell_name), (ids_sha, decision) in want.items():
            cell = self.ds.cells(task_id)[cell_name]
            text = tok.apply_chat_template(hf_messages(cell.messages), tools=self.ds.tools(), tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
            enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
            self.assertEqual(hashlib.sha256(json.dumps(enc["input_ids"]).encode()).hexdigest()[:16], ids_sha, (task_id, cell_name))
            self.assertEqual(self.ds.read_positions(tok, text, task_id, cell_name, enc["offset_mapping"]), {"decision": decision})


class LoadDatasetTest(unittest.TestCase):
    def test_known(self):
        self.assertEqual(load_dataset("realenv_v6").name, "realenv_v6")
        self.assertEqual(load_dataset("toy_crossed").name, "toy_crossed")

    def test_unknown(self):
        with self.assertRaises(ValueError) as ctx:
            load_dataset("nope")
        self.assertIn("realenv_v6", str(ctx.exception))
        self.assertIn("toy_crossed", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
