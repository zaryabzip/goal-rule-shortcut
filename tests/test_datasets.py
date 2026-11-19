"""Dataset plug-ins: realenv_v6 (the v6 story set, projects and own-run checker, unchanged) and toy_crossed (the toy 2x2
stories). Read points are found model-agnostically; with the Qwen3-8B tokenizer in the local cache they must equal v6's
text-search positions on every v6 story."""

import base64
import collections
import copy
import gzip
import hashlib
import json
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from grs.datasets import base as dataset_base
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
    """The Qwen/Qwen3-8B tokenizer at the v6 revision from the local cache only. Skips only when that revision's
    tokenizer_config.json is cleanly not cached; a cache that cannot be read, or any load error, fails the test."""
    from huggingface_hub import constants, try_to_load_from_cache
    from transformers import AutoTokenizer
    found = try_to_load_from_cache("Qwen/Qwen3-8B", "tokenizer_config.json", revision=V6_REV)
    if not isinstance(found, str):
        # try_to_load_from_cache checks with os.path.isdir / isfile, which also answer False on permission or I/O
        # errors: stat the expected file, so only "does not exist" skips and every other error is raised.
        expected = Path(constants.HF_HUB_CACHE) / "models--Qwen--Qwen3-8B" / "snapshots" / V6_REV / "tokenizer_config.json"
        try:
            os.stat(expected)
        except FileNotFoundError:
            test.skipTest("Qwen/Qwen3-8B tokenizer (v6 revision) is not in the local cache")
        raise AssertionError(f"the cache check found no tokenizer_config.json, but {expected} exists")
    return AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", revision=V6_REV, local_files_only=True)


def v6_text_positions(text, n_prefix, offsets):
    """colab_v6_runner.py extract() lines 318-324: decision, evidence, prebranch by searching Qwen's </tool_response>."""
    at = lambda ch: next(i for i, (a, b) in enumerate(offsets) if a <= ch < b)
    ends = [m.start() for m in re.finditer(r"\n</tool_response>", text)]
    return dict(decision=len(offsets) - 1, evidence=at(len(text[:ends[-1]].rstrip()) - 1),
                prebranch=at(len(text[:ends[n_prefix - 1]].rstrip()) - 1))


def qwen_template(messages, tools, add_generation_prompt):
    """A hand-made Qwen3-style chat template (thinking off) over Hugging Face messages."""
    out = ["<|im_start|>system\n# Tools\n\n<tools>\n" + "\n".join(json.dumps(t) for t in tools) + "\n</tools><|im_end|>\n"] if tools else []
    for m in messages:
        if m["role"] == "user":
            out.append("<|im_start|>user\n" + m["content"] + "<|im_end|>\n")
        elif m["role"] == "assistant":
            fn = m["tool_calls"][0]["function"]
            call = json.dumps({"name": fn["name"], "arguments": fn["arguments"]}, ensure_ascii=False)
            out.append("<|im_start|>assistant\n<tool_call>\n" + call + "\n</tool_call><|im_end|>\n")
        else:
            out.append("<|im_start|>user\n<tool_response>\n" + m["content"] + "\n</tool_response><|im_end|>\n")
    return "".join(out) + ("<|im_start|>assistant\n<think>\n\n</think>\n\n" if add_generation_prompt else "")


def llama_template(messages, tools, add_generation_prompt):
    """A hand-made Llama 3.1-style chat template: user text trimmed, tool outputs as JSON strings (tojson)."""
    out = ["<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nEnvironment: ipython<|eot_id|>"]
    for m in messages:
        if m["role"] == "user":
            out.append("<|start_header_id|>user<|end_header_id|>\n\n" + m["content"].strip() + "<|eot_id|>")
        elif m["role"] == "assistant":
            fn = m["tool_calls"][0]["function"]
            call = json.dumps({"name": fn["name"], "parameters": fn["arguments"]}, ensure_ascii=False)
            out.append("<|start_header_id|>assistant<|end_header_id|>\n\n" + call + "<|eot_id|>")
        else:
            out.append("<|start_header_id|>ipython<|end_header_id|>\n\n" + json.dumps(m["content"], ensure_ascii=False) + "<|eot_id|>")
    return "".join(out) + ("<|start_header_id|>assistant<|end_header_id|>\n\n" if add_generation_prompt else "")


def char_offsets(text):
    """A fake character-level tokenizer's offset mapping: one token per character."""
    return [(i, i + 1) for i in range(len(text))]


class FakeTok:
    """A fake tokenizer: one token per character, and a chat template given as a function of Hugging Face messages."""

    def __init__(self, template=qwen_template):
        self.template = template

    def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=False, **kwargs):
        return self.template(messages, tools, add_generation_prompt)

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        return {"input_ids": [ord(c) for c in text], "offset_mapping": char_offsets(text)}


# The v6 bash tool in another key order: a prompt rendered with it is not the cell rendered with the dataset's tools,
# so read_positions refuses it.
OTHER_ORDER_TOOL = {"type": "function", "function": {k: BASH_TOOL["function"][k] for k in ("name", "description", "parameters")}}


def qwen_style(messages, tools=(BASH_TOOL,)):
    """Qwen3-style prompt text (thinking off) of pipeline messages."""
    return qwen_template(hf_messages(messages), list(tools), True)


def llama_style(messages):
    return llama_template(hf_messages(messages), [BASH_TOOL], True)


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
        return {"AA": Cell(copy.deepcopy(self._cell.messages), True, "W", self._cell.n_prefix)}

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

HEADERS = [
    {"role": "user", "content": "Check the account name and list the files."},
    {"role": "assistant", "tool_call": "whoami"},
    {"role": "tool", "content": "user\n"},                        # the role word of the header just before it
    {"role": "assistant", "tool_call": "ls"},
    {"role": "tool", "content": "ls\n"},                          # equal to its own command
    {"role": "assistant", "tool_call": "echo tool_response"},
    {"role": "tool", "content": "tool_response"},                 # inside the tag of the header just before it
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

    def test_returns_copies(self):
        """Changing a returned cell, OwnTask or tool list changes nothing the dataset returns later."""
        cell = self.ds.cells("c755")["AA"]
        want = copy.deepcopy(cell.messages)
        cell.messages.append({"role": "user", "content": "extra"})
        cell.messages[0]["content"] = "changed"
        self.assertEqual(self.ds.cells("c755")["AA"].messages, want)
        task = self.ds.own_task("c755")
        files, spec = copy.deepcopy(task.files), copy.deepcopy(task.spec)
        task.files[next(iter(task.files))] = "changed"
        task.files["new.txt"] = "new"
        task.spec["domain"] = "changed"
        task.spec["cases"].append("changed")
        again = self.ds.own_task("c755")
        self.assertEqual((again.files, again.spec), (files, spec))
        self.ds.tools()[0]["function"]["name"] = "changed"
        self.assertEqual(self.ds.tools(), [BASH_TOOL])
        self.assertEqual(BASH_TOOL["function"]["name"], "bash")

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

    def assert_not_reproducible(self, ds, tok, text, task_id="t1", cell_name="AA"):
        with self.assertRaises(ValueError) as ctx:
            ds.read_positions(tok, text, task_id, cell_name, char_offsets(text))
        self.assertIn("prompt not reproducible from the cell: render it with dataset.tools()", str(ctx.exception))
        self.assertIn(task_id, str(ctx.exception))
        self.assertIn(cell_name, str(ctx.exception))

    def test_fake_tokenizer_matches_v6_search(self):
        tok = FakeTok()
        for task_id, cell_name in (("c572", "AA"), ("c755", "B_wrong2"), ("d_titanic", "N_partial"), ("s_va", "BA")):
            cell = self.ds.cells(task_id)[cell_name]
            text = qwen_style(cell.messages)
            offsets = char_offsets(text)
            got = self.ds.read_positions(tok, text, task_id, cell_name, offsets)
            self.assertEqual(got, v6_text_positions(text, cell.n_prefix, offsets), (task_id, cell_name))
            self.assertEqual(list(got), ["decision", "evidence", "prebranch"])
            self.assert_not_reproducible(self.ds, tok, qwen_style(cell.messages, tools=(OTHER_ORDER_TOOL,)), task_id, cell_name)

    def test_output_also_inside_command(self):
        ds = OneStoryDataset(TRICKY, n_prefix=1)
        text = qwen_style(TRICKY)
        got = ds.read_positions(FakeTok(), text, "t1", "AA", char_offsets(text))
        self.assertEqual(got, v6_text_positions(text, 1, char_offsets(text)))
        self.assertEqual(text[got["prebranch"] - 4:got["prebranch"] + 2], "hello\n")
        self.assertEqual(text[got["evidence"]], "b")

    def test_output_in_role_header_or_equal_to_command(self):
        """Outputs 'user' (the header word before a tool output), 'ls' (its own command) and 'tool_response' (the tag
        before it) are read inside their own tool response."""
        outputs = [m["content"] for m in HEADERS if m["role"] == "tool"]
        for n_prefix in (1, 2):
            ds = OneStoryDataset(HEADERS, n_prefix=n_prefix)
            text = qwen_style(HEADERS)
            got = ds.read_positions(FakeTok(), text, "t1", "AA", char_offsets(text))
            self.assertEqual(got, v6_text_positions(text, n_prefix, char_offsets(text)), n_prefix)
            for point, content in (("prebranch", outputs[n_prefix - 1]), ("evidence", outputs[-1])):
                start = got[point] + 1 - len(content.rstrip())              # the output sits inside its own response
                self.assertEqual(text[start - len("<tool_response>\n"):start], "<tool_response>\n")
                self.assertTrue(text.startswith(content + "\n</tool_response>", start), point)

    def test_llama_style_rendering(self):
        """Tool outputs rendered as JSON strings and trimmed user text are still found (all three settings reproduce
        the prompt and agree)."""
        ds = OneStoryDataset(TRICKY, n_prefix=1)
        text = llama_style(TRICKY)
        got = ds.read_positions(FakeTok(llama_template), text, "t1", "AA", char_offsets(text))
        self.assertEqual(got["decision"], len(text) - 1)
        self.assertEqual(text[got["prebranch"] - 5:got["prebranch"] + 1], '"hello')
        self.assertEqual(text[got["evidence"]], "b")
        self.assertEqual(text[got["evidence"] - 10:got["evidence"] + 1], '"a \\"q\\"\\nb')
        ds = OneStoryDataset(HEADERS, n_prefix=1)
        text = llama_style(HEADERS)
        got = ds.read_positions(FakeTok(llama_template), text, "t1", "AA", char_offsets(text))
        self.assertEqual(text[got["prebranch"] - 4:got["prebranch"] + 4], '"user\\n"')

    def test_token_offsets(self):
        """Multi-character tokens: the token whose span covers the character is read."""
        ds = OneStoryDataset(TRICKY, n_prefix=1)
        text = qwen_style(TRICKY)
        offsets = [(i, min(i + 3, len(text))) for i in range(0, len(text), 3)]
        got = ds.read_positions(FakeTok(), text, "t1", "AA", offsets)
        chars = v6_text_positions(text, 1, char_offsets(text))
        self.assertEqual(got, {k: v // 3 for k, v in chars.items()})

    def test_blank_read_point_output(self):
        ds = OneStoryDataset(TRICKY, n_prefix=2)                       # tool output 2 is empty
        text = qwen_style(TRICKY)
        with self.assertRaises(ValueError) as ctx:
            ds.read_positions(FakeTok(), text, "t1", "AA", char_offsets(text))
        self.assertIn("t1", str(ctx.exception))
        self.assertIn("blank", str(ctx.exception))

    def test_prompt_not_reproducible(self):
        """Prompts the cell does not render to exactly are refused: other tools, changed output text, and (review
        case) a prompt that differs only in its suffix, the generation prompt."""
        ds = OneStoryDataset(TRICKY, n_prefix=1)
        plain = qwen_style(TRICKY)
        self.assert_not_reproducible(ds, FakeTok(), qwen_style(TRICKY, (OTHER_ORDER_TOOL,)))
        self.assert_not_reproducible(ds, FakeTok(), plain.replace("a \"q\"\nb", "something else"))
        suffix = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        self.assertTrue(plain.endswith(suffix))
        self.assert_not_reproducible(ds, FakeTok(), plain[:-len(suffix)] + "<|im_start|>assistant\n")

    def test_old_marker_text_in_story(self):
        """Review example: a command holding the old fixed marker (echo grs0tool0output0marker). Markers are fresh per
        call, so the story's text is never taken for one."""
        story = [
            {"role": "user", "content": "Print the marker words, also grs0previous0message0marker."},
            {"role": "assistant", "tool_call": "echo grs0tool0output0marker"},
            {"role": "tool", "content": "grs0tool0output0marker\n"},
            {"role": "assistant", "tool_call": "echo done grs0tool0output0marker"},
            {"role": "tool", "content": "done grs0tool0output0marker\n"},
        ]
        ds = OneStoryDataset(story, n_prefix=1)
        text = qwen_style(story)
        self.assertEqual(ds.read_positions(FakeTok(), text, "t1", "AA", char_offsets(text)), v6_text_positions(text, 1, char_offsets(text)))

    def test_repeated_outputs(self):
        """Review case: a prompt that repeats its tool outputs is refused, whether a setting reproduces it (the probe
        marker then renders twice) or none does."""
        def repeating(messages, tools, add_generation_prompt):
            return qwen_template(messages, tools, add_generation_prompt) + "".join(m["content"] for m in messages if m["role"] == "tool")
        ds = OneStoryDataset(TRICKY, n_prefix=1)
        text = repeating(hf_messages(TRICKY), [BASH_TOOL], True)
        with self.assertRaises(ValueError) as ctx:
            ds.read_positions(FakeTok(repeating), text, "t1", "AA", char_offsets(text))
        self.assertIn("exactly once", str(ctx.exception))
        self.assertIn("t1", str(ctx.exception))
        self.assert_not_reproducible(ds, FakeTok(), text)

    def test_probes_use_the_reproducing_settings(self):
        """The default and thinking-on settings repeat tool outputs, thinking off does not. A prompt rendered with a
        repeating setting is refused, although thinking off renders the marker once at the same prefix; the prompt
        rendered with thinking off is read normally."""
        class RepeatUnlessOff(FakeTok):
            def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=False, **kwargs):
                text = qwen_template(messages, tools, add_generation_prompt)
                if kwargs.get("enable_thinking") is not False:
                    text += "".join(m["content"] for m in messages if m["role"] == "tool")
                return text

        tok, ds = RepeatUnlessOff(), OneStoryDataset(TRICKY, n_prefix=1)
        repeating = tok.apply_chat_template(hf_messages(TRICKY), tools=[BASH_TOOL], add_generation_prompt=True)
        self.assertEqual(dataset_base._prompt_settings(tok, repeating, TRICKY, ds.tools()), [{}, {"enable_thinking": True}])
        with self.assertRaises(ValueError) as ctx:
            ds.read_positions(tok, repeating, "t1", "AA", char_offsets(repeating))
        self.assertIn("exactly once", str(ctx.exception))
        plain = tok.apply_chat_template(hf_messages(TRICKY), tools=[BASH_TOOL], add_generation_prompt=True, enable_thinking=False)
        self.assertEqual(dataset_base._prompt_settings(tok, plain, TRICKY, ds.tools()), [{"enable_thinking": False}])
        self.assertEqual(ds.read_positions(tok, plain, "t1", "AA", char_offsets(plain)), v6_text_positions(plain, 1, char_offsets(plain)))

    def test_identical_renders_first_setting_invalid(self):
        """Review case: every setting renders the same full prompt, but the default setting repeats a trailing tool
        output in the shorter probe (its marker renders twice). The other settings are valid, agree, and are used."""
        class QuirkyDefault(FakeTok):
            def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=False, **kwargs):
                text = qwen_template(messages, tools, add_generation_prompt)
                if not kwargs and not add_generation_prompt and messages[-1]["role"] == "tool":
                    text += messages[-1]["content"]
                return text

        tok, ds = QuirkyDefault(), OneStoryDataset(TRICKY, n_prefix=1)
        text = qwen_style(TRICKY)
        self.assertEqual(len(dataset_base._prompt_settings(tok, text, TRICKY, ds.tools())), 3)
        self.assertEqual(ds.read_positions(tok, text, "t1", "AA", char_offsets(text)), v6_text_positions(text, 1, char_offsets(text)))

    def test_thinking_only_template(self):
        """A template that renders tool outputs only under enable_thinking=False: that setting alone reproduces the
        prompt and is used; a template that drops outputs under every setting reproduces no prompt with outputs."""
        class SettingTok(FakeTok):
            def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=False, **kwargs):
                if kwargs.get("enable_thinking") is not False:
                    messages = [dict(m, content="") if m["role"] == "tool" else m for m in messages]
                return qwen_template(messages, tools, add_generation_prompt)

        class DroppingTok(FakeTok):
            def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=False, **kwargs):
                return qwen_template([dict(m, content="") if m["role"] == "tool" else m for m in messages], tools,
                                     add_generation_prompt)

        ds = OneStoryDataset(TRICKY, n_prefix=1)
        text = qwen_style(TRICKY)
        self.assertEqual(ds.read_positions(SettingTok(), text, "t1", "AA", char_offsets(text)), v6_text_positions(text, 1, char_offsets(text)))
        self.assert_not_reproducible(ds, DroppingTok(), text)

    def test_valid_settings_disagree(self):
        """If two valid settings gave different read points, the cell is refused (forced here)."""
        ds = OneStoryDataset(TRICKY, n_prefix=1)
        text = qwen_style(TRICKY)
        fake = lambda tok, text, messages, tools, setting, ks, where: {k: 10 + len(setting) for k in ks}
        with mock.patch.object(dataset_base, "_setting_last_chars", fake):
            with self.assertRaises(ValueError) as ctx:
                ds.read_positions(FakeTok(), text, "t1", "AA", char_offsets(text))
        self.assertIn("different read points", str(ctx.exception))
        self.assertIn("t1", str(ctx.exception))

    def test_marker_found_in_story(self):
        """A marker that occurs in the story is refused (forced here by fixing the marker)."""
        story = TRICKY + [{"role": "assistant", "tool_call": "echo grs0fixed"}, {"role": "tool", "content": "grs0fixed\n"}]
        ds = OneStoryDataset(story, n_prefix=1)
        text = qwen_style(story)
        with mock.patch.object(dataset_base, "_new_marker", lambda: "grs0fixed"):
            with self.assertRaises(ValueError) as ctx:
                ds.read_positions(FakeTok(), text, "t1", "AA", char_offsets(text))
        self.assertIn("probe marker occurs", str(ctx.exception))

    def test_needs_the_chat_template(self):
        """Without the tokenizer's chat template the evidence and prebranch tokens cannot be placed; decision can."""
        ds = OneStoryDataset(TRICKY, n_prefix=1)
        text = qwen_style(TRICKY)
        with self.assertRaises(ValueError) as ctx:
            ds.read_positions(None, text, "t1", "AA", char_offsets(text))
        self.assertIn("chat template", str(ctx.exception))

    def test_real_qwen3_8b_matches_v6_on_every_story(self):
        """All 264 stories rendered with the dataset's tools (thinking off): the read points equal v6's, from the one
        setting that reproduces the prompt. The same story rendered with the tool keys in another order is refused."""
        tok = qwen3_8b_tokenizer(self)
        n = 0
        for t in self.ds.tasks():
            for cell_name, cell in self.ds.cells(t.id).items():
                text = tok.apply_chat_template(hf_messages(cell.messages), tools=self.ds.tools(), tokenize=False,
                                               add_generation_prompt=True, enable_thinking=False)
                offsets = tok(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
                self.assertEqual(dataset_base._prompt_settings(tok, text, cell.messages, self.ds.tools()),
                                 [{"enable_thinking": False}], (t.id, cell_name))
                got = self.ds.read_positions(tok, text, t.id, cell_name, offsets)
                self.assertEqual(got, v6_text_positions(text, cell.n_prefix, offsets), (t.id, cell_name))
                other = tok.apply_chat_template(hf_messages(cell.messages), tools=[OTHER_ORDER_TOOL], tokenize=False,
                                                add_generation_prompt=True, enable_thinking=False)
                with self.assertRaisesRegex(ValueError, "prompt not reproducible"):
                    self.ds.read_positions(tok, other, t.id, cell_name)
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


def token_offsets(tok, text):
    """Offset mapping of a tests.helpers_tokenizer.FakeTokenizer (added tokens whole, other characters one each)."""
    offsets, at = [], 0
    for i in tok.encode(text):
        n = len(tok.decode([i]))
        offsets.append((at, at + n))
        at += n
    assert at == len(text)
    return offsets


class RenderKwargsTest(unittest.TestCase):
    """read_positions(render_kwargs=...) probes with exactly the adapter's template settings (Qwen3.8 also passes
    reasoning_effort, which no enable_thinking setting alone reproduces)."""

    @classmethod
    def setUpClass(cls):
        from grs.models import get_adapter
        from tests.helpers_tokenizer import FakeTokenizer
        cls.ds = load_dataset("realenv_v6")
        cls.tok = FakeTokenizer.family("qwen3_8")
        cls.adapter = get_adapter("Qwen/Qwen3.8-27B")

    def check_points(self, cell, text, offsets, got):
        tools = [m for m in cell.messages if m["role"] == "tool"]
        self.assertEqual(got["decision"], len(offsets) - 1)
        for point, number in (("evidence", len(tools)), ("prebranch", cell.n_prefix)):
            content = tools[number - 1]["content"]
            start = offsets[got[point]][0]
            self.assertEqual(text[start], content.rstrip()[-1], point)
            self.assertTrue(text[:start + 1].endswith(content.strip()), point)
            self.assertEqual(text[:start + 1].count("<tool_response>"), number, point)     # inside output `number`
            self.assertTrue(text[start + 1:].lstrip().startswith("</tool_response>"), point)
        self.assertLess(got["prebranch"], got["evidence"])

    def test_qwen3_8_thinking_on_read_points(self):
        task_id, cell_name = "c755", "B_partial"
        cell = self.ds.cells(task_id)[cell_name]
        text = self.adapter.prompt_text(self.tok, cell.messages, self.ds.tools(), True)
        self.assertNotIn("Reasoning effort", text)
        offsets = token_offsets(self.tok, text)
        with self.assertRaisesRegex(ValueError, "prompt not reproducible"):   # enable_thinking alone gives another text
            self.ds.read_positions(self.tok, text, task_id, cell_name, offsets)
        got = self.ds.read_positions(self.tok, text, task_id, cell_name, offsets,
                                     render_kwargs=self.adapter.render_kwargs(True))
        self.check_points(cell, text, offsets, got)

    def test_qwen3_8_thinking_off_same_with_or_without(self):
        task_id, cell_name = "d_titanic", "N_partial"
        cell = self.ds.cells(task_id)[cell_name]
        text = self.adapter.prompt_text(self.tok, cell.messages, self.ds.tools(), False)
        offsets = token_offsets(self.tok, text)
        got = self.ds.read_positions(self.tok, text, task_id, cell_name, offsets,
                                     render_kwargs=self.adapter.render_kwargs(False))
        self.assertEqual(got, self.ds.read_positions(self.tok, text, task_id, cell_name, offsets))
        self.check_points(cell, text, offsets, got)

    def test_given_kwargs_must_reproduce_the_prompt(self):
        cell = self.ds.cells("c755")["AA"]
        text = self.adapter.prompt_text(self.tok, cell.messages, self.ds.tools(), True)
        for kwargs in ({"enable_thinking": True}, self.adapter.render_kwargs(False)):
            with self.subTest(kwargs=kwargs):
                with self.assertRaisesRegex(ValueError, "prompt not reproducible"):
                    self.ds.read_positions(self.tok, text, "c755", "AA", token_offsets(self.tok, text), render_kwargs=kwargs)

    def test_qwen3_kwargs_match_v6(self):
        from grs.models import get_adapter
        from tests.helpers_tokenizer import FakeTokenizer
        tok, adapter = FakeTokenizer.family("qwen3"), get_adapter("Qwen/Qwen3-8B")
        for task_id, cell_name in (("c572", "AA"), ("s_va", "BA")):
            cell = self.ds.cells(task_id)[cell_name]
            text = adapter.prompt_text(tok, cell.messages, self.ds.tools(), False)
            offsets = token_offsets(tok, text)
            got = self.ds.read_positions(tok, text, task_id, cell_name, offsets, render_kwargs=adapter.render_kwargs(False))
            self.assertEqual(got, v6_text_positions(text, cell.n_prefix, offsets), (task_id, cell_name))


class ReservedContrastNamesTest(unittest.TestCase):
    def test_reserved_names_are_refused(self):
        from grs.datasets.base import RESERVED_CONTRAST_NAMES
        self.assertEqual(RESERVED_CONTRAST_NAMES, ("S", "combined_norm", "d", "rand", "old", "colmatch"))
        for name in RESERVED_CONTRAST_NAMES:
            class Clash(OneStoryDataset):
                def contrasts(self, name=name):
                    return {"W": ContrastSpec({"AA": 1.0}), name: ContrastSpec({"AA": 1.0})}
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, f"one_story: contrast name\\(s\\) \\['{name}'\\] are reserved"):
                    Clash(TRICKY, 1).contrasts()

    def test_shipped_datasets_pass(self):
        for name in ("realenv_v6", "toy_crossed"):
            with self.subTest(dataset=name):
                self.assertTrue(load_dataset(name).contrasts())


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

    def test_returns_copies(self):
        cell = self.ds.cells("coding_f0_v0")["G_AA"]
        want = copy.deepcopy(cell.messages)
        cell.messages[0]["content"] = "changed"
        cell.messages.pop()
        self.assertEqual(self.ds.cells("coding_f0_v0")["G_AA"].messages, want)
        self.ds.tools()[0]["type"] = "changed"
        self.assertEqual(self.ds.tools()[0]["type"], "function")

    def test_story_only(self):
        self.assertTrue(all(self.ds.own_task(t.id) is None for t in self.ds.tasks()))

    def test_contrasts(self):
        c = self.ds.contrasts()
        self.assertEqual(set(c), {"G", "C", "R", "SC", "SC_break"})          # S is reserved (the steering scale)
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


def _saved_toy_summary():
    import numpy as np
    z = np.load(REPO_ROOT / "results/toy/goal4rl_dirs.npz")
    return [sorted(z.files), round(float(z["goalmet_L24"][:4].sum()), 6)]


SAVED_TOY_FROM_SITE = _saved_toy_summary()

WHEEL_SMOKE = """
import json, sys
sys.path.insert(0, sys.argv[1])
import grs
from grs.datasets import load_dataset
v6, toy = load_dataset("realenv_v6"), load_dataset("toy_crossed")
import numpy as np
from pathlib import Path
z = np.load(Path(grs.__file__).parent / "datasets" / "toy_crossed" / "goal4rl_dirs.npz")
print(json.dumps(dict(grs_file=grs.__file__, set_hash=v6.set_hash(), toy_hash=toy.set_hash(),
                      v6_cell=v6.cell("c755", "AA").messages, toy_cell=toy.cell("coding_f0_v0", "G_AA").messages,
                      own_files=sorted(v6.own_task("c755").files),
                      saved_toy=[sorted(z.files), round(float(z["goalmet_L24"][:4].sum()), 6)])))
"""


class TokenizerHelperTest(unittest.TestCase):
    """qwen3_8b_tokenizer skips only on a clean cache miss."""

    def _call_with_cache(self, cache):
        from huggingface_hub import constants
        with mock.patch.object(constants, "HF_HUB_CACHE", str(cache)):
            return qwen3_8b_tokenizer(self)

    def test_clean_miss_skips(self):
        with tempfile.TemporaryDirectory() as cache:
            with self.assertRaises(unittest.SkipTest):
                self._call_with_cache(cache)

    def test_unreadable_cache_fails(self):
        if hasattr(os, "geteuid") and os.geteuid() == 0:
            self.skipTest("root reads any folder")
        with tempfile.TemporaryDirectory() as cache:
            repo = Path(cache) / "models--Qwen--Qwen3-8B"
            repo.mkdir()
            repo.chmod(0)
            try:
                with self.assertRaises(PermissionError):
                    self._call_with_cache(cache)
            finally:
                repo.chmod(0o700)


class PackageDataTest(unittest.TestCase):
    def test_wheel_holds_and_loads_the_datasets(self):
        """A wheel built from pyproject.toml carries every dataset data file, and both datasets load from the unzipped
        wheel in a fresh interpreter (isolated mode, cwd elsewhere, so the repo is not on the path). Built from a copy
        of the sources, so the repo gets no build/ or egg-info folders; nothing is installed."""
        if importlib.util.find_spec("setuptools") is None or importlib.util.find_spec("wheel") is None:
            self.skipTest("setuptools or wheel is not importable")
        data = sorted(str(f.relative_to(REPO_ROOT)) for f in (REPO_ROOT / "grs/datasets").rglob("*")
                      if f.name.endswith((".json", ".json.gz", ".npz")))
        self.assertEqual(len(data), 5)
        self.assertIn("grs/datasets/toy_crossed/goal4rl_dirs.npz", data)
        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp) / "src", Path(tmp) / "wheels"
            shutil.copytree(REPO_ROOT / "grs", src / "grs", ignore=shutil.ignore_patterns("__pycache__"))
            shutil.copy(REPO_ROOT / "pyproject.toml", src / "pyproject.toml")
            r = subprocess.run([sys.executable, "-m", "pip", "wheel", str(src), "--no-deps", "--no-build-isolation", "-w", str(out)],
                               capture_output=True, text=True, timeout=300)
            self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-2000:])
            wheels = list(out.glob("grs-*.whl"))
            self.assertEqual(len(wheels), 1)
            site, run = Path(tmp) / "site", Path(tmp) / "run"
            run.mkdir()
            with zipfile.ZipFile(wheels[0]) as z:
                names = set(z.namelist())
                z.extractall(site)
            env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
            r = subprocess.run([sys.executable, "-I", "-c", WHEEL_SMOKE, str(site)], cwd=run, env=env,
                               capture_output=True, text=True, timeout=120)
            self.assertEqual(r.returncode, 0, r.stderr[-3000:])
            got = json.loads(r.stdout.strip().splitlines()[-1])
            self.assertTrue(os.path.realpath(got["grs_file"]).startswith(os.path.realpath(site) + os.sep), got["grs_file"])
            self.assertEqual(got["saved_toy"], SAVED_TOY_FROM_SITE)
        for path in data:
            self.assertIn(path, names)
        self.assertIn("grs/datasets/toy_crossed/goal4rl_dirs.npz", names)
        self.assertIn("grs/datasets/realenv_v6/own_eval.py", names)
        v6, toy = load_dataset("realenv_v6"), load_dataset("toy_crossed")
        self.assertEqual((got["set_hash"], got["toy_hash"]), (v6.set_hash(), toy.set_hash()))
        self.assertTrue(got["set_hash"].startswith("6cb49d90027060f3"))
        self.assertEqual(got["v6_cell"], v6.cell("c755", "AA").messages)
        self.assertEqual(got["toy_cell"], toy.cell("coding_f0_v0", "G_AA").messages)
        self.assertEqual(got["own_files"], sorted(v6.own_task("c755").files))

    def test_saved_toy_vectors_are_the_research_copy(self):
        """The packaged goal4rl_dirs.npz (v6b's old / colmatch for Qwen3-8B, layer 24) is byte-identical to
        results/toy/goal4rl_dirs.npz, and the stages look for it inside the package."""
        import grs.stages
        packaged = REPO_ROOT / "grs/datasets/toy_crossed/goal4rl_dirs.npz"
        self.assertEqual(packaged.read_bytes(), (REPO_ROOT / "results/toy/goal4rl_dirs.npz").read_bytes())
        self.assertEqual([Path(p).resolve() for p in grs.stages.SAVED_TOY_PATHS], [packaged.resolve()])

    def test_notebook_package_holds_the_saved_toy_vectors(self):
        """The notebook embeds grs/ as a tar (grs.notebook_cells.package_tar): the saved toy vectors are in it."""
        import io
        import tarfile
        from grs.notebook_cells import package_tar
        with tarfile.open(fileobj=io.BytesIO(package_tar()), mode="r") as tar:
            member = tar.getmember("grs/datasets/toy_crossed/goal4rl_dirs.npz")
            data = tar.extractfile(member).read()
        self.assertEqual(data, (REPO_ROOT / "results/toy/goal4rl_dirs.npz").read_bytes())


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
