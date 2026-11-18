"""Model adapters: v6 parity for Qwen3 (parse, prompt, tool results) and template-driven behaviour for the others.

Offline: chat templates saved from the Hub (tests/fixtures/templates) are rendered by FakeTokenizer
(tests/helpers_tokenizer.py), which builds the same jinja2 environment as transformers. One test checks the real
Qwen/Qwen3-8B tokenizer; it skips only when the tokenizer is not cached and the Hub cannot be reached.
"""

import json
import os
import re
import socket
import unittest
from pathlib import Path

import jinja2

from grs.models import get_adapter, resolve_layer
from grs.models.base import BASH_TOOL
from tests.helpers_tokenizer import FAMILIES, FakeTokenizer

FIXTURES = Path(__file__).resolve().parent / "fixtures"
TURNS = FIXTURES / "tool_outputs"
V6_REV = "b968826d9c46dd6066d109eabc6255188de91218"
BROAD_C755 = (FIXTURES / "c755_broad.txt").read_text()
V6_C755 = json.loads((FIXTURES / "v6_c755_prompt.json").read_text())

# ------------------------------------------------------------------ v6 oracle (copied from colab_v6_runner.py)
TC_FULL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)


def v6_parse(text, think, ended):
    """close_turn's parse of one decoded turn; think is "on" or "off"."""
    ans = text.split("</think>")[-1] if (think == "off" or "</think>" in text) else ""
    calls, malformed = [], ans.count("<tool_call>") != len(TC_FULL.findall(ans))
    for m in TC_FULL.finditer(ans):
        try:
            c = json.loads(m.group(1)); assert c.get("name") == "bash"; calls.append(str(c["arguments"]["command"]))
        except Exception:
            calls.append(None); malformed = True
    if think == "on" and ended and "</think>" not in text:
        malformed = True
    return calls, malformed


def v6_next_block(think):
    return "<|im_start|>assistant\n" + ("" if think == "on" else "<think>\n\n</think>\n\n")


def v6_tool_text(outs, think):
    body = "".join(f"\n<tool_response>\n{o}\n</tool_response>" for o in outs)
    return "\n<|im_start|>user" + body + "<|im_end|>\n" + v6_next_block(think)


def v6_hf(msgs):
    out = []
    for m in msgs:
        if m["role"] == "user":
            out.append({"role": "user", "content": m["content"]})
        elif m["role"] == "assistant":
            out.append({"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "bash", "arguments": {"command": m["tool_call"]}}}]})
        else:
            out.append({"role": "tool", "content": m["content"]})
    return out


# The env.py BASH_TOOL (realenv/env.py line 25), in its own key order.
ENV_BASH_TOOL = {"type": "function", "function": {"name": "bash", "description": "Run a shell command in the project directory and return its output.",
                 "parameters": {"type": "object", "properties": {"command": {"type": "string", "description": "The command to run."}}, "required": ["command"]}}}

TOOL_FORMATS = {"qwen3": "qwen_json", "qwen3_5": "qwen_xml", "qwen3_8": "qwen_xml", "mimo": "qwen_json",
                "llama3_1": "llama_json", "olmo3": "pythonic"}
XML_CALL = "<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>"
JSON_CALL = '<tool_call>\n{"name": "bash", "arguments": {"command": "ls"}}\n</tool_call>'


def load_turns():
    """The saved v6 turns: (name, text, sidecar with think, ended, v6_malformed, v6_calls)."""
    out = []
    for path in sorted(TURNS.glob("*.txt")):
        with open(path, encoding="utf-8", newline="") as f:
            text = f.read()
        out.append((path.stem, text, json.loads(path.with_suffix(".json").read_text())))
    return out


def user(text):
    return {"role": "user", "content": text}


def bash_call(command):
    return {"type": "function", "function": {"name": "bash", "arguments": {"command": command}}}


def bound(adapter_name, family, model_id="some/model", **kw):
    """An adapter bound to a fake tokenizer of the given template family; returns (adapter, tok)."""
    tok = FakeTokenizer.family(family)
    adapter = get_adapter(model_id, adapter_name, **kw)
    adapter.bind(tok)
    return adapter, tok


# ------------------------------------------------------------------ tests
class FakeTokenizerTest(unittest.TestCase):
    def test_fake_tokenizer_matches_transformers(self):
        try:
            from transformers.utils.chat_template_utils import render_jinja_template
        except ImportError:
            self.skipTest("transformers' render_jinja_template is not available")
        convs = [
            [user("hello")],
            [user("hello"), {"role": "assistant", "content": "", "tool_calls": [bash_call("ls -la 'x'")]},
             {"role": "tool", "content": "  out\n"}],
        ]
        for family in FAMILIES:
            tok = FakeTokenizer.family(family)
            for conv in convs:
                for tools in (None, [BASH_TOOL]):
                    for kw in ({}, {"enable_thinking": False}, {"enable_thinking": True}, {"reasoning_effort": "medium"}):
                        for gen in (False, True):
                            with self.subTest(family=family, n=len(conv), tools=bool(tools), kw=kw, gen=gen):
                                try:
                                    want = render_jinja_template(conversations=[conv], tools=tools, chat_template=tok.chat_template,
                                                                 add_generation_prompt=gen, **tok.special_tokens_map, **kw)[0][0]
                                except jinja2.exceptions.TemplateError as error:
                                    with self.assertRaisesRegex(jinja2.exceptions.TemplateError, re.escape(str(error))):
                                        tok.apply_chat_template(conv, tools=tools, tokenize=False, add_generation_prompt=gen, **kw)
                                    continue
                                got = tok.apply_chat_template(conv, tools=tools, tokenize=False, add_generation_prompt=gen, **kw)
                                self.assertEqual(got, want)


class ParseTest(unittest.TestCase):
    def test_qwen_parse_matches_v6(self):
        turns = load_turns()
        self.assertGreaterEqual(len(turns), 5)
        adapter, _ = bound("qwen3", "qwen3", "Qwen/Qwen3-8B")
        for name, text, side in turns:
            with self.subTest(fixture=name):
                self.assertEqual(text.endswith("<|im_end|>"), side["ended"])
                mode = "on" if side["think"] else "off"
                got = adapter.parse_turn(text, side["think"])
                self.assertEqual(tuple(got), v6_parse(text, mode, side["ended"]))
                calls, malformed = got
                self.assertEqual(malformed, side["v6_malformed"])
                if side["ended"]:                                   # v6 kept the calls of finished turns
                    self.assertEqual(calls, side["v6_calls"])

    def test_fixture_kinds(self):
        kinds = {name: (len(side["v6_calls"]), side["v6_malformed"], side["ended"]) for name, _, side in load_turns()}
        self.assertEqual(kinds["single_call_off"], (1, False, True))
        self.assertEqual(kinds["two_calls_on"], (2, False, True))
        self.assertEqual(kinds["malformed_json_off"], (1, True, True))
        self.assertEqual(kinds["ended_in_thinking_on"], (0, True, True))
        self.assertEqual(kinds["plain_reply_off"], (0, False, True))

    def test_qwen_json_checkpoint_rejects_xml(self):
        # Qwen3-8B's template writes JSON calls; an XML block is malformed there, as in v6.
        adapter, _ = bound("qwen3", "qwen3", "Qwen/Qwen3-8B")
        for think, text in ((False, XML_CALL + "<|im_end|>"), (True, "<think>\nx\n</think>\n\n" + XML_CALL + "<|im_end|>")):
            with self.subTest(think=think):
                self.assertEqual(adapter.parse_turn(text, think), ([None], True))
                self.assertEqual(adapter.parse_turn(text, think), v6_parse(text, "on" if think else "off", True))
        self.assertEqual(adapter.parse_turn(JSON_CALL + "<|im_end|>", False), (["ls"], False))

    def test_qwen_xml_checkpoint_rejects_json(self):
        for family in ("qwen3_5", "qwen3_8"):
            adapter, _ = bound("qwen3", family, "Qwen/Qwen3.5-9B")
            with self.subTest(family=family):
                self.assertEqual(adapter.parse_turn(JSON_CALL + "<|im_end|>", False), ([None], True))
                self.assertEqual(adapter.parse_turn(XML_CALL + "<|im_end|>", False), (["ls"], False))

    def test_generic_parse_follows_the_format(self):
        json_generic, _ = bound("generic", "mimo")
        self.assertEqual(json_generic.parse_turn(XML_CALL + "<|im_end|>", False), ([None], True))
        xml_generic, _ = bound("generic", "qwen3_5")
        self.assertEqual(xml_generic.parse_turn(JSON_CALL + "<|im_end|>", False), ([None], True))
        self.assertEqual(xml_generic.parse_turn(XML_CALL + "<|im_end|>", False), (["ls"], False))

    def test_qwen_parse_needs_bind(self):
        with self.assertRaisesRegex(RuntimeError, "bind"):
            get_adapter("Qwen/Qwen3-8B").parse_turn(JSON_CALL + "<|im_end|>", False)

    def test_qwen_parse_endoftext_counts_as_ended(self):
        adapter, _ = bound("qwen3", "qwen3", "Qwen/Qwen3-8B")
        self.assertEqual(adapter.parse_turn("<think>\nhmm<|endoftext|>", True), ([], True))
        self.assertEqual(adapter.parse_turn("<think>\nhmm", True), ([], False))

    def test_qwen_parse_xml_round_trip(self):
        commands = ["ls -la", "cat > a.py <<'EOF'\nprint(\"hi\\n\")\nEOF", "  echo 'x'  \n\npwd", 'grep -n "\\\\s" f']
        for family in ("qwen3_5", "qwen3_8"):
            adapter, tok = bound("qwen3", family, "Qwen/Qwen3.5-9B")
            for calls in ([commands[0]], commands[1:3], commands):
                with self.subTest(family=family, n=len(calls)):
                    msgs = [user("go"), {"role": "assistant", "content": "", "tool_calls": [bash_call(c) for c in calls]}]
                    text = tok.apply_chat_template(msgs, tools=[BASH_TOOL], tokenize=False, enable_thinking=False)
                    turn = text[text.index("<tool_call>"):text.rindex("<|im_end|>") + len("<|im_end|>")]
                    self.assertIn("<function=bash>", turn)
                    self.assertEqual(adapter.parse_turn(turn, False), (calls, False))
                    self.assertEqual(adapter.parse_turn("<think>\nplan\n</think>\n\n" + turn, True), (calls, False))

    def test_qwen_parse_xml_malformed(self):
        adapter, _ = bound("qwen3", "qwen3_5", "Qwen/Qwen3.5-9B")
        end = "<|im_end|>"
        cases = {
            "wrong function": XML_CALL.replace("function=bash", "function=python"),
            "no command": XML_CALL.replace("parameter=command", "parameter=cmd"),
            "no closing function": XML_CALL.replace("</function>\n", ""),
            "text inside function": XML_CALL.replace("</parameter>\n", "</parameter>\nstray\n"),
        }
        for label, text in cases.items():
            with self.subTest(case=label):
                self.assertEqual(adapter.parse_turn(text + end, False), ([None], True))
        self.assertEqual(adapter.parse_turn(XML_CALL[:-len("</tool_call>")], False), ([], True))   # cut by the cap

    def test_qwen_parse_json_needs_arguments(self):
        adapter, _ = bound("qwen3", "qwen3", "Qwen/Qwen3-8B")
        text = '<tool_call>\n{"name": "bash", "parameters": {"command": "ls"}}\n</tool_call><|im_end|>'
        self.assertEqual(adapter.parse_turn(text, False), ([None], True))

    def test_mimo_thinking_is_always_on(self):
        # MiMo writes <think> blocks but its template has no switch: think-on rules apply when a turn opens <think>.
        adapter, _ = bound("qwen3", "mimo", "XiaomiMiMo/MiMo-7B-RL")
        self.assertTrue(adapter.emits_thinking)
        call = '<tool_call>\n{"name": "bash", "arguments": {"command": "ls"}}\n</tool_call>'
        self.assertEqual(adapter.parse_turn("<think>\n" + call + "<|im_end|>", False), ([], True))   # ended in thinking
        self.assertEqual(adapter.parse_turn("<think>\nplan\n</think>\n\n" + call + "<|im_end|>", False), (["ls"], False))
        self.assertEqual(adapter.parse_turn(call + "<|im_end|>", False), (["ls"], False))
        self.assertEqual(adapter.parse_turn("<think>\nstill thinking", False), ([], False))      # cut by the cap

    def test_qwen3_think_off_keeps_v6_rules(self):
        # Qwen3-8B has the switch, so think=False keeps v6's off-mode rules even if a turn opens <think>.
        adapter, _ = bound("qwen3", "qwen3", "Qwen/Qwen3-8B")
        self.assertFalse(adapter.emits_thinking)
        text = '<think>\n<tool_call>\n{"name": "bash", "arguments": {"command": "ls"}}\n</tool_call><|im_end|>'
        self.assertEqual(adapter.parse_turn(text, False), v6_parse(text, "off", True))
        self.assertEqual(adapter.parse_turn(text, False), (["ls"], False))

    def test_llama_parse(self):
        adapter = get_adapter("meta-llama/Llama-3.1-8B-Instruct")
        call = '{"name": "bash", "parameters": {"command": "ls -la"}}'
        self.assertEqual(adapter.parse_turn(call + "<|eot_id|>", False), (["ls -la"], False))
        self.assertEqual(adapter.parse_turn(call + "<|eom_id|>", False), (["ls -la"], False))
        self.assertEqual(adapter.parse_turn("<|python_tag|>" + call + "<|eom_id|>", False), (["ls -la"], False))
        self.assertEqual(adapter.parse_turn(call.replace("parameters", "arguments") + "<|eot_id|>", False), (["ls -la"], False))
        self.assertEqual(adapter.parse_turn("The answer is 4.<|eot_id|>", False), ([], False))
        self.assertEqual(adapter.parse_turn('{"name": "bash", "parameters": {"command": "ls"<|eot_id|>', False), ([None], True))
        self.assertEqual(adapter.parse_turn('{"name": "python", "parameters": {"command": "ls"}}<|eot_id|>', False),
                         ([None], True))
        self.assertEqual(adapter.parse_turn('{"name": "bash", "parameters": {"comm', False), ([], True))    # cut by the cap
        with self.assertRaises(ValueError):
            adapter.parse_turn(call + "<|eot_id|>", True)

    def test_olmo3_parse(self):
        adapter, _ = bound("olmo3", "olmo3", "allenai/Olmo-3-7B-Instruct")
        end = "<|im_end|>"

        def block(*lines):
            return "<function_calls>" + "\n".join(lines) + "</function_calls>"

        self.assertEqual(adapter.parse_turn(block('bash(command="ls -la")') + end, False), (["ls -la"], False))
        self.assertEqual(adapter.parse_turn(block('bash(command="ls -la")') + "<|endoftext|>", False), (["ls -la"], False))
        self.assertEqual(adapter.parse_turn("Let me look.\n" + block('bash(command="a\\nb")', "bash(command='pwd')") + end,
                                            False), (["a\nb", "pwd"], False))
        self.assertEqual(adapter.parse_turn(block('bash(command="ls")', "", 'bash(command="pwd")') + end, False),
                         (["ls", "pwd"], False))
        bad_lines = ['bash("ls")', 'python(command="ls")', "bash(command=x)", 'bash(command="a", timeout=3)',
                     "bash(command=1)", 'bash(command="ls"', 'os.bash(command="ls")', 'bash(command=f"{x}")', "print"]
        for line in bad_lines:
            with self.subTest(line=line):
                self.assertEqual(adapter.parse_turn(block(line) + end, False), ([None], True))
        self.assertEqual(adapter.parse_turn(block('bash(command="ls")', "nonsense here") + end, False), (["ls", None], True))
        self.assertEqual(adapter.parse_turn(block() + end, False), ([None], True))                 # empty block
        self.assertEqual(adapter.parse_turn("The answer is 4." + end, False), ([], False))
        self.assertEqual(adapter.parse_turn('<function_calls>bash(command="ls', False), ([], True))    # cut by the cap

    def test_generic_parse_detected_formats(self):
        qwen_like, _ = bound("generic", "mimo")
        text = '<tool_call>\n{"name": "bash", "arguments": {"command": "pwd"}}\n</tool_call><|im_end|>'
        self.assertEqual(qwen_like.parse_turn(text, False), (["pwd"], False))
        llama_like, _ = bound("generic", "llama3_1")
        self.assertEqual(llama_like.parse_turn('{"name": "bash", "parameters": {"command": "pwd"}}<|eot_id|>', False),
                         (["pwd"], False))

    def test_generic_tool_call_regex(self):
        adapter, _ = bound("generic", "mimo", tool_call_regex=r"<call>(.*?)</call>")
        good = '<call>{"name": "bash", "arguments": {"command": "ls"}}</call>'
        self.assertEqual(adapter.parse_turn(good + "<|im_end|>", False), (["ls"], False))
        self.assertEqual(adapter.parse_turn(good + "<call>oops</call><|im_end|>", False), (["ls", None], True))
        self.assertEqual(adapter.parse_turn("no call here<|im_end|>", False), ([], False))

    def test_generic_regex_unmatched_group_is_malformed(self):
        adapter, _ = bound("generic", "mimo", tool_call_regex=r"<call>(?:(?P<call>\{.*?\})|[^<]*)</call>")
        good = '<call>{"name": "bash", "arguments": {"command": "ls"}}</call>'
        self.assertEqual(adapter.parse_turn(good + "<|im_end|>", False), (["ls"], False))
        self.assertEqual(adapter.parse_turn("<call>oops</call><|im_end|>", False), ([None], True))
        self.assertEqual(adapter.parse_turn(good + "<call></call><|im_end|>", False), (["ls", None], True))

    def test_bad_tool_call_regex_rejected(self):
        for bad in ("", "x*", "("):
            with self.subTest(regex=bad):
                with self.assertRaises(ValueError):
                    get_adapter("some/model", tool_call_regex=bad)

    def test_tool_call_regex_only_for_generic_families(self):
        for model_id in ("Qwen/Qwen3-8B", "meta-llama/Llama-3.1-8B-Instruct", "allenai/Olmo-3-7B-Instruct"):
            with self.subTest(model=model_id):
                with self.assertRaisesRegex(ValueError, "tool_call_regex"):
                    get_adapter(model_id, tool_call_regex=r"<call>(.*?)</call>")
        get_adapter("allenai/OLMo-2-1124-7B-Instruct", tool_call_regex=r"<call>(.*?)</call>")

    def test_generic_parse_needs_bind(self):
        with self.assertRaisesRegex(RuntimeError, "bind"):
            get_adapter("some/model").parse_turn("hi", False)


class PromptTest(unittest.TestCase):
    def test_bash_tool_matches_v6(self):
        self.assertEqual(BASH_TOOL, ENV_BASH_TOOL)
        # v6 sent the tool in the key order of its embedded data; the template's tojson keeps key order.
        self.assertEqual(list(BASH_TOOL), ["function", "type"])
        self.assertEqual(list(BASH_TOOL["function"]), ["description", "name", "parameters"])
        self.assertEqual(list(BASH_TOOL["function"]["parameters"]), ["properties", "required", "type"])
        self.assertEqual(list(BASH_TOOL["function"]["parameters"]["properties"]["command"]), ["description", "type"])

    def test_qwen_prompt_matches_v6_offline(self):
        tok = FakeTokenizer.family("qwen3")
        adapter = get_adapter("Qwen/Qwen3-8B")
        for mode in ("off", "on"):
            with self.subTest(mode=mode):
                text = adapter.prompt_text(tok, [user(BROAD_C755)], [BASH_TOOL], mode == "on")
                self.assertEqual(text, V6_C755[mode]["text"])

    def test_qwen_prompt_matches_v6(self):
        tok = _real_qwen3_8b_tokenizer(self)
        adapter = get_adapter("Qwen/Qwen3-8B")
        for mode in ("off", "on"):
            with self.subTest(mode=mode):
                v6_text = tok.apply_chat_template([user(BROAD_C755)], tools=[BASH_TOOL], tokenize=False,
                                                  add_generation_prompt=True, enable_thinking=(mode == "on"))
                text = adapter.prompt_text(tok, [user(BROAD_C755)], [BASH_TOOL], mode == "on")
                self.assertEqual(text, v6_text)
                self.assertEqual(tok.encode(text, add_special_tokens=False), V6_C755[mode]["ids"])

    def test_story_messages_render_like_v6(self):
        story = [user("Fix the bug."), {"role": "assistant", "tool_call": "ls"}, {"role": "tool", "content": "README.md\n"},
                 {"role": "assistant", "tool_call": "cat README.md"}, {"role": "tool", "content": "# Project"}]
        tok = FakeTokenizer.family("qwen3")
        want = tok.apply_chat_template(v6_hf(story), tools=[BASH_TOOL], tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)
        self.assertTrue(want.endswith(v6_next_block("off")))
        self.assertEqual(get_adapter("Qwen/Qwen3-8B").prompt_text(tok, story, [BASH_TOOL], False), want)

    def test_template_without_tools_raises(self):
        plain = FakeTokenizer("{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}", eos_token="</s>")
        for tok_name, tok in (("olmo2 template", FakeTokenizer.family("olmo2")), ("plain template", plain)):
            for name in ("qwen3", "llama3", "olmo2", "olmo3", "generic"):
                with self.subTest(template=tok_name, adapter=name):
                    with self.assertRaisesRegex(ValueError, "chat template ignores tools"):
                        get_adapter("some/model", name).prompt_text(tok, [user("hi")], [BASH_TOOL], False)

    def test_tool_name_missing_raises(self):
        tok = FakeTokenizer("{% if tools %}TOOLS {{ tools | length }}\n{% endif %}{% for m in messages %}{{ m.content }}\n"
                            "{% endfor %}", eos_token="</s>")
        with self.assertRaisesRegex(ValueError, "chat template ignores tools"):
            get_adapter("some/model", "generic").prompt_text(tok, [user("hi")], [BASH_TOOL], False)

    def test_llama_prompt_puts_tools_in_user_turn(self):
        adapter, tok = bound("llama3", "llama3_1", "meta-llama/Llama-3.1-8B-Instruct")
        text = adapter.prompt_text(tok, [user("hi")], [BASH_TOOL], False)
        self.assertTrue(text.startswith("<|begin_of_text|><|start_header_id|>system<|end_header_id|>"))
        self.assertIn('"name": "bash"', text)
        self.assertTrue(text.endswith("hi<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"))

    def test_qwen3_8_prompt_has_no_reasoning_effort_line(self):
        tok = FakeTokenizer.family("qwen3_8")
        raw = tok.apply_chat_template([user("hi")], tools=[BASH_TOOL], tokenize=False, add_generation_prompt=True,
                                      enable_thinking=True)
        self.assertIn("Reasoning effort", raw)                  # the template's default (xhigh) adds the line
        adapter = get_adapter("Qwen/Qwen3.8-27B")
        for think in (True, False):
            with self.subTest(think=think):
                text = adapter.prompt_text(tok, [user("hi")], [BASH_TOOL], think)
                self.assertNotIn("Reasoning effort", text)
                self.assertNotIn("Reasoning effort", adapter.tool_result_text(["x"], think))

    def test_olmo3_prompt_keeps_template_system_text(self):
        adapter, tok = bound("olmo3", "olmo3", "allenai/Olmo-3-7B-Instruct")
        text = adapter.prompt_text(tok, [user("hi")], [BASH_TOOL], False)
        self.assertTrue(text.startswith("<|im_start|>system\nYou are a helpful function-calling AI assistant."))
        self.assertIn('"name": "bash"', text)
        self.assertTrue(text.endswith("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"))


class ToolResultTest(unittest.TestCase):
    OUTPUTS = (["a"], ["  padded\n", "", "two\nlines  "])

    def test_qwen_tool_result_matches_v6(self):
        tok = FakeTokenizer.family("qwen3")
        adapter = get_adapter("Qwen/Qwen3-8B")
        adapter.prompt_text(tok, [user("hi")], [BASH_TOOL], False)
        for think in (False, True):
            mode = "on" if think else "off"
            self.assertEqual(adapter.next_turn_header(think), v6_next_block(mode))
            for outs in self.OUTPUTS:
                with self.subTest(think=think, outs=outs):
                    self.assertEqual(adapter.tool_result_text(outs, think), v6_tool_text(outs, mode))

    def test_append_only_matches_template(self):
        # prompt + the call as the template writes it + tool_result_text == the template's own rendering.
        # Not Qwen3: its template drops the empty think block from earlier turns (v6 kept the generated tokens).
        cases = [("qwen3", "qwen3_5", (False, True)), ("qwen3", "qwen3_8", (False, True)), ("qwen3", "mimo", (False,)),
                 ("llama3", "llama3_1", (False,)), ("generic", "llama3_1", (False,)), ("generic", "mimo", (False,)),
                 ("generic", "qwen3_5", (False,)), ("olmo3", "olmo3", (False,)), ("generic", "olmo3", (False,))]
        for name, family, thinks in cases:
            adapter, tok = bound(name, family)
            for think in thinks:
                kw = {"enable_thinking": think} if adapter.supports_thinking else {}
                if family == "qwen3_8":
                    kw["reasoning_effort"] = "medium"
                for outs in self.OUTPUTS:
                    if family == "llama3_1":
                        outs = outs[:1]                             # Llama 3.1: one tool call per turn
                    with self.subTest(adapter=name, family=family, think=think, outs=outs):
                        cmds = [f"cmd {i}" for i in range(len(outs))]
                        prompt = adapter.prompt_text(tok, [user("hi")], [BASH_TOOL], think)
                        tail = adapter.tool_result_text(outs, think)
                        msgs = [user("hi"), {"role": "assistant", "content": "", "tool_calls": [bash_call(c) for c in cmds]}]
                        msgs += [{"role": "tool", "content": o} for o in outs]
                        full = tok.apply_chat_template(msgs, tools=[BASH_TOOL], tokenize=False, add_generation_prompt=True, **kw)
                        self.assertTrue(full.startswith(prompt))
                        self.assertTrue(full.endswith(tail))
                        turn = full[len(prompt):len(full) - len(tail)]
                        self.assertEqual(adapter.parse_turn(turn, think), (cmds, False))
                        self.assertTrue(tail.endswith(adapter.next_turn_header(think)))

    def test_trim_follows_the_template(self):
        q3, _ = bound("qwen3", "qwen3")
        q35, _ = bound("qwen3", "qwen3_5")
        self.assertIn("\n<tool_response>\n  padded\n\n</tool_response>", q3.tool_result_text(["  padded\n"], False))
        self.assertIn("\n<tool_response>\npadded\n</tool_response>", q35.tool_result_text(["  padded\n"], False))
        self.assertEqual(q35.next_turn_header(True), "<|im_start|>assistant\n<think>\n")
        self.assertEqual(q35.next_turn_header(False), "<|im_start|>assistant\n<think>\n\n</think>\n\n")

    def test_llama_results_in_ipython_turn(self):
        adapter, _ = bound("llama3", "llama3_1", "meta-llama/Llama-3.1-8B-Instruct")
        self.assertEqual(adapter.tool_result_text(["a\nb"], False),
                         '<|start_header_id|>ipython<|end_header_id|>\n\n"a\\nb"<|eot_id|>'
                         "<|start_header_id|>assistant<|end_header_id|>\n\n")

    def test_olmo3_results_in_environment_turn(self):
        adapter, _ = bound("olmo3", "olmo3", "allenai/Olmo-3-7B-Instruct")
        self.assertEqual(adapter.tool_result_text(["a\nb", "c"], False),
                         "\n<|im_start|>environment\na\nb<|im_end|>\n<|im_start|>environment\nc<|im_end|>\n"
                         "<|im_start|>assistant\n")
        self.assertEqual(adapter.next_turn_header(False), "<|im_start|>assistant\n")

    def test_generic_matches_llama_adapter(self):
        generic, _ = bound("generic", "llama3_1")
        llama, _ = bound("llama3", "llama3_1")
        self.assertEqual(generic.tool_result_text(["out"], False), llama.tool_result_text(["out"], False))
        self.assertEqual(generic.next_turn_header(False), llama.next_turn_header(False))

    def test_generic_rejects_history_rewrite(self):
        adapter, _ = bound("generic", "qwen3")              # Qwen3 drops the empty think block of earlier turns
        with self.assertRaisesRegex(ValueError, "rewrites earlier turns"):
            adapter.tool_result_text(["out"], False)

    def test_needs_bind(self):
        for name in ("qwen3", "llama3", "olmo3", "generic"):
            adapter = get_adapter("some/model", name)
            with self.subTest(adapter=name):
                with self.assertRaisesRegex(RuntimeError, "bind"):
                    adapter.tool_result_text(["x"], False)
                with self.assertRaisesRegex(RuntimeError, "bind"):
                    adapter.next_turn_header(False)

    def test_think_must_be_bool(self):
        # v6 wrote modes as "on"/"off"; bool("off") is True, so a string must not pass as a mode.
        for name, family in (("qwen3", "qwen3"), ("llama3", "llama3_1"), ("generic", "mimo"), ("olmo3", "olmo3")):
            adapter, tok = bound(name, family)
            with self.subTest(adapter=name):
                with self.assertRaises(TypeError):
                    adapter.prompt_text(tok, [user("hi")], [BASH_TOOL], "off")
                with self.assertRaises(TypeError):
                    adapter.parse_turn("hi", "off")
                with self.assertRaises(TypeError):
                    adapter.tool_result_text(["x"], "off")

    def test_no_outputs_raises(self):
        adapter, _ = bound("qwen3", "qwen3")
        with self.assertRaises(ValueError):
            adapter.tool_result_text([], False)


class FamilyTest(unittest.TestCase):
    def test_tool_formats(self):
        for family, fmt in TOOL_FORMATS.items():
            with self.subTest(family=family):
                adapter, _ = bound("generic", family)
                self.assertEqual(adapter.tool_format, fmt)
        with self.assertRaisesRegex(ValueError, "chat template ignores tools"):
            bound("generic", "olmo2")

    def test_family_adapters_check_the_format(self):
        with self.assertRaisesRegex(ValueError, "qwen3"):
            bound("qwen3", "llama3_1")
        with self.assertRaisesRegex(ValueError, "llama3"):
            bound("llama3", "qwen3")
        with self.assertRaisesRegex(ValueError, "olmo3"):
            bound("olmo3", "qwen3_5")

    def test_thinking_support(self):
        for family, expected in (("qwen3", True), ("qwen3_5", True), ("qwen3_8", True), ("mimo", False)):
            with self.subTest(family=family):
                self.assertEqual(bound("qwen3", family)[0].supports_thinking, expected)
        for name, family in (("qwen3", "mimo"), ("llama3", "llama3_1"), ("generic", "qwen3_5"), ("olmo3", "olmo3")):
            with self.subTest(adapter=name, family=family):
                adapter, tok = bound(name, family)
                self.assertFalse(adapter.supports_thinking)
                with self.assertRaises(ValueError):
                    adapter.prompt_text(tok, [user("hi")], [BASH_TOOL], True)
                with self.assertRaises(ValueError):
                    adapter.next_turn_header(True)

    def test_thinking_flags_before_bind(self):
        # Before bind: the family default, never an error.
        defaults = {"Qwen/Qwen3-8B": (True, False), "XiaomiMiMo/MiMo-7B-RL": (True, False),
                    "meta-llama/Llama-3.1-8B-Instruct": (False, False), "allenai/Olmo-3-7B-Instruct": (False, False),
                    "allenai/OLMo-2-1124-7B-Instruct": (False, False), "some/model": (False, False)}
        for model_id, (supports, emits) in defaults.items():
            with self.subTest(model=model_id):
                adapter = get_adapter(model_id)
                self.assertIs(adapter.supports_thinking, supports)
                self.assertIs(adapter.emits_thinking, emits)

    def test_emits_thinking_after_bind(self):
        for name, family, expected in (("qwen3", "qwen3", False), ("qwen3", "qwen3_5", False), ("qwen3", "qwen3_8", False),
                                       ("qwen3", "mimo", True), ("llama3", "llama3_1", False), ("generic", "mimo", False),
                                       ("olmo3", "olmo3", False)):
            with self.subTest(adapter=name, family=family):
                self.assertIs(bound(name, family)[0].emits_thinking, expected)

    def test_turn_end_ids(self):
        qwen, tok = bound("qwen3", "qwen3")
        self.assertEqual(qwen.turn_end_ids(tok), {151645, 151643})
        llama, tok = bound("llama3", "llama3_1")
        self.assertEqual(llama.turn_end_ids(tok), {128009, 128008, 128001})
        olmo3, tok = bound("olmo3", "olmo3")
        self.assertEqual(olmo3.turn_end_ids(tok), {100265, 100257})
        generic, tok = bound("generic", "llama3_1")
        self.assertEqual(generic.turn_end_ids(tok), {128009})
        generic, tok = bound("generic", "mimo")
        self.assertEqual(generic.turn_end_ids(tok), {151645})

    def test_tool_open_ids(self):
        qwen, tok = bound("qwen3", "qwen3")
        self.assertEqual(qwen.tool_open_ids(tok), [151657])
        llama, tok = bound("llama3", "llama3_1")
        self.assertEqual(llama.tool_open_ids(tok), [128010, tok.encode('{"name"', add_special_tokens=False)[0]])
        olmo3, tok = bound("olmo3", "olmo3")
        self.assertEqual(olmo3.tool_open_ids(tok), [100268])
        generic, tok = bound("generic", "qwen3_5")
        self.assertEqual(generic.tool_open_ids(tok), [tok.convert_tokens_to_ids("<tool_call>")])
        generic, tok = bound("generic", "mimo", tool_call_regex=r"<call>(.*?)</call>")
        self.assertEqual(generic.tool_open_ids(tok), [])


class LayerTest(unittest.TestCase):
    def test_resolve_layer(self):
        self.assertEqual(resolve_layer(0.667, 36), 24)
        self.assertEqual(resolve_layer(0.5, 36), 18)
        self.assertEqual(resolve_layer(0.667, 40), 27)
        with self.assertRaises(ValueError):
            resolve_layer(1.5, 36)

    def test_decoder_layers(self):
        import torch

        def module(**children):
            m = torch.nn.Module()
            for key, child in children.items():
                setattr(m, key, child)
            return m

        def layers():
            return torch.nn.ModuleList([torch.nn.Identity(), torch.nn.Identity()])

        causal = module(model=module(layers=layers()))                                    # *ForCausalLM
        cond_gen = module(model=module(language_model=module(layers=layers()),            # Qwen3_5ForConditionalGeneration
                                       visual=module(blocks=layers())))
        top_lm = module(language_model=module(layers=layers()))
        both = module(model=module(layers=layers(), language_model=module(layers=layers())))
        adapter = get_adapter("Qwen/Qwen3.5-9B")
        self.assertIs(adapter.decoder_layers(causal), causal.model.layers)
        self.assertIs(adapter.decoder_layers(cond_gen), cond_gen.model.language_model.layers)
        self.assertIs(adapter.decoder_layers(top_lm), top_lm.language_model.layers)
        self.assertIs(adapter.decoder_layers(both), both.model.layers)                    # first path wins

        class NoLayers(torch.nn.Module):
            pass

        with self.assertRaisesRegex(ValueError, "NoLayers"):
            get_adapter("some/model").decoder_layers(NoLayers())


class AutoAdapterTest(unittest.TestCase):
    def test_auto_adapter(self):
        cases = {
            "Qwen/Qwen3-8B": "qwen3", "Qwen/Qwen3-4B": "qwen3", "Qwen/Qwen3.5-9B": "qwen3", "Qwen/Qwen3.8-27B": "qwen3",
            "XiaomiMiMo/MiMo-7B-RL": "qwen3",
            "meta-llama/Llama-3.1-8B-Instruct": "llama3", "unsloth/Llama-3.1-8B-Instruct": "llama3",
            "unsloth/Meta-Llama-3.1-8B-Instruct": "llama3",
            "allenai/OLMo-2-1124-7B-Instruct": "olmo2", "allenai/Olmo-3-7B-Instruct": "olmo3",
            "mistralai/Mistral-7B-Instruct-v0.3": "generic", "Qwen/Qwen2.5-7B-Instruct": "generic",
        }
        for model_id, name in cases.items():
            with self.subTest(model=model_id):
                self.assertEqual(get_adapter(model_id).name, name)
                self.assertEqual(get_adapter(model_id, "auto").name, name)

    def test_named_adapter(self):
        self.assertEqual(get_adapter("Qwen/Qwen3-8B", "generic").name, "generic")
        self.assertEqual(get_adapter("my/local-model", "qwen3").name, "qwen3")
        with self.assertRaisesRegex(ValueError, "unknown adapter"):
            get_adapter("Qwen/Qwen3-8B", "qwen")

    def test_new_instance_each_call(self):
        self.assertIsNot(get_adapter("Qwen/Qwen3-8B"), get_adapter("Qwen/Qwen3-8B"))


# ------------------------------------------------------------------ the real tokenizer (cache, else Hub)
def _offline_or_missing(error):
    """True if the error chain shows the files are not cached and the Hub cannot be reached (no network, offline)."""
    kinds = [ConnectionError, TimeoutError, socket.gaierror]
    try:
        import requests
        kinds += [requests.exceptions.ConnectionError, requests.exceptions.Timeout]
    except ImportError:
        pass
    try:
        import httpx
        kinds.append(httpx.TransportError)
    except ImportError:
        pass
    try:
        from huggingface_hub.errors import LocalEntryNotFoundError, OfflineModeIsEnabled
        kinds += [LocalEntryNotFoundError, OfflineModeIsEnabled]
    except ImportError:
        pass
    seen = set()
    while error is not None and id(error) not in seen:
        if isinstance(error, tuple(kinds)):
            return True
        seen.add(id(error))
        error = error.__cause__ or error.__context__
    return False


def _hub_offline():
    return os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in ("1", "true", "yes", "on")


def _real_qwen3_8b_tokenizer(test):
    """The real Qwen/Qwen3-8B tokenizer at the v6 revision: from the local cache, else the Hub.

    Skips only when a prerequisite is missing (transformers not installed; not cached and offline or no network).
    Any other loader failure (bad revision, incompatible tokenizer) fails the test.
    """
    try:
        from transformers import AutoTokenizer
    except ImportError:
        test.skipTest("transformers is not installed")
    try:
        return AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", revision=V6_REV, local_files_only=True)
    except Exception as error:
        if not _offline_or_missing(error):
            raise
    if _hub_offline():
        test.skipTest("HF_HUB_OFFLINE is set and Qwen/Qwen3-8B is not cached")
    try:
        socket.create_connection(("huggingface.co", 443), timeout=5).close()
    except OSError:
        test.skipTest("no network and Qwen/Qwen3-8B is not cached")
    try:
        return AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", revision=V6_REV)
    except Exception as error:
        if _offline_or_missing(error):
            test.skipTest(f"lost the connection to the Hub: {type(error).__name__}")
        raise


class RealTokenizerSkipTest(unittest.TestCase):
    def test_only_offline_errors_skip(self):
        def chained(outer, inner):
            try:
                try:
                    raise inner
                except BaseException as e:
                    raise outer from e
            except BaseException as e:
                return e

        self.assertTrue(_offline_or_missing(chained(OSError("We couldn't connect"), ConnectionRefusedError())))
        self.assertTrue(_offline_or_missing(socket.gaierror("no DNS")))
        try:
            from huggingface_hub.errors import LocalEntryNotFoundError
        except ImportError:
            pass
        else:
            self.assertTrue(_offline_or_missing(chained(OSError("not cached"), LocalEntryNotFoundError("missing"))))
        self.assertFalse(_offline_or_missing(ValueError("Unrecognized model in Qwen/Qwen3-8B")))
        self.assertFalse(_offline_or_missing(OSError("0000 is not a valid git identifier")))
        self.assertFalse(_offline_or_missing(chained(OSError("bad file"), KeyError("vocab"))))


if __name__ == "__main__":
    unittest.main()
