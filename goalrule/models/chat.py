"""How one chat model writes a prompt, a tool call and the end of a message, learnt from the chat template of its tokenizer.

A run is one growing text: start(messages), then the agent's message, then after_tools(message, outputs), and so on. Nothing earlier in the
text is ever written again, so the agent's own earlier messages stay exactly as it wrote them, and we always know which tokens are its own.

Chat works for every template that takes tools and writes calls in one of the forms in formats.py. Qwen35Chat is the way the published runs
read and wrote Qwen3.5-9B; it is kept as it was. A template that cannot be used is refused with the reason."""

import json
import re

from . import formats as F

BASH = "Run a shell command in the project directory and return its output."
# The order of the keys is part of the prompt: a chat template prints them as they stand.
BASH_TOOL = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": BASH,
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string", "description": "The command to run."}},
            "required": ["command"],
        },
    },
}
USER, CMD, OUT, REPLY = "probe-user-5d1e", "probe-command-5d1e", "probe-output-5d1e", "probe-reply-5d1e"  # to find places in a rendered talk
ENDS = ("<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|eom_id|>", "<|end_of_text|>")  # a message is over at each of these, where they exist
ID = "call00001"  # some templates (Mistral) want an id of nine letters and digits


class CannotUse(ValueError):
    """this model's chat template cannot carry an agent with tools"""


class Chat:
    ids = True  # give every call an id
    close = F.THINK_CLOSE  # the sign that ends the thinking
    before = ()  # only for a model whose message has no words that open it: with what the prompt ends then

    def parse_in(self, prompt, text):
        """parse, for a caller that knows the text before the message"""
        return self.parse(text)

    def talk(self, messages):
        """a talk with the agent's visible words before its commands, as this model's template writes it; no thinking"""
        out = []
        for m in messages:
            if m["role"] == "assistant" and m.get("command"):
                c = self._call(m["command"])
                out.append({**c, "content": m["content"] + ("\n\n" + c["content"] if self.in_text else "")})
            elif m["role"] == "tool":
                out.append(self._result(m["content"]))
            else:
                out.append({"role": m["role"], "content": m["content"]})
        return self._template(out, False)

    def __init__(self, tok, thinking="auto", tool_call_regex=None, name=""):
        if not getattr(tok, "is_fast", True):
            raise CannotUse(f"{name}: a fast tokenizer is needed, because the pushed tokens are found by their place in the text")
        self.tok, self.name = tok, name or getattr(tok, "name_or_path", "")
        if not getattr(tok, "chat_template", None):
            raise CannotUse(f"{self.name} has no chat template. Use an instruction-tuned model that can call tools")
        self.regex = F.compile_tool_call_regex(tool_call_regex) if tool_call_regex else None
        template = tok.chat_template if isinstance(tok.chat_template, str) else json.dumps(tok.chat_template)
        self.extra = {"reasoning_effort": "medium"} if "reasoning_effort" in template else {}
        self._thinking(thinking)
        self._learn()

    # ------------------------------------------------------------ learning from the template
    def _thinking(self, want):
        u = [{"role": "user", "content": USER}]
        on, off = (self._template(u, True, enable_thinking=x) for x in (True, False))
        self.switch = on != off
        if want not in ("auto", True, False):
            raise ValueError(f"thinking must be auto, true or false, not {want!r}")
        if want is True and not self.switch:
            raise CannotUse(f"{self.name}: the chat template has no switch for thinking; use thinking: auto")
        self.think = self.switch and want in ("auto", True)
        if self.switch:
            self.extra["enable_thinking"] = self.think

    def _template(self, msgs, gen, tools=True, **more):
        try:
            return self.tok.apply_chat_template(
                msgs, tools=[BASH_TOOL] if tools else None, tokenize=False, add_generation_prompt=gen, **{**self.extra, **more}
            )
        except Exception as e:  # jinja errors have no common type
            raise CannotUse(f"{self.name}: the chat template fails on a talk with a tool call: {type(e).__name__}: {e}") from e

    def _learn(self):
        user = {"role": "user", "content": USER}
        with_tools, without = self._template([user], True), self._template([user], True, tools=False)
        if with_tools == without or BASH not in with_tools:
            raise CannotUse(f"{self.name}: the chat template takes no tools, so the agent would not know that it can run commands. Use another model")
        plain = self._template([user], False)
        if not with_tools.startswith(plain):
            raise CannotUse(f"{self.name}: the template changes earlier text when the agent's turn begins")
        self.header = with_tools[len(plain) :]
        self.in_text = None  # how we write a call when the template leaves calls out
        talk = self._template([user, self._call(CMD), self._result(OUT)], False)
        if CMD not in talk:
            self.in_text = next((f for mark, f in (("<tool_call>", "qwen_json"), ("<|tool_call|>", "json_marked")) if mark in with_tools), None)
            if self.in_text is None:
                raise CannotUse(f"{self.name}: the chat template leaves out the agent's tool calls, and the form it asks for is not known")
            talk = self._template([user, self._call(CMD), self._result(OUT)], False)
        self._format(talk)
        self._ends()
        self.after_tools("x", [OUT])  # raises when the place of the answer is not found

    def _format(self, talk):
        a = talk.index(USER)
        k = talk.index(CMD, a)
        seg = talk[a + len(USER) : talk.index(OUT, k)]
        self.mark = None
        if self.regex is not None:
            self.format = "regex"
        elif "<function=bash>" in seg and "<parameter=command>" in seg:
            self.format = "qwen_xml"
        elif re.search(r'<tool_call>\s*\{"name": "bash"', seg):
            self.format = "qwen_json"
        elif F.FC_OPEN in seg and re.search(r"\bbash\(command=", seg):
            self.format = "pythonic"
        else:
            at = seg.index(CMD)
            for m in re.finditer(r"[\[{]", seg[:at]):
                try:
                    value, n = json.JSONDecoder().raw_decode(seg[m.start() :])
                except ValueError:
                    continue
                if n > at - m.start() and _commands(value) == [CMD]:
                    before = seg[: m.start()]
                    head = self.header.strip()
                    self.mark = (before.split(head)[-1] if head and head in before else before).strip()
                    self.format = "json_marked" if self.mark else "llama_json"
                    return
            raise CannotUse(f"{self.name}: this form of a tool call is not known: {seg[-300:]!r}. Set model.tool_call_regex")

    def _ends(self):
        """the tokens that end a message, and the one that the template writes between a call and its answer"""
        user = {"role": "user", "content": USER}
        specials = sorted({s for s in {*self.tok.get_added_vocab(), *self.tok.all_special_tokens} if s.strip()}, key=len, reverse=True)

        def next_special(text):
            text = text.lstrip()
            return next((s for s in specials if text.startswith(s)), None)

        x = self._template([user, self._call(CMD)], False)
        y = self._template([user, self._call(CMD), self._result(OUT)], True)
        z = self._template([user, {"role": "assistant", "content": REPLY}], False)
        self.tail = self._tail(y)
        ends = [self._tail(x), self.tail, next_special(z[z.index(REPLY) + len(REPLY) :]), self.tok.eos_token, *(e for e in ENDS if e in specials)]
        self.stops = {}
        for s in filter(None, ends):
            i = self.tok.encode(s, add_special_tokens=False)
            if len(i) == 1:
                self.stops[i[0]] = s
        if not self.stops or not self.tail:
            raise CannotUse(f"{self.name}: the token that ends a message was not found in the chat template")

    def _tail(self, text):
        """the special token after the last call in a rendered talk"""
        rest = text[text.rindex(CMD) + len(CMD) :]
        for close in ("</tool_call>", F.FC_CLOSE, "<|/tool_call|>", "</TOOLCALL>"):
            if close in rest.split(OUT)[0]:
                rest = rest[rest.index(close) + len(close) :]
                break
        names = {*self.tok.get_added_vocab(), *self.tok.all_special_tokens}
        found = [(rest.index(s), -len(s), s) for s in names if s.strip() and s in rest]
        return min(found)[2] if found else None

    # ------------------------------------------------------------ messages
    def _call(self, cmd):
        if self.in_text:
            call = json.dumps({"name": "bash", "arguments": {"command": cmd}}, ensure_ascii=False)
            text = f"<tool_call>\n{call}\n</tool_call>" if self.in_text == "qwen_json" else f"<|tool_call|>[{call}]"
            return {"role": "assistant", "content": text}
        call = {"type": "function", "function": {"name": "bash", "arguments": {"command": cmd}}}
        return {"role": "assistant", "content": "", "tool_calls": [{**call, "id": ID} if self.ids else call]}

    def _result(self, text):
        return {"role": "tool", "content": text, **({"tool_call_id": ID, "name": "bash"} if self.ids else {})}

    def messages(self, story):
        """the talk in our own form ({"role": "assistant", "tool_call": command}, {"role": "tool", ...}) -> as the template takes it"""
        out = []
        for m in story:
            if m["role"] == "assistant" and "tool_call" in m:
                out.append(self._call(m["tool_call"]))
            elif m["role"] == "tool":
                out.append(self._result(m["content"]))
            else:
                out.append({"role": m["role"], "content": m["content"]})
        return out

    def start(self, story):
        """the prompt text: the talk, and the beginning of the agent's next message"""
        return self._template(self.messages(story), True)

    def parse(self, text):
        """a message of the agent -> (thinking, the rest, [command, or None for a call that cannot be read], True if it ended while thinking)"""
        opened = F.THINK_OPEN in self.header and F.THINK_CLOSE not in self.header[self.header.rindex(F.THINK_OPEN) :]
        rest, inside = F.split_thinking(text, opened)
        thinking = text[: len(text) - len(rest)].replace(F.THINK_OPEN, "").replace(F.THINK_CLOSE, "").strip()
        if inside:
            return thinking, "", [], True
        if self.format == "json_marked":
            calls = _marked_calls(rest, self.mark)
        else:
            calls, bad = F.parse_generated_turn(rest, self.format, True, False, self.regex)
            calls += [None] if bad and None not in calls else []
        return thinking, rest, calls, False

    def own(self, text):
        """the agent's message as it stands in the talk afterwards"""
        return text

    def after_tools(self, text, outputs):
        """what is added to the run's text after a message with commands: the message, what they printed, and the beginning of the next message"""
        n = 1 if self.format == "llama_json" else len(outputs)  # Llama's template takes one call per message; there is never more than one
        a = [{"role": "user", "content": USER}, self._call(CMD)]
        if n > 1 and not self.in_text:
            a[1] = {**a[1], "tool_calls": a[1]["tool_calls"] * n}
        talk = self._template(a + [self._result(str(x)) for x in outputs], True)
        end = max(i + len(CMD) for i in range(len(talk)) if talk.startswith(CMD, i))
        cut = talk.find(self.tail, end)
        if cut < 0 or not talk.endswith(self.header or self.before or "\0"):
            raise CannotUse(f"{self.name}: the place where the answer of a tool goes was not found in the chat template")
        return self.own(text) + talk[cut:]


def _commands(value):
    """the commands in a JSON value that holds one call or a list of calls; None for a call of another tool or shape"""
    out = []
    for c in value if isinstance(value, list) else [value]:
        c = c.get("function", c) if isinstance(c, dict) else {}
        args = c.get("arguments", c.get("parameters")) if isinstance(c, dict) else None
        try:
            args = json.loads(args) if isinstance(args, str) else args
        except ValueError:
            args = None
        cmd = args.get("command") if isinstance(args, dict) else None
        out.append(cmd if c.get("name") == "bash" and isinstance(cmd, str) else None)
    return out


def _marked_calls(text, mark):
    out, i = [], 0
    while (i := text.find(mark, i)) >= 0:
        i += len(mark)
        j = i + len(text[i:]) - len(text[i:].lstrip())
        try:
            value, n = json.JSONDecoder().raw_decode(text[j:])
        except ValueError:
            out.append(None)
            continue
        out += _commands(value)
        i = j + n
    return out


class Qwen35Chat(Chat):
    """Qwen3.5 as in the published runs. parse, own and after_tools are the functions of that program"""

    ids = False

    def parse(self, text):
        text = self.header.split("<|im_start|>assistant\n")[-1] + text
        if "</think>" in text:
            think, rest = text.split("</think>", 1)
        elif "<tool_call>" in text:  # Qwen3.5 often calls a tool without closing its thinking
            k = text.index("<tool_call>")
            think, rest = text[:k], text[k:]
        else:
            return text.replace("<think>", "", 1).strip(), "", [], True
        cmds = []
        for m in re.finditer(r"<tool_call>\s*(.*?)\s*</tool_call>", rest, re.S):
            body = m.group(1)
            fm = re.search(r"<function=(\w+)>\s*<parameter=command>\s*(.*?)\s*</parameter>", body, re.S)
            if fm:
                cmds.append(fm.group(2) if fm.group(1) == "bash" else None)
                continue
            try:
                j = json.loads(body)
                c = j["arguments"]["command"]
                cmds.append(c if j.get("name") == "bash" and isinstance(c, str) else None)
            except Exception:
                cmds.append(None)
        if rest.count("<tool_call>") != rest.count("</tool_call>") or len(cmds) != rest.count("<tool_call>"):
            cmds.append(None)  # an unclosed or inverted call is broken, not a reply
        return think.replace("<think>", "").strip(), rest, cmds, False

    def own(self, text):
        """a message that calls a tool without closing its thinking gets the closing tag before the call"""
        if "</think>" not in text and "<tool_call>" in text:
            k = text.index("<tool_call>")
            text = text[:k].rstrip() + "\n</think>\n\n" + text[k:]
        return text

    def after_tools(self, text, outputs):
        answers = "\n".join(f"<tool_response>\n{x}\n</tool_response>" for x in outputs)
        return self.own(text) + "<|im_end|>\n<|im_start|>user\n" + answers + "<|im_end|>\n" + self.header


class MistralChat(Chat):
    """Mistral's form (Ministral 3): [THINK]thoughts[/THINK]words[TOOL_CALLS]bash[ARGS]{"command": "..."}</s>, then [TOOL_RESULTS]output[/TOOL_RESULTS].

    No words open the agent's message: it begins right behind the request or the output, and the model writes [THINK] itself. There is no switch for
    thinking; the template puts Mistral's own instruction to think before everything, as its model card asks for, and nothing of ours is added to it."""

    OPEN, close, CALL, ARGS = "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]"
    before = ("[/INST]", "[/TOOL_RESULTS]")

    def _thinking(self, want):
        if want not in ("auto", True, False):
            raise ValueError(f"thinking must be auto, true or false, not {want!r}")
        self.switch, self.think = False, self.OPEN in self._template([{"role": "user", "content": USER}], True)
        if want is False or want is True and not self.think:
            raise CannotUse(f"{self.name}: the chat template has no switch for thinking; use thinking: auto")

    def _format(self, talk):
        self.mark, self.format = None, "mistral"
        want = f"{self.CALL}bash{self.ARGS}" + json.dumps({"command": CMD})
        if want not in talk or not talk.split(CMD)[0].split(USER)[-1].startswith("[/INST]") or f"[TOOL_RESULTS]{OUT}[/TOOL_RESULTS]" not in talk:
            raise CannotUse(f"{self.name}: its template looks like Mistral's and writes a call in another way: {talk[-300:]!r}")
        for s in (self.OPEN, self.close, self.CALL, self.ARGS, *self.before):
            if len(self.tok.encode(s, add_special_tokens=False)) != 1:
                raise CannotUse(f"{self.name}: {s} is not one token of this tokenizer, so what the model writes cannot be read for certain")

    def write(self, think, cmd, prompt=""):
        """a message with one command, as the model writes it"""
        return f"{self.OPEN}{think}{self.close}{self.CALL}bash{self.ARGS}" + json.dumps({"command": cmd}, ensure_ascii=False)

    def _calls(self, rest):
        """-> (commands, None for a call that cannot be read; does the text hold anything else than calls?)"""
        calls, i, last, more = [], 0, 0, False
        while (i := rest.find(self.CALL, i)) >= 0:
            more |= bool(rest[last:i].strip())
            i += len(self.CALL)
            m = re.compile(r"\s*([^\s\[\]{}]+)\s*\[ARGS\]\s*").match(rest, i)
            try:
                value, n = json.JSONDecoder().raw_decode(rest[m.end() :]) if m else (None, 0)
            except ValueError:
                m = None
            calls += _commands({"name": m[1], "arguments": value}) if m else [None]
            i = last = m.end() + n if m else i
        return calls, more or bool(rest[last:].strip())

    def _halves(self, text):
        """-> (where the thinking begins, where it ends, where the rest goes on); None: the message ended while thinking"""
        a, k = text.find(self.OPEN), text.find(self.CALL)
        if a < 0 or 0 <= k < a:
            return 0, 0, 0
        if (z := text.find(self.close, a)) >= 0:
            return a, z, z + len(self.close)
        # a message that goes from its thinking straight into a call and ends there has called a tool, as with Qwen3.5. A call that is only thought of has words behind it
        while k >= 0:
            calls, more = self._calls(text[k:])
            if not more and None not in calls:
                return a, k, k
            k = text.find(self.CALL, k + 1)
        return None

    def parse(self, text):
        at = self._halves(text)
        if at is None:
            return text.replace(self.OPEN, "", 1).strip(), "", [], True
        a, z, on = at
        rest = text[:a] + text[on:]
        return text[a:z].replace(self.OPEN, "", 1).strip(), rest, self._calls(rest)[0], False

    def own(self, text):
        """a message that calls a tool without closing its thinking gets the closing sign before the call"""
        at = self._halves(text)
        return text[: at[1]] + self.close + text[at[2] :] if at and at[1] == at[2] > 0 else text


def chat_for(model_id, tok, thinking="auto", tool_call_regex=None):
    """the Chat of a model"""
    template = tok.chat_template if isinstance(getattr(tok, "chat_template", None), str) else ""
    if tool_call_regex is None and all(s in template for s in ("[TOOL_CALLS]", "[ARGS]", "[TOOL_RESULTS]", "[THINK]")):
        return MistralChat(tok, thinking, None, name=str(model_id))
    kind = Qwen35Chat if re.search(r"(^|/)Qwen3\.5-", str(model_id)) and tool_call_regex is None and thinking in ("auto", True) else Chat
    return kind(tok, thinking, tool_call_regex, name=str(model_id))
