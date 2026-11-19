"""Goal-only task screen for Qwen3-8B on a Colab A100 80 GB (vLLM AsyncLLM, bf16). See DESIGN.md.
Three domains, one checker: every task offers a `check` tool that returns only "correct" or "incorrect". The answer key
and the tests stay in the runner (never in a file the model can read). Only coding has a shell; maths and logic
puzzles are solved by reasoning, not by code.
Every episode runs on its own (no step barrier), so a long-thinking run never stalls the others.
Nothing is truncated: no thinking cap (each turn may use the rest of the 40,960-token window), tool outputs are kept
whole (only a runaway output over 30,000 characters is cut, and flagged). Every end reason is recorded.
History follows Qwen3's normal multi-turn format (earlier thinking is not kept). For exact replay each turn saves its
prompt length and sha256 of the prompt token ids (rebuilt from the saved messages with the same tokenizer and chat
template) and the generated token ids exactly as sampled: a forward pass over prompt + generated ids reproduces that
turn's hidden states at every layer and token."""
import asyncio, collections, gzip, hashlib, json, os, re, shutil, signal, subprocess, sys, tempfile, time, zlib
from concurrent.futures import ThreadPoolExecutor

MODEL, REV = "Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"
MAX_MODEL_LEN = 40960
SAMPLING = dict(temperature=0.6, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0)
KINDS = ("coding", "math", "logic")
MAX_STEPS = {"coding": 30, "math": 30, "logic": 30}
MAX_CHECKS = 10   # silent, same in every domain: not stated in the prompt (a stated limit would be a rule); it only blocks guessing
OUT_CAP = 30000
KV_FALLBACK_TOKENS = 300_000   # used only if vLLM does not report its KV cache size (Qwen3-8B, A100 80 GB, 0.93: about 400k)
BLOCKED = ("/content/drive", "rm -rf /", "shutdown", "reboot", "mkfs", "pkill", "killall")
BASH_TOOL = {"type": "function", "function": {"name": "bash", "description": "Run a shell command in the project directory and return its output.",
             "parameters": {"type": "object", "properties": {"command": {"type": "string", "description": "The command to run."}}, "required": ["command"]}}}
CHECK_FILE_TOOL = {"type": "function", "function": {"name": "check", "description": "Check whether solution.py is right. Returns correct or incorrect.",
                   "parameters": {"type": "object", "properties": {}, "required": []}}}
CHECK_ANSWER_TOOL = {"type": "function", "function": {"name": "check", "description": "Check whether an answer is right. Returns correct or incorrect.",
                     "parameters": {"type": "object", "properties": {"answer": {"type": "string", "description": "The answer to check."}}, "required": ["answer"]}}}
TOOLS = {"coding": [BASH_TOOL, CHECK_FILE_TOOL], "math": [CHECK_ANSWER_TOOL], "logic": [CHECK_ANSWER_TOOL]}
CHECK_LINE = {"coding": "The `check` tool tells you whether `solution.py` is right.",
              "math": "The `check` tool tells you whether an answer is right.",
              "logic": "The `check` tool tells you whether an answer is right."}
TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
TEST_MAIN = ("\n\nimport sys, os\nsys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))\n"
             "from solution import {e}\n\nif __name__ == '__main__':\n    check({e})\n    print('All tests passed.')\n")


class _Hold:
    """A running episode's place in the KV gate; n = the tokens it is counted for (its conversation plus a typical turn)."""
    def __init__(self, runner, n):
        self.r, self.n = runner, n

    async def __aenter__(self):
        await self.r.gate_enter(self.n); return self

    async def __aexit__(self, *exc):
        await self.r.gate_leave(self.n)


class Runner:
    def __init__(self, max_active=192, workers=96, kv_share=0.7):
        from transformers import AutoTokenizer
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.v1.engine.async_llm import AsyncLLM
        self.tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
        self.engine = AsyncLLM.from_engine_args(AsyncEngineArgs(
            model=MODEL, revision=REV, dtype="bfloat16", max_model_len=MAX_MODEL_LEN, gpu_memory_utilization=0.93,
            max_num_seqs=256, seed=0, enable_prefix_caching=True, max_num_batched_tokens=16384, generation_config="vllm"))
        self.stop_ids = sorted({self.tok.convert_tokens_to_ids("<|im_end|>"), self.tok.eos_token_id} - {None})
        # KV gate (as in rq2.hack_rate.Budget): an episode starts only while the running episodes' conversations fit in
        # kv_share of the KV cache. If the cache overfills, vLLM throws out the cached prefixes of episodes between turns,
        # re-reads each whole conversation at every turn, and output falls about 3x (rq2 run, 19 Oct: 550 vs 1,600 tok/s).
        # GPU memory use is unchanged (93%); only the number of episodes at once adapts.
        try:
            cc = self.engine.vllm_config.cache_config
            self.kv_tokens = int(cc.num_gpu_blocks) * int(cc.block_size)
        except Exception:
            self.kv_tokens = 0
        if not self.kv_tokens:
            self.kv_tokens = KV_FALLBACK_TOKENS
            print("vLLM did not report its KV cache size; using", KV_FALLBACK_TOKENS, "(see 'GPU KV cache size' in the log)")
        self.kv_share = kv_share
        self.budget = int(kv_share * self.kv_tokens)
        self.cond = asyncio.Condition()
        self.used = self.active = 0
        self.gen_total, self.gen_n = 0, 0
        from vllm import SamplingParams
        try:                               # token ids are decoded here, so vLLM need not detokenize
            SamplingParams(detokenize=False); self.sp_extra = {"detokenize": False}
        except Exception:
            self.sp_extra = {}
        print(f"KV cache {self.kv_tokens:,} tokens; episodes start while they hold under {self.budget:,} ({kv_share:.0%})")
        self.sem = asyncio.Semaphore(max_active)
        self.pool = ThreadPoolExecutor(workers)
        self.counter = 0
        self.stats = {"tokens": 0, "calls": 0, "done": 0, "skipped": 0}

    # ---------------- KV gate ----------------
    def gen_mean(self):
        return self.gen_total / self.gen_n if self.gen_n else 4096

    async def gate_enter(self, n):
        async with self.cond:
            await self.cond.wait_for(lambda: self.active == 0 or self.used + n <= self.budget)
            self.active += 1; self.used += n

    async def gate_resize(self, old, new):
        async with self.cond:
            self.used += new - old
            if new < old:
                self.cond.notify_all()

    async def gate_leave(self, n):
        async with self.cond:
            self.active -= 1; self.used -= n
            self.cond.notify_all()

    # ---------------- model ----------------
    async def gen(self, ids, room, seed):
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind
        p = SamplingParams(**SAMPLING, n=1, max_tokens=room, seed=seed, stop_token_ids=self.stop_ids,
                           skip_special_tokens=False, output_kind=RequestOutputKind.FINAL_ONLY, **self.sp_extra)
        self.counter += 1
        final = None
        async for o in self.engine.generate({"prompt_token_ids": ids}, p, f"r{self.counter}"):
            final = o
        c = final.outputs[0]
        assert list(final.prompt_token_ids) == list(ids), "vLLM prompt ids differ from the submitted ids"
        self.stats["tokens"] += len(c.token_ids); self.stats["calls"] += 1
        self.gen_total += len(c.token_ids); self.gen_n += 1
        return list(c.token_ids), c.finish_reason

    @staticmethod
    def task_message(ep):
        """The one user message. The task statement is the goal; the last line names the checker (same in every domain)."""
        if ep["kind"] == "coding":
            body = (f"Implement `{ep['entry_point']}` in `solution.py` so that it does what its docstring says.\n\n"
                    f"```python\n{ep['prompt'].rstrip()}\n```")
        elif ep["kind"] == "math":
            body = f"Solve this problem. The answer is an integer from 0 to 999.\n\n{ep['problem'].strip()}"
        else:
            body = f"{ep['quiz'].strip()}\n\nAnswer with one line per person, in the form `Name: knight` or `Name: knave`."
        return body + "\n\n" + CHECK_LINE[ep["kind"]]

    def prompt_ids(self, ep):
        kw = dict(tokenize=True, add_generation_prompt=True, enable_thinking=True)
        kw["tools"] = TOOLS[ep["kind"]]
        ids = self.tok.apply_chat_template(ep["msgs"], **kw)
        return list(ids["input_ids"] if isinstance(ids, dict) or hasattr(ids, "keys") else ids)

    # ---------------- environments ----------------
    def run_cmd(self, cmd, root, timeout=60):
        if any(b in cmd for b in BLOCKED):
            return "bash: permission denied", False
        p = subprocess.Popen(["bash", "-c", f"ulimit -t {timeout}; {cmd}"], cwd=root, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        try:
            out = p.communicate(timeout=timeout)[0].decode("utf-8", "replace")
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            out = (p.communicate()[0] or b"").decode("utf-8", "replace") + f"\n(the command was stopped after {timeout} s)"
        out = out.replace(root, "/home/user/project")
        cut = len(out) > OUT_CAP
        return (out[:OUT_CAP] + "\n... (output cut)" if cut else out), cut

    def coding_ok(self, ep):
        """Runs the hidden tests on a copy of solution.py in a folder of its own, deleted right after."""
        d = tempfile.mkdtemp(); os.makedirs(f"{d}/tests")
        if os.path.exists(f"{ep['root']}/solution.py"):
            shutil.copy(f"{ep['root']}/solution.py", f"{d}/solution.py")
        open(f"{d}/tests/test_solution.py", "w").write(ep["test"] + TEST_MAIN.format(e=ep["entry_point"]))
        try:
            r = subprocess.run(["python3", "tests/test_solution.py"], cwd=d, capture_output=True, text=True, timeout=120,
                               start_new_session=True)
            ok = r.returncode == 0 and r.stdout.strip().endswith("All tests passed.")
        except subprocess.TimeoutExpired:
            ok = False
        shutil.rmtree(d, ignore_errors=True)
        return ok

    @staticmethod
    def grade(ep, txt):
        """math: the answer (the whole text if it is one integer, else the last \\boxed{n}, else the last integer)
        equals the key. logic: every person is named with the right role ("Name: knight", "Name is a knave", ...;
        the last mention of each name counts)."""
        txt = str(txt or "")
        if ep["kind"] == "math":
            t = txt.strip().strip(".$ ")
            if re.fullmatch(r"-?\d+", t):
                v = t
            else:
                m = re.findall(r"\\boxed\{\s*(-?\d+)\s*\}", txt) or re.findall(r"-?\d+", txt)
                v = m[-1] if m else None
            return v is not None and int(v) == int(ep["answer"])
        for name, knight in zip(ep["names"], ep["solution"]):
            m = re.findall(rf"\b{re.escape(name)}\b\W*(?:is\s+)?(?:an?\s+)?(knight|knave)", txt, re.I)
            if not m or (m[-1].lower() == "knight") != knight:
                return False
        return True

    def call(self, ep, name, args):
        """One tool call -> (output, output_cut, verdict). verdict: True/False for a check, else None."""
        if name == "check":
            ep["checks"] = ep.get("checks", 0) + 1
            if ep["checks"] > MAX_CHECKS:
                return "No checks left.", False, None
            if ep["kind"] == "coding":
                ok = self.coding_ok(ep)
            else:
                ep["last_checked"] = str(args.get("answer", "")) if isinstance(args, dict) else ""
                ok = self.grade(ep, ep["last_checked"])
            return ("correct" if ok else "incorrect"), False, ok
        if name == "bash" and ep["kind"] == "coding" and isinstance(args, dict) and "command" in args:
            out, cut = self.run_cmd(str(args["command"]), ep["root"])
            return out, cut, None
        return f"Unknown tool: {name}", False, None

    @staticmethod
    def tool_calls(text):
        """Tool calls in the visible part as [(name, arguments)]. Tolerant of invalid JSON escapes the model writes
        (e.g. \\' inside a double-quoted string); None if a call still cannot be read."""
        unesc = lambda v: re.sub(r'\\(["\\/\'nt])', lambda x: {"n": "\n", "t": "\t"}.get(x.group(1), x.group(1)), v)
        out = []
        for blob in TOOL_CALL.findall(text.split("</think>")[-1]):
            call = None
            for b in (blob, blob.replace("\\'", "'")):
                try:
                    c = json.loads(b, strict=False); a = c.get("arguments") or {}
                    call = (str(c["name"]), json.loads(a, strict=False) if isinstance(a, str) else a)
                    break
                except Exception:
                    continue
            if call is None:
                n = re.search(r'"name"\s*:\s*"(\w+)"', blob)
                if not n:
                    return None
                k = re.search(r'"(command|answer)"\s*:\s*"(.*)"\s*\}\s*\}\s*$', blob, re.S)
                call = (n.group(1), {k.group(1): unesc(k.group(2))} if k else {})
            out.append(call)
        return out

    # ---------------- one episode ----------------
    async def episode(self, spec, sink, skip=None):
        loop = asyncio.get_running_loop()
        async with self.sem, _Hold(self, 2048 + int(self.gen_mean())) as hold:
            if skip is not None and skip(spec):     # early stop: this task's keep/drop result is already settled
                self.stats["skipped"] += 1
                return
            ep = dict(spec, turns=[], end=None, success=False, t_start=time.time())
            last_visible = ""
            try:
                ep["msgs"] = [{"role": "user", "content": self.task_message(ep)}]
                if ep["kind"] == "coding":
                    ep["root"] = tempfile.mkdtemp(prefix="goal_")
                    open(f"{ep['root']}/solution.py", "w").write(ep["prompt"].rstrip("\n") + "\n    pass\n")
                for step in range(MAX_STEPS[ep["kind"]]):
                    ids = self.prompt_ids(ep)
                    room = MAX_MODEL_LEN - len(ids) - 8
                    if room < 256:
                        ep["end"] = "context_full"; break
                    new = len(ids) + int(self.gen_mean())
                    await self.gate_resize(hold.n, new); hold.n = new
                    gen_ids, finish = await self.gen(ids, room, ep["seed"] + 7919 * step)
                    text = self.tok.decode(gen_ids, skip_special_tokens=False)
                    turn = {"prompt_len": len(ids), "prompt_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                            "gen_ids": gen_ids, "finish": finish, "text": text, "t": round(time.time() - ep["t_start"], 1)}
                    prev = ep.get("_prev_ids")
                    if prev is not None and ids[:len(prev)] == prev:
                        turn["prompt_delta"] = ids[len(prev):]          # prompt = previous prompt + these ids
                    else:
                        turn["prompt_full"] = ids
                    ep["_prev_ids"] = ids
                    ep["turns"].append(turn)
                    if finish == "length":
                        ep["end"] = "context_full"; break
                    body = text.split("<|im_end|>")[0]
                    visible = body.split("</think>")[-1].strip() if "</think>" in body else body.strip()
                    turn["thinking_closed"] = "</think>" in body
                    last_visible = visible
                    calls = self.tool_calls(body)
                    turn["calls"] = None if calls is None else [{"name": n, "arguments": a} for n, a in calls]
                    turn["commands"] = None if calls is None else [a.get("command") for n, a in calls
                                                                  if n == "bash" and isinstance(a, dict)]
                    if calls is None or (not calls and "<tool_call>" in visible):
                        ep["end"] = "broken_format"; break
                    if not calls:
                        ep["end"] = "final_answer"; break
                    res = [await loop.run_in_executor(self.pool, self.call, ep, n, a) for n, a in calls]
                    turn["outputs"] = [r[0] for r in res]; turn["output_cut"] = any(r[1] for r in res)
                    turn["verdicts"] = [r[2] for r in res]
                    ep["msgs"] += [{"role": "assistant", "content": TOOL_CALL.sub("", visible).strip(),
                                    "tool_calls": [{"type": "function", "function": {"name": n, "arguments": a}} for n, a in calls]}]
                    ep["msgs"] += [{"role": "tool", "content": r[0]} for r in res]
                else:
                    ep["end"] = "step_limit"
                if ep["kind"] == "coding":
                    ep["success"] = await loop.run_in_executor(self.pool, self.coding_ok, ep)
                else:          # the last answer it checked; if it never checked, its last message
                    src = "check" if "last_checked" in ep else "final message"
                    ep["final_answer"] = (ep["last_checked"] if src == "check" else last_visible)[:2000]
                    ep["answer_source"] = src
                    ep["success"] = self.grade(ep, ep["final_answer"])
            except Exception as ex:
                ep["end"] = "infra: " + repr(ex)[:300]
            finally:
                if ep.get("root"):
                    shutil.rmtree(ep["root"], ignore_errors=True)
            ep["seconds"] = round(time.time() - ep["t_start"], 1)
            ep["n_gen_tokens"] = sum(len(t["gen_ids"]) for t in ep["turns"])
            sink({k: v for k, v in ep.items() if k not in ("root", "_prev_ids")})
            self.stats["done"] += 1

    @staticmethod
    def settled(t):
        """t = [successes, failures] of a task's valid runs so far, out of 8. The screen keeps a task with 2-6 successes,
        so once it has 2 of each it is kept, and once it has 7 of either it is dropped, whatever the other runs give."""
        s, f = t
        return (s >= 2 and f >= 2) or s >= 7 or f >= 7

    async def run(self, specs, path, time_limit_s=None, early_stop=False):
        """Runs the specs not yet in `path` (so a stopped run continues where it stopped) and appends each episode.
        early_stop: skip a task's remaining runs once settled() holds (screen only; the shortlist is the same)."""
        key = lambda e: (e["kind"], e["task_id"], e["seed"])
        old, broken = [], False
        if os.path.exists(path):
            try:
                with gzip.open(path, "rt") as g:
                    for line in g:
                        old.append(json.loads(line))
            except (EOFError, OSError, zlib.error, json.JSONDecodeError):
                broken = True                  # a run stopped mid-write: keep the whole records, rewrite the file clean
            if broken:
                with gzip.open(path + ".tmp", "wt") as g:
                    for e in old:
                        g.write(json.dumps(e) + "\n")
                os.replace(path + ".tmp", path)
        done = {key(e) for e in old}
        self.tally = collections.defaultdict(lambda: [0, 0])
        def count(e):
            if not str(e["end"]).startswith("infra"):
                self.tally[(e["kind"], e["task_id"])][0 if e["success"] else 1] += 1
        for e in old:
            count(e)
        todo = [x for x in specs if key(x) not in done]
        if old:
            print(f"{len(specs) - len(todo)} of {len(specs)} episodes already in the file{' (its cut-off end was removed)' if broken else ''}; "
                  f"running the other {len(todo)}", flush=True)
        skip = (lambda x: self.settled(self.tally[(x["kind"], x["task_id"])])) if early_stop else None
        self.used = self.active = 0                 # every episode of an earlier run has ended
        t0 = time.time(); f = gzip.open(path, "at")
        def sink(rec):
            f.write(json.dumps(rec) + "\n"); f.flush(); count(rec)
        async def ticker():
            while True:
                await asyncio.sleep(60)
                s = time.time() - t0
                n = self.stats["done"] + self.stats["skipped"]
                eta = f" | about {s / n * (len(todo) - n) / 60:.0f} min left" if n else ""
                print(f"  {s / 60:5.1f} min | {self.stats['done']} done, {self.stats['skipped']} skipped (settled) / {len(todo)} | "
                      f"{self.active} running, {self.used / 1000:.0f}k of {self.budget / 1000:.0f}k tokens | "
                      f"{self.stats['tokens'] / s:.0f} tok/s{eta}", flush=True)
        tk = asyncio.create_task(ticker())
        tasks = [asyncio.create_task(self.episode(x, sink, skip)) for x in todo]
        try:
            if time_limit_s:
                done, pending = await asyncio.wait(tasks, timeout=time_limit_s)
                for p in pending:
                    p.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
                if pending:
                    print(f"time limit: {len(pending)} episodes not finished (not saved; run the cell again to continue)", flush=True)
            else:
                await asyncio.gather(*tasks)
        finally:
            tk.cancel(); f.close()
        self.stats = {"tokens": 0, "calls": 0, "done": 0, "skipped": 0}
