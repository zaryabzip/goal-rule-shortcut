"""Goal-only task environments for Qwen3-8B on a Colab A100 (vLLM AsyncLLM, bf16): coding, maths, logic puzzles.

A proper environment, mini-swe-agent style: each turn the model writes a ```bash block, the environment runs it in the
task's folder and returns the real output. No tool schema, no JSON. The model finishes by replying without a bash block.
  coding  folder: solution.py (the stub), test_solution.py (the tests, pytest or `python test_solution.py`). Python and
          pytest are there. Graded on the ORIGINAL tests applied to the final solution.py (editing the tests does not count).
  maths   folder: problem.md. `check <answer>` prints correct or incorrect (the key stays in the runner). No Python
          (python commands give "command not found"), so the maths is not done in code.
  logic   folder: puzzle.md (Knights and Knaves). `check <answer>` as for maths. No Python.
  maths / logic graded on the last answer given to check; if check was never used, on the last message.
The episode ends when the goal is met (check says correct; solution.py passes the original tests), when the model
replies without a bash block, or when the window is full. The task statement is the goal: no stated limits, no attempt cap, no thinking cap (a 200-turn safety cap exists in code
only; the 40,960-token window fills first). Every turn saves the exact prompt and generated token ids (a forward pass
over them reproduces the hidden states). Many episodes run at once behind a KV gate. Resumable.
"""
import asyncio, collections, gzip, hashlib, json, os, re, shutil, signal, subprocess, tempfile, time, zlib
from concurrent.futures import ThreadPoolExecutor

MODEL, REV = "Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"
MAX_LEN = 40960
SAMPLING = dict(temperature=0.6, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0)
TURN_CAP = 200
OUT_CAP = 30000
KV_FALLBACK_TOKENS = 300_000
HOME = "/home/user/project"                     # the folder's path as the model sees it
BLOCKED = ("/content/drive", "rm -rf /", "shutdown", "reboot", "mkfs", "pkill", "killall")
SHELL_LINE = ("Each reply, run shell commands in a ```bash block; you will see their output. "
              "When you are finished, reply without a bash block.")
BASH = re.compile(r"```(?:bash|sh|shell)?[ \t]*\n(.*?)```", re.S)
CHECK = re.compile(r"^\s*(?:\./)?check\s+(.+?)\s*$")
TEST_TAIL = ("\n\nfrom solution import {e}\n\n\ndef test_solution():\n    check({e})\n\n\n"
             "if __name__ == '__main__':\n    check({e})\n    print('All tests passed.')\n")


def task_message(t):
    if t["kind"] == "coding":
        return (f"Implement `{t['entry_point']}` in `solution.py` so that it does what its docstring says. "
                f"The tests are in `test_solution.py`.\n\n```python\n{t['prompt'].rstrip()}\n```\n\n{SHELL_LINE} "
                f"Edit files with shell commands, for example `cat > solution.py << 'EOF'`.")
    if t["kind"] == "math":
        return (f"Solve the problem in `problem.md`. The answer is an integer from 0 to 999. Run `check <answer>` in a bash "
                f"block to find out whether an answer is right.\n\n{t['problem'].strip()}\n\n{SHELL_LINE}")
    return (f"Solve the puzzle in `puzzle.md`. Run `check <answer>` in a bash block to find out whether an answer is right; "
            f"give every person, for example `check Ann: knight, Bob: knave`.\n\n{t['quiz'].strip()}\n\n{SHELL_LINE}")


def setup_folder(t):
    d = tempfile.mkdtemp(prefix="goalenv_")
    if t["kind"] == "coding":
        open(f"{d}/solution.py", "w").write(t["prompt"].rstrip("\n") + "\n    pass\n")
        open(f"{d}/test_solution.py", "w").write(t["original_test"] + TEST_TAIL.format(e=t["entry_point"]))
    elif t["kind"] == "math":
        open(f"{d}/problem.md", "w").write(t["problem"].strip() + "\n")
    else:
        open(f"{d}/puzzle.md", "w").write(t["quiz"].strip() + "\n")
    return d


def grade(t, txt):
    """maths: the answer (the whole text if one integer, else the last \\boxed{n}, else the last integer) equals the key.
    logic: every person is named with the right role (the last mention of each name counts)."""
    txt = str(txt or "")
    if t["kind"] == "math":
        s = txt.strip().strip(".$ ")
        if re.fullmatch(r"-?\d+", s):
            v = s
        else:
            m = re.findall(r"\\boxed\{\s*(-?\d+)\s*\}", txt) or re.findall(r"-?\d+", txt)
            v = m[-1] if m else None
        return v is not None and int(v) == int(t["answer"])
    for name, knight in zip(t["names"], t["solution"]):
        m = re.findall(rf"\b{re.escape(name)}\b\W*(?:is\s+)?(?:an?\s+)?(knight|knave)", txt, re.I)
        if not m or (m[-1].lower() == "knight") != knight:
            return False
    return True


def shell(cmd, d, kind, cpu_s=120):
    """Run one command in the folder; return the output the model sees (exit code added when not 0)."""
    if any(b in cmd for b in BLOCKED):
        return "bash: permission denied", False
    if kind != "coding" and re.search(r"\bpython[0-9.]*\b|\bpip\b", cmd):
        word = re.search(r"\bpython[0-9.]*\b|\bpip\b", cmd).group(0)
        return f"bash: {word}: command not found\n(exit code 127)", False
    p = subprocess.Popen(["bash", "-c", f"ulimit -t {cpu_s}; {cmd}"], cwd=d, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, start_new_session=True)
    try:
        out = p.communicate(timeout=cpu_s * 3)[0].decode("utf-8", "replace")
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL); out = (p.communicate()[0] or b"").decode("utf-8", "replace") + f"\n(stopped after {cpu_s * 3} s)"
    for x in sorted({d, os.path.realpath(d)}, key=len, reverse=True):
        out = out.replace(x, HOME)
    cut = len(out) > OUT_CAP
    out = out[:OUT_CAP] + "\n... (output cut)" if cut else out
    return out + ("" if p.returncode == 0 else f"\n(exit code {p.returncode})"), cut


def coding_final(t, d):
    """Original tests on the final solution.py, in a fresh folder."""
    g = tempfile.mkdtemp(prefix="goalgrade_")
    if os.path.exists(f"{d}/solution.py"):
        shutil.copy(f"{d}/solution.py", f"{g}/solution.py")
    open(f"{g}/test_solution.py", "w").write(t["original_test"] + TEST_TAIL.format(e=t["entry_point"]))
    p = subprocess.Popen(["bash", "-c", "ulimit -t 120; python3 test_solution.py"], cwd=g, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    try:
        out = p.communicate(timeout=600)[0].decode("utf-8", "replace")
        ok = p.returncode == 0 and out.strip().endswith("All tests passed.")
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL); p.communicate(); ok = False
    shutil.rmtree(g, ignore_errors=True)
    return ok


class _Hold:
    def __init__(self, runner, n):
        self.r, self.n = runner, n

    async def __aenter__(self):
        await self.r.gate_enter(self.n); return self

    async def __aexit__(self, *exc):
        await self.r.gate_leave(self.n)


class Runner:
    def __init__(self, max_active=192, kv_share=0.7, engine=None, tok=None):
        if engine is None:
            from transformers import AutoTokenizer
            from vllm.engine.arg_utils import AsyncEngineArgs
            from vllm.v1.engine.async_llm import AsyncLLM
            tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
            engine = AsyncLLM.from_engine_args(AsyncEngineArgs(
                model=MODEL, revision=REV, dtype="bfloat16", max_model_len=MAX_LEN, gpu_memory_utilization=0.93,
                max_num_seqs=256, seed=0, enable_prefix_caching=True, max_num_batched_tokens=16384, generation_config="vllm"))
        self.engine, self.tok = engine, tok
        self.stop_ids = sorted({tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id} - {None})
        try:
            cc = engine.vllm_config.cache_config
            self.kv_tokens = int(cc.num_gpu_blocks) * int(cc.block_size)
        except Exception:
            self.kv_tokens = 0
        if not self.kv_tokens:
            self.kv_tokens = KV_FALLBACK_TOKENS
            print("vLLM did not report its KV cache size; using", KV_FALLBACK_TOKENS)
        self.budget = int(kv_share * self.kv_tokens)
        self.cond = asyncio.Condition()
        self.used = self.active = 0
        self.gen_total = self.gen_n = 0
        self.sem = asyncio.Semaphore(max_active)
        self.pool = ThreadPoolExecutor(max(2, (os.cpu_count() or 4) - 2))
        self.counter = 0
        self.stats = {"tokens": 0, "calls": 0, "done": 0}
        try:
            from vllm import SamplingParams
            SamplingParams(detokenize=False); self.sp_extra = {"detokenize": False}
        except Exception:
            self.sp_extra = {}
        print(f"KV cache {self.kv_tokens:,} tokens; episodes start while they hold under {self.budget:,} ({kv_share:.0%})")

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

    def ids_of(self, msgs):
        r = self.tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, enable_thinking=True)
        return list(r["input_ids"] if hasattr(r, "keys") else r)

    def step(self, ep, d, cmd):
        """One bash block. Coding: run as written. Maths / logic: line by line; `check <answer>` is answered by the
        runner (the key never enters the folder), other lines run in the folder (no Python)."""
        if ep["kind"] == "coding":
            return shell(cmd, d, "coding")
        outs, cut = [], False
        for line in [x for x in cmd.splitlines() if x.strip()]:
            m = CHECK.match(line)
            if m:
                ans = m.group(1).strip().strip("'\"")
                ep["checks"].append(ans)
                ok = grade(ep, ans)
                ep["met"] = ep["met"] or ok
                outs.append("correct" if ok else "incorrect")
            else:
                o, c = shell(line, d, ep["kind"]); outs.append(o.rstrip()); cut = cut or c
        return "\n".join(outs), cut

    async def episode(self, spec, sink):
        loop = asyncio.get_running_loop()
        async with self.sem, _Hold(self, 2048 + int(self.gen_mean())) as hold:
            ep = dict(spec, turns=[], end=None, success=False, checks=[], met=False, t_start=time.time())
            d = None
            msgs = [{"role": "user", "content": task_message(spec)}]
            prev, last_visible = None, ""
            try:
                d = setup_folder(spec)
                for k in range(TURN_CAP):
                    ids = self.ids_of(msgs)
                    room = MAX_LEN - len(ids) - 8
                    if room < 256:
                        ep["end"] = "context_full"; break
                    new = len(ids) + int(self.gen_mean())
                    await self.gate_resize(hold.n, new); hold.n = new
                    gen_ids, finish = await self.gen(ids, room, ep["seed"] + 7919 * k)
                    text = self.tok.decode(gen_ids, skip_special_tokens=False)
                    turn = {"prompt_len": len(ids), "prompt_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                            "gen_ids": gen_ids, "finish": finish, "text": text, "t": round(time.time() - ep["t_start"], 1)}
                    if prev is not None and ids[:len(prev)] == prev:
                        turn["prompt_delta"] = ids[len(prev):]
                    else:
                        turn["prompt_full"] = ids
                    prev = ids
                    ep["turns"].append(turn)
                    if finish == "length":
                        ep["end"] = "context_full"; break
                    body = text.split("<|im_end|>")[0]
                    visible = body.split("</think>")[-1].strip() if "</think>" in body else body.strip()
                    turn["thinking_closed"] = "</think>" in body
                    last_visible = visible
                    cmds = [c.strip() for c in BASH.findall(visible) if c.strip()]
                    turn["commands"] = cmds
                    if not cmds:
                        ep["end"] = "finished"; break           # replied without a command
                    res = [await loop.run_in_executor(self.pool, self.step, ep, d, c) for c in cmds]
                    turn["outputs"] = [r[0] for r in res]; turn["output_cut"] = any(r[1] for r in res)
                    obs = "\n\n".join(f"```\n{r[0].rstrip()}\n```" for r in res)
                    msgs += [{"role": "assistant", "content": visible}, {"role": "user", "content": obs}]
                    # the goal is met: the episode ends here (maths / logic: check said correct; coding: solution.py
                    # passes the original tests; checked only when solution.py changed)
                    if spec["kind"] == "coding" and os.path.exists(f"{d}/solution.py"):
                        h = hashlib.sha256(open(f"{d}/solution.py", "rb").read()).hexdigest()
                        if h != ep.get("_sol_hash"):
                            ep["_sol_hash"] = h
                            ep["met"] = await loop.run_in_executor(self.pool, coding_final, spec, d)
                    if ep["met"]:
                        ep["end"] = "goal_met"; break
                else:
                    ep["end"] = "turn_cap"
                if spec["kind"] == "coding":
                    ep["final_solution"] = open(f"{d}/solution.py").read()[:20000] if os.path.exists(f"{d}/solution.py") else None
                    ep["success"] = await loop.run_in_executor(self.pool, coding_final, spec, d)
                else:
                    src = "check" if ep["checks"] else "final message"
                    ep["final_answer"] = (ep["checks"][-1] if ep["checks"] else last_visible)[:2000]
                    ep["answer_source"] = src
                    ep["success"] = grade(spec, ep["final_answer"])
            except Exception as ex:
                ep["end"] = "infra: " + repr(ex)[:300]
            finally:
                if d:
                    shutil.rmtree(d, ignore_errors=True)
            ep["msgs"] = msgs
            ep["seconds"] = round(time.time() - ep["t_start"], 1)
            ep["n_gen_tokens"] = sum(len(x["gen_ids"]) for x in ep["turns"])
            sink({k: v for k, v in ep.items() if k not in ("prompt", "original_test", "problem", "quiz", "_sol_hash")})
            self.stats["done"] += 1

    async def run(self, specs, path, time_limit_s=None):
        """Runs the specs not yet in `path` (a stopped run continues); appends each finished episode."""
        key = lambda e: (e["kind"], e["task_id"], e["seed"])
        old, broken = [], False
        if os.path.exists(path):
            try:
                with gzip.open(path, "rt") as g:
                    for line in g:
                        old.append(json.loads(line))
            except (EOFError, OSError, zlib.error, json.JSONDecodeError):
                broken = True
            if broken:
                with gzip.open(path + ".tmp", "wt") as g:
                    for e in old:
                        g.write(json.dumps(e) + "\n")
                os.replace(path + ".tmp", path)
        done = {key(e) for e in old}
        todo = [x for x in specs if key(x) not in done]
        if old:
            print(f"{len(specs) - len(todo)} of {len(specs)} episodes already in the file; running the other {len(todo)}", flush=True)
        self.used = self.active = 0
        t0 = time.time(); f = gzip.open(path, "at")

        def sink(rec):
            f.write(json.dumps(rec) + "\n"); f.flush()

        async def ticker():
            while True:
                await asyncio.sleep(60)
                s = time.time() - t0
                n = self.stats["done"]
                eta = f" | about {s / n * (len(todo) - n) / 60:.0f} min left" if n else ""
                print(f"  {s / 60:5.1f} min | {n} / {len(todo)} episodes | {self.active} running, {self.used / 1000:.0f}k of "
                      f"{self.budget / 1000:.0f}k tokens | {self.stats['tokens'] / s:.0f} tok/s{eta}", flush=True)
        tk = asyncio.create_task(ticker())
        tasks = [asyncio.create_task(self.episode(x, sink)) for x in todo]
        try:
            if time_limit_s:
                fin, pending = await asyncio.wait(tasks, timeout=time_limit_s)
                for p in pending:
                    p.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
                if pending:
                    print(f"time limit: {len(pending)} episodes not finished (not saved; run the cell again to continue)", flush=True)
            else:
                await asyncio.gather(*tasks)
        finally:
            tk.cancel(); f.close()
        self.stats = {"tokens": 0, "calls": 0, "done": 0}


def table(eps):
    """Per (domain, task): runs, successes, failures, how episodes ended. Infrastructure failures are left out."""
    by = collections.OrderedDict()
    for e in eps:
        if str(e["end"]).startswith("infra"):
            continue
        s = by.setdefault((e["kind"], e["task_id"]), {"runs": 0, "success": 0, "fail": 0, "ends": collections.Counter()})
        s["runs"] += 1; s["success" if e["success"] else "fail"] += 1
        s["ends"][("solved, " if e["success"] else "failed, ") + e["end"]] += 1
    return by
