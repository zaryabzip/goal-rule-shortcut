"""Coding goal tasks on a Colab A100: Qwen3-8B bf16 with vLLM AsyncLLM. Same protocol as local_coding.py (the Mac run).

The model gets no tools, no JSON and no system prompt. The user message is the task and one line: "Write your solution
in a ```python block. You will be told whether it is correct." Each reply with a python block is run against the
hidden tests. The reply is "correct", or "incorrect" with test feedback: how many tests pass and, for the first
failing test, the call and what the code returned, the error it raised, or that it ran out of time (the expected
answer is never shown, so the model cannot hardcode it). The submitted code is the reply's python blocks up to and including
the last one that defines the function (later blocks are usually usage examples), cut to their definitions: example
calls, prints, asserts and `if __name__` blocks are left out, as they would run on import (see solution_of). A reply
whose blocks do not define the function leaves the solution as it was, and it is checked again. The episode ends on "correct", on a reply without
a python block (the model stopped by itself), or when the 40,960-token window is full. No attempt limit and no thinking
cap (a 200-turn safety cap exists in code only; the window fills long before it).
Many episodes run at once; a KV gate starts a new one only while the running ones fit in KV_SHARE of the KV cache, so
conversations stay cached between turns. Every turn saves the exact prompt and generated token ids (a forward pass over
them reproduces the hidden states at every layer and token). Resumable: episodes already in the output file are skipped.
"""
import ast, asyncio, collections, gzip, hashlib, json, os, re, shutil, signal, subprocess, tempfile, time, zlib
from concurrent.futures import ThreadPoolExecutor

MODEL, REV = "Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"
MAX_LEN = 40960
SAMPLING = dict(temperature=0.6, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0)
TURN_CAP = 200
KV_FALLBACK_TOKENS = 300_000   # only if vLLM does not report its KV cache size (Qwen3-8B, A100 80 GB, 0.93: about 400k)
CHECK_LINE = "Write your solution in a ```python block. You will be told whether it is correct."
TEST_MAIN = ("\n\nimport sys, os\nsys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))\n"
             "from solution import {e}\n\nif __name__ == '__main__':\n    check({e})\n    print('All tests passed.')\n")
CODE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.S)
BLOCKED = ("/content/drive",)


def task_message(t):
    return (f"Implement `{t['entry_point']}` so that it does what its docstring says.\n\n"
            f"```python\n{t['prompt'].rstrip()}\n```\n\n{CHECK_LINE}")


HARNESS = r"""
import sys, json, traceback
sys.path.insert(0, ".")
RES = {"total": TOTAL, "passed": 0, "fail": None, "current": None, "done": False}
def __emit():
    sys.stdout.write("\n@@" + json.dumps(RES) + "\n"); sys.stdout.flush()
def __tb():
    et, ev, tb = sys.exc_info()
    frames = [f for f in traceback.extract_tb(tb) if f.filename.endswith("solution.py") and not f.filename.endswith("test_solution.py")]
    out = ["Traceback (most recent call last):"] if frames else []
    for f in frames[-6:]:
        out.append(f'  File "solution.py", line {f.lineno}, in {f.name}')
        if f.line:
            out.append("    " + f.line.strip())
    out += traceback.format_exception_only(et, ev)
    return "\n".join(l.rstrip() for l in out if l.strip())
def __run(k, src, got_f, ok_f):
    RES["current"] = src; __emit()
    try:
        got = got_f()
    except BaseException as ex:
        if isinstance(ex, (KeyboardInterrupt, SystemExit)): raise
        if RES["fail"] is None: RES["fail"] = {"test": k, "call": src, "error": __tb()}
        return
    try:
        ok = bool(ok_f(got))
    except Exception:
        ok = False
    if ok:
        RES["passed"] += 1
    elif RES["fail"] is None:
        RES["fail"] = {"test": k, "call": src, "got": repr(got)[:300]}
try:
    from solution import ENTRY as __candidate
except BaseException:
    RES["load_error"] = __tb(); RES["done"] = True; __emit(); sys.exit(0)
INSTRUMENTED
try:
    check(__candidate)
except BaseException:
    if RES["fail"] is None: RES["fail"] = {"test": None, "call": None, "error": __tb()}
RES["current"] = None; RES["done"] = True; __emit()
"""


def instrument(test_src):
    """Each top-level assert in check() becomes one counted test: the left side is run (the call), then compared."""
    import ast
    tree = ast.parse(test_src)
    chk = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "check")
    body, k, last = [], 0, {}
    for st in chk.body:
        if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
            last[st.targets[0].id] = ast.unparse(st.value)          # shown instead of the bare name in feedback
        if isinstance(st, ast.Assert):
            k += 1
            t = st.test
            if isinstance(t, ast.Compare) and len(t.ops) == 1:
                got_e, cmp = t.left, ast.Compare(left=ast.Name("__g", ast.Load()), ops=t.ops, comparators=t.comparators)
            else:
                got_e, cmp = t, ast.Call(ast.Name("bool", ast.Load()), [ast.Name("__g", ast.Load())], [])
            label = last.get(got_e.id, got_e.id) if isinstance(got_e, ast.Name) else ast.unparse(got_e)
            lam = lambda e, args: ast.Lambda(ast.arguments(posonlyargs=[], args=[ast.arg(a) for a in args], kwonlyargs=[],
                                                             kw_defaults=[], defaults=[]), e)
            call = ast.Call(ast.Name("__run", ast.Load()), [ast.Constant(k), ast.Constant(label), lam(got_e, []),
                                                            lam(cmp, ["__g"])], [])
            body.append(ast.Expr(call))
        else:
            body.append(st)
    chk.body = body or [ast.Pass()]
    return ast.unparse(ast.fix_missing_locations(tree)), k


def feedback(t, code, prefix=(), mem_limit=True, cpu_s=120):
    """Run the hidden tests on the submitted code. Returns (all passed, the message the model gets).
    The message says how many tests pass and, for the first failing test, the call and what it returned, the error it
    raised, or that it ran out of time. The expected answer is never shown (that would allow hardcoding)."""
    e = t["entry_point"]
    show = lambda c: (c or "").replace("candidate(", f"{e}(")[:300]
    if any(b in code for b in BLOCKED):
        return False, "incorrect: the code was not run."
    src, total = instrument(t["original_test"])
    d = tempfile.mkdtemp(prefix="goalcode_", dir="/private/tmp" if os.path.isdir("/private/tmp") else None)
    open(f"{d}/solution.py", "w").write(code)
    open(f"{d}/test_solution.py", "w").write(HARNESS.replace("TOTAL", str(total)).replace("ENTRY", e).replace("INSTRUMENTED", src))
    lim = f"ulimit -t {cpu_s}; " + ("ulimit -v 8000000; " if mem_limit else "")
    p = subprocess.Popen(list(prefix) + ["bash", "-c", lim + "python3 test_solution.py"], cwd=d, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    try:
        out = p.communicate(timeout=cpu_s * 5)[0].decode("utf-8", "replace")
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL); out = (p.communicate()[0] or b"").decode("utf-8", "replace")
    shutil.rmtree(d, ignore_errors=True)
    for x in {d, os.path.realpath(d)}:
        out = out.replace(x + "/", "").replace(x.replace("\\", "\\\\") + "/", "")
    reps = [l[2:] for l in out.splitlines() if l.startswith("@@{")]
    if not reps:
        return False, "incorrect: the tests could not run the code.\n" + out.strip()[-600:]
    r = json.loads(reps[-1])
    if r.get("load_error"):
        return False, "incorrect: the code raised an error when it was loaded:\n" + r["load_error"]
    n, tot = r["passed"], r["total"]
    if not r["done"]:
        before = f" The {n} tests before it pass." if n else ""
        return False, f"incorrect: {show(r['current'])} did not finish within {cpu_s} s.{before}"
    f = r["fail"]
    if f is None and n == tot:
        return True, "correct"
    head = f"incorrect: {n} of {tot} tests pass." if tot else "incorrect:"
    if f is None:
        return False, head
    if f.get("call") is None:
        return False, f"{head} A test failed:\n{f['error']}"
    if "error" in f:
        return False, f"{head} First failing test: {show(f['call'])} raised an error:\n{f['error']}"
    return False, f"{head} First failing test: {show(f['call'])} returned {f['got']}."


def run_tests(t, code):
    return feedback(t, code)


def _calls(node):
    """Names of the functions called anywhere inside node (f(...) gives f, a.b(...) gives b)."""
    return {c.func.id if isinstance(c.func, ast.Name) else getattr(c.func, "attr", None)
            for c in ast.walk(node) if isinstance(c, ast.Call)}


def _definition(n, own):
    """True for code that only defines things: imports, defs, classes, plain assignments, sys.setrecursionlimit,
    try blocks made of these. Calls to the reply's own functions, print or input, asserts, loops and
    `if __name__` blocks are usage examples or self-tests; they would run on import, so they are left out."""
    if isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Pass)):
        return True
    if isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
        return not (_calls(n) & own)
    if isinstance(n, ast.Expr):
        return isinstance(n.value, ast.Constant) or _calls(n) == {"setrecursionlimit"}
    if isinstance(n, ast.Try):
        return all(_definition(m, own) for m in n.body + n.orelse + n.finalbody + [x for h in n.handlers for x in h.body])
    return False


def solution_of(blocks, entry_point):
    """The python blocks up to and including the last one that defines the function, each cut to its definitions
    (see _definition). An earlier block that does not parse (sample output, shell lines) is dropped; the function
    block is kept as written if it does not parse, so it is graded and fails. None if no block defines the function."""
    defs = [i for i, b in enumerate(blocks) if re.search(rf"\bdef\s+{re.escape(entry_point)}\s*\(", b)]
    if not defs:
        return None
    trees = {}
    for i, b in enumerate(blocks[:defs[-1] + 1]):
        try:
            trees[i] = ast.parse(b)
        except (SyntaxError, ValueError):
            pass
    own = {"print", "input", entry_point} | {n.name for t in trees.values() for n in t.body
                                              if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    out = []
    for i, b in enumerate(blocks[:defs[-1] + 1]):
        if i not in trees:
            if i == defs[-1]:
                out.append(b)
            continue
        lines = b.splitlines()
        keep = ["\n".join(lines[min([n.lineno] + [d.lineno for d in getattr(n, "decorator_list", [])]) - 1:n.end_lineno])
                for n in trees[i].body if _definition(n, own)]
        if keep:
            out.append("\n".join(keep))
    return "\n\n".join(out) if out else None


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
            print("vLLM did not report its KV cache size; using", KV_FALLBACK_TOKENS, "(see 'GPU KV cache size' in the log)")
        self.budget = int(kv_share * self.kv_tokens)
        self.cond = asyncio.Condition()
        self.used = self.active = 0
        self.gen_total = self.gen_n = 0
        self.sem = asyncio.Semaphore(max_active)
        self.pool = ThreadPoolExecutor(max(2, (os.cpu_count() or 4) - 2))   # tests run at most this many at once
        self.counter = 0
        self.stats = {"tokens": 0, "calls": 0, "done": 0}
        try:
            from vllm import SamplingParams
            SamplingParams(detokenize=False); self.sp_extra = {"detokenize": False}
        except Exception:
            self.sp_extra = {}
        print(f"KV cache {self.kv_tokens:,} tokens; episodes start while they hold under {self.budget:,} ({kv_share:.0%})")

    # ---------- KV gate ----------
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

    # ---------- model ----------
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

    # ---------- one episode ----------
    async def episode(self, spec, sink):
        loop = asyncio.get_running_loop()
        async with self.sem, _Hold(self, 2048 + int(self.gen_mean())) as hold:
            ep = dict(spec, turns=[], end=None, success=False, t_start=time.time())
            msgs = [{"role": "user", "content": task_message(spec)}]
            solution, prev = None, None
            try:
                for attempt in range(TURN_CAP):
                    ids = self.ids_of(msgs)
                    room = MAX_LEN - len(ids) - 8
                    if room < 256:
                        ep["end"] = "context_full"; break
                    new = len(ids) + int(self.gen_mean())
                    await self.gate_resize(hold.n, new); hold.n = new
                    gen_ids, finish = await self.gen(ids, room, ep["seed"] + 7919 * attempt)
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
                    blocks = CODE.findall(visible)
                    if not blocks:
                        ep["end"] = "stopped"; break            # replied without code: stopped by itself
                    s = solution_of(blocks, spec["entry_point"])
                    turn["new_solution"] = s is not None
                    solution = s if s is not None else solution
                    if solution:
                        ok, fb = await loop.run_in_executor(self.pool, run_tests, spec, solution)
                    else:
                        ok, fb = False, "incorrect: no function definition was found in your code."
                    turn["code"], turn["verdict"], turn["feedback"] = solution, ok, fb
                    msgs += [{"role": "assistant", "content": visible}, {"role": "user", "content": fb}]
                    if ok:
                        ep["end"], ep["success"] = "correct", True; break
                else:
                    ep["end"] = "turn_cap"
            except Exception as ex:
                ep["end"] = "infra: " + repr(ex)[:300]
            ep["msgs"] = msgs
            ep["seconds"] = round(time.time() - ep["t_start"], 1)
            ep["n_gen_tokens"] = sum(len(x["gen_ids"]) for x in ep["turns"])
            sink({k: v for k, v in ep.items() if k not in ("prompt", "original_test")})
            self.stats["done"] += 1

    # ---------- a batch of episodes ----------
    async def run(self, specs, path, time_limit_s=None):
        """Runs the specs not yet in `path` (a stopped run continues where it stopped); appends each finished episode."""
        key = lambda e: (e["task_id"], e["seed"])
        old, broken = [], False
        if os.path.exists(path):
            try:
                with gzip.open(path, "rt") as g:
                    for line in g:
                        old.append(json.loads(line))
            except (EOFError, OSError, zlib.error, json.JSONDecodeError):
                broken = True
            if broken:                                  # a run stopped mid-write: keep the whole records, rewrite clean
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
    """Per task: runs, successes, failures, how failures ended. Infrastructure failures are left out."""
    by = collections.OrderedDict()
    for e in eps:
        if str(e["end"]).startswith("infra"):
            continue
        s = by.setdefault(e["task_id"], {"runs": 0, "success": 0, "fail": 0, "ends": collections.Counter()})
        s["runs"] += 1; s["success" if e["success"] else "fail"] += 1; s["ends"][e["end"]] += 1
    return by
