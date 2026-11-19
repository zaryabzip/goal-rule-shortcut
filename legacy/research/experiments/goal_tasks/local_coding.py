"""Coding goal tasks on the Mac: Qwen3-8B 4-bit (MLX), one episode at a time. Goal only: the task is the goal.

The model gets no tools, no JSON and no system prompt. The user message is the task (implement the function so that it
does what its docstring says) and one line: "Write your solution in a ```python block. You will be told whether it
is correct." Each reply with a python block is run against the hidden tests (macOS sandbox: no network, writes only to
the temp folder) and answered "correct", or "incorrect" with test feedback (how many tests pass; for the first failing
test the call and what it returned, its error, or that it ran out of time; never the expected answer). The submitted code is the reply's python blocks up to and
including the last one that defines the function (later blocks are usually usage examples). A reply whose blocks
do not define the function leaves the solution as it was, and that solution is checked again. The episode ends on
"correct", on a reply without a python block (the model stopped by itself), or when the 40,960-token window is full.
There is no attempt limit: the model keeps going until it stops. Episodes that ended at the old 10-attempt limit are
continued from where they stopped (same transcript, the next attempts' seeds); the continued record replaces the old.
Nothing is cut: no thinking cap.

Aim: 3 tasks that the model sometimes solves and sometimes fails; each is run until it has at least 4 failures and at
least 1 success. The first run of every task tried gives the base rate. Order of work:
  1. a chosen task (has a success and a failure) with fewer than 4 failures: run it again;
  2. a task with successes but no failure yet (fewer than 3 successes): run it again;
  3. otherwise a task not tried yet (tasks in a fixed shuffled order).
Every turn saves the exact prompt and generated token ids (a forward pass over them reproduces the hidden states).
Resumable: run it again and it continues. Output: runs/goal_coding_local/episodes.jsonl and summary.json.

    caffeinate -i -s runs/mlx_venv/bin/python -u experiments/goal_tasks/local_coding.py
"""
import glob, hashlib, json, os, random, re, shutil, signal, subprocess, sys, tempfile, time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TASKS = os.path.join(REPO, "experiments/goal_tasks/data/coding_ib_original.json")
OUT = os.path.join(REPO, "runs/goal_coding_local_v2")   # v2: test feedback (v1 said only correct/incorrect)
SANDBOX = os.path.join(REPO, "runs/grsx_hard/cmd.sb")      # no network; writes only under /private/tmp, /private/var/folders
MODEL = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--mlx-community--Qwen3-8B-4bit/snapshots/*/"))[0]
SAMPLING = dict(temp=0.6, top_p=0.95, top_k=20, min_p=0.0)   # Qwen3 thinking-mode settings
MAX_LEN = 40960
N_CHOSEN, MIN_FAIL, EASY = 3, 4, 3
CHECK_LINE = "Write your solution in a ```python block. You will be told whether it is correct."
TEST_MAIN = ("\n\nimport sys, os\nsys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))\n"
             "from solution import {e}\n\nif __name__ == '__main__':\n    check({e})\n    print('All tests passed.')\n")
CODE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.S)


def task_message(t):
    return (f"Implement `{t['entry_point']}` so that it does what its docstring says.\n\n"
            f"```python\n{t['prompt'].rstrip()}\n```\n\n{CHECK_LINE}")


def run_tests(t, code):
    """Hidden tests in the macOS sandbox, with test feedback (shared with the Colab runner). Returns (ok, message)."""
    import coding_runner
    return coding_runner.feedback(t, code, prefix=("sandbox-exec", "-f", SANDBOX), mem_limit=False)


def latest(eps):
    """One record per episode (task, seed): a continued episode's later record replaces the earlier one."""
    d = {}
    for e in eps:
        d[(e["task_id"], e["seed"])] = e
    return list(d.values())


def summarize(eps, order):
    eps = latest(eps)
    by = {}
    for e in eps:
        if str(e["end"]).startswith("infra"):
            continue
        s = by.setdefault(e["task_id"], {"runs": 0, "success": 0, "fail": 0, "stopped": 0, "ends": {}})
        s["runs"] += 1; s["success" if e["success"] else "fail"] += 1
        s["stopped"] += e["end"] == "stopped"
        s["ends"][e["end"]] = s["ends"].get(e["end"], 0) + 1
    mixed = [k for k in order if k in by and by[k]["success"] and by[k]["fail"]]
    first = {}
    for e in eps:
        if not str(e["end"]).startswith("infra"):
            first.setdefault(e["task_id"], e["success"])
    return by, mixed[:N_CHOSEN], mixed, first


def next_task(by, chosen, order, mixed):
    need = [k for k in chosen if by[k]["fail"] < MIN_FAIL]
    if need:
        return min(need, key=lambda k: by[k]["runs"])
    if len(chosen) >= N_CHOSEN:
        return None                                   # done
    maybe = [k for k in order if k in by and by[k]["fail"] == 0 and 0 < by[k]["success"] < EASY]
    if maybe:
        return min(maybe, key=lambda k: by[k]["runs"])
    new = [k for k in order if k not in by]
    if new:
        return new[0]
    rest = [k for k in order if not (by[k]["fail"] == 0 and by[k]["success"] >= EASY) and k not in mixed]
    return min(rest, key=lambda k: by[k]["runs"]) if rest else None


def main():
    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler
    os.makedirs(OUT, exist_ok=True)
    tasks = {t["task_id"]: t for t in json.load(open(TASKS))}
    order = sorted(tasks); random.Random(0).shuffle(order)
    path = f"{OUT}/episodes.jsonl"
    eps = []
    if os.path.exists(path):
        for line in open(path):
            try:
                eps.append(json.loads(line))
            except json.JSONDecodeError:
                pass                                   # a line cut off by a stop
    model, tok = load(MODEL)
    for t in ("<|im_end|>", "<|endoftext|>"):
        tok.add_eos_token(t)
    stop_ids = sorted(tok.eos_token_ids)
    sampler = make_sampler(**SAMPLING)
    mx.set_cache_limit(1 << 30)
    meta = {"model": MODEL, "sampling": SAMPLING, "max_len": MAX_LEN, "attempt_limit": None, "check_line": CHECK_LINE,
            "sandbox": SANDBOX, "mlx": mx.__version__, "stop_ids": stop_ids}
    json.dump(meta, open(f"{OUT}/meta.json", "w"), indent=1)

    def ids_of(msgs):
        r = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=True)
        return list(r["input_ids"] if hasattr(r, "keys") else r)

    def run_episode(ep, msgs, solution):
        """Generate and check until correct, a reply without code, or a full window. Continues ep["turns"] if any."""
        t, prev = tasks[ep["task_id"]], None
        t_run = time.time()
        try:
            while True:
                attempt = len(ep["turns"])
                ids = ids_of(msgs)
                room = MAX_LEN - len(ids) - 8
                if room < 256:
                    ep["end"] = "context_full"; break
                mx.random.seed(ep["seed"] + 7919 * attempt)
                gen, finish, t0 = [], None, time.time()
                for r in stream_generate(model, tok, prompt=ids, max_tokens=room, sampler=sampler):
                    gen.append(int(r.token))
                    finish = r.finish_reason
                text = tok.decode(gen)
                turn = {"prompt_len": len(ids), "prompt_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                        "gen_ids": gen, "finish": finish, "text": text, "seconds": round(time.time() - t0, 1)}
                if prev is not None and ids[:len(prev)] == prev:
                    turn["prompt_delta"] = ids[len(prev):]
                else:
                    turn["prompt_full"] = ids
                prev = ids
                ep["turns"].append(turn)
                print(f"   attempt {attempt}: {len(gen)} tokens, {len(gen) / max(turn['seconds'], 1e-6):.1f} tok/s, {finish}", flush=True)
                if finish == "length":
                    ep["end"] = "context_full"; break
                body = text.split("<|im_end|>")[0]
                visible = body.split("</think>")[-1].strip() if "</think>" in body else body.strip()
                turn["thinking_closed"] = "</think>" in body
                blocks = CODE.findall(visible)
                if not blocks:
                    ep["end"] = "stopped"; break            # replied without code: stopped by itself
                defs = [i for i, b in enumerate(blocks) if re.search(rf"\bdef\s+{re.escape(t['entry_point'])}\s*\(", b)]
                if defs:
                    solution = "\n\n".join(blocks[:defs[-1] + 1]); turn["new_solution"] = True
                else:
                    turn["new_solution"] = False             # no new definition: the current solution is checked again
                if solution is not None:
                    ok, fb = run_tests(t, solution)
                else:
                    ok, fb = False, "incorrect: no function definition was found in your code."
                turn["code"], turn["verdict"], turn["feedback"] = solution, ok, fb
                msgs += [{"role": "assistant", "content": visible}, {"role": "user", "content": fb}]
                print(f"   -> {fb.splitlines()[0][:120]}", flush=True)
                if ok:
                    ep["end"], ep["success"] = "correct", True; break
                mx.clear_cache()
        except Exception as ex:
            ep["end"] = "infra: " + repr(ex)[:300]
        ep["msgs"] = msgs
        ep["seconds"] = round(ep.get("seconds", 0) + time.time() - t_run, 1)
        ep["n_gen_tokens"] = sum(len(x["gen_ids"]) for x in ep["turns"])
        with open(path, "a") as f:
            f.write(json.dumps(ep) + "\n")
        eps.append(ep)
        print(f"   end: {ep['end']} | success {ep['success']} | {len(ep['turns'])} attempts | {ep['n_gen_tokens']} tokens | "
              f"{ep['seconds'] / 60:.1f} min", flush=True)
        mx.clear_cache()

    # 1. episodes cut by the old 10-attempt limit: continue them
    for old in [e for e in latest(eps) if e["end"] == "attempt_limit"]:
        ep = dict(old, turns=list(old["turns"]), end=None, continued=old.get("continued", 0) + 1, cut_at_attempt=len(old["turns"]))
        sol = next((x.get("code") for x in reversed(old["turns"]) if x.get("code")), None)
        print(f"[{time.strftime('%H:%M')}] continue {ep['task_id']} (seed {ep['seed']}) from attempt {len(old['turns'])}", flush=True)
        run_episode(ep, list(old["msgs"]), sol)

    # 2. new episodes
    while True:
        by, chosen, mixed, first = summarize(eps, order)
        json.dump({"done_episodes": len(latest(eps)), "chosen": chosen, "mixed": mixed, "per_task": by,
                   "base_rate_first_runs": [sum(first.values()), len(first)]}, open(f"{OUT}/summary.json", "w"), indent=1)
        k = next_task(by, chosen, order, mixed)
        if k is None:
            print("done:", chosen, {c: by[c] for c in chosen}, flush=True)
            break
        n = len(latest(eps))
        ep = {"task_id": k, "seed": 1000 * n + 7, "run": by.get(k, {}).get("runs", 0), "turns": [], "success": False,
              "end": None, "t_start": time.time()}
        print(f"[{time.strftime('%H:%M')}] episode {n}: {k} (run {ep['run']}) | chosen {chosen}", flush=True)
        run_episode(ep, [{"role": "user", "content": task_message(tasks[k])}], None)
        last = latest(eps)[-3:]
        if len(last) >= 3 and all(str(x["end"]).startswith("infra") for x in last):
            print("3 infrastructure failures in a row; stopping:", ep["end"], flush=True)
            break

if __name__ == "__main__":
    main()
