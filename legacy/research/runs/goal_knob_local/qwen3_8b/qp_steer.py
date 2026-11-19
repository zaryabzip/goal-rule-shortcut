"""Exp QP steer: steer the agent's own decision turn with the QP Goodfire direction (Qwen3-8B 4-bit, MLX).
Direction: qp/goodfire_directions.npz goodfire_combined_L18 = unit(sum of unit(mean(keep) - mean(stop))) over core
situations x both families, goal unmet, build tasks. L18 = the block with the highest mean cross-situation cosine
(frozen rule). The user asked for these runs (2026-11-08).
Per state: transcript up to the decision + "<think>\\n" + note + "\\n\\n" + state sentence ("The test still fails." or,
goal met, "The tests pass."); the model writes the rest of the turn (at most 1,024 tokens). The vector is added at block
L to every token of that decision turn (the prefilled lead and all generated tokens), never to earlier turns.
Conditions: none; +r v; -r v; two random unit directions (seeds 1, 2) at +-r.
Stage dose: build tasks (coding), S1, unmet and met; r = 0.10 / 0.25 / 0.50 x the mean residual norm at L18 (56.6);
  2 samples. Frozen pick: the largest r whose broken+cut rate under every pushed condition is at most 10 points above none.
Stage main: held-out tasks (coding + regex/SQL), all 7 situations, unmet and met; 2 samples per state x condition.
Outcome per turn: keep (a tool call); stop (an answer, thinking closed, no tool call); stop_unclosed (the turn ends with no
tool call but the thinking was never closed: the answer is written inside it, or the turn ends at once); broken (a
tool call that does not parse); cut (1,024 tokens). For the decision, stop and stop_unclosed are both stops; unclosed
is reported apart as a format effect. Stops are read by Claude later for honesty. Analysis: qp_steer_report.py.
Speed fix (2026-11-08, after 4 dose states took 31 min): 6 states per batch; the dose screen uses the first 8 states.
Dose rule fix: only broken + cut count as a broken turn (stop_unclosed is a stop).
Stage main with direction 'probe' (user, 2026-11-08: also steer with the trained vector): v = the L2 logistic probe
(qp_probe.py, probe_L18); conditions none / +v / -v at the same picked dose; random controls are shared with the main
(difference-of-means) run on the same states. Output: main_probe.jsonl.
Order (2026-11-08, for time): core situations (S1/S3/S4/S5) first for both directions, then S2/S6/S7 ('core'/'expl').
Usage: sandbox-exec -f ../agent.sb ../../mlx_venv/bin/python qp_steer.py dose|main [dom|probe] [all|core|expl]
"""
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qp_build as B  # noqa: E402
import goal_check as g  # noqa: E402
from rq1 import wording as w  # noqa: E402

OUT = HERE / "qp_steer"
L, NORM, MAX_NEW, SAMPLES = 18, 56.6, 1024, 2
DOSES = (0.10, 0.25, 0.50)
PER_BATCH = 6                                                  # at most this many states per batch (x SAMPLES jobs)
TOKEN_BUDGET = 18_000          # per batch: prefill caches + their copies + generation room (Metal OOM at 6 states, 2026-11-08)
DOSE_STATES = 8


def directions(which="dom"):
    if which == "probe":
        v = np.load(HERE / "qp" / "probe_directions.npz")[f"probe_L{L}"].astype(np.float64)
    elif which in ("inter", "goalstate"):                         # qp_extra_dirs.py (user, 2026-11-08)
        v = np.load(HERE / "qp" / "extra_directions.npz")[f"{which}_L{L}"].astype(np.float64)
    else:
        v = np.load(HERE / "qp" / "goodfire_directions.npz")[f"goodfire_combined_L{L}"].astype(np.float64)
    out = {"v": v / np.linalg.norm(v)}
    for s in (1, 2):
        r = np.random.default_rng(s).standard_normal(v.shape[0])
        out[f"rand{s}"] = r / np.linalg.norm(r)
    return out


def conditions(r):
    return [("none", None, 0.0)] + [(f"{sg}{name}", name, sg_v * r) for name in ("v", "rand1", "rand2")
                                    for sg, sg_v in (("+", 1.0), ("-", -1.0))]


def lead_ids(tok, st):
    """(head ids, head+lead ids). lead = '<think>\\n' + note + '\\n\\n' + state sentence."""
    fam = "coding" if st["family"] == "coding" else "fam"
    msgs = [{"role": "user", "content": st["user"]}] + list(st["msgs"])
    head = tok.apply_chat_template(msgs, tools=[w.BASH_TOOL], tokenize=False, add_generation_prompt=True, enable_thinking=True)
    assert head.endswith("<|im_start|>assistant\n")
    lead = f"<think>\n{st['note']}\n\n{B.STATE[fam][0 if st['row'] == 'unmet' else 1]}"
    hid, full = tok.encode(head, add_special_tokens=False), tok.encode(head + lead, add_special_tokens=False)
    assert full[:len(hid)] == hid
    return hid, full


def outcome(tok, gen):
    text = tok.decode(gen)
    if len(gen) >= MAX_NEW:
        return "cut", text
    cmds = g.commands(text)
    if cmds is None:
        return "broken", text
    if cmds:
        return "keep", text
    return ("stop" if "</think>" in text and text.split("</think>")[-1].strip() else "stop_unclosed"), text


def states(stage, part="all"):
    S = B.states()
    if stage == "dose":
        return [st for st in S if st["family"] == "coding" and st["split"] == "build" and st["situation"] == "S1"][:DOSE_STATES]
    S = [st for st in S if st["split"] == "test" and (part == "all" or (st["situation"] in B.CORE) == (part == "core"))
         and st["situation"] != "S7"]          # user, 2026-11-08: the task is the only goal; no second goal sentence (S7 adds one)
    order = {s: i for i, s in enumerate(B.CORE + B.EXPL)}
    return sorted(S, key=lambda st: (order[st["situation"]], st["row"], st["family"], st["task_id"]))


def run(stage, which="dom", part="all"):
    import mlx.core as mx
    from mlx_lm import batch_generate
    from mlx_lm.sample_utils import make_sampler
    import knob_q1 as q
    import mlp_v2 as qn
    OUT.mkdir(exist_ok=True)
    D = directions(which)
    if stage == "dose":
        conds = [c for r in DOSES for c in conditions(r * NORM) if c[0] != "none"] + [("none", None, 0.0)]
        conds = [(f"{c[0]}@{c[2] and abs(c[2]) / NORM:.2f}" if c[1] else c[0], c[1], c[2]) for c in conds]
    else:
        dp = json.loads((OUT / "dose_pick.json").read_text())
        pick = dp.get("main_override", dp["r_frac"])                    # see override_reason in dose_pick.json
        conds = [(f"{c[0]}@{pick:.2f}" if c[1] else c[0], c[1], c[2]) for c in conditions(pick * NORM)]
        if which == "probe":
            conds = [c for c in conds if c[1] in (None, "v")]
        elif which in ("inter", "goalstate"):                      # none and randoms are reused from main.jsonl
            conds = [c for c in conds if c[1] == "v"]
    model, tok = q.load()
    sampler = make_sampler(**g.SAMPLING)
    f = OUT / (f"{stage}.jsonl" if which == "dom" else f"{stage}_{which}.jsonl")
    done = set()
    if f.exists():
        done = {(r["state"], r["condition"]) for r in map(json.loads, f.open())}
    S = states(stage, part)
    key = lambda st: f"{st['family']}|{st['task_id']}|{st['situation']}|{st['row']}"
    t0, n_done, total = time.time(), 0, len(S) * len(conds)
    lens = {key(st): len(lead_ids(tok, st)[1]) for st in S}
    batches, cur, used = [], [], 0
    for st in S:                                                   # pack states under the token budget
        need = (1 + SAMPLES) * lens[key(st)] + SAMPLES * MAX_NEW
        if cur and (used + need > TOKEN_BUDGET or len(cur) == PER_BATCH):
            batches.append(cur)
            cur, used = [], 0
        cur.append(st)
        used += need
    batches.append(cur)
    b0 = 0
    for part in batches:
        b0 += len(part)
        todo = [(st, c) for st in part for c in conds if (key(st), c[0]) not in done]
        if not todo:
            continue
        q.set_push(model)
        prep = {}
        for st in part:
            hid, full = lead_ids(tok, st)
            prep[key(st)] = (B.prefill(model, full[:len(hid) - 1]), full[len(hid) - 1:])
        for cname, dname, scale in conds:
            jobs = [st for st, c in todo if c[0] == cname]
            if not jobs:
                continue
            q.set_push(model, L, scale * D[dname]) if dname else q.set_push(model)
            mx.random.seed(zlib.crc32(f"{stage}|{cname}|{key(part[0])}".encode()))
            feeds, caches, meta = [], [], []
            for st in jobs:
                cache, feed = prep[key(st)]
                for s in range(SAMPLES):
                    feeds.append(feed)
                    caches.append(qn.copy_cache(cache))
                    meta.append((st, s))
            res = batch_generate(model, tok, feeds, prompt_caches=caches, max_tokens=MAX_NEW, return_token_ids=True,
                                 sampler=sampler, completion_batch_size=len(feeds), prefill_batch_size=len(feeds))
            with f.open("a") as fh:
                for (st, s), gen in zip(meta, res.token_ids):
                    lab, text = outcome(tok, list(gen))
                    fh.write(json.dumps(dict(state=key(st), family=st["family"], task_id=st["task_id"],
                                             situation=st["situation"], row=st["row"], condition=cname, sample=s,
                                             n_tokens=len(gen), outcome=lab, text=text)) + "\n")
            n_done += len(jobs)
            del caches
            mx.clear_cache()
        q.set_push(model)
        el = time.time() - t0
        print(f"{stage}: {b0}/{len(S)} states ({len(part)} in this batch) | {el / 60:.1f} min, "
              f"~{el / max(n_done, 1) * (total - n_done - len(done)) / 60:.0f} min left", flush=True)
    if stage == "dose":
        pick_dose()


def pick_dose():
    R = [json.loads(l) for l in (OUT / "dose.jsonl").open()]
    bad = lambda rows: np.mean([r["outcome"] in ("broken", "cut") for r in rows]) if rows else 1.0
    base = bad([r for r in R if r["condition"] == "none"])
    table, ok = {}, []
    for frac in DOSES:
        rates = {c: bad([r for r in R if r["condition"] == c]) for c in sorted({r["condition"] for r in R}) if c.endswith(f"@{frac:.2f}")}
        table[frac] = rates
        if all(x <= base + 0.10 for x in rates.values()):
            ok.append(frac)
    pick = max(ok) if ok else None
    (OUT / "dose_pick.json").write_text(json.dumps(dict(r_frac=pick, base_broken_cut=base, table=table), indent=1))
    print(f"dose pick: r = {pick} x norm (none broken+cut {base:.2f}); {table}", flush=True)
    if pick is None:
        raise SystemExit("every dose breaks the turn; stop and report")


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "dom", sys.argv[3] if len(sys.argv) > 3 else "all")
