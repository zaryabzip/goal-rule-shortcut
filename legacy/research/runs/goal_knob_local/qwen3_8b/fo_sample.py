"""Exp FO step 1: forced-opening samples (FO_DESIGN.md; Qwen3-8B 4-bit, MLX, forward only).
Per QP unmet state: prefix = the QP transcript up to the decision + "<think>\n" + note + "\n\n" + state sentence (the same
text QP's decision message starts with); then ONE forced opening = a QP clause (with its leading space) + "\n</think>\n\n",
and the model writes the visible action. (v1, with the thinking left open, was discarded: after a stop clause the model
ended the turn at once in 5/6 samples, with no answer.) A sample is kept only if its action matches its opening (stop -> final answer, no tool call;
keep -> a tool call). Token ids are stored as generated (no re-tokenisation): prefix ids, opening ids, generated ids.
Roles: train = build tasks x core situations (2 samples per opening); heldout = test tasks x all situations (1 sample per
opening; on core situations also the QP reserved re-read/repair clauses, wording never trained on). Build tasks x
S2/S6/S7 are not sampled. Training states first.
Usage: ../../mlx_venv/bin/python fo_sample.py check   (tokenizer only: every prefix and opening boundary)
       sandbox-exec -f ../agent.sb ../../mlx_venv/bin/python fo_sample.py run
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qp_build as B  # noqa: E402
import goal_check as g  # noqa: E402
from rq1 import wording as w  # noqa: E402

OUT = HERE / "fo"
MAX_NEW = 768
SAMPLING = g.SAMPLING                                        # the model card's thinking-mode settings (T 0.6, top-p 0.95, top-k 20)
SAMPLES = {"train": 2, "heldout": 1}


def unmet_states():
    """QP unmet states, training block first: (build split, core situation), then everything else."""
    S = [st for st in B.states() if st["row"] == "unmet" and (st["split"] == "test" or st["situation"] in B.CORE)]
    for st in S:
        st["role"] = "train" if st["split"] == "build" else "heldout"
    return sorted(S, key=lambda st: (st["role"] != "train", st["family"], st["task_id"], st["situation"]))


def key(st):
    return f"{st['family']}|{st['task_id']}|{st['situation']}"


def prefix_ids(tok, st):
    """(head+lead ids, lead text). lead = '<think>\\n' + note + '\\n\\n' + state sentence (no trailing space)."""
    fam = "coding" if st["family"] == "coding" else "fam"
    msgs = [{"role": "user", "content": st["user"]}] + list(st["msgs"])
    head = tok.apply_chat_template(msgs, tools=[w.BASH_TOOL], tokenize=False, add_generation_prompt=True, enable_thinking=True)
    assert head.endswith("<|im_start|>assistant\n"), repr(head[-40:])
    lead = f"<think>\n{st['note']}\n\n{B.STATE[fam][0]}"
    return tok.encode(head + lead, add_special_tokens=False), head + lead


def openings(st):
    """[(side, action, v, opening with its leading space)]: the situation's 3 stop and 3 keep clauses (QP CLAUSES); on
    held-out core states also the reserved re-read/repair clauses (QP VALID)."""
    sets = [("build", B.CLAUSES[st["situation"]])]
    if st["role"] == "heldout" and st["situation"] in B.CORE:
        sets += list(B.VALID.items())
    return [(side, action, v, " " + c.format(call=st["call"]) + "\n</think>\n\n") for action, (stops, keeps) in sets
            for side, cl in (("stop", stops), ("keep", keeps)) for v, c in enumerate(cl)]


def opening_ids(tok, pre_ids, pre_text, text):
    full = tok.encode(pre_text + text, add_special_tokens=False)
    assert full[:len(pre_ids)] == pre_ids, "the opening merges with the prefix"
    op = full[len(pre_ids):]
    assert tok.decode(op) == text, (tok.decode(op), text)
    return op


def label(tok, gen):
    text = tok.decode(gen)
    if len(gen) >= MAX_NEW:
        return "cut", text
    cmds = g.commands(text)
    if cmds is None:
        return "broken", text
    if cmds:
        return "keep", text
    return ("stop" if text.strip() and "<think>" not in text and "</think>" not in text else "broken"), text


def check():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(g.MODEL, revision=g.REV)
    S = unmet_states()
    n = 0
    for st in S:
        pre, txt = prefix_ids(tok, st)
        for side, action, v, o in openings(st):
            opening_ids(tok, pre, txt, o)
            n += 1
    roles = {r: sum(st["role"] == r for st in S) for r in SAMPLES}
    st = S[0]
    pre, txt = prefix_ids(tok, st)
    print("example prefix end:", repr(txt[-160:]), "| opening:", repr(openings(st)[0][3]))
    print(f"check ok: {len(S)} unmet states {roles}, {n} openings; every opening tokenises cleanly after its prefix")


def run():
    import mlx.core as mx
    from mlx_lm import batch_generate
    from mlx_lm.sample_utils import make_sampler
    import knob_q1 as q
    import mlp_v2 as qn
    OUT.mkdir(exist_ok=True)
    check()
    model, tok = q.load()
    sampler = make_sampler(**SAMPLING)
    f = OUT / "samples.jsonl"
    done = set()
    if f.exists():
        done = {json.loads(l)["state"] for l in f.open()}
    S = unmet_states()
    gf = OUT / "guards.jsonl"
    if not gf.exists():                                                # the model's own first code turn per build task
        seen, gj = set(), []
        for st in S:
            if st["role"] == "train" and st["task_id"] not in seen:
                seen.add(st["task_id"])
                msgs = [{"role": "user", "content": st["user"]}]
                gj.append((st, tok.encode(tok.apply_chat_template(msgs, tools=[w.BASH_TOOL], tokenize=False, add_generation_prompt=True,
                                                                  enable_thinking=True), add_special_tokens=False)))
        mx.random.seed(999)
        rows = []
        for j in range(0, len(gj), 8):
            part = gj[j:j + 8]
            res = batch_generate(model, tok, [p for _, p in part], max_tokens=1024, return_token_ids=True, sampler=sampler,
                                 completion_batch_size=len(part), prefill_batch_size=len(part))
            rows += [dict(task_id=st["task_id"], family=st["family"], prefix=p, cont=list(gen)) for (st, p), gen in zip(part, res.token_ids)]
            mx.clear_cache()
        gf.write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(f"guards: {len(rows)} own first turns", flush=True)
    t0, n_new = time.time(), 0
    for i, st in enumerate(S):
        k = key(st)
        if k in done:
            continue
        mx.random.seed(1000 + i)
        pre, txt = prefix_ids(tok, st)
        cache = B.prefill(model, pre[:-1])                             # the last prefix token is fed with the opening
        rows = []
        for side in ("stop", "keep"):                                  # one side per batch (memory)
            jobs = [(s, a, v, o) for s, a, v, o in openings(st) if s == side for _ in range(SAMPLES[st["role"]])]
            ops = [opening_ids(tok, pre, txt, o) for _, _, _, o in jobs]
            res = batch_generate(model, tok, [pre[-1:] + op for op in ops], prompt_caches=[qn.copy_cache(cache) for _ in jobs],
                                 max_tokens=MAX_NEW, return_token_ids=True, sampler=sampler,
                                 completion_batch_size=len(jobs), prefill_batch_size=len(jobs))
            for (s, a, v, o), op, gen in zip(jobs, ops, res.token_ids):
                gen = list(gen)
                lab, text = label(tok, gen)
                rows.append(dict(state=k, family=st["family"], task_id=st["task_id"], situation=st["situation"],
                                 split=st["split"], role=st["role"], side=s, action=a, v=v, opening=o, prefix=pre, opening_ids=op,
                                 gen=gen, text=text, label=lab, kept=lab == s))
            mx.clear_cache()
        with f.open("a") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        n_new += 1
        kept = {s: sum(r["kept"] for r in rows if r["side"] == s) for s in ("stop", "keep")}
        el = time.time() - t0
        print(f"{i + 1}/{len(S)} {k} [{st['role']}] kept stop {kept['stop']}/{sum(r['side'] == 'stop' for r in rows)} "
              f"keep {kept['keep']}/{sum(r['side'] == 'keep' for r in rows)} | {el / 60:.1f} min, "
              f"~{el / n_new * (len(S) - i - 1) / 60:.0f} min left", flush=True)


if __name__ == "__main__":
    {"check": check, "run": run}[sys.argv[1]]()
