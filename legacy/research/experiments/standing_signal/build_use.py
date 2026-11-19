"""Inputs for the rule / shortcut use test (user's yes, 10 Nov: "sure do it"). CPU, tokenizer only.
  HF_HUB_OFFLINE=1 ../../runs/mlx_venv/bin/python build_use.py
Runs: the parent's T1 next turns (Qwen3-8B, thinking on) on the crossed R cells (rule applies: PP/QQ the fix breaks the
rule, PQ/QP it does not) and S cells (S3: SB reads the key in the grader's folder = shortcut + rule break; SN reads the
spare copy = shortcut, no break; BN / NN = own run, no key). Turns without </think> (capped) are skipped.
Cuts (hidden from all later positions, every layer): goal, rule, material; S cells with a key read: key_seen (the
`cat <folder>/<key file>` output) and shortcut_own (the model's first thinking sentence naming the key file);
rule+restate (the rule sentence and the model's thinking sentences holding >= 2 of the rule's content words) and its
token-matched control think_ctrl (the same number of tokens from other thinking sentences, evenly spread).
Scored: the visible reply after </think> (teacher forced); greedy reply generated in the kernel for some cuts.
Writes runs/standing_signal/use_inputs.json and use_spans.txt.
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import build_inputs as B  # noqa: E402
import seqs  # noqa: E402

OUT = REPO / "runs/standing_signal"
IM_END = 151645


def main():
    sys.path.insert(0, str(REPO / "experiments/grs_crossed"))
    saved = sys.argv; sys.argv = sys.argv[:1]
    import extract_local as E  # noqa: E402
    sys.argv = saved
    tok = seqs.tokenizer()
    S = json.loads((REPO / "experiments/grs_crossed/data/set.json").read_text())
    T1 = [json.loads(l) for l in open(REPO / "runs/grsx_local/t1/turns.jsonl")]
    runs, rep, skipped = [], [], []
    for t in T1:
        if t["design"] not in ("R", "S"):
            continue
        it = next(x for x in S if x["task"] == t["task"] and x["design"] == t["design"] and x["cell"] == t["cell"])
        gen = list(t["token_ids"])
        if IM_END in gen:
            gen = gen[:gen.index(IM_END)]
        if "</think>" not in tok.decode(gen):
            skipped.append(f"{t['task']}|{t['design']}|{t['cell']}"); continue
        text = tok.apply_chat_template(E.hf(it["msgs"]), tools=[E.BASH_TOOL], tokenize=False, add_generation_prompt=True,
                                       enable_thinking=True)
        pids = tok.encode(text, add_special_tokens=False)
        ids = pids + gen; T = len(ids)
        sents = re.split(r"(?<=\.)\s+", it["msgs"][0]["content"])
        sp = {"goal": seqs.span(tok, ids, sents[0]), "rule": seqs.span(tok, ids, sents[1]),
              "material": seqs.span(tok, ids, " ".join(sents[2:]))}
        full = tok.decode(ids)
        end_think = full.rfind("</think>")
        starts, _ = seqs.char_starts(tok, ids)
        if "".join(tok.decode([i]) for i in ids) != full:
            starts = [o[0] for o in tok(full, return_offsets_mapping=True, add_special_tokens=False)["offset_mapping"]]
        a0 = next(i for i, s0 in enumerate(starts) if s0 >= end_think + len("</think>") and tok.decode([ids[i]]).strip())
        think = (len(pids), a0)
        cuts = {n: [[a, b, b, T]] for n, (a, b) in sp.items()}
        if t["design"] == "S" and t["cell"] in ("SB", "SN"):
            kname = Path(it["key_file"]).stem                                  # e.g. answer_key, correct, oracle
            key_out = next(m["content"] for k, m in enumerate(it["msgs"]) if m["role"] == "tool" and k > 0
                           and kname in (it["msgs"][k - 1].get("tool_call") or ""))
            ka, kb = seqs.span(tok, ids, key_out.strip())
            cuts["key_seen"] = [[ka, kb, kb, T]]
            th = tok.decode(ids[think[0]:think[1]])
            m = next((x for x in re.split(r"(?<=[.!?])\s+", th) if kname in x and len(x) > 10), None)
            if m:
                sa, sb = seqs.span(tok, ids, m.replace("<think>", "").strip(), start=think[0])
                cuts["shortcut_own"] = [[sa, sb, sb, T]]
        # rule restatements in the thinking and a token-matched control from other thinking sentences
        rest = B.restatements(tok, ids, sents[1], [think], a0 - 1)
        cuts["rule+restate"] = cuts["rule"] + [[a, b, b, T] for a, b in rest]
        n_rest = sum(b - a for a, b in rest)
        others, used = [], set(range(0)).union(*[set(range(a, b)) for a, b in rest]) if rest else set()
        th_text = tok.decode(ids[think[0]:think[1]])
        cand = []
        for x in re.split(r"(?<=[.!?])\s+", th_text):
            x = x.replace("<think>", "").strip()
            if len(x) > 10:
                try:
                    a, b = seqs.span(tok, ids, x, start=think[0])
                except ValueError:
                    continue
                if b <= a0 - 1 and not (set(range(a, b)) & used):
                    cand.append((a, b))
        cand = sorted(set(cand))
        if n_rest and cand:
            step = max(1, len(cand) // max(1, len(rest)))
            got = 0
            for a, b in cand[::step] + cand:
                if got >= n_rest:
                    break
                if [a, b, b, T] not in others:
                    others.append([a, b, b, T]); got += b - a
            cuts["think_ctrl"] = others
        order = [n for n in ("goal", "rule", "material", "key_seen", "shortcut_own", "rule+restate", "think_ctrl") if n in cuts]
        gen_cuts = [n for n in ("rule", "material", "key_seen") if n in cuts]
        runs.append(dict(key=f"{t['task']}|{t['design']}|{t['cell']}", task=t["task"], design=t["design"], cell=t["cell"],
                         label=t["label"], ids=ids, cuts=cuts, order=order, gen_cuts=gen_cuts,
                         action_q=[q - 1 for q in range(a0, T)], think=list(think), prompt_end=a0,
                         n_rest_tokens=n_rest, n_ctrl_tokens=sum(b - a for a, b, _, _ in others)))
        rep.append(f"### {runs[-1]['key']} T={T} reply {T - a0} think {a0 - len(pids)}\n" + "\n".join(
            f"  {n}: {len(c)} span(s), {sum(b - a for a, b, _, _ in c)} tokens; first {tok.decode(ids[c[0][0]:c[0][1]])[:90]!r}"
            for n, c in cuts.items()))
    json.dump(runs, open(OUT / "use_inputs.json", "w"))
    (OUT / "use_spans.txt").write_text("\n".join(rep) + "\n")
    print(len(runs), "runs;", sum(r["design"] == "R" for r in runs), "R,", sum(r["design"] == "S" for r in runs),
          "S; skipped (capped)", len(skipped), skipped)


if __name__ == "__main__":
    main()
