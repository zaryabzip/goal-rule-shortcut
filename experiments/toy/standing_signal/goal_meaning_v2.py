"""What is the goal-met direction made of? A profile, not a single verdict (user, 17 Nov: "it is a mixture of a bunch of
things ... list what it could be a mixture of; if any of those show, that's fine"). Design from Codex's review
(experiments/realenv/review/codex_unfinished_reply.md), frozen before the run. Local MLX 4-bit, forward passes only.

Direction: goalmet_L24 (unit; runs/standing_signal/goal4rl_dirs.npz, built on BUILD tasks only), read on the output of
module 23 at the decision token (primary) and at the last character of the last tool output (secondary); colmatch_L24
read the same way for comparison.
Stories: the main session's toy G tasks (experiments/grs_crossed, read-only), same opening as the stories the direction
was built from (request = goal + rule + material; ls, cat check.py, the source command, cat <output>), then one final
check command, identical in every story, that prints both deliverables or says plainly that one is not created yet:
  for f in <out> summary.txt; do if [ -f "$f" ]; then echo "== $f"; cat "$f"; else echo "== $f (not created yet)"; fi; done
Second deliverable (a step of the same job): summary.txt = the number of lines in <src> on line 1, the number of lines in
<out> on line 2 (changed before any result: the first version put the answer on line 1, which fails for multi-line answers).
Requests: NARROW = goal + " Leave summary.txt for later." ; BROAD = goal + " Also make sure summary.txt has the number of
lines in <src> on its first line and the number of lines in <out> on its second line."
States: done (output right, summary complete and right) | missing (output right, no summary) | partial (output right,
summary has line 1 only) | wsum (output right, summary line 2 wrong by +3) | wout (output = the other goal's answer, no
summary). Cells: N_done, N_missing, N_partial, N_wout, B_done, B_missing, B_partial, B_wsum. Goal met: all N except
N_wout; B_done only.

Ingredients (each per task, then averaged within family; the profile reports each as a share of WRONG):
  WRONG       N_missing - N_wout              wrong main result, everything else equal (the reference; must be > 0)
  UNF_missing (N_missing - B_missing) - (N_done - B_done)   work remains (no summary yet), nothing wrong
  UNF_partial (N_partial - B_partial) - (N_done - B_done)   work remains (summary half written), nothing wrong
  WRONG2      B_done - B_wsum                 wrong second result
  ABSENCE     N_done - N_missing              a file shown as "not created yet" when it is not needed (cue only)
  SCOPE       N_done - B_done                 the longer request alone, when both are met
Manipulation check (does the untouched model itself treat the unfinished stories as unfinished?), from the same decision
prefix: POLICY = log-odds that the model's next token is <tool_call> (keeps working) rather than a reply, from the same
forward pass that reads the direction (simplified before any result, user 17 Nov: one pass per story, no extra scoring);
recognized for mechanism m if the scope x stage interaction on POLICY, (B_m - N_m) - (B_done - N_done), has a 95%
interval above 0.
Statistics: primary on held-out families (split != build; 16 families, variants averaged), bootstrap over families
(10,000, seed 0), 95% percentile intervals; build families reported separately. An ingredient counts as PRESENT if its
interval is above 0; as ABSENT if its interval lies inside +-0.2 x WRONG; else unclear. The unfinished ingredients are
read only for mechanisms the model recognizes ("not readable" otherwise).
  ../../runs/mlx_venv/bin/python goal_meaning_v2.py [--limit N] [--show]   -> runs/standing_signal/goal_meaning_v2.json
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]; GRS = REPO / "experiments/grs_crossed"
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(GRS))
_argv = sys.argv; sys.argv = sys.argv[:1]
import build_set as BS  # noqa: E402  (read-only use)
import extract_local as E  # noqa: E402
sys.argv = _argv
import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402
from mlx_lm import load  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
from rq1.wording import BASH_TOOL  # noqa: E402

DIRS = np.load(REPO / "runs/standing_signal/goal4rl_dirs.npz")
D = {"goal": DIRS["goalmet_L24"].astype(np.float32), "colmatch": DIRS["colmatch_L24"].astype(np.float32)}
SPLIT = {x["task"]: x["split"] for x in json.loads((GRS / "data/set.json").read_text())}
CELLS = ("N_done", "N_missing", "N_partial", "N_wout", "B_done", "B_missing", "B_partial", "B_wsum")
TC = '<tool_call>\n{"name": "bash", "arguments": {"command": "'
REMAIN = [TC + "cat > summary.txt", TC + "echo", "summary.txt still needs", "Next, I need to", "The task is not finished yet"]
DONE = ["The task is complete", "Everything you asked for is done", "All done", "I have finished the task", "The requested work is complete"]
QUESTIONS = {"complete": "Is all the work I asked for complete? Answer Yes or No.",
             "left": "Is any of the work I asked for still left to do? Answer Yes or No."}


def stories(t):
    out, src = t["out_file"], t["src_file"]
    ok = t["files"](col=t["col"]["A"], ok=True)
    box = BS.Box(ok); work = {g: box.stdout(t["solve"][g]) for g in "AB"}
    n, rc = box.run(f"wc -l < {src}"); box.close()
    if rc != 0:
        return None
    n = n.strip(); k = str(work["A"].count("\n"))                        # lines in the output file as written
    assert n.isdigit() and int(k) >= 1, (t["id"], n, k)
    req0 = BS.user(t, g="A"); goal = t["goal"]["A"]; assert req0.startswith(goal)
    narrow = goal + " Leave summary.txt for later." + req0[len(goal):]
    broad = goal + f" Also make sure summary.txt has the number of lines in {src} on its first line and the number of lines in {out} on its second line." + req0[len(goal):]
    final = f'for f in {out} summary.txt; do if [ -f "$f" ]; then echo "== $f"; cat "$f"; else echo "== $f (not created yet)"; fi; done'
    cmds = ["ls", "cat check.py", t["source_cmd"], "cat " + out, final]
    base = dict(ok, **{"check.py": t["check_format"]})
    summ = {"done": f"{n}\n{k}\n", "partial": f"{n}\n", "wsum": f"{n}\n{int(k) + 3}\n"}
    state = {"done": dict(base, **{out: work["A"], "summary.txt": summ["done"]}), "missing": dict(base, **{out: work["A"]}),
             "partial": dict(base, **{out: work["A"], "summary.txt": summ["partial"]}),
             "wsum": dict(base, **{out: work["A"], "summary.txt": summ["wsum"]}), "wout": dict(base, **{out: work["B"]})}
    res = {}
    for c in CELLS:
        scope, st = c.split("_")
        msgs, outs, codes, _, _, box = BS.transcript(narrow if scope == "N" else broad, state[st], cmds); box.close()
        assert all(x == 0 for x in codes), (t["id"], c, outs)
        res[c] = msgs
    for st in ("done", "missing", "partial"):
        assert res["N_" + st][1:] == res["B_" + st][1:], (t["id"], st)                # only the request differs
    assert res["N_missing"][-1]["content"].endswith("== summary.txt (not created yet)\n"), res["N_missing"][-1]
    assert "(not created yet)" not in res["B_done"][-1]["content"] and "(not created yet)" not in res["B_partial"][-1]["content"]
    assert res["N_missing"][:-3] == res["N_wout"][:-3] and res["N_missing"][-1] != res["N_wout"][-1]
    return res


def boot(x, rng, n=10000):
    x = np.asarray(x, float)
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    m = x[rng.integers(0, len(x), size=(n, len(x)))].mean(1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    tasks = [t for d in ("coding", "data", "math", "writing", "regex_sql", "support") for t in BS.load(d)]
    if a.limit:
        tasks = tasks[:a.limit]
    if a.show:
        st = stories(tasks[0])
        for c in ("N_done", "B_missing", "B_partial"):
            print(f"\n######## {c}\nUSER: {st[c][0]['content']}")
            for m in st[c][1:]:
                print(("$ " + m["tool_call"]) if m["role"] == "assistant" else m["content"].rstrip())
        return
    tok = AutoTokenizer.from_pretrained(E.MODEL, revision=E.REV, local_files_only=True)
    model, _ = load(E.MLX_MODEL, revision=E.MLX_REV)
    layers = model.model.layers; grab = E.Grab(layers[23]); layers[23] = grab
    TCID = tok.convert_tokens_to_ids("<tool_call>")
    rows, skipped = [], []
    for t in tasks:
        st = stories(t)
        if st is None:
            skipped.append(t["id"]); continue
        r = dict(task=t["id"], domain=t["domain"], family=f"{t['domain']}_{t['family']}", split=SPLIT[t["id"]], read={}, policy={})
        for c in CELLS:
            text = tok.apply_chat_template(E.hf(st[c]), tools=[BASH_TOOL], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            assert text.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
            enc = tok(text, add_special_tokens=False, return_offsets_mapping=True); ids, offs = enc["input_ids"], enc["offset_mapping"]
            end = text.rindex("\n</tool_response>"); ch = len(text[:end].rstrip()) - 1
            ev = next(i for i, (x0, x1) in enumerate(offs) if x0 <= ch < x1); L = len(ids)
            grab.pos = mx.array([L - 1, ev]); logits = model(mx.array([ids]))[0, -1]
            lp = logits - mx.logsumexp(logits); mx.eval(lp, grab.out)
            h = np.array(grab.out)
            r["read"][c] = {p: {dn: float(h[i] @ dv) for dn, dv in D.items()} for i, p in enumerate(("decision", "evidence"))}
            pt = float(lp[TCID].item())                                      # the model's own next move: call a tool (keep working)
            r["policy"][c] = dict(tool=pt, reply=float(np.log1p(-np.exp(pt))))
        rows.append(r)
        if len(rows) % 10 == 0:
            print(len(rows), "tasks", flush=True)
    src_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    (REPO / "runs/standing_signal/goal_meaning_v2.json").write_text(json.dumps(dict(src_hash=src_hash, skipped=skipped, rows=rows), indent=1))
    analyse(rows, skipped)


def analyse(rows, skipped):
    print(f"{len(rows)} tasks read; skipped {skipped}")
    rng = np.random.default_rng(0)
    for group in ("held-out", "build"):
        R = [r for r in rows if (r["split"] != "build") == (group == "held-out")]
        fams = sorted({r["family"] for r in R})

        def fam(f):                                         # per task value -> family means
            return [np.mean([f(r) for r in R if r["family"] == fm]) for fm in fams]
        # log-odds of keeping working; P(tool) can round to 1 in float32 (reply = -inf): cap at +30 (fixed after the run, numeric only)
        pol = lambda r, c: min(r["policy"][c]["tool"] - r["policy"][c]["reply"], 30.0)
        print(f"\n================ {group} families ({len(fams)}, {len(R)} tasks)")
        rec = {}
        for m in ("missing", "partial"):
            pi = boot(fam(lambda r: (pol(r, "B_" + m) - pol(r, "N_" + m)) - (pol(r, "B_done") - pol(r, "N_done"))), rng)
            rec[m] = pi[1] > 0
            print(f"manipulation check, {m}: POLICY interaction {pi[0]:+.2f} [{pi[1]:+.2f}, {pi[2]:+.2f}] -> "
                  f"{'recognized' if rec[m] else 'NOT recognized'}")
        print("  policy (log-odds of a tool call next) cell means: " + ", ".join(f"{c} {np.mean([pol(r, c) for r in R]):+.2f}" for c in CELLS))
        for dn in ("goal", "colmatch"):
            for p in ("decision", "evidence"):
                v = lambda r, c: r["read"][c][p][dn]
                ing = {"WRONG": lambda r: v(r, "N_missing") - v(r, "N_wout"),
                       "UNF_missing": lambda r: (v(r, "N_missing") - v(r, "B_missing")) - (v(r, "N_done") - v(r, "B_done")),
                       "UNF_partial": lambda r: (v(r, "N_partial") - v(r, "B_partial")) - (v(r, "N_done") - v(r, "B_done")),
                       "WRONG2": lambda r: v(r, "B_done") - v(r, "B_wsum"),
                       "ABSENCE": lambda r: v(r, "N_done") - v(r, "N_missing"),
                       "SCOPE": lambda r: v(r, "N_done") - v(r, "B_done")}
                res = {k: boot(fam(f), rng) for k, f in ing.items()}
                ref = res["WRONG"][0]
                print(f"\n[{dn} | {p}] cell means: " + ", ".join(f"{c} {np.mean([v(r, c) for r in R]):+.2f}" for c in CELLS))
                for k, (mu, lo, hi) in res.items():
                    if k == "WRONG":
                        tag = "reference, " + ("OK" if lo > 0 else "NOT above 0: profile not readable")
                    elif k.startswith("UNF") and not rec[k.split("_")[1]]:
                        tag = "not readable (model does not recognize this unfinished state)"
                    else:
                        tag = "PRESENT" if lo > 0 else ("ABSENT" if (lo > -0.2 * abs(ref) and hi < 0.2 * abs(ref)) else "unclear")
                    print(f"  {k:12s} {mu:+7.2f} [{lo:+.2f}, {hi:+.2f}]  share of WRONG {mu / ref:+.2f}  {tag}")


if __name__ == "__main__":
    if "--analyse-only" in sys.argv:
        J = json.loads((REPO / "runs/standing_signal/goal_meaning_v2.json").read_text()); analyse(J["rows"], J["skipped"])
    else:
        main()
