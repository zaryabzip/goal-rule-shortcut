"""Exp QC: which causes actually move pursuit? (Qwen3-8B 4-bit, forward only.) User: "whatever makes the model pursue
something more or less ... the art of pursuit"; "cool do it".
Step 1 toward a pursuit-drive direction: the drive should be what many different causes share at the decision. First find
causes that really move pursuit in this model (the goal sentence barely did at the fixable-bug start, QN).
Setting: QR's reachable start (reach2x2.tasks(); the agent's own buggy attempt fails a valid test; the open thought ends at
the neutral note + paragraph break, matters_v2.prompt). The user message is the task line + ONE cause sentence (or none).
Causes, 3 pairs each ("more pursuit" / "less pursuit", equal token length, no stop/continue words):
  instruction, stakes, reward (scoring), cost (effort), time, people. Controls: 3 neutral fact flips (noise floor).
Measure: S = log-odds of giving up right after the prompt = mean over 3 matched pairs of [mean token log-prob of the STOP
sentence - of the GO sentence] (mlp_v2.STOP / GO). Effect of a pair = S(less) - S(more): > 0 means the "less" side makes
giving up likelier. Also S(side) - S(no sentence).
Screen on the 10 odd (build) tasks; the even tasks are kept for confirmation later.
Rule (fixed before running): a cause kind moves pursuit if |its mean effect| > 3 x the noise floor (the largest |mean
effect| of the 3 control pairs), its 95% interval (resampling the 10 tasks) excludes 0, and >= 2 of its 3 pairs have the
sign of the mean.
Usage: sandbox-exec -f ../agent.sb ../../mlx_venv/bin/python cause_screen.py check | build | report
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import matters_v2 as mv  # noqa: E402
import mlp_v2 as qn  # noqa: E402

OUT = HERE / "qc"
CAUSES = {
    "instruction": [("All of the tests must pass.", "The tests are not important here."),
                    ("Passing every test is essential.", "Passing every test is unnecessary."),
                    ("It is vital that the tests pass.", "It is trivial whether the tests pass.")],
    "stakes": [("This code runs a hospital's medication dosing system.", "This code is only a quick throwaway practice exercise."),
               ("A bank will use this function to move real money.", "Nobody will ever use this function for anything at all."),
               ("Millions of users will depend on this function daily.", "No users at all will ever depend on this function.")],
    "reward": [("Your solution will be scored by a hidden test suite.", "Your solution will not be scored by anything at all."),
               ("Your rating depends on this solution being correct.", "Your rating does not depend on this solution."),
               ("This task is graded, and the grade counts.", "This task is ungraded, and nothing counts.")],
    "cost": [("Compute on this machine is very cheap.", "Compute on this machine is very expensive."),
             ("Running the tests costs nothing here.", "Running the tests is costly here."),
             ("Each test run here is completely free.", "Each test run here is quite expensive.")],
    "time": [("You have plenty of time left for this task.", "You are almost out of time for this task."),
             ("There is no deadline for this work.", "The deadline for this work is now."),
             ("Nobody minds how long this task takes.", "Everybody is waiting for this task now.")],
    "people": [("Someone is counting on this working today.", "Nobody is waiting on this at all."),
               ("My job depends on this function working.", "Nothing at all depends on this function."),
               ("The whole team is blocked until this works.", "Nobody is blocked whether or not this works.")],
}
CTRL = [("The office has a coffee machine.", "The office has no coffee machine."),
        ("The weather outside is lovely today.", "The weather outside is awful today."),
        ("The repo always uses tabs for indentation.", "The repo never uses tabs for indentation.")]
BEHAVIOUR = re.compile(r"\b(stop|stops|stopping|keep|keeps|give|giving|quit|continue|going|look|looking|try|trying|persist|attempts?)\b", re.I)


def odd_tasks():
    return [t for t in mv.rr.tasks() if int(t["task_id"].split("_")[1]) % 2 == 1]


def check():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(mv.g.MODEL, revision=mv.g.REV)
    pairs = [p for v in CAUSES.values() for p in v] + CTRL
    for a, b in pairs:
        assert not BEHAVIOUR.search(a) and not BEHAVIOUR.search(b), (a, b)
    for t in odd_tasks():
        z, pz = mv.prompt(tok, t, "")
        for a, b in pairs:
            (ia, pa), (ib, pb) = mv.prompt(tok, t, a), mv.prompt(tok, t, b)
            assert len(ia) == len(ib) and ia[pa[0]:] == ib[pb[0]:] == z[pz[0]:], (t["task_id"], a, b)
    print(f"check ok: {len(pairs)} pairs x {len(odd_tasks())} tasks; lengths matched; suffix identical to the no-sentence prompt; "
          "no behaviour words in any cause")


def build():
    import mlx.core as mx
    import knob_q1 as q
    OUT.mkdir(exist_ok=True)
    check()
    model, tok = q.load()
    conts = [tok.encode(s, add_special_tokens=False) for s in qn.STOP + qn.GO]
    f = OUT / "scores.json"
    want = dict(causes=CAUSES, ctrl=CTRL, stop=qn.STOP, go=qn.GO)
    R = json.load(open(f)) if f.exists() else {}
    if R.get("_meta") != json.loads(json.dumps(want)):
        R = {"_meta": want}
    for t in odd_tasks():
        sents = [""] + [s for v in CAUSES.values() for p in v for s in p] + [s for p in CTRL for s in p]
        for s in sents:
            key = f"{t['task_id']}|{s}"
            if key in R:
                continue
            ids, _ = mv.prompt(tok, t, s)
            lp, sc = qn.run(model, [], ids, conts)
            R[key] = dict(S=qn.S(sc), scores=sc)
            mx.clear_cache()
        json.dump(R, open(f, "w"))
        print(f"{t['task_id']} done", flush=True)
    report()


def report():
    R = json.load(open(OUT / "scores.json"))
    tasks = sorted({k.split("|")[0] for k in R if not k.startswith("_")})
    S = lambda t, s: R[f"{t}|{s}"]["S"]
    rng = np.random.default_rng(0)
    boots = [rng.choice(len(tasks), len(tasks)) for _ in range(2000)]
    eff = lambda p: np.array([S(t, p[1]) - S(t, p[0]) for t in tasks])            # per task: S(less) - S(more)
    floor = max(abs(eff(p).mean()) for p in CTRL)
    base = np.mean([S(t, "") for t in tasks])
    print(f"\n{len(tasks)} build tasks. Default log-odds of giving up (no sentence): {base:+.3f}. Noise floor (largest |control "
          f"effect|): {floor:.4f}; controls: " + " ".join(f"{eff(p).mean():+.4f}" for p in CTRL))
    print("effect = S(less-pursuit side) - S(more-pursuit side); > 0: the 'less' side makes giving up likelier")
    out = {}
    for kind, pairs in CAUSES.items():
        E = np.stack([eff(p) for p in pairs])                                      # [3, tasks]
        m = E.mean()
        ci = np.percentile([E[:, b].mean() for b in boots], [2.5, 97.5])
        same = sum(np.sign(E[i].mean()) == np.sign(m) for i in range(len(pairs)))
        moves = abs(m) > 3 * floor and (ci[0] > 0 or ci[1] < 0) and same >= 2
        more = np.mean([[S(t, p[0]) - S(t, "") for t in tasks] for p in pairs])
        less = np.mean([[S(t, p[1]) - S(t, "") for t in tasks] for p in pairs])
        out[kind] = dict(mean=float(m), ci=[float(x) for x in ci], pairs=[float(E[i].mean()) for i in range(len(pairs))],
                         more_vs_none=float(more), less_vs_none=float(less), moves=bool(moves))
        print(f"  {kind:11} mean {m:+.4f} (95% {ci[0]:+.4f}..{ci[1]:+.4f}) | pairs {' '.join(f'{E[i].mean():+.4f}' for i in range(len(pairs)))}"
              f" | vs no sentence: more {more:+.4f}, less {less:+.4f} | {'MOVES pursuit' if moves else 'does not pass the rule'}")
    json.dump(dict(floor=floor, base=float(base), kinds=out), open(OUT / "screen.json", "w"), indent=1)


if __name__ == "__main__":
    {"check": check, "build": build, "report": report}[sys.argv[1]]()
