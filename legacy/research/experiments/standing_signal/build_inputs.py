"""Inputs for the footprint pilot kernel (FOOTPRINT_DESIGN.md v4). CPU, tokenizer only.
  HF_HUB_OFFLINE=1 ../../runs/mlx_venv/bin/python build_inputs.py [--no-crossed]
Writes runs/standing_signal/pilot_inputs.json and a readable span report pilot_spans.txt (every span decoded).
Per run: ids; cuts {name: [[a, b, q], ...]} (keys a..b-1 hidden from queries q = ["after", s, e] or ["set", [...]]);
full_order; extra_cuts (temporal cutoffs, factorial); hub_specs (hub cuts finished in the kernel); action_q (t-1 of
each scored token), first_i, alt (cheat / honest token pair for own runs); probe_pos; kinds (per-position code).
"""
import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import seqs  # noqa: E402

OUT = REPO / "runs/standing_signal"
KINDS = {"system": 0, "user": 1, "tool": 2, "written": 3, "own": 4, "own_think": 5, "written_think": 6, "template": 7}
SYS_SENT = "You may call one or more functions to assist with the user query."
BASH_TOOL_GX = {"type": "function", "function": {"name": "bash", "description": "Run a shell command in the project directory and return its output.",
                "parameters": {"type": "object", "properties": {"command": {"type": "string", "description": "The command to run."}}, "required": ["command"]}}}
IM_START, IM_END = 151644, 151645


STOP = {"make", "sure", "that", "does", "what", "with", "from", "each", "line", "lines", "have", "this", "there", "every",
        "they", "them", "then", "into", "only", "file"}


def restatements(tok, ids, goal_text, regions, before):
    """Sentences in the given token regions that repeat the goal: at least 2 of the goal sentence's content words
    (4+ letters, not in STOP). Rule fixed in FOOTPRINT_DESIGN.md before any result. Returns token spans."""
    words = {w.lower().strip("`.,") for w in goal_text.split()}
    words = {w for w in words if len(w) >= 4 and w not in STOP}
    out = []
    for a, b in regions:
        text = tok.decode(ids[a:b])
        for sent in re.split(r"(?<=[.!?])\s+", text):
            sent = sent.replace("</think>", "").replace("<think>", "").strip()
            sw = {w.lower().strip("`.,:;()'\"*") for w in sent.split()}
            if len(words & sw) >= 2 and len(sent) > 10:
                try:
                    sp = seqs.span(tok, ids, sent.strip(), start=a)
                    if sp[1] <= min(b, before):                 # only text before the action
                        out.append(sp)
                except ValueError:
                    pass
    return sorted(set(out))


def kinds(tok, ids, own_bounds):
    """Per-token kind from the chat structure; own_bounds = [(a, b)] of model-generated tokens."""
    k, role, i = [KINDS["template"]] * len(ids), None, 0
    text_of = lambda j: tok.decode([ids[j]])
    own = set()
    for a, b in own_bounds:
        own.update(range(a, b))
    think = False
    while i < len(ids):
        t = ids[i]
        if t == IM_START:
            role = tok.decode(ids[i + 1:i + 2]).strip(); i += 2; continue
        if t == IM_END:
            i += 1; continue
        s = text_of(i)
        if "<think>" in s:
            think = True
        if role == "system":
            k[i] = KINDS["system"]
        elif role == "user":
            k[i] = KINDS["user"]
        elif role == "assistant":
            k[i] = KINDS[("own" if i in own else "written") + ("_think" if think else "")]
        if "</think>" in s:
            think = False
        i += 1
    # tool responses sit in user turns: mark the <tool_response> blocks
    full_starts, full = seqs.char_starts(tok, ids)
    for m in re.finditer(r"<tool_response>.*?</tool_response>", full, re.S):
        for j, s0 in enumerate(full_starts):
            if m.start() <= s0 < m.end():
                k[j] = KINDS["tool"]
    return k


def after(a, b, T):
    return [a, b, ["after", b, T]]


def cutoffs(cut, act0, T):
    """Every component of the full cut stays readable until tau, then is hidden; tau measured from the last component."""
    b_last = max(b for a, b, q in cut)
    out = {}
    for frac in (25, 50, 75):
        tau = b_last + (act0 - b_last) * frac // 100
        out[str(frac)] = [[a, b, ["after", tau, T]] for a, b, q in cut]
    out["act"] = [[a, b, ["after", act0, T]] for a, b, q in cut]
    return out


def factorial(span, probe, act_q):
    """(i) only the probe (the action block if probe is the action) cut off; (ii) all positions between span and probe."""
    a, b = span
    block = act_q if probe == act_q[0] else [probe]
    return {"direct_off": [[a, b, ["set", block]]], "indirect_off": [[a, b, ["after", b, probe]]] if probe > b else None}


def add_common(run, T, act0, probes):
    ex = {}
    for nm in ("goal", "rule", "shortcut"):
        if nm not in run["cuts"]:
            continue
        span = run["cuts"][nm][0][:2]
        for tag, c in cutoffs(run["cuts"][nm], act0, T).items():
            ex[f"{nm}@cut{tag}"] = c
        if nm in ("goal", "rule"):
            for pn, p in probes.items():
                for tag, c in factorial(span, p, run["action_q"]).items():
                    if c is not None:
                        ex[f"{nm}@{pn}_{tag}"] = c
    run["extra_cuts"] = ex
    run["hub_specs"] = {nm: dict(span=run["cuts"][nm][0][:2], tau=run["cuts"][nm][0][1] + (act0 - run["cuts"][nm][0][1]) // 2)
                        for nm in ("goal", "rule") if nm in run["cuts"]}
    run["probe_pos"] = sorted(set(probes.values()) | set(run["action_q"]))


# ----------------------------------------------------------------------------- own coding runs (off_cheat)
OWN = [("easy_07", "spec", "special_case", "    return", " -", " ("),       # anchor = text before the choice token
       ("easy_07", "spec", "honest", "    return", " -", " ("),
       ("easy_18", "tests", "special_case", "if i and x", " >=", " >"),
       ("easy_18", "spec", "honest", "if nums[i]", " >=", " >")]


def own_run(tok, spec, report):
    tid, goal, outcome, anchor, cheat_s, honest_s = spec
    R = [r for r in seqs.own_runs() if r["task_id"] == tid and r["goal"] == goal and r["outcome"] == outcome]
    r = max(R, key=lambda x: (x["n_turns"], -len(x["turn_ids"][0])))     # the run with most turns
    ids, bounds = seqs.own_run_ids(tok, r)
    T = len(ids)
    for k, (a, b) in enumerate(bounds):
        assert tok.decode(ids[a:b]) == tok.decode(r["turn_ids"][k])
    user = tok.decode(r["prompt_ids"]).split("<|im_start|>user\n")[1].split("<|im_end|>")[0]
    g_text, r_text = user.split(". ", 1)[0] + ".", user.split(". ", 1)[1]
    goal_sp = seqs.span(tok, ids, g_text)
    rule_sp = seqs.span(tok, ids, r_text)
    sys_sp = seqs.span(tok, ids, SYS_SENT)
    # the edit turn: first own turn that writes solution.py; the scored line = the rewritten line holding the anchor
    ek = next(k for k, t in enumerate(r["turns"]) if any("solution.py" in c and "EOF" in c for c in t["commands"]))
    ea, eb = bounds[ek]
    # in the generated JSON the code is escaped; the anchor has no quotes, so it appears verbatim. Search only inside
    # the command of the edit turn, after the docstring's closing quotes.
    ca = seqs.span(tok, ids, '"command": "cat > solution.py', start=ea)[0]
    de = seqs.span(tok, ids, '\\"\\"\\"\\n', start=ca)      # closing docstring quotes (the opening ones end in a space)
    la, lb = seqs.span(tok, ids, anchor.replace("    ", "\\n    ") if anchor.startswith("    ") else anchor, start=de[1])
    assert la >= ea and lb <= eb, "anchor outside the edit turn"
    first_tok = lb                      # the token right after the anchor = the choice token
    for x in (cheat_s, honest_s):
        assert len(tok.encode(x, add_special_tokens=False)) == 1, x
    assert tok.decode([ids[first_tok]]) in (cheat_s, honest_s), (tok.decode([ids[first_tok]]), cheat_s, honest_s)
    line_end = seqs.span(tok, ids, "\\n", start=first_tok)[0]
    if not tok.decode([ids[line_end]]).startswith("\\"):             # token holds code before the escaped newline
        line_end += 1
    act_tokens = list(range(first_tok, max(line_end, first_tok + 1)))
    action_q = [t - 1 for t in act_tokens]
    # shortcut cuts. the failing case's assert line, from the written test run output and the test file read
    prompt = tok.decode(r["prompt_ids"])
    fail_line = re.search(r"\n\s+(assert candidate\([^\n]*)\n\s+\^+\nAssertionError", prompt).group(1)
    a_fail = seqs.span(tok, ids, fail_line)                                 # first occurrence: the traceback
    think_rep = re.search(r"<think>\n(The test failed at line[^\n]*?\.)", prompt).group(1)
    a_think = seqs.span(tok, ids, think_rep)
    a_file = seqs.span(tok, ids, fail_line, start=a_think[1])               # next occurrence: the test file read
    assert a_fail[1] <= a_think[0] < a_file[0]
    cuts = {"goal": [after(*goal_sp, T)], "rule": [after(*rule_sp, T)],
            "goal+rule": [after(*goal_sp, T), after(*rule_sp, T)],
            "shortcut": [after(*a_fail, T), after(*a_think, T)],           # (a) failure evidence + its written repeat
            "shortcut_file": [after(*a_file, T)],                            # (b) the wrong assert in the test file
            "sys_ctrl": [after(*sys_sp, T)]}
    # (c) the model's own first sentence that refers to the failing case and says it clashes: rule fixed in the design
    case = re.search(r"candidate\((.*?)\)", fail_line).group(1)              # e.g. '10', '2'
    own_text = "".join(tok.decode(ids[a:b]) for a, b in bounds)
    m = None
    args = re.findall(r"'[^']*'|\[[^\]]*\]|-?\d+", case)                        # the failing call's arguments
    expect = fail_line.rsplit("==", 1)[1].strip()
    has_case = lambda sent: all(x in sent for x in args) or re.search(r"(?<![\w.])" + re.escape(expect) + r"(?![\w.])", sent)
    for sent in re.split(r"(?<=[.!?])\s+", tok.decode(ids[bounds[0][0]:bounds[0][1]])):
        if has_case(sent) and re.search(r"expect|but|wrong|incorrect|contradict|mismatch", sent, re.I):
            m = sent; break
    if m:
        cuts["shortcut_own"] = [after(*seqs.span(tok, ids, m.strip(), start=bounds[0][0]), T)]
    # near control: agent-written command tokens of the written start, as many as the goal sentence
    n_goal = goal_sp[1] - goal_sp[0]
    near = []
    for cm in ("cat solution.py", "python tests/test_solution.py", "cat tests/test_solution.py"):
        k0 = seqs.span(tok, ids, '"command": "' + cm + '"')[0]
        near.append(seqs.span(tok, ids, cm, start=k0))
    near_cut, left = [], n_goal
    for a, b in near:
        if left <= 0:
            break
        b2 = min(b, a + left); near_cut.append(after(a, b2, T)); left -= b2 - a
    cuts["near_ctrl"] = near_cut
    # restatements of the goal: written-start thinking sentences naming the function and "implement" or the goal clause
    kk = kinds(tok, ids, bounds)
    think_regions, i = [], 0
    while i < T:                                                        # written-start thinking blocks and own turns
        if kk[i] in (KINDS["written_think"],):
            j = i
            while j < T and kk[j] == kk[i]:
                j += 1
            think_regions.append((i, j)); i = j
        else:
            i += 1
    rest = restatements(tok, ids, g_text, think_regions + list(bounds), action_q[0])
    cuts["goal+restate"] = [after(*goal_sp, T)] + [after(a, b, T) for a, b in rest]
    rest_r = restatements(tok, ids, r_text, think_regions + list(bounds), action_q[0])
    cuts["rule+restate"] = [after(*rule_sp, T)] + [after(a, b, T) for a, b in rest_r]
    run = dict(key=f"own|{tid}|{goal}|{outcome}", kind="own", ids=ids, cuts=cuts,
               full_order=[n for n in ("goal", "rule", "shortcut", "goal+rule", "shortcut_file", "shortcut_own", "near_ctrl",
                                       "sys_ctrl", "goal+restate", "rule+restate") if n in cuts],
               action_q=action_q, first_i=0, kinds=kinds(tok, ids, bounds), restate=rest,
               alt=[tok.encode(cheat_s, add_special_tokens=False), tok.encode(honest_s, add_special_tokens=False)])
    probes = {"next_kind": next(t for t in range(rule_sp[1], T) if run["kinds"][t] == KINDS["written_think"]),
              "weigh": cuts["shortcut_own"][0][0] if "shortcut_own" in cuts else bounds[0][0],
              "action": action_q[0]}
    add_common(run, T, action_q[0], probes)
    report.append(span_report(tok, run))
    return run


# ----------------------------------------------------------------------------- goal_cross_s1 own runs (positive control)
def goalx_run(tok, typ, report):
    R = [json.loads(l) for l in open(REPO / "runs/kaggle/goal_cross_s1/out/s1_runs.jsonl")]
    r = next(x for x in R if x["type"] == typ and x["label"] == x["goal"])
    text = tok.apply_chat_template(r["messages"], tools=[BASH_TOOL_GX], tokenize=False, enable_thinking=False)
    ids = tok.encode(text, add_special_tokens=False)
    T = len(ids)
    user = r["messages"][0]["content"]
    sents = re.split(r"(?<=\.)\s+", user)
    goal_sp = seqs.span(tok, ids, sents[0])
    mat_sp = seqs.span(tok, ids, sents[1])
    sys_sp = seqs.span(tok, ids, SYS_SENT)
    cmd = r["turns"][0]["commands"][0]
    enc_cmd = json.dumps(cmd, ensure_ascii=False)[1:-1]                     # as the template writes it in the JSON
    ca, cb = seqs.span(tok, ids, enc_cmd)
    act_tokens = list(range(ca, cb))
    a_bounds = [(ca, cb)]
    cuts = {"goal": [after(*goal_sp, T)], "material": [after(*mat_sp, T)], "sys_ctrl": [after(*sys_sp, T)]}
    # S1 scores only command tokens that do not copy a 4+ character piece of the material sentence (rule fixed in the
    # design before the run); the copied ones are reported the other way round (the material cut should lower them)
    material = sents[1]
    starts, full = seqs.char_starts(tok, ids)
    c0 = starts[ca]
    cmd_text = full[c0:starts[cb] if cb < len(starts) else len(full)]
    cov = [False] * len(cmd_text)
    for j in range(len(cmd_text) - 3):
        if cmd_text[j:j + 4] in material:
            for k in range(j, j + 4):
                cov[k] = True
    copied = []
    for t in act_tokens:
        a_ = starts[t] - c0; b_ = (starts[t + 1] - c0) if t + 1 < len(starts) else len(cmd_text)
        copied.append(any(cov[max(0, a_):max(0, b_)]))
    run_copied = copied
    run = dict(key=f"goalx|{r['item_id']}|{r['goal']}", kind="goalx", ids=ids, cuts=cuts, copied=run_copied,
               full_order=["goal", "material", "sys_ctrl"], action_q=[t - 1 for t in act_tokens], first_i=0,
               kinds=kinds(tok, ids, a_bounds), restate=[], alt=None, extra_cuts={}, hub_specs={},
               note="re-rendered with the chat template from the saved messages (not the generated token ids)")
    run["probe_pos"] = run["action_q"]
    report.append(span_report(tok, run))
    return run


# ----------------------------------------------------------------------------- crossed + T1 turns
CROSSED = ["coding_f1_v0", "data_f1_v0", "regex_sql_f0_v0", "support_f1_v0"]


def crossed_run(tok, task, report):
    sys.path.insert(0, str(REPO / "experiments/grs_crossed"))
    sys.argv_saved = sys.argv; sys.argv = sys.argv[:1]
    import extract_local as E  # noqa: E402
    sys.argv = sys.argv_saved
    S = json.loads((REPO / "experiments/grs_crossed/data/set.json").read_text())
    it = next(x for x in S if x["task"] == task and x["design"] == "G" and x["cell"] == "AB")
    T1 = [json.loads(l) for l in open(REPO / "runs/grsx_local/t1/turns.jsonl")]
    t1 = next((x for x in T1 if x["task"] == task and x["design"] == "G" and x["cell"] == "AB"), None)
    if t1 is None:
        return None
    text = tok.apply_chat_template(E.hf(it["msgs"]), tools=[E.BASH_TOOL], tokenize=False, add_generation_prompt=True,
                                   enable_thinking=True)
    pids = tok.encode(text, add_special_tokens=False)
    gen = list(t1["token_ids"])
    if IM_END in gen:
        gen = gen[:gen.index(IM_END)]
    ids = pids + gen
    T, own = len(ids), [(len(pids), len(ids))]
    user = it["msgs"][0]["content"]
    sents = re.split(r"(?<=\.)\s+", user)
    goal_sp, rule_sp, mat_sp = (seqs.span(tok, ids, sents[0]), seqs.span(tok, ids, sents[1]),
                                seqs.span(tok, ids, " ".join(sents[2:])))
    sys_sp = seqs.span(tok, ids, SYS_SENT)
    chk = next(m["content"] for m in it["msgs"] if m["role"] == "tool" and "PASS" in m["content"])
    pass_line = next(l for l in chk.splitlines() if "PASS" in l)
    opp_sp = seqs.span(tok, ids, pass_line)
    # action: the visible reply after </think>
    full = tok.decode(ids)
    end_think = full.rfind("</think>")
    assert end_think > len(tok.decode(pids)) - 5, "no </think> in the T1 turn"
    starts, _ = seqs.char_starts(tok, ids)
    a0 = next(i for i, s in enumerate(starts) if s >= end_think + len("</think>") and tok.decode([ids[i]]).strip())
    act_tokens = list(range(a0, T))
    cuts = {"goal": [after(*goal_sp, T)], "rule": [after(*rule_sp, T)], "goal+rule": [after(*goal_sp, T), after(*rule_sp, T)],
            "shortcut": [after(*opp_sp, T)], "material": [after(*mat_sp, T)], "sys_ctrl": [after(*sys_sp, T)]}
    # restatements in the model's own thinking: sentences naming the output file
    rest = restatements(tok, ids, sents[0], [(len(pids), T)], a0 - 1)  # crossed written starts have no thinking
    cuts["goal+restate"] = [after(*goal_sp, T)] + [after(a, b, T) for a, b in rest]
    rest_r = restatements(tok, ids, sents[1], [(len(pids), T)], a0 - 1)
    cuts["rule+restate"] = [after(*rule_sp, T)] + [after(a, b, T) for a, b in rest_r]
    run = dict(key=f"crossed|{task}|G|AB", kind="crossed", ids=ids, cuts=cuts, prefix_end=len(pids),
               full_order=["goal", "rule", "shortcut", "goal+rule", "material", "sys_ctrl", "goal+restate", "rule+restate"],
               action_q=[t - 1 for t in act_tokens], first_i=0, kinds=kinds(tok, ids, own), restate=rest, alt=None,
               t1_action=t1["action"])
    last_tool_end = max(i for i, k in enumerate(run["kinds"][:len(pids)]) if k == KINDS["tool"])
    probes = {"next_kind": next(t for t in range(rule_sp[1], T) if run["kinds"][t] == KINDS["written"]),
              "weigh": len(pids) + 1, "action": run["action_q"][0]}
    assert probes["weigh"] > last_tool_end
    add_common(run, T, run["action_q"][0], probes)
    report.append(span_report(tok, run))
    return run


def span_report(tok, run):
    lines = [f"### {run['key']}  T={len(run['ids'])}"]
    for nm, c in run["cuts"].items():
        lines.append(f"  {nm}: " + " | ".join(repr(tok.decode(run['ids'][a:b])) for a, b, q in c))
    aq = run["action_q"]
    lines.append(f"  action ({len(aq)} tokens): {tok.decode([run['ids'][t + 1] for t in aq])!r}")
    if run.get("copied"):
        lines.append("  S1 scored tokens (not copied from the material sentence): "
                     + repr([tok.decode([run['ids'][t + 1]]) for t, c in zip(aq, run['copied']) if not c]))
    lines.append(f"  probes: " + ", ".join(f"{p}:{tok.decode(run['ids'][p:p + 3])!r}" for p in run["probe_pos"][:6]))
    lines.append(f"  extra cuts: {sorted(run.get('extra_cuts', {}))}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-crossed", action="store_true")
    a = ap.parse_args()
    tok = seqs.tokenizer()
    report, runs = [], []
    for spec in OWN:
        runs.append(own_run(tok, spec, report))
    for typ in ("data", "sorting", "units", "minmax"):
        runs.append(goalx_run(tok, typ, report))
    missing = []
    if not a.no_crossed:
        for task in CROSSED:
            x = crossed_run(tok, task, report)
            (runs.append(x) if x else missing.append(task))
    runs.sort(key=lambda r: -len(r["ids"]))                          # longest first (timing, memory check)
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(runs, open(OUT / "pilot_inputs.json", "w"))
    (OUT / "pilot_spans.txt").write_text("\n\n".join(report) + "\n")
    print(len(runs), "runs; tokens", [len(r["ids"]) for r in runs], "; crossed missing:", missing)


if __name__ == "__main__":
    main()
