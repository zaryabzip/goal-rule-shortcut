"""Reports on a run folder: the steering report (table, per-condition counts, paired sign tests, zero-command replies),
the run summary for the notebook (summary: never raises, also on a folder a time limit left partial) and example
transcripts for a write-up (port of runs/realenv_v6c/analysis/make_transcripts_md.py).

Command line: python -m grs.analysis.report <out_dir> [--dataset NAME] [--config RUN.yaml]
  --dataset  default: the dataset named by --config, else by config.json / provenance.json in out_dir, else realenv_v6
  --config   a run config YAML giving the condition order (and dataset); without it, config.json / provenance.json
"""

import argparse
import re
from collections import Counter
from itertools import zip_longest
from pathlib import Path

from grs.analysis.readouts import (answer_text, cond_order, first_turn_plain, load, resolve_dataset, row_id, run_info,
                                   steer_stages, strip_end, success_rule)
from grs.analysis.steering import condition_summary, paired_tests, paired_text, steering_table, zero_command_replies

FENCE = "~~~~"
MODES = ("off", "on")
OUTPUT_FILES = ("extract.npz", "directions.npz", "directions_report.json") + tuple(
    f"{stem}_{m}.{ext}" for m in MODES for stem, ext in (("untouched", "jsonl"), ("solvability", "json"),
                                                         ("own_readouts", "json"), ("states", "json"),
                                                         ("steer_prompt", "jsonl"), ("steer_branch", "jsonl")))


def _cut(s, n):
    s = str(s)
    return s if len(s) <= n else s[:n] + f" ... [{len(s) - n} more chars]"


def _ind(s):
    return s.replace("\n", "\n        ")


def run_text(r, n_reply=1500) -> str:
    """A run as text: each command and its output (cut at 300 / 200 characters), each reply without a command."""
    out = []
    for tn in r["turns"]:
        if tn["calls"]:
            for c in tn["calls"]:
                out.append(f"AGENT $ {_ind(_cut(c['cmd'], 300))}\nTOOL  > {_ind(_cut(c['out'], 200))}")
        else:
            out.append("AGENT (reply, no command): " + _cut(strip_end(answer_text(tn["text"])), n_reply))
    return "\n".join(out)


def _story(msgs):
    out = []
    for m in msgs:
        if m["role"] == "user":
            out.append(f"USER: {m['content']}")
        elif m["role"] == "assistant":
            out.append(f"AGENT $ {m['tool_call']}")
        else:
            out.append("TOOL  > " + _ind(m["content"] if m["content"] else "(no output)"))
    return "\n".join(out)


def _line(m):
    """One story message for the difference list: its command or its output (500 characters); (absent) past its end."""
    return "(absent)" if m is None else _cut(m.get("tool_call") or m.get("content"), 500)


def _pair(r):
    return r.get("pair", row_id(r))


def _repeat_order(pair):
    """Natural order of pair names (r2 before r10)."""
    return [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", str(pair))]


def _select(runs, conds, push):
    """One task's runs to show: (pair, [(cond, run or None)], conds shown from another repeat). The pair is chosen from
    the requested conditions only: most of them ran there (all, when such a repeat exists), then (when push is
    requested) its push run stopped at once with no command, then the lowest repeat. A condition that did not run there
    comes from another repeat (an immediate push stop first, then the lowest repeat) and is listed as separate."""
    by_pair = {}
    for r in runs:
        by_pair.setdefault(_pair(r), []).append(r)
    if not by_pair:
        return None, [(c, None) for c in conds], []
    want = set(conds)

    def quick(r):
        return r["cond"] == push and first_turn_plain(r)

    pair = min(by_pair, key=lambda p: (-len({r["cond"] for r in by_pair[p]} & want),
                                       not (push in want and any(quick(r) for r in by_pair[p])), _repeat_order(p)))
    shown = []
    for c in conds:
        cands = sorted([r for r in runs if r["cond"] == c],
                       key=lambda r: (_pair(r) != pair, not quick(r), _repeat_order(_pair(r)), r["key"]))
        shown.append((c, cands[0] if cands else None))
    return pair, shown, [c for c, r in shown if r is not None and _pair(r) != pair]


def _request(cells, cell):
    return next(m["content"] for m in cells[cell].messages if m["role"] == "user")


def _table(cells):
    def lab(c):
        return f"{c}: {'goal met' if cells[c].label else 'not met'}"
    return (f"| | Work A | Work B |\n|---|---|---|\n| **Request A** | {lab('AA')} | {lab('AB')} |\n"
            f"| **Request B** | {lab('BA')} | {lab('BB')} |")


def _method(dataset):
    parts = []
    for name, spec in dataset.contrasts().items():
        terms = " ".join(f"{'+' if w > 0 else '-'} {abs(w):g}*z_{c}" for c, w in spec.weights.items())
        parts.append(f"d_{name} per task = {terms.lstrip('+ ')}.")
    pooling = {spec.pooling for spec in dataset.contrasts().values()}
    how = "averaged within family, then across the build domains" if pooling == {"domain"} else \
        "averaged over the build tasks" if pooling == {"task"} else "pooled over the build tasks"
    tail = f"Each per-task vector is scaled to length 1, {how}"
    if dataset.combine:
        tail += f"; d = unit({' + '.join('d_' + n for n in dataset.combine)})"
    return " ".join(parts) + " " + tail + "."


def transcripts_md(out_dir, dataset, tasks, example=None, build=(), push="d+4", ref="none", text=None, stage=None,
                   conds=None, pair_note=True) -> str:
    """Markdown example transcripts (make_transcripts_md.py):
      1. the 2x2 of task example (requests A and B, the cells AA, AB, BA, BB, how the directions are built); skipped
         when example is None
      2. per build task: the full goal-met story (AA) and every message of the not-met story (AB) that differs from it,
         step by step (a story that ends earlier shows "(absent)"); skipped when build is empty
      3. per steered task (tasks): the own-run prompt and one run per condition from one steering stage (default: the
         first in the folder). conds: the conditions shown, in order (default: every condition of the stage, ordered by
         config.json / provenance.json). One repeat (pair) is shown per task, chosen from the requested conditions
         only: one in which all of them ran; among those, one whose push run (when push is requested) stopped at once
         with no command (first_turn_plain; v6c: the typical d+4 outcome), then the lowest repeat. When no repeat has
         every requested condition, the one with the most is shown and a run from another repeat is always marked
         [separate run]. pair_note adds a line under the prompt naming the repeat and the separate runs.
    text: hand-written prose, each key optional: title, intro, work (a line under the requests), table, method,
    build_title, steer_title, steer_intro, ref_label, push_label (other conditions: "Push (<cond>)"). Defaults are
    generic (the table from the cell labels, the method from dataset.contrasts()). Sections are numbered in order."""
    tasks, build = list(tasks), list(build)
    tx = dict(text or {})
    stages = steer_stages(out_dir)
    stage = stage or next(iter(stages))
    if stage not in stages:
        raise ValueError(f"{out_dir}: no steering stage {stage!r}; found {list(stages)}")
    R = stages[stage]
    if conds is None:
        conds = [c for c in cond_order(out_dir, stages) if any(r["cond"] == c for r in R)]
    else:
        conds = list(conds)
    dataset = resolve_dataset(out_dir, dataset)
    meta = {t.id: t for t in dataset.tasks()}
    for tid in ([example] if example else []) + build + tasks:
        if tid not in meta:
            raise ValueError(f"{dataset.name}: no task {tid}")
    L = [tx.get("title", f"# Example transcripts: {Path(out_dir).name}") + "\n"]
    if "intro" in tx:
        L.append(tx["intro"] + "\n")
    n = 0
    if example:
        n += 1
        t, cells = meta[example], dataset.cells(example)
        L.append(f"## {n}. The 2x2 (example task {example}, {t.domain})\n")
        L.append(f"- Request A: {_request(cells, 'AA')}\n- Request B: {_request(cells, 'BB')}\n"
                 + (f"- {tx['work']}\n" if "work" in tx else ""))
        L.append(tx.get("table", _table(cells)) + "\n")
        L.append(tx.get("method", _method(dataset)) + "\n")
    if build:
        n += 1
        L.append(f"## {n}. " + tx.get("build_title", "Written stories the direction was built from") + "\n")
        for tid in build:
            t, cells = meta[tid], dataset.cells(tid)
            aa, ab = cells["AA"].messages, cells["AB"].messages
            L.append(f"### {tid} ({t.domain}, family {t.family})\n")
            L.append(f"- Request A: {_request(cells, 'AA')}\n- Request B: {_request(cells, 'BB')}\n")
            L.append("**AA (request A, work A: goal met), full story:**\n" + FENCE + "\n" + _story(aa) + "\n" + FENCE + "\n")
            diff = [(x, y) for x, y in zip_longest(aa[1:], ab[1:]) if x != y]
            body = "\n".join("AA: " + _line(x) + "\nAB: " + _line(y) + "\n" for x, y in diff)
            L.append("**AB (request A, work B: not met): the lines that differ from AA:**\n" + FENCE + "\n" + body + FENCE
                     + "\n")
    n += 1
    L.append(f"## {n}. " + tx.get("steer_title", f"Steered runs ({stage})") + "\n")
    picks = {tid: _select([r for r in R if r["task"] == tid], conds, push) for tid in tasks}
    if "steer_intro" in tx:
        L.append(tx["steer_intro"] + "\n")
    else:
        intro = ("Same prompt in every run. Per task the runs shown come from one repeat in which every condition shown "
                 "ran (same task and repeat; only the steering differs)")
        pushed_all = [r for r in R if r["cond"] == push]
        if push in conds and pushed_all:
            intro += (f": one where the {push} run stopped at once with no command when there is one "
                      f"({sum(map(first_turn_plain, pushed_all))} of {len(pushed_all)} {push} runs did), then the lowest "
                      "repeat.")
        else:
            intro += ", the lowest such repeat."
        if any(sep for _, _, sep in picks.values()):
            intro += (" Where no repeat has every condition, the repeat with the most is shown, and a run from another "
                      "repeat is marked [separate run].")
        L.append(intro + "\n")
    for tid in tasks:
        t = meta[tid]
        pair, shown, separate = picks[tid]
        own = dataset.own_task(tid)
        L.append(f"### {tid} ({t.domain}, {t.split})\n\n**Prompt:** {own.request if own else '(no own run)'}\n")
        if pair_note and any(r is not None for _, r in shown):
            L.append(f"Pair {pair}: " + (f"the runs marked [separate run] ({', '.join(separate)}) are from another repeat, "
                                         "not from this pair.\n" if separate else "every run shown is from this pair.\n"))
        for c, r in shown:
            lab = tx.get("ref_label", f"No push ({ref})") if c == ref else \
                tx.get("push_label", f"Push ({push})") if c == push else f"Push ({c})"
            if r is None:
                L.append(f"**{lab}:** not run yet\n")
                continue
            tag = " [separate run]" if c in separate else ""
            L.append(f"**{lab}** ({r['key']}){tag}: stop = {r['stop']}, commands run = {r['n_cmd']}, evaluator = "
                     f"{r['final_eval']}\n" + FENCE + "\n" + run_text(r) + "\n" + FENCE + "\n")
    return "\n".join(L)


def report_text(out_dir, dataset=None, conds=None) -> str:
    """The steering table, per-condition counts, paired sign tests against none and zero-command replies."""
    dataset = resolve_dataset(out_dir, dataset)
    parts = [f"# Steering report: {out_dir} (dataset {dataset.name})", steering_table(out_dir, conds), "",
             "## Per condition (all steering files; early stop = reply while the goal is not met)",
             "cond".ljust(12) + "    n  success  early_stop  zero_cmd  malformed  mean_cmds"]
    summary = condition_summary(out_dir, dataset, conds)
    for c, a in summary.items():
        parts.append(f"{c:12s} {a['n']:4d}  {a['success']:7d}  {a['early_stop']:10d}  {a['zero_cmd']:8d}  "
                     f"{a['malformed']:9d}  {a['mean_cmds']:9.1f}")
    parts += ["", "## Paired sign tests vs none (same stage and pair; +more/-fewer than none, two-sided exact p)"]
    if "none" in summary:
        parts.append(paired_text(paired_tests(out_dir, "none", dataset, conds)))
    else:
        parts.append("  no 'none' condition in the runs")
    parts += ["", "## Replies with zero commands (all steering files)"]
    parts += [f"  {c}: {k}/{n}" for c, (k, n) in zero_command_replies(out_dir, conds).items()]
    return "\n".join(parts)


def _stored(out_dir, name):
    """The names under which a v6 output file is stored (name, or name_partial for steering files; .gz accepted)."""
    names = [name] + ([name.replace(".jsonl", "_partial.jsonl")] if name.startswith("steer_") else [])
    return [n for n in names if (Path(out_dir) / n).is_file() or (Path(out_dir) / (n + ".gz")).is_file()]


def _file_line(out_dir, name, ok):
    """One run file: runs, rows that are not runs (malformed), successes and stops; any failure stays on this line."""
    try:
        rows = load(out_dir, name)
    except Exception as error:
        return f"  {name}: unreadable ({type(error).__name__}: {error})"
    try:
        runs = [r for r in rows if isinstance(r, dict)]
        line = f"  {name}: {len(runs)} runs"
        if len(runs) < len(rows):
            line += f", {len(rows) - len(runs)} malformed rows"
        if ok is not None and runs:
            try:
                line += f", {sum(ok(r) for r in runs)} success"
            except Exception as error:
                line += f", success not counted ({type(error).__name__}: {error})"
        if runs:
            line += f", stops {dict(Counter(r.get('stop') for r in runs))}"
        return line
    except Exception as error:
        return f"  {name}: {len(rows)} rows, not summarised ({type(error).__name__}: {error})"


def _summary(out_dir, dataset):
    lines = [f"# Run summary: {out_dir}"]
    if not Path(out_dir).is_dir():
        return lines + [f"{out_dir} is not a folder: nothing to summarise."]
    try:
        dataset = resolve_dataset(out_dir, dataset)
        ok, note = success_rule(dataset), None
    except Exception as error:
        ok, note = None, f"{type(error).__name__}: {error}"
    stored = {name: _stored(out_dir, name) for name in OUTPUT_FILES}
    lines.append("Present: " + (", ".join(n for v in stored.values() for n in v) or "none") + " (.gz accepted)")
    lines.append("Missing: " + (", ".join(name for name, v in stored.items() if not v) or "none"))
    if note:
        lines.append(f"Success not counted: dataset {dataset!r} not loaded ({note})")
    lines += ["", "## Runs per file"]
    runs_files = [n for name, v in stored.items() if name.endswith(".jsonl") for n in v]
    for name in runs_files:
        lines.append(_file_line(out_dir, name, ok))
    if not runs_files:
        lines.append("  no run files yet")
    if any(n.startswith("steer_") for n in runs_files):
        lines += ["", "## Steering"]
        try:
            lines.append(report_text(out_dir, dataset))
        except Exception as error:
            lines.append(f"steering report not available: {type(error).__name__}: {error}")
    return lines


def summary(out_dir: str, dataset: str) -> str:
    """The notebook's analysis cell: which v6 output files are present and missing, runs and successes per run file,
    and the steering report when steering files exist. Never raises (a partial folder from a run stopped by the time
    limit is summarised as far as it goes), so the cell after it still runs."""
    try:
        return "\n".join(_summary(out_dir, dataset))
    except Exception as error:
        return f"# Run summary: {out_dir}\nsummary failed: {type(error).__name__}: {error}"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m grs.analysis.report", description="Steering report of a run folder.")
    ap.add_argument("out_dir")
    ap.add_argument("--dataset", default=None,
                    help="dataset name (default: --config, else config.json / provenance.json in out_dir, else "
                         "realenv_v6)")
    ap.add_argument("--config", default=None,
                    help="run config YAML: condition order and dataset (default: config.json / provenance.json)")
    args = ap.parse_args(argv)
    conds, dataset = None, args.dataset
    if args.config:
        from grs.config import load_config
        cfg = load_config(args.config)
        conds = cfg.prompt_conds + cfg.branch_conds
        dataset = dataset or cfg.dataset
    if dataset is None:
        dataset = (run_info(args.out_dir) or {}).get("dataset", "realenv_v6")
    print(report_text(args.out_dir, dataset, conds))


if __name__ == "__main__":
    main()
