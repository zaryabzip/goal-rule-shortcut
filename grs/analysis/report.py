"""Reports on a run folder: the steering report (table, per-condition counts, paired sign tests, zero-command replies),
the run summary for the notebook (summary: never raises, also on a folder a time limit left partial) and example
transcripts for a write-up (port of runs/realenv_v6c/analysis/make_transcripts_md.py, section 3: steered runs).

Command line: python -m grs.analysis.report <out_dir> [--dataset NAME] [--config RUN.yaml]
  --dataset  default: the dataset named by --config, else by config.json in out_dir, else realenv_v6
  --config   a run config YAML giving the condition order (and dataset) for a folder without config.json (v6b, v6c)
"""

import argparse
from collections import Counter
from pathlib import Path

from grs.analysis.readouts import (answer_text, config_json, cond_order, load, resolve_dataset, row_id, steer_stages,
                                   strip_end, success_rule)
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


def transcripts_md(out_dir, dataset, tasks, conds=None) -> str:
    """Markdown: per task, the own-run prompt, then for each steering stage one pair of runs (the pair with the most
    conditions; ties: the first by name), one run per condition."""
    stages = steer_stages(out_dir)
    conds = cond_order(out_dir, stages, conds)
    dataset = resolve_dataset(out_dir, dataset)
    meta = {t.id: t for t in dataset.tasks()}
    L = [f"# Example transcripts: {Path(out_dir).name}\n",
         "Per task: the prompt of the model's own run, then per steering stage one pair of runs (same task and repeat or "
         "state; only the steering differs), one run per condition. Commands are cut at 300 characters, tool outputs at "
         "200, replies at 1500.\n"]
    for tid in tasks:
        if tid not in meta:
            raise ValueError(f"{dataset.name}: no task {tid}")
        t = meta[tid]
        L.append(f"## {tid} ({t.domain}, {t.split})\n")
        own = dataset.own_task(tid)
        if own is not None:
            L.append(f"**Prompt:** {own.request}\n")
        shown = False
        for stage, runs in stages.items():
            groups = {}
            for r in runs:
                if r["task"] == tid:
                    groups.setdefault(r.get("pair", row_id(r)), {})[r["cond"]] = r
            if not groups:
                continue
            shown = True
            pair = max(sorted(groups), key=lambda p: len(groups[p]))
            L.append(f"### {stage}, pair {pair}\n")
            for c in conds:
                r = groups[pair].get(c)
                if r is None:
                    L.append(f"**{c}:** not run\n")
                    continue
                L.append(f"**{c}** ({r['key']}): stop = {r['stop']}, commands run = {r['n_cmd']}, evaluator = "
                         f"{r['final_eval']}\n" + FENCE + "\n" + run_text(r) + "\n" + FENCE + "\n")
        if not shown:
            L.append("No steering runs for this task.\n")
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
        try:
            rows = load(out_dir, name)
        except Exception as error:
            lines.append(f"  {name}: unreadable ({type(error).__name__}: {error})")
            continue
        line = f"  {name}: {len(rows)} runs"
        if ok is not None and rows:
            try:
                line += f", {sum(ok(r) for r in rows)} success"
            except Exception as error:
                line += f", success not counted ({type(error).__name__}: {error})"
        if rows:
            line += f", stops {dict(Counter(r.get('stop') for r in rows))}"
        lines.append(line)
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
                    help="dataset name (default: --config, else config.json in out_dir, else realenv_v6)")
    ap.add_argument("--config", default=None,
                    help="run config YAML: condition order and dataset for a folder without config.json")
    args = ap.parse_args(argv)
    conds, dataset = None, args.dataset
    if args.config:
        from grs.config import load_config
        cfg = load_config(args.config)
        conds = cfg.prompt_conds + cfg.branch_conds
        dataset = dataset or cfg.dataset
    if dataset is None:
        dataset = (config_json(args.out_dir) or {}).get("dataset", "realenv_v6")
    print(report_text(args.out_dir, dataset, conds))


if __name__ == "__main__":
    main()
