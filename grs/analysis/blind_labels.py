"""Blind-label export: every steering run of a folder, shuffled with a seed, without condition names, for labelling by
readers who must not know the condition; a separate key file maps each blind id back to the run.

Label file blind_<seed>.jsonl: one run per line, {"id", "task", "turns": [{"text", "calls": [{"cmd", "out"}]}]} (only
these fields: the run key, pair, vector and dose would reveal the condition).
Key file blind_<seed>_key.json: {id: {"stage", "key", "cond"}}.
"""

import json
import random
from pathlib import Path

from grs.analysis.readouts import steer_stages


def export_blind(out_dir, seed, dest=None) -> tuple:
    """Write the label and key files into dest (default out_dir/blind); return (label path, key path)."""
    runs = [(stage, r) for stage, rs in steer_stages(out_dir).items() for r in rs]
    random.Random(seed).shuffle(runs)
    dest = Path(out_dir) / "blind" if dest is None else Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    width = len(str(len(runs)))
    items, key = [], {}
    for n, (stage, r) in enumerate(runs):
        bid = f"b{n:0{width}d}"
        turns = [{"text": t["text"], "calls": [{"cmd": c["cmd"], "out": c["out"]} for c in t["calls"]]} for t in r["turns"]]
        items.append({"id": bid, "task": r["task"], "turns": turns})
        key[bid] = {"stage": stage, "key": r["key"], "cond": r["cond"]}
    path, key_path = dest / f"blind_{seed}.jsonl", dest / f"blind_{seed}_key.json"
    path.write_text("".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items), encoding="utf-8")
    key_path.write_text(json.dumps(key, indent=1), encoding="utf-8")
    return path, key_path
