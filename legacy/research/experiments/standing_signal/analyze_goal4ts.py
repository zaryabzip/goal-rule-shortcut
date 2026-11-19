"""Target swap for goal status (goal4ts), frozen before the results. CPU only.
  HF_HUB_OFFLINE=1 ../../runs/mlx_venv/bin/python analyze_goal4ts.py runs/standing_signal/goal4ts_out
Each pair: identical transcript and check output; only the requested target differs (just met / just missed).
TS1 (goal status, defensible): the goal-met direction (layer 24, open assistant turn) is higher when the same result
    meets the target than when it misses it: per pair difference met - missed > 0, one-sided exact sign test over the 81
    pairs p <= 0.05 AND positive in >= 3 of 4 domains AND positive at non-final checks alone (sign test p <= 0.05).
Reported: the check output's last token, layers 18 / 30, the column-match direction (does a generic "matches" reader
also follow the target?), the model's own next move (log P(<tool_call>) met - missed: does it stop when met?), and
whether the direction's met - missed gap goes with the next-move gap across pairs.
"""
import hashlib
import json
import sys
from math import comb
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; D = Path(sys.argv[1])
R = json.load(open(D / "goal4ts.json"))
if R.get("src_hash") != hashlib.sha256((HERE / "goal4ts_src.py").read_bytes()).hexdigest():
    print("INVALID (source hash)"); sys.exit(0)
it = R["items"]; pairs = [(it[i], it[i + 1]) for i in range(0, len(it), 2)]
assert all(a["status"] == "met" and b["status"] == "missed" and a["tid"] == b["tid"] and a["step"] == b["step"] for a, b in pairs)
rng = np.random.default_rng(0)


def st(x):
    n10 = int(np.sum(x > 0)); n01 = int(np.sum(x < 0)); n = n10 + n01
    return n10, n01, (sum(comb(n, k) for k in range(n10, n + 1)) / 2 ** n if n else 1.0)


def boot(x, n=4000):
    x = np.asarray(x, float); b = [np.mean(rng.choice(x, len(x))) for _ in range(n)]
    return f"{np.mean(x):+.2f} [{np.percentile(b, 2.5):+.2f}, {np.percentile(b, 97.5):+.2f}]"


dom = np.array([a["dom"] for a, _ in pairs]); nonfinal = np.array([not a["last_check"] for a, _ in pairs])
for f in [f"{w}_{n}_L{L}" for n in ("goalmet", "colmatch") for L in (18, 24, 30) for w in ("last", "end")]:
    d = np.array([a[f] - b[f] for a, b in pairs]); s = st(d)
    print(f"  {f:22s} met - missed {boot(d)}  ({s[0]}-{s[1]}, p {s[2]:.4f})  by domain " +
          " ".join(f"{h}{d[dom == h].mean():+.2f}" for h in "MFSE") + f"  non-final {d[nonfinal].mean():+.2f}")
tc = np.array([a["tool_call"] - b["tool_call"] for a, b in pairs]); s = st(-tc)
print(f"  model's next move: log P(<tool_call>) met - missed {boot(tc)} (lower when met in {s[0]} vs {s[1]} pairs, p {s[2]:.4f})")
d = np.array([a["last_goalmet_L24"] - b["last_goalmet_L24"] for a, b in pairs])
print(f"  direction gap vs next-move gap across pairs: r {np.corrcoef(d, tc)[0, 1]:+.3f}")
print("  example top next tokens (met | missed):", pairs[0][0]["top"], "|", pairs[0][1]["top"])
s, sn = st(d), st(d[nonfinal]); pos = sum(d[dom == h].mean() > 0 for h in "MFSE")
print(f"TS1 VERDICT (the goal-met direction follows the target with the output fixed): "
      f"{'PASS' if s[2] <= 0.05 and pos >= 3 and sn[2] <= 0.05 else 'NOT SHOWN'} ({s[0]}-{s[1]}, p {s[2]:.4f}; domains positive {pos}/4; "
      f"non-final checks {sn[0]}-{sn[1]}, p {sn[2]:.4f})")
