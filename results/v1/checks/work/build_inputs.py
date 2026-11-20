# Build the trimmed input blob for the v6c checks kernel (run locally with runs/mlx_venv/bin/python).
# Output: work/inputs.b64 (gzip + base64 JSON) embedded into the kernel script by make_kernel.py.
import base64, gzip, hashlib, json, os
import numpy as np

ROOT = "<research repo>/"
HERE = ROOT + "runs/realenv_v6c_checks/work/"
data = json.loads(gzip.decompress(base64.b64decode(open(HERE + "v6_data.b64").read())))
SET = data["set"]

def b64ids(ids):
    return base64.b64encode(np.asarray(ids, np.int32).tobytes()).decode()

def b64vec(v):
    return base64.b64encode(np.asarray(v, np.float32).tobytes()).decode()

def ids_of(r):
    return np.frombuffer(base64.b64decode(r["ids_b64"]), np.int32).tolist()

tasks = [dict(id=t["id"], domain=t["domain"], family=t["family"], split=t["split"], req=t["req"],
              cells={c: dict(messages=cell["messages"]) for c, cell in t["cells"].items()}) for t in SET]

Dz = np.load(ROOT + "runs/realenv_v6b/directions.npz")
dirs = dict(d=Dz["d"], d_W=Dz["d_W"], d_R=Dz["d_R"], colmatch=Dz["colmatch"], rand1=Dz["rand"][1], rand2=Dz["rand"][2])
S = float(Dz["S"])
rep = json.load(open(ROOT + "runs/realenv_v6b/directions_report.json"))
ref_d = {t["id"]: rep["readouts"]["decision"]["d"][t["id"]]["cells"] for t in SET}   # v6b bf16 projections on d

# check-1 contexts b/c: states (cut at n_ids) from v6b untouched runs (thinking off)
U = {r["key"]: r for r in (json.loads(l) for l in open(ROOT + "runs/realenv_v6b/untouched_off.jsonl") if l.strip())}
states = []
for s in json.load(open(ROOT + "runs/realenv_v6b/states_off.json")):
    ids = ids_of(U[s["source"]])[:s["n_ids"]]
    states.append(dict(name=f"{s['task']}|{s['kind']}", task=s["task"], kind="work_remaining" if s["kind"] == "R_not_done" else "done",
                       source=s["source"], turn=s["turn"], ids=b64ids(ids)))
for src, turn in (("untouched|off|c755|r1", 3),):          # done_extra (DESIGN.md v2; p898 dropped: not really done)
    r = U[src]; ev = next(e for e in r["evals"] if e["turn"] == turn)
    assert ev["s2"] == "done" and ev["s1"] in ("A", "uncertain"), (src, ev["s1"], ev["s2"])
    states.append(dict(name=f"{r['task']}|done_extra", task=r["task"], kind="done_extra", source=src, turn=turn,
                       ids=b64ids(ids_of(r)[:ev["n_ids"]])))

# check-1 secondary: v6c first turns (d+4 and none)
v6c = []
for l in open(ROOT + "runs/realenv_v6c/steer_prompt_off_partial.jsonl"):
    if not l.strip():
        continue
    r = json.loads(l)
    if r["cond"] not in ("d+4", "none"):
        continue
    ids = ids_of(r); t1 = r["turns"][0]
    if t1["calls"]:                                    # first turn called a tool: cut after its first tool output
        cut = r["evals"][0]["n_ids"]; kind = "tool_turn"
    else:                                              # plain reply (or capped turn): cut after the first turn
        im_end = 151645
        p = r["n_prompt"]; rest = ids[p:]
        cut = p + (rest.index(im_end) + 1 if im_end in rest else len(rest)); kind = "reply" if t1["ended"] else "capped"
    v6c.append(dict(key=r["key"], cond=r["cond"], task=r["task"], kind=kind, ids=b64ids(ids[:cut])))

blob = dict(tasks=tasks, bash_tool=data["bash_tool"], S=S, dirs={k: b64vec(v) for k, v in dirs.items()}, ref_d=ref_d,
            states=states, v6c=v6c, set_sha=data["set_sha"])
raw = json.dumps(blob).encode()
txt = base64.b64encode(gzip.compress(raw, 9)).decode()
open(HERE + "inputs.b64", "w").write(txt)
print("states", [s["name"] for s in states])
print("v6c", len(v6c), {k: sum(x["kind"] == k for x in v6c) for k in ("reply", "tool_turn", "capped")},
      {c: sum(x["cond"] == c for x in v6c) for c in ("d+4", "none")})
print("blob chars", len(txt), "sha", hashlib.sha256(txt.encode()).hexdigest()[:12])
