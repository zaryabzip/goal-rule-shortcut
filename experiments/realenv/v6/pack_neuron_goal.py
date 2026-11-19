"""Pack the neuron-level goal test kernel: embed the v6 stories (all 11 cells per task, for rebuilding the directions), the 4
goal_v5 stories, the bash tool and the frozen direction rules into neuron_goal_src.py.
  python3 pack_neuron_goal.py     -> runs/realenv/kaggle/neuron_goal/{neuron_goal.py, kernel-metadata.json}
Push only after the Codex review:  runs/kaggle_venv/bin/kaggle kernels push -p runs/realenv/kaggle/neuron_goal --accelerator NvidiaTeslaT4
"""
import base64, gzip, hashlib, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
import env  # noqa: E402
S = json.loads((REPO / "runs/realenv/v6/set.json").read_text())
V5 = json.loads((REPO / "runs/realenv/goal_v5.json").read_text())
data = dict(set=[dict(id=t["id"], domain=t["domain"], family=t["family"], split=t["split"],
                      cells={c: dict(messages=v["messages"]) for c, v in t["cells"].items()}) for t in S],
            v5=dict(cells={c: dict(messages=v["messages"]) for c, v in V5["cells"].items()}),
            bash_tool=env.BASH_TOOL, analysis_src=(HERE / "v6_analysis.py").read_text())
assert len(data["set"]) == 24 and all(len(t["cells"]) == 11 for t in data["set"]) and sorted(data["v5"]["cells"]) == ["AA", "AB", "BA", "BB"]
src = (HERE / "neuron_goal_src.py").read_text(); h = hashlib.sha256(src.encode()).hexdigest()
blob = base64.b64encode(gzip.compress(json.dumps(data, sort_keys=True).encode(), 9, mtime=0)).decode()
assert src.count("__DATA__") == 1 and src.count("__SRC__") == 1
DST = REPO / "runs/realenv/kaggle/neuron_goal"; DST.mkdir(parents=True, exist_ok=True)
(DST / "neuron_goal.py").write_text(src.replace("__DATA__", blob).replace("__SRC__", h))
(DST / "kernel-metadata.json").write_text(json.dumps(dict(id="skipidypop/neuron-goal-v6", title="neuron-goal-v6", code_file="neuron_goal.py",
    language="python", kernel_type="script", is_private=True, enable_gpu=True, enable_internet=True, dataset_sources=[],
    competition_sources=[], kernel_sources=[])))
print("packed", (DST / "neuron_goal.py").stat().st_size // 1024, "KB | src", h[:12])
