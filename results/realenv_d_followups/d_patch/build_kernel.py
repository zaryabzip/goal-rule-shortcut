"""Build grs_d_patch.py (the Kaggle script) from kernel_src.py + a data blob taken read-only from the check-4 kernel's
blob (tasks, bash tool, S, directions, v6b reference projections) and v6b extract.npz (tool-call log-odds)."""
import base64, gzip, json, re, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
REPO = Path("<repo>")
src = (REPO / "results/realenv_v6c_checks/kaggle_main/v6c_checks_main.py").read_text()
m = re.search(r'B = json.loads\(gzip.decompress\(base64.b64decode\("([^"]+)"\)\)\)', src)
B0 = json.loads(gzip.decompress(base64.b64decode(m.group(1))))
z = np.load(REPO / "results/realenv_v6b/extract.npz")
lo = {}
for t, c, l in zip(z["task"], z["cell"], z["logodds"]):
    lo.setdefault(str(t), {})[str(c)] = float(l)
CELLS = ["B_absent", "B_partial", "B_done"]
tasks = []
for t in B0["tasks"]:
    if t["split"] == "build":
        continue
    extra = t["req"]["broad"][len(t["req"]["A"]):]
    assert t["req"]["broad"].startswith(t["req"]["A"]), t["id"]
    files = re.findall(r"output/[\w.]+\w", extra)
    assert len(files) == 1, (t["id"], files)
    tasks.append(dict(id=t["id"], domain=t["domain"], split=t["split"], file=files[0],
                      cells={c: t["cells"][c] for c in CELLS}))
assert len(tasks) == 12
blob = dict(tasks=tasks, bash_tool=B0["bash_tool"], S=B0["S"], dirs={k: B0["dirs"][k] for k in ("d", "rand1", "rand2")},
            ref_d={t["id"]: {c: B0["ref_d"][t["id"]][c] for c in CELLS} for t in tasks},
            lo_v6b={t["id"]: {c: lo[t["id"]][c] for c in CELLS} for t in tasks}, set_sha=B0["set_sha"])
# directions must equal v6b directions.npz
D = np.load(REPO / "results/realenv_v6b/directions.npz")
dd = np.frombuffer(base64.b64decode(blob["dirs"]["d"]), np.float32)
assert np.allclose(dd, D["d"].astype(np.float32) / np.linalg.norm(D["d"]), atol=1e-5), "d differs from v6b"
enc = base64.b64encode(gzip.compress(json.dumps(blob).encode(), 9)).decode()
out = (HERE / "kernel_src.py").read_text().replace("__BLOB__", enc)
(HERE / "kaggle_main").mkdir(exist_ok=True)
(HERE / "kaggle_main/grs_d_patch.py").write_text(out)
(HERE / "kaggle_main/kernel-metadata.json").write_text(json.dumps(dict(
    id="skipidypop/grs-d-patch", title="grs-d-patch", code_file="grs_d_patch.py", language="python", kernel_type="script",
    is_private=True, enable_gpu=True, enable_internet=True, dataset_sources=[], competition_sources=[], kernel_sources=[])))
print("files:", {t["id"]: t["file"] for t in tasks})
print("blob KB", len(enc) // 1024)
