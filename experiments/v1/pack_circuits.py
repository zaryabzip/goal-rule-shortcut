"""Pack the three-test kernel (circuits_src.py) with its inputs. Pure Python (no numpy needed locally).
  python3 pack_circuits.py     -> runs/realenv/kaggle/circuits/{circuits.py, kernel-metadata.json}
Inputs: the v6 stories (R cells), the bash tool, the column-match direction at layer index 23 (goal4rl_dirs.npz), and the frozen v6 direction rules.
Push only after both review passes:
  runs/kaggle_venv/bin/kaggle kernels push -p runs/realenv/kaggle/circuits --accelerator NvidiaTeslaT4
"""
import ast, base64, gzip, hashlib, json, struct, sys, zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent; REPO = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
import env  # noqa: E402

SS = REPO / "runs/standing_signal"


def npy(zpath, member):
    """(shape, flat values) of one .npy member of an .npz: '<f4' or '<U..' only."""
    with zipfile.ZipFile(zpath) as z, z.open(member) as fh:
        raw = fh.read()
    assert raw[:6] == b"\x93NUMPY"
    major = raw[6]; hl = int.from_bytes(raw[8:10], "little") if major == 1 else int.from_bytes(raw[8:12], "little")
    start = (10 if major == 1 else 12) + hl
    hd = ast.literal_eval(raw[(10 if major == 1 else 12):start].decode())
    assert not hd["fortran_order"]
    n = 1
    for d in hd["shape"]:
        n *= d
    if hd["descr"] == "<f4":
        return hd["shape"], list(struct.unpack(f"<{n}f", raw[start:start + 4 * n]))
    if hd["descr"].startswith("<U"):
        w = int(hd["descr"][2:]); b = raw[start:start + 4 * w * n]
        return hd["shape"], [b[i * 4 * w:(i + 1) * 4 * w].decode("utf-32-le").rstrip("\x00") for i in range(n)]
    raise ValueError(hd["descr"])


# ---- v6 stories: the six R cells per task
S = json.loads((REPO / "runs/realenv/v6/set.json").read_text())
CELLS = ("AA", "B_absent", "N_done", "B_done", "N_partial", "B_partial")
v6 = [dict(id=t["id"], domain=t["domain"], family=t["family"], split=t["split"],
           cells={c: dict(messages=t["cells"][c]["messages"]) for c in CELLS}) for t in S]
assert len(v6) == 24 and sum(t["split"] == "build" for t in v6) == 12

# ---- column-match direction (layer index 23, the v6 read point)
shp, col = npy(SS / "goal4rl_dirs.npz", "colmatch_L24.npy"); assert shp == (4096,)

data = dict(set=v6, bash_tool=env.BASH_TOOL, colmatch_L24=col,
            analysis_src=(HERE / "v6_analysis.py").read_text())
src = (HERE / "circuits_src.py").read_text(); h = hashlib.sha256(src.encode()).hexdigest()
blob = base64.b64encode(gzip.compress(json.dumps(data, sort_keys=True).encode(), 9, mtime=0)).decode()
assert src.count("__DATA__") == 1 and src.count("__SRC__") == 1
DST = REPO / "runs/realenv/kaggle/circuits"; DST.mkdir(parents=True, exist_ok=True)
(DST / "circuits.py").write_text(src.replace("__DATA__", blob).replace("__SRC__", h))
(DST / "kernel-metadata.json").write_text(json.dumps(dict(id="skipidypop/goal-circuits-v6", title="goal-circuits-v6", code_file="circuits.py",
    language="python", kernel_type="script", is_private=True, enable_gpu=True, enable_internet=True, dataset_sources=[],
    competition_sources=[], kernel_sources=[])))
print("packed", (DST / "circuits.py").stat().st_size // 1024, "KB | src", h[:12])
