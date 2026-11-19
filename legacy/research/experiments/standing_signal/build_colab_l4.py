"""Build the Colab L4 notebook for goal4ab + goal4fsA + goal4fsB -> experiments/standing_signal/colab/goal4_l4.ipynb.
Embeds the inputs and colab_l4_runner.py."""
import base64
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; D = HERE.parents[1] / "runs/standing_signal"
m8 = json.loads((D / "goal4m8_beh.json").read_text()); m8x = json.loads((D / "goal4m8_beh_msgs.json").read_text())
byd = {d: [b for b in m8 if b["dom"] == d] for d in "CMFSE"}
ab = [byd[d][j] for j in (0, 4, 1, 5, 2, 6, 3, 7) for d in "CMFSE"]                       # as pack_goal4ab.py
beh = json.loads((D / "goal4_beh.json").read_text()); bx = json.loads((D / "goal4_beh_msgs.json").read_text())
fs = [[x for x in beh if x["dom"] == d][4 + j] for j in range(4) for d in "CMFSE"]          # as pack_goal4fs.py
Z = np.load(D / "goal4x_dirs.npz"); runner = (HERE / "colab_l4_runner.py").read_text()
data = dict(ab_beh=ab, ab_msgs=[m for m in m8x if m["tid"] in {b["tid"] for b in ab}], fs_beh=fs, fs_msgs=[m for m in bx if m["tid"] in {b["tid"] for b in fs}],
            pairs=json.loads((D / "goal4nc_prep.json").read_text())["pairs"], dirs={k: Z[k].tolist() for k in ("goalmet_L24", "colmatch_L24")},
            runner_hash=hashlib.sha256(runner.encode()).hexdigest())
b64 = base64.b64encode(gzip.compress(json.dumps(data).encode())).decode()


def code(src):
    return dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=src.splitlines(keepends=True))


def md(src):
    return dict(cell_type="markdown", metadata={}, source=src.splitlines(keepends=True))


cells = [
    md("# Goal-status runs (goal4ab, goal4fsA, goal4fsB), any GPU with 24 GB or more\n"
       "Runtime: **L4** (or A100). Run all cells. The batch scales to the GPU: it targets 92% of total memory and calibrates\n"
       "its memory estimate from the real peak of every microbatch (out-of-memory: shrink, split, retry). Progress every round.\n"
       "Progress is saved to Google Drive after every round. If Colab disconnects, reconnect and run all cells again: it resumes.\n"
       "At the end the last cell downloads `goal4_l4_out.zip` (it is also in Drive, folder `goal4_l4_out`).\n"),
    code("import os; os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'   # before torch touches the GPU\n"
         "!nvidia-smi --query-gpu=name,memory.total --format=csv\n"
         "import torch; name = torch.cuda.get_device_name(0); mem = torch.cuda.get_device_properties(0).total_memory / 2**30\n"
         "print(name, round(mem, 1), 'GiB'); assert mem > 22, 'This notebook needs a GPU with at least 24 GB (L4, A100)'\n"),
    code("from google.colab import drive; drive.mount('/content/drive')\n"
         "os.environ['OUT_DIR'] = '/content/drive/MyDrive/goal4_l4_out/'; os.makedirs(os.environ['OUT_DIR'], exist_ok=True)\n"
         "os.environ['RUN_HOURS'] = '8'          # stops cleanly after this; rerun to continue\n"
         "os.environ['GPU_FRAC'] = '0.92'        # share of total GPU memory to use\n"
         "print('saving to', os.environ['OUT_DIR'])\n"),
    code("!pip -q install transformers==4.57.1 accelerate==1.10.1\n"
         "import transformers; print(transformers.__version__)\n"),
    code("DATA = '" + b64 + "'\n"
         "open('/content/l4_data.b64', 'w').write(DATA); del DATA; print('data written')\n"),
    code(runner),
    code("import shutil\nshutil.make_archive('/content/goal4_l4_out', 'zip', os.environ['OUT_DIR'])\n"
         "from google.colab import files\nfiles.download('/content/goal4_l4_out.zip')\n"),
]
nb = dict(cells=cells, metadata=dict(accelerator="GPU", colab=dict(gpuType="L4"), kernelspec=dict(name="python3", display_name="Python 3"),
                                     language_info=dict(name="python")), nbformat=4, nbformat_minor=5)
out = HERE / "colab"; out.mkdir(exist_ok=True)
(out / "goal4_l4.ipynb").write_text(json.dumps(nb))
print("notebook", (out / "goal4_l4.ipynb").stat().st_size // 1024, "KB; ab", len(ab), "fs", len(fs), "pairs", len(data["pairs"]))
