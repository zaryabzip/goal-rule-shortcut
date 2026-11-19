"""Build the Colab notebook for the specificity probe -> experiments/standing_signal/colab/goal4sp.ipynb (any GPU >= 24 GB)."""
import base64
import gzip
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent; D = HERE.parents[1] / "runs/standing_signal"
Z = np.load(D / "goal4x_dirs.npz")
data = dict(items=json.loads((D / "goal4sp_items.json").read_text()), dirs={k: Z[k].tolist() for k in ("goalmet_L24", "colmatch_L24")})
b64 = base64.b64encode(gzip.compress(json.dumps(data).encode())).decode(); runner = (HERE / "colab_spec_runner.py").read_text()


def code(src):
    return dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=src.splitlines(keepends=True))


def md(src):
    return dict(cell_type="markdown", metadata={}, source=src.splitlines(keepends=True))


cells = [
    md("# Specificity probe for the goal-met direction (goal4sp)\n"
       "Any GPU with at least 24 GB (L4, A100). Run all cells. The batch scales to the GPU (targets 92% of total memory,\n"
       "calibrates from each microbatch, recovers from out-of-memory). Part A (yes/no logits) takes minutes; part B\n"
       "(thinking on) takes about 20-40 min on an L4, less on an A100. The last cell downloads `goal4sp_out.zip`.\n"),
    code("import os; os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'\n"
         "!nvidia-smi --query-gpu=name,memory.total --format=csv\n"
         "import torch; name = torch.cuda.get_device_name(0); mem = torch.cuda.get_device_properties(0).total_memory / 2**30\n"
         "print(name, round(mem, 1), 'GiB'); assert mem > 22, 'This notebook needs a GPU with at least 24 GB'\n"
         "os.environ['OUT_DIR'] = '/content/goal4sp_out'; os.environ['GPU_FRAC'] = '0.92'\n"),
    code("!pip -q install transformers==4.57.1 accelerate==1.10.1\n"
         "import transformers; print(transformers.__version__)\n"),
    code("DATA = '" + b64 + "'\n"
         "open('/content/sp_data.b64', 'w').write(DATA); del DATA; print('data written')\n"),
    code(runner),
    code("import shutil\nshutil.make_archive('/content/goal4sp_out', 'zip', '/content/goal4sp_out')\n"
         "from google.colab import files\nfiles.download('/content/goal4sp_out.zip')\n"),
]
nb = dict(cells=cells, metadata=dict(accelerator="GPU", colab=dict(gpuType="L4"), kernelspec=dict(name="python3", display_name="Python 3"),
                                     language_info=dict(name="python")), nbformat=4, nbformat_minor=5)
out = HERE / "colab"; out.mkdir(exist_ok=True)
(out / "goal4sp.ipynb").write_text(json.dumps(nb))
print("notebook", (out / "goal4sp.ipynb").stat().st_size // 1024, "KB;", len(data["items"]), "items")
