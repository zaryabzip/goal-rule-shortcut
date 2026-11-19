"""Build the Colab A100 notebook for goal v4 with thinking on -> experiments/standing_signal/colab/goal4_colab_a100.ipynb.
Embeds the inputs (transcripts, behaviour items with messages, neuron sets) and colab_goal4_runner.py."""
import base64
import gzip
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
D = HERE.parents[1] / "runs/standing_signal"
neur = json.loads((D / "goal4n_neurons.json").read_text())
data = dict(transcripts=json.loads((D / "sae4_inputs.json").read_text()), beh=json.loads((D / "goal4_beh.json").read_text()),
            beh_msgs=json.loads((D / "goal4_beh_msgs.json").read_text()),
            neurons={h: {k: v for k, v in sets.items() if k in ("sel256", "rand256")} for h, sets in neur.items()})
b64 = base64.b64encode(gzip.compress(json.dumps(data).encode())).decode()
runner = (HERE / "colab_goal4_runner.py").read_text()


def code(src):
    return dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=src.splitlines(keepends=True))


def md(src):
    return dict(cell_type="markdown", metadata={}, source=src.splitlines(keepends=True))


cells = [
    md("# Goal v4 on an A100 80 GB, thinking on\n"
       "Runtime: **A100 GPU** (High-RAM). Run all cells. Expected time about 1.5-3 h (prints progress every round).\n"
       "The last cell downloads `goal4_colab_out.zip`; put it in `runs/standing_signal/` in the repo.\n"),
    code("import os; os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'   # before torch touches the GPU\n"
         "!nvidia-smi --query-gpu=name,memory.total --format=csv\n"
         "import torch; name = torch.cuda.get_device_name(0); print(name)\n"
         "assert 'A100' in name, 'This notebook needs an A100 runtime'\n"),
    code("!pip -q install transformers==4.57.1 accelerate==1.10.1\n"
         "import transformers; print(transformers.__version__)\n"),
    code("DATA = '" + b64 + "'\n"
         "open('/content/goal4_colab_data.b64', 'w').write(DATA); del DATA; print('data written')\n"),
    code(runner),
    code("import shutil\nshutil.make_archive('/content/goal4_colab_out', 'zip', '/content/goal4_colab_out')\n"
         "from google.colab import files\nfiles.download('/content/goal4_colab_out.zip')\n"),
]
nb = dict(cells=cells, metadata=dict(accelerator="GPU", colab=dict(gpuType="A100", machine_shape="hm"),
                                     kernelspec=dict(name="python3", display_name="Python 3"), language_info=dict(name="python")),
          nbformat=4, nbformat_minor=5)
out = HERE / "colab"; out.mkdir(exist_ok=True)
(out / "goal4_colab_a100.ipynb").write_text(json.dumps(nb))
print("notebook", (out / "goal4_colab_a100.ipynb").stat().st_size // 1024, "KB; data", len(b64) // 1024, "KB")
