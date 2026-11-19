"""Builds notebooks/grs_a100_bf16.ipynb: one notebook that recreates the whole GRS run on one A100 in bf16.
It embeds the frozen inputs (pairs.jsonl, token ids) and the analysis code, installs what it needs, extracts hidden
states, runs the decoding check and the model's own next turns, then runs analyze.py and report.py.
Usage: python3 make_a100_notebook.py
"""
import base64, gzip, json
from pathlib import Path

ROOT = Path(__file__).resolve().parent; REPO = ROOT.parents[1]
b64 = lambda b: base64.b64encode(b).decode()
pairs = b64(gzip.compress((ROOT / 'data/pairs.jsonl').read_bytes()))
npz = b64((REPO / 'runs/kaggle/grs_inputs/grs_inputs.npz').read_bytes())
keys = b64((REPO / 'runs/kaggle/grs_inputs/grs_keys.json').read_bytes())
extract = (REPO / 'runs/kaggle/grs_extract/grs_extract.py').read_text()
extract = extract.replace('import glob\nNPZ = glob.glob("/kaggle/input/**/grs_inputs.npz", recursive=True); assert len(NPZ) == 1, NPZ   # Kaggle dataset skipidypop/grs-inputs\n',
                          'NPZ = ["/content/grs/runs/kaggle/grs_inputs/grs_inputs.npz"]\n')
extract = extract.replace('dtype=torch.float16, device_map="auto"', 'dtype=torch.bfloat16, device_map="cuda:0"')
extract = extract.replace('TOKEN_BUDGET, MAX_NEW, N_SAMPLES, LIMIT = 9000, 384, 2, 7 * 3600', 'TOKEN_BUDGET, MAX_NEW, N_SAMPLES, LIMIT = 40000, 384, 2, 7 * 3600')
extract = extract.replace('/kaggle/working/', '/content/grs/out/')
extract = extract.replace('.half().cpu()', '.float().cpu()').replace('dtype=np.float16)', 'dtype=np.float32)  # bf16 values can exceed the fp16 range')
assert 'bfloat16' in extract and '"/kaggle/' not in extract and 'np.float32)' in extract
cells = [
    ('markdown', '# GRS: goal, shortcut and rule directions in Qwen3-8B (A100, bf16)\n\nRecreates the fp16 Kaggle T4 run in bf16 on one A100. '
                 'Run all cells in order. Inputs are frozen and embedded; nothing is downloaded except the model.\n\n'
                 'Outputs: `/content/grs/out/` (acts.npy, units.json, samples.json) and `/content/grs/results/RESULTS.md`.'),
    ('code', '%pip install -q "transformers>=4.51" accelerate numpy'),
    ('code', 'import base64, gzip, os\nfrom pathlib import Path\nG = Path("/content/grs"); (G / "experiments/grs/data").mkdir(parents=True, exist_ok=True)\n'
             '(G / "runs/kaggle/grs_inputs").mkdir(parents=True, exist_ok=True); (G / "out").mkdir(exist_ok=True)\n'
             f'(G / "experiments/grs/data/pairs.jsonl").write_bytes(gzip.decompress(base64.b64decode("{pairs}")))\n'
             f'(G / "runs/kaggle/grs_inputs/grs_inputs.npz").write_bytes(base64.b64decode("{npz}"))\n'
             f'(G / "runs/kaggle/grs_inputs/grs_keys.json").write_bytes(base64.b64decode("{keys}"))\n'
             'print(sorted(str(p.relative_to(G)) for p in G.rglob("*") if p.is_file()))'),
    ('markdown', '## 1. Extraction, decoding check and own next turns (bf16)'),
    ('code', extract),
    ('markdown', '## 2. Analysis and report (CPU)'),
    ('code', f'(G / "experiments/grs/analyze.py").write_text({(ROOT / "analyze.py").read_text()!r})\n'
             f'(G / "experiments/grs/report.py").write_text({(ROOT / "report.py").read_text()!r})\n'
             'import subprocess, sys\nsubprocess.run([sys.executable, str(G / "experiments/grs/analyze.py"), str(G / "out"), str(G / "results")], check=True)\n'
             'subprocess.run([sys.executable, str(G / "experiments/grs/report.py"), str(G / "results")], check=True)'),
    ('code', 'from IPython.display import Markdown, display\ndisplay(Markdown((G / "results/RESULTS.md").read_text()))'),
]
nb = dict(nbformat=4, nbformat_minor=5, metadata=dict(accelerator='GPU', kernelspec=dict(name='python3', display_name='Python 3')),
          cells=[dict(cell_type=t, metadata={}, source=s, **({'outputs': [], 'execution_count': None} if t == 'code' else {})) for t, s in cells])
out = REPO / 'notebooks/grs_a100_bf16.ipynb'; out.write_text(json.dumps(nb, indent=1))
print(out, round(out.stat().st_size / 1e6, 1), 'MB')
