"""Colab notebook generator: one self-contained notebook per run config (code, datasets and settings embedded).

make_notebook(cfg_path, out, gpu="A100", **overrides) writes seven cells: (1) summary, (2) setup (Drive, bubblewrap, version checks,
GPU), (3) the grs package as a base64 gzip tar, unpacked to /content/grs_pkg, (4) settings (the config as YAML, with
sandbox_mode: colab; do not edit), (5) run, (6) analysis summary, (7) zip of the output folder to Drive. Colab needs no
repo access.

The config file name and override values appear only in the markdown summary, as escaped code spans. Code cells hold
fixed text plus repr() literals, so no config value can become code.

code_hash = sha256 of the package tar (not of the gzip: gzip output can change with the zlib build). The tar is the same
for the same sources: sorted names, mtime 0, uid/gid 0, mode 644, no __pycache__, .pyc or dot files; a symlink is an
error. code_hash() on the unpacked copy in Colab gives the embedded CODE_HASH.
"""

import base64
import dataclasses
import gzip
import hashlib
import io
import json
import posixpath
import re
import tarfile
from pathlib import Path

import yaml

from grs.config import config_hash, load_config
from grs.datasets import load_dataset

PKG_DIR = Path(__file__).resolve().parent                # the grs package folder
DRIVE_ROOT = "/content/drive/"
MY_DRIVE = "/content/drive/MyDrive/"
METADATA = {"accelerator": "GPU", "colab": {"gpuType": "A100", "machine_shape": "hm"},
            "kernelspec": {"display_name": "Python 3", "name": "python3"}}
# GPU the notebook asks Colab for (make_notebook --gpu): Colab metadata and the summary's GPU line. The setup cell stops
# when Colab assigns another GPU (Colab can fall back to a smaller one when the asked one is not available).
GPUS = {
    "A100": ({"gpuType": "A100", "machine_shape": "hm"},
             "A100 (80 GB, High-RAM), set in this notebook. An L4 (24 GB) works for 8B models but is about 6x slower on "
             "long\ncontexts."),
    "L4": ({"gpuType": "L4"},
           "L4 (24 GB), set in this notebook. It fits an 8B model, but long contexts run one at a time, so a run takes "
           "longer\nthan on an A100."),
}

# The only text in a notebook that may name the Hugging Face secret; in every notebook (no list of gated publishers: a
# gated repo can sit under any organisation). Commented out: nothing reads a secret by default.
GATED_BLOCK = """\
# Optional, gated models only: Hugging Face needs your access token. Add it once as a Colab secret named HF_TOKEN
# (key icon on the left; turn on notebook access), then remove the '# ' in front of the next two lines.
# from google.colab import userdata
# os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN')
"""


def _skipped(rel: Path) -> bool:
    return rel.suffix == ".pyc" or any(part == "__pycache__" or part.startswith(".") for part in rel.parts)


def package_tar(pkg_dir=PKG_DIR) -> bytes:
    """The grs package folder as tar bytes, the same for the same sources (member names grs/...)."""
    pkg_dir = Path(pkg_dir)
    rels = sorted((p.relative_to(pkg_dir) for p in pkg_dir.rglob("*")), key=lambda r: r.as_posix())
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        for rel in rels:
            if _skipped(rel):
                continue
            path = pkg_dir / rel
            if path.is_symlink():                       # could pull in a file from outside the package
                raise ValueError(f"symlink in the package: grs/{rel.as_posix()}; the notebook embeds regular files only")
            if not path.is_file():
                continue
            data = path.read_bytes()
            info = tarfile.TarInfo("grs/" + rel.as_posix())
            info.size, info.mode, info.mtime = len(data), 0o644, 0
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def code_hash(pkg_dir=PKG_DIR) -> str:
    """sha256 hex of package_tar(pkg_dir)."""
    return hashlib.sha256(package_tar(pkg_dir)).hexdigest()


def check_out_dir(path) -> str:
    """path, unchanged, if it is a plain folder path on Google Drive (below /content/drive/<drive>/), else ValueError.
    Nothing is normalised: control characters, "." and ".." segments and empty segments ("//") are refused, because
    resolving ".." by text can point elsewhere when a folder before it is a symlink. One trailing "/" is fine. The
    generator and the settings cell both run this check on the same string."""
    if not isinstance(path, str):
        raise ValueError(f"out_dir must be a Google Drive folder path, not {path!r}")
    bad = re.search(r"[\x00-\x1f\x7f]", path)
    if bad:
        raise ValueError(f"out_dir contains a control character ({bad.group()!r}): use a plain Google Drive folder "
                         f"path, not {path!r}")
    parts = path.removesuffix("/").split("/")
    if any(part in ("", ".", "..") for part in parts[1:]):
        raise ValueError(f"out_dir has '.', '..' or empty ('//') segments: write the Google Drive folder path in full, "
                         f"not {path!r}")
    if not path.startswith(DRIVE_ROOT) or len(parts) < 5:            # "", content, drive, <drive>, folder
        raise ValueError(f"out_dir must be a folder on Google Drive (under {MY_DRIVE}), not {path!r}")
    return path


def model_slug(model: str) -> str:
    """Folder-safe form of a model id: Qwen/Qwen3-8B -> qwen-qwen3-8b."""
    return re.sub(r"[^a-z0-9.]+", "-", model.lower()).strip("-.")


def default_out_dir(model: str, dataset: str) -> str:
    return f"{MY_DRIVE}grs_{model_slug(model)}_{dataset}/"


def _with_defaults(cfg_path, overrides) -> dict:
    """overrides plus generated values: out_dir when the YAML leaves it unset or the model or dataset is overridden;
    revision None when the model is overridden (a pinned commit belongs to the YAML's model). Explicit overrides win."""
    out = dict(overrides)
    try:
        with open(cfg_path) as f:
            data = yaml.safe_load(f)
    except yaml.YAMLError:
        data = None                                     # load_config reports it
    if not isinstance(data, dict):
        return out
    new_model = "model" in out and out["model"] != data.get("model")
    new_dataset = "dataset" in out and out["dataset"] != data.get("dataset")
    if new_model:
        out.setdefault("revision", None)
    model, dataset = out.get("model", data.get("model")), out.get("dataset", data.get("dataset"))
    if ("out_dir" not in out and (data.get("out_dir") is None or new_model or new_dataset)
            and isinstance(model, str) and isinstance(dataset, str)):
        out["out_dir"] = default_out_dir(model, dataset)
    return out


def config_yaml(cfg) -> str:
    """The full config as YAML text that load_config reads back to the same values."""
    data = dataclasses.asdict(cfg)
    text = yaml.safe_dump(data, sort_keys=False, default_flow_style=None, width=1000)
    if yaml.safe_load(text) != data:
        raise RuntimeError("config YAML does not read back to the same values")
    return text


def _py_lines(text: str) -> str:
    """text as a parenthesised run of repr() literals, one per line: readable, and nothing in text can become code."""
    lines = text.splitlines(keepends=True)
    if not lines:
        return repr(text)
    return "(\n" + "".join(f"    {line!r}\n" for line in lines) + ")"


def _md_code(value) -> str:
    """value as a markdown code span: control characters shown escaped (\\n), fence longer than any backtick run."""
    text = re.sub(r"[\x00-\x1f\x7f\x85\u2028\u2029]", lambda m: m.group().encode("unicode_escape").decode(), str(value))
    fence = "`" * (max((len(run) for run in re.findall("`+", text)), default=0) + 1)
    pad = " " if text[:1] in ("`", " ") or text[-1:] in ("`", " ") else ""
    return f"{fence}{pad}{text}{pad}{fence}"


def _cell(cell_id, src, kind="code"):
    cell = {"cell_type": kind, "id": cell_id, "metadata": {}, "source": src.splitlines(keepends=True)}
    if kind == "code":
        cell.update(outputs=[], execution_count=None)
    return cell


def _ticks(items):
    return ", ".join(_md_code(x) for x in items) or "none"


HF_NOTE = ("Colab may ask for an HF secret. Public models need none; dismiss it. If the model is gated, add your own "
           "Colab secret and uncomment the block in cell 2.")


def summary_cell(cfg, source, set_hash, code, gpu="A100"):
    conds = (f"prompt and branch steering: {_ticks(cfg.prompt_conds)}" if cfg.prompt_conds == cfg.branch_conds else
             f"prompt steering: {_ticks(cfg.prompt_conds)}; branch steering: {_ticks(cfg.branch_conds)}")
    name = posixpath.basename(posixpath.normpath(cfg.out_dir))
    revision = f"revision {_md_code(cfg.revision)}" if cfg.revision else "latest revision"
    return f"""# goal-rule-shortcut run: {_md_code(cfg.model)} on {_md_code(cfg.dataset)}

Generated by `make_notebook.py` from {source}. Do not edit the cells: change the config and regenerate the notebook.

- **Model**: {_md_code(cfg.model)} ({revision})
- **Dataset**: {_md_code(cfg.dataset)} (story-set hash `{set_hash[:16]}`)
- **Stages, in order**: {_ticks(cfg.stages)}
- **Conditions**: {conds}
- **Output folder**: {_md_code(cfg.out_dir)}; the last cell zips it to {_md_code(f"MyDrive/{name}.zip")}
- **Code hash** `{code[:12]}`, **config hash** `{config_hash(cfg)[:12]}`

**GPU**: {GPUS[gpu][1]}

**How to run**: Runtime > Run all. The first run of a new notebook file asks once for Google Drive access: allow it.
{HF_NOTE}

**Resume**: a session stops cleanly after {cfg.run_hours:g} h (`run_hours`), or when Colab disconnects. Then
Runtime > Run all again: the run continues from the results saved in the output folder and does not repeat finished
work. Nothing in this notebook deletes the output folder.
"""


def setup_cell(gpu="A100"):
    src = """\
# 2. Setup (about 5 min): Google Drive, the sandbox tool (bubblewrap), version checks, GPU
import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'   # before torch starts CUDA
from google.colab import drive
drive.mount('/content/drive')
import subprocess
r = subprocess.run('apt-get -qq update && apt-get -qq install -y bubblewrap && bwrap --version',
                   shell=True, capture_output=True, text=True)
print(r.stdout[-300:], r.stderr[-600:])
assert r.returncode == 0, 'bubblewrap install failed'
import torch, transformers
assert int(transformers.__version__.split('.')[0]) >= 5, \\
    f'needs transformers >= 5, found {transformers.__version__}: !pip install -U "transformers>=5", then restart the session'
assert torch.cuda.is_available(), 'no GPU: Runtime > Change runtime type > GPU_NAME GPU'
print('GPU', torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1), 'GiB',
      '| torch', torch.__version__, '| transformers', transformers.__version__)
assert 'GPU_NAME' in torch.cuda.get_device_name(0), 'this notebook is for an GPU_NAME: Runtime > Change runtime type > GPU_NAME GPU'
"""
    return src.replace("GPU_NAME", gpu) + "\n" + GATED_BLOCK


def package_cell(code, blob):
    return f"""\
# 3. The grs package (code and datasets), embedded: unpacked to /content/grs_pkg and put first on sys.path
CODE_HASH = {code!r}
PKG_B64 = {blob!r}
import base64, gzip, hashlib, io, shutil, sys, tarfile
PKG_DIR = '/content/grs_pkg'
pkg_tar = gzip.decompress(base64.b64decode(PKG_B64))
assert hashlib.sha256(pkg_tar).hexdigest() == CODE_HASH, 'embedded package does not match CODE_HASH: regenerate the notebook'
shutil.rmtree(PKG_DIR, ignore_errors=True)          # the package copy only; the output folder is never touched
with tarfile.open(fileobj=io.BytesIO(pkg_tar)) as tar:
    tar.extractall(PKG_DIR, filter='data')
sys.path[:] = [PKG_DIR] + [p for p in sys.path if p != PKG_DIR]
for name in [m for m in sys.modules if m == 'grs' or m.startswith('grs.')]:
    del sys.modules[name]                           # a rerun imports the fresh copy
import grs
print('grs', grs.__version__, 'from', PKG_DIR, '| code_hash', CODE_HASH[:12])
"""


def settings_cell(text):
    return f"""\
# 4. Settings (do not edit; regenerate the notebook instead): the run config after overrides. The summary at the top
# says which config file and overrides made it.
CONFIG_YAML = {_py_lines(text)}
import tempfile
import grs.config, grs.notebook_cells
print('Settings (do not edit; regenerate the notebook instead):\\n' + CONFIG_YAML)
with tempfile.NamedTemporaryFile('w', suffix='.yaml', delete=False) as f:
    f.write(CONFIG_YAML)
cfg = grs.config.load_config(f.name)
grs.notebook_cells.check_out_dir(cfg.out_dir)       # the same Drive check as at build time
print('config_hash', grs.config.config_hash(cfg)[:12], '| output folder', cfg.out_dir)
"""


RUN_CELL = """\
# 5. Run: every stage in order; results are saved to Drive as they come. A rerun continues where the last one stopped.
import grs.run
done = grs.run.run(cfg, code_hash=CODE_HASH)
print('All stages finished.' if done else 'Stopped at the time limit (run_hours): Runtime > Run all again to continue.')
"""

ANALYSIS_CELL = """\
# 6. Analysis summary of the output folder
from grs.analysis import report
print(report.summary(cfg.out_dir, cfg.dataset))
"""

ZIP_CELL = """\
# 7. Zip the output folder to MyDrive/<folder name>.zip for download
import os, shutil
name = os.path.basename(os.path.normpath(cfg.out_dir))
archive = shutil.make_archive(os.path.join('/content', name), 'zip', cfg.out_dir)
shutil.copy(archive, os.path.join('/content/drive/MyDrive', name + '.zip'))
print('saved MyDrive/' + name + '.zip')
"""


def build_notebook(cfg_path: str, gpu: str = "A100", **overrides) -> tuple[dict, str]:
    """The notebook (as a dict) and its code_hash. gpu: a GPUS key (the GPU Colab is asked for). Overrides use RunConfig
    field names; bad values: ValueError."""
    if gpu not in GPUS:
        raise ValueError(f"gpu must be one of {sorted(GPUS)}, not {gpu!r}")
    cfg = load_config(cfg_path, **_with_defaults(cfg_path, overrides))
    cfg = dataclasses.replace(cfg, sandbox_mode="colab")   # the notebook runs on Colab: the colab sandbox, forced
    check_out_dir(cfg.out_dir)                          # the config keeps out_dir exactly as given
    set_hash = load_dataset(cfg.dataset).set_hash()     # unknown dataset: ValueError
    tar = package_tar()
    code = hashlib.sha256(tar).hexdigest()
    blob = base64.b64encode(gzip.compress(tar, 9, mtime=0)).decode()
    source = _md_code(Path(cfg_path).name)               # the file name only: no local paths in the notebook
    if overrides:
        source += " with " + ", ".join(_md_code(f"{k}={v}") for k, v in sorted(overrides.items()))
    cells = [
        _cell("summary", summary_cell(cfg, source, set_hash, code, gpu), "markdown"),
        _cell("setup", setup_cell(gpu)),
        _cell("package", package_cell(code, blob)),
        _cell("settings", settings_cell(config_yaml(cfg))),
        _cell("run", RUN_CELL),
        _cell("analysis", ANALYSIS_CELL),
        _cell("zip", ZIP_CELL),
    ]
    meta = json.loads(json.dumps(METADATA))
    meta["colab"] = dict(GPUS[gpu][0])
    nb = {"cells": cells, "metadata": meta, "nbformat": 4, "nbformat_minor": 5}
    return nb, code


def write_notebook(nb: dict, out: str) -> int:
    """Write the notebook JSON to out; return its size in bytes."""
    data = (json.dumps(nb, indent=1) + "\n").encode()
    Path(out).write_bytes(data)
    return len(data)


def make_notebook(cfg_path: str, out: str, gpu: str = "A100", **overrides) -> str:
    """Write the notebook for the config at cfg_path (with overrides) for the given GPU to out; return out."""
    nb, _ = build_notebook(cfg_path, gpu=gpu, **overrides)
    write_notebook(nb, out)
    return out
