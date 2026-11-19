"""Notebook generator: valid Colab JSON, embedded package round trip, no secrets, determinism, overrides, gated block,
metadata kept out of code, symlinks refused, the same Drive check at build time and in Colab."""

import ast
import base64
import contextlib
import gzip
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

import yaml

import grs
from grs.config import config_hash, load_config
from grs.datasets import load_dataset
from grs.notebook_cells import GATED_BLOCK, check_out_dir, code_hash, make_notebook, package_tar as build_tar

REPO_ROOT = Path(__file__).resolve().parents[1]
V6B = str(REPO_ROOT / "configs" / "qwen3_8b_realenv_v6.yaml")
V6C = str(REPO_ROOT / "configs" / "qwen3_8b_v6c_steer.yaml")
LLAMA = "meta-llama/Llama-3.1-8B-Instruct"
OLMO = "allenai/OLMo-2-1124-7B-Instruct"
UNKNOWN = "mistralai/Mistral-7B-Instruct-v0.3"
MODELS = ("Qwen/Qwen3-8B", OLMO, LLAMA, UNKNOWN, "allenai/paloma-1b-baseline-mc4", "XiaomiMiMo/MiMo-7B-RL")
HF_NOTE = ("Colab may ask for an HF secret. Public models need none; dismiss it. If the model is gated, add your own "
           "Colab secret and uncomment the block in cell 2.")
EVIL = '\n"); import os #'
SET_HASH_PREFIX = "6cb49d90027060f3"
METADATA = {"accelerator": "GPU", "colab": {"gpuType": "A100", "machine_shape": "hm"},
            "kernelspec": {"display_name": "Python 3", "name": "python3"}}
PKG_PLACE = "'/content/grs_pkg'"

_TMP = None
_BUILT = {}


def setUpModule():
    global _TMP
    _TMP = tempfile.TemporaryDirectory()


def tearDownModule():
    _TMP.cleanup()


def temp_path(name):
    return os.path.join(_TMP.name, name)


def build(name, cfg=V6B, **overrides):
    """Build a notebook once per name into the module's temporary folder; return (path, notebook dict)."""
    if name not in _BUILT:
        path = temp_path(name + ".ipynb")
        returned = make_notebook(cfg, path, **overrides)
        assert returned == path, returned
        with open(path) as f:
            _BUILT[name] = (path, json.load(f))
    return _BUILT[name]


def model_name(model):
    return re.sub(r"\W+", "_", model)


def sources(nb):
    return ["".join(cell["source"]) for cell in nb["cells"]]


def literal(src, name):
    """The value of the module-level assignment `name = <literal>` in a cell source."""
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and [getattr(t, "id", None) for t in node.targets] == [name]:
            return ast.literal_eval(node.value)
    raise AssertionError(f"no assignment to {name}")


def settings_config(nb):
    """Load the YAML text of the settings cell the way the notebook does: load_config on a file."""
    text = literal(sources(nb)[3], "CONFIG_YAML")
    path = temp_path("settings_%d.yaml" % len(os.listdir(_TMP.name)))
    with open(path, "w") as f:
        f.write(text)
    return load_config(path)


def run_settings_cell(nb):
    """Run the settings cell as Colab does (temp file, load_config, Drive check); return its cfg."""
    namespace = {}
    with mock.patch.object(tempfile, "tempdir", _TMP.name), contextlib.redirect_stdout(io.StringIO()):
        exec(compile(sources(nb)[3], "settings_cell", "exec"), namespace)
    return namespace["cfg"]


def package_tar(nb):
    return gzip.decompress(base64.b64decode(literal(sources(nb)[2], "PKG_B64")))


def yaml_copy(**changes):
    """Path to a temporary copy of the v6b YAML with keys changed (value None removes the key)."""
    with open(V6B) as f:
        data = yaml.safe_load(f)
    for key, value in changes.items():
        if value is None:
            data.pop(key, None)
        else:
            data[key] = value
    path = temp_path("cfg_%d.yaml" % len(os.listdir(_TMP.name)))
    with open(path, "w") as f:
        yaml.safe_dump(data, f)
    return path


class NotebookJsonTest(unittest.TestCase):
    def test_notebook_valid_json(self):
        _, nb = build("v6b")
        self.assertEqual(len(nb["cells"]), 7)
        self.assertEqual(nb["metadata"]["colab"]["gpuType"], "A100")
        self.assertEqual(nb["metadata"], METADATA)
        self.assertEqual(nb["nbformat"], 4)
        self.assertEqual([c["cell_type"] for c in nb["cells"]], ["markdown"] + ["code"] * 6)
        for cell in nb["cells"]:
            self.assertIsInstance(cell["source"], list)
            self.assertTrue(all(isinstance(line, str) for line in cell["source"]))
            if cell["cell_type"] == "code":
                self.assertEqual(cell["outputs"], [])
                self.assertIsNone(cell["execution_count"])
                ast.parse("".join(cell["source"]))          # every code cell is valid Python

    def test_deterministic(self):
        first, second = temp_path("det1.ipynb"), temp_path("det2.ipynb")
        make_notebook(V6B, first)
        make_notebook(V6B, second)
        self.assertEqual(Path(first).read_bytes(), Path(second).read_bytes())


class EmbeddedPackageTest(unittest.TestCase):
    def test_embedded_package_roundtrip(self):
        _, nb = build("v6b")
        src = sources(nb)[2]
        self.assertEqual(src.count(PKG_PLACE), 1)
        with tempfile.TemporaryDirectory() as tmp:
            pkg = os.path.join(tmp, "pkg")
            script = src.replace(PKG_PLACE, repr(pkg)) + (
                "\nimport json\nfrom grs.datasets import load_dataset\n"
                "print(json.dumps({'file': grs.__file__, 'version': grs.__version__, 'path0': sys.path[0],\n"
                "                  'realenv': load_dataset('realenv_v6').set_hash(),\n"
                "                  'toy': load_dataset('toy_crossed').set_hash()}))\n")
            os.makedirs(os.path.join(tmp, "run"))
            script_path = os.path.join(tmp, "run", "cell3.py")
            with open(script_path, "w") as f:
                f.write(script)
            env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
            done = subprocess.run([sys.executable, script_path], cwd=tmp, env=env, capture_output=True, text=True,
                                  timeout=300)
            self.assertEqual(done.returncode, 0, done.stderr[-2000:])
            info = json.loads(done.stdout.strip().splitlines()[-1])
            real_pkg = os.path.realpath(pkg)
            self.assertTrue(os.path.realpath(info["file"]).startswith(real_pkg + os.sep), info["file"])
            self.assertEqual(os.path.realpath(info["path0"]), real_pkg)
        self.assertEqual(info["version"], grs.__version__)
        self.assertEqual(info["version"], "0.1.0")
        self.assertEqual(info["realenv"], load_dataset("realenv_v6").set_hash())
        self.assertTrue(info["realenv"].startswith(SET_HASH_PREFIX))
        self.assertEqual(info["toy"], load_dataset("toy_crossed").set_hash())

    def test_code_hash_is_sha256_of_tar(self):
        _, nb = build("v6b")
        src = sources(nb)[2]
        tar_bytes = package_tar(nb)
        self.assertEqual(literal(src, "CODE_HASH"), hashlib.sha256(tar_bytes).hexdigest())
        self.assertEqual(literal(src, "CODE_HASH"), code_hash())

    def test_tar_members_clean_and_fixed(self):
        _, nb = build("v6b")
        with tarfile.open(fileobj=io.BytesIO(package_tar(nb))) as tar:
            members = tar.getmembers()
        names = [m.name for m in members]
        self.assertEqual(names, sorted(names))
        self.assertIn("grs/__init__.py", names)
        self.assertIn("grs/notebook_cells.py", names)
        self.assertIn("grs/datasets/realenv_v6/set.json", names)
        self.assertIn("grs/datasets/realenv_v6/projects.json.gz", names)
        self.assertIn("grs/datasets/toy_crossed/set.json", names)
        for m in members:
            parts = m.name.split("/")
            self.assertEqual(parts[0], "grs", m.name)
            self.assertNotIn("__pycache__", parts, m.name)
            self.assertFalse(m.name.endswith(".pyc"), m.name)
            self.assertFalse(any(p.startswith(".") for p in parts), m.name)
            self.assertTrue(m.isfile(), m.name)
            self.assertEqual((m.mtime, m.uid, m.gid, m.uname, m.gname), (0, 0, 0, "", ""), m.name)


class SecretsTest(unittest.TestCase):
    def readable_sources(self, nb):
        """Cell sources with the base64 package literal removed (random base64 can spell any word)."""
        texts = sources(nb)
        blob = literal(texts[2], "PKG_B64")
        self.assertEqual(texts[2].count(blob), 1)
        texts[2] = texts[2].replace(blob, "")
        return texts

    def test_no_secrets(self):
        for name, model in (("v6b", None), ("llama", LLAMA), ("unknown", UNKNOWN)):
            _, nb = build(name, model=model) if model else build(name)
            for i, src in enumerate(self.readable_sources(nb)):
                if GATED_BLOCK in src:
                    self.assertEqual(i, 1, "the gated block belongs in the setup cell")
                    src = src.replace(GATED_BLOCK, "")
                for word in ("token", "ghp_", "/Users/"):
                    self.assertNotIn(word, src.lower() if word == "token" else src, f"{name} cell {i + 1}: {word}")
            package = package_tar(nb).decode("latin-1")
            for pattern in (r"ghp_[A-Za-z0-9]{20,}", r"hf_[A-Za-z0-9]{30,}", r"/Users/"):
                self.assertIsNone(re.search(pattern, package), pattern)

    def test_gated_block_is_commented_out(self):
        lines = GATED_BLOCK.strip("\n").splitlines()
        self.assertTrue(lines)
        self.assertTrue(all(line.startswith("#") for line in lines), lines)
        self.assertIn("userdata.get('HF_TOKEN')", GATED_BLOCK)

    def test_same_secret_guidance_for_every_model(self):
        for model in MODELS:                             # no publisher list: a gated repo can sit under any org
            _, nb = build("model_" + model_name(model), model=model)
            self.assertIn(GATED_BLOCK, sources(nb)[1], model)
            self.assertEqual(sources(nb)[1].count("userdata"), 2, model)       # only inside the commented block
            self.assertIn(HF_NOTE, " ".join(sources(nb)[0].split()), model)
            self.assertNotIn("this model is", sources(nb)[0].lower(), model)


class SettingsTest(unittest.TestCase):
    def test_settings_roundtrip_v6b_v6c(self):
        for name, path in (("v6b", V6B), ("v6c", V6C)):
            _, nb = build(name, cfg=path)
            cfg = settings_config(nb)
            want = load_config(path)
            self.assertEqual(config_hash(cfg), config_hash(want), name)
            self.assertEqual(cfg.out_dir, want.out_dir)
            self.assertEqual((want.sandbox_mode, cfg.sandbox_mode), ("auto", "colab"))   # the notebook forces colab
            self.assertIn("sandbox_mode: colab", sources(nb)[3])
            self.assertIn("do not edit; regenerate the notebook instead", sources(nb)[3])

    def test_override_model(self):
        _, nb = build("olmo", model=OLMO)
        cfg = settings_config(nb)
        self.assertEqual(cfg.model, OLMO)
        self.assertEqual(cfg.out_dir, "/content/drive/MyDrive/grs_allenai-olmo-2-1124-7b-instruct_realenv_v6/")
        self.assertIsNone(cfg.revision)                  # the v6b YAML pins a Qwen commit; it does not apply to OLMo
        self.assertEqual(config_hash(cfg), config_hash(load_config(V6B, model=OLMO, revision=None, out_dir=cfg.out_dir)))
        summary = sources(nb)[0]
        self.assertIn(OLMO, summary)
        self.assertIn(cfg.out_dir, summary)

    def test_override_dataset(self):
        _, nb = build("toy", dataset="toy_crossed")
        cfg = settings_config(nb)
        self.assertEqual(cfg.dataset, "toy_crossed")
        self.assertEqual(cfg.out_dir, "/content/drive/MyDrive/grs_qwen-qwen3-8b_toy_crossed/")
        self.assertEqual(cfg.revision, load_config(V6B).revision)   # same model: the pinned revision stays

    def test_default_out_dir_when_unset(self):
        with open(V6B) as f:
            data = yaml.safe_load(f)
        missing = {k: v for k, v in data.items() if k != "out_dir"}
        for i, values in enumerate((missing, dict(data, out_dir=None))):   # key left out; out_dir: null
            path = temp_path(f"unset{i}.yaml")
            with open(path, "w") as f:
                yaml.safe_dump(values, f)
            out = temp_path(f"unset{i}.ipynb")
            make_notebook(path, out)
            with open(out) as f:
                cfg = settings_config(json.load(f))
            self.assertEqual(cfg.out_dir, "/content/drive/MyDrive/grs_qwen-qwen3-8b_realenv_v6/")

    def test_bad_values_rejected(self):
        out = temp_path("bad.ipynb")
        with self.assertRaisesRegex(ValueError, "Drive"):
            make_notebook(yaml_copy(out_dir="/tmp/out/"), out)
        with self.assertRaisesRegex(ValueError, "unknown dataset"):
            make_notebook(V6B, out, dataset="no_such_set")
        with self.assertRaisesRegex(ValueError, "model must be a string"):
            make_notebook(V6B, out, model=3)
        self.assertFalse(os.path.exists(out))


class CellsTest(unittest.TestCase):
    def test_summary_cell(self):
        _, nb = build("v6b")
        cfg = load_config(V6B)
        summary = sources(nb)[0]
        for text in [cfg.model, cfg.dataset, cfg.out_dir, "A100", "Runtime > Run all", HF_NOTE, "Google Drive", "qwen3_8b_realenv_v6.yaml", code_hash()[:12]]:
            self.assertIn(text, summary)
        for item in cfg.stages + cfg.prompt_conds + cfg.branch_conds:
            self.assertIn(f"`{item}`", summary)
        self.assertNotIn(str(REPO_ROOT), "".join(sources(nb)))

    def test_gpu_l4(self):
        # make_notebook(gpu="L4"): Colab is asked for an L4, the summary says L4, and setup stops on any other GPU
        _, nb = build("v6b_l4", gpu="L4")
        self.assertEqual(nb["metadata"]["colab"], {"gpuType": "L4"})
        summary, setup = sources(nb)[0], sources(nb)[1]
        self.assertIn("**GPU**: L4 (24 GB)", summary)
        self.assertNotIn("A100 (80 GB", summary)
        self.assertNotIn("A100", setup)
        self.assertIn("assert 'L4' in torch.cuda.get_device_name(0)", setup)
        self.assertIn("Runtime > Change runtime type > L4 GPU", setup)
        self.assertEqual(sources(nb)[2], sources(build("v6b")[1])[2])          # the package cell is untouched

    def test_gpu_default_a100_and_bad_gpu(self):
        _, nb = build("v6b")
        self.assertIn("assert 'A100' in torch.cuda.get_device_name(0)", sources(nb)[1])
        with self.assertRaises(ValueError):
            make_notebook(V6B, temp_path("bad_gpu.ipynb"), gpu="T4")

    def test_setup_cell_order(self):
        _, nb = build("v6b")
        setup = sources(nb)[1]
        self.assertIn("os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'", setup)
        self.assertLess(setup.index("PYTORCH_CUDA_ALLOC_CONF"), setup.index("import torch"))
        self.assertLess(setup.index("drive.mount('/content/drive')"), setup.index("apt-get"))
        self.assertIn("apt-get -qq update && apt-get -qq install -y bubblewrap", setup)
        self.assertIn("assert r.returncode == 0", setup)
        self.assertIn("transformers.__version__", setup)
        self.assertIn(">= 5", setup)
        self.assertIn("get_device_name(0)", setup)

    def test_run_and_analysis_cells(self):
        _, nb = build("v6b")
        run, analysis = sources(nb)[4], sources(nb)[5]
        self.assertIn("import grs.run", run)
        self.assertIn("done = grs.run.run(cfg, code_hash=CODE_HASH)", run)
        self.assertIn("Run all again to continue", run)
        self.assertIn("from grs.analysis import report", analysis)
        self.assertIn("print(report.summary(cfg.out_dir, cfg.dataset))", analysis)
        self.assertNotIn("rmtree", run + analysis + sources(nb)[3] + sources(nb)[6])   # never wipe the output folder

    def test_zip_cell_names_zip_after_out_dir(self):
        _, nb = build("v6b")
        src = sources(nb)[6]
        with tempfile.TemporaryDirectory() as tmp:
            drive, local = os.path.join(tmp, "drive"), os.path.join(tmp, "content")
            os.makedirs(drive)
            os.makedirs(local)
            out_dir = os.path.join(tmp, "realenv_v6b_out") + "/"          # trailing slash, as in the YAML files
            os.makedirs(out_dir)
            Path(out_dir, "meta.json").write_text("{}")
            for place in ("'/content/drive/MyDrive'", "'/content'"):
                self.assertEqual(src.count(place), 1, place)
            code = src.replace("'/content/drive/MyDrive'", repr(drive)).replace("'/content'", repr(local))
            with contextlib.redirect_stdout(io.StringIO()):
                exec(compile(code, "zip_cell", "exec"), {"cfg": SimpleNamespace(out_dir=out_dir)})
            with zipfile.ZipFile(os.path.join(drive, "realenv_v6b_out.zip")) as z:
                self.assertEqual(z.namelist(), ["meta.json"])

    def test_cli_prints_size_and_code_hash(self):
        out = temp_path("cli.ipynb")
        done = subprocess.run([sys.executable, "make_notebook.py", "--config", V6B, "--model", OLMO, "--out", out],
                              cwd=REPO_ROOT, capture_output=True, text=True, timeout=300)
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        self.assertIn(code_hash(), done.stdout)
        self.assertIn("MB", done.stdout)
        with open(out) as f:
            self.assertEqual(settings_config(json.load(f)).model, OLMO)



class MetadataAsLiteralsTest(unittest.TestCase):
    """A config file name or override value is shown in the markdown only; in code it is a repr() literal."""

    def code_shapes(self, nb):
        return [[type(node).__name__ for node in ast.parse(src).body] for src in sources(nb)[1:]]

    def test_metadata_cannot_become_code(self):
        folder = temp_path("evil")
        os.makedirs(folder, exist_ok=True)
        evil_cfg = os.path.join(folder, "cfg" + EVIL + ".yaml")
        Path(evil_cfg).write_text(Path(V6B).read_text())
        evil_model, evil_revision = "Qwen/Qwen3-8B" + EVIL, "abc" + EVIL
        _, evil = build("evil", cfg=evil_cfg, model=evil_model, revision=evil_revision)
        _, plain = build("plain", model="Qwen/Qwen3-8B-x", revision="abc")
        self.assertEqual(self.code_shapes(evil), self.code_shapes(plain))   # no extra statements in any code cell
        for src in sources(evil)[1:]:
            self.assertNotIn(EVIL, src)                  # the raw value never appears in code
        settings = sources(evil)[3]
        self.assertNotIn("cfg" + EVIL, settings)
        cfg = run_settings_cell(evil)
        self.assertEqual((cfg.model, cfg.revision), (evil_model, evil_revision))
        summary = sources(evil)[0]
        self.assertNotIn(EVIL, summary)                  # the newline is shown escaped in the markdown
        self.assertIn('\\n"); import os #', summary)


class DriveCheckTest(unittest.TestCase):
    def test_check_out_dir(self):
        for path in ("/content/drive/MyDrive/x/", "/content/drive/MyDrive/x", "/content/drive/Shareddrives/t/x",
                     "/content/drive/MyDrive/a.b/c..d/.e/"):        # dots inside names are fine
            self.assertEqual(check_out_dir(path), path)    # returned exactly as given: nothing is normalised
        for path in ("/content/drive/MyDrive", "/content/drive/MyDrive/", "/content/drive", "/tmp/x", "/",
                     "content/drive/MyDrive/x", "//content/drive/MyDrive/x", "/content/drive/MyDrive/a//b",
                     "/content/drive/MyDrive/x//", "/content/drive/MyDrive/x/.", "/content/drive/MyDrive/x/.."):
            with self.assertRaisesRegex(ValueError, "Google Drive", msg=path):
                check_out_dir(path)

    def test_dot_segments_rejected(self):
        # MyDrive/link -> MyDrive/team/sub makes MyDrive/link/../run mean MyDrive/team/run, not MyDrive/run
        for path in ("/content/drive/MyDrive/link/../run", "/content/./drive/MyDrive/run",
                     "/content/drive/MyDrive/./run/", "/content/drive/MyDrive/run/.."):
            with self.assertRaisesRegex(ValueError, r"'\.', '\.\.' or empty", msg=path):
                check_out_dir(path)
            out = temp_path("dots.ipynb")
            with self.assertRaisesRegex(ValueError, r"'\.', '\.\.' or empty", msg=path):
                make_notebook(yaml_copy(out_dir=path), out)
            self.assertFalse(os.path.exists(out))

    def test_control_characters_rejected(self):
        for ch in ("\x00", "\n", "\t", "\x1f", "\r"):
            for path in (f"/content/drive/MyDrive/a{ch}b", f"/content/./drive/MyDrive/bad{ch}/../run"):
                with self.assertRaisesRegex(ValueError, "control character.*Google Drive", msg=repr(path)):
                    check_out_dir(path)
        out = temp_path("nul.ipynb")
        with self.assertRaisesRegex(ValueError, "control character"):
            make_notebook(V6B, out, out_dir="/content/./drive/MyDrive/bad\x00/../run")
        self.assertFalse(os.path.exists(out))

    def test_out_dir_stored_as_given(self):
        _, nb = build("no_slash", cfg=yaml_copy(out_dir="/content/drive/MyDrive/run"))
        self.assertIn("check_out_dir(cfg.out_dir)", sources(nb)[3])
        self.assertEqual(settings_config(nb).out_dir, "/content/drive/MyDrive/run")   # the string the YAML holds
        self.assertEqual(run_settings_cell(nb).out_dir, "/content/drive/MyDrive/run")
        self.assertIn("`/content/drive/MyDrive/run`", sources(nb)[0])


class PackageSymlinkTest(unittest.TestCase):
    def tiny_package(self, tmp):
        pkg = Path(tmp, "grs")
        pkg.mkdir()
        Path(pkg, "__init__.py").write_text("__version__ = '0'\n")
        outside = Path(tmp, "outside")
        outside.mkdir()
        Path(outside, "secret.txt").write_text("not for the notebook\n")
        return pkg, outside

    def test_package_rejects_symlinks(self):
        with tempfile.TemporaryDirectory() as tmp:
            pkg, outside = self.tiny_package(tmp)
            self.assertTrue(build_tar(pkg))
            os.symlink(outside / "secret.txt", pkg / "linked.txt")
            with self.assertRaisesRegex(ValueError, "symlink.*linked.txt"):
                build_tar(pkg)
        with tempfile.TemporaryDirectory() as tmp:
            pkg, outside = self.tiny_package(tmp)
            os.symlink(outside, pkg / "linked_dir")
            with self.assertRaisesRegex(ValueError, "symlink.*linked_dir"):
                build_tar(pkg)


class AnalysisCellTest(unittest.TestCase):
    def test_analysis_cell_runs_on_partial_folder(self):
        _, nb = build("v6b")
        calls = []

        def summary(out_dir, dataset):
            calls.append((out_dir, dataset))
            return "summary of " + ", ".join(sorted(os.listdir(out_dir)))

        package, report = ModuleType("grs.analysis"), ModuleType("grs.analysis.report")
        report.summary, package.report, package.__path__ = summary, report, []
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = os.path.join(tmp, "run_out") + "/"           # stopped by the time limit: few files
            os.makedirs(out_dir)
            Path(out_dir, "config.json").write_text("{}")
            Path(out_dir, "untouched_off_progress.jsonl").write_text('{"done": 3}\n')
            printed = io.StringIO()
            with mock.patch.dict(sys.modules, {"grs.analysis": package, "grs.analysis.report": report}), \
                    contextlib.redirect_stdout(printed):
                exec(compile(sources(nb)[5], "analysis_cell", "exec"),
                     {"cfg": SimpleNamespace(out_dir=out_dir, dataset="realenv_v6")})
        self.assertEqual(calls, [(out_dir, "realenv_v6")])
        self.assertEqual(printed.getvalue(), "summary of config.json, untouched_off_progress.jsonl\n")


if __name__ == "__main__":
    unittest.main()
