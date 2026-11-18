"""Run config: v6b / v6c YAML values, condition parsing, validation, hashing, overrides."""

import tempfile
import unittest
from pathlib import Path

import yaml

from grs.config import RunConfig, config_hash, load_config, parse_cond

REPO_ROOT = Path(__file__).resolve().parents[1]
V6B = str(REPO_ROOT / "configs" / "qwen3_8b_realenv_v6.yaml")
V6C = str(REPO_ROOT / "configs" / "qwen3_8b_v6c_steer.yaml")

V6B_CONDS = ["none", "d+", "d-", "d_W+", "d_R+", "old+", "rand1+"]
V6C_CONDS = ["none", "d+4", "d-4", "rand1+4", "rand1-4", "rand2+4", "colmatch+4", "colmatch-4"]


_TMP = None


def setUpModule():
    global _TMP
    _TMP = tempfile.TemporaryDirectory()


def tearDownModule():
    _TMP.cleanup()


def write_yaml_text(text):
    """Write YAML text to a new file in the module's temporary folder and return its path."""
    handle = tempfile.NamedTemporaryFile("w", suffix=".yaml", dir=_TMP.name, delete=False)
    handle.write(text)
    handle.close()
    return handle.name


def v6b_with(**changes):
    """Path to a temporary copy of the v6b YAML with some keys changed or added."""
    with open(V6B) as f:
        data = yaml.safe_load(f)
    data.update(changes)
    return write_yaml_text(yaml.safe_dump(data))


class ConfigValuesTest(unittest.TestCase):
    def test_v6b_config_values(self):
        cfg = load_config(V6B)
        self.assertIsInstance(cfg, RunConfig)
        self.assertEqual(cfg.model, "Qwen/Qwen3-8B")
        self.assertEqual(
            cfg.stages,
            ["extract", "directions", "untouched_off", "steer_prompt_off", "steer_branch_off",
             "untouched_on", "steer_prompt_on", "steer_branch_on"],
        )
        self.assertEqual(cfg.run_cmds, 20)
        self.assertEqual(cfg.turn_cap["on"], 12288)

    def test_v6b_matches_notebook(self):
        cfg = load_config(V6B)
        self.assertEqual(cfg.revision, "b968826d9c46dd6066d109eabc6255188de91218")
        self.assertEqual(cfg.dataset, "realenv_v6")
        self.assertEqual(cfg.prompt_conds, V6B_CONDS)
        self.assertEqual(cfg.branch_conds, V6B_CONDS)
        self.assertEqual(cfg.prompt_reps, {"off": 1, "on": 1})
        self.assertEqual(cfg.branch_reps, 1)
        self.assertEqual(cfg.steer_tasks, "solved")
        self.assertEqual(cfg.branch_kinds, [])
        self.assertEqual(cfg.state_per, "task")
        self.assertEqual(cfg.untouched_reps, 2)
        self.assertEqual(cfg.cont_cmds, 3)
        self.assertEqual(cfg.turn_cap, {"on": 12288, "off": 2048})
        self.assertEqual(cfg.ctx_cap, 32000)
        self.assertEqual(cfg.sampling, {"off": [0.7, 0.8, 20], "on": [0.6, 0.95, 20]})
        self.assertEqual(cfg.read_layers, [0.5, 0.667, 0.833])
        self.assertEqual(cfg.steer_layer, 0.667)
        self.assertEqual(cfg.read_points, ["decision", "evidence", "prebranch"])
        self.assertEqual(cfg.out_dir, "/content/drive/MyDrive/realenv_v6b_out/")
        self.assertIsNone(cfg.source_dir)
        self.assertEqual(cfg.run_hours, 11.0)
        self.assertEqual(cfg.gpu_frac, 0.95)
        self.assertEqual(cfg.seed, 0)

    def test_v6c_matches_notebook(self):
        cfg = load_config(V6C)
        self.assertEqual(cfg.model, "Qwen/Qwen3-8B")
        self.assertEqual(
            cfg.stages, ["steer_prompt_off", "steer_branch_off", "steer_prompt_on", "steer_branch_on"]
        )
        self.assertEqual(cfg.prompt_conds, V6C_CONDS)
        self.assertEqual(cfg.branch_conds, V6C_CONDS)
        self.assertEqual(cfg.prompt_reps, {"off": 2, "on": 1})
        self.assertEqual(cfg.branch_reps, 2)
        self.assertEqual(cfg.steer_tasks, "all")
        self.assertEqual(cfg.branch_kinds, ["R_not_done"])
        self.assertEqual(cfg.state_per, "run")
        self.assertEqual(cfg.untouched_reps, 2)
        self.assertEqual(cfg.cont_cmds, 6)
        self.assertEqual(cfg.run_cmds, 20)
        self.assertEqual(cfg.out_dir, "/content/drive/MyDrive/realenv_v6c_out/")
        self.assertEqual(cfg.source_dir, "/content/drive/MyDrive/realenv_v6b_out/")
        self.assertEqual(cfg.run_hours, 11.0)
        self.assertEqual(cfg.gpu_frac, 0.95)


class ParseCondTest(unittest.TestCase):
    def test_parse_cond(self):
        self.assertEqual(parse_cond("d+4"), ("d", 1.0, 4.0))
        self.assertEqual(parse_cond("rand1-4"), ("rand1", -1.0, 4.0))
        self.assertEqual(parse_cond("old+"), ("old", 1.0, 2.0))
        self.assertEqual(parse_cond("none"), (None, 0.0, 0.0))

    def test_parse_cond_more_names(self):
        self.assertEqual(parse_cond("d_W+"), ("d_W", 1.0, 2.0))
        self.assertEqual(parse_cond("rand12-4"), ("rand12", -1.0, 4.0))
        self.assertEqual(parse_cond("colmatch+4"), ("colmatch", 1.0, 4.0))
        self.assertEqual(parse_cond("d+2.5"), ("d", 1.0, 2.5))

    def test_parse_cond_rejects_bad_strings(self):
        for bad in ("", "d", "+4", "d++", "d+4x", "d +4", "d-W+", "d+4.", None, 4):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    parse_cond(bad)


class ValidationTest(unittest.TestCase):
    def test_unchanged_copy_loads(self):
        # Control for the tests below: the rewritten copy itself is valid, so each failure comes from the change.
        self.assertEqual(config_hash(load_config(v6b_with())), config_hash(load_config(V6B)))

    def test_unknown_yaml_key_raises(self):
        with self.assertRaisesRegex(ValueError, "unknown YAML key.*run_cmd"):
            load_config(v6b_with(run_cmd=20))

    def test_unknown_override_raises(self):
        with self.assertRaisesRegex(ValueError, "unknown override.*modle"):
            load_config(V6B, modle="Qwen/Qwen3-4B")

    def test_bad_condition_raises(self):
        with self.assertRaisesRegex(ValueError, "bad condition 'd\\+4x'"):
            load_config(v6b_with(prompt_conds=["none", "d+4x"]))
        with self.assertRaisesRegex(ValueError, "bad condition 'd'"):
            load_config(V6B, branch_conds=["d"])

    def test_bad_state_per_raises(self):
        with self.assertRaisesRegex(ValueError, "state_per"):
            load_config(v6b_with(state_per="tasks"))
        with self.assertRaisesRegex(ValueError, "state_per"):
            load_config(V6B, state_per="every")

    def test_bad_steer_tasks_raises(self):
        with self.assertRaisesRegex(ValueError, "steer_tasks"):
            load_config(v6b_with(steer_tasks="ready"))
        with self.assertRaisesRegex(ValueError, "steer_tasks"):
            load_config(V6B, steer_tasks="some")

    def test_mode_dicts_need_off_and_on(self):
        with self.assertRaisesRegex(ValueError, "prompt_reps"):
            load_config(V6B, prompt_reps={"off": 1})
        # Unquoted on/off keys are booleans in YAML 1.1; they must not pass as modes.
        with open(V6B) as f:
            text = f.read()
        text = text.replace('"on": 12288', "on: 12288").replace('"off": 2048', "off: 2048")
        self.assertIn("on: 12288", text)
        with self.assertRaisesRegex(ValueError, "turn_cap"):
            load_config(write_yaml_text(text))

    def test_missing_field_raises(self):
        with open(V6B) as f:
            data = yaml.safe_load(f)
        del data["model"]
        with self.assertRaisesRegex(ValueError, "missing.*model"):
            load_config(write_yaml_text(yaml.safe_dump(data)))

    def test_not_a_mapping_raises(self):
        with self.assertRaisesRegex(ValueError, "mapping"):
            load_config(write_yaml_text("- just\n- a list\n"))


class HashTest(unittest.TestCase):
    def test_hash_stable(self):
        self.assertEqual(config_hash(load_config(V6B)), config_hash(load_config(V6B)))
        self.assertNotEqual(config_hash(load_config(V6B)), config_hash(load_config(V6B, run_cmds=21)))

    def test_hash_ignores_out_dir_and_run_hours(self):
        base = config_hash(load_config(V6B))
        self.assertEqual(base, config_hash(load_config(V6B, out_dir="/tmp/elsewhere/", run_hours=2)))
        self.assertNotEqual(base, config_hash(load_config(V6B, seed=1)))
        self.assertNotEqual(base, config_hash(load_config(V6C)))

    def test_hash_same_for_int_and_float(self):
        self.assertEqual(
            config_hash(load_config(V6B, steer_layer=1)), config_hash(load_config(V6B, steer_layer=1.0))
        )

    def test_hash_is_sha256_hex(self):
        digest = config_hash(load_config(V6B))
        self.assertEqual(len(digest), 64)
        int(digest, 16)


class OverrideTest(unittest.TestCase):
    def test_override(self):
        p = V6B
        self.assertEqual(load_config(p, model="Qwen/Qwen3-4B").model, "Qwen/Qwen3-4B")


if __name__ == "__main__":
    unittest.main()
