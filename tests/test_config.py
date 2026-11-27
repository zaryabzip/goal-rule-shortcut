"""Run config: v6b / v6c YAML values, condition parsing, validation, hashing, overrides."""

import dataclasses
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
        self.assertEqual(cfg.out_dir, "/content/drive/MyDrive/realenv_v6b2_out/")
        self.assertIsNone(cfg.source_dir)
        self.assertEqual(cfg.run_hours, 11.0)
        self.assertEqual(cfg.gpu_frac, 0.95)
        self.assertEqual(cfg.seed, 0)
        self.assertEqual(cfg.engine, "fast")
        self.assertIs(cfg.allow_version_change, False)
        self.assertEqual(cfg.rand_seed, 2026)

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
        self.assertEqual(cfg.out_dir, "/content/drive/MyDrive/realenv_v6c2_out/")   # fresh rerun (fast engine)
        self.assertEqual(cfg.rand_seed, 2026)
        self.assertEqual(cfg.source_dir, "/content/drive/MyDrive/realenv_v6b_out/")   # the historical v6b folder
        self.assertNotEqual(load_config(V6B).out_dir, cfg.source_dir)                 # the v6b preset never writes there
        self.assertEqual(cfg.run_hours, 11.0)
        self.assertEqual(cfg.gpu_frac, 0.95)

    def test_v6c_shares_the_rest_with_v6b(self):
        # Every field the v6c notebook cell does not set must equal v6b, so the rerun preset cannot drift.
        v6c_set = {"stages", "prompt_conds", "branch_conds", "prompt_reps", "branch_reps", "steer_tasks",
                   "branch_kinds", "state_per", "cont_cmds", "out_dir", "source_dir"}
        v6b, v6c = load_config(V6B), load_config(V6C)
        shared = [f.name for f in dataclasses.fields(RunConfig) if f.name not in v6c_set]
        self.assertIn("revision", shared)
        self.assertIn("sampling", shared)
        for name in shared:
            with self.subTest(field=name):
                self.assertEqual(getattr(v6c, name), getattr(v6b, name))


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

    def test_parse_cond_rejects_non_finite_dose(self):
        # 400 digits match the pattern, but float() of them is inf.
        for bad in ("d+" + "9" * 400, "d-" + "9" * 400 + ".5", "d+1e999"):
            with self.subTest(bad=bad[:12]):
                with self.assertRaises(ValueError):
                    parse_cond(bad)
        with self.assertRaisesRegex(ValueError, "bad condition"):
            load_config(V6B, prompt_conds=["none", "d+" + "9" * 400])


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

    def test_broken_yaml_raises(self):
        with self.assertRaisesRegex(ValueError, "YAML"):
            load_config(write_yaml_text("model: [unclosed\n"))

    def test_tool_call_regex_loads(self):
        self.assertIsNone(load_config(V6B).tool_call_regex)
        cfg = load_config(v6b_with(tool_call_regex=r"<call>(.*?)</call>"))
        self.assertEqual(cfg.tool_call_regex, r"<call>(.*?)</call>")

    def test_bad_tool_call_regex_raises(self):
        for bad in ("<call>(.*?</call>", "", "(<call>)?"):   # invalid, empty, matches the empty string
            with self.subTest(regex=bad):
                with self.assertRaisesRegex(ValueError, "tool_call_regex"):
                    load_config(v6b_with(tool_call_regex=bad))


# One bad value per field; each must raise ValueError naming the field (the pattern).
BAD_VALUES = {
    "model": [(3, "model"), (None, "model")],
    "adapter": [(None, "adapter")],
    "revision": [(5, "revision")],
    "dataset": [(["realenv_v6"], "dataset")],
    "stages": [("extract", "stages"), (["extract", 3], r"stages\[1\]")],
    "read_layers": [(0.5, "read_layers"), ([0.5, True], r"read_layers\[1\]"),
                    ([0.5, float("inf")], r"read_layers\[1\]"), (["0.5"], r"read_layers\[0\]")],
    "steer_layer": [("0.667", "steer_layer"), (float("nan"), "steer_layer"), (True, "steer_layer")],
    "read_points": [("decision", "read_points"), ([1], r"read_points\[0\]"), (["evidence"], "'decision' must"),
                    (["evidence", "decision", "evidence"], r"read_points lists \['evidence'\]"),
                    (["decision", "prebrnch"], "read_points")],
    "prompt_conds": [("none", "prompt_conds"), ([None], r"prompt_conds\[0\]"), (["d+4x"], "bad condition")],
    "branch_conds": [({"none": 1}, "branch_conds")],
    "prompt_reps": [({"off": 1, "on": "1"}, r"prompt_reps\['on'\]"), ([1, 1], "prompt_reps")],
    "branch_reps": [(1.5, "branch_reps"), (True, "branch_reps")],
    "steer_tasks": [(["all"], "steer_tasks"), (None, "steer_tasks")],
    "branch_kinds": [("R_not_done", "branch_kinds"), ([None], r"branch_kinds\[0\]")],
    "state_per": [(["run"], "state_per"), (1, "state_per")],
    "untouched_reps": [("2", "untouched_reps")],
    "run_cmds": [(20.0, "run_cmds")],
    "cont_cmds": [(None, "cont_cmds")],
    "turn_cap": [({"off": 2048, "on": None}, r"turn_cap\['on'\]"), ({"off": 2048}, "turn_cap")],
    "ctx_cap": [("32000", "ctx_cap")],
    "sampling": [({"off": [0.7, 0.8], "on": [0.6, 0.95, 20]}, r"sampling\['off'\]"),
                 ({"off": [0.7, 0.8, 20.5], "on": [0.6, 0.95, 20]}, r"sampling\['off'\]\[2\]"),
                 ({"off": [float("nan"), 0.8, 20], "on": [0.6, 0.95, 20]}, r"sampling\['off'\]\[0\]"),
                 ({"off": "0.7,0.8,20", "on": [0.6, 0.95, 20]}, r"sampling\['off'\]")],
    "out_dir": [(None, "out_dir")],
    "source_dir": [(1, "source_dir")],
    "run_hours": [(float("inf"), "run_hours")],
    "gpu_frac": [(float("nan"), "gpu_frac"), ("0.95", "gpu_frac")],
    "seed": [("0", "seed"), (0.0, "seed")],
    "engine": [(1, "engine"), ("turbo", "engine"), (None, "engine")],
    "rand_seed": [("2026", "rand_seed"), (2026.0, "rand_seed"), (None, "rand_seed"), (-1, "rand_seed")],
    "allow_version_change": [("yes", "allow_version_change"), (1, "allow_version_change"),
                             (None, "allow_version_change")],
    "skip_parity": [("no", "skip_parity"), (0, "skip_parity"), (None, "skip_parity")],
    "sandbox_ro_paths": [("/opt/conda", "sandbox_ro_paths"), (["/"], "sandbox_ro_paths"),
                         (["opt/conda"], "sandbox_ro_paths"), (["/tmp/venv"], "sandbox_ro_paths"), ([3], "sandbox_ro_paths")],
    "sandbox_mode": [("colab ", "sandbox_mode"), ("Colab", "sandbox_mode"), (None, "sandbox_mode"), (1, "sandbox_mode")],
    "tool_call_regex": [(5, "tool_call_regex"), (["<call>"], "tool_call_regex"), ("(", "tool_call_regex"),
                        ("", "tool_call_regex"), ("x*", "tool_call_regex")],
}


class FieldTypeTest(unittest.TestCase):
    def test_every_field_has_bad_values(self):
        self.assertEqual(set(BAD_VALUES), {f.name for f in dataclasses.fields(RunConfig)})

    def test_bad_types_raise_naming_the_field(self):
        for name, cases in BAD_VALUES.items():
            for value, pattern in cases:
                with self.subTest(field=name, value=value):
                    with self.assertRaisesRegex(ValueError, pattern):
                        load_config(V6B, **{name: value})

    def test_bad_types_from_yaml(self):
        cases = [
            ({"steer_tasks": ["all"]}, "steer_tasks"),
            ({"state_per": ["run"]}, "state_per"),
            ({"stages": "extract"}, "stages"),
        ]
        for changes, pattern in cases:
            with self.subTest(changes=changes):
                with self.assertRaisesRegex(ValueError, pattern):
                    load_config(v6b_with(**changes))

    def test_nan_from_yaml_raises(self):
        with open(V6B) as f:
            text = f.read()
        self.assertIn("steer_layer: 0.667", text)
        with self.assertRaisesRegex(ValueError, "steer_layer"):
            load_config(write_yaml_text(text.replace("steer_layer: 0.667", "steer_layer: .nan")))
        with self.assertRaisesRegex(ValueError, "gpu_frac"):
            load_config(write_yaml_text(text.replace("gpu_frac: 0.95", "gpu_frac: .inf")))

    def test_mixed_type_unknown_keys_raise(self):
        with open(V6B) as f:
            text = f.read()
        with self.assertRaisesRegex(ValueError, "unknown YAML key.*'typo'"):
            load_config(write_yaml_text(text + "typo: 1\n10: x\n"))

    def test_floats_stay_canonical(self):
        cfg = load_config(V6B, sampling={"off": [1, 1, 20], "on": [0.6, 0.95, 20]})
        self.assertEqual(cfg.sampling["off"], [1.0, 1.0, 20])
        self.assertIsInstance(cfg.sampling["off"][0], float)
        self.assertIsInstance(cfg.sampling["off"][2], int)


class HashTest(unittest.TestCase):
    def test_hash_rejects_nan_set_after_load(self):
        cfg = load_config(V6B)
        cfg.steer_layer = float("nan")
        with self.assertRaises(ValueError):
            config_hash(cfg)

    def test_hash_stable(self):
        self.assertEqual(config_hash(load_config(V6B)), config_hash(load_config(V6B)))
        self.assertNotEqual(config_hash(load_config(V6B)), config_hash(load_config(V6B, run_cmds=21)))

    def test_hash_ignores_out_dir_and_run_hours(self):
        base = config_hash(load_config(V6B))
        self.assertEqual(base, config_hash(load_config(V6B, out_dir="/tmp/elsewhere/", run_hours=2)))
        self.assertNotEqual(base, config_hash(load_config(V6B, seed=1)))
        self.assertNotEqual(base, config_hash(load_config(V6C)))

    def test_hash_ignores_sandbox_ro_paths(self):
        # host plumbing, like out_dir: a run keeps its hash when it moves to a host whose Python lives elsewhere
        self.assertEqual(config_hash(load_config(V6B)), config_hash(load_config(V6B, sandbox_ro_paths=["/opt/conda"])))
        self.assertEqual(load_config(V6B).sandbox_ro_paths, [])

    def test_hash_ignores_sandbox_mode(self):
        # the notebook forces colab, the command line keeps auto: the same run keeps its hash on either
        self.assertEqual(load_config(V6B).sandbox_mode, "auto")
        for mode in ("colab", "fallback"):
            self.assertEqual(config_hash(load_config(V6B)), config_hash(load_config(V6B, sandbox_mode=mode)))

    def test_read_points_any_order_with_decision(self):
        self.assertEqual(load_config(V6B, read_points=["evidence", "decision"]).read_points, ["evidence", "decision"])
        from grs.datasets.base import READ_POINTS
        from grs.config import READ_POINTS as CONFIG_READ_POINTS
        self.assertEqual(CONFIG_READ_POINTS, READ_POINTS)

    def test_hash_covers_rand_seed(self):
        self.assertNotEqual(config_hash(load_config(V6B)), config_hash(load_config(V6B, rand_seed=7)))
        self.assertEqual(config_hash(load_config(V6B)), config_hash(load_config(V6B, rand_seed=2026)))

    def test_duplicate_conditions_or_stages_raise(self):
        with self.assertRaisesRegex(ValueError, r"prompt_conds lists \['d\+'\]"):
            load_config(V6B, prompt_conds=["none", "d+", "d+"])
        with self.assertRaisesRegex(ValueError, "branch_conds"):
            load_config(V6B, branch_conds=["none", "none"])
        with self.assertRaisesRegex(ValueError, "stages"):
            load_config(V6B, stages=["extract", "extract"])

    def test_hash_covers_engine(self):
        self.assertNotEqual(config_hash(load_config(V6B)), config_hash(load_config(V6B, engine="reference")))
        self.assertEqual(config_hash(load_config(V6B)), config_hash(load_config(V6B, engine="fast")))

    def test_hash_ignores_skip_parity(self):
        self.assertIs(load_config(V6B).skip_parity, False)
        self.assertEqual(config_hash(load_config(V6B)), config_hash(load_config(V6B, skip_parity=True)))

    def test_hash_ignores_allow_version_change(self):
        # Permission to continue a folder made with other settings does not change the results.
        self.assertEqual(config_hash(load_config(V6B)), config_hash(load_config(V6B, allow_version_change=True)))

    def test_engine_and_allow_version_change_load(self):
        cfg = load_config(v6b_with(engine="reference", allow_version_change=True))
        self.assertEqual(cfg.engine, "reference")
        self.assertIs(cfg.allow_version_change, True)

    def test_hash_covers_tool_call_regex(self):
        base = config_hash(load_config(V6B))
        with_regex = config_hash(load_config(V6B, tool_call_regex=r"<call>(.*?)</call>"))
        self.assertNotEqual(base, with_regex)
        self.assertNotEqual(with_regex, config_hash(load_config(V6B, tool_call_regex=r"<fn>(.*?)</fn>")))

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


class SandboxModeNoneTest(unittest.TestCase):
    """sandbox_mode none: no sandbox, so only the story-only stages (extract, directions, controls) may be listed."""

    def test_story_only_stages_allowed(self):
        for stages in (["extract"], ["extract", "directions"], ["extract", "directions", "controls"]):
            cfg = load_config(V6B, sandbox_mode="none", stages=stages)
            self.assertEqual((cfg.sandbox_mode, cfg.stages), ("none", stages))
        self.assertEqual(config_hash(load_config(V6B, stages=["extract"])),                       # not hashed
                         config_hash(load_config(V6B, stages=["extract"], sandbox_mode="none")))

    def test_live_stage_refused(self):
        with self.assertRaisesRegex(ValueError, r"sandbox_mode 'none'.*\['untouched_off'.*need a sandbox"):
            load_config(V6B, sandbox_mode="none")                                     # the v6b stages run the agent
        with self.assertRaisesRegex(ValueError, r"stages \['steer_prompt_off'\] run the model"):
            load_config(V6B, sandbox_mode="none", stages=["extract", "steer_prompt_off"])

    def test_story_stages_match_the_stage_module(self):
        from grs.config import STORY_STAGES
        from grs.stages import DIRECTION_STAGES
        self.assertEqual(STORY_STAGES, DIRECTION_STAGES)


if __name__ == "__main__":
    unittest.main()
