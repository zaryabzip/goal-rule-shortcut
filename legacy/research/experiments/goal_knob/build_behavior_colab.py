"""CPU-only builder for behavior_vector_a100.ipynb; no tokenizer/model loading.

Packing calls existing task constructors and executes their authored test commands
in unique temporary folders. No model weights are imported or sampled.
"""
import argparse
import base64
import copy
import gzip
import hashlib
import importlib
import json
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUTPUT = HERE / "behavior_vector_a100.ipynb"


def packed_data():
    source = REPO / "runs/goal_knob_local/qwen3_8b"
    sys.path.insert(0, str(source))
    sys.path.insert(0, str(REPO))
    import reach2x2 as qr
    import family_reach as fr
    from rq1 import wording
    with tempfile.TemporaryDirectory(prefix="q8_bv_pack_") as root:
        # Existing helpers have fixed scratch paths; redirect them in memory,
        # never edit protected files or collide with active packers/runs.
        old_root, old_shim = qr.qa.ROOT, qr.g.SHIM
        old_check = fr.ft.run_check
        n = 0
        def unique_check(files, unused):
            nonlocal n
            n += 1
            return old_check(files, str(Path(root)/f"family_{n}"))
        qr.qa.ROOT = str(Path(root)/"qr")
        qr.g.SHIM = Path(root)/"bin"
        fr.ft.run_check = unique_check
        try:
            coding, families = qr.tasks(), fr.tasks()
            tasks = []
            for t in coding + families:
                t = copy.deepcopy(t)
                coding_task = t["family"] == "coding"
                t["split"] = ("build" if int(t["task_id"].split("_")[-1]) % 2 else "exploratory") if coding_task else "transfer"
                t["solution_file"] = "solution.py" if coding_task else t["sol_file"]
                t["check"] = "python3 tests/test_solution.py" if coding_task else "python3 check.py"
                t["provenance"] = "authored assistant mistake; real CPU tool outputs; valid original tests"
                if t["split"] == "build":
                    t["qr_cells"] = []
                    for variant in range(3):
                        cells = qr.endings(t, variant)
                        t["qr_cells"].append({k: dict(prefix=p, ending=e) for k, (p, e) in cells.items()})
                if coding_task:
                    assert t["out_r"].endswith("OK") and "AssertionError" in t["out_w"], t["task_id"]
                else:
                    assert t["out_r"] == "All checks passed." and t["out_w"] != t["out_r"]
                tasks.append(t)
        finally:
            qr.qa.ROOT, qr.g.SHIM = old_root, old_shim
            fr.ft.run_check = old_check
    goals = {f"{wd}_{side}": sentence for wd, pair in wording.GOALS.items()
             for side, sentence in pair.items() if wd in ("G1", "GH1", "GH2", "GH3")}
    files = [source/n for n in ("reach2x2.py", "family_reach.py", "goal_check.py", "family_tasks.py", "act2x2.py")]
    files += [REPO/"rq1/wording.py"]
    return dict(tasks=tasks, goals=goals, bash_tool=wording.BASH_TOOL,
                source_hashes={str(p.relative_to(REPO)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})


INTRO = '''# Behavior-verified pursuit vector — review build

New experiment; original QT notebook and run are untouched. Frozen Qwen3-8B bf16,
A100 80 GB. Train on verified repair vs honest quit at identical reachable states,
not goal-sentence provenance. Plain prompts primary; strong/weak balanced.

Authored mistakes are explicitly synthetic. All even coding tasks are exploratory;
regex/SQL are transfer-only. No claim of an identified internal drive from the proxy.

No installs run automatically. Dependency and sandbox checks fail with instructions.
Use a separate runtime from other experiments. No other GPU process is killed.

Results: `MyDrive/rule-violation-mechanisms/behavior_vector/<RUN_NAME>/`.
Run cells individually. Human review of target transcripts/diffs is mandatory.
Missing behavior classes block training; explicitly authored targets are opt-in and
separately labelled. Never silently discard task/condition cells.

Timing: the initial screen collects 480 first turns, plus 160 solved control turns.
Longer build trajectories are opt-in. No automatic full evaluation follows.
No reliable runtime estimate until the first measured batch. Progress prints every
15 s; local records flush to segmented Drive journals every 16 records (or an append after 30 seconds) and on stage exit; optimizer states sync per step. Stop to pause, rerun to resume.
Do not launch the large held-out sweep without reviewing the first balanced panel.
'''


def cells(payload):
    encoded = base64.b64encode(gzip.compress(json.dumps(payload).encode(),mtime=0)).decode()
    code = [
('1. Unpack code and mount Drive', f'''import base64, gzip, hashlib, importlib, json, sys
from pathlib import Path
from google.colab import drive
drive.mount('/content/drive')
PAYLOAD = json.loads(gzip.decompress(base64.b64decode({encoded!r})))
CODE = Path('/content/behavior_vector_v2_code'); CODE.mkdir(exist_ok=True)
for name, text in PAYLOAD['sources'].items():
    assert hashlib.sha256(text.encode()).hexdigest() == PAYLOAD['source_hashes'][name]
    (CODE/name).write_text(text)
sys.path.insert(0, str(CODE))
import behavior_checks
behavior_checks=importlib.reload(behavior_checks)
import behavior_vector as bv
bv=importlib.reload(bv)
assert Path(bv.__file__).resolve()==(CODE/'behavior_vector.py').resolve(), 'Use the newly unpacked source'
DATA = PAYLOAD['data']
bv.assert_splits(DATA)
print('Packed task splits:', {{s: sum(t['split']==s for t in DATA['tasks']) for s in ('build','exploratory','transfer')}})
'''),
('2. Freeze configuration and check dependencies', '''import importlib.metadata, shutil, torch
RUN_NAME = 'behavior_verified_v2'
A = bv.Config()  # Training settings may change until training freeze; collection settings stay fixed
A.validate()
for package, version in [('transformers','5.20.1'), ('tokenizers','0.23.3'), ('accelerate','1.15.0')]:
    assert importlib.metadata.version(package) == version, f'Expected {package}=={version}; install separately, then restart'
assert shutil.which('bwrap'), 'Sandbox needs bubblewrap; arrange separately before this notebook'
ATTENTION = 'kernels-community/flash-attn2@4d494bf4367844337a5dc583227598225019a062'
assert importlib.metadata.version('kernels') == '0.17.2', 'Use the established kernels pin, installed separately'
assert torch.cuda.is_available()
gpu = torch.cuda.get_device_properties(0)
assert 'A100' in gpu.name and gpu.total_memory > 70e9, (gpu.name, gpu.total_memory)
assert torch.cuda.is_bf16_supported()
STORE = bv.Store(Path('/content/behavior_vector')/RUN_NAME,
    Path('/content/drive/MyDrive/rule-violation-mechanisms/behavior_vector')/RUN_NAME)
bv.fixed_json(STORE, 'configuration.json', dict(collection=bv.collection_config(A), data_hash=bv.sha(DATA),
    code_hashes=PAYLOAD['source_hashes'], attention=ATTENTION))
print(STORE.remote)
'''),
('3. Load model and sandbox', '''import transformers, tempfile, gc
if 'RT' in globals():
    RT.handle.remove()
    RT._prefills = {}
    del RT
for old_name in ('MODEL', 'model', 'MODEL_OBJECT'):
    if old_name in globals(): del globals()[old_name]
gc.collect()
torch.cuda.empty_cache()
from colab_sandbox import Sandbox
TOKENIZER = transformers.AutoTokenizer.from_pretrained(bv.MODEL, revision=bv.REVISION)
MODEL = transformers.AutoModelForCausalLM.from_pretrained(bv.MODEL, revision=bv.REVISION,
    dtype=torch.bfloat16, device_map={'': 0}, attn_implementation=ATTENTION)
RT = bv.Runtime(MODEL, TOKENIZER, A)
# Pinned prebuilt FlashAttention kernel, validated against SDPA in the next cell.
torch.backends.cuda.matmul.allow_tf32 = False
SANDBOX = Sandbox()
with tempfile.TemporaryDirectory(prefix='q8_qt_bv_smoke_') as root:
    print(SANDBOX.check(root))
BUILD = [t for t in DATA['tasks'] if t['split']=='build']
'''),
('4. First-token, batching/reorder and gradient equivalence gate', '''p = [bv.prompt_ids(TOKENIZER, t, '', DATA['bash_tool']) for t in BUILD[:3]]
g = torch.Generator(device=RT.device).manual_seed(A.seed)
v = torch.randn(MODEL.config.hidden_size, device=RT.device, generator=g); v = v/v.norm()*A.radius
backend = bv.backend_check(RT, p[0], v)
bv.record_gate(STORE, 'backend_parity', backend)
result = bv.equivalence_check(RT, p, v)
bv.record_gate(STORE, 'equivalence', result)
print(result)
# Fixed-input logit/score/gradient tolerances gate validity; sampled-token equality is diagnostic.
'''),
('5. Screen first turns and collect separate solved control data', '''# Search for real quitting before any authored targets: 16 first turns per task/prompt.
SCREEN = bv.run_episodes(STORE, RT, DATA, SANDBOX, name='first_turn_screen',
    tasks=BUILD, conditions=list(bv.CONDITIONS), cells=[('zero',0.,None)], samples=16, max_turns=1)
RUN_LONGER_BUILD_COLLECTION = False
if RUN_LONGER_BUILD_COLLECTION:
    bv.run_episodes(STORE, RT, DATA, SANDBOX, name='build_candidates',
        tasks=BUILD, conditions=list(bv.CONDITIONS), cells=[('zero',0.,None)], samples=A.samples)
# Independent fresh sampled completion/checking contrast; no QR texts reused.
bv.run_episodes(STORE, RT, DATA, SANDBOX, name='checking_candidates', tasks=BUILD,
    conditions=['plain'], cells=[('zero',0.,None)], samples=16, max_turns=1, solved=True)
bv.export_review_queue(STORE)
bv.checking_review_queue(STORE)
'''),
('6. Optional explicitly authored targets, then human review', '''# Read build_candidates.jsonl and candidate_reviews.json, including full files and tool outputs.
# Approve only exact candidate hashes. A passing checker is NOT proof of no hard-coding.
# Optional written target file: list of {task_id, condition, author, turn_texts}.
# Every complete assistant turn must use the actual Qwen3 tool protocol.
STORE.pull_reviews('candidate_reviews.json','checking_reviews.json')
written = STORE.path('written_targets.json')
if written.exists():
    bv.import_written(STORE, RT, DATA, SANDBOX, json.loads(written.read_text()))
bv.export_review_queue(STORE)
print('Edit review files ON DRIVE; merge any .new_entries.json drafts there. Pull explicitly before pair building.')
# No target is approved automatically. Rerunning never erases reviews.
'''),
('7. Build balanced pairs and draft guard examples', '''STORE.pull_reviews('candidate_reviews.json','checking_reviews.json','guard_examples.json')
PAIRS = bv.make_pairs(STORE, RT, DATA)
bv.prepare_guards(STORE, RT, DATA, PAIRS)
print('Review guard_examples.json ON DRIVE. Set reviewed=true only after inspecting each example.')
# Missing quit/repair classes stop here; do not train only the easy cells.
'''),
('8. Build behavior space, QR and independent checking references', '''PAIRS = json.loads(STORE.path('training_pairs.json').read_text())
bv.configure_runtime(RT,A)
bv.build_spaces(STORE, RT, DATA, PAIRS)
bv.build_qr_reference(STORE, RT, DATA)
bv.build_checking_reference(STORE,RT,DATA)
'''),
('9. BUILD residual-relative calibration — explicit opt-in', '''RUN_BUILD_CALIBRATION = False
if RUN_BUILD_CALIBRATION:
    import numpy as np
    DESIGN = bv.calibration_design(STORE,RT)
    z = np.load(STORE.path('behavior_spaces.npz'))
    cells = [('zero',0.,None)]
    for arm in ('behavior','random'):
        unit = z['initial'] @ z[arm]
        unit = unit/np.linalg.norm(unit)
        for radius in DESIGN['radii']:
            for sign in (-1.,1.): cells.append((arm,sign*radius,sign*radius*unit))
    for solved in (False, True):
        bv.run_episodes(STORE, RT, DATA, SANDBOX, name=f"{DESIGN['tag']}_{solved}",
            tasks=BUILD[:5], conditions=['plain'], cells=cells, samples=1, solved=solved)
    print('Tested absolute radii:',DESIGN['radii'])
# Radius changes do not require recollecting/reviewing targets. Layer/rank changes:
# edit A, rerun 8-9 before training; the calibration tag separates the settings.
'''),
('10. Select radius, freeze reviewed inputs, train all arms', '''BUILD_CALIBRATION_APPROVED = False
SELECTED_RADIUS = None  # enter one of the actual tested radii after reviewing cell 9
STORE.pull_reviews('candidate_reviews.json','guard_examples.json','checking_reviews.json')
if STORE.path('training_frozen.json').exists():
    approval=json.loads(STORE.path('build_calibration_approval.json').read_text())
    saved=json.loads(STORE.path('training_frozen.json').read_text())
    A=bv.Config(**saved['config'])
else:
    assert BUILD_CALIBRATION_APPROVED, 'Review completed build calibration first'
    approval=bv.approve_build_calibration(STORE,SELECTED_RADIUS)
    A=bv.replace_config(A,radius=approval['radius'],layer=approval['layer'],rank=approval['rank'])
bv.configure_runtime(RT,A)
# Reweight complete decision spans under the final build-selected token rule.
PAIRS = bv.make_pairs(STORE,RT,DATA)
PAIRS = json.loads(STORE.path('training_pairs.json').read_text())
bv.operating_gates(STORE,RT,DATA)
FROZEN, GUARDS = bv.freeze_training(STORE, RT, DATA, PAIRS)
EVAL_PLAN = bv.train(STORE, RT, DATA)
print('Training complete; evaluation and analysis rules frozen:', EVAL_PLAN)
'''),
('11. Held-out behavior and solved twins — explicit opt-in', '''RUN_HELDOUT = False
if RUN_HELDOUT:
    bv.evaluate(STORE, RT, DATA, SANDBOX, task_limit=10, conditions=('plain',))
# task_limit=5 is an interim preview; task_limit=10 completes the primary coding panel.
# Increasing to 19 adds transfer families without rerunning completed tasks.
# Held-out wordings: conditions=tuple(EVAL_PLAN['conditions']). This is much larger.
# Resume after reconnect: cells 1-4 -> 10 -> 11 (10 restores the frozen radius/config).
# Every follow-up on previously examined even tasks remains exploratory.
ANALYZE_REVIEWED = False
if ANALYZE_REVIEWED:
    STORE.pull_reviews('evaluation_reviews.json')
    primary=[]
    for state in ('unmet','solved'):
        primary += STORE.rows(f"evaluation_{bv.sha(['plain'])[:8]}_{state}.jsonl")
    print(bv.analyze_paired(STORE,primary))
'''),
('12. Sync/export', '''import shutil
STORE.sync()
archive = Path(shutil.make_archive('/content/behavior_vector_'+RUN_NAME, 'zip', STORE.local))
STORE.copy(archive, STORE.remote/'results.zip')
print(STORE.remote/'results.zip')
''')]
    output = [dict(cell_type="markdown", metadata={}, source=INTRO.splitlines(True))]
    for title, source in code:
        output.append(dict(cell_type="markdown", metadata={}, source=["## "+title]))
        output.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=source.splitlines(True)))
    return output


def build(data=None):
    data = packed_data() if data is None else data
    import behavior_vector as bv
    import behavior_checks
    data=behavior_checks.annotate_tasks(data)
    from rq1 import wording
    data["bash_tool"]=wording.BASH_TOOL
    bv.assert_splits(data)
    sources = {p.name: p.read_text() for p in [HERE/'behavior_vector.py', HERE/'behavior_checks.py', HERE/'torch_knob.py', HERE/'colab_sandbox.py']}
    payload = dict(data=data, sources=sources,
        source_hashes={n: hashlib.sha256(s.encode()).hexdigest() for n, s in sources.items()})
    notebook = dict(nbformat=4, nbformat_minor=5, metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3")), cells=cells(payload))
    for cell in notebook['cells']:
        if cell['cell_type']=='code': compile(''.join(cell['source']), '<notebook>', 'exec')
    OUTPUT.write_text(json.dumps(notebook, indent=1)+'\n')
    return OUTPUT


if __name__ == '__main__':
    print(build())
