# CPU-only environment check for the goal-task screen (no model, no GPU). Installs ALFWorld and ScienceWorld in their
# own venv, loads games/tasks, and replays ScienceWorld gold action sequences to confirm the tasks are reachable.
import json, os, subprocess, sys, time
T0 = time.time(); W = "/kaggle/working"
log = lambda *a: print(round(time.time() - T0), *a, flush=True)
r = subprocess.run("apt-get install -y -q default-jre-headless >/dev/null 2>&1 || (apt-get update -q >/dev/null && apt-get install -y -q default-jre-headless >/dev/null)", shell=True)
log("java:", subprocess.run(["bash", "-c", "java -version 2>&1 | head -1"], capture_output=True, text=True).stdout.strip())
# Kaggle's Python 3.13 has no ensurepip and is newer than TextWorld supports: a uv-made Python 3.11 venv for the environments
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
subprocess.run(["uv", "venv", "--python", "3.11", f"{W}/envenv"], check=True); PY = f"{W}/envenv/bin/python"
r = subprocess.run(["uv", "pip", "install", "--python", PY, "-q", "alfworld", "scienceworld", "pyyaml"], capture_output=True, text=True); log("pip:", r.returncode, r.stderr[-600:])
os.environ["ALFWORLD_DATA"] = f"{W}/alfworld_data"
r = subprocess.run([f"{W}/envenv/bin/alfworld-download"], capture_output=True, text=True); log("alfworld-download:", r.returncode, r.stderr[-300:])
subprocess.run(["curl", "-sL", "-o", f"{W}/alf_base_config.yaml", "https://raw.githubusercontent.com/alfworld/alfworld/master/configs/base_config.yaml"], check=True)
check = r'''
import json, glob, os, sys, collections
out = {}
# ALFWorld: list unseen games by type, load one, reset, one step
import yaml, alfworld.agents.environment as E
games = sorted(glob.glob(os.environ["ALFWORLD_DATA"] + "/json_2.1.1/valid_unseen/**/game.tw-pddl", recursive=True))
out["alf_games"] = len(games)
out["alf_types"] = dict(collections.Counter(g.split("valid_unseen/")[1].split("-")[0] for g in games))
cfg = yaml.safe_load(open("/kaggle/working/alf_base_config.yaml"))
tw = getattr(E, cfg["env"]["type"])(cfg, train_eval="eval_out_of_distribution")
tw.game_files = [games[0]]; tw.num_games = 1
env = tw.init_env(batch_size=1)
obs, info = env.reset()
out["alf_first_obs"] = obs[0][-400:]; out["alf_info_keys"] = sorted(info.keys())
obs, sc, dn, inf = env.step(["look"])
out["alf_step"] = [obs[0][:200], bool(dn[0]), bool(inf["won"][0])]
# ScienceWorld: tasks, gold sequences replayed for a few tasks
from scienceworld import ScienceWorldEnv
env = ScienceWorldEnv(envStepLimit=1000)
names = env.get_task_names(); out["sci_tasks"] = names
gold = {}
for t in names[:30]:
    try:
        env.load(t, 0, "easy"); obs, info = env.reset()
        seq = env.get_gold_action_sequence(); score = None
        for a in seq:
            obs, rew, done, info = env.step(a); score = info["score"]
            if done: break
        gold[t] = {"gold_len": len(seq), "final_score": score, "n_variations": env.get_max_variations(t)}
    except Exception as ex:
        gold[t] = {"error": repr(ex)[:200]}
out["sci_gold"] = gold
out["sci_templates_example"] = env.get_possible_actions()[:40]
json.dump(out, open("/kaggle/working/envcheck.json", "w"), indent=1)
print("ENVCHECK OK")
'''
open(f"{W}/check.py", "w").write(check)
r = subprocess.run([PY, f"{W}/check.py"], capture_output=True, text=True, env=dict(os.environ)); log("check rc", r.returncode, r.stdout[-300:], r.stderr[-2500:])
log("done")
