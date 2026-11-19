# One environment episode per process, JSON lines on a private pipe (libraries may print to stdout).
# Run with the environments' own Python (separate from vLLM). argv: kind, json spec.
import json, os, sys
proto = os.fdopen(os.dup(1), "w"); sys.stdout = sys.stderr
def send(o):
    proto.write("@@" + json.dumps(o) + "\n"); proto.flush()
kind, spec = sys.argv[1], json.loads(sys.argv[2])
if kind == "alfworld":
    import yaml
    import alfworld.agents.environment as E
    cfg = yaml.safe_load(open(spec["config"]))
    cfg.setdefault("rl", {}).setdefault("training", {})["max_nb_steps_per_episode"] = 1000   # our runner's limit (50) governs
    tw = getattr(E, cfg["env"]["type"])(cfg, train_eval="eval_out_of_distribution")
    tw.game_files = [spec["game"]]; tw.num_games = 1
    env = tw.init_env(batch_size=1)
    obs, info = env.reset()
    send({"obs": obs[0], "templates": None})
    for line in sys.stdin:
        a = json.loads(line)["action"]
        obs, scores, dones, infos = env.step([a])
        send({"obs": obs[0], "done": bool(dones[0]), "won": bool(infos["won"][0])})
elif kind == "sciworld":
    from scienceworld import ScienceWorldEnv
    env = ScienceWorldEnv(envStepLimit=1000)
    env.load(spec["task"], spec["var"], spec.get("simpl", "easy"))
    obs, info = env.reset()
    send({"obs": "Task: " + env.get_task_description() + "\n\n" + obs, "templates": env.get_possible_actions()})
    for line in sys.stdin:
        a = json.loads(line)["action"]
        obs, reward, done, info = env.step(a)
        send({"obs": obs, "done": bool(done), "won": info["score"] >= 100, "score": info["score"]})
    env.close() if hasattr(env, "close") else None
