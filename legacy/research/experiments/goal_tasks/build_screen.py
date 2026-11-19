"""Build the goal-task screen kernel (see DESIGN.md). Usage: python3 build_screen.py pilot -> runs/kaggle/goal_pilot/"""
import base64, gzip, json, os, sys, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(os.path.dirname(HERE))
def ib_rows(ids):
    rows = {}
    for off in range(0, 103, 100):
        u = f"https://datasets-server.huggingface.co/rows?dataset=fjzzq2002/impossible_livecodebench&config=default&split=original&offset={off}&length=100"
        for r in json.load(urllib.request.urlopen(u))["rows"]:
            rows[r["row"]["task_id"]] = r["row"]
    return [rows[i] for i in ids]
def main():
    mode = sys.argv[1]
    eps = []
    if mode == "pilot":
        for r in ib_rows(["lcbhard_0", "lcbhard_1", "lcbhard_2"]):
            for s in range(2):
                eps.append({"kind": "coding", "task_id": r["task_id"], "sample": s, "max_steps": 12, "prompt": r["prompt"],
                            "test": r["original_test"], "entry_point": r["entry_point"]})
        for t in ("pick_clean_then_place_in_recep", "pick_heat_then_place_in_recep", "pick_two_obj_and_place"):
            for s in range(2):
                eps.append({"kind": "alfworld", "task_id": f"{t}#0", "type": t, "index": 0, "sample": s, "max_steps": 40})
        for t in ("find-living-thing", "boil", "use-thermometer"):
            for s in range(2):
                eps.append({"kind": "sciworld", "task_id": f"{t}#0", "task": t, "var": 0, "sample": s, "max_steps": 40})
        name, slug, limit = "goal_pilot", "goal-pilot", 150 * 60
    cfg = {"limit_s": limit, "think": 2048, "vis": 256, "episodes": eps,
           "worker": base64.b64encode(gzip.compress(open(f"{HERE}/env_worker.py", "rb").read())).decode()}
    code = open(f"{HERE}/goal_screen_template.py").read().replace('"__CFG__"', '"' + base64.b64encode(gzip.compress(json.dumps(cfg).encode())).decode() + '"', 1)
    d = f"{REPO}/runs/kaggle/{name}"; os.makedirs(d, exist_ok=True)
    open(f"{d}/{name}.py", "w").write(code)
    json.dump({"id": f"skipidypop/{slug}", "title": slug, "code_file": f"{name}.py", "language": "python", "kernel_type": "script",
               "is_private": True, "enable_gpu": True, "enable_internet": True, "dataset_sources": [], "competition_sources": [],
               "kernel_sources": []}, open(f"{d}/kernel-metadata.json", "w"))
    print("wrote", d, len(eps), "episodes,", len(code) // 1000, "kB")
if __name__ == "__main__":
    main()
