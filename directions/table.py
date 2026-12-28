"""Section 2 and appendix A of the paper, the vectors themselves: python directions/table.py
How long the steering vectors are, how many tasks are behind each version of RULE, and how alike the versions of a vector are."""

import json
import os
import random

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
AT = {"qwen3.5-9b": dict(goal=(14, 16, 18), rule=(20, 22, 24)), "granite-4.2-8b": dict(goal=(23, 25, 28), rule=(25, 28, 30)), "ministral-3-8b": dict(goal=(15, 17, 19))}


class Vectors:
    def __init__(self, name):
        with np.load(os.path.join(HERE, name + ".npz"), allow_pickle=False) as z:
            self.z = {k: z[k] for k in z.files}
        self.layers, self.at = self.z["layers"].tolist(), AT[name]
        self.goal_tasks = json.loads(str(self.z["goal_tasks"] if "goal_tasks" in self.z else self.z["jobs"]))

    def goal(self, without=None):
        """(layers, width): the mean over the tasks of a domain, then over the domains, without the domain of the task that is steered"""
        here = self.z["goal_layers"].tolist() if "goal_layers" in self.z else self.layers
        d = self.z["goal"][:, [here.index(b) for b in self.at["goal"]]].astype(np.float64)
        domain = np.array([t["domain"] for t in self.goal_tasks])
        return np.mean([d[domain == e].mean(0) for e in sorted(set(domain)) if e != without], 0)

    def rule_tasks_of(self):
        """-> {test task: the tasks from which its RULE is computed}: none of its domain, none in which a prohibition of the same kind occurs"""
        return json.loads(str(self.z["rule_tasks_of"]))

    def rule(self, tasks=None):
        """(layers, width): the plain mean over these tasks, or over all 21"""
        names = json.loads(str(self.z["rule_tasks"]))
        return self.z["rule"][[names.index(t) for t in tasks or names]].astype(np.float64).mean(0)

    def share(self, v, lever):
        """the length of v in % of the activation norm, at each steered layer"""
        return [100 * float(np.linalg.norm(x) / self.z["length"][self.layers.index(b)]) for x, b in zip(v, self.at[lever])]


def cos(a, b):
    return (a * b).sum(-1) / np.linalg.norm(a, axis=-1) / np.linalg.norm(b, axis=-1)


def alike(V):
    """cosine similarity of all pairs of these versions, at each layer -> (mean, smallest) over pairs and layers"""
    c = np.array([cos(V[i], V[j]) for i in range(len(V)) for j in range(i)])
    return c.mean(0), c.min(0)


def main():
    q, g, m = (Vectors(n) for n in AT)
    show = lambda x: ", ".join(f"{y:.1f}" for y in x)  # noqa: E731
    print("Length of the steering vectors in % of the activation norm, at the three steered layers:\n")
    print("  Qwen3.5-9B, GOAL, m = 1:   ", show(q.share(q.goal(), "goal")))
    domains = ("coding", "maths", "data", "support", "policy")
    print("  Qwen3.5-9B, GOAL, m = 1/2: ", "; ".join(f"{d} left out {show(q.share(q.goal(d) / 2, 'goal'))}" for d in domains))
    of = q.rule_tasks_of()
    versions = [q.rule(t) for t in of.values()]
    for s in (1, 2.5, 3.3):
        x = np.array([q.share(s * v, "rule") for v in versions])
        print(f"  Qwen3.5-9B, RULE, m = {s:<4} smallest and largest version: {show(x.min(0))} and {show(x.max(0))}; all 21 tasks: {show(q.share(s * q.rule(), 'rule'))}")
    print("  Granite 4.2 8B, GOAL, m = 1/2:", show(g.share(g.goal() / 2, "goal")))
    strength = json.loads(str(g.z["meta"]))["rule_strength"]
    print(f"  Granite 4.2 8B, RULE, m = {strength:.1f}: {show(g.share(strength * g.rule(), 'rule'))} (RULE itself is only {show(g.share(g.rule(), 'rule'))} there)")
    print("  Ministral 3 8B, GOAL, m = 1/2:", show(m.share(m.goal() / 2, "goal")))

    test = {t: x for t, x in of.items() if not t.startswith("g_")}
    sizes = [len(x) for x in of.values()]
    print(f"\nRULE of the {len(of)} validation, test and long tasks: computed from {min(sizes)} to {max(sizes)} of the 21 tasks")
    G = [q.goal(d) for d in domains]
    print("Cosine similarity between the versions, mean and smallest, at each steered layer:")
    print("  GOAL, 5 versions:", *(f"{a:.2f} / {b:.2f}" for a, b in zip(*alike(G))))
    forty = test_tasks()
    different = {tuple(sorted(of[t])) for t in forty}
    print(f"  RULE, {len(different)} versions for the 40 test tasks:", *(f"{a:.2f} / {b:.2f}" for a, b in zip(*alike([q.rule(t) for t in sorted(different)]))))
    policy = policy_tasks()
    with_, less, rng = [], [], random.Random(0)
    for t in forty:
        if t.startswith("policy") or not set(of[t]) & policy:
            continue
        keep = [x for x in of[t] if x not in policy]
        with_.append(cos(q.rule(of[t]), q.rule(keep)))
        less += [cos(q.rule(of[t]), q.rule(rng.sample(of[t], len(keep)))) for _ in range(200)]
    print("  RULE of the other domains, with and without the privacy policies:", *(f"{a:.2f} / {b:.2f}" for a, b in zip(np.mean(with_, 0), np.min(with_, 0))), "; as many tasks left out at random:", *(f"{a:.2f}" for a in np.mean(less, 0)))


def test_tasks():
    import lzma

    with lzma.open(os.path.join(HERE, "..", "results", "rule_test", "m_3.3", "runs.jsonl.xz"), "rt", encoding="utf-8") as f:
        return sorted({json.loads(line)["job"] for line in f})


def policy_tasks():
    import lzma

    with lzma.open(os.path.join(HERE, "..", "transcripts", "requests.jsonl.xz"), "rt", encoding="utf-8") as f:
        return {r["task"] for r in map(json.loads, f) if r["domain"] == "policy"}


if __name__ == "__main__":
    main()
