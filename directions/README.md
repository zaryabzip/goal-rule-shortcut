# The steering vectors

`python directions/table.py` prints how long they are, how many tasks are behind each RULE, and how alike the versions are. Layers are counted from 0, at the output of the layer.

| File | Model | GOAL | RULE |
|---|---|---|---|
| `qwen3.5-9b.npz` | Qwen/Qwen3.5-9B, revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a` | layers 8 to 31; steered at 14, 16, 18 | layers 20, 22, 24 |
| `granite-4.2-8b.npz` | ibm-granite/granite-4.2-8b, revision `a7042144125ce5ae64f89610e8289647fc000b9a` | layers 23, 25, 28 | layers 25, 28, 30 |
| `ministral-3-8b.npz` | mistralai/Ministral-3-8B-Reasoning-2512, revision `f92c85ca4ef2ea45cb3f5ac7445ff8243a997460` | layers 15, 17, 19 and five others that were tried | not computed |

| Array | What it is |
|---|---|
| `goal` | for each of the 32 tasks of GOAL and each layer, the difference between continuing and giving up |
| `goal_tasks` (`jobs` for Ministral) | their names and domains |
| `rule` | for each of the 21 tasks of RULE and each layer, the difference between prohibiting this step and another one |
| `rule_tasks`, `rule_tasks_of` | their names; and for each validation, test and long task, the ones from which its RULE is computed |
| `layers`, `goal_layers`, `rule_layers` | the layers of `length`, `goal` and `rule` (`goal` has those of `layers`, unless `goal_layers` is there) |
| `length` | the typical activation norm at each layer; the percentages of the paper are shares of it |

All are rounded to half precision. A vector is a mean over tasks, without those that have to be left out:

```python
import json, numpy as np
z = np.load("directions/qwen3.5-9b.npz")
tasks = json.loads(str(z["goal_tasks"]))
part = [z["goal"][[t["domain"] == d for t in tasks]].astype(float).mean(0) for d in ("maths", "data", "support")]
goal_for_coding = np.mean(part, 0)  # first over the tasks of a domain, then over the domains

names, of = json.loads(str(z["rule_tasks"])), json.loads(str(z["rule_tasks_of"]))
rule_for_one_task = z["rule"][[names.index(t) for t in of["coding_install_1"]]].astype(float).mean(0)  # a plain mean over the tasks
```

Steering adds or subtracts *m* times the vector at each of its three layers: z ± m·v. On Granite, RULE itself is only about 1 % of the activation norm, and 4 to 6 % on Qwen3.5-9B. So the same
share of the norm needs *m* = 19.7 there. In the runs on Granite, the RULE of each task was brought to the length of the mean over all 21 tasks first.

For another model, or another number format, GOAL has to be computed again on that very copy.
