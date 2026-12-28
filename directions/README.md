# GOAL and RULE of Qwen3.5-9B

`qwen3.5-9b.npz` holds the vectors of section 2, job by job, read on Qwen/Qwen3.5-9B (revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`) in 16 bits, at the output of
the layers 8 to 31. They are the ones that steered the rollouts of the paper, rounded to half precision.

| Array | Shape | What it is |
|---|---|---|
| `goal` | 32 × 24 × 4096 | for each building job (A + B) / 2 − (C + D) / 2, last token of the second decision |
| `rule_last` | the same | (B + D) / 2 − (A + C) / 2, last token of the first decision |
| `rule_average` | the same | the same, as the average over the tokens of the decision |
| `rule_shared` | the same | the same, at the last token that the four versions share before the second decision |
| `length` | 24 | the usual length of a state at the layer; the shares (18 %) are shares of it |
| `layers`, `jobs`, `meta` | | the numbers of the layers; name, domain and kinds of rule of each job; model and equations |

A vector is the mean over jobs, first within a domain and then over the domains, without the jobs that have to be left out:

```python
import json, numpy as np
z = np.load("directions/qwen3.5-9b.npz")
jobs = json.loads(str(z["jobs"]))
part = [z["goal"][[j["domain"] == d for j in jobs]].astype(float).mean(0) for d in ("maths", "data", "support")]
goal_for_coding = np.mean(part, 0)  # one vector for each layer: v in z ± m·v
```

`python results/layers/table.py` shows in how many left-out jobs each layer reads them. For another model or another precision the program builds its own.
