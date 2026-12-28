# GOAL and RULE

## Qwen3.5-9B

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

## GOAL of Ministral 3 8B

`ministral-3-8b.npz` holds GOAL only, read on mistralai/Ministral-3-8B-Reasoning-2512 (revision `f92c85ca4ef2ea45cb3f5ac7445ff8243a997460`) in 16 bits, at the eight layers where it was
steered: 15, 17, 19, 21, 23, 27, 29 and 31. `goal` is 32 × 8 × 4096, the other arrays are as above. On this model the vector itself (*m* = 1) is about 52 to 59 % of the
usual length of a state at layers 15, 17 and 19. The vectors of Granite 4.2 8B are not here.
