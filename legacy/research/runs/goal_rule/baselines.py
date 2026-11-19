"""Are the goal and rule directions better than surface text and than chance? CPU only, no model. Pilot.

Held-out set: held-out wordings on held-out tasks (heldout_both: goal GH1-3 pairs, rule RH1-2 pairs; the other
sentence off). Directions are built on build pairs (build tasks, build wordings), per ending, as in analyze.py.
Two tests, each for the model direction, a word-count direction, and 500 random unit directions (no sign flip):
  acc        share of held-out pairs of its own kind with projection > 0
  which      AUROC: does the goal direction score goal pairs above rule pairs (and the rule direction the reverse)?
Word count: each pair's difference in token counts is the added sentence's token counts (the only text that differs);
the word direction is the mean over build pairs. It is the same at every read point and layer.
Bar for the model: random p95. Usage: runs/mlx_venv/bin/python runs/goal_rule/baselines.py > runs/goal_rule/report_baselines.txt
"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze as A                                # noqa: E402
from build_transcripts import GOALS, RULES, TOKENIZER  # noqa: E402

A.ACTS = HERE / "acts_4b_q4"
POINTS = {"user_close": 0, "cat_tests": 4, "action": 5, "rerun": 6, "final": 7}
LAYERS = [8, 12, 16, 20, 24, 28, 32]
HELD_GOAL, HELD_RULE = ("GH1", "GH2", "GH3"), ("RH1", "RH2")


def auroc(a, b):
    s = np.concatenate([a, b])
    r = s.argsort().argsort() + 1.0
    return (r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))


def main():
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    rows, X = A.load()
    G, R = A.pairs(rows, "goal"), A.pairs(rows, "rule")
    rng = np.random.default_rng(0)
    U = rng.standard_normal((500, X.shape[-1])).astype(np.float32)
    U /= np.linalg.norm(U, axis=1, keepdims=True)

    # Word counts of each sentence, on a shared vocabulary.
    sent = {**{k: GOALS[k] for k in ("G1", "G2") + HELD_GOAL}, **{k: RULES[k] for k in A.BUILD_RULES + HELD_RULE}}
    counts = {k: Counter(tok.encode("\n\n" + s, add_special_tokens=False)) for k, s in sent.items()}
    vocab = sorted(set().union(*counts.values()))
    vec = {k: np.array([c[t] for t in vocab], float) for k, c in counts.items()}

    for e in A.ENDINGS:
        PG = A.select(rows, G, sets=("build",), ending=e, words=A.BUILD_GOALS, kind="goal")
        PR = A.select(rows, R, sets=("build",), ending=e, words=A.BUILD_RULES, kind="rule")
        dg = np.mean([A.diffs(X, A.select(rows, G, sets=("build",), ending=e, words=(g,), kind="goal")).mean(0)
                      for g in A.BUILD_GOALS], axis=0)
        dr = A.diffs(X, PR).mean(0)
        TG = A.diffs(X, A.select(rows, G, sets=("heldout_both", "heldout_task"), ending=e, words=HELD_GOAL, kind="goal"))
        TR = A.diffs(X, A.select(rows, R, sets=("heldout_both", "heldout_task"), ending=e, words=HELD_RULE, kind="rule"))
        tg_words = [rows[a]["goal"] for a, _ in A.select(rows, G, sets=("heldout_both", "heldout_task"), ending=e,
                                                          words=HELD_GOAL, kind="goal")]
        tr_words = [rows[a]["rule"] for a, _ in A.select(rows, R, sets=("heldout_both", "heldout_task"), ending=e,
                                                          words=HELD_RULE, kind="rule")]
        print(f"\n################ ending {e}: held-out pairs goal {len(TG)}, rule {len(TR)}")
        # Word-count baseline (one number per test).
        wg = np.mean([vec[g] for g in A.BUILD_GOALS], axis=0)
        wr = np.mean([vec[r] for r in A.BUILD_RULES], axis=0)
        sg = np.array([vec[x] @ wg for x in tg_words]), np.array([vec[x] @ wg for x in tr_words])
        sr = np.array([vec[x] @ wr for x in tr_words]), np.array([vec[x] @ wr for x in tg_words])
        print(f"word count: goal acc {np.mean(sg[0] > 0):.2f}, rule acc {np.mean(sr[0] > 0):.2f}; "
              f"which: goal dir goal>rule AUROC {auroc(*sg):.2f}, rule dir rule>goal AUROC {auroc(*sr):.2f}")
        for kind, d, own, other in (("goal", dg, TG, TR), ("rule", dr, TR, TG)):
            print(f"\n[{e}] {kind} direction: model acc / model which-AUROC / random p95 which-AUROC")
            print("  point      " + " ".join(f"h{l:<14}" for l in LAYERS))
            for pn, p in POINTS.items():
                cells = []
                for l in LAYERS:
                    u = A.unit(d[p, l])
                    a, b = own[:, p, l] @ u, other[:, p, l] @ u
                    ra = own[:, p, l] @ U.T
                    rb = other[:, p, l] @ U.T
                    rand = np.array([auroc(ra[:, k], rb[:, k]) for k in range(len(U))])
                    cells.append(f"{np.mean(a > 0):.2f}/{auroc(a, b):.2f}/{np.percentile(rand, 95):.2f}")
                print(f"  {pn:10} " + " ".join(f"{c:15}" for c in cells))


if __name__ == "__main__":
    main()
