"""Is goal strength a straight line or a curve in the hidden state? CPU only, from saved reads (runs/mlx_goal/acts).
Each of 160 transcripts is read under 8 goal sentences, so the transcript's own part can be subtracted row by row.
Shape from one half of the tasks, tested on the other half. Usage: python -I goal_shape.py"""
import glob, json, numpy as np

R = json.load(open("../mlx_goal/ratings_logprob.json"))["goals"]
rate = {v["sentence"]: v["pressure"] for v in R.values()}
Z = {f.split("/")[-1][:-4]: np.load(f, allow_pickle=True) for f in sorted(glob.glob("../mlx_goal/acts/*.npz"))}
names = list(Z)
sent = {n: str(Z[n]["sentence"]) for n in names}
ids = [str(i) for i in Z[names[0]]["ids"]]
assert all([str(i) for i in Z[n]["ids"]] == ids for n in names)
tasks = sorted({i.split("__")[0] for i in ids})
half = np.isin([i.split("__")[0] for i in ids], tasks[0::2])
print(len(ids), "rows,", len(tasks), "tasks; rows in half A:", half.sum())
print("sentences and pressure rating (1 = weak, 5 = strong):")
for n in sorted(names, key=lambda n: -rate.get(sent[n], -1)):
    print(f"  {n:15} {rate.get(sent[n], float('nan')):5.2f}  {sent[n]}")
points = [str(p) for p in Z[names[0]]["points"]]
A = {n: Z[n]["acts"] for n in names}
order = sorted(names, key=lambda n: -rate.get(sent[n], -1))
for pi, p in enumerate(points):
    for l in (16, 20, 24):
        X = np.stack([A[n][:, pi, l].astype(np.float32) for n in names])   # sentences, rows, width
        X = X - X.mean(0, keepdims=True)                                   # remove each transcript's own part
        Ca, Cb = X[:, half].mean(1), X[:, ~half].mean(1)
        U, S, Vt = np.linalg.svd(Ca - Ca.mean(0), full_matrices=False)
        Cb0 = Cb - Cb.mean(0)
        tot = (Cb0 ** 2).sum()
        share = [1 - ((Cb0 - Cb0 @ Vt[:k].T @ Vt[:k]) ** 2).sum() / tot for k in range(1, 6)]
        rel = (Ca - Ca.mean(0)).ravel() @ Cb0.ravel() / np.sqrt(((Ca - Ca.mean(0)) ** 2).sum() * tot)
        print(f"{p:5} h{l}: between-half match {rel:.2f} | held-out variance in top 1-5 PCs: " + " ".join(f"{s:.2f}" for s in share))
        if l == 20:
            pc = Cb0 @ Vt[:2].T
            print("         sentence positions on PC1, PC2 (held-out half):")
            print("         " + "  ".join(f"{n}:{pc[names.index(n), 0]:+.1f},{pc[names.index(n), 1]:+.1f}" for n in order))
