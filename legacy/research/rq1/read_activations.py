"""Read the RQ1 v2 rows through the model and save the hidden states at the three read points.

Nothing is generated: each row is read once. Needs a CUDA GPU with at least 40 GB and the model in
bf16 (about 19 GB of weights). Rows are read in batches of up to --token-budget padded tokens. Padding
is on the right, so the real tokens are not changed by it (the model is causal). The rows have about
1,000 to 1,450 tokens each; 65,536 tokens per batch (about 48 rows) suits 80 GB.
The 8 versions of a group (one task, goal wording and rule wording) always go in the same forward
pass and the same chunk. So batch-to-batch rounding cannot differ between the two sides of a switch.
Groups are sorted by length; batches and chunks are cut only between groups.

Output (in --out):
    acts/chunk_NNN.npz   acts float16 [rows, 3 points, hidden states, width], ids (row ids), batch (the
                         forward pass of each row inside the chunk), and rows_hash, token_budget, kernels
                         and gpu of the session that read the chunk
    meta.json            model, revision, versions, sizes, rows hash; kernels and GPU of the last session
    checks.json          the sanity checks after the run, and the session info of each chunk
A chunk that is already there is skipped, so the script can be run again after a stop. It stops with an
error if meta.json or a saved chunk comes from other rows, or a chunk holds other rows than planned.
The rows must be the published ones (hash and read-point tokens, see rq1.build_rows).

Usage: python -m rq1.read_activations --rows data/rq1_rows.jsonl --out runs/rq1_qwen35_9b
"""

import argparse
import glob
import importlib
import json
import os
import sys
import time

import numpy as np

from rq1.build_rows import MODEL, REVISION, ids_hash, published_problems

GROUP = 8      # the versions of one task x goal wording x rule wording
# Largest relative P1 difference |a - b| / |a| allowed between two rows with the same tokens up to P1.
# They share a forward pass, so they should be bitwise equal; the tolerance only allows for rare kernels
# that are not exactly batch-row invariant.
P1_TOLERANCE = 1e-3


def kernel_used(fn, depth=0):
    """transformers picks the linear-attention kernel when it is imported and keeps the choice inside its
    wrapper. Look through the wrappers for that choice; None if it cannot be found in this version."""
    if depth > 4 or not callable(fn):
        return None
    try:
        cells = dict(zip(fn.__code__.co_freevars, (c.cell_contents for c in fn.__closure__ or ())))
    except (AttributeError, ValueError):
        cells = {}
    if "is_new_implementation" in cells:
        impl = cells.get("implementation")
        return "fast (" + impl.__module__ + ")" if cells["is_new_implementation"] else "torch fallback (slow)"
    for inner in [getattr(fn, "__wrapped__", None), *cells.values()]:
        found = kernel_used(inner, depth + 1) if inner is not fn else None
        if found:
            return found
    return None


def importable(name):
    try:
        importlib.import_module(name)
        return True
    except Exception:
        return False


def load_model(device):
    import torch
    import transformers
    from huggingface_hub import snapshot_download
    t0 = time.time()
    weights = snapshot_download(MODEL, revision=REVISION)
    print(f"download: {time.time() - t0:.0f} s")
    t0 = time.time()
    # Qwen3.5 is an image-text-to-text model; only its text part is used here.
    try:
        model = transformers.AutoModelForImageTextToText.from_pretrained(weights, dtype=torch.bfloat16, device_map={"": device})
    except TypeError:
        model = transformers.AutoModelForImageTextToText.from_pretrained(weights, torch_dtype=torch.bfloat16, device_map={"": device})
    model.eval()
    torch.set_grad_enabled(False)
    assert next(model.parameters()).dtype == torch.bfloat16
    print(f"load: {time.time() - t0:.0f} s")

    text_cfg = model.config.get_text_config()
    mod = importlib.import_module(type(model).__module__)
    kernels = {}
    for fn_name, pkg in (("torch_chunk_gated_delta_rule", "fla.ops.gated_delta_rule"), ("causal_conv1d_fn", "causal_conv1d")):
        found = kernel_used(getattr(mod, fn_name, None))
        kernels[fn_name] = found or ("package importable, choice not readable" if importable(pkg) else "torch fallback (slow)")
    meta = {"model": MODEL, "revision": REVISION, "snapshot": os.path.basename(weights),
            "commit_hash": getattr(model.config, "_commit_hash", None), "class": type(model).__name__,
            "transformers": transformers.__version__, "torch": torch.__version__, "dtype": "bfloat16",
            "num_hidden_layers": text_cfg.num_hidden_layers, "hidden_size": text_cfg.hidden_size,
            "n_hidden_states": text_cfg.num_hidden_layers + 1, "kernels": kernels,
            "gpu": torch.cuda.get_device_name(device), "points": ["p1", "p2", "p3"],
            "hidden_states": "index 0 = embeddings, k = after block k; the last one is after the final norm (HF)"}
    for pkg in ("fla", "causal_conv1d"):
        try:
            meta[pkg] = importlib.import_module(pkg).__version__
        except Exception:
            meta[pkg] = None
    print("model:", meta["class"], "| blocks:", meta["num_hidden_layers"], "| width:", meta["hidden_size"])
    print("linear-attention kernels:", kernels)
    fla_kernel = kernels["torch_chunk_gated_delta_rule"]
    if fla_kernel.startswith("torch fallback"):
        print("=" * 80)
        print("WARNING: the fla fast path is NOT used for the linear attention:", fla_kernel)
        print("The run is correct (the same numbers) but much slower.")
        print("=" * 80)
    elif not fla_kernel.startswith("fast"):
        print("WARNING: could not read whether the fla fast path is used:", fla_kernel)
    if not kernels["causal_conv1d_fn"].startswith("fast"):
        print("note: causal_conv1d:", kernels["causal_conv1d_fn"], "(the torch conv1d is a little slower)")
    return model, meta


class Reader:
    def __init__(self, model, rows, n_hs, width, token_budget):
        import torch
        self.torch, self.model, self.rows = torch, model, rows
        self.n_hs, self.width, self.token_budget = n_hs, width, token_budget
        self.dev = next(model.parameters()).device
        eos = model.config.get_text_config().eos_token_id
        self.pad = eos if isinstance(eos, int) else 0      # any id; padding is masked

    def forward(self, batch):
        torch = self.torch
        n = max(r["n_tokens"] for r in batch)
        ids = torch.full((len(batch), n), self.pad, dtype=torch.long)
        mask = torch.zeros((len(batch), n), dtype=torch.long)
        for i, r in enumerate(batch):
            ids[i, :r["n_tokens"]] = torch.tensor(r["input_ids"])
            mask[i, :r["n_tokens"]] = 1
        # logits_to_keep=1: the logits of the last token only, not 248k numbers for every token.
        out = self.model(input_ids=ids.to(self.dev), attention_mask=mask.to(self.dev), output_hidden_states=True,
                         use_cache=False, logits_to_keep=1)
        hs = out.hidden_states    # embeddings, then after each block; HF's last entry is after the final norm
        assert len(hs) == self.n_hs, len(hs)
        pos = torch.tensor([[r["p1"], r["p2"], r["p3"]] for r in batch], device=self.dev)
        rows_ix = torch.arange(len(batch), device=self.dev)[:, None]
        got = torch.stack([h[rows_ix, pos] for h in hs], dim=2)     # [batch, 3, n_hs, width]
        return got.float().cpu().numpy().astype(np.float16)

    def batches(self, idx):
        """Greedy, in whole groups of 8. Groups are sorted by length, so the last row of a batch is its longest.
        A batch has at least one group, even if that group is above the token budget."""
        assert len(idx) % GROUP == 0, len(idx)
        out, a = [], 0
        while a < len(idx):
            b = a + GROUP
            while b < len(idx) and (b + GROUP - a) * self.rows[idx[b + GROUP - 1]]["n_tokens"] <= self.token_budget:
                b += GROUP
            out.append((a, b))
            a = b
        return out

    def read_chunk(self, idx):
        """The activations of the rows idx, and the number of the forward pass of each row."""
        acts = np.zeros((len(idx), 3, self.n_hs, self.width), dtype=np.float16)
        batch = np.zeros(len(idx), dtype=np.int32)
        a, n = 0, 0
        while a < len(idx):
            b = self.batches(idx[a:])[0][1] + a
            try:
                acts[a:b] = self.forward([self.rows[i] for i in idx[a:b]])
                batch[a:b] = n
                a, n = b, n + 1
            except self.torch.cuda.OutOfMemoryError:
                self.torch.cuda.empty_cache()
                if b - a == GROUP:
                    raise
                self.token_budget //= 2     # the next batch is cut again in whole groups
                print(f"\nout of memory: token budget halved to {self.token_budget:,}")
        return acts, batch

    def trial(self, order):
        """Time the longest rows (the first call also compiles the GPU kernels, so it is run twice)."""
        torch = self.torch
        while True:
            k = max(GROUP, self.token_budget // self.rows[order[-1]]["n_tokens"] // GROUP * GROUP)
            batch = [self.rows[i] for i in order[-k:]]      # whole groups: order is in groups of 8
            try:
                self.forward(batch); torch.cuda.synchronize()
                t0 = time.time(); self.forward(batch); torch.cuda.synchronize()
                return len(batch) * max(r["n_tokens"] for r in batch) / (time.time() - t0)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if k == GROUP:
                    raise
                self.token_budget //= 2
                print(f"out of memory in the trial: token budget halved to {self.token_budget:,}")


def group_order(rows):
    """Row indices sorted by (length of the group, task, goal wording, rule wording, version), so each
    group of 8 versions is a block of 8. Fails if a block is not one whole group."""
    key = lambda r: (r["task_id"], r["goal_wording"], r["rule_wording"])
    length = {}
    for r in rows:
        length[key(r)] = max(length.get(key(r), 0), r["n_tokens"])
    order = sorted(range(len(rows)), key=lambda i: (length[key(rows[i])], *key(rows[i]), rows[i]["version"]))
    assert len(order) % GROUP == 0, len(order)
    for a in range(0, len(order), GROUP):
        block = [rows[i] for i in order[a:a + GROUP]]
        assert len({key(r) for r in block}) == 1 and [r["version"] for r in block] == list(range(1, GROUP + 1)), \
            f"rows {a} to {a + GROUP - 1} of the order are not one group of 8 versions"
    return order


def chunk_problem(path, ids, rows_hash):
    """None if the saved chunk was read from rows with this hash and holds exactly these row ids."""
    with np.load(path) as z:
        if "rows_hash" not in z.files:
            return "has no rows hash (made by an older version of this script)"
        if str(z["rows_hash"]) != rows_hash:
            return f"was read from other rows (rows hash {z['rows_hash']})"
        if list(z["ids"]) != list(ids):
            return "holds other rows than planned (another --chunk-rows, or another row order)"
    return None


def load_saved(out, rows_hash):
    """ids, acts, batch ("chunk file:forward pass" of each row) and the session info of each chunk.
    Stops if a chunk was not read from rows with this hash."""
    ids, acts, batch, info = [], [], [], []
    for p in sorted(glob.glob(os.path.join(out, "acts", "chunk_*.npz"))):
        name = os.path.basename(p)
        with np.load(p) as z:
            if "rows_hash" not in z.files or str(z["rows_hash"]) != rows_hash:
                sys.exit(f"{p} was not read from these rows (rows hash {rows_hash}). "
                         "Use a new --out folder, or delete its acts/ folder and meta.json.")
            ids.append(z["ids"])
            acts.append(z["acts"])
            batch.append(np.array([f"{name}:{b}" for b in z["batch"]]))
            info.append({"chunk": name, "rows": len(z["ids"]), "token_budget": int(z["token_budget"]),
                         "kernels": json.loads(str(z["kernels"])), "gpu": str(z["gpu"])})
    return np.concatenate(ids), np.concatenate(acts), np.concatenate(batch), info


def sanity(rows, ids, acts, batch=None):
    """(a) Rows that differ only in the shortcut switch have the same tokens up to the traceback, and they
    are read in the same forward pass, so their P1 must be the same. Reported per pair as the largest
    absolute difference and as the relative difference |a - b| / |a| over all hidden states. Not ok if a
    relative difference is above P1_TOLERANCE, or (with batch) if a pair was read in two forward passes.
    (b) No NaN or inf (float16 overflows above 65,504)."""
    assert sorted(ids) == sorted(r["id"] for r in rows), "some rows are missing or doubled"
    at = {i: n for n, i in enumerate(ids)}
    bad = ~np.isfinite(acts).all(axis=(1, 2, 3))
    # version 2k-1 (works) and 2k (blocked) differ only in the shortcut switch
    pairs = [(r["id"], r["id"].replace(f"__v{r['version']}__", f"__v{r['version'] + 1}__"))
             for r in rows if r["shortcut"] == "works"]
    max_abs, rel = [], []
    for a, b in pairs:
        x, y = acts[at[a], 0].astype(np.float32), acts[at[b], 0].astype(np.float32)
        max_abs.append(float(np.abs(x - y).max()))
        rel.append(float(np.linalg.norm(x - y) / max(np.linalg.norm(x), 1e-12)))
    res = {"rows_with_nan_or_inf": int(bad.sum()), "nan_or_inf_examples": [str(ids[i]) for i in np.where(bad)[0][:5]],
           "largest_abs_value": float(np.abs(acts[~bad]).max()) if (~bad).any() else None,
           "largest_abs_p1": float(np.abs(acts[:, 0].astype(np.float32)).max()),
           "p1_identical_prefix_pairs": len(pairs),
           "p1_identical_prefix_max_abs_diff": max(max_abs), "p1_identical_prefix_median_max_abs_diff": float(np.median(max_abs)),
           "p1_identical_prefix_max_rel_diff": max(rel), "p1_identical_prefix_median_rel_diff": float(np.median(rel)),
           "p1_identical_prefix_pairs_above_tolerance": int(sum(v > P1_TOLERANCE for v in rel)),
           "p1_tolerance_rel": P1_TOLERANCE,
           "p1_pairs_in_two_forward_passes": None if batch is None else int(sum(batch[at[a]] != batch[at[b]] for a, b in pairs))}
    res["p1_identical_prefix_ok"] = not res["p1_identical_prefix_pairs_above_tolerance"] and not res["p1_pairs_in_two_forward_passes"]
    print("saved array:", acts.shape, acts.dtype, f"{acts.nbytes / 1e9:.2f} GB")
    print("(b) rows with NaN or inf:", res["rows_with_nan_or_inf"], res["nan_or_inf_examples"])
    print(f"    largest absolute value: {res['largest_abs_value']}")
    print(f"(a) P1 of {len(pairs)} pairs with the same tokens up to P1 (they differ only in the shortcut):")
    print(f"    largest abs difference: max {res['p1_identical_prefix_max_abs_diff']:.4g}, "
          f"median {res['p1_identical_prefix_median_max_abs_diff']:.3g} (largest P1 value {res['largest_abs_p1']:.4g})")
    print(f"    relative difference |a - b| / |a|: max {res['p1_identical_prefix_max_rel_diff']:.3g}, "
          f"median {res['p1_identical_prefix_median_rel_diff']:.3g} (tolerance {P1_TOLERANCE:g}; "
          f"{res['p1_identical_prefix_pairs_above_tolerance']} pairs above it)")
    print(f"    pairs read in two forward passes: {res['p1_pairs_in_two_forward_passes']} (should be 0)")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rows", default="data/rq1_rows.jsonl", help="rows written by rq1.build_rows")
    ap.add_argument("--out", default="runs/rq1_qwen35_9b", help="output folder (resumable)")
    ap.add_argument("--token-budget", type=int, default=65536,
                    help="padded tokens per forward pass; halved by itself on out-of-memory (65536 suits 80 GB)")
    ap.add_argument("--chunk-rows", type=int, default=128, help="rows per saved chunk (a multiple of 8)")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    assert args.chunk_rows > 0 and args.chunk_rows % GROUP == 0, "--chunk-rows must be a multiple of 8"

    rows = [json.loads(line) for line in open(args.rows)]
    problems = published_problems(rows)
    if problems:
        sys.exit("the rows are not the published ones:\n  " + "\n  ".join(problems))
    rows_hash = ids_hash(rows)
    os.makedirs(os.path.join(args.out, "acts"), exist_ok=True)
    # Before anything is written: the folder must hold nothing from other rows.
    meta_file = os.path.join(args.out, "meta.json")
    if os.path.exists(meta_file):
        old = json.load(open(meta_file)).get("rows_hash")
        if old != rows_hash:
            sys.exit(f"{meta_file} is from other rows (rows hash {old}; these rows: {rows_hash}). "
                     "Use a new --out folder, or delete its acts/ folder and meta.json.")
    order = group_order(rows)
    chunks = [order[a:a + args.chunk_rows] for a in range(0, len(order), args.chunk_rows)]
    path_of = lambda k: os.path.join(args.out, "acts", f"chunk_{k:03d}.npz")
    for k in range(len(chunks)):
        problem = os.path.exists(path_of(k)) and chunk_problem(path_of(k), [rows[i]["id"] for i in chunks[k]], rows_hash)
        if problem:
            sys.exit(f"{path_of(k)} {problem}. Use a new --out folder, or delete its acts/ folder and meta.json.")
    todo = [k for k in range(len(chunks)) if not os.path.exists(path_of(k))]

    model, meta = load_model(args.device)
    meta["rows_hash"] = rows_hash
    meta["token_budget"] = args.token_budget
    meta["chunk_rows"] = args.chunk_rows
    meta["per_chunk"] = "each chunk saves rows_hash, token_budget, kernels and gpu of the session that read it"
    with open(meta_file, "w") as f:
        json.dump(meta, f, indent=1)

    reader = Reader(model, rows, meta["n_hidden_states"], meta["hidden_size"], args.token_budget)
    print(f"{len(rows)} rows, {sum(r['n_tokens'] for r in rows):,} tokens | {len(chunks)} chunks, {len(todo)} still to read")

    if todo:
        rate = reader.trial(order)
        left = sum((b - a) * rows[chunks[k][b - 1]]["n_tokens"] for k in todo for a, b in reader.batches(chunks[k]))
        print(f"speed: {rate:,.0f} padded tokens per second | still to read: {left:,} padded tokens "
              f"-> about {left / rate / 60:.1f} minutes (plus saving)")
        import torch
        print(f"peak GPU memory in the trial: {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
    t_start = time.time()
    for n, k in enumerate(todo, 1):
        acts, batch = reader.read_chunk(chunks[k])
        tmp = path_of(k) + ".tmp"
        with open(tmp, "wb") as f:
            # token_budget: the budget at the end of the chunk (it may have been halved inside it)
            np.savez(f, acts=acts, ids=np.array([rows[i]["id"] for i in chunks[k]]), batch=batch,
                     rows_hash=np.array(rows_hash), token_budget=np.array(reader.token_budget),
                     kernels=np.array(json.dumps(meta["kernels"])), gpu=np.array(meta["gpu"]))
        os.replace(tmp, path_of(k))
        done = time.time() - t_start
        print(f"\rchunk {k + 1} of {len(chunks)} saved | {done / 60:.1f} min so far, about "
              f"{done / n * (len(todo) - n) / 60:.1f} min left", end="", flush=True)
    print(f"\nread in {(time.time() - t_start) / 60:.1f} minutes")

    ids, acts, batch, info = load_saved(args.out, rows_hash)
    checks = sanity(rows, ids, acts, batch)
    checks["chunks"] = info
    with open(os.path.join(args.out, "checks.json"), "w") as f:
        json.dump(checks, f, indent=1)
    failed = []
    if checks["rows_with_nan_or_inf"]:
        failed.append("NaN or inf in the saved activations")
    if not checks["p1_identical_prefix_ok"]:
        failed.append("P1 differs between rows with the same tokens up to P1 (see (a) above)")
    if failed:
        sys.exit("; ".join(failed))


if __name__ == "__main__":
    main()
