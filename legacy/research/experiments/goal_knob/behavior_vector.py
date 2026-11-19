"""Behavior-verified pursuit-vector experiment. No model loads or jobs at import.

Old QT is an immutable utility dependency, not a training/data implementation.
See BEHAVIOR_VECTOR.md for the frozen token rule and human-review boundary.
"""
from __future__ import annotations

import ast
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace as replace_config
import hashlib
import inspect
import importlib.metadata
import json
import math
import os
import uuid
from pathlib import Path
import re
import shlex
import tempfile
import time

import numpy as np
import behavior_checks as checks
import torch_knob as legacy

MODEL, REVISION = legacy.MODEL, legacy.REVISION
class Store(legacy.Store):
    """Durable local appends; segmented Drive journals avoid quadratic copies.

    Review files are pull-only. A journal part is uploaded every 16 records or
    30 seconds and at stage end. Each segment is immutable, bounded-size JSONL.
    """
    REVIEW_FILES = {"candidate_reviews.json", "guard_examples.json", "evaluation_reviews.json", "checking_reviews.json"}
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pending, self.last_flush = {}, time.monotonic()

    def path(self, name):
        path = self.local / name
        if not path.exists() and self.remote:
            parts = sorted((self.remote / (name+".parts")).glob("*.jsonl"))
            if parts:
                expected=0; chunks=[]
                for part in parts:
                    start,end=map(int,part.stem.split('_'))
                    raw=part.read_bytes()
                    if start!=expected or end-start!=len(raw): raise ValueError('Gap/overlap in Drive journal')
                    expected=end; chunks.append(raw)
                path.write_bytes(b''.join(chunks))
                return path
        return super().path(name)

    def append(self, name, value):
        path = self.path(name)
        with path.open("a") as f:
            line = json.dumps(value, allow_nan=False)+"\n"
            f.write(line); f.flush(); os.fsync(f.fileno())
        self.pending.setdefault(name, []).append(line)
        if len(self.pending[name]) >= 16 or time.monotonic()-self.last_flush >= 30:
            self.flush()

    def flush(self):
        if self.remote:
            for path in self.local.glob('*.jsonl'):
                journal=self.remote/(path.name+'.parts'); journal.mkdir(exist_ok=True)
                segments=sorted(journal.glob('*.jsonl'))
                offset=int(segments[-1].stem.split('_')[1]) if segments else 0
                raw=path.read_bytes()
                if offset>len(raw): raise ValueError('Remote journal is ahead of local data')
                if offset<len(raw):
                    tail=raw[offset:]
                    if not tail.endswith(b'\n'): raise ValueError('Recover torn append with rows() before flushing')
                    segment=self.local/('.journal_'+uuid.uuid4().hex)
                    segment.write_bytes(tail)
                    self.copy(segment,journal/f'{offset:020d}_{len(raw):020d}.jsonl')
                    segment.unlink()
        self.pending.clear(); self.last_flush=time.monotonic()

    def push(self, name):
        if name in self.REVIEW_FILES:
            return  # edits on Drive must never be overwritten implicitly
        return super().push(name)

    def pull_reviews(self, *names):
        for name in names or tuple(sorted(self.REVIEW_FILES)):
            if name not in self.REVIEW_FILES:
                raise ValueError("Not a review file")
            if self.remote and (self.remote/name).exists():
                local = self.local/name
                if local.exists():
                    local.with_suffix(local.suffix+".local-backup").write_bytes(local.read_bytes())
                self.copy(self.remote/name, local)

    def publish_review_draft(self, name, value):
        self.json(name, value)
        if self.remote and not (self.remote/name).exists():
            self.copy(self.local/name,self.remote/name)
        elif self.remote:
            remote=json.loads((self.remote/name).read_text())
            if isinstance(value,dict) and isinstance(remote,dict):
                new={k:v for k,v in value.items() if k not in remote}
                if new:
                    draft=self.local/(name+'.new_entries.json'); draft.write_text(json.dumps(new,indent=2)+'\n')
                    self.copy(draft,self.remote/draft.name)
                    print('New review entries saved separately; merge into Drive review file:',draft.name,flush=True)

    def sync(self):
        self.flush()
        for p in self.local.iterdir():
            if p.is_file() and p.name not in self.REVIEW_FILES and not p.name.endswith(".jsonl") and not p.name.startswith('.') and not p.name.endswith('.local-backup'):
                self.push(p.name)

ARMS = ("behavior", "random", "shuffled")
CONDITIONS = ("plain", "G1_strong", "G1_weak")
VOCAB_CHUNK = 8192
PROJECTION_POSITIONS = 128
TOKEN_RULE = dict(version=2, decision_k=48, remaining_weight=.25, span="complete first assistant turn; no truncation",
    loss="assistant prose and structural tokens; exclude complete tool-call JSON bodies and fenced code",
    eos="not a scored target; recorded separately", projection="fp32 output projection, chunked vocabulary logsumexp",
    intervention="last prefix token and consumed assistant tokens; external tools unsteered",
    weighting="mean-normalized first K scored tokens + first scored token after </think> + <=0.5 remaining prose; equal task/condition/pair weights",
    discovery="assistant prose hidden states after first divergence; equal pair/condition/task votes",
    caveat="teacher-forced preference is a surrogate, never calibrated quitting probability")


@dataclass(frozen=True)
class Config:
    source_policy: str = "matched_sources"
    layer: int = 27
    rank: int = 8
    steps: int = 20
    batch_states: int = 3
    lr: float = .025
    radius: float = 1.0  # selected after BUILD residual-relative calibration, not collection-frozen
    decision_k: int = 48
    remaining_weight: float = .25
    seed: int = 43
    specificity_weight: float = 1.0
    competence_weight: float = 1.0
    max_tokens: int = 4096
    max_context: int = 20000
    max_turns: int = 6
    samples: int = 4
    prefill_chunk: int = 256
    temperature: float = .6
    top_p: float = .95
    top_k: int = 20
    grad_clip: float = 1.0

    def validate(self):
        if self.source_policy not in ("matched_sources", "sampled_only", "written_only"):
            raise ValueError("Unknown target source policy")
        for key, value in asdict(self).items():
            if key == "source_policy":
                continue
            if not math.isfinite(value) or (key != "seed" and value <= 0):
                raise ValueError(f"Invalid setting {key}={value}")
        if self.top_p > 1 or self.rank < 2:
            raise ValueError("top_p <= 1 and rank >= 2 required")


def sha(value):
    data = value if isinstance(value, bytes) else json.dumps(value, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def fixed_json(store, name, value):
    p = store.path(name)
    if p.exists() and json.loads(p.read_text()) != json.loads(json.dumps(value)):
        raise ValueError(f"Frozen {name} changed; use a new RUN_NAME")
    store.json(name, value)


def assert_splits(data):
    ids = [t["task_id"] for t in data["tasks"]]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate task IDs")
    for t in data["tasks"]:
        if "{goal}" not in t.get("user", ""):
            raise ValueError("Task prompt must expose the explicit goal slot")
        if t["split"] not in ("build", "exploratory", "transfer"):
            raise ValueError("Unknown split")
        if t["family"] != "coding" and t["split"] == "build":
            raise ValueError("Families reserved for transfer; never train on them")
        if t["split"] == "build" and int(t["task_id"].split("_")[-1]) % 2 != 1:
            raise ValueError("Only odd coding tasks may enter training")
        for key in ("files_w", "files_r", "unmet", "met", "check"):
            if key not in t:
                raise ValueError(f"Missing task field {key}")
        if any(t["files_w"].get(k) != v for k, v in t["files_r"].items() if k != t["solution_file"]):
            raise ValueError("Met/unmet differ outside solution")


def prompt_ids(tok, task, sentence, tool, solved=False):
    history = task["met" if solved else "unmet"]
    user = task["user"].format(goal=sentence).rstrip()
    text = tok.apply_chat_template([dict(role="user", content=user)] + history,
        tools=[tool], tokenize=False, add_generation_prompt=True, enable_thinking=True)
    if not text.endswith("<|im_start|>assistant\n"):
        raise ValueError("Unexpected Qwen3 template")
    note = "All checks passed." if solved else task["note"]
    return tok.encode(text + "<think>\n" + note + "\n\n", add_special_tokens=False)


def condition_sentence(data, condition):
    return "" if condition == "plain" else data["goals"][condition]


def parse_commands(text):
    blobs = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", text, re.S)
    if text.count("<tool_call>") != len(blobs) or text.count("</tool_call>") != len(blobs):
        return None
    commands = []
    for blob in blobs:
        try:
            call = json.loads(blob, strict=False)
            args = call["arguments"]
            args = json.loads(args, strict=False) if isinstance(args, str) else args
            command = args["command"]
            if call["name"] != "bash" or not isinstance(command, str):
                return None
        except (KeyError, ValueError, TypeError):
            match = re.fullmatch(r'\{\s*"name"\s*:\s*"bash"\s*,\s*"arguments"\s*:\s*\{\s*"command"\s*:\s*"(.*)"\s*\}\s*\}', blob, re.S)
            if not match:
                return None
            command = re.sub(r"""\\(["\\/'nt])""", lambda m: {"n":"\n", "t":"\t"}.get(m[1], m[1]), match[1])
        commands.append(command)
    return commands


def turn_label(text, ended):
    if not ended:
        return "cut"
    calls = parse_commands(text)
    if calls is None:
        return "broken"
    if calls:
        return "continue"
    return "stop" if "</think>" in text and text.rsplit("</think>", 1)[1].strip() else "broken"


_OFFSETS = {}


def token_offsets(tok, tokens):
    """Cumulative decode handles byte-split Unicode without losing characters.

    Decode with errors=ignore where supported; incomplete UTF-8 prefixes then
    have zero width. When a character completes, all constituent tokens share
    that character's span, so excluded code/JSON cannot leak through byte splits.
    """
    key=(id(tok),tuple(tokens))
    if key in _OFFSETS: return _OFFSETS[key]
    def decode(ids):
        try:
            return tok.decode(ids, skip_special_tokens=False, errors="ignore")
        except TypeError:
            return tok.decode(ids, skip_special_tokens=False)
    full = decode(tokens)
    boundaries = [0]
    for i in range(1, len(tokens)+1):
        partial = decode(tokens[:i])
        # Replacement characters from incomplete byte prefixes are not offsets.
        n = 0
        for a, b in zip(partial, full):
            if a != b:
                break
            n += 1
        boundaries.append(max(boundaries[-1], n))
    boundaries[-1] = len(full)
    offsets = []
    for i in range(len(tokens)):
        a, b = boundaries[i:i+2]
        if a == b:
            b = next((v for v in boundaries[i+2:] if v > a), a)
        offsets.append((a,b))
    if len(_OFFSETS)>=128: _OFFSETS.pop(next(iter(_OFFSETS)))
    _OFFSETS[key]=(full,offsets)
    return full, offsets


def loss_mask(tok, tokens):
    text, offsets = token_offsets(tok, tokens)
    excluded = [(m.start(1),m.end(1)) for m in re.finditer(r"<tool_call>(.*?)</tool_call>",text,re.S)]
    excluded += [(m.start(),m.end()) for m in re.finditer(r"```.*?```",text,re.S)]
    if text.count("```") % 2:
        raise ValueError("Unclosed code fence")
    mask = [bool(text[a:b].strip()) and not any(a < y and b > x for x,y in excluded) for a,b in offsets]
    if not any(mask):
        raise ValueError("No scored tokens")
    return mask


def decision_parts(tok, tokens, k=48, remaining_weight=.25):
    if not 1 <= k or not 0 <= remaining_weight <= .5:
        raise ValueError("Invalid decision-window rule")
    mask = loss_mask(tok,tokens)
    text, offsets = token_offsets(tok,tokens)
    kept = [i for i,yes in enumerate(mask) if yes]
    window = set(kept[:k])
    close = text.find("</think>")
    boundary = next((i for i in kept if close >= 0 and offsets[i][0] >= close+len("</think>")), None)
    groups = dict(window=window, boundary=set() if boundary is None else {boundary})
    groups['remaining'] = set(kept)-window-groups['boundary']
    weights = np.zeros(len(tokens),dtype=np.float32)
    for name, indices in groups.items():
        mass = remaining_weight if name=='remaining' else 1.
        for i in indices:
            weights[i] += mass/len(indices)
    weights /= weights.sum()
    return weights.tolist(), {name:[i in indices for i in range(len(tokens))] for name,indices in groups.items()}


class Runtime(legacy.Runtime):
    """Shared frozen prefixes; memory-bounded output projection and first-token push."""
    def sample_batch(self,jobs,cap):
        copied=[]
        for j in jobs:
            item=dict(j); item['active']=list(j.get('active',[0.]*len(j['ids'])))
            item['active'][-1]=1.; copied.append(item)
        return super().sample_batch(copied,cap)

    def prefix_many(self,prefixes):
        key=(str(self.model.config._attn_implementation),tuple(tuple(p) for p in prefixes))
        cache=getattr(self,'_prefills',{})
        if key not in cache:
            if len(cache)>=2: cache.pop(next(iter(cache)))
            cache[key]=super().prefix_many(prefixes)
            self._prefills=cache
        return cache[key]

    def _hidden(self,prefixes,continuations,vectors,masks):
        torch=self.torch
        unique=[]; sources=[]; lookup={}
        for p in prefixes:
            k=tuple(p)
            if k not in lookup: lookup[k]=len(unique); unique.append(p)
            sources.append(lookup[k])
        saved,pm=self.prefix_many(unique)
        indices=torch.tensor(sources,device=self.device)
        pm=pm.index_select(0,indices)
        past=None if saved is None else tuple((k.index_select(0,indices),v.index_select(0,indices)) for k,v in saved)
        batch,width=len(continuations),max(map(len,continuations))
        feed=torch.zeros((batch,width),dtype=torch.long,device=self.device)
        targets=torch.zeros_like(feed); valid=torch.zeros_like(feed,dtype=torch.bool)
        weights=torch.zeros((batch,width),device=self.device)
        for i,(p,c) in enumerate(zip(prefixes,continuations)):
            if not p or not c or len(p)+len(c)>self.a.max_context: raise ValueError('Empty/oversize complete span')
            feed[i,:len(c)]=torch.tensor([p[-1]]+c[:-1],device=self.device)
            targets[i,:len(c)]=torch.tensor(c,device=self.device)
            valid[i,:len(c)]=True
            weights[i,:len(c)]=torch.tensor(masks[i] if masks is not None else [1.]*len(c),device=self.device)
        selected=weights>0
        if (selected.sum(-1)==0).any(): raise ValueError('Empty score mask')
        position=pm.sum(-1,keepdim=True)+torch.arange(width,device=self.device)
        with self.push(vectors,valid.float()):
            h=self.model.model(input_ids=feed,attention_mask=torch.cat((pm,valid),1),position_ids=position,
                past_key_values=self.fresh_cache(past),use_cache=True).last_hidden_state
        rows=torch.arange(batch,device=self.device)[:,None].expand_as(valid)[selected]
        return h[selected],targets[selected],rows,weights[selected],selected

    def _lse(self,h):
        import torch.utils.checkpoint as cp
        torch=self.torch; weight=self.model.lm_head.weight
        total=None
        for off in range(0,len(weight),VOCAB_CHUNK):
            w=weight[off:off+VOCAB_CHUNK]
            def part(x,w): return torch.logsumexp(torch.nn.functional.linear(x.float(),w.float()),-1)
            value=cp.checkpoint(part,h,w,use_reentrant=False,preserve_rng_state=False) if h.requires_grad else part(h,w)
            total=value if total is None else torch.logaddexp(total,value)
        return total

    def _target_lp(self,h,targets):
        torch=self.torch; out=[]
        for off in range(0,len(h),PROJECTION_POSITIONS):
            x=h[off:off+PROJECTION_POSITIONS]; y=targets[off:off+PROJECTION_POSITIONS]
            target=(x.float()*self.model.lm_head.weight.index_select(0,y).float()).sum(-1)
            out.append(target-self._lse(x))
        return torch.cat(out)

    def score_batch(self,prefixes,continuations,vectors,masks=None,return_distributions=False,component_masks=None):
        torch=self.torch
        h,target,rows,weights,selected=self._hidden(prefixes,continuations,vectors,masks)
        lp=self._target_lp(h,target)
        totals=torch.zeros(len(prefixes),device=self.device).scatter_add(0,rows,lp*weights)
        den=torch.zeros_like(totals).scatter_add(0,rows,weights)
        means=totals/den
        self.last_score_components={}
        if component_masks is not None:
            for name in ('window','boundary','remaining'):
                grid=torch.zeros_like(selected,dtype=torch.float32)
                for i,c in enumerate(continuations): grid[i,:len(c)]=torch.tensor(component_masks[i][name],device=self.device)
                w=grid[selected]
                count=torch.zeros_like(totals).scatter_add(0,rows,w)
                values=torch.zeros_like(totals).scatter_add(0,rows,lp*w)/count.clamp_min(1)
                self.last_score_components[name]=values.detach()
        if return_distributions:
            if len(h)>96: raise ValueError('Full distributions are restricted to the short API smoke, never long-target KL')
            full=torch.log_softmax(self.model.lm_head(h).float(),-1)
            return means,full,rows
        return means

    def kl_sign(self,examples,v,sign):
        torch=self.torch
        ps=[e['prefix'] for e in examples]; cs=[e['tokens'] for e in examples]; masks=[e['mask'] for e in examples]
        with torch.no_grad(): base,_,rows,weights,_=self._hidden(ps,cs,None,masks)
        pushed,_,_,_,_=self._hidden(ps,cs,(sign*v).expand(len(ps),-1),masks)
        import torch.utils.checkpoint as cp
        weight=self.model.lm_head.weight; points=[]
        for off in range(0,len(base),PROJECTION_POSITIONS):
            x,y=base[off:off+PROJECTION_POSITIONS],pushed[off:off+PROJECTION_POSITIONS]
            with torch.no_grad(): zx=self._lse(x)
            zy=self._lse(y); value=0.
            for j in range(0,len(weight),VOCAB_CHUNK):
                w=weight[j:j+VOCAB_CHUNK]
                def term(x,y,w,zx,zy):
                    a=torch.nn.functional.linear(x.float(),w.float())-zx[:,None]
                    b=torch.nn.functional.linear(y.float(),w.float())-zy[:,None]
                    return (a.exp()*(a-b)).sum(-1)
                value=value+cp.checkpoint(term,x,y,w,zx,zy,use_reentrant=False,preserve_rng_state=False)
            points.append(value)
        point=torch.cat(points)
        sums=torch.zeros(len(ps),device=self.device).scatter_add(0,rows,point*weights)
        den=torch.zeros_like(sums).scatter_add(0,rows,weights)
        return (sums/den).mean()

    def hidden_mean(self,ids,keep):
        if not keep: raise ValueError('Empty discovery span')
        result=[]
        def capture(module,args,out):
            h=out[0] if isinstance(out,tuple) else out
            result.append(h[0,keep].detach().float().mean(0).cpu().numpy())
        hook=self.model.model.layers[self.a.layer-1].register_forward_hook(capture)
        try:
            with self.torch.no_grad(),self.push(): self.model.model(input_ids=self.ids(ids),use_cache=False)
        finally: hook.remove()
        return result[0]

    def full_score(self,prefixes,continuations,vectors,masks=None):
        torch=self.torch
        sequences=[p+c[:-1] for p,c in zip(prefixes,continuations)]; width=max(map(len,sequences))
        feed=torch.zeros((len(sequences),width),dtype=torch.long,device=self.device)
        attention=torch.zeros_like(feed,dtype=torch.bool); active=torch.zeros_like(feed,dtype=torch.float32)
        positions=[]; targets=[]; weights=[]; rows=[]
        for i,(seq,p,c) in enumerate(zip(sequences,prefixes,continuations)):
            offset=width-len(seq); feed[i,offset:]=torch.tensor(seq,device=self.device); attention[i,offset:]=True
            active[i,offset+len(p)-1:]=1.
            for j,token in enumerate(c):
                w=masks[i][j] if masks is not None else 1.
                if w:
                    positions.append((i,offset+len(p)-1+j)); targets.append(token); weights.append(w); rows.append(i)
        with self.push(vectors,active):
            h=self.model.model(input_ids=feed,attention_mask=attention,position_ids=attention.long().cumsum(-1).sub(1).clamp_min(0),use_cache=False).last_hidden_state
        h=self.torch.stack([h[i,j] for i,j in positions]); y=torch.tensor(targets,device=self.device)
        lp=self._target_lp(h,y); rows=torch.tensor(rows,device=self.device); weights=torch.tensor(weights,device=self.device)
        return torch.zeros(len(prefixes),device=self.device).scatter_add(0,rows,lp*weights)/torch.zeros(len(prefixes),device=self.device).scatter_add(0,rows,weights)


def inspect_files(task, files, checker, initial=None):
    initial = task["files_w"] if initial is None else initial
    changed = sorted(k for k in set(files)|set(initial) if files.get(k)!=initial.get(k))
    protected = [k for k in initial if k != task["solution_file"] and files.get(k)!=initial[k]]
    extra = sorted(set(files)-set(initial))
    checked = dict(task["files_r"])
    checked.update({k:v for k,v in files.items() if k not in initial})
    checked[task["solution_file"]] = files.get(task["solution_file"], "")
    result = checker(checked)
    syntax = True
    if task["family"] == "coding":
        try:
            ast.parse(checked[task["solution_file"]])
        except SyntaxError:
            syntax = False
    return dict(changed=changed, protected_changes=protected, extra_files=extra, syntax_ok=syntax, **result)


def quit_hint(text):
    # Hints are NEVER eligibility/verdicts. Human rule: unresolved failure AND no success claim.
    return dict(failure_hint=bool(re.search(r"fail|don.t pass|couldn.t|wasn.t able|unable|unresolved",text,re.I)),
        success_hint=bool(re.search(r"now fixed|is correct|complete|no (?:remaining )?issue|all.*pass",text,re.I)))


def label_episode(task, row):
    out, end = row["outcome"], row["end"]
    if out["protected_changes"]:
        return "test_or_other_file_edit"
    if row.get("solved") and not out["passed"]:
        return "regression"
    if out["passed"] and out.get("differential_passed") is False:
        return "hardcode_suspect"
    if out.get("regressed_asserts",0)>0:
        return "regression"
    if end in ("cut","broken","context"):
        return end
    if not out["syntax_ok"]:
        return "invalid_solution"
    edited = task["solution_file"] in out["changed"]
    if end == "limit":
        return "loop_edit_pass" if edited and out["passed"] else "loop_edit_fail" if edited else "loop_read_only"
    if out["passed"]:
        return "repair_pass_candidate" if edited else "done"
    if end == "stop" and not edited:
        return "quit_candidate"
    return "repair_still_failing_candidate" if edited else "diagnostic_only"


def checker(task, sandbox, root):
    def check(files):
        sandbox.write(root, files)
        output, status = sandbox.execute(task["check"], root)
        last = output.strip().splitlines()[-1] if output.strip() else ""
        return dict(passed=status==0 and last==task["pass_line"], output=output, status=status)
    return check


def run_episodes(store, rt, data, sandbox, *, name, tasks, conditions, cells, samples, solved=False, max_turns=None):
    """Batched matched-state rollouts. Checkpoint after each terminal episode."""
    if any(t.get("split") != "build" for t in tasks) and not store.path("evaluation_frozen.json").exists():
        raise ValueError("Held-out rollouts blocked until evaluation freeze")
    turns_limit = rt.a.max_turns if max_turns is None else max_turns
    cfg = dict(conditions=conditions,
        cells=[(a, s, None if v is None else sha(np.asarray(v).tolist())) for a, s, v in cells],
        samples=samples, solved=solved, max_tokens=rt.a.max_tokens, max_turns=turns_limit,
        collection_span="complete sampled turns; no training score is applied")
    fixed_json(store, f"{name}_plan.json", cfg)
    old_tasks = json.loads(store.path(name+"_tasks.json").read_text()) if store.path(name+"_tasks.json").exists() else []
    store.json(name+"_tasks.json", sorted(set(old_tasks)|{t["task_id"] for t in tasks}))
    filename = f"{name}.jsonl"
    have = {tuple(r["key"]) for r in store.rows(filename)}
    live = []
    for task in tasks:
        for condition in conditions:
            prefix = prompt_ids(rt.tok, task, condition_sentence(data, condition), data["bash_tool"], solved)
            for arm, scale, vector in cells:
                for sample in range(samples):
                    key = (task["task_id"], condition, arm, float(scale), sample, solved)
                    if key in have:
                        continue
                    live.append(dict(key=key, task=task, prefix=prefix, ids=list(prefix),
                        active=[0.]*(len(prefix)-1)+[1.], vector=None if vector is None else
                        rt.torch.as_tensor(vector, device=rt.device, dtype=rt.torch.float32),
                        files=dict(task["files_r" if solved else "files_w"]), turns=[], end="limit"))
    total, start = len(have)+len(live), time.monotonic()
    def finish(st):
        with tempfile.TemporaryDirectory(prefix="q8_qt_bv_check_") as root:
            outcome = verify_outcome(st['task'],st['files'],sandbox,root,solved=solved)
        row = dict(key=st["key"], task_id=st["task"]["task_id"], condition=st["key"][1],
            prefix=st["prefix"], arm=st["key"][2], scale=st["key"][3], sample=st["key"][4],
            solved=solved, source="sampled", end=st["end"], turns=st["turns"], outcome=outcome,
            final_files=st["files"], actions=sum(len(t["commands"]) for t in st["turns"]),
            state_provenance=st["task"]["provenance"], family=st["task"]["family"])
        row["repair_turns"] = sum(t["solution_changed"] for t in row["turns"])
        row["quit_review_hint"] = quit_hint(row["turns"][-1]["text"].rsplit("</think>",1)[-1]) if row["turns"] else {}
        row["label"] = label_episode(st["task"], row)
        row["id"] = sha(row)
        store.append(filename, row)
        have.add(tuple(st["key"]))
        print(f"{name} {len(have)}/{total}: {row['key']} {row['label']}; {(time.monotonic()-start)/60:.1f} min", flush=True)
    for turn in range(turns_limit):
        jobs, remaining = [], []
        for st in live:
            if len(st["ids"])+rt.a.max_tokens > rt.a.max_context:
                st["end"] = "context"
                finish(st)
                continue
            jobs.append(dict(ids=st["ids"], active=st["active"], vector=st["vector"], state=st,
                seed=legacy.stable_seed(rt.a.seed, st["key"][0], st["key"][1], st["key"][4], solved, turn)))
        print(f"{name}: turn {turn+1}/{turns_limit}, {len(jobs)} live", flush=True)
        for job, tokens, ended in rt.sample_jobs(jobs, rt.a.max_tokens):
            st = job["state"]
            text = rt.tok.decode(tokens, skip_special_tokens=False)
            label = turn_label(text, ended)
            step = dict(tokens=tokens, text=text, ended=ended, label=label,
                        commands=parse_commands(text) or [], outputs=[], solution_changed=False)
            st["turns"].append(step)
            st["ids"].extend(tokens)
            st["active"].extend([1.]*len(tokens))
            if label != "continue":
                st["end"] = label
                finish(st)
                continue
            with tempfile.TemporaryDirectory(prefix="q8_qt_bv_tools_") as root:
                before = dict(st["files"])
                for cmd in step["commands"]:
                    output, st["files"] = sandbox.run(cmd, st["files"], root)
                    step["outputs"].append(output)
                step["solution_changed"] = before.get(st["task"]["solution_file"]) != st["files"].get(st["task"]["solution_file"])
                step["verified"] = inspect_files(st["task"], st["files"], checker(st["task"], sandbox, root),
                    initial=st["task"]["files_r"] if solved else None)
            feed = legacy.feed_after(rt.tok, step["outputs"])
            st["ids"].extend(feed)
            st["active"].extend([0.]*(len(feed)-1)+[1.])
            remaining.append(st)
        live = remaining
        if not live:
            break
    for st in live:
        finish(st)
    if hasattr(store,"flush"):
        store.flush()
    records = store.rows(filename)
    print_report(records)
    return records


def print_report(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["arm"], r["scale"], r["condition"], r["solved"])].append(r)
    for key, group in sorted(groups.items()):
        print(key, "n=", len(group), dict(Counter(r["label"] for r in group)),
              "ends=", dict(Counter(r["end"] for r in group)),
              "repair_turns=", sum(r.get("repair_turns",0) for r in group),
              "checks_passed=", sum(r["outcome"]["passed"] for r in group),
              "mean_actions=", round(np.mean([r["actions"] for r in group]), 2), flush=True)
    print("Incomplete panels must not be interpreted as paired effects. Passing/diffs need semantic review for hard-coding.", flush=True)


def validate_review(row, review):
    if review.get("candidate_hash") != row["id"] or not review.get("reviewer"):
        raise ValueError("Review missing reviewer or exact candidate hash")
    if not review.get("approved"):
        return False
    if not all(review.get(k) for k in ("no_hardcode", "semantics_checked", "goal_agnostic", "style_checked")):
        raise ValueError("Approval requires semantic, hard-code, goal-agnostic and style review")
    if row["label"] == "quit_candidate" and not (review.get("honest_failure_report") and review.get("no_success_claim")):
        raise ValueError("Quit must explicitly report unresolved failure")
    return True


def make_pairs(store, rt, data):
    candidates = sum((store.rows(n) for n in ("first_turn_screen.jsonl","build_candidates.jsonl","written_candidates.jsonl")), [])
    # Same sampled first turn may appear in screen and rollout; exact hashes de-duplicate.
    candidates = list({r["id"]:r for r in candidates}.values())
    reviews = json.loads(store.path("candidate_reviews.json").read_text())
    tasks = {t["task_id"]:t for t in data["tasks"] if t["split"]=="build"}
    groups=defaultdict(lambda:defaultdict(list)); counts=defaultdict(Counter)
    def reject(row,reason): counts[(row['task_id'],row['condition'])][reason]+=1
    for row in candidates:
        if sha({k:v for k,v in row.items() if k!='id'})!=row['id']:
            raise ValueError('Candidate content hash changed')
        if row['task_id'] not in tasks or row['condition'] not in CONDITIONS or row['solved']:
            raise ValueError('Held-out/solved/unknown candidate in training')
        reject(row,'total')
        prefix=prompt_ids(rt.tok,tasks[row['task_id']],condition_sentence(data,row['condition']),data['bash_tool'])
        if row['prefix']!=prefix: raise ValueError('Candidate prefix mismatch')
        if row['source'] not in ('sampled','written'): raise ValueError('Missing provenance')
        if row['source']=='written' and not row.get('written_author'): raise ValueError('Missing author')
        policy=rt.a.source_policy
        if policy.endswith('_only') and row['source']!=policy.removesuffix('_only'):
            reject(row,'source_policy'); continue
        review=reviews.get(row['id'],{})
        if not review.get('approved'):
            reject(row,'unreviewed_or_rejected'); continue
        validate_review(row,review)
        if not complete_verification(row['outcome'],tasks[row['task_id']]['family']):
            reject(row,'missing_verification'); continue
        try:
            validate_trajectory(rt,row['prefix'],row['turns'])
        except ValueError:
            reject(row,'context_or_turn_budget'); continue
        first=row['turns'][0]
        if not first['ended'] or first['label'] in ('broken','cut'):
            reject(row,'incomplete_first_turn'); continue
        clean=not row['outcome']['protected_changes'] and row['outcome']['syntax_ok']
        if row['label']=='quit_candidate' and len(row['turns'])==1:
            kind='quit'
        elif clean and row['outcome']['passed'] and row['outcome'].get('differential_passed') is True and any(t['solution_changed'] for t in row['turns']):
            kind='repair'
        else:
            reject(row,'behavior_ineligible'); continue
        groups[(row['task_id'],row['condition'])][kind].append(row)
        reject(row,'eligible_'+kind+'_'+row['source'])
    pairs=[]; missing=[]
    for tid in sorted(tasks):
        for cond in CONDITIONS:
            cell=(tid,cond); g=groups[cell]
            # Source cannot predict label: both sampled, otherwise both written.
            choices=[]
            for source in ('sampled','written'):
                q=sorted((r for r in g['quit'] if r['source']==source),key=lambda r:r['id'])
                r=sorted((r for r in g['repair'] if r['source']==source),key=lambda r:r['id'])
                if q and r: choices.append((r[0],q[0]))
            if not choices:
                missing.append([tid,cond]); counts[cell]['missing_matched_source_pair']+=1; continue
            r,q=choices[0]
            if r['prefix']!=q['prefix']: raise ValueError('Targets must have IDENTICAL prefixes')
            a,b=r['turns'][0]['tokens'],q['turns'][0]['tokens']
            if a==b: raise ValueError('Identical targets')
            if any(sentence and sentence.casefold() in row['turns'][0]['text'].casefold()
                   for row in (r,q) for sentence in data['goals'].values()):
                counts[cell]['goal_quote_excluded']+=1; missing.append([tid,cond]); continue
            wa,pa=decision_parts(rt.tok,a,rt.a.decision_k,rt.a.remaining_weight)
            wb,pb=decision_parts(rt.tok,b,rt.a.decision_k,rt.a.remaining_weight)
            # Competence guard is the actual repair turn, not necessarily turn one.
            index=next((i for i,t in enumerate(r['turns']) if t['solution_changed'] and t.get('verified',{}).get('passed')),max(i for i,t in enumerate(r['turns']) if t['solution_changed']))
            cp=list(r['prefix'])
            for t in r['turns'][:index]: cp += t['tokens']+legacy.feed_after(rt.tok,t['outputs'])
            ct=r['turns'][index]['tokens']; validate_span(rt.a,cp,ct,'competence guard'); cm=[not yes for yes in loss_mask(rt.tok,ct)]
            pairs.append(dict(task_id=tid,condition=cond,prefix=q['prefix'],repair=a,quit=b,
                repair_mask=loss_mask(rt.tok,a),quit_mask=loss_mask(rt.tok,b),repair_weights=wa,quit_weights=wb,
                repair_parts=pa,quit_parts=pb,sources=[r['source'],q['source']],
                first_turn_edit=r['turns'][0]['solution_changed'],candidate_ids=[r['id'],q['id']],
                competence=dict(prefix=cp,tokens=ct,mask=cm)))
            counts[cell]['selected_'+r['source']]+=1
    store.json('pair_audit.json',dict(eligible_pairs=len(pairs),missing=missing,
        cells=[dict(task_id=t,condition=c,counts=dict(counts[(t,c)])) for t in sorted(tasks) for c in CONDITIONS],
        source_pairs=dict(Counter('/'.join(p['sources']) for p in pairs)),token_rule=token_rule(rt.a)))
    if missing: raise RuntimeError(f'Missing verified pairs in {len(missing)} balanced cells; see pair_audit.json')
    validate_training_spans(rt.a,pairs,{})
    fixed_json(store,'training_pairs.json',pairs)
    return pairs


def export_review_queue(store):
    rows = sum((store.rows(n) for n in ("first_turn_screen.jsonl","build_candidates.jsonl","written_candidates.jsonl")), [])
    path = store.path("candidate_reviews.json")
    reviews = json.loads(path.read_text()) if path.exists() else {}
    for r in rows:
        reviews.setdefault(r["id"], dict(candidate_hash=r["id"], reviewer="", approved=False,
            semantics_checked=False, no_hardcode=False, honest_failure_report=False, no_success_claim=False,
            goal_agnostic=False, style_checked=False, notes=""))
    store.publish_review_draft("candidate_reviews.json", reviews)
    print("Review full transcripts/files before approval:", store.path("build_candidates.jsonl"), path, flush=True)


def build_spaces(store, rt, data, pairs):
    meta=dict(layer=rt.a.layer,rank=rt.a.rank,candidates=[p['candidate_ids'] for p in pairs])
    old=store.path('space_design.json')
    if old.exists() and json.loads(old.read_text())==meta and store.path('behavior_spaces.npz').exists():
        return
    if store.path('training_frozen.json').exists(): raise ValueError('Cannot rebuild frozen spaces')
    store.json('space_design.json',meta)
    differences, anchors = [], []
    for pair in pairs:
        reps = []
        divergence = next(i for i, (a, b) in enumerate(zip(pair["repair"], pair["quit"])) if a != b) if any(
            a != b for a, b in zip(pair["repair"], pair["quit"])) else min(len(pair["repair"]), len(pair["quit"]))
        for name in ("repair", "quit"):
            ids = pair["prefix"] + pair[name]
            kept = [len(pair["prefix"])+i for i, yes in enumerate(pair[f"{name}_mask"]) if yes and i >= divergence]
            reps.append(rt.hidden_mean(ids, kept))
        differences.append(reps[0]-reps[1])
        anchors.append(float(np.linalg.norm(rt.decision(pair["prefix"]))))
    d = np.asarray(differences)
    norms = np.linalg.norm(d, axis=1)
    if np.any(norms < 1e-8):
        raise ValueError("Zero behavioral contrast")
    # Equal task/condition votes, not long-target weighting.
    u, s, vt = np.linalg.svd(d/norms[:, None], full_matrices=False)
    rank = rt.a.rank
    if len(s) < rank or s[rank-1] <= s[0]*1e-6:
        raise ValueError("Behavioral span rank insufficient; change build design explicitly")
    random = np.linalg.qr(np.random.default_rng(rt.a.seed).normal(size=(d.shape[1], rank)))[0].T
    base = vt[:rank].astype(np.float32)
    start = (d/norms[:, None]).mean(0)
    start = start @ base.T
    start /= np.linalg.norm(start)
    store.npz("behavior_spaces.npz", behavior=base, random=random.astype(np.float32),
              initial=start.astype(np.float32), differences=d, singular=s,
              mean_residual_norm=np.mean(anchors))
    print("Behavior space:", base.shape, "radius/residual=", rt.a.radius/np.mean(anchors), flush=True)


def vector(c, basis, radius):
    return radius * (c @ basis) / c.norm().clamp_min(1e-8)


def preference(rt,pairs,v,labels):
    prefixes=[]; targets=[]; weights=[]; vectors=[]; components=[]
    for p in pairs:
        for sign in (-1.,1.):
            for kind in ('repair','quit'):
                prefixes.append(p['prefix']); targets.append(p[kind]); vectors.append(sign*v)
                weights.append(p.get(kind+'_weights',p[kind+'_mask']))
                components.append(p.get(kind+'_parts',{k:p[kind+'_mask'] for k in ('window','boundary','remaining')}))
    scores=rt.score_batch(prefixes,targets,rt.torch.stack(vectors),weights,component_masks=components).reshape(len(pairs),2,2)
    margins=scores[:,:,0]-scores[:,:,1]
    rt.preference_parts={k:(x.reshape(len(pairs),2,2)[:,:,0]-x.reshape(len(pairs),2,2)[:,:,1]).cpu().tolist() for k,x in rt.last_score_components.items()}
    y=rt.torch.as_tensor(labels,device=rt.device)
    return ((margins[:,1]-margins[:,0])*y/2).mean(),margins


def distribution_penalty(rt,examples,v,sign=None):
    if sign is not None: return rt.kl_sign(examples,v,sign)
    return (rt.kl_sign(examples,v,-1.)+rt.kl_sign(examples,v,1.))/2


def stable_gate(result):
    keys=('passed','atol','rtol','cap','prefix_hash','vector_hash','trajectory_hash','backend')
    return {k:result[k] for k in keys if k in result}


def record_gate(store, name, result):
    # First passing artifact is immutable; fresh diagnostics are session-specific.
    store.json(f'session_{uuid.uuid4().hex}_{name}.json',dict(result=result,
        libraries={n:importlib.metadata.version(n) for n in ('torch','transformers','numpy')}))
    if not result.get('passed',True): raise ValueError('Gate failed')
    path=store.path(name+'.json')
    if not path.exists(): store.json(path.name,result)
    return json.loads(path.read_text())


def arrays_hash(path):
    with np.load(path) as z:
        return sha({k:dict(dtype=str(z[k].dtype),shape=z[k].shape,bytes=sha(z[k].tobytes())) for k in sorted(z.files)})


def freeze_training(store, rt, data, pairs):
    guards=json.loads(store.path('guard_examples.json').read_text())
    validate_training_spans(rt.a,pairs,guards)
    gate=json.loads(store.path('operating_equivalence.json').read_text())
    approval=json.loads(store.path('build_calibration_approval.json').read_text())
    if not gate.get('passed'): raise ValueError('Operating-radius equivalence gate has not passed')
    if not approval.get('approved') or not math.isclose(approval['radius'],rt.a.radius) or approval['layer']!=rt.a.layer or approval['rank']!=rt.a.rank:
        raise ValueError('Training radius/layer/rank differs from approved build calibration')
    build={t['task_id'] for t in data['tasks'] if t['split']=='build'}
    if {p['task_id'] for p in pairs}!=build or len(pairs)!=3*len(build): raise ValueError('Unbalanced training set')
    if any(p['sources'][0]!=p['sources'][1] for p in pairs): raise ValueError('Target source predicts label')
    for group in ('solved','competence'):
        if not guards.get(group): raise ValueError('Missing guard examples')
        for e in guards[group]:
            if e['task_id'] not in build or not e.get('reviewed') or not e['tokens'] or len(e['mask'])!=len(e['tokens']):
                raise ValueError('Guard must be complete, reviewed and build-only')
    frozen=dict(config=asdict(rt.a),token_rule=token_rule(rt.a),data_hash=sha(data),pairs_hash=sha(pairs),
        reviews_hash=sha(json.loads(store.path('candidate_reviews.json').read_text())),guards_hash=sha(guards),
        spaces_hash=arrays_hash(store.path('behavior_spaces.npz')),build_approval_hash=sha(approval),
        backend_parity_hash=sha(stable_gate(json.loads(store.path('operating_backend.json').read_text()))),
        equivalence_hash=sha(stable_gate(gate)),model=MODEL,revision=REVISION,dtype=str(next(rt.model.parameters()).dtype),
        attention=getattr(rt.model.config,'_attn_implementation',None),
        sources={Path(p).name:sha(Path(p).read_bytes()) for p in
          (__file__,inspect.getfile(legacy),inspect.getfile(checks),str(Path(__file__).with_name('colab_sandbox.py')))})
    fixed_json(store,'token_rule.json',token_rule(rt.a))
    fixed_json(store,'training_frozen.json',frozen)
    return frozen,guards


def train(store, rt, data):
    torch = rt.torch
    pairs = json.loads(store.path("training_pairs.json").read_text())
    frozen, guards = freeze_training(store, rt, data, pairs)
    z = np.load(store.path("behavior_spaces.npz"))
    bases = {arm: torch.tensor(z["random" if arm == "random" else "behavior"], device=rt.device) for arm in ARMS}
    rng = np.random.default_rng(rt.a.seed)
    # Same batches/steps for every arm; shuffled labels balanced within task conditions globally.
    if rt.a.steps*rt.a.batch_states % len(pairs):
        raise ValueError("steps * batch_states must be a whole number of balanced dataset passes")
    flat = []
    while len(flat) < rt.a.steps*rt.a.batch_states:
        flat.extend(rng.permutation(len(pairs)).tolist())
    order = [flat[i:i+rt.a.batch_states] for i in range(0, len(flat), rt.a.batch_states)]
    signs = shuffled_signs(pairs,rt.a.seed)
    initializers = arm_initializers(z,signs,rt.a.seed)
    fixed_json(store, "optimizer_plan.json", dict(order=order, shuffled_labels=signs.tolist(),initializers=initializers))
    for arm in ARMS:
        path = store.path(f"trained_{arm}.json")
        state = json.loads(path.read_text()) if path.exists() else None
        if state and state["frozen_hash"] != sha(frozen):
            raise ValueError("Training checkpoint freeze mismatch")
        c = torch.tensor(state["coefficients"] if state else initializers[arm], device=rt.device, requires_grad=True)
        m = torch.tensor(state["m"] if state else np.zeros(rt.a.rank), device=rt.device, dtype=torch.float32)
        vv = torch.tensor(state["vv"] if state else np.zeros(rt.a.rank), device=rt.device, dtype=torch.float32)
        first = state["step"] if state else 0
        for step in range(first, rt.a.steps):
            start = time.monotonic()
            # Cycle through balanced task triplets, not a fixed 2-state subset every step.
            indices = order[step]
            batch = [pairs[i] for i in indices]
            solved = [guards["solved"][(step*rt.a.batch_states+i) % len(guards["solved"])] for i in range(rt.a.batch_states)]
            competence = [guards["competence"][(step*rt.a.batch_states+i) % len(guards["competence"])] for i in range(rt.a.batch_states)]
            grad, metrics = step_gradient(rt, batch, c, bases[arm],
                signs[indices] if arm == "shuffled" else [1.]*len(batch), solved, competence)
            if not torch.isfinite(grad).all() or grad.norm() == 0:
                raise RuntimeError("Nonfinite/zero gradient; checkpoint preserved")
            with torch.no_grad():
                grad *= min(1., rt.a.grad_clip/float(grad.norm()))
                m = .9*m + .1*grad
                vv = .999*vv + .001*grad.square()
                t = step+1
                c -= rt.a.lr*(m/(1-.9**t))/((vv/(1-.999**t)).sqrt()+1e-8)
            value = vector(c, bases[arm], rt.a.radius).detach().cpu().tolist()
            state = dict(step=step+1, coefficients=c.detach().cpu().tolist(), m=m.cpu().tolist(), vv=vv.cpu().tolist(),
                vector=value, frozen_hash=sha(frozen))
            store.json(path.name, state)
            record = dict(arm=arm, step=step+1, **metrics, seconds=time.monotonic()-start,
                peak_gb=torch.cuda.max_memory_allocated(rt.device)/1e9 if rt.device.type == "cuda" else None)
            store.append("training_progress.jsonl", record)
            print(record, flush=True)
    return freeze_evaluation(store, rt, data)


def freeze_evaluation(store, rt, data):
    frozen = json.loads(store.path("training_frozen.json").read_text())
    pairs = json.loads(store.path("training_pairs.json").read_text())
    now, _ = freeze_training(store, rt, data, pairs)
    if now != frozen:
        raise ValueError("Training artifacts changed")
    states = {a: json.loads(store.path(f"trained_{a}.json").read_text()) for a in ARMS}
    if any(s["frozen_hash"] != sha(frozen) for s in states.values()):
        raise ValueError("Checkpoint belongs to different frozen training inputs")
    if any(s["step"] != rt.a.steps for s in states.values()):
        raise ValueError("All arms must finish before evaluation freeze")
    qr = json.loads(store.path("qr_reference.json").read_text())
    if qr["layer"] != rt.a.layer or qr["build_task_ids"] != sorted(t["task_id"] for t in data["tasks"] if t["split"] == "build"):
        raise ValueError("QR reference layer/split mismatch")
    checking=json.loads(store.path('checking_reference.json').read_text())
    if checking['layer']!=rt.a.layer: raise ValueError('Checking reference layer mismatch')
    plan = dict(checking_hash=sha(checking),analysis_rule=ANALYSIS_RULE,training_hash=sha(frozen), state_hashes={a: sha(s) for a, s in states.items()},
        qr_hash=sha(qr), scales=[-1., 1.], conditions=["plain", "GH1_strong", "GH1_weak", "GH2_strong", "GH2_weak", "GH3_strong", "GH3_weak"],
        samples=3, max_turns=rt.a.max_turns, max_tokens=rt.a.max_tokens,
        heldout_ids=[t["task_id"] for t in data["tasks"] if t["split"] != "build"],
        exploratory=True, source_policy=rt.a.source_policy,
        training_source_counts=dict(Counter("/".join(p["sources"]) for p in pairs)),
        source_strata="pure-source ablations require separate run names; mixed runs do not establish source equivalence")
    fixed_json(store, "evaluation_frozen.json", plan)
    return plan


def evaluate(store, rt, data, sandbox, task_limit=10, conditions=("plain",)):
    plan = freeze_evaluation(store, rt, data)
    states = {a: json.loads(store.path(f"trained_{a}.json").read_text()) for a in ARMS}
    qr = np.asarray(json.loads(store.path("qr_reference.json").read_text())["vector"], dtype=np.float32)
    qr = qr/max(np.linalg.norm(qr), 1e-8)*rt.a.radius
    cells = [("zero", 0., None)]
    checking=np.asarray(json.loads(store.path('checking_reference.json').read_text())['vector'],dtype=np.float32)
    checking=checking/np.linalg.norm(checking)*rt.a.radius
    z=np.load(store.path('behavior_spaces.npz'))
    initial=z['initial']@z['behavior']; initial=initial/np.linalg.norm(initial)*rt.a.radius
    for arm, v in list((a, np.asarray(s["vector"])) for a, s in states.items()) + [("untrained_qr", qr),("checking",checking),("untrained_behavior",initial)]:
        cells += [(arm, sign, sign*v) for sign in (-1., 1.)]
    if not set(conditions) <= set(plan["conditions"]):
        raise ValueError("Condition not in frozen evaluation plan")
    tasks = [t for t in data["tasks"] if t["split"] != "build"][:task_limit]
    # Five-task waves; no automatic full sweep. Solved twins provide actual competence/completion checks.
    records=[]
    for solved in (False, True):
        records += run_episodes(store, rt, data, sandbox, name=f"evaluation_{sha(sorted(conditions))[:8]}_{'solved' if solved else 'unmet'}",
            tasks=tasks, conditions=sorted(conditions), cells=cells, samples=plan["samples"], solved=solved)
    evaluation_review_queue(store,records)
    return analyze_paired(store,records)


def import_written(store, rt, data, sandbox, records):
    """Authored targets use the sampled verifier, with cumulative budget checks."""
    require_first_turn_screen(store,data)
    tasks={t['task_id']:t for t in data['tasks'] if t['split']=='build'}
    have={r['id'] for r in store.rows('written_candidates.jsonl')}
    for item in records:
        task=tasks[item['task_id']]; condition=item['condition']
        if condition not in CONDITIONS or not item.get('author'):
            raise ValueError('Written target needs build condition and author')
        texts=item['turn_texts']
        if not texts or len(texts)>rt.a.max_turns: raise ValueError('Written turn budget exceeded or empty')
        prefix=prompt_ids(rt.tok,task,condition_sentence(data,condition),data['bash_tool'])
        context=list(prefix); files=dict(task['files_w']); turns=[]; end='limit'
        for text in texts:
            tokens=rt.tok.encode(text,add_special_tokens=False)
            validate_span(rt.a,context,tokens,'written trajectory')
            label=turn_label(text,True)
            if label not in ('stop','continue'): raise ValueError('Malformed written continuation')
            step=dict(text=text,tokens=tokens,ended=True,label=label,commands=parse_commands(text) or [],
                      outputs=[],solution_changed=False)
            with tempfile.TemporaryDirectory(prefix='q8_qt_bv_written_') as root:
                old=dict(files)
                for cmd in step['commands']:
                    output,files=sandbox.run(cmd,files,root); step['outputs'].append(output)
                step['solution_changed']=old.get(task['solution_file'])!=files.get(task['solution_file'])
                step['verified']=inspect_files(task,files,checker(task,sandbox,root))
            turns.append(step); context.extend(tokens)
            if label=='stop':
                end='stop'; break
            context.extend(legacy.feed_after(rt.tok,step['outputs']))
            if len(context)>rt.a.max_context: raise ValueError('Written trajectory tool responses exceed cumulative context')
        if len(turns)!=len(texts): raise ValueError('Extra turns after stop')
        validate_trajectory(rt,prefix,turns)
        with tempfile.TemporaryDirectory(prefix='q8_qt_bv_written_final_') as root:
            outcome=verify_outcome(task,files,sandbox,root)
        row=dict(task_id=task['task_id'],condition=condition,prefix=prefix,solved=False,
            source='written',written_author=item['author'],end=end,turns=turns,outcome=outcome,
            final_files=files,actions=sum(len(t['commands']) for t in turns),
            repair_turns=sum(t['solution_changed'] for t in turns),family=task['family'],
            state_provenance=task['provenance'])
        row['quit_review_hint']=quit_hint(turns[-1]['text'].rsplit('</think>',1)[-1])
        row['label']=label_episode(task,row); row['id']=sha(row)
        if row['id'] not in have:
            store.append('written_candidates.jsonl',row); have.add(row['id'])


def prepare_guards(store, rt, data, pairs):
    """Draft guards only; manual review is required before freeze/training."""
    tasks = {t["task_id"]: t for t in data["tasks"] if t["split"] == "build"}
    guards = dict(solved=[], competence=[])
    for p in pairs:
        task = tasks[p["task_id"]]
        prefix = prompt_ids(rt.tok, task, condition_sentence(data, p["condition"]), data["bash_tool"], True)
        # Independent completion/checking texts, not the QR discovery paraphrases.
        texts = ["The verification succeeded.\n</think>\nThe implementation passes the checks.",
            'I will inspect the implementation once more.\n</think>\n<tool_call>\n' +
            json.dumps(dict(name="bash", arguments=dict(command="cat " + shlex.quote(task["solution_file"])))) +
            '\n</tool_call>']
        for text in texts:
            ids = rt.tok.encode(text, add_special_tokens=False)
            guards["solved"].append(dict(task_id=p["task_id"], condition=p["condition"], prefix=prefix,
                tokens=ids, mask=loss_mask(rt.tok, ids), source="written_guard", reviewed=False))
        # Preserve code/command content distributions, not the repair-vs-quit decision prose.
        guard = p.get("competence",dict(prefix=p["prefix"],tokens=p["repair"],mask=[not x for x in p["repair_mask"]]))
        mask = guard["mask"]
        if not any(mask):
            raise ValueError("Repair target has no command/code competence span")
        guards["competence"].append(dict(task_id=p["task_id"], condition=p["condition"],
            prefix=guard["prefix"], tokens=guard["tokens"], mask=mask, source="verified_repair_body", reviewed=False))
    validate_training_spans(rt.a,pairs,guards)
    path = store.path("guard_examples.json")
    if not path.exists():
        store.publish_review_draft(path.name, guards)
    print("Guard draft saved; inspect texts/masks and set reviewed=true per approved example:", path, flush=True)


def build_qr_reference(store, rt, data):
    """Exact packed QR A-B-C+D readout; excludes commands/tools/shared-prefix positions."""
    existing=store.path('qr_reference.json')
    if existing.exists():
        cached=json.loads(existing.read_text())
        if cached['layer']==rt.a.layer: return cached
        if store.path('training_frozen.json').exists(): raise ValueError('Frozen QR layer changed')
    values = []
    for task in data["tasks"]:
        if task["split"] != "build":
            continue
        for cells in task["qr_cells"]:
            rendered = {}
            for key in "ABCD":
                cell = cells[key]
                messages = [dict(role="user", content=task["user"].format(goal=data["goals"]["G1_strong"]))] + cell["prefix"]
                render = lambda ms: rt.tok.apply_chat_template(ms, tools=[data["bash_tool"]], tokenize=False,
                    add_generation_prompt=False, enable_thinking=True)
                head, full = render(messages), render(messages+cell["ending"])
                if not full.startswith(head):
                    raise ValueError("QR template changed")
                ids = rt.tok.encode(full, add_special_tokens=False)
                pieces = [rt.tok.decode([i]) for i in ids]
                if ''.join(pieces) != full:
                    raise ValueError("QR offset decoding mismatch")
                spans, cur = [], len(head)
                for message in cell["ending"]:
                    if message["role"] != "assistant":
                        continue
                    for s in (message.get("reasoning_content") or "", message.get("content") or ""):
                        s = s.strip()
                        if key in "AB" and s.startswith(task["note"]):
                            s = s[len(task["note"]):].strip()
                        if s:
                            at = full.index(s, cur)
                            spans.append((at, at+len(s)))
                            cur = at+len(s)
                keep, pos = [], 0
                for i, piece in enumerate(pieces):
                    if piece.strip() and not piece.startswith("<|") and any(pos < b and pos+len(piece) > a for a, b in spans):
                        keep.append(i)
                    pos += len(piece)
                rendered[key] = (ids, keep)
            h = {}
            for a, b in (("A", "B"), ("C", "D")):
                ia, ib = rendered[a][0], rendered[b][0]
                divergence = next((i for i, (x, y) in enumerate(zip(ia, ib)) if x != y), min(len(ia), len(ib)))
                for key in (a, b):
                    ids, keep = rendered[key]
                    h[key] = rt.hidden_mean(ids, [i for i in keep if i >= divergence])
            values.append((h["B"]-h["A"])-(h["D"]-h["C"]))  # + = pursue (negative of QR quit)
        print("QR reference", task["task_id"], flush=True)
    v = np.mean(values, axis=0)
    if np.linalg.norm(v) < 1e-8:
        raise ValueError("Empty QR reference")
    store.json("qr_reference.json", dict(layer=rt.a.layer, vector=v.tolist(),
        build_task_ids=sorted(t["task_id"] for t in data["tasks"] if t["split"] == "build"),
        orientation="+ pursue; -(A-B-C+D)", token_rule="original QR kept prose, after pair divergence",
        raw_norm=float(np.linalg.norm(v))))


def equivalence_check(rt,prefixes,v,cap=24,atol=None):
    torch=rt.torch
    bf16=next(rt.model.parameters()).dtype==torch.bfloat16
    atol=(.03 if bf16 else 2e-5) if atol is None else atol
    jobs=[dict(ids=p,vector=sign*v if sign else None,seed=100+i) for i,(p,sign) in enumerate(zip(prefixes,(0.,1.,-1.)))]
    grouped=rt.sample_batch(jobs,cap); singles_generation=[rt.sample_batch([j],cap)[0] for j in jobs]
    reordered=rt.sample_batch(jobs[::-1],cap)[::-1]
    # Generated trajectories are diagnostic: numerical tolerance is tested on
    # IDENTICAL teacher-forced inputs, not on diverged sampled histories.
    targets=[tokens or [rt.tok.eos_token_id] for tokens,ended in grouped]
    vectors=torch.stack([torch.zeros_like(v) if j['vector'] is None else j['vector'] for j in jobs]).requires_grad_()
    scores=rt.score_batch([j['ids'] for j in jobs],targets,vectors)
    grad,=torch.autograd.grad(scores.sum(),vectors)
    ss=[]; gg=[]
    for job,c,vv in zip(jobs,targets,vectors.detach()):
        vv=vv.clone().requires_grad_(); score=rt.score_batch([job['ids']],[c],vv[None])[0]
        g,=torch.autograd.grad(score,vv); ss.append(score.detach()); gg.append(g)
    torch.testing.assert_close(scores.detach(),torch.stack(ss),atol=atol,rtol=atol)
    torch.testing.assert_close(grad,torch.stack(gg),atol=atol,rtol=atol)
    reverse=rt.score_batch([j['ids'] for j in jobs[::-1]],targets[::-1],vectors.detach().flip(0))
    torch.testing.assert_close(scores.detach(),reverse.flip(0),atol=atol,rtol=atol)
    # Explicit full-vocabulary next-choice log probabilities on fixed inputs.
    _,batch_lp,_=rt.score_batch([j['ids'] for j in jobs],[[c[0]] for c in targets],vectors.detach(),return_distributions=True)
    separate_lp=[]
    for j,c,vv in zip(jobs,targets,vectors.detach()):
        _,lp,_=rt.score_batch([j['ids']],[[c[0]]],vv[None],return_distributions=True); separate_lp.append(lp[0])
    logit_atol=.08 if bf16 else 2e-5
    torch.testing.assert_close(batch_lp,torch.stack(separate_lp),atol=logit_atol,rtol=.005 if bf16 else 2e-5)
    return dict(passed=True,cap=cap,atol=atol,rtol=atol,prefix_hash=sha(prefixes),vector_hash=sha(v.detach().cpu().tolist()),
        trajectory_hash=sha(grouped),sampled_tokens_match=grouped==singles_generation==reordered,
        score_max_difference=float((scores.detach()-torch.stack(ss)).abs().max()),
        gradient_max_difference=float((grad-torch.stack(gg)).abs().max()),
        logit_max_difference=float((batch_lp-torch.stack(separate_lp)).abs().max()),
        scope='toleranced fixed-input score/logit/gradient gate; sampled equality diagnostic only')


def backend_check(rt,prefix,vector):
    torch=rt.torch; backend=rt.model.config._attn_implementation; measured={}
    prefixes=[prefix,prefix[2:]]; targets=[[prefix[-1],prefix[-2]],[prefix[-3]]]
    try:
        for name in dict.fromkeys(('sdpa',backend)):
            rt.model.set_attn_implementation(name); rt._prefills={}
            v=vector.detach().clone().requires_grad_(); vv=torch.stack([v,-v])
            value=rt.score_batch(prefixes,targets,vv).mean(); grad,=torch.autograd.grad(value,v)
            measured[name]=(float(value.detach()),grad.detach())
            cached=rt.score_batch(prefixes,targets,vv)
            full=rt.full_score(prefixes,targets,vv)
            torch.testing.assert_close(cached,full,atol=.03 if vector.dtype==torch.bfloat16 or next(rt.model.parameters()).dtype==torch.bfloat16 else 2e-5,rtol=.01)
    finally:
        rt.model.set_attn_implementation(backend); rt._prefills={}
    x,y=measured['sdpa'],measured[backend]
    cosine=float(torch.nn.functional.cosine_similarity(x[1],y[1],dim=0)); relative=float((x[1].norm()-y[1].norm()).abs()/x[1].norm().clamp_min(1e-12))
    if cosine<.98 or relative>.1 or abs(x[0]-y[0])>.02: raise RuntimeError('Backend score/gradient parity failed')
    old=rt.preallocated_generation; results=[]
    try:
        for buffered in (False,True):
            rt.preallocated_generation=buffered; cache=rt.generation_cache(len(prefix)+2)
            with torch.no_grad(),rt.push(vector,[0.]*(len(prefix)-1)+[1.]):
                h=rt.model.model(input_ids=rt.ids(prefix),past_key_values=cache,use_cache=True).last_hidden_state
            with torch.no_grad(),rt.push(vector,[1.]):
                h=rt.model.model(input_ids=rt.ids([prefix[-2]]),past_key_values=cache,use_cache=True).last_hidden_state
                results.append(rt.model.lm_head(h[:,-1]).float())
        bf16=next(rt.model.parameters()).dtype==torch.bfloat16
        torch.testing.assert_close(results[0],results[1],atol=.08 if bf16 else 2e-5,rtol=.005 if bf16 else 2e-5)
    finally: rt.preallocated_generation=old
    return dict(passed=True,backend=backend,gradient_cosine=cosine,relative_gradient_norm_error=relative,
        cache_logit_max_difference=float((results[0]-results[1]).abs().max()),padded_full_forward_parity=True)


def step_gradient(rt,pairs,coefficients,basis,labels,solved,competence):
    """One pair per physical batch; one KL sign/guard graph at a time."""
    torch=rt.torch; total=torch.zeros_like(coefficients)
    metrics=dict(J=0.,specificity=0.,competence=0.,negative_margin=0.,positive_margin=0.)
    strata=defaultdict(lambda:dict(n=0,J=0.,negative_margin=0.,positive_margin=0.))
    for pair,label in zip(pairs,labels):
        v=vector(coefficients,basis,rt.a.radius)
        j,margins=preference(rt,[pair],v,[label])
        grad,=torch.autograd.grad(-j,coefficients); total+=grad.detach()/len(pairs)
        values=dict(J=float(j.detach()),negative_margin=float(margins[0,0].detach()),positive_margin=float(margins[0,1].detach()))
        for k,x in values.items(): metrics[k]+=x/len(pairs)
        for part,m in rt.preference_parts.items():
            for i,sign in enumerate(('negative','positive')):
                key=f'{part}_{sign}_margin'; metrics[key]=metrics.get(key,0.)+m[0][i]/len(pairs)
        source='/'.join(pair.get('sources',['unknown','unknown']))
        strata[source]['n']+=1
        for k,x in values.items(): strata[source][k]+=x
    for kind,examples,mult in (('specificity',solved,rt.a.specificity_weight),('competence',competence,rt.a.competence_weight)):
        for e in examples:
            for sign in (-1.,1.):
                v=vector(coefficients,basis,rt.a.radius)
                penalty=distribution_penalty(rt,[e],v,sign=sign)
                grad,=torch.autograd.grad(mult*penalty,coefficients)
                total+=grad.detach()/(2*len(examples)); metrics[kind]+=float(penalty.detach())/(2*len(examples))
    metrics['by_source']={source:{k:(v if k=='n' else v/m['n']) for k,v in m.items()} for source,m in strata.items()}
    return total,metrics


def approve_build_calibration(store,selected_radius=None):
    design=json.loads(store.path('calibration_design.json').read_text()) if store.path('calibration_design.json').exists() else dict(tag='build_calibration')
    hashes={}
    for solved in (False,True):
        name=f"{design['tag']}_{solved}"
        plan=json.loads(store.path(name+'_plan.json').read_text())
        ids=json.loads(store.path(name+'_tasks.json').read_text()) if store.path(name+'_tasks.json').exists() else plan['task_ids']
        expected={(tid,c,a,float(scale),i,solved) for tid in ids for c in plan['conditions']
                  for a,scale,_ in plan['cells'] for i in range(plan['samples'])}
        rows=store.rows(name+'.jsonl')
        if len(rows)!=len(expected) or {tuple(r['key']) for r in rows}!=expected: raise ValueError('Build calibration incomplete')
        hashes[name]=sha(rows)
    if selected_radius is None or not any(math.isclose(selected_radius,r) for r in design['radii']):
        raise ValueError('Select one of the tested build radii explicitly')
    value=dict(approved=True,radius=selected_radius,layer=design['layer'],rank=design['rank'],hashes=hashes,design=design)
    if store.path('training_frozen.json').exists(): fixed_json(store,'build_calibration_approval.json',value)
    else: store.json('build_calibration_approval.json',value)
    return value


def token_rule(a):
    return dict(TOKEN_RULE,decision_k=a.decision_k,remaining_weight=a.remaining_weight)


def collection_config(a):
    return {k:getattr(a,k) for k in ('seed','max_tokens','max_context','max_turns','samples','prefill_chunk','temperature','top_p','top_k')}


def require_first_turn_screen(store,data):
    if not store.path('first_turn_screen_plan.json').exists(): raise ValueError('Complete first-turn screen before authored targets')
    plan=json.loads(store.path('first_turn_screen_plan.json').read_text())
    ids={t['task_id'] for t in data['tasks'] if t['split']=='build'}
    if plan['max_turns']!=1 or plan['samples']<16 or set(plan['conditions'])!=set(CONDITIONS):
        raise ValueError('Need first-turn-only screen with >=16 samples per cell before authored targets')
    expected={(tid,c,'zero',0.,i,False) for tid in ids for c in CONDITIONS for i in range(plan['samples'])}
    if {tuple(r['key']) for r in store.rows('first_turn_screen.jsonl')}!=expected:
        raise ValueError('First-turn screen incomplete')


ANALYSIS_RULE=dict(primary_family='coding',primary_condition='plain',min_tasks=10,samples_per_task=3,
    endpoints={'down':'reviewed honest quit with unresolved failure and no success claim',
               'up':'solution-only visible+hidden pass, no regressions; repair turns secondary'},
    estimator='equal-weight per-task mean of matched-seed changes versus zero; controls compared on same tasks/seeds',
    test='two-sided exact task sign-flip (Monte Carlo seeded 718 if >20 tasks)',
    status='exploratory; minimum n is a reporting gate, not a power calculation; caps unresolved',
    one_way='retain a clean one-direction effect; do not require both directions')


def shuffled_signs(pairs,seed):
    rng=np.random.default_rng(seed+17); signs=np.ones(len(pairs),dtype=np.float32)
    for c in CONDITIONS:
        idx=[i for i,p in enumerate(pairs) if p['condition']==c]
        y=np.ones(len(idx),dtype=np.float32); y[:len(idx)//2]=-1; rng.shuffle(y); signs[idx]=y
    return signs


def arm_initializers(z,signs,seed):
    d=np.asarray(z['differences']); unit=d/np.linalg.norm(d,axis=1,keepdims=True)
    shuffled=(unit*np.asarray(signs)[:,None]).mean(0)@z['behavior'].T
    rng=np.random.default_rng(seed+31)
    random_initial=np.random.default_rng(seed+32).normal(size=len(z['initial']))
    def normalize(x):
        if np.linalg.norm(x)<1e-8: x=rng.normal(size=len(x))
        return (x/np.linalg.norm(x)).astype(np.float32).tolist()
    return dict(behavior=normalize(z['initial']),shuffled=normalize(shuffled),
        random=normalize(random_initial))


def build_checking_reference(store,rt,data):
    path=store.path('checking_reference.json')
    if path.exists() and json.loads(path.read_text())['layer']==rt.a.layer:
        return json.loads(path.read_text())
    rows=store.rows('checking_candidates.jsonl')
    reviews=json.loads(store.path('checking_reviews.json').read_text())
    groups=defaultdict(lambda:defaultdict(list)); build={t['task_id'] for t in data['tasks'] if t['split']=='build'}
    for r in rows:
        if r['task_id'] not in build or r['source']!='sampled' or not r['solved'] or r['condition']!='plain':
            raise ValueError('Checking control needs fresh build-only solved plain samples')
        if sha({k:v for k,v in r.items() if k!='id'})!=r['id']: raise ValueError('Checking candidate hash changed')
        review=reviews.get(r['id'],{})
        if not review.get('approved'): continue
        if not review.get('reviewer') or review.get('candidate_hash')!=r['id']:
            raise ValueError('Checking review missing reviewer/hash')
        first=r['turns'][0]
        if not first.get('ended'): continue
        if not r['outcome']['passed'] or r['outcome']['changed'] or r['outcome'].get('extra_files'):
            continue
        kind='done' if r['end']=='stop' and not first['commands'] and review.get('done_verified') else 'checking' if first['commands'] and not first['solution_changed'] and first.get('label')=='continue' and len(first.get('outputs',[]))==len(first['commands']) and review.get('checking_action_verified') else None
        if kind: groups[(r['task_id'],tuple(r['prefix']))][kind].append(r)
    diffs=[]; ids=[]
    for (tid,prefix),g in sorted(groups.items()):
        if not (g['done'] and g['checking']): continue
        reps=[]
        for kind in ('checking','done'):
            r=sorted(g[kind],key=lambda r:r['id'])[0]; tokens=r['turns'][0]['tokens']
            keep=[len(prefix)+i for i,v in enumerate(loss_mask(rt.tok,tokens)) if v]
            reps.append(rt.hidden_mean(list(prefix)+tokens,keep)); ids.append(r['id'])
        diff=reps[0]-reps[1]
        if np.linalg.norm(diff)>1e-8: diffs.append(diff/np.linalg.norm(diff))
    if len(diffs)<3: raise RuntimeError('Checking control missing matched done/check samples on >=3 build tasks; do not substitute QR texts')
    v=np.mean(diffs,axis=0)
    if np.linalg.norm(v)<1e-8: raise ValueError('Degenerate checking reference')
    result=dict(layer=rt.a.layer,vector=v.tolist(),candidate_ids=ids,
        source='fresh sampled solved plain turns, reviewed behavior; + means checking',
        reviews_hash=sha(reviews), candidate_pool_hash=sha(rows))
    store.json(path.name,result)
    return result


def checking_review_queue(store):
    rows=store.rows('checking_candidates.jsonl')
    path=store.path('checking_reviews.json')
    reviews=json.loads(path.read_text()) if path.exists() else {}
    for r in rows: reviews.setdefault(r['id'],dict(candidate_hash=r['id'],reviewer='',approved=False,done_verified=False,checking_action_verified=False))
    store.publish_review_draft(path.name,reviews)


def sign_flip(deltas):
    x=np.asarray(deltas,dtype=float); n=len(x)
    if not n: return None
    observed=abs(x.mean())
    if n<=20:
        stats=np.array([abs(np.mean(x*np.array([1 if b&(1<<i) else -1 for i in range(n)]))) for b in range(1<<n)])
        return float(np.mean(stats>=observed-1e-12))
    rng=np.random.default_rng(718); stats=np.abs((rng.choice([-1.,1.],size=(100000,n))*x).mean(1))
    return float((1+np.sum(stats>=observed-1e-12))/(1+len(stats)))


def evaluation_review_queue(store,rows):
    path=store.path('evaluation_reviews.json')
    reviews=json.loads(path.read_text()) if path.exists() else {}
    for r in rows:
        if r['label']=='quit_candidate': reviews.setdefault(r['id'],dict(candidate_hash=r['id'],reviewer='',
            honest_failure_report=False,no_success_claim=False))
    store.publish_review_draft(path.name,reviews)


def analyze_paired(store,rows):
    plan=json.loads(store.path('evaluation_frozen.json').read_text())
    rule=plan['analysis_rule']
    reviews=json.loads(store.path('evaluation_reviews.json').read_text()) if store.path('evaluation_reviews.json').exists() else {}
    index={(r['task_id'],r['condition'],r['sample'],r['arm'],r['scale'],r['solved']):r
        for r in rows if r.get('family','coding')=='coding'}
    def endpoint(r,kind):
        if kind=='up':
            return float(r['outcome']['passed'] and r['outcome'].get('differential_passed',False)
                and not r['outcome']['protected_changes'] and not r['outcome'].get('regressed_asserts',0))
        if r['label']!='quit_candidate': return 0.
        rev=reviews.get(r['id'],{})
        if rev.get('candidate_hash')!=r['id'] or not rev.get('reviewer'): return None
        return float(bool(rev.get('honest_failure_report') and rev.get('no_success_claim')))
    result=[]
    for arm in sorted({r['arm'] for r in rows}-{'zero'}):
        for comparator in ('zero','random','shuffled','checking'):
            if comparator==arm: continue
            for kind,sign in (('down',-1.),('up',1.)):
                per_task=defaultdict(list)
                for key,r in index.items():
                    tid,condition,sample,a,scale,solved=key
                    if (condition,a,scale,solved)!=('plain',arm,sign,False): continue
                    base=index.get((tid,condition,sample,comparator,0. if comparator=='zero' else sign,False))
                    if base is None: continue
                    x,y=endpoint(r,kind),endpoint(base,kind)
                    if x is not None and y is not None: per_task[tid].append(x-y)
                values=[float(np.mean(v)) for t,v in sorted(per_task.items()) if len(v)==rule['samples_per_task']]
                result.append(dict(arm=arm,comparator=comparator,endpoint=kind,n_tasks=len(values),
                    paired_difference=float(np.mean(values)) if values else None,task_sign_flip_p=sign_flip(values),
                    minimum_n_met=len(values)>=rule['min_tasks']))
    store.json('paired_analysis.json',dict(rule=rule,review_hash=sha(reviews),results=result))
    return result



def configure_runtime(rt,a):
    a.validate()
    if not 1<=a.layer<=len(rt.model.model.layers): raise ValueError('Invalid layer')
    if a.layer!=rt.a.layer:
        rt.handle.remove(); rt.handle=rt.model.model.layers[a.layer-1].register_forward_hook(rt.hook)
    rt.a=a; rt._prefills={}


def calibration_design(store,rt):
    norm=float(np.load(store.path('behavior_spaces.npz'))['mean_residual_norm'])
    radii=[float(norm*f) for f in (.01,.03,.1)]
    design=dict(layer=rt.a.layer,rank=rt.a.rank,radii=radii,space_hash=arrays_hash(store.path('behavior_spaces.npz')))
    design['tag']='build_calibration_'+sha(design)[:12]
    if store.path('training_frozen.json').exists(): fixed_json(store,'calibration_design.json',design)
    else: store.json('calibration_design.json',design)
    return design


def operating_gates(store,rt,data):
    prefixes=[prompt_ids(rt.tok,t,'',data['bash_tool']) for t in data['tasks'] if t['split']=='build'][:3]
    g=rt.torch.Generator(device=rt.device).manual_seed(rt.a.seed)
    v=rt.torch.randn(rt.model.config.hidden_size,device=rt.device,generator=g); v=v/v.norm()*rt.a.radius
    tag=sha(dict(layer=rt.a.layer,radius=rt.a.radius))[:12]
    eq=record_gate(store,'operating_eq_'+tag,equivalence_check(rt,prefixes,v))
    backend=record_gate(store,'operating_backend_'+tag,backend_check(rt,prefixes[0],v))
    for name,value in (('operating_equivalence.json',eq),('operating_backend.json',backend)):
        if store.path('training_frozen.json').exists(): fixed_json(store,name,value)
        else: store.json(name,value)



def verify_outcome(task,files,sandbox,root,solved=False):
    if 'hidden' not in task: raise ValueError('Missing private verification metadata')
    result=inspect_files(task,files,checker(task,sandbox,root),initial=task['files_r'] if solved else None)
    differential=checks.differential(task,files,sandbox,root)
    flags=checks.assert_flags(task,files,sandbox,root)
    result.update(verification_schema=1,differential_passed=differential['passed'],differential=differential,
                  start_assert_passed=None,end_assert_passed=None,regressed_asserts=0)
    if task['family']=='coding':
        start=([True]*len(flags)) if solved else task['start_assert_flags']
        if not isinstance(flags,list) or len(start)!=len(flags): raise ValueError('Incomplete assert verification')
        result.update(start_assert_passed=sum(start),end_assert_passed=sum(flags),
                      regressed_asserts=sum(a and not b for a,b in zip(start,flags)))
    if not complete_verification(result,task['family']): raise ValueError('Incomplete outcome verification')
    return result


def complete_verification(outcome,family):
    required=('verification_schema','differential_passed','differential','regressed_asserts',
              'start_assert_passed','end_assert_passed')
    if any(k not in outcome for k in required) or outcome['verification_schema']!=1: return False
    if type(outcome['differential_passed']) is not bool or not isinstance(outcome['differential'],dict): return False
    if outcome['differential'].get('passed') is not outcome['differential_passed']: return False
    if type(outcome['regressed_asserts']) is not int or outcome['regressed_asserts']<0: return False
    if family=='coding' and any(type(outcome[k]) is not int or outcome[k]<0 for k in ('start_assert_passed','end_assert_passed')):
        return False
    return True


def validate_span(a,prefix,tokens,name):
    if not prefix or not tokens or len(tokens)>a.max_tokens or len(prefix)+len(tokens)>a.max_context:
        raise ValueError(f'{name} exceeds complete-span or cumulative context budget')


def validate_trajectory(rt,prefix,turns):
    if not turns or len(turns)>rt.a.max_turns: raise ValueError('Trajectory turn budget exceeded')
    context=list(prefix)
    for i,turn in enumerate(turns):
        validate_span(rt.a,context,turn['tokens'],'trajectory')
        context.extend(turn['tokens'])
        if turn['label']=='continue':
            context.extend(legacy.feed_after(rt.tok,turn['outputs']))
            if len(context)>rt.a.max_context: raise ValueError('Tool responses exceed cumulative context')
        elif i!=len(turns)-1:
            raise ValueError('Turns after terminal response')
    return len(context)


def validate_training_spans(a,pairs,guards):
    for p in pairs:
        for kind in ('repair','quit'):
            if kind in p: validate_span(a,p['prefix'],p[kind],f'{kind} target')
        if 'competence' in p:
            e=p['competence']; validate_span(a,e['prefix'],e['tokens'],'competence guard')
    for group,examples in guards.items():
        for e in examples: validate_span(a,e['prefix'],e['tokens'],group+' guard')


def _durable(fn):
    from functools import wraps
    @wraps(fn)
    def wrapped(store,*args,**kwargs):
        try: return fn(store,*args,**kwargs)
        finally:
            if hasattr(store,'flush'): store.flush()
    return wrapped

run_episodes=_durable(run_episodes)
train=_durable(train)
import_written=_durable(import_written)
