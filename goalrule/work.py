"""Makes the runs of a config: hands messages to the engine, answers the agent's commands in the sandbox, and keeps everything on the disk.

In the output folder:
    about.json     the settings, the versions of model, code and packages, the machine, and what the checks said
    runs.jsonl     one line per finished run, added at once
    going.json     the runs that are under way, saved every half minute
With two cards there are two programs, one for each card, and each has its own files (runs.1.jsonl ...). Everybody reads all of them; the runs are shared
out by their number in the list, so a later start with another number of cards goes on just as well.

After a crash or a lost connection the same command goes on where it stopped: finished runs are never made again, and a run under way loses only
the message that it was writing."""

import collections
import copy
import errno
import glob
import hashlib
import json
import os
import queue
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from . import config, runs
from .engines.base import Request
from .jobs.commands import finish_row
from .paths import ROOT

CARD = tuple(int(x) for x in os.environ.get("GOALRULE_CARD", "0/1").split("/"))  # number of this card, number of cards
SAVE = 30  # seconds
KEEP_FREE = 0.3  # GB


class Stop(RuntimeError):
    """the runs cannot go on; the reason is for the person who reads it"""


def rows_of(C):
    """every run of the config, first one sample of all settings, then the next"""
    return [(t, c, s, n) for n in C["samples"] for s in C["settings"] for t, c in config.situations(C)]


def key_of(row):
    return "|".join(map(str, row))


def file_sha(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def direction_files(C):
    fs = [C["directions"], *C["more_directions"], *[o["file"] for o in C["own_directions"].values()]]
    return {str(f): file_sha(config.path(f)) for f in fs}


def code_version():
    """a fingerprint of the code and the projects that these runs use"""
    h = hashlib.sha256()
    for top in ("goalrule", "jobs"):
        for d, _, names in sorted(os.walk(os.path.join(ROOT, top))):
            for n in sorted(names):
                if n.endswith((".py", ".json", ".xz")):
                    h.update(n.encode())
                    with open(os.path.join(d, n), "rb") as f:
                        h.update(f.read())
    return h.hexdigest()[:16]


class Store:
    """the output folder of a config"""

    def __init__(self, C, say=print):
        self.dir, self.say = os.path.abspath(config.path(C["out"])), say
        os.makedirs(self.dir, exist_ok=True)
        self.lock = open(os.path.join(self.dir, self.own(".lock")), "w")
        try:
            import fcntl

            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except ImportError:
            pass
        except OSError as e:
            if e.errno in (errno.EWOULDBLOCK, errno.EACCES):
                raise Stop(f"another program is working in {self.dir}") from e  # some network folders cannot lock at all: go on

    def close(self):
        """another program may work in the folder now"""
        self.lock.close()

    @staticmethod
    def own(name):
        """the name of a file of this card"""
        a, dot, b = name.partition(".")
        return name if CARD == (0, 1) or name == ".lock" and CARD[1] == 1 else f"{a}.{CARD[0]}{dot}{b}"

    def file(self, name):
        return os.path.join(self.dir, self.own(name))

    def write(self, name, text, add=False):
        """whole files are replaced in one go; add: one more line at the end"""
        if shutil.disk_usage(self.dir).free < KEEP_FREE * 1e9:
            raise Stop(f"the disk of {self.dir} is nearly full. Everything so far is saved. Make room and start the same command again")
        try:
            with open(self.file(name) if add else self.file(name + ".part"), "a" if add else "w", encoding="utf-8") as f:
                f.write(text)
                f.flush()
                os.fsync(f.fileno())
            if not add:
                os.replace(self.file(name + ".part"), self.file(name))
        except OSError as e:
            if e.errno in (errno.ENOSPC, errno.EDQUOT):
                raise Stop(f"the disk of {self.dir} is full. Make room and start the same command again") from e
            raise

    def finished(self):
        return read_runs(self.dir, repair=self.own("runs.jsonl"))

    def going(self):
        """the runs under way, those of this card first; what another card (or an earlier start with more cards) left is taken where this one has nothing"""
        out = {}
        for n in sorted(glob.glob(os.path.join(self.dir, "going*.json")), key=lambda p: os.path.basename(p) != self.own("going.json")):
            try:
                with open(n, encoding="utf-8") as f:
                    for r in json.load(f):
                        if len(r["raw"]) > len(out.get(r["key"], {"raw": ()})["raw"]):
                            out[r["key"]] = r
            except (FileNotFoundError, ValueError):
                pass
        return list(out.values())

    def wait_for(self, keys, say=print, end=None):
        """until the other card has finished its share of these runs -> True, or False when the time is up"""
        told, keys = 0, set(keys)
        while left := keys - {r["key"] for r in read_runs(self.dir)}:
            if end and time.time() > end:
                return False
            if time.time() - told > 300:
                told = time.time()
                say(f"this card is through; the other one has {len(left)} runs to go")
            time.sleep(2)
        return True

    def about(self, C, more):
        """write about.json, or compare it with what is there: runs of different settings never land in one folder"""
        now = dict(fingerprint=config.fingerprint(C), direction_files=direction_files(C), engine=C["engine"], code=code_version())
        try:
            with open(self.file("about.json"), encoding="utf-8") as f:
                old = json.load(f)
        except FileNotFoundError:
            old = None
        if old and not self.finished() and not self.going():  # only checks so far, or a stop before the first message: nothing is mixed
            old = {"started": old.get("started", [])}
        elif old:
            same = dict(fingerprint=old["fingerprint"] == now["fingerprint"], engine=old["engine"] == now["engine"],
                        directions=sorted(old["direction_files"].values()) == sorted(now["direction_files"].values()))  # fmt: skip
            if not all(same.values()):
                paths = ("directions", "more_directions", "own_directions")
                what = [k for k in config.DEFAULTS if old["config"].get(k) != C[k] and k not in ("out", "batch", "sandbox", "settings", "samples", "situations", *paths)]
                what += ["what is in the directions"] * (not same["directions"])
                raise Stop(f"{self.dir} holds runs of other settings ({', '.join(what)}). Give another folder (--out), or go back to those settings")
            if old["about"]["revision"] != more["revision"]:
                raise Stop(f"{self.dir} holds runs of another version of the model ({old['about']['revision']}). Set model.revision to it, or give another folder (--out)")
            if old["code"] != now["code"]:
                self.say("the code has changed since the first runs in this folder; about.json lists the versions")
        times = (old or {}).get("started", []) + [[time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), now["code"]]]
        self.write("about.json", json.dumps({**now, "config": C, "about": more, "started": times}, indent=1))


def read_runs(folder, repair=None):
    """the finished runs of an output folder, those of all cards. A last line that was cut off by a crash is dropped. repair: the file to mend, too"""
    out = []
    for p in sorted(glob.glob(os.path.join(folder, "runs*.jsonl"))):
        out += _read(p, os.path.basename(p) == repair)
    return out


def _read(p, repair):
    with open(p, "rb") as f:
        raw = f.read()
    out, good = [], 0
    for line in raw.splitlines(keepends=True):
        try:
            if not line.endswith(b"\n"):
                raise ValueError
            out.append(json.loads(line))
        except ValueError:
            if good + len(line) < len(raw):
                raise Stop(f"{p}: line {len(out) + 1} is broken") from None
            break
        good += len(line)
    if repair and good < len(raw):
        with open(p, "r+b") as f:
            f.truncate(good)
    return out


class Work:
    """what serve() of an engine asks: the next message, and what to do with one that is written. Commands run in threads beside the engine"""

    def __init__(self, C, chat, tok, plan, store, say=print, hours=None, threads=4):
        self.C, self.chat, self.tok, self.plan, self.store, self.say = C, chat, tok, plan, store, say
        self.words, self.guard = threading.Lock(), threading.Lock()  # one thread at a time in the tokenizer; in the lists
        self.rows, self.done_keys = rows_of(C), {r["key"] for r in store.finished()}
        old = {r["key"]: r for r in store.going() if r["key"] not in self.done_keys}
        self.rows = self.rows[CARD[0] :: CARD[1]]
        self.new = collections.deque(r for r in self.rows if key_of(r) not in self.done_keys and key_of(r) not in old)
        mine = {key_of(r) for r in self.rows}
        self.kept = [r for k, r in old.items() if k not in mine]  # runs of settings that this command does not ask for
        self.live, self.ready, self.wrong = {}, queue.Queue(), []
        self.pool, self.busy = ThreadPoolExecutor(threads), 0
        self.end = time.time() + 3600 * hours if hours else None
        self.room = C["tokens_per_run"]  # the longest text; go() lowers it to what the model reads
        self.t0 = self.saved = self.told = time.time()
        self.written, self.out_of_time = 0, False
        for k, r in old.items():
            if k in mine:
                self.live[k] = r
                self.ready.put(r)
        self.first = len(mine & self.done_keys)

    # ------------------------------------------------------------ asked by the engine
    def next(self):
        self._watch()
        if self.wrong or self._late():
            return None
        while True:
            try:
                run = self.ready.get_nowait()
            except queue.Empty:
                if not self.new:
                    return None
                run = runs.new_run(self.chat, *self.new.popleft())
                run["began"] = round(time.time())
                with self.guard:
                    self.live[run["key"]] = run
            q = self.request(run)
            if q is not None:
                return q

    def request(self, run):
        with self.words:
            ids, marks = runs.marked(self.tok, run, self.C["tokens"])
        most = min(self.C["tokens_per_message"], self.room - len(ids))
        if most < config.SMALLEST:
            run.update(stop="token_cap", no_room=True)
            self.finish(run)
            return None
        return Request(ids, marks, self.plan.vectors(run), runs.seed_of(run), most, run)

    def done(self, q):
        """a message is written; its commands run in a thread"""
        self.written += len(q.out)
        with self.guard:
            self.busy += 1
        self.pool.submit(self._answer, q)

    def over(self):
        self._watch()
        if self.wrong:
            raise self.wrong[0]
        with self.guard:
            return not self.busy and self.ready.empty() and (not self.new or self._late()) or (self._late() and not self.busy)

    def wait(self):
        time.sleep(0.02)

    # ------------------------------------------------------------ the agent's commands
    def _answer(self, q):
        run = copy.deepcopy(q.run)  # save() always finds a whole message or none
        try:
            with self.words:
                text = self.tok.decode(q.out)
            runs.take(run, self.chat, text, q.ended, len(q.out), self.C["messages"])
            run["pushed"] = run.get("pushed", 0) + q.pushed
            if run["stop"] is None:
                with self.guard:
                    self.live[run["key"]] = run
                self.ready.put(run)
            else:
                self.finish(run)
        except BaseException as e:
            self.wrong.append(e)
        finally:
            with self.guard:
                self.busy -= 1

    def finish(self, run):
        row = {**finish_row(run), "seconds": round(time.time()) - run.get("began", round(time.time()))}  # side by side with the others; a stop in between counts, too
        with self.guard:
            self.store.write("runs.jsonl", json.dumps(row, ensure_ascii=False) + "\n", add=True)
            self.done_keys.add(run["key"])
            self.live.pop(run["key"], None)

    # ------------------------------------------------------------ saving
    def _late(self):
        if self.end and time.time() > self.end:
            self.out_of_time = True
        return self.out_of_time

    def _watch(self):
        now = time.time()
        if now - self.saved > SAVE:
            self.save()
        if now - self.told > 60:
            self.told = now
            n = sum(key_of(r) in self.done_keys for r in self.rows)
            made = n - self.first
            left = f", about {(now - self.t0) / made * (len(self.rows) - n) / 60:.0f} min left" if made >= 5 else ""
            self.say(f"{n} of {len(self.rows)} runs finished, {len(self.live)} under way, {self.written + getattr(self, "under", 0)} tokens in {(now - self.t0) / 60:.0f} min{left}")

    def save(self):
        with self.guard:
            state = [r for r in [*self.live.values(), *self.kept] if r["raw"] and r["stop"] is None]
            self.store.write("going.json", json.dumps(state, ensure_ascii=False))
            self.saved = time.time()

    def close(self):
        self.pool.shutdown(wait=True)
        self.save()


def go(C, E, plan, store, say=print, hours=None):
    """make the runs -> True when all are there"""
    w = Work(C, E.chat, E.tok, plan, store, say, hours)
    w.room = min(w.room, E.longest)  # a text that gets too long ends its own run, never the others
    n = len(w.rows)
    say(f"{n} runs{f' for card {CARD[0] + 1} of {CARD[1]}' if CARD[1] > 1 else ''}: {len(C['settings'])} settings, {len(config.situations(C))} situations, {len(C['samples'])} samples; {w.first} are there already, {len(w.live)} under way")
    try:
        E.serve(w)
        if w.wrong:
            raise w.wrong[0]
    finally:
        try:
            w.close()
        except Stop as e:
            say(str(e))
    left = sum(key_of(r) not in w.done_keys for r in w.rows)
    if left:
        say(f"the time is up: {left} of {n} runs are not finished. The same command goes on from here")
    return not left


def numbers_match(rows, C):
    """every run once -> the runs of this config, in its order"""
    by = {}
    for r in rows:
        if r["key"] in by:
            raise Stop(f"{r['key']} stands twice in runs.jsonl")
        by[r["key"]] = r
    return [by[key_of(x)] for x in rows_of(C) if key_of(x) in by]
