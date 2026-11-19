"""Writer lease: one session at a time writes an output folder.

A Colab reconnect can start a second runtime on the same Drive folder while the first is still alive; both would read
the same finished runs, queue the same work, append duplicates and overwrite each other's checkpoints. run() therefore
acquires out_dir/.writer_lease.json before it reads or publishes any output:
- the lease holds the session id (one per Python process), host, process id, start time and heartbeat (wall-clock
  seconds). Every write goes to a session-unique temporary file made with exclusive create (O_CREAT | O_EXCL), then
  into place;
- acquire(): a lease of another session whose heartbeat is younger than STALE_S (15 minutes) is refused, with a message
  that tells the user to stop the other runtime or wait. With no lease, the temporary file is hard-linked into place
  (os.link fails when a lease appeared meanwhile; where the filesystem has no hard links, the folder is checked again
  and the file renamed into place). An older (stale) lease is replaced only if it is still the one that was read; the
  takeover is logged and kept in the new lease (took_over). After READBACK_S (2 s) the lease is read back, and acquire
  fails unless it still names this session;
- refresh() checks ownership and renews the heartbeat: it re-reads the lease and raises LeaseLost when another session
  holds it, then writes the new heartbeat. run() calls it at every phase and before each stage; the stages call it
  (forced) before every checkpoint save and every append, also on the time-limit and error paths, and at most every
  REFRESH_S seconds in their loop. After a LeaseLost every refresh raises again, so a displaced session writes nothing
  more;
- release() removes the lease on exit, only while it still names this session.
Limit: Google Drive offers no true atomic compare-and-swap (no atomic create or rename-if-unchanged across sessions, and
writes from another machine can arrive late). Two sessions that start within the read-back window can both pass
acquire(); the next check (before the next append or checkpoint) of the one whose lease was replaced raises LeaseLost.
"""

import json
import os
import socket
import time
import uuid

from grs.io import fsync

LEASE_FILE = ".writer_lease.json"
STALE_S = 15 * 60                       # a heartbeat older than this belongs to a dead session
REFRESH_S = 60.0                        # throttled refreshes renew the heartbeat at most this often
READBACK_S = 2.0                        # acquire() reads the lease back after this delay
SESSION_ID = uuid.uuid4().hex           # one per Python process (a rerun in the same runtime is the same session)

wall = time.time                        # tests replace it
sleep = time.sleep                      # tests replace it


class LeaseLost(RuntimeError):
    """Another session took over this output folder's writer lease."""


def _read(path):
    """The lease dict; None when there is no lease; {"bad": True} when it cannot be read (it counts as stale)."""
    try:
        with open(path) as f:
            data = json.load(f)
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        return {"bad": True}
    return data if isinstance(data, dict) else {"bad": True}


def _write_tmp(path, session, obj):
    """obj as JSON in a new session-unique temporary file next to path (exclusive create); returns its name."""
    tmp = f"{path}.{session}.{uuid.uuid4().hex[:12]}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(obj, f)
            fsync(f)
    except BaseException:
        _remove(tmp)
        raise
    return tmp


def _remove(path):
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


def _age(lease, now):
    """Seconds since the lease's heartbeat; None when it has no readable heartbeat."""
    beat = lease.get("heartbeat")
    return now - beat if isinstance(beat, (int, float)) and not isinstance(beat, bool) else None


class WriterLease:
    def __init__(self, out_dir, log=print):
        self.out, self.path, self.log = out_dir, os.path.join(out_dir, LEASE_FILE), log
        self.session, self.held, self.lost, self.started, self.last = SESSION_ID, False, False, None, None

    def _refuse_live(self, lease, now):
        """RuntimeError when lease belongs to another session with a heartbeat younger than STALE_S."""
        if lease is None or lease.get("session") == self.session:
            return
        age = _age(lease, now)
        if age is not None and age < STALE_S:
            raise RuntimeError(
                f"{self.out} is being written by another session (host {lease.get('host')!r}, pid {lease.get('pid')}, "
                f"session {str(lease.get('session'))[:8]}, last heartbeat {max(age, 0) / 60:.1f} min ago). Two writers "
                "would duplicate runs and overwrite checkpoints. Stop the other runtime (in Colab: Runtime > "
                f"Disconnect and delete runtime in its tab), or wait until its heartbeat is {STALE_S // 60} minutes "
                "old; then run again")

    def acquire(self):
        """Take the lease (see the module docstring); RuntimeError when another live session holds it or wrote it at
        the same moment."""
        now = wall()
        old = _read(self.path)
        self._refuse_live(old, now)
        took = None
        if old is not None and old.get("session") != self.session:
            took = {k: old.get(k) for k in ("session", "host", "pid", "started", "heartbeat")}
            age = _age(old, now)
            self.log(f"writer lease: taking over a stale lease of {self.out} (host {old.get('host')!r}, pid "
                     f"{old.get('pid')}, last heartbeat " + (f"{age / 60:.1f} min ago)" if age is not None else "unreadable)"))
        rec = dict(session=self.session, host=socket.gethostname(), pid=os.getpid(), started=now, heartbeat=now)
        if took is not None:
            rec["took_over"] = took
        race = f"{self.out}: another session wrote the writer lease at the same moment; run again"
        tmp = _write_tmp(self.path, self.session, rec)
        try:
            if old is None:
                try:
                    os.link(tmp, self.path)                 # no overwrite: fails when a lease appeared meanwhile
                except FileExistsError:
                    self._refuse_live(_read(self.path), wall())
                    raise RuntimeError(race) from None
                except OSError:                             # no hard links here (some FUSE mounts, Drive): check again
                    if _read(self.path) is not None:
                        self._refuse_live(_read(self.path), wall())
                        raise RuntimeError(race) from None
                    os.replace(tmp, self.path)
            else:
                if _read(self.path) != old:                 # replace the stale (or own) lease only if it is unchanged
                    self._refuse_live(_read(self.path), wall())
                    raise RuntimeError(race)
                os.replace(tmp, self.path)
        finally:
            _remove(tmp)                                    # after link: the second name; after replace: gone already
        sleep(READBACK_S)
        if (_read(self.path) or {}).get("session") != self.session:
            raise RuntimeError(race)
        self.started, self.held, self.lost, self.last = now, True, False, now
        return self

    def refresh(self, force=True):
        """Check that this session still holds the lease and renew the heartbeat (force=False: only when REFRESH_S
        have passed). LeaseLost when another session holds the lease now, and on every call after that."""
        if self.lost:
            raise LeaseLost(f"{self.out}: this session lost the writer lease; it writes nothing more")
        if not self.held:
            return
        now = wall()
        if not force and now - self.last < REFRESH_S:
            return
        cur = _read(self.path)
        if not cur or cur.get("session") != self.session:
            self.held, self.lost = False, True
            other = (cur or {}).get("host")
            raise LeaseLost(f"{self.out}: another session (host {other!r}) took over the writer lease (this session's "
                            "heartbeat was older than 15 minutes, or both started at the same moment); this session "
                            "stops so that two sessions never write the same folder")
        cur["heartbeat"] = now
        tmp = _write_tmp(self.path, self.session, cur)
        try:
            os.replace(tmp, self.path)
        finally:
            _remove(tmp)
        self.last = now

    def release(self):
        """Remove the lease when it still names this session."""
        if not self.held:
            return
        self.held = False
        if (_read(self.path) or {}).get("session") == self.session:
            _remove(self.path)
