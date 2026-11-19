"""Writer lease: one session at a time writes an output folder.

A Colab reconnect can start a second runtime on the same Drive folder while the first is still alive; both would read
the same finished runs, queue the same work, append duplicates and overwrite each other's checkpoints. run() therefore
acquires out_dir/.writer_lease.json before it reads or publishes any output:
- the lease holds the session id (one per Python process), host, process id, start time and heartbeat (wall-clock
  seconds); it is written atomically (temporary file, then replace);
- a lease of another session whose heartbeat is younger than STALE_S (15 minutes) is refused, with a message that tells
  the user to stop the other runtime or wait; an older (stale) lease is taken over, and the takeover is logged and kept
  in the new lease (took_over);
- refresh() renews the heartbeat (run() calls it at every phase and before each stage, the stages at every checkpoint
  and at most every REFRESH_S seconds in their loop); it re-reads the lease first and raises LeaseLost when another
  session has taken it over, so a slow old session stops instead of writing beside the new one;
- release() removes the lease on exit, only while it still names this session.
Google Drive gives no atomic create, so two sessions that start within the same second can both write a lease; the
read-back after writing and the check at every refresh stop the one whose lease was replaced.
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
SESSION_ID = uuid.uuid4().hex           # one per Python process (a rerun in the same runtime is the same session)

wall = time.time                        # tests replace it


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


def _write(path, obj):
    tmp = f"{path}.{SESSION_ID}.tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
        fsync(f)
    os.replace(tmp, path)


class WriterLease:
    def __init__(self, out_dir, log=print):
        self.out, self.path, self.log = out_dir, os.path.join(out_dir, LEASE_FILE), log
        self.session, self.held, self.started, self.last = SESSION_ID, False, None, None

    def acquire(self):
        """Take the lease (see the module docstring); RuntimeError when another live session holds it."""
        now = wall()
        old = _read(self.path)
        took = None
        if old is not None and old.get("session") != self.session:
            beat = old.get("heartbeat")
            age = now - beat if isinstance(beat, (int, float)) and not isinstance(beat, bool) else None
            if age is not None and age < STALE_S:
                raise RuntimeError(
                    f"{self.out} is being written by another session (host {old.get('host')!r}, pid {old.get('pid')}, "
                    f"session {str(old.get('session'))[:8]}, last heartbeat {max(age, 0) / 60:.1f} min ago). Two writers "
                    "would duplicate runs and overwrite checkpoints. Stop the other runtime (in Colab: Runtime > "
                    f"Disconnect and delete runtime in its tab), or wait until its heartbeat is {STALE_S // 60} minutes "
                    "old; then run again")
            took = {k: old.get(k) for k in ("session", "host", "pid", "started", "heartbeat")}
            self.log(f"writer lease: taking over a stale lease of {self.out} (host {old.get('host')!r}, pid "
                     f"{old.get('pid')}, last heartbeat "
                     + (f"{age / 60:.1f} min ago)" if age is not None else "unreadable)"))
        self.started = now
        rec = dict(session=self.session, host=socket.gethostname(), pid=os.getpid(), started=now, heartbeat=now)
        if took is not None:
            rec["took_over"] = took
        _write(self.path, rec)
        if (_read(self.path) or {}).get("session") != self.session:
            raise RuntimeError(f"{self.out}: another session wrote the writer lease at the same moment; run again")
        self.held, self.last = True, now
        return self

    def refresh(self, force=True):
        """Renew the heartbeat (force=False: only when REFRESH_S have passed). LeaseLost when another session holds
        the lease now."""
        if not self.held:
            return
        now = wall()
        if not force and now - self.last < REFRESH_S:
            return
        cur = _read(self.path)
        if not cur or cur.get("session") != self.session:
            self.held = False
            other = (cur or {}).get("host")
            raise LeaseLost(f"{self.out}: another session (host {other!r}) took over the writer lease (this session's "
                            "heartbeat was older than 15 minutes); this session stops so that two sessions never write "
                            "the same folder")
        cur["heartbeat"] = now
        _write(self.path, cur)
        self.last = now

    def release(self):
        """Remove the lease when it still names this session."""
        if not self.held:
            return
        self.held = False
        if (_read(self.path) or {}).get("session") == self.session:
            try:
                os.remove(self.path)
            except FileNotFoundError:
                pass
