# Sandbox diagnostic for Colab (run in a cell of the live runtime; prints which configurations work). Read-only for the host.
import subprocess, tempfile, os
os.makedirs('/workspace/project', exist_ok=True)
PY = ("python3 -c \"import socket\ntry:\n    socket.create_connection(('1.1.1.1', 53), 3); print('NET_OPEN')\nexcept Exception as e:\n    print('NET_BLOCKED', e)\"; "
      "echo CONTENT=$(ls -A /content | head -3 | tr '\\n' ' '); echo PROC=$(ls /proc 2>&1 | head -3 | tr '\\n' ' '); echo UID=$(id -u); "
      "echo PIDS=$(ls /proc 2>/dev/null | grep -c '^[0-9]'); touch ok_here && echo WRITE_OK; python3 -c 'import os; print(\"PY_OK\", os.cpu_count())'")
def base(d, extra):
    return ["bwrap", "--ro-bind", "/", "/", "--tmpfs", "/content", "--tmpfs", "/tmp", "--tmpfs", "/root", "--bind", d, "/workspace/project",
            "--dev", "/dev"] + extra + ["--die-with-parent", "--chdir", "/workspace/project", "bash", "-c", PY]
cands = {
    "A bwrap proc+pid+net": ([], ["--proc", "/proc", "--unshare-pid", "--unshare-net"]),
    "B unshare-net; bwrap tmpfs-proc + pid": (["unshare", "--net", "--"], ["--tmpfs", "/proc", "--unshare-pid"]),
    "C unshare net+pid+mount-proc; bwrap ro-bind proc": (["unshare", "--net", "--pid", "--fork", "--mount-proc", "--"], ["--ro-bind", "/proc", "/proc"]),
    "D bwrap userns uid1000 + proc + pid + net": ([], ["--unshare-user", "--uid", "1000", "--gid", "1000", "--proc", "/proc", "--unshare-pid", "--unshare-net"]),
    "E unshare-net; bwrap proc, no pid ns": (["unshare", "--net", "--"], ["--proc", "/proc"]),
    "F unshare-net; bwrap pid ns, no proc": (["unshare", "--net", "--"], ["--unshare-pid"]),
    "G unshare net+pid+fork; bwrap tmpfs proc": (["unshare", "--net", "--pid", "--fork", "--"], ["--tmpfs", "/proc"]),
}
for name, (pre, extra) in cands.items():
    d = tempfile.mkdtemp()
    try:
        r = subprocess.run(pre + base(d, extra), capture_output=True, text=True, timeout=40)
        out = (r.stdout + r.stderr).strip().replace("\n", " | ")
        print(f"===== {name}: rc {r.returncode} | {out[-500:]}")
    except Exception as e:
        print(f"===== {name}: EXC {type(e).__name__}: {e}")
