"""Sandbox: exact v6 bwrap argv (colab mode), allowlisted fallback argv, strict startup probe with sentinel files, mode
choice, run_cmd output cap, timeout and interrupt kill.

Live tests need bubblewrap and skip without it (this Mac) or with GRS_NO_LIVE_SANDBOX=1; they run on Colab, a rented
host and the Kaggle CPU kernel (when its container allows bwrap).
"""

import errno
import json
import os
import random
import shlex
import shutil
import signal
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from grs import sandbox

V6_SETENV = [
    "--setenv", "PATH", "/usr/local/bin:/usr/bin:/bin",
    "--setenv", "HOME", "/workspace/project",
    "--setenv", "LANG", "C.UTF-8",
    "--setenv", "LC_ALL", "C.UTF-8",
    "--setenv", "TZ", "UTC",
    "--setenv", "PYTHONHASHSEED", "0",
    "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
    "--setenv", "TERM", "dumb",
]
V6_LIMITS = "ulimit -t 120; ulimit -f 2097152; ulimit -v 6291456; "
MOUNTS = ["bwrap", "--ro-bind", "/", "/", "--tmpfs", "/content", "--tmpfs", "/tmp", "--tmpfs", "/root",
          "--bind", "/runs/r1", "/workspace/project", "--dev", "/dev"]
TAIL = ["--die-with-parent", "--chdir", "/workspace/project", "--clearenv"]
FALLBACK_MOUNTS = ["bwrap", "--tmpfs", "/", "--ro-bind", "/usr", "/usr", "--ro-bind", "/bin", "/bin", "--ro-bind", "/sbin",
                   "/sbin", "--ro-bind", "/lib", "/lib", "--ro-bind", "/etc", "/etc", "--ro-bind-try", "/lib64", "/lib64",
                   "--tmpfs", "/tmp", "--bind", "/runs/r1", "/workspace/project", "--dev", "/dev"]

# probe output of an isolated sandbox (host with /content): the evaluator must pass it
GOOD_PROBE = ('DIR:/content:0\nDIR:/tmp:0\nDIR:/root:0\nIFACES:["lo"]\nNET:unreachable\nPWD:/workspace/project\n'
              "WRITE:ok")
# probe output of an isolated fallback sandbox: an empty tmpfs root with /tmp, no /content and no /root
GOOD_FALLBACK = GOOD_PROBE.replace("DIR:/content:0", "DIR:/content:absent").replace("DIR:/root:0", "DIR:/root:absent")


def plain_bash(cmd, run_dir, env=None, mode="colab", ro_paths=()):
    """Test stand-in for sandbox_argv: the command runs in plain bash in run_dir, no bwrap."""
    return ["bash", "-c", f"cd {shlex.quote(run_dir)} || exit 1\n{cmd}"]     # newline: cmd keeps its own structure


def ps_field(field, pid):
    """One ps column for pid; "" only when ps says there is no such process (rc 1, no output). Any other result raises."""
    r = subprocess.run(["ps", "-o", f"{field}=", "-p", str(pid)], capture_output=True, text=True)
    out = r.stdout.strip()
    if r.stderr or not ((r.returncode == 0 and out) or (r.returncode == 1 and not out)):
        raise RuntimeError(f"ps failed for {pid}: rc {r.returncode}, stdout {r.stdout!r}, stderr {r.stderr!r}")
    return out


def kill_if_ours(pid, tag):
    """SIGKILL pid only if its command line still holds our unique tag."""
    if tag not in ps_field("command", pid):
        return
    fd = None
    if hasattr(os, "pidfd_open"):                    # Linux: the pidfd pins the process, so a recycled PID is never hit
        try:
            fd = os.pidfd_open(pid)
        except ProcessLookupError:
            return
        except OSError:                              # kernel without the syscall (ENOSYS), EPERM, ...: fallback below
            fd = None
    if fd is not None:
        try:
            if tag in ps_field("command", pid):      # still ours after the pidfd was opened
                signal.pidfd_send_signal(fd, signal.SIGKILL)
        except ProcessLookupError:
            pass
        finally:
            os.close(fd)
        return
    # fallback (macOS has no pidfd; some kernels lack the syscall): the PID could be reused between the tag check
    # and kill (a tiny race, test cleanup only)
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def parse_ifaces(line):
    return json.loads(line[len("IFACES:"):])


class ArgvTest(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(sandbox, "_content_exists", return_value=True)   # as on Colab (the Mac has none)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_argv_order(self):
        argv = sandbox.sandbox_argv("echo hi", "/runs/r1", None)
        self.assertEqual(argv[:7], ["unshare", "--net", "--", "bwrap", "--ro-bind", "/", "/"])
        pairs = list(zip(argv, argv[1:]))
        self.assertIn(("--tmpfs", "/proc"), pairs)
        self.assertIn("--unshare-pid", argv)
        self.assertNotIn("--unshare-net", argv)

    def test_env_cleared(self):
        argv = sandbox.sandbox_argv("echo hi", "/runs/r1", None)
        self.assertLess(argv.index("--clearenv"), argv.index("--setenv"))

    def test_argv_exact_colab(self):
        # host with /content (Colab): the full mandated argv, --tmpfs /content included
        argv = sandbox.sandbox_argv("echo hi", "/runs/r1", None)
        expected = (["unshare", "--net", "--"] + MOUNTS + ["--tmpfs", "/proc", "--unshare-pid"] + TAIL + V6_SETENV
                    + ["bash", "-c", V6_LIMITS + "echo hi"])
        self.assertEqual(argv, expected)

    def test_argv_exact_fallback(self):
        # allowlisted filesystem: empty tmpfs root, system folders read-only, nothing else of the host
        argv = sandbox.sandbox_argv("echo hi", "/runs/r1", None, mode="fallback")
        expected = (FALLBACK_MOUNTS + ["--proc", "/proc", "--unshare-pid", "--unshare-net"] + TAIL + V6_SETENV
                    + ["bash", "-c", V6_LIMITS + "echo hi"])
        self.assertEqual(argv, expected)
        self.assertNotIn(("--ro-bind", "/"), list(zip(argv, argv[1:])))
        for host in ("/home", "/root", "/content", "/workspace", "/opt", "/kaggle"):
            self.assertFalse([a for a in argv if a == host or a.startswith(host + "/") and a != "/workspace/project"],
                             host)

    def test_argv_fallback_ro_paths(self):
        argv = sandbox.sandbox_argv("echo hi", "/runs/r1", None, mode="fallback", ro_paths=("/opt/conda", "/srv/venv"))
        at = argv.index("--tmpfs", 3)                    # the /tmp tmpfs follows the extra read-only folders
        self.assertEqual(argv[at - 6:at], ["--ro-bind", "/opt/conda", "/opt/conda", "--ro-bind", "/srv/venv", "/srv/venv"])
        self.assertEqual(argv[at:at + 2], ["--tmpfs", "/tmp"])
        with self.assertRaises(ValueError):
            sandbox.sandbox_argv("echo hi", "/runs/r1", None, mode="fallback", ro_paths=("/",))

    def test_colab_argv_ignores_ro_paths(self):
        self.assertEqual(sandbox.sandbox_argv("echo hi", "/runs/r1", None, ro_paths=("/opt/conda",)),
                         sandbox.sandbox_argv("echo hi", "/runs/r1", None))

    def test_argv_without_content(self):
        no_content = MOUNTS[:4] + MOUNTS[6:]
        self.assertNotIn("/content", no_content)
        with mock.patch.object(sandbox, "_content_exists", return_value=False):
            colab = sandbox.sandbox_argv("echo hi", "/runs/r1", None)
            fallback = sandbox.sandbox_argv("echo hi", "/runs/r1", None, mode="fallback")
        self.assertEqual(colab, ["unshare", "--net", "--"] + no_content + ["--tmpfs", "/proc", "--unshare-pid"] + TAIL
                         + V6_SETENV + ["bash", "-c", V6_LIMITS + "echo hi"])
        self.assertEqual(fallback, sandbox.sandbox_argv("echo hi", "/runs/r1", None, mode="fallback"))  # same either way
        self.assertNotIn("/content", fallback)

    def test_custom_env(self):
        argv = sandbox.sandbox_argv("true", "/runs/r1", {"A": "1", "B": "two"})
        start = argv.index("--clearenv") + 1
        self.assertEqual(argv[start:start + 6], ["--setenv", "A", "1", "--setenv", "B", "two"])
        self.assertEqual(argv[start + 6:], ["bash", "-c", V6_LIMITS + "true"])

    def test_bad_mode(self):
        with self.assertRaises(ValueError):
            sandbox.sandbox_argv("true", "/runs/r1", None, mode="nope")

    def test_check_ro_paths(self):
        self.assertEqual(sandbox.check_ro_paths(["/opt/conda", "/srv/x"]), ("/opt/conda", "/srv/x"))
        self.assertEqual(sandbox.check_ro_paths([]), ())
        for bad in ("/", "opt/conda", "", "/opt/../etc", "/opt/conda/", "//opt", "/tmp", "/tmp/venv", "/proc/x", "/dev",
                    "/workspace", "/workspace/project", "/workspace/project/x", 3):
            with self.subTest(path=bad), self.assertRaises(ValueError):
                sandbox.check_ro_paths([bad])

    def test_constants(self):
        self.assertEqual(sandbox.OUT_CAP, 8000)
        self.assertEqual(sandbox.OUT_BYTES, 1_000_000)
        self.assertEqual(sandbox.LIMITS, V6_LIMITS)
        self.assertEqual(sum([["--setenv", k, v] for k, v in sandbox.ENVV.items()], []), V6_SETENV)


class ProbeVerdictTest(unittest.TestCase):
    """The probe evaluator passes only explicit isolation markers; each false positive fails."""

    def failures(self, out, rc=0, wrote=True, content_mounted=True, **kw):
        return sandbox._probe_failures(out, rc, wrote, content_mounted, **kw)

    def assert_fails(self, out, **kwargs):
        self.assertNotEqual(self.failures(out, **kwargs), [], out)

    def test_isolated_passes(self):
        self.assertEqual(self.failures(GOOD_PROBE), [])

    def test_no_content_on_host_passes(self):
        self.assertEqual(self.failures(GOOD_PROBE.replace("DIR:/content:0", "DIR:/content:absent"),
                                       content_mounted=False), [])

    def test_timeout_fails(self):
        self.assert_fails(GOOD_PROBE.replace("NET:unreachable", "NET:timeout"))

    def test_no_interfaces_passes(self):
        self.assertEqual(self.failures(GOOD_PROBE.replace('IFACES:["lo"]', "IFACES:[]")), [])

    def test_extra_interface_fails(self):
        self.assert_fails(GOOD_PROBE.replace('IFACES:["lo"]', 'IFACES:["eth0", "lo"]'))
        self.assert_fails(GOOD_PROBE.replace('IFACES:["lo"]', 'IFACES:["lo", "lo,"]'))   # a name with a comma
        self.assert_fails(GOOD_PROBE.replace('IFACES:["lo"]', "IFACES:lo,lo,"))         # not JSON

    def test_no_ifaces_marker_fails(self):
        self.assert_fails(GOOD_PROBE.replace('IFACES:["lo"]\n', ""))
        self.assert_fails(GOOD_PROBE.replace('IFACES:["lo"]', "IFACES:error [Errno 1] Operation not permitted"))

    def test_connection_refused_fails(self):
        self.assert_fails(GOOD_PROBE.replace("NET:unreachable", "NET:error errno=111 [Errno 111] Connection refused"))

    def test_connected_fails(self):
        self.assert_fails(GOOD_PROBE.replace("NET:unreachable", "NET:connected"))

    def test_no_net_marker_fails(self):
        self.assert_fails(GOOD_PROBE.replace("NET:unreachable", "bash: python3: command not found"))

    def test_content_entry_not_drive_fails(self):
        self.assert_fails(GOOD_PROBE.replace("DIR:/content:0", "DIR:/content:1\n  /content/sample_data"))

    def test_content_absent_when_mounted_fails(self):
        self.assert_fails(GOOD_PROBE.replace("DIR:/content:0", "DIR:/content:absent"))

    def test_dir_count_not_zero_fails(self):
        self.assert_fails(GOOD_PROBE.replace("DIR:/tmp:0", "DIR:/tmp:2\n  /tmp/\n  "))   # a file named newline
        self.assert_fails(GOOD_PROBE.replace("DIR:/root:0", "DIR:/root:1\n  /root/.bashrc"))
        self.assert_fails(GOOD_PROBE.replace("DIR:/tmp:0", "DIR:/tmp:"))                  # no count printed
        self.assert_fails(GOOD_PROBE.replace("DIR:/tmp:0", "DIR:/tmp:0\nDIR:/tmp:3"))     # one marker per folder

    def test_not_a_directory_fails(self):
        self.assert_fails(GOOD_PROBE.replace("DIR:/tmp:0", "DIR:/tmp:notdir"))
        self.assert_fails(GOOD_PROBE.replace("DIR:/content:0", "DIR:/content:notdir"))

    def test_missing_write_fails(self):
        self.assert_fails(GOOD_PROBE, wrote=False)
        self.assert_fails(GOOD_PROBE.replace("WRITE:ok", "WRITE:fail"))

    def test_wrong_pwd_fails(self):
        self.assert_fails(GOOD_PROBE.replace("PWD:/workspace/project", "PWD:/"))

    def test_bwrap_error_fails(self):
        self.assert_fails(GOOD_PROBE + "\nbwrap: Can't mkdir /content: Read-only file system")

    def test_exit_status_fails(self):
        self.assert_fails(GOOD_PROBE, rc=1)

    def test_fallback_isolated_passes(self):
        self.assertEqual(self.failures(GOOD_FALLBACK, content_mounted=False, mode="fallback"), [])

    def test_fallback_wants_root_and_content_absent(self):
        self.assert_fails(GOOD_FALLBACK.replace("DIR:/root:absent", "DIR:/root:0"), mode="fallback")
        self.assert_fails(GOOD_FALLBACK.replace("DIR:/root:absent", "DIR:/root:1\n  /root/.bashrc"), mode="fallback")
        self.assert_fails(GOOD_FALLBACK.replace("DIR:/content:absent", "DIR:/content:0"), mode="fallback")
        self.assert_fails(GOOD_FALLBACK.replace("DIR:/tmp:0", "DIR:/tmp:absent"), mode="fallback")
        self.assert_fails(GOOD_PROBE, mode="fallback")          # the colab shape is not an allowlisted root

    def test_fallback_root_unchecked_under_a_ro_path(self):
        out = GOOD_FALLBACK.replace("DIR:/root:absent", "DIR:/root:1\n  /root/venv")
        self.assertEqual(self.failures(out, mode="fallback", ro_paths=("/root/venv",)), [])
        self.assert_fails(out, mode="fallback", ro_paths=("/opt/venv",))

    def test_sentinels(self):
        tokens = ("a" * 32, "b" * 32)
        hidden = GOOD_FALLBACK + "\nSENTINEL:0:hidden\nSENTINEL:1:hidden"
        self.assertEqual(self.failures(hidden, mode="fallback", tokens=tokens), [])
        self.assert_fails(GOOD_FALLBACK + "\nSENTINEL:0:hidden", mode="fallback", tokens=tokens)        # one missing
        self.assert_fails(hidden.replace("SENTINEL:1:hidden", "SENTINEL:1:visible\n  grs sandbox sentinel " + "b" * 32),
                          mode="fallback", tokens=tokens)
        self.assert_fails(hidden.replace("SENTINEL:0:hidden", "SENTINEL:0:visible"), mode="fallback", tokens=tokens)
        self.assert_fails(hidden + "\n  " + "a" * 32, mode="fallback", tokens=tokens)                   # secret leaked
        self.assert_fails(hidden + "\nSENTINEL:0:hidden", mode="fallback", tokens=tokens)               # one marker each
        self.assertEqual(self.failures(GOOD_PROBE + "\nSENTINEL:0:hidden", tokens=tokens[:1]), [])        # colab mode too
        self.assert_fails(GOOD_PROBE + "\nSENTINEL:0:visible", tokens=tokens[:1])

    def test_sentinel_shell(self):
        # the real sentinel check in plain bash: a readable file is visible (with its first bytes), a missing one hidden
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        folder = os.path.join(tmp, "it's here")
        os.mkdir(folder)
        path = os.path.join(folder, "sentinel.txt")
        Path(path).write_text("grs sandbox sentinel " + "c" * 32 + "\n")
        gone = os.path.join(tmp, "gone", "sentinel.txt")
        with mock.patch.object(sandbox, "sandbox_argv", plain_bash):
            out, rc = sandbox._run(sandbox.sentinel_check(0, path) + sandbox.sentinel_check(1, gone), tmp, 10,
                                   sandbox.OUT_BYTES, "fallback")
        self.assertEqual(rc, 0, out)
        lines = out.splitlines()
        self.assertIn("SENTINEL:0:visible", lines)
        self.assertIn("c" * 32, out)
        self.assertIn("SENTINEL:1:hidden", lines)
        fails = " ".join(self.failures(GOOD_FALLBACK + "\n" + out, mode="fallback", tokens=["c" * 32, "d" * 32]))
        self.assertIn("sentinel file 0", fails)
        self.assertNotIn("sentinel file 1", fails)

    def test_probe_scripts_parse(self):
        subprocess.run(["bash", "-n", "-c", sandbox.LIMITS + sandbox.PROBE_CMD + sandbox.sentinel_check(0, "/a b/'c'/s")],
                       check=True)
        compile(sandbox.NET_PY, "net_check", "exec")

    def test_probe_shell_markers(self):
        # the dir, pwd and write parts emit one marker each when run in plain bash (no network part)
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        with mock.patch.object(sandbox, "sandbox_argv", plain_bash):
            out, rc = sandbox._run(sandbox.DIRS_CHECK + sandbox.PWD_WRITE_CHECK, tmp, 10, sandbox.OUT_BYTES, "colab")
        self.assertEqual(rc, 0, out)
        lines = out.splitlines()
        for d in ("/content", "/tmp", "/root"):
            marks = [l for l in lines if l.startswith(f"DIR:{d}:")]
            self.assertEqual(len(marks), 1, out)
            self.assertRegex(marks[0], r"^DIR:[/a-z]+:(absent|notdir|[0-9]+)$")
        self.assertTrue(all(l.startswith(("DIR:", "PWD:", "WRITE:", "  ")) for l in lines), out)
        self.assertIn("WRITE:ok", lines)
        self.assertTrue(os.path.exists(os.path.join(tmp, "ok_here")))

    def test_dir_count_shell(self):
        # the real dir check on temp paths: a file named newline counts, an empty folder is 0, a missing one absent,
        # a regular file notdir
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        newline_dir, empty_dir, link, missing, file = (os.path.join(tmp, n)
                                                       for n in ("nl", "empty", "link", "missing", "file"))
        os.mkdir(newline_dir)
        os.mkdir(empty_dir)
        open(os.path.join(newline_dir, "\n"), "w").close()
        open(file, "w").close()
        os.symlink(newline_dir, link)                      # a symlinked folder is counted through the link
        script = sandbox.DIRS_CHECK.replace("/content /tmp /root", " ".join(
            map(shlex.quote, (newline_dir, empty_dir, link, missing, file))))
        self.assertNotEqual(script, sandbox.DIRS_CHECK)
        with mock.patch.object(sandbox, "sandbox_argv", plain_bash):
            out, rc = sandbox._run(script, tmp, 10, sandbox.OUT_BYTES, "colab")
        self.assertEqual(rc, 0, out)
        marks = {l.rsplit(":", 1)[0][4:]: l.rsplit(":", 1)[1] for l in out.splitlines() if l.startswith("DIR:")}
        self.assertEqual(marks[empty_dir], "0")
        self.assertEqual(marks[missing], "absent")
        self.assertNotIn(marks[newline_dir], ("0", "", "absent"))
        self.assertNotIn(marks[link], ("0", "", "absent"))
        self.assertEqual(marks[file], "notdir")


class StartupCheckTest(unittest.TestCase):
    """Mode choice of startup_check with the probe faked (no bwrap needed)."""

    SENTINELS = [("/home/u/.grs_sentinel_x", "/home/u/.grs_sentinel_x/sentinel.txt", "e" * 32)]

    def setUp(self):
        self.made = mock.MagicMock()
        for patcher in (mock.patch.object(sandbox, "_active_mode", None),
                        mock.patch.object(sandbox, "_ro_paths", ()),
                        mock.patch.object(sandbox, "_on_colab", return_value=True),
                        mock.patch.object(sandbox, "_make_sentinels", return_value=self.SENTINELS),
                        mock.patch("grs.sandbox.shutil.rmtree", self.made.rmtree),
                        mock.patch("grs.sandbox.os.makedirs")):    # the Mac root is read-only: no /workspace here
            patcher.start()
            self.addCleanup(patcher.stop)

    def _check(self, results, have=("bwrap", "unshare"), ro_paths=()):
        tried, self.probe_args = [], []

        def fake_probe(mode, sentinels=(), ro=()):
            tried.append(mode)
            self.probe_args.append((mode, list(sentinels), tuple(ro)))
            if isinstance(results[mode], BaseException):
                raise results[mode]
            return results[mode]

        which = lambda name: f"/usr/bin/{name}" if name in have else None
        with mock.patch.object(sandbox, "_probe", side_effect=fake_probe), \
                mock.patch("grs.sandbox.shutil.which", side_effect=which):
            return sandbox.startup_check(ro_paths), tried

    def assert_sentinels_removed(self):
        self.made.rmtree.assert_any_call(self.SENTINELS[0][0], ignore_errors=True)

    def test_colab_mode_first(self):
        out, tried = self._check({"colab": (True, "colab probe"), "fallback": (True, "fallback probe")})
        self.assertEqual(out, ("colab probe", "colab"))
        self.assertEqual(tried, ["colab"])
        self.assertEqual(sandbox._active_mode, "colab")
        self.assertEqual(self.probe_args, [("colab", self.SENTINELS, ())])   # the sentinels go to every probe
        self.assert_sentinels_removed()

    def test_fallback_when_colab_fails(self):
        out, tried = self._check({"colab": (False, "colab probe"), "fallback": (True, "fallback probe")})
        self.assertEqual(out, ("fallback probe", "fallback"))
        self.assertEqual(tried, ["colab", "fallback"])
        self.assertEqual(sandbox._active_mode, "fallback")

    def test_off_colab_only_fallback(self):
        # a rented host or Kaggle: the colab mode (read-only host root) is never tried
        with mock.patch.object(sandbox, "_on_colab", return_value=False):
            out, tried = self._check({"colab": (True, "colab probe"), "fallback": (True, "fallback probe")})
        self.assertEqual(out, ("fallback probe", "fallback"))
        self.assertEqual(tried, ["fallback"])
        with mock.patch.object(sandbox, "_on_colab", return_value=False), self.assertRaises(RuntimeError) as ctx:
            self._check({"colab": (True, ""), "fallback": (False, "fallback probe text")})
        self.assertIn("not a Colab host", str(ctx.exception))

    def test_ro_paths_go_to_the_fallback_probe_and_run_cmd(self):
        tmp = "/opt/grs_ro_test_venv"                      # not under /tmp (refused): reported as an existing folder
        real_isdir = os.path.isdir
        self.enterContext(mock.patch("grs.sandbox.os.path.isdir", side_effect=lambda p: p == tmp or real_isdir(p)))
        with mock.patch.object(sandbox, "_on_colab", return_value=False):
            self._check({"fallback": (True, "fallback probe")}, ro_paths=[tmp])
        self.assertEqual(self.probe_args, [("fallback", self.SENTINELS, (tmp,))])
        self.assertEqual(sandbox._ro_paths, (tmp,))
        with mock.patch.object(sandbox, "_run", return_value=("", 0)) as run:
            sandbox.run_cmd("ls", "/runs/r1")
        self.assertEqual(run.call_args.args[-2:], ("fallback", (tmp,)))
        self._check({"colab": (True, "colab probe"), "fallback": (True, "")}, ro_paths=[tmp])
        self.assertEqual(self.probe_args, [("colab", self.SENTINELS, ())])
        self.assertEqual(sandbox._ro_paths, ())

    def test_missing_or_bad_ro_path(self):
        with self.assertRaisesRegex(RuntimeError, "not folders on this host"):
            self._check({"colab": (True, ""), "fallback": (True, "")}, ro_paths=["/no/such/grs/folder"])
        with self.assertRaises(ValueError):
            self._check({"colab": (True, ""), "fallback": (True, "")}, ro_paths=["relative/path"])
        self.assertIsNone(sandbox._active_mode)

    def test_colab_skipped_without_unshare(self):
        out, tried = self._check({"colab": (True, "colab probe"), "fallback": (True, "fallback probe")}, have=("bwrap",))
        self.assertEqual(out, ("fallback probe", "fallback"))
        self.assertEqual(tried, ["fallback"])

    def test_no_mode_passes(self):
        with self.assertRaises(RuntimeError) as ctx:
            self._check({"colab": (False, "colab probe text"), "fallback": (False, "fallback probe text")})
        self.assertIn("colab probe text", str(ctx.exception))
        self.assertIn("fallback probe text", str(ctx.exception))
        self.assertIsNone(sandbox._active_mode)
        self.assert_sentinels_removed()

    def test_full_probe_text_kept(self):
        long_colab, long_fallback = "C" * 500 + "colab start" + "c" * 1000, "F" * 500 + "fallback start" + "f" * 1000
        with self.assertRaises(RuntimeError) as ctx:
            self._check({"colab": (False, long_colab), "fallback": (False, long_fallback)})
        self.assertIn(long_colab, str(ctx.exception))
        self.assertIn(long_fallback, str(ctx.exception))

    def test_launch_error_goes_to_next_mode(self):
        out, tried = self._check({"colab": FileNotFoundError(2, "No such file or directory", "unshare"),
                                  "fallback": (True, "fallback probe")})
        self.assertEqual(out, ("fallback probe", "fallback"))
        self.assertEqual(tried, ["colab", "fallback"])

    def test_launch_errors_listed(self):
        with self.assertRaises(RuntimeError) as ctx:
            self._check({"colab": FileNotFoundError(2, "No such file or directory", "unshare"),
                         "fallback": OSError(13, "Permission denied", "bwrap")})
        msg = str(ctx.exception)
        self.assertIn("colab", msg)
        self.assertIn("No such file or directory", msg)
        self.assertIn("fallback", msg)
        self.assertIn("Permission denied", msg)
        self.assertIsNone(sandbox._active_mode)

    def test_mount_point_error_skips_colab_only(self):
        # the fallback mode needs no host folder: a mount point that cannot be made only skips the colab mode
        with mock.patch("grs.sandbox.os.makedirs", side_effect=PermissionError(13, "Permission denied", "/workspace")):
            out, tried = self._check({"colab": (True, "colab probe"), "fallback": (True, "fallback probe")})
        self.assertEqual((out, tried), (("fallback probe", "fallback"), ["fallback"]))
        with mock.patch("grs.sandbox.os.makedirs", side_effect=PermissionError(13, "Permission denied", "/workspace")):
            with self.assertRaises(RuntimeError) as ctx:
                self._check({"colab": (True, ""), "fallback": (False, "fallback probe text")})
        self.assertIn("cannot create the mount point /workspace/project", str(ctx.exception))

    def test_no_bwrap(self):
        with self.assertRaises(RuntimeError) as ctx:
            self._check({"colab": (True, ""), "fallback": (True, "")}, have=("unshare",))
        self.assertIn("bwrap", str(ctx.exception))
        self.assertIsNone(sandbox._active_mode)


class ColabDetectionTest(unittest.TestCase):
    def detect(self, dirs, env):
        with mock.patch("grs.sandbox.os.path.isdir", side_effect=lambda p: p in dirs), \
                mock.patch.dict(os.environ, env, clear=True), \
                mock.patch("grs.sandbox.importlib.util.find_spec", return_value=None):
            return sandbox._on_colab()

    def test_colab_only(self):
        self.assertTrue(self.detect({"/content"}, {"COLAB_RELEASE_TAG": "release-colab"}))
        self.assertFalse(self.detect(set(), {"COLAB_RELEASE_TAG": "release-colab"}))              # no /content
        self.assertFalse(self.detect({"/content"}, {}))                                            # no Colab runtime
        # Kaggle's image is built on Colab's (/content and the Colab runtime are there), but it is not Colab
        self.assertFalse(self.detect({"/content", "/kaggle"}, {"COLAB_RELEASE_TAG": "x"}))
        self.assertFalse(self.detect({"/content"}, {"COLAB_RELEASE_TAG": "x", "KAGGLE_KERNEL_RUN_TYPE": "Batch"}))


class SentinelTest(unittest.TestCase):
    """_make_sentinels writes one sentinel under the home folder and one under the current folder."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.home, self.cwd = os.path.join(self.tmp, "home"), os.path.join(self.tmp, "cwd")
        os.mkdir(self.home)
        os.mkdir(self.cwd)

    def make(self, home, cwd):
        with mock.patch("grs.sandbox.os.path.expanduser", return_value=home), \
                mock.patch("grs.sandbox.os.getcwd", return_value=cwd):
            return sandbox._make_sentinels()

    def test_home_and_cwd(self):
        made = self.make(self.home, self.cwd)
        self.assertEqual([os.path.dirname(f) for f, _, _ in made], [self.home, self.cwd])
        for folder, path, secret in made:
            self.assertTrue(os.path.basename(folder).startswith(".grs_sentinel_"))
            self.assertEqual(os.path.dirname(path), folder)
            self.assertIn(secret, Path(path).read_text())
            self.assertEqual(len(secret), 32)
        self.assertNotEqual(made[0][2], made[1][2])

    def test_same_folder_once(self):
        self.assertEqual(len(self.make(self.home, self.home)), 1)

    def test_unwritable_place_skipped(self):
        made = self.make(os.path.join(self.tmp, "no_such_home"), self.cwd)
        self.assertEqual([os.path.dirname(f) for f, _, _ in made], [self.cwd])
        with self.assertRaisesRegex(RuntimeError, "sentinel"):
            self.make(os.path.join(self.tmp, "nope1"), os.path.join(self.tmp, "nope2"))


class RunCmdTest(unittest.TestCase):
    """run_cmd keeps v6 sb behaviour; the command runs in plain bash (sandbox_argv patched)."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        for patcher in (mock.patch.object(sandbox, "sandbox_argv", plain_bash),
                        mock.patch.object(sandbox, "_active_mode", "colab")):
            patcher.start()
            self.addCleanup(patcher.stop)

    def child_cmd(self, name):
        """Command whose background child is `sleep 30.<unique digits>`; returns (cmd, pid file, tag).

        Its cleanup is registered here, before run_cmd, so a failed assertion still kills the tagged child.
        """
        tag = f"sleep 30.{random.randrange(100000, 1000000)}"
        pid_file = os.path.join(self.tmp, name)
        self.addCleanup(self.kill_child, pid_file, tag)
        return f"{tag} & echo $! > {shlex.quote(pid_file)}; wait", pid_file, tag

    @staticmethod
    def kill_child(pid_file, tag):
        try:
            with open(pid_file) as f:
                pid = int(f.read())
        except (FileNotFoundError, ValueError):
            return                                   # the child never wrote its PID
        kill_if_ours(pid, tag)

    def assert_child_dead(self, pid_file, tag):
        """The background child is gone within 3 s: ps shows nothing or a zombie (Z) for its PID."""
        with open(pid_file) as f:
            pid = int(f.read())
        deadline = time.time() + 3
        while time.time() < deadline:
            stat = ps_field("stat", pid)
            if not stat or stat.startswith("Z"):
                return
            time.sleep(0.05)
        self.fail(f"background child {pid} ({tag}) still running: state {stat}")

    def test_kill_if_ours(self):
        tag = f"sleep 30.{random.randrange(100000, 1000000)}"
        p = subprocess.Popen(tag.split())
        self.addCleanup(p.wait)
        self.addCleanup(lambda: p.poll() is None and p.kill())   # cleanups run last-first: kill, then wait
        deadline = time.time() + 3
        while tag not in ps_field("command", p.pid) and time.time() < deadline:
            time.sleep(0.02)                         # wait for exec
        kill_if_ours(p.pid, "sleep 30.not-this-one")
        self.assertIsNone(p.poll())                  # another tag: not signalled
        kill_if_ours(p.pid, tag)
        self.assertEqual(p.wait(timeout=3), -signal.SIGKILL)

    def test_kill_if_ours_pidfd_fallback(self):
        # Python has os.pidfd_open but the call fails (old kernel: ENOSYS; or EPERM): the tag check + os.kill is used
        for code in (errno.ENOSYS, errno.EPERM):
            with self.subTest(errno=errno.errorcode[code]):
                tag = f"sleep 30.{random.randrange(100000, 1000000)}"
                p = subprocess.Popen(tag.split())
                self.addCleanup(p.wait)
                self.addCleanup(lambda p=p: p.poll() is None and p.kill())
                deadline = time.time() + 3
                while tag not in ps_field("command", p.pid) and time.time() < deadline:
                    time.sleep(0.02)
                with mock.patch("os.pidfd_open", create=True, side_effect=OSError(code, os.strerror(code))) as pidfd, \
                        mock.patch("os.kill", wraps=os.kill) as kill:
                    kill_if_ours(p.pid, tag)
                pidfd.assert_called_once_with(p.pid)
                kill.assert_called_once_with(p.pid, signal.SIGKILL)
                self.assertEqual(p.wait(timeout=3), -signal.SIGKILL)

    def test_ps_field(self):
        self.assertTrue(ps_field("stat", os.getpid()))
        p = subprocess.Popen(["true"])
        p.wait()
        self.assertEqual(ps_field("stat", p.pid), "")   # reaped: rc 1, no output means gone
        with mock.patch("subprocess.run", return_value=subprocess.CompletedProcess([], 2, "", "ps: bad option")):
            with self.assertRaises(RuntimeError):
                ps_field("stat", 1)

    def test_needs_startup_check(self):
        with mock.patch.object(sandbox, "_active_mode", None):
            with self.assertRaises(RuntimeError) as ctx:
                sandbox.run_cmd("echo hi", self.tmp)
        self.assertEqual(str(ctx.exception), "call startup_check() first")

    def test_output_and_rc(self):
        self.assertEqual(sandbox.run_cmd("echo hi; echo err >&2; exit 3", self.tmp), ("hi\nerr", 3))

    def test_output_cut_and_drained(self):
        out, rc = sandbox.run_cmd("head -c 200000 /dev/zero | tr '\\0' a", self.tmp, timeout=10, out_bytes=1000)
        self.assertEqual(rc, 0)                 # rc 0 (not 124): the rest was drained, the writer never blocked
        self.assertEqual(out, "a" * 1000)

    def test_timeout(self):
        start = time.time()
        out, rc = sandbox.run_cmd("echo started; sleep 5", self.tmp, timeout=1)
        self.assertLess(time.time() - start, 3)
        self.assertEqual(rc, 124)
        self.assertEqual(out, "started\ncommand timed out")

    def test_timeout_kills_process_group(self):
        cmd, pid_file, tag = self.child_cmd("pid")
        start = time.time()
        out, rc = sandbox.run_cmd(cmd, self.tmp, timeout=1)
        self.assertLess(time.time() - start, 3)
        self.assertEqual((out, rc), ("command timed out", 124))
        self.assert_child_dead(pid_file, tag)

    def test_interrupt_kills_process_group(self):
        real_selector = sandbox.selectors.DefaultSelector
        for exc in (KeyboardInterrupt, RuntimeError):
            with self.subTest(exc=exc.__name__):
                cmd, pid_file, tag = self.child_cmd(f"pid_{exc.__name__}")

                class InterruptingSelector:
                    def __init__(self):
                        self.real = real_selector()

                    def register(self, *a, **k):
                        return self.real.register(*a, **k)

                    def select(self, timeout=None):
                        time.sleep(0.5)                       # the child is running and its PID written by now
                        raise exc("interrupted")

                    def close(self):
                        self.real.close()

                start = time.time()
                with mock.patch.object(sandbox.selectors, "DefaultSelector", InterruptingSelector):
                    with self.assertRaises(exc):
                        sandbox.run_cmd(cmd, self.tmp, timeout=60)
                self.assertLess(time.time() - start, 3)      # killed at once, not reaped after the child ends itself
                self.assert_child_dead(pid_file, tag)


@unittest.skipUnless(shutil.which("bwrap") and os.environ.get("GRS_NO_LIVE_SANDBOX") != "1",
                     "bubblewrap (bwrap) not installed, or GRS_NO_LIVE_SANDBOX=1")
class LiveSandboxTest(unittest.TestCase):
    """Real bwrap runs (Colab, a rented GPU box, the Kaggle CPU kernel)."""

    @classmethod
    def setUpClass(cls):
        cls.probe, cls.mode = sandbox.startup_check()

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_mode_and_probe(self):
        self.assertIn(self.mode, ("colab", "fallback"))
        self.assertEqual(self.mode == "colab", sandbox._on_colab())
        self.assertIn("PWD:/workspace/project", self.probe.splitlines())
        self.assertIn("SENTINEL:0:hidden", self.probe.splitlines())
        self.assertTrue(self.probe.endswith("probe: pass"), self.probe)

    def test_echo_and_write(self):
        self.assertEqual(sandbox.run_cmd("pwd; echo hi > f.txt; cat f.txt", self.tmp), ("/workspace/project\nhi", 0))
        self.assertTrue(os.path.exists(os.path.join(self.tmp, "f.txt")))

    def test_env_cleared(self):
        os.environ["GRS_SECRET_TEST"] = "x"
        self.addCleanup(os.environ.pop, "GRS_SECRET_TEST", None)
        out, rc = sandbox.run_cmd("echo \"[$GRS_SECRET_TEST]\" $HOME $TZ", self.tmp)
        self.assertEqual((out, rc), ("[] /workspace/project UTC", 0))

    def test_network_blocked(self):
        out, rc = sandbox.run_cmd(sandbox.NET_CHECK, self.tmp)
        self.assertEqual(rc, 0, out)
        lines = out.splitlines()
        self.assertIn("NET:unreachable", lines)
        ifaces = [l for l in lines if l.startswith("IFACES:")]
        self.assertEqual(len(ifaces), 1, out)
        self.assertIn(parse_ifaces(ifaces[0]), (["lo"], []), out)

    def test_host_dirs_hidden(self):
        out, rc = sandbox.run_cmd(sandbox.DIRS_CHECK, self.tmp)
        self.assertEqual(rc, 0, out)
        if self.mode == "colab":
            content = "DIR:/content:0" if os.path.isdir("/content") else "DIR:/content:absent"
            self.assertEqual(out.splitlines(), [content, "DIR:/tmp:0", "DIR:/root:0"])
        else:
            self.assertEqual(out.splitlines(), ["DIR:/content:absent", "DIR:/tmp:0", "DIR:/root:absent"])

    def test_home_and_cwd_hidden(self):
        # fresh sentinels outside the project (home and current folder) cannot be seen from a command
        made = sandbox._make_sentinels()
        try:
            cmd = "".join(sandbox.sentinel_check(i, path) for i, (_, path, _) in enumerate(made))
            out, rc = sandbox.run_cmd(cmd, self.tmp)
        finally:
            for folder, _, _ in made:
                shutil.rmtree(folder, ignore_errors=True)
        self.assertEqual(rc, 0, out)
        self.assertEqual(out.splitlines(), [f"SENTINEL:{i}:hidden" for i in range(len(made))])
        for _, _, secret in made:
            self.assertNotIn(secret, out)

    def test_fallback_probe_directly(self):
        # the allowlisted fallback mode, whatever mode startup_check picked on this host
        made = sandbox._make_sentinels()
        try:
            ok, probe = sandbox._probe("fallback", made)
        finally:
            for folder, _, _ in made:
                shutil.rmtree(folder, ignore_errors=True)
        self.assertTrue(ok, probe)

    def test_fallback_ro_path(self):
        # a sandbox_ro_paths folder is readable (not writable) in fallback mode; without it the folder is hidden
        extra = tempfile.mkdtemp(prefix=".grs_ro_", dir=os.path.expanduser("~"))
        self.addCleanup(shutil.rmtree, extra, True)
        Path(extra, "tool.txt").write_text("visible\n")
        cmd = f"cat {shlex.quote(extra)}/tool.txt; touch {shlex.quote(extra)}/new 2>/dev/null && echo WROTE"
        out, rc = sandbox._run(cmd, self.tmp, 10, sandbox.OUT_BYTES, "fallback", (extra,))
        self.assertEqual(out.splitlines()[0], "visible", out)
        self.assertNotIn("WROTE", out)
        out, rc = sandbox._run(f"cat {shlex.quote(extra)}/tool.txt", self.tmp, 10, sandbox.OUT_BYTES, "fallback")
        self.assertNotEqual(rc, 0, out)
        self.assertNotIn("visible", out)

    def test_root_read_only(self):
        out, rc = sandbox.run_cmd("touch /usr/grs_ro_test", self.tmp)
        self.assertNotEqual(rc, 0)

    def test_heredoc_and_tmp(self):
        # the model writes files with heredocs; /tmp is a writable empty tmpfs in both modes
        out, rc = sandbox.run_cmd("cat > f.py << 'EOF'\nprint('ok')\nEOF\npython3 f.py; mktemp", self.tmp)
        self.assertEqual(rc, 0, out)
        self.assertEqual(out.splitlines()[0], "ok")
        self.assertTrue(out.splitlines()[1].startswith("/tmp/"), out)

    def test_live_timeout(self):
        out, rc = sandbox.run_cmd("sleep 5", self.tmp, timeout=1)
        self.assertEqual((out, rc), ("command timed out", 124))


if __name__ == "__main__":
    unittest.main()
