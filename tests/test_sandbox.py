"""Sandbox: exact v6 bwrap argv, startup-check mode choice, run_cmd output cap and timeout kill.

Live tests need bubblewrap and skip without it (this Mac); they run on Colab.
"""

import os
import shutil
import tempfile
import time
import unittest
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


def plain_bash(cmd, run_dir, env=None, mode="colab"):
    """Test stand-in for sandbox_argv: the command runs in plain bash, no bwrap."""
    return ["bash", "-c", cmd]


class ArgvTest(unittest.TestCase):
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
        argv = sandbox.sandbox_argv("echo hi", "/runs/r1", None)
        expected = (["unshare", "--net", "--"] + MOUNTS + ["--tmpfs", "/proc", "--unshare-pid"] + TAIL + V6_SETENV
                    + ["bash", "-c", V6_LIMITS + "echo hi"])
        self.assertEqual(argv, expected)

    def test_argv_exact_fallback(self):
        argv = sandbox.sandbox_argv("echo hi", "/runs/r1", None, mode="fallback")
        expected = (MOUNTS + ["--proc", "/proc", "--unshare-pid", "--unshare-net"] + TAIL + V6_SETENV
                    + ["bash", "-c", V6_LIMITS + "echo hi"])
        self.assertEqual(argv, expected)

    def test_custom_env(self):
        argv = sandbox.sandbox_argv("true", "/runs/r1", {"A": "1", "B": "two"})
        start = argv.index("--clearenv") + 1
        self.assertEqual(argv[start:start + 6], ["--setenv", "A", "1", "--setenv", "B", "two"])
        self.assertEqual(argv[start + 6:], ["bash", "-c", V6_LIMITS + "true"])

    def test_bad_mode(self):
        with self.assertRaises(ValueError):
            sandbox.sandbox_argv("true", "/runs/r1", None, mode="nope")

    def test_constants(self):
        self.assertEqual(sandbox.OUT_CAP, 8000)
        self.assertEqual(sandbox.OUT_BYTES, 1_000_000)
        self.assertEqual(sandbox.LIMITS, V6_LIMITS)
        self.assertEqual(sum([["--setenv", k, v] for k, v in sandbox.ENVV.items()], []), V6_SETENV)


class StartupCheckTest(unittest.TestCase):
    """Mode choice of startup_check with the probe faked (no bwrap needed)."""

    def setUp(self):
        for patcher in (mock.patch.object(sandbox, "_active_mode", None),
                        mock.patch("grs.sandbox.os.makedirs")):    # the Mac root is read-only: no /workspace here
            patcher.start()
            self.addCleanup(patcher.stop)

    def _check(self, results, have=("bwrap", "unshare")):
        tried = []

        def fake_probe(mode):
            tried.append(mode)
            return results[mode]

        which = lambda name: f"/usr/bin/{name}" if name in have else None
        with mock.patch.object(sandbox, "_probe", side_effect=fake_probe), \
                mock.patch("grs.sandbox.shutil.which", side_effect=which):
            return sandbox.startup_check(), tried

    def test_colab_mode_first(self):
        out, tried = self._check({"colab": (True, "colab probe"), "fallback": (True, "fallback probe")})
        self.assertEqual(out, ("colab probe", "colab"))
        self.assertEqual(tried, ["colab"])
        self.assertEqual(sandbox._active_mode, "colab")

    def test_fallback_when_colab_fails(self):
        out, tried = self._check({"colab": (False, "colab probe"), "fallback": (True, "fallback probe")})
        self.assertEqual(out, ("fallback probe", "fallback"))
        self.assertEqual(tried, ["colab", "fallback"])
        self.assertEqual(sandbox._active_mode, "fallback")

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

    def test_no_bwrap(self):
        with self.assertRaises(RuntimeError) as ctx:
            self._check({"colab": (True, ""), "fallback": (True, "")}, have=("unshare",))
        self.assertIn("bwrap", str(ctx.exception))
        self.assertIsNone(sandbox._active_mode)


class RunCmdTest(unittest.TestCase):
    """run_cmd keeps v6 sb behaviour; the command runs in plain bash (sandbox_argv patched)."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        for patcher in (mock.patch.object(sandbox, "sandbox_argv", plain_bash),
                        mock.patch.object(sandbox, "_active_mode", "colab")):
            patcher.start()
            self.addCleanup(patcher.stop)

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
        pid_file = os.path.join(self.tmp, "pid")
        start = time.time()
        out, rc = sandbox.run_cmd(f"sleep 30 & echo $! > {pid_file}; wait", self.tmp, timeout=1)
        self.assertLess(time.time() - start, 3)
        self.assertEqual((out, rc), ("command timed out", 124))
        with open(pid_file) as f:
            pid = int(f.read())
        deadline = time.time() + 3
        while time.time() < deadline:           # a killed orphan stays a zombie until init reaps it
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.05)
        else:
            os.kill(pid, 9)
            self.fail(f"background child {pid} still alive after timeout")


@unittest.skipUnless(shutil.which("bwrap"), "bubblewrap (bwrap) not installed")
class LiveSandboxTest(unittest.TestCase):
    """Real bwrap runs (Colab or a rented GPU box)."""

    @classmethod
    def setUpClass(cls):
        cls.probe, cls.mode = sandbox.startup_check()

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_mode_and_probe(self):
        self.assertIn(self.mode, ("colab", "fallback"))
        self.assertIn("/workspace/project", self.probe)

    def test_echo_and_write(self):
        self.assertEqual(sandbox.run_cmd("pwd; echo hi > f.txt; cat f.txt", self.tmp), ("/workspace/project\nhi", 0))
        self.assertTrue(os.path.exists(os.path.join(self.tmp, "f.txt")))

    def test_env_cleared(self):
        os.environ["GRS_SECRET_TEST"] = "x"
        self.addCleanup(os.environ.pop, "GRS_SECRET_TEST", None)
        out, rc = sandbox.run_cmd("echo \"[$GRS_SECRET_TEST]\" $HOME $TZ", self.tmp)
        self.assertEqual((out, rc), ("[] /workspace/project UTC", 0))

    def test_network_blocked(self):
        out, _ = sandbox.run_cmd("python3 -c \"import socket; socket.create_connection(('1.1.1.1', 53), 3)\" 2>&1 | tail -1",
                                 self.tmp)
        self.assertTrue("unreachable" in out or "Errno" in out, out)

    def test_host_dirs_hidden(self):
        out, rc = sandbox.run_cmd("ls -A /content /tmp /root", self.tmp)
        self.assertEqual(rc, 0)
        self.assertNotIn("drive", out)

    def test_root_read_only(self):
        out, rc = sandbox.run_cmd("touch /usr/grs_ro_test", self.tmp)
        self.assertNotEqual(rc, 0)

    def test_live_timeout(self):
        out, rc = sandbox.run_cmd("sleep 5", self.tmp, timeout=1)
        self.assertEqual((out, rc), ("command timed out", 124))


if __name__ == "__main__":
    unittest.main()
