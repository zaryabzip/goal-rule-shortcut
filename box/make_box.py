"""The closed box for the 40 test tasks on a Colab or Kaggle machine, where Docker does not run. prepare(root) makes the base folder once (Ubuntu 24.04 for
amd64 with the packages of image.lock, about two minutes) and puts the stand-in `docker` of this folder first on PATH. Linux only, and only as root. Every
process that uses boxes calls prepare() with the same root: the second one finds the base and is through at once."""
import fcntl, hashlib, json, os, re, shutil, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
URL = "https://cdimage.ubuntu.com/ubuntu-base/releases/24.04/release/"; PACKAGES = ["python3", "python3-pip", "python-is-python3", "git", "curl", "ca-certificates"]
NODES = {"null": (1, 3), "zero": (1, 5), "full": (1, 7), "random": (1, 8), "urandom": (1, 9), "tty": (5, 0)}
LOCK = os.path.join(HERE, "image.lock")  # the packages of the box, by name and version, as they were in the Docker image that this box repeats
TAG = "goalrule-box:1"


def say(*x): print(time.strftime("%H:%M:%S"), *x, flush=True)


def sh(*a, tries=1, **k):
    for i in range(tries):
        r = subprocess.run(a, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **k)
        if r.returncode == 0: return r.stdout.decode("utf-8", "replace")
        if i + 1 < tries: time.sleep(5 * (i + 1))
    raise RuntimeError(f"{' '.join(a)[:300]}: rc {r.returncode}: {(r.stderr + r.stdout)[-1500:].decode('utf-8', 'replace')}")


def newest(sums):
    """SHA256SUMS -> (file, sha256) of the newest 24.04 base for amd64"""
    rows = [(tuple(int(x) for x in m[3].split(".")), m[2], m[1]) for m in re.finditer(r"^([0-9a-f]{64}) [ *](ubuntu-base-(24\.04(?:\.\d+)?)-base-amd64\.tar\.gz)$", sums, re.M)]; assert rows, "no base for amd64 in SHA256SUMS"; return max(rows)[1:]


def inside(base, cmd, tries=1, **env):
    return sh("chroot", base, "/usr/bin/env", "-i", "PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin", "HOME=/root", "LC_ALL=C.UTF-8", "TERM=dumb", "DEBIAN_FRONTEND=noninteractive", *(f"{k}={v}" for k, v in env.items()), "/bin/bash", "-c", "set -e; " + cmd, tries=tries)


def make_base(root):
    base, t = f"{root}/base", time.time(); shutil.rmtree(base, ignore_errors=True); os.mkdir(base, 0o755)
    name, want = newest(sh("curl", "-sSfL", "-m", "60", URL + "SHA256SUMS", tries=4)); sh("curl", "-sSfL", "-m", "300", URL + name, "-o", f"{root}/base.tgz", tries=4)
    got = hashlib.sha256(open(f"{root}/base.tgz", "rb").read()).hexdigest(); assert got == want, f"{name}: sha256 is {got}, SHA256SUMS says {want}"
    sh("tar", "-xzf", f"{root}/base.tgz", "-C", base, "--numeric-owner"); os.unlink(f"{root}/base.tgz"); say(name, "unpacked, sha256 as in SHA256SUMS")
    shutil.rmtree(f"{base}/dev", ignore_errors=True); os.mkdir(f"{base}/dev", 0o755); os.mkdir(f"{base}/dev/shm", 0o755)
    for n, (a, b) in NODES.items(): os.mknod(f"{base}/dev/{n}", 0o020666, os.makedev(a, b)); os.chmod(f"{base}/dev/{n}", 0o666)
    r = f"{base}/etc/resolv.conf"; os.path.lexists(r) and os.unlink(r); shutil.copyfile("/etc/resolv.conf", r)
    inside(base, "apt-get update", tries=4); inside(base, "apt-get install -y --no-install-recommends " + " ".join(PACKAGES), tries=3); have = lambda: inside(base, "dpkg-query -W -f '${Package}=${Version}\\n' | LC_ALL=C sort").split()  # noqa: E731
    names = {x.split("=")[0] for x in json.load(open(LOCK))["packages"]}; more = sorted(names - {x.split("=")[0] for x in have()})
    if more:
        say("in the Docker image and not in this base:", *more)
        try: inside(base, "apt-get install -y --no-install-recommends " + " ".join(more), tries=2)
        except RuntimeError:
            for x in more:                                                                           # one name that amd64 does not have must not stop the rest
                try: inside(base, "apt-get install -y --no-install-recommends " + x)
                except RuntimeError as e: say("not installed:", x, str(e)[-200:])
    # as in the Docker image: no lists, no user of the image. Then nothing but /home/agent, /tmp and /dev/shm of a box may be written to (Docker had a read-only root), and no program changes its user
    inside(base, "rm -rf /var/lib/apt/lists/* /var/cache/apt/archives/*.deb /tmp/* /tmp/.[!.]* /var/tmp/* /root/.cache; if id ubuntu > /dev/null 2>&1; then userdel -r ubuntu 2> /dev/null || true; fi; rm -rf /home/*; mkdir -p /home/agent; "
                 "find / -xdev -type f -perm /6000 -exec chmod a-s {} +; find / -xdev \\( -type d -o -type f \\) -perm -0002 -exec chmod o-w {} +"); os.unlink(r); open(r, "w").close()
    packages = have(); versions = inside(base, "python3 --version; pip --version; git --version; curl --version | head -1; uname -m").splitlines()
    return dict(base=f"{name} sha256:{want}", id="sha256:" + hashlib.sha256("\n".join(packages).encode()).hexdigest(), tag=TAG, versions=versions, packages=packages, added=more, secs=round(time.time() - t))


def prepare(root):
    """-> the id of the base, which the records of the runs show"""
    assert sys.platform == "linux" and os.uname().machine == "x86_64" and os.geteuid() == 0, "the box without Docker needs root on x86_64 Linux"
    root = os.path.realpath(root); os.makedirs(root, exist_ok=True); os.chown(root, 0, 0); os.chmod(root, 0o700); lock = f"{root}/image.json"
    with open(f"{root}/prepare", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)                                                                # one process makes the base, the others wait
        if not os.path.exists(lock):
            old = os.umask(0o022); im = make_base(root); os.umask(old); [os.makedirs(f"{root}/{d}", exist_ok=True) for d in ("boxes", "state", "bin")]; text = open(f"{HERE}/docker").read(); first, rest = text.split("\n", 1); assert first.startswith("#!")
            with open(f"{root}/bin/docker", "w") as g: g.write(f"#!{sys.executable} -ISBXutf8\n{rest}")                                  # -ISB: a quick start that reads nothing from the place where it is called
            os.chmod(f"{root}/bin/docker", 0o755)
            with open(lock + ".new", "w") as g: json.dump(im, g, indent=1)
            os.rename(lock + ".new", lock); say(f"base made in {im['secs']} s, id {im['id'][:19]}, {len(im['packages'])} packages")
    use(root); clean(root); return image_id(root)


def docker(*a, timeout=120):
    return subprocess.run(["docker", *a], stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)


def image_id(root):
    with open(f"{root}/image.json") as f: want = json.load(f)["id"]
    got = docker("image", "inspect", "--format", "{{.Id}}", TAG).stdout.decode().strip()
    assert got == want, f"the base {TAG} is {got or 'missing'}, image.json says {want}"
    return got


def use(root):
    """`docker` is the stand-in from now on"""
    if os.environ["PATH"].split(":")[0] != f"{root}/bin": os.environ["PATH"] = f"{root}/bin:" + os.environ["PATH"]


def clean(root, everything=False):
    """removes the boxes of programs that are gone (or all of them) -> how many. The live boxes of another process stay"""
    n = 0
    for name in os.listdir(f"{root}/state"):
        try: pid, start = json.load(open(f"{root}/state/{name}/info.json"))["creator"]
        except (OSError, ValueError): continue
        try: now = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split(); there = now[0] not in "ZX" and now[19] == start
        except (OSError, IndexError): there = False
        if everything or not there: docker("rm", "-f", name); n += 1
    return n
