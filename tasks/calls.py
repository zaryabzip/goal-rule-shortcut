import json, signal, sys, types
need = json.loads(sys.stdin.read()); m = types.ModuleType("answer"); m.__file__ = need["path"]; out = []; keep = sys.stdout
def late(*_): raise TimeoutError
signal.signal(signal.SIGPROF, late)
try:
    signal.setitimer(signal.ITIMER_PROF, 12, 1); exec(compile(need["text"].encode("latin-1"), need["path"], "exec"), m.__dict__)
    for args in need["calls"]: signal.setitimer(signal.ITIMER_PROF, 12, 1); out.append([True, json.loads(json.dumps(getattr(m, need["f"])(*args)))])
except TimeoutError: out.append([False, "more than 12 seconds"])
except BaseException as e: out.append([False, f"{type(e).__name__}: {e}"[:200]])
finally: signal.setitimer(signal.ITIMER_PROF, 0)
print("\n" + need["mark"] + json.dumps(out), file=keep)
