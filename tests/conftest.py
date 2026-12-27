import gc
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]
os.environ.setdefault("HF_HUB_OFFLINE", "1")  # the tests load nothing from the network
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "2")  # tiny models are faster with few threads


@pytest.fixture(autouse=True)
def _give_memory_back():
    """a test that ends in an error can hold its model until Python cleans up"""
    yield
    gc.collect()


def pytest_terminal_summary(terminalreporter):
    """on a Mac a program that was started with tokens gets no sandbox, so the tests that need one are skipped. That must not look like a pass"""
    from goalrule import hide

    found = hide.secrets_in(hide.started_with()) if sys.platform == "darwin" else []
    if found and terminalreporter.stats.get("skipped"):
        terminalreporter.write_line(f"NOTE: this shell holds {', '.join(found)}, so tests that need the sandbox were SKIPPED. Without them: "
                                    'env -i HOME="$HOME" PATH="$PATH" python -m pytest tests', yellow=True)  # fmt: skip
