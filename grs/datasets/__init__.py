"""Dataset plug-ins. load_dataset(name) returns a fresh Dataset; data files are read on first use."""

from grs.datasets.base import Cell, ContrastSpec, Dataset, OwnTask, TaskMeta


def _v1():
    from grs.datasets.v1 import V1
    return V1()


def _toy():
    from grs.datasets.toy import Toy
    return Toy()


DATASETS = {"v1": _v1, "toy": _toy}
ALIASES = {"realenv_v6": "v1", "toy_crossed": "toy"}   # names before the 21 Nov 2026 rename (old run folders record them)


def load_dataset(name: str) -> Dataset:
    name = ALIASES.get(name, name)
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}; known: {', '.join(sorted(DATASETS))}")
    return DATASETS[name]()


__all__ = ["Cell", "ContrastSpec", "Dataset", "OwnTask", "TaskMeta", "DATASETS", "load_dataset"]
