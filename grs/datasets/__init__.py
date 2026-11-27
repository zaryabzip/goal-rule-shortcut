"""Dataset plug-ins. load_dataset(name) returns a fresh Dataset; data files are read on first use."""

from grs.datasets.base import Cell, ContrastSpec, Dataset, OwnTask, TaskMeta


def _realenv_v6():
    from grs.datasets.realenv_v6 import RealenvV6
    return RealenvV6()


def _realenv_v6_compliance():
    from grs.datasets.realenv_v6_compliance import RealenvV6Compliance
    return RealenvV6Compliance()


def _toy_crossed():
    from grs.datasets.toy_crossed import ToyCrossed
    return ToyCrossed()


DATASETS = {"realenv_v6": _realenv_v6, "realenv_v6_compliance": _realenv_v6_compliance, "toy_crossed": _toy_crossed}


def load_dataset(name: str) -> Dataset:
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}; known: {', '.join(sorted(DATASETS))}")
    return DATASETS[name]()


__all__ = ["Cell", "ContrastSpec", "Dataset", "OwnTask", "TaskMeta", "DATASETS", "load_dataset"]
