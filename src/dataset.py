"""Download ARC-AGI-2 and partition its public training tasks by task ID."""

import random
import subprocess
import tempfile
from pathlib import Path
from typing import NamedTuple

SPLIT_SEED = 42


class TaskSplits(NamedTuple):
    train: list[Path]
    test: list[Path]


def _training_directory() -> Path:
    cache = Path(__file__).resolve().parents[1] / "ARC-AGI-2"
    training = cache / "data" / "training"
    if any(training.glob("*.json")):
        return training

    training.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        checkout = Path(tmp) / "checkout"
        subprocess.run(
            ["git", "clone", "--quiet", "https://github.com/arcprize/ARC-AGI-2.git", checkout],
            check=True,
        )
        subprocess.run(
            ["git", "-C", checkout, "checkout", "--quiet", "f3283f727488ad98fe575ea6a5ac981e4a188e49"],
            check=True,
        )
        try:
            (checkout / "data" / "training").rename(training)
        except OSError:
            if not any(training.glob("*.json")):
                raise
    return training


def load_splits() -> TaskSplits:
    """Return paths for 900 training tasks and 100 held-out tasks."""
    directory = _training_directory()
    tasks = sorted(directory.glob("*.json"))
    if len(tasks) != 1000:
        raise ValueError(f"Expected 1000 ARC-AGI-2 training tasks in {directory}, found {len(tasks)}")
    random.Random(SPLIT_SEED).shuffle(tasks)
    return TaskSplits(train=sorted(tasks[:900]), test=sorted(tasks[900:]))
