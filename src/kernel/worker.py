"""Persistent Python workspace. Stdio carries JSON messages to the supervisor."""

import contextlib
import io
import json
import os
import sys

import numpy as np
from IPython.core.interactiveshell import InteractiveShell
from traitlets.config import Config


def send(message):
    payload = json.dumps(message).encode()
    stream = sys.__stdout__.buffer
    stream.write(len(payload).to_bytes(4, "big") + payload)
    stream.flush()


class Output(io.StringIO):
    def __init__(self, limit):
        super().__init__()
        self.limit = limit

    def write(self, text):
        super().write(text[:max(0, self.limit - self.tell())])
        return len(text)


def main():
    puzzle = json.loads(input())
    text_limit = puzzle["text_limit"]

    def checked_grid(grid):
        array = np.asarray(grid)
        if (array.ndim != 2 or not all(1 <= n <= 30 for n in array.shape)
                or array.dtype.kind not in "iu" or array.min() < 0 or array.max() > 9):
            raise ValueError("submit expects a rectangular 1–30 by 1–30 grid of integers 0–9")
        return array.tolist()

    def submit(outputs):
        if not isinstance(outputs, (list, tuple)) or len(outputs) != len(puzzle["test_inputs"]):
            raise ValueError("submit expects one output grid per test input, in order")
        send({"submit": [checked_grid(grid) for grid in outputs]})
        os._exit(0)  # The submission was flushed; no further cell code should run.

    def rlm(prompt):
        if not isinstance(prompt, str) or not prompt:
            raise ValueError("rlm expects a nonempty question")
        send({"rlm": prompt[:text_limit]})
        return json.loads(sys.__stdin__.readline())

    namespace = {
        "np": np,
        "train": [{key: np.array(example[key]) for key in ("input", "output")}
                  for example in puzzle["examples"]],
        "test_inputs": [np.array(grid) for grid in puzzle["test_inputs"]],
    }
    if puzzle["root"]:
        namespace.update(submit=submit, rlm=rlm)

    config = Config()
    config.HistoryManager.enabled = False
    shell = InteractiveShell.instance(config=config, user_ns=namespace, ipython_dir="/opt/ipython")
    send({"ready_pid": os.getpid()})
    for line in sys.stdin:
        code = json.loads(line)
        output = Output(text_limit)
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            shell.run_cell(code)
        send({"output": output.getvalue()})


if __name__ == "__main__":
    main()
