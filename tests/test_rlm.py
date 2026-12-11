"""Exercise the real Python kernel with scripted model turns and no Tinker calls."""

import asyncio
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import rlm


def cell(code):
    function = {"name": "python", "arguments": json.dumps({"code": code})}
    return {"role": "assistant", "tool_calls": [{"id": "functions.python:0", "type": "function", "function": function}]}


class HarnessTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rlm.build_kernel()

    def test_child_and_submission(self):
        async def sample(history, tools):
            self.assertEqual(tools, [rlm.PYTHON])
            root = "submit(grid)" in history[0]["content"]
            if len(history) == 2:
                self.assertNotIn("[[7, 6]]", str(history))
                if root:
                    return cell("import socket; x = train[0]['input'].copy(); "
                                "reply = rlm(socket.gethostname() + 'π' * 9000); print(len(reply)); print(reply)")
                question = history[1]["content"]
                self.assertEqual(len(question), 8192)
                hostname = question.rstrip("π")
                self.assertTrue(hostname and len(hostname) < 64)
                return cell(f"import socket; assert socket.gethostname() == {hostname!r}; "
                            "assert 'x' not in globals(); "
                            "shape = test_input.shape; test_input[:] = 0; shape")
            if not root:
                self.assertIn("(1, 2)", history[-1]["content"])
                return {"role": "assistant", "content": "π" * 10000}
            if len(history) == 4:
                self.assertEqual(history[-1]["content"], "10000\n" + "π" * (8192 - 6))
                self.assertEqual(history[-1]["tool_call_id"], "functions.python:0")
                return cell("submit(np.array([99]))")
            self.assertIn("ValueError", history[-1]["content"])
            return cell("submit(x + test_input)")

        result = asyncio.run(rlm.solve(sample, [{"input": [[7, 6]], "output": [[0]]}], [[1, 2]]))
        self.assertEqual(result, [[8, 8]])

    def test_runtime(self):
        async def sample(history, tools):
            if len(history) == 2:
                return cell("import importlib.util, os, shutil; "
                            "assert importlib.util.find_spec('pip') is None; "
                            "assert importlib.util.find_spec('ensurepip') is None; "
                            "assert shutil.which('pip') is None; "
                            "assert 'TINKER_API_KEY' not in os.environ; "
                            "assert os.listdir('/sys/class/net') == ['lo']; "
                            "np.rot90(test_input)")
            self.assertIn("array([[3]])", history[-1]["content"])
            return cell("submit(test_input)")

        self.assertEqual(asyncio.run(rlm.solve(sample, [], [[3]])), [[3]])

    def test_root_text_continues_until_submission(self):
        turns = 0

        async def sample(history, tools):
            nonlocal turns
            turns += 1
            if turns <= 10:
                return {"role": "assistant", "content": "[[1]]"}
            return cell("submit(test_input); raise AssertionError('unreachable')")

        self.assertEqual(asyncio.run(rlm.solve(sample, [], [[3]])), [[3]])
        self.assertEqual(turns, 11)
