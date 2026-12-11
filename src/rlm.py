"""ARC subset of Prime Intellect's nano-rlm: persistent Python and one level of delegation."""

import asyncio
import json
import ssl
import subprocess
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

PYTHON = {"type": "function", "function": {
    "name": "python", "description": "Run a cell in your persistent Python workspace.",
    "parameters": {"type": "object", "properties": {"code": {"type": "string"}},
                   "required": ["code"]},
}}
WORKSPACE = (
    "Use the python tool to explore an ARC puzzle. np is NumPy. train is a list of "
    "dicts with 'input' and 'output' arrays. test_input is the new input array. "
    "Variables persist between IPython cells. The last expression displays its value. "
)
ROOT = (
    "Infer the transformation, then call submit(grid) in Python with your predicted "
    "integer grid. You may call rlm(question) in Python "
    "to consult a child with a fresh workspace containing the same initial arrays. "
    "It returns a string; print it to read it."
)
LEAF = "Investigate the parent's question. Return your findings as text."


def build_kernel():
    command = ["docker", "build", "--quiet", "-t", "arc-rlm-kernel"]
    ca = ssl.get_default_verify_paths().cafile
    if ca:
        command.extend(["--secret", f"id=ca,src={ca}"])
    subprocess.run([*command, str(Path(__file__).with_name("kernel"))], check=True)


async def write(process, value):
    process.stdin.write(json.dumps(value).encode() + b"\n")
    await process.stdin.drain()


async def read_event(process):
    size = int.from_bytes(await process.stdout.readexactly(4), "big")
    return json.loads(await process.stdout.readexactly(size))


@asynccontextmanager
async def kernel(name, examples, test_input, root):
    if root:
        command = [
            "docker", "run", "--rm", "-i", "--name", name, "--network=none",
            "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
            "--pids-limit=256", "--memory=512m", "--cpus=1", "arc-rlm-kernel",
        ]
    else:
        command = ["docker", "exec", "-i", name, "python", "-Iu", "/worker.py"]
    process = await asyncio.create_subprocess_exec(
        *command, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
    )
    try:
        await write(process, {"examples": examples, "test_input": test_input, "root": root})
        async with asyncio.timeout(120):
            if await read_event(process) != {"ready": True}:
                raise RuntimeError("Kernel failed to initialize")
        yield process
    finally:
        process.stdin.close()
        try:
            await asyncio.wait_for(process.wait(), timeout=2)
        except TimeoutError:
            cleanup = await asyncio.create_subprocess_exec(
                "docker", "rm", "-f", name, stdout=asyncio.subprocess.DEVNULL,
            )
            await cleanup.wait()
            await process.wait()


async def execute(process, function, ask_child):
    try:
        if function["name"] != "python":
            raise ValueError("Use the python tool")
        code = json.loads(function["arguments"])["code"]
        if not isinstance(code, str):
            raise ValueError("code must be a string")
    except (KeyError, TypeError, ValueError) as exc:
        return {"output": f"Invalid tool call: {exc}"}

    await write(process, code)
    while True:
        async with asyncio.timeout(15):
            event = await read_event(process)
        if "rlm" not in event:
            return event
        await write(process, await ask_child(event["rlm"]))


async def solve(sample, examples, test_input, trace=lambda *args, **kwargs: None):
    name = f"arc-kernel-{uuid.uuid4().hex}"
    return await run_agent(name, sample, examples, test_input, question=None, trace=trace)


async def run_agent(name, sample, examples, test_input, question, trace):
    root = question is None
    history = [{"role": "system", "content": WORKSPACE + (ROOT if root else LEAF)},
               {"role": "user", "content": "Solve the puzzle." if root else question}]
    async def ask_child(prompt):
        if not root:
            return "Only the parent can delegate."
        trace("child_question", question=prompt)
        answer = await run_agent(name, sample, examples, test_input, question=prompt, trace=trace)
        trace("child_answer", answer=answer)
        return answer

    async with kernel(name, examples, test_input, root) as process:
        while True:
            message = await sample(history, [PYTHON])
            history.append(message)
            calls = message.get("tool_calls") or []
            if not calls:
                if not root:
                    return message.get("content") or ""
                history.append({"role": "user", "content": "Call submit(grid) inside python."})
                continue
            for call in calls:
                try:
                    event = await execute(process, call["function"], ask_child)
                except (TimeoutError, EOFError, BrokenPipeError) as exc:
                    trace("kernel_error", root=root, error=repr(exc))
                    return None if root else "Child kernel stopped before finishing its cell."
                trace("tool_result", root=root, call_id=call["id"], result=event)
                if root and "submit" in event:
                    return event["submit"]
                output = event["output"] or "(no output)"
                history.append({"role": "tool", "tool_call_id": call["id"], "content": output})
