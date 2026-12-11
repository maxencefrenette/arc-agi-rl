"""ARC environment with persistent Python and one level of nano-rlm-style delegation."""

import asyncio
import json
import ssl
import subprocess
import uuid
from contextlib import AsyncExitStack, asynccontextmanager, contextmanager
from pathlib import Path

# Maximum number of active whole-task episodes per run.
CONCURRENT_EPISODES = 256
# Free-tier Tinker model used for ARC predictions.
MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
# Total prompt and generated tokens per task across root and child calls.
MAX_TOTAL_TOKENS = 65_536
# Maximum combined prompt and reply length in a single model call.
CONTEXT_WINDOW_TOKENS = 65_536
# Maximum generated tokens in a single reply.
MAX_REPLY_TOKENS = 8_192
# Reasoning effort passed to the Inkling chat renderer.
REASONING_EFFORT = 0.7
# Temperature used when sampling model replies.
TEMPERATURE = 1.0
# Random seed passed to Tinker for each sample.
SAMPLING_SEED = 0
# Maximum characters per child question or per cell's captured output.
TEXT_LIMIT = 8_192

PYTHON = {"type": "function", "function": {
    "name": "python", "description": "Run a cell in your persistent Python workspace.",
    "parameters": {"type": "object", "properties": {"code": {"type": "string"}},
                   "required": ["code"]},
}}
WORKSPACE = (
    "Use the python tool to explore an ARC puzzle. np is NumPy. train is a list of "
    "dicts with 'input' and 'output' arrays. test_inputs is the ordered list of all test input arrays. "
    "Variables persist between IPython cells. The last expression displays its value. "
)
ROOT = (
    "Infer the transformation, then call submit(outputs) in Python with a list containing one predicted "
    "integer grid per test input, in order. You may call rlm(question) in Python "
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


@contextmanager
def run_container():
    build_kernel()
    name = f"arc-kernel-{uuid.uuid4().hex}"
    try:
        subprocess.run([
            "docker", "run", "--detach", "--init", "--name", name, "--network=none",
            "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
            "--entrypoint", "sleep", "arc-rlm-kernel", "infinity",
        ], check=True, stdout=subprocess.DEVNULL)
        yield name
    finally:
        subprocess.run(["docker", "rm", "-f", name], check=False, stdout=subprocess.DEVNULL)


@asynccontextmanager
async def kernel(name, examples, test_inputs, root):
    command = ["docker", "exec", "-i", name, "python", "-Iu", "/worker.py"]
    process = await asyncio.create_subprocess_exec(
        *command, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
    )
    worker_pid = None
    try:
        await write(process, {"examples": examples, "test_inputs": test_inputs, "root": root,
                              "text_limit": TEXT_LIMIT})
        async with asyncio.timeout(120):
            worker_pid = (await read_event(process))["ready_pid"]
        yield process
    finally:
        process.stdin.close()
        try:
            await asyncio.wait_for(process.wait(), timeout=2)
        except TimeoutError:
            if worker_pid is not None:
                cleanup = await asyncio.create_subprocess_exec(
                    "docker", "exec", name, "sh", "-c", 'kill -9 "$1"', "sh", str(worker_pid),
                    stdout=asyncio.subprocess.DEVNULL,
                )
                await cleanup.wait()
            if process.returncode is None:
                process.kill()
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


async def solve(name, sample, examples, test_inputs, trace=lambda *args, **kwargs: None):
    return await run_agent(name, sample, examples, test_inputs, question=None, trace=trace)


async def run_agent(name, sample, examples, test_inputs, question, trace):
    root = question is None
    history = [{"role": "system", "content": WORKSPACE + (ROOT if root else LEAF)},
               {"role": "user", "content": "Solve the puzzle." if root else question}]
    async def ask_child(prompt):
        if not root:
            return "Only the parent can delegate."
        trace("child_question", question=prompt)
        answer = await run_agent(name, sample, examples, test_inputs, question=prompt, trace=trace)
        trace("child_answer", answer=answer)
        return answer

    async with AsyncExitStack() as stack:
        process = None
        while True:
            message = await sample(history, [PYTHON])
            history.append(message)
            calls = message.get("tool_calls") or []
            if not calls:
                if not root:
                    return message.get("content") or ""
                history.append({"role": "user", "content": "Call submit(outputs) inside python."})
                continue
            if process is None:
                process = await stack.enter_async_context(kernel(name, examples, test_inputs, root))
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
