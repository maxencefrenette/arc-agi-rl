"""Score one Inkling-2-Mini prediction per ARC-AGI-2 test input."""

import argparse
import asyncio
import csv
import json
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import tinker
from tml_renderers import chat, renderers
from tml_renderers.tinker import token_spans_to_tinker_model_input

import rlm
from dataset import load_splits

class TokenBudgetExhausted(Exception):
    pass


async def sample(client, renderer, params, messages, tools, remaining, trace):
    conversation = chat.MessageList.from_openai_chat_dicts(messages, tools=tools)
    spans, parser = renderer.render_for_completion(conversation)
    prompt = token_spans_to_tinker_model_input(spans)
    available = min(remaining, rlm.CONTEXT_WINDOW_TOKENS) - prompt.length
    trace("prompt", messages=messages, tools=tools, prompt_tokens=prompt.length)
    if available <= 0:
        raise TokenBudgetExhausted
    params = params.model_copy(update={"max_tokens": min(params.max_tokens, available)})
    response = await client.sample(
        prompt=prompt, num_samples=1, sampling_params=params,
    )
    tokens = response.sequences[0].tokens
    spent = prompt.length + len(tokens)
    try:
        parts = parser.parse_tokens(tokens)
        replies = chat.MessageList(parts).to_openai_chat_dicts()
        if replies:
            reply = replies[-1]
            trace("completion", reply=reply, completion_tokens=len(tokens))
            reply.pop("reasoning_content", None)
            return reply, spent
    except ValueError:
        pass
    trace("unparsed_completion", tokens=tokens)
    return {"role": "assistant", "content": ""}, spent


async def direct(sample_turn, examples, test_input):
    puzzle = {"examples": examples, "input": test_input}
    prompt = (
        "Infer the transformation from the example input/output pairs. "
        "Apply it to the last input. Return only the output grid as a JSON "
        "array of arrays of integers.\n" + json.dumps(puzzle, separators=(",", ":"))
    )
    reply = await sample_turn([{"role": "user", "content": prompt}])
    try:
        return json.loads(reply.get("content") or "")
    except ValueError:
        return None


async def score_task(path, predict):
    task = json.loads(path.read_text())
    predictions = await asyncio.gather(*(
        predict(path.stem, i, task["train"], case["input"]) for i, case in enumerate(task["test"])
    ))
    # JSON serialization distinguishes integer colors from booleans and floats.
    correct = sum(
        json.dumps(prediction) == json.dumps(case["output"])
        for prediction, case in zip(predictions, task["test"], strict=True)
    )
    total = len(task["test"])
    return path.stem, correct, total, int(total > 0 and correct == total)


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="use an existing task directory")
    parser.add_argument("--limit", type=int, help="evaluate the first N tasks by filename")
    parser.add_argument("--output", type=Path, help="write per-task scores to a new CSV file")
    parser.add_argument("--harness", choices=["rlm", "direct"], default="rlm")
    parser.add_argument("--max-total-tokens", type=int, default=rlm.MAX_TOTAL_TOKENS,
                        help="prompt plus sampled tokens per test input, shared with child calls")
    args = parser.parse_args()
    if args.max_total_tokens < 1:
        parser.error("--max-total-tokens must be positive")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.data is None:
        paths = load_splits().test
    else:
        paths = sorted(args.data.glob("*.json"))
        if not paths:
            parser.error(f"no task JSON files in {args.data}")
    paths = paths[:args.limit]

    if args.harness == "rlm":
        rlm.build_kernel()
    renderer = renderers.Inkling2(effort=rlm.REASONING_EFFORT)
    params = tinker.SamplingParams(
        max_tokens=rlm.MAX_REPLY_TOKENS, temperature=rlm.TEMPERATURE,
        seed=rlm.SAMPLING_SEED, stop=renderer.stop(),
    )
    with ExitStack() as stack:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_dir = Path(__file__).resolve().parents[1] / "logs" / f"{stamp}-{args.harness}-{uuid4().hex[:8]}"
        run_dir.mkdir(parents=True)
        log = stack.enter_context((run_dir / "trace.jsonl").open("x", encoding="utf-8"))

        def record(event, **fields):
            log.write(json.dumps({"event": event, **fields}, ensure_ascii=False) + "\n")
            log.flush()

        record("run", harness=args.harness, model=rlm.MODEL, tasks=[p.stem for p in paths],
               max_total_tokens=args.max_total_tokens)
        print(f"Traces: {run_dir}", flush=True)
        writer = None
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            stream = stack.enter_context(args.output.open("x", newline=""))
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["task_id", "correct_grids", "total_grids", "solved"])
        client = await tinker.ServiceClient().create_sampling_client(base_model=rlm.MODEL)
        semaphore = asyncio.Semaphore(rlm.CONCURRENT_EPISODES)

        async def predict(task_id, input_index, examples, test_input):
            remaining = args.max_total_tokens

            def trace(event, **fields):
                record(event, task_id=task_id, input_index=input_index, **fields)

            async def sample_turn(messages, tools=None):
                nonlocal remaining
                reply, spent = await sample(client, renderer, params, messages, tools, remaining, trace)
                remaining -= spent
                return reply

            async with semaphore:
                trace("episode_start", examples=examples, test_input=test_input)
                try:
                    if args.harness == "rlm":
                        prediction = await rlm.solve(sample_turn, examples, test_input, trace)
                    else:
                        prediction = await direct(sample_turn, examples, test_input)
                except TokenBudgetExhausted:
                    trace("budget_exhausted")
                    prediction = None
                except Exception as exc:
                    trace("error", error=repr(exc))
                    raise
                trace("episode_end", prediction=prediction)
                return prediction

        jobs = [score_task(path, predict) for path in paths]
        solved = 0
        for job in asyncio.as_completed(jobs):
            task_id, correct, total, success = await job
            record("score", task_id=task_id, correct=correct, total=total, solved=success)
            if writer:
                writer.writerow([task_id, correct, total, success])
                stream.flush()
            solved += success
            print(f"{task_id}  {correct}/{total} grids", flush=True)
    print(f"Task accuracy (pass@1): {solved}/{len(paths)} ({solved / len(paths):.2%})")


if __name__ == "__main__":
    asyncio.run(main())
