"""Score one Inkling-2-Mini prediction per ARC-AGI-2 test input."""

import argparse
import asyncio
import csv
import json
from contextlib import ExitStack
from pathlib import Path

import tinker
from tml_renderers import chat, renderers
from tml_renderers.tinker import token_spans_to_tinker_model_input

from dataset import load_splits

MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"


async def predict(client, renderer, params, examples, test_input, semaphore):
    puzzle = {"examples": examples, "input": test_input}
    prompt = (
        "Infer the transformation from the example input/output pairs. "
        "Apply it to the last input. Return only the output grid as a JSON "
        "array of arrays of integers.\n" + json.dumps(puzzle, separators=(",", ":"))
    )
    message = chat.Message(chat.Text(prompt), chat.Author(chat.AuthorKind.User))
    spans, parser = renderer.render_for_completion([message])
    async with semaphore:
        response = await client.sample(
            prompt=token_spans_to_tinker_model_input(spans),
            num_samples=1,
            sampling_params=params,
        )
    try:
        parts = parser.parse_tokens(response.sequences[0].tokens)
        answer = "".join(
            part.content.text for part in parts
            if isinstance(part.content, chat.Text)
            and part.channel_enum in (chat.MessageChannel.Final, chat.MessageChannel.Main)
        )
        return json.loads(answer)
    except ValueError:
        return None


async def score_task(path, client, renderer, params, semaphore):
    task = json.loads(path.read_text())
    predictions = await asyncio.gather(*(
        predict(client, renderer, params, task["train"], case["input"], semaphore)
        for case in task["test"]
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
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.data is None:
        paths = load_splits().test
    else:
        paths = sorted(args.data.glob("*.json"))
        if not paths:
            parser.error(f"no task JSON files in {args.data}")
    paths = paths[:args.limit]

    renderer = renderers.Inkling2(effort=0.7)
    params = tinker.SamplingParams(max_tokens=8192, temperature=1.0, seed=0, stop=renderer.stop())
    with ExitStack() as stack:
        writer = None
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            stream = stack.enter_context(args.output.open("x", newline=""))
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["task_id", "correct_grids", "total_grids", "solved"])
        client = await tinker.ServiceClient().create_sampling_client(base_model=MODEL)
        semaphore = asyncio.Semaphore(32)
        jobs = [score_task(path, client, renderer, params, semaphore) for path in paths]
        solved = 0
        for job in asyncio.as_completed(jobs):
            task_id, correct, total, success = await job
            if writer:
                writer.writerow([task_id, correct, total, success])
                stream.flush()
            solved += success
            print(f"{task_id}  {correct}/{total} grids", flush=True)
    print(f"Task accuracy (pass@1): {solved}/{len(paths)} ({solved / len(paths):.2%})")


if __name__ == "__main__":
    asyncio.run(main())
