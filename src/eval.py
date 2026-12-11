"""Score one Inkling-2-Mini submission per ARC-AGI-2 task."""

import argparse
import asyncio
import csv
import json
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import tinker

import environment
from dataset import load_splits
from rollout import rollout, sampling_setup


async def score_task(path, predict):
    task = json.loads(path.read_text())
    predictions = await predict(path.stem, task["train"], [case["input"] for case in task["test"]])
    correct = 0 if predictions is None else sum(
        prediction == case["output"]
        for prediction, case in zip(predictions, task["test"], strict=True)
    )
    total = len(task["test"])
    return path.stem, correct, total, int(total > 0 and correct == total)


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="use an existing task directory")
    parser.add_argument("--limit", type=int, help="evaluate the first N tasks by filename")
    parser.add_argument("--output", type=Path, help="write per-task scores to a new CSV file")
    parser.add_argument("--max-total-tokens", type=int, default=environment.MAX_TOTAL_TOKENS,
                        help="prompt plus sampled tokens per task, shared with child calls")
    parser.add_argument("--checkpoint", help="Tinker sampler path from training")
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

    with environment.run_container() as container:
        await evaluate(container, paths, args.checkpoint, args.output, args.max_total_tokens)


async def evaluate(container, paths, checkpoint, output, max_total_tokens=environment.MAX_TOTAL_TOKENS):
    renderer, params = sampling_setup()
    with ExitStack() as stack:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_dir = Path(__file__).resolve().parents[1] / "logs" / f"{stamp}-{uuid4().hex[:8]}"
        run_dir.mkdir(parents=True)
        log = stack.enter_context((run_dir / "trace.jsonl").open("x", encoding="utf-8"))

        def record(event, **fields):
            log.write(json.dumps({"event": event, **fields}, ensure_ascii=False) + "\n")
            log.flush()

        record("run", model=checkpoint or environment.MODEL, tasks=[p.stem for p in paths],
               max_total_tokens=max_total_tokens)
        print(f"Traces: {run_dir}", flush=True)
        writer = None
        if output:
            output.parent.mkdir(parents=True, exist_ok=True)
            stream = stack.enter_context(output.open("x", newline=""))
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["task_id", "correct_grids", "total_grids", "solved"])
        service = tinker.ServiceClient()
        if checkpoint:
            client = await service.create_sampling_client(model_path=checkpoint)
        else:
            client = await service.create_sampling_client(base_model=environment.MODEL)

        semaphore = asyncio.Semaphore(environment.CONCURRENT_EPISODES)

        async def predict(task_id, examples, test_inputs):
            def trace(event, **fields):
                record(event, task_id=task_id, **fields)

            async with semaphore:
                trace("episode_start", examples=examples, test_inputs=test_inputs)
                try:
                    prediction = await rollout(container, client, renderer, params, examples, test_inputs,
                                               max_total_tokens, trace)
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
            print(f"{task_id}  {correct}/{total} test cases correct", flush=True)
    print(f"Task accuracy (pass@1): {solved}/{len(paths)} ({solved / len(paths):.2%})")


if __name__ == "__main__":
    asyncio.run(main())
