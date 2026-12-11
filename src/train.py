"""On-policy LoRA training following tinker-cookbook/recipes/rl_loop.py."""

import argparse
import asyncio
import csv
import json
import random
from pathlib import Path
from statistics import mean
from uuid import uuid4

import tinker

import environment
from dataset import load_splits
from eval import evaluate
from rollout import rollout, sampling_setup

# Distinct training tasks per optimizer batch.
BATCH_SIZE = 128
# Independent episodes per task for the group-relative reward baseline.
GROUP_SIZE = 16
# Rank of the trainable LoRA adapters.
LORA_RANK = 16
# Adam step size for the importance-sampling objective.
LEARNING_RATE = 4e-5
# Adam moment decay rates and numerical stabilizer from the cookbook recipe.
ADAM_BETA1 = 0.9
ADAM_BETA2 = 0.95
ADAM_EPS = 1e-8
# Seed for adapter initialization, task order, and rollout seeds.
SEED = 0
# One shuffled pass over the training tasks.
EPOCHS = 1


def group_data(episodes):
    baseline = mean(reward for reward, _ in episodes)
    data = []
    for reward, turns in episodes:
        advantage = reward - baseline
        if advantage == 0:
            continue
        for prompt, sequence in turns:
            tokens = sequence.tokens
            if not tokens:
                continue
            if sequence.logprobs is None or len(sequence.logprobs) != len(tokens):
                raise ValueError("Training requires a sampling log probability for every generated token")
            # Shift targets by one. Only the tokens actually sampled in this turn receive credit.
            prefix = prompt.length - 1
            data.append(tinker.Datum(
                model_input=prompt.append(tinker.types.EncodedTextChunk(tokens=tokens[:-1])),
                loss_fn_inputs={
                    "target_tokens": [0] * prefix + tokens,
                    "logprobs": [0.0] * prefix + sequence.logprobs,
                    "advantages": [0.0] * prefix + [advantage] * len(tokens),
                },
            ))
    return data


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-steps", type=int, help="limit the number of rollout batches")
    args = parser.parse_args()
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("--max-steps must be positive")

    training_tasks = []
    splits = load_splits()
    for path in splits.train:
        task = json.loads(path.read_text())
        training_tasks.append(task)

    renderer, params = sampling_setup()
    trainer = await tinker.ServiceClient().create_lora_training_client(
        base_model=environment.MODEL, rank=LORA_RANK, seed=SEED,
    )
    adam = tinker.AdamParams(learning_rate=LEARNING_RATE, beta1=ADAM_BETA1,
                             beta2=ADAM_BETA2, eps=ADAM_EPS)
    rng = random.Random(SEED)
    semaphore = asyncio.Semaphore(environment.CONCURRENT_EPISODES)
    step = 0
    run_dir = Path(__file__).resolve().parents[1] / "results" / f"train-{uuid4().hex[:8]}"
    run_dir.mkdir(parents=True)
    print(f"Training results: {run_dir}", flush=True)
    with environment.run_container() as container, (run_dir / "batches.csv").open("x", newline="") as metrics:
        writer = csv.writer(metrics, lineterminator="\n")
        writer.writerow(["epoch", "batch", "mean_reward", "mixed_task_fraction", "updated"])
        for epoch in range(1, EPOCHS + 1):
            rng.shuffle(training_tasks)
            for start in range(0, len(training_tasks), BATCH_SIZE):
                if args.max_steps is not None and step >= args.max_steps:
                    break
                sampler = await trainer.save_weights_and_get_sampling_client()

                async def episode(task, seed):
                    turns = []
                    async with semaphore:
                        prediction = await rollout(
                            container, sampler, renderer, params.model_copy(update={"seed": seed}),
                            task["train"], [case["input"] for case in task["test"]],
                            environment.MAX_TOTAL_TOKENS,
                            lambda *args, **kwargs: None, turns,
                        )
                    expected = [case["output"] for case in task["test"]]
                    return float(bool(expected) and prediction == expected), turns

                groups = await asyncio.gather(*(
                    asyncio.gather(*(episode(task, rng.randrange(2**31))
                                     for _ in range(GROUP_SIZE)))
                    for task in training_tasks[start:start + BATCH_SIZE]
                ))
                data = [datum for group in groups for datum in group_data(group)]
                if data:
                    await trainer.forward_backward(data, loss_fn="importance_sampling")
                    await trainer.optim_step(adam)
                step += 1
                reward = mean(reward for group in groups for reward, _ in group)
                mixed = mean(len({r for r, _ in group}) > 1 for group in groups)
                writer.writerow([epoch, step, reward, mixed, int(bool(data))])
                metrics.flush()
                print(f"Batch {step}: mean reward {reward:.3f}, mixed tasks {mixed:.1%}, "
                      f"update={bool(data)}", flush=True)
            else:
                checkpoint = (await trainer.save_weights_for_sampler(f"epoch-{epoch}")).path
                print(f"Evaluating epoch {epoch}: {checkpoint}", flush=True)
                await evaluate(container, splits.test, checkpoint, run_dir / f"epoch-{epoch}.csv")
                continue
            break

    print("Training state:", (await trainer.save_state("final")).path, flush=True)
    print("Sampler checkpoint:", (await trainer.save_weights_for_sampler("final")).path, flush=True)


if __name__ == "__main__":
    asyncio.run(main())
