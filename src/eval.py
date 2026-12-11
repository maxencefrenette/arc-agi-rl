"""Score one Inkling-2-Mini prediction per ARC-AGI-2 test input."""

import argparse
import json
from pathlib import Path

import tinker
from tml_renderers import chat, renderers
from tml_renderers.tinker import token_spans_to_tinker_model_input

from dataset import load_splits

MODEL = "thinkingmachines/Inkling-2-Mini"


def predict(client, renderer, params, examples, test_input):
    puzzle = {"examples": examples, "input": test_input}
    prompt = (
        "Infer the transformation from the example input/output pairs. "
        "Apply it to the last input. Return only the output grid as a JSON "
        "array of arrays of integers.\n" + json.dumps(puzzle, separators=(",", ":"))
    )
    message = chat.Message(chat.Text(prompt), chat.Author(chat.AuthorKind.User))
    spans, parser = renderer.render_for_completion([message])
    sample = client.sample(
        prompt=token_spans_to_tinker_model_input(spans),
        num_samples=1,
        sampling_params=params,
    ).result().sequences[0]
    try:
        parts = parser.parse_tokens(sample.tokens)
        answer = "".join(
            part.content.text for part in parts
            if isinstance(part.content, chat.Text)
            and part.channel_enum in (chat.MessageChannel.Final, chat.MessageChannel.Main)
        )
        return json.loads(answer)
    except ValueError:
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="use an existing task directory")
    parser.add_argument("--limit", type=int, help="evaluate the first N tasks by filename")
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
    client = tinker.ServiceClient().create_sampling_client(base_model=MODEL)
    solved = 0
    for path in paths:
        task = json.loads(path.read_text())
        correct = 0
        for case in task["test"]:
            prediction = predict(client, renderer, params, task["train"], case["input"])
            # JSON serialization distinguishes integer colors from booleans and floats.
            correct += json.dumps(prediction) == json.dumps(case["output"])
        total = len(task["test"])
        solved += total > 0 and correct == total
        print(f"{path.stem}  {correct}/{total} grids", flush=True)
    print(f"Task accuracy (pass@1): {solved}/{len(paths)} ({solved / len(paths):.2%})")


if __name__ == "__main__":
    main()
