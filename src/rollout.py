"""Shared Inkling sampling and token accounting for one ARC episode."""

import tinker
from tml_renderers import chat, renderers
from tml_renderers.tinker import token_spans_to_tinker_model_input

import environment


def sampling_setup():
    renderer = renderers.Inkling2(effort=environment.REASONING_EFFORT)
    params = tinker.SamplingParams(
        max_tokens=environment.MAX_REPLY_TOKENS, temperature=environment.TEMPERATURE,
        seed=environment.SAMPLING_SEED, stop=renderer.stop(),
    )
    return renderer, params


class TokenBudgetExhausted(Exception):
    pass


async def sample(client, renderer, params, messages, tools, remaining, trace, turns):
    conversation = chat.MessageList.from_openai_chat_dicts(messages, tools=tools)
    spans, parser = renderer.render_for_completion(conversation)
    prompt = token_spans_to_tinker_model_input(spans)
    available = min(remaining, environment.CONTEXT_WINDOW_TOKENS) - prompt.length
    trace("prompt", messages=messages, tools=tools, prompt_tokens=prompt.length)
    if available <= 0:
        raise TokenBudgetExhausted
    params = params.model_copy(update={"max_tokens": min(params.max_tokens, available)})
    response = await client.sample(
        prompt=prompt, num_samples=1, sampling_params=params,
    )
    sequence = response.sequences[0]
    if turns is not None:
        turns.append((prompt, sequence))
    tokens = sequence.tokens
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


async def rollout(container, client, renderer, params, examples, test_inputs, budget, trace, turns=None):
    async def sample_turn(messages, tools):
        nonlocal budget
        reply, spent = await sample(client, renderer, params, messages, tools, budget, trace, turns)
        budget -= spent
        return reply

    try:
        return await environment.solve(container, sample_turn, examples, test_inputs, trace)
    except TokenBudgetExhausted:
        trace("budget_exhausted")
        return None
