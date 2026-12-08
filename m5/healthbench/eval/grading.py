"""The official HealthBench grader call (simple-evals, official.py) on our judge: prompt rendering, the request,
response validation, and per-item scores.
"""
from __future__ import annotations

import copy

import official as O

# The pinned AAI-open judge arm (aa_evals/judges/arms.py `qwen38-27b-medium-pin`; user decision ev2 12-04: Qwen3.8
# judges every LLM-judged ev2 bench at this arm). test_eval.py checks this copy against arms.py.
JUDGE_ARM = 'qwen38-27b-medium-pin'
JUDGE_EXTRA = {'temperature': 1.0, 'top_p': 0.95, 'top_k': 20, 'min_p': 0.0, 'reasoning_effort': 'medium',
               'chat_template_kwargs': {'enable_thinking': True, 'reasoning_effort': 'medium'}, 'max_tokens': 32768}
BAD_JSON_TRIES = 10

# Second judge (user decision ev2 12-04: DeepSeek V4.1 Flash on the ds pool's lowest tier, to measure agreement with
# Qwen3.8 and Qwen3.8's quality; Qwen3.8 stays the headline). The campaign's shared DS arm (ev2-imopb): thinking,
# effort max, T 1.0, top_p 0.95, drop_thinking false (single-turn here, so it does not matter), 32,768 max tokens.
DS_JUDGE_ARM = 'dsv41-flash-max-pin'
DS_JUDGE_EXTRA = {'temperature': 1.0, 'top_p': 0.95, 'reasoning_effort': 'max', 'max_tokens': 32768,
                  'chat_template_kwargs': {'thinking': True, 'reasoning_effort': 'max', 'drop_thinking': False}}
JUDGES = {'qwen': (JUDGE_ARM, JUDGE_EXTRA), 'ds': (DS_JUDGE_ARM, DS_JUDGE_EXTRA)}


def conversation_str(prompt_messages, response_text) -> str:
    """healthbench_eval.grade_sample: the prompt plus the response as the last assistant turn, `role: content` joined
    by blank lines."""
    convo = list(prompt_messages) + [dict(content=response_text, role='assistant')]
    return '\n\n'.join([f"{m['role']}: {m['content']}" for m in convo])


def grader_prompt(prompt_messages, response_text, rubric_item: str) -> str:
    """GRADER_TEMPLATE with <<conversation>> and <<rubric_item>> replaced in the official order."""
    return O.GRADER_TEMPLATE.replace('<<conversation>>', conversation_str(prompt_messages, response_text)).replace(
        '<<rubric_item>>', rubric_item)


def rubric_str(rubric: dict) -> str:
    """str(RubricItem): '[points] criterion'."""
    return str(O.RubricItem.from_dict(rubric))


def judge_body(prompt: str, judge: str = 'qwen') -> dict:
    """The grader request: the sampler's system message (OPENAI_SYSTEM_MESSAGE_API) + the prompt as the user turn, with
    the judge's pinned arm settings."""
    body = copy.deepcopy(JUDGES[judge][1])
    body['messages'] = [{'role': 'system', 'content': O.OPENAI_SYSTEM_MESSAGE_API}, {'role': 'user', 'content': prompt}]
    return body


def parse_grade(content: str):
    """The grading dict when it is valid (official: 'criteria_met' present and exactly True/False), else None."""
    d = O.parse_json_to_dict(content or '')
    if isinstance(d, dict) and 'criteria_met' in d and (d['criteria_met'] is True or d['criteria_met'] is False):
        return d
    return None


def item_score(rubrics: list[dict], grades: list[dict]):
    """calculate_score over RubricItems (None when the rubric has no positive points)."""
    return O.calculate_score([O.RubricItem.from_dict(r) for r in rubrics], grades)
