"""The Harbor harveyai/lab grader (tests/test.sh: `rewardkit /tests` with harbor-rewardkit[documents]==0.1.4 on
tests/judge.toml), ported to our judges (ev2 decision D2, 12-04: Qwen3.8-27B medium-pin headline, DeepSeek V4.1 Flash
second judge).

What is official, and taken from the rewardkit 0.1.4 package itself (installed in the grader venv; never re-typed):
  - mode "individual": one judge call per criterion, with that criterion's own `files`;
  - the system message `build_prompt([criterion])` (template prompts/llm.md + the criterion line + the JSON example);
  - the user message: each file through `_read_file_blocks(path, label)`: markitdown for .docx/.xlsx/.pptx/.pdf/...
    (markitdown 0.1.5 = the version in the lab-sandbox image), plain text otherwise, `[skipped: file too large]` over
    1 MB, `[not found]` for a missing path, each under a `--- <path> ---` header with the sandbox path as label;
  - `response_format` = strict JSON schema `_build_response_schema([criterion])`; `parse_judge_response`, up to
    `_MAX_JUDGE_RETRIES` (3) calls when the reply does not parse;
  - Binary normalize ("yes" -> 1), all_pass aggregation (task reward 1 only if every criterion passed).
Ours:
  - the judge (an aa_evals.judges.arms arm, through tbshared.judge_pool / ds_judge_pool) instead of litellm ->
    anthropic/claude-sonnet-4-6 at reasoning_effort "medium";
  - DEVIATION (D2): a criterion none of whose files exist fails without a judge call (rewardkit asks the judge with
    `[not found]`; lab_core v1.4 fails it without a call, as here);
  - a judge reply that never parses after the retries counts as a failed criterion with `error` set (rewardkit would
    crash the verifier); transport failures raise JudgeInfraError (attempt not scored, re-graded later).
The agent's deliverables are untrusted: they are rendered from node-local scratch, never executed.
"""
from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Awaitable, Callable

SANDBOX_ROOT = PurePosixPath('/workspace')


class JudgeInfraError(RuntimeError):
    """The judge could not be reached (after the pool's retries): the attempt is not scored."""


def rk():
    """rewardkit's own modules (imported lazily: litellm is heavy)."""
    from rewardkit import judges, models
    return judges, models


def criteria_from_toml(judge_toml: dict) -> list:
    """rewardkit Criterion objects, built as rewardkit.runner._build_criteria_from_toml does for LAB's judge.toml
    (binary criteria with name, description, files)."""
    _, models = rk()
    out = []
    for c in judge_toml['criterion']:
        if c.get('type', 'binary') != 'binary':
            raise ValueError(f'non-binary criterion {c.get("name")}')
        out.append(models.Criterion(description=c['description'], output_format=models.Binary(), name=c.get('name'),
                                    files=tuple(c.get('files', []))))
    return out


def local_path(sandbox_path: str, root: Path) -> Path:
    """/workspace/output/x.docx -> <root>/output/x.docx (root = where /workspace/output was unpacked)."""
    p = PurePosixPath(sandbox_path)
    rel = p.relative_to(SANDBOX_ROOT)
    if '..' in rel.parts:
        raise ValueError(f'unsafe path {sandbox_path}')
    return root.joinpath(*rel.parts)


class Renderer:
    """rewardkit's user-content blocks for sandbox paths, read from an unpacked copy; each file rendered once."""

    def __init__(self, root: Path):
        self.root = root
        self.cache: dict[str, list[dict]] = {}
        self.errors: dict[str, str] = {}

    def exists(self, sandbox_path: str) -> bool:
        return local_path(sandbox_path, self.root).exists()

    def blocks(self, sandbox_path: str) -> list[dict]:
        if sandbox_path in self.cache:
            return self.cache[sandbox_path]
        judges, _ = rk()
        p = local_path(sandbox_path, self.root)
        if not p.exists():
            out = [{'type': 'text', 'text': f'--- {sandbox_path} ---\n[not found]'}]
        elif p.is_file():
            try:
                out = judges._read_file_blocks(p, sandbox_path)
            except Exception as e:   # a malformed agent file: rewardkit would crash; the judge sees it unreadable
                self.errors[sandbox_path] = f'{type(e).__name__}: {e}'[:500]
                out = [{'type': 'text', 'text': f'--- {sandbox_path} ---\n[unreadable]'}]
        else:   # a directory: rewardkit lists its files (labels = the sandbox path of each child)
            out = []
            for child in sorted(p.iterdir()):
                if child.is_dir() and (child.name in judges._SKIP_DIRS or child.name.startswith('.')):
                    continue
                if child.is_file():
                    out.extend(judges._read_file_blocks(child, str(PurePosixPath(sandbox_path) / child.name)))
        self.cache[sandbox_path] = out
        return out

    def user_blocks(self, files) -> list[dict]:
        blocks = []
        for f in files:
            blocks.extend(self.blocks(f))
        return blocks


def request_body(criterion, renderer: Renderer, arm_body: dict) -> dict:
    """The chat request rewardkit's _arun_llm_call sends for one criterion, with the arm's model settings."""
    judges, _ = rk()
    prompt = judges.build_prompt([criterion])
    messages = [{'role': 'system', 'content': prompt}]
    user = renderer.user_blocks(criterion.files)
    if user:
        messages.append({'role': 'user', 'content': user})
    return {**arm_body, 'messages': messages,
            'response_format': {'type': 'json_schema', 'json_schema': {
                'name': 'judge_response', 'schema': judges._build_response_schema([criterion]), 'strict': True}}}


@dataclass
class CriterionResult:
    name: str
    value: float
    raw: object = None
    reasoning: str = ''
    missing: bool = False           # every file missing: failed without a call (D2 deviation)
    error: str | None = None        # the reply never parsed after the retries
    calls: int = 0
    usage: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = {'name': self.name, 'value': self.value, 'raw': self.raw, 'reasoning': self.reasoning,
             'missing': self.missing, 'calls': self.calls, 'usage': self.usage}
        if self.error:
            d['error'] = self.error
        return d


Chat = Callable[[dict, str | None], Awaitable[dict]]


async def judge_criterion(criterion, renderer: Renderer, chat: Chat, arm_body: dict, key: str | None) -> CriterionResult:
    judges, _ = rk()
    if not any(renderer.exists(f) for f in criterion.files):
        return CriterionResult(name=criterion.name, value=0.0, missing=True)
    body = request_body(criterion, renderer, arm_body)
    usage: dict = {}
    last_err = None
    for attempt in range(judges._MAX_JUDGE_RETRIES):
        resp = await chat(body, key)
        for k, v in (resp.get('usage') or {}).items():
            if isinstance(v, (int, float)):
                usage[k] = usage.get(k, 0) + v
        details = (resp.get('usage') or {}).get('prompt_tokens_details') or {}
        if details.get('cached_tokens') is not None:
            usage['cached_tokens'] = usage.get('cached_tokens', 0) + details['cached_tokens']
        content = ((resp.get('choices') or [{}])[0].get('message') or {}).get('content') or ''
        try:
            score = judges.parse_judge_response(content, [criterion], None)[0]
            return CriterionResult(name=criterion.name, value=score.value, raw=score.raw, reasoning=score.reasoning,
                                   calls=attempt + 1, usage=usage)
        except (ValueError, json.JSONDecodeError) as e:
            last_err = f'{type(e).__name__}: {e}'[:300]
    return CriterionResult(name=criterion.name, value=0.0, error=last_err, calls=judges._MAX_JUDGE_RETRIES, usage=usage)


async def judge_attempt(criteria: list, renderer: Renderer, chat: Chat, arm_body: dict, key: str | None,
                        semaphore: asyncio.Semaphore | None = None) -> dict:
    """All criteria of one attempt (individual mode, concurrently) -> the attempt's scores."""
    async def one(c):
        if semaphore is None:
            return await judge_criterion(c, renderer, chat, arm_body, key)
        async with semaphore:
            return await judge_criterion(c, renderer, chat, arm_body, key)
    results = await asyncio.gather(*(one(c) for c in criteria))
    return summarize(results, renderer)


def summarize(results: list[CriterionResult], renderer: Renderer | None = None) -> dict:
    n = len(results)
    passed = sum(r.value > 0 for r in results)
    usage: dict = {}
    for r in results:
        for k, v in r.usage.items():
            usage[k] = usage.get(k, 0) + v
    return {'all_pass': bool(n) and passed == n, 'reward': 1.0 if n and passed == n else 0.0,
            'n_criteria': n, 'n_passed': passed, 'criterion_pass_rate': passed / n if n else 0.0,
            'n_missing': sum(r.missing for r in results), 'n_parse_errors': sum(bool(r.error) for r in results),
            'judge_calls': sum(r.calls for r in results), 'judge_usage': usage,
            'render_errors': dict(renderer.errors) if renderer else {},
            'criteria': [r.to_dict() for r in results]}
