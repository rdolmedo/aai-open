"""PaperBench Code-Dev SimpleJudge on an OpenAI-compatible judge (our Qwen3.8-27B pool), ported from frontier-evals
paperbench/judge/simple.py @ b78dab1d (code_only=True path). Per Code Development leaf:

1. file ranking: system FILE_RANKING_PROMPT, paper, addendum (+ judge addendum), criterion, the whitelisted file tree;
   the first 10 lines of the answer name the files to read (200 kB per file, utf-8 then latin1);
2. grading: system build_judge_task_prompt(code_only=True), paper, addendum, the files (formatted <FILE:...>, cut in
   token space at the context budget, then to the last full line), preceding criteria (pinn: the last 5) + criterion,
   GRADING_PROMPT; the answer's content (not its reasoning) is the judgment;
3. parse: the parse system prompt + the judgment -> {valid_score, score 0/1, explanation} (official: gpt-4o structured
   output; here the same judge with thinking off and a JSON schema).

The root score is the weighted mean up the pruned tree. A leaf whose judgment cannot be parsed scores 0 with
valid_score false, as officially; transport failures are retried and, if they persist, raise JudgeInfraError so the
attempt is re-graded rather than scored.

Our deviations (README): the judge model and its tokenizer (context budget n_ctx = judge max_model_len minus the arm's
max_tokens, counted with the Qwen tokenizer instead of tiktoken), a sorted directory walk (os.walk order is
filesystem-dependent), and blacklisted-directory matching on paths relative to the submission root.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

from aa_evals.paperbench import official
from aa_evals.paperbench.rubric import CODE_DEV, Node, aggregate, code_only

BUFFER_TOKENS = 10_000
MAX_FILES = 10
SIZE_LIMIT_BYTES = 200_000
LARGE_RUBRICS = {'pinn': 5}            # create_judge.handle_rubrics_for_simple_judge: max_prior_nodes
BLACKLISTED_BASE_DIRS = {'venv', '.venv', '.env', 'wandb', '.egg-info', '.git', '.github', '__pycache__',
                         'node_modules'}
WHITELISTED_DOCS = {'.md', '.txt', '.rst'}
WHITELISTED_CODE = {'.py', '.R', '.Rmd', '.m', '.jl', '.c', '.h', '.cpp', '.hpp', '.cc', '.cxx', '.hxx', '.java', '.js',
                    '.ts', '.scala', '.go', '.rs', '.sh', '.config', '.cfg', '.json', '.yaml', '.yml', '.toml', '.ini'}
CODE_DEV_EXTENSIONS = WHITELISTED_DOCS | WHITELISTED_CODE
PARSE_SCHEMA = {'type': 'object', 'properties': {'valid_score': {'type': 'boolean'}, 'score': {'type': 'integer'},
                                                 'explanation': {'type': 'string'}},
                'required': ['valid_score', 'score', 'explanation'], 'additionalProperties': False}
PARSE_TRIES = 3


class JudgeInfraError(RuntimeError):
    """The judge endpoint kept failing: the attempt must be graded again, never scored."""


class ParseError(RuntimeError):
    pass


# Chat = async (body, key) -> OpenAI chat-completion JSON. Raises JudgeInfraError after its own retries.
Chat = Callable[[dict, str | None], Awaitable[dict]]


@dataclass
class Tok:
    """Token counting and token-space truncation with the judge's tokenizer (tokenizers.Tokenizer)."""
    tokenizer: Any

    @classmethod
    def from_file(cls, path: str | Path) -> 'Tok':
        from tokenizers import Tokenizer
        return cls(Tokenizer.from_file(str(path)))

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=False)


def safe_read_file(path: Path, max_bytes: int | None = SIZE_LIMIT_BYTES) -> str:
    try:
        with path.open(encoding='utf-8') as f:
            return f.read(max_bytes)
    except UnicodeDecodeError:
        with path.open(encoding='latin1') as f:
            return f.read(max_bytes)


def format_file(file_path: Path, content: str) -> str:
    return f"""<FILE:{file_path}>
{content if content.strip() else "(FILE IS EMPTY)"}
</FILE:{file_path}>"""


def whitelisted_files(submission: Path, max_file_depth: int | None = None) -> list[Path]:
    """_get_whitelisted_files("Code Development"): docs and code files, skipping blacklisted directories; with a depth
    limit, directories at that depth are not entered (their files are still listed)."""
    out = []
    for root, dirs, files in os.walk(submission):
        dirs.sort()
        rel = Path(root).relative_to(submission)
        if max_file_depth is not None and len(rel.parts) >= max_file_depth:
            dirs[:] = []
        if any(b in part for b in BLACKLISTED_BASE_DIRS for part in rel.parts):
            continue
        for f in sorted(files):
            p = Path(root) / f
            if p.suffix in CODE_DEV_EXTENSIONS:
                out.append(p)
    return out


def tree_structure(files: list[Path]) -> str:
    """_create_tree_structure."""
    tree: dict = {}
    for f in files:
        cur = tree
        for part in f.parts:
            cur = cur.setdefault(part, {})

    def build(node: dict, prefix: str = '') -> str:
        lines = []
        items = list(node.items())
        for i, (name, sub) in enumerate(items):
            last = i == len(items) - 1
            lines.append(f"{prefix}{'└── ' if last else '├── '}{name}")
            if sub:
                lines.append(build(sub, prefix + ('    ' if last else '│   ')))
        return '\n'.join(lines)

    return build(tree)


def message_content(resp: dict) -> str | None:
    try:
        return resp['choices'][0]['message'].get('content')
    except (KeyError, IndexError, TypeError):
        return None


def usage(resp: dict) -> dict:
    u = resp.get('usage') or {}
    d = u.get('prompt_tokens_details') or {}
    return {'prompt': u.get('prompt_tokens'), 'completion': u.get('completion_tokens'),
            'cached': d.get('cached_tokens'), 'finish': (resp.get('choices') or [{}])[0].get('finish_reason')}


@dataclass
class CodeDevJudge:
    paper_dir: Path                 # official data/papers/<id>
    submission: Path                # the extracted /home/submission
    chat: Chat
    tok: Tok
    n_ctx: int                      # input token budget of the judge (max_model_len - the arm's max_tokens)
    body: dict                      # the arm's request body (model, sampling, thinking, max_tokens)
    parse_body: dict                # the same server, thinking off, a short max_tokens
    key: str = ''                   # affinity key prefix (paper/attempt): one paper's prefix stays on one engine
    leaf_semaphore: asyncio.Semaphore | None = None
    paper_id: str = ''
    records: list = field(default_factory=list)
    parse_chat: Chat | None = None  # the structured parse on another server (a fixed parser across judges); default chat
    only_leaves: frozenset | None = None   # a frozen leaf sample (sample.py): grade these leaves only, no paper score
    done: dict = field(default_factory=dict)   # leaf id -> record graded by an earlier run of this attempt (resume)
    on_leaf: Callable | None = None   # called with each newly graded leaf record (grade.py's per-leaf resume file)

    def __post_init__(self):
        self.paper_id = self.paper_id or self.paper_dir.name
        self.rubric = code_only(Node.load(self.paper_dir / 'rubric.json'))
        self.max_prior_nodes = LARGE_RUBRICS.get(self.paper_id)
        self.paper_md = (self.paper_dir / 'paper.md').read_text()
        add = (self.paper_dir / 'addendum.md')
        jadd = (self.paper_dir / 'judge.addendum.md')
        joined = f"{add.read_text() if add.exists() else ''}\n{jadd.read_text() if jadd.exists() else ''}".strip()
        self.joined_addendum = joined or official.NO_ADDENDUM
        c = official.constants()
        self.system_grade = c.build_judge_task_prompt(True)
        self.system_rank = c.FILE_RANKING_PROMPT
        self.criterion_prompt = c.CRITERION_PROMPT
        self.grading_prompt = c.GRADING_PROMPT(continuous=False)
        self.questions = official.task_category_questions()
        # _truncate_input: no reproduce.log in Code-Dev, so the paper is cut only if it alone exceeds the window.
        ptoks = self.tok.encode(self.paper_md)
        if len(ptoks) > self.n_ctx:
            self.paper_md = self.tok.decode(ptoks[: self.n_ctx - 5000])
            ptoks = self.tok.encode(self.paper_md)
        self.paper_tokens = len(ptoks)
        self.avail = self.n_ctx - (self.paper_tokens + BUFFER_TOKENS)
        self.tree = self._prepare_tree()

    def _prepare_tree(self) -> str:
        for depth in (None, 4):
            files = whitelisted_files(self.submission, depth)
            t = tree_structure([p.relative_to(self.submission) for p in files])
            if len(self.tok.encode(t)) < self.avail:
                return t
        return self.tok.decode(self.tok.encode(t)[: self.avail])

    async def _complete(self, messages: list[dict], body: dict, kind: str, leaf: str) -> dict:
        req = {**body, 'messages': messages}
        t0 = time.time()
        if kind == 'parse' and self.parse_chat is not None:
            resp = await self.parse_chat(req, None)
        else:
            resp = await self.chat(req, f'{self.key}' if self.key else None)
        resp['_wall'] = time.time() - t0
        return resp

    async def _relevant_files(self, leaf: Node, rec: dict) -> str:
        messages = [
            {'role': 'system', 'content': self.system_rank},
            {'role': 'user', 'content': official.RANK_PAPER.format(paper=self.paper_md)},
            {'role': 'user', 'content': official.ADDENDUM.format(addendum=self.joined_addendum)},
            {'role': 'user', 'content': official.RANK_CRITERION.format(criterion=leaf.requirements)},
            {'role': 'user', 'content': official.RANK_FILES.format(tree=self.tree, max_files_str=f'{MAX_FILES} ')},
        ]
        resp = await self._complete(messages, self.body, 'rank', leaf.id)
        rec['rank_usage'] = usage(resp)
        selected = message_content(resp)
        if selected is None:
            raise ParseError('No response received from completer for file selection')
        rec['rank_output'] = selected
        max_tokens = self.avail - 2000
        lines = selected.split('\n')
        contents = []
        for rel in lines[:MAX_FILES]:
            try:
                contents.append(safe_read_file(self.submission / rel.strip().strip('/')))
            except Exception as e:   # FileNotFound, IsADirectory, ... (official: logged and skipped)
                contents.append(e)
        out: list[int] = []
        total = n = 0
        used = []
        rec['files_budget'] = max_tokens
        rec['files_truncated'] = False
        for rel, content in zip(lines, contents):
            full = self.submission / rel.strip()
            if isinstance(content, BaseException):
                continue
            try:
                text = format_file(full.relative_to(self.submission), content)
            except ValueError:
                continue
            toks = self.tok.encode(text + '\n\n')
            if total + len(toks) > max_tokens:
                out += toks[: max_tokens - total]
                used.append(rel.strip())
                n += 1
                rec['files_truncated'] = True
                break
            out += toks
            used.append(rel.strip())
            n += 1
            total += len(toks)
            if n >= MAX_FILES:
                break
        rec['files'] = used
        rec['files_tokens'] = len(out)
        return self.tok.decode(out).rsplit('\n', 1)[0]

    async def _parse(self, judgment: str, rec: dict) -> tuple[bool, int, str]:
        messages = [{'role': 'system', 'content': official.PARSE_SYSTEM.format(
                        score_instruction=official.SCORE_INSTRUCTION_BINARY)},
                    {'role': 'user', 'content': judgment}]
        body = {**self.parse_body, 'response_format': {'type': 'json_schema', 'json_schema': {
            'name': 'ParsedJudgeResponseInt', 'schema': PARSE_SCHEMA, 'strict': True}}}
        last = None
        for _ in range(PARSE_TRIES):
            resp = await self._complete(messages, body, 'parse', '')
            rec.setdefault('parse_usage', []).append(usage(resp))
            content = message_content(resp) or ''
            m = re.search(r'\{.*\}', content, re.S)
            try:
                d = json.loads(m.group(0) if m else content)
                score = d['score']
                if isinstance(score, bool) or not isinstance(score, (int, float)) or float(score) not in (0.0, 1.0):
                    raise ParseError(f'Score is not 0 or 1: {score}')
                return bool(d['valid_score']), int(score), str(d.get('explanation', ''))
            except (ValueError, KeyError, TypeError, ParseError) as e:
                last = e
        raise ParseError(f'Response could not be parsed: {last}')

    async def grade_leaf(self, leaf: Node) -> dict:
        if leaf.id in self.done:   # graded before a grader restart: same attempt, same leaf, kept as it was
            rec = self.done[leaf.id]
            self.records.append(rec)
            return rec
        rec = {'leaf': leaf.id, 'requirements': leaf.requirements}
        sem = self.leaf_semaphore or asyncio.Semaphore(100)
        async with sem:
            try:
                files = await self._relevant_files(leaf, rec)
                prior = ''.join(f' -> {n.requirements}\n' for n in leaf.get_prior_nodes(self.rubric, self.max_prior_nodes))
                messages = [
                    {'role': 'system', 'content': self.system_grade},
                    {'role': 'user', 'content': official.GRADE_PAPER.format(paper=self.paper_md)},
                    {'role': 'user', 'content': official.ADDENDUM.format(addendum=self.joined_addendum)},
                    {'role': 'user', 'content': official.GRADE_FILES.format(files=files)},
                    {'role': 'user', 'content': self.criterion_prompt.format(
                        preceding_criteria=prior, criterion=leaf.requirements, task_category=leaf.task_category,
                        task_category_question=self.questions.get(leaf.task_category,
                                                                  'Does the submission satisfy this criterion?'))},
                    {'role': 'user', 'content': self.grading_prompt},
                ]
                resp = await self._complete(messages, self.body, 'grade', leaf.id)
                rec['grade_usage'] = usage(resp)
                judgment = message_content(resp)
                rec['judgment'] = judgment
                if judgment is None:
                    raise ParseError('No response received')
                valid, score, expl = await self._parse(judgment, rec)
                rec.update(score=score, valid_score=valid, explanation=expl)
            except ParseError as e:   # official: grade() catches it -> score 0, valid_score False
                rec.update(score=0, valid_score=False, explanation=str(e), error='parse')
        self.records.append(rec)
        if self.on_leaf:
            self.on_leaf(rec)
        return rec

    async def judge(self) -> dict:
        leaves = self.rubric.leaves()
        if not all(l.task_category == CODE_DEV for l in leaves):
            raise ValueError('code_only tree has a non Code Development leaf')
        if self.only_leaves is not None:
            missing = self.only_leaves - {l.id for l in leaves}
            if missing:
                raise ValueError(f'leaf sample names leaves not in the Code-Dev tree: {sorted(missing)[:3]}')
            recs = await asyncio.gather(*(self.grade_leaf(l) for l in leaves if l.id in self.only_leaves))
            invalid = sum(not r['valid_score'] for r in recs)
            return {'paper_id': self.paper_id, 'score': None, 'leaf_sample': True, 'num_leaf_nodes': len(leaves),
                    'num_graded_leaves': len(recs), 'num_invalid_leaf_nodes': invalid,
                    'judge_output_valid': invalid < len(recs), 'paper_tokens': self.paper_tokens, 'n_ctx': self.n_ctx,
                    'tree_chars': len(self.tree)}
        recs = await asyncio.gather(*(self.grade_leaf(l) for l in leaves))
        grades = {r['leaf']: r for r in recs}
        tree = aggregate(self.rubric, grades)
        invalid = sum(not r['valid_score'] for r in recs)
        return {'paper_id': self.paper_id, 'score': tree['score'], 'num_leaf_nodes': len(leaves),
                'num_invalid_leaf_nodes': invalid, 'judge_output_valid': invalid < len(leaves),
                'paper_tokens': self.paper_tokens, 'n_ctx': self.n_ctx, 'tree_chars': len(self.tree), 'graded_tree': tree}
