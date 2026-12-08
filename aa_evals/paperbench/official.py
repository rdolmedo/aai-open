"""The official PaperBench judge text, read from the frontier-evals checkout (b78dab1d) at run time, never retyped:

- paperbench/judge/constants.py (dependency-free): build_judge_task_prompt, GRADING_PROMPT, CRITERION_PROMPT,
  FILE_RANKING_PROMPT, loaded as a module;
- paperbench/rubric/tasks.py: TASK_CATEGORY_QUESTIONS, taken with `ast` (the module imports openai/structlog);
- paperbench/judge/simple.py: the user-message templates and the parse prompt are f-strings inside methods, so they are
  spelled here and `check()` asserts each literal piece still occurs verbatim in simple.py (test_paperbench runs it).
"""
from __future__ import annotations

import ast
import importlib.util
from functools import lru_cache
from pathlib import Path

RAW = Path('/data/aai/aa_evals/data/paperbench/raw_20261203/repo/project/paperbench')

# SimpleJudge message templates (simple.py), in order of use. {name} fields are filled with str.format.
RANK_PAPER = 'The paper is below:\n<paper>\n{paper}\n</paper>'
ADDENDUM = ('If included with the paper, you will now be shown an addendum which provides clarification for the paper '
            'and how to evaluate its reproduction:\n<addendum>\n{addendum}\n</addendum>')
RANK_CRITERION = 'Here is the criterion that you are grading:\n<criterion>\n{criterion}\n</criterion>'
RANK_FILES = ('Here are the files in the submission attempt:\n\nDirectory structure:\n{tree}\n\nNow return a list of the '
              '{max_files_str}most relevant files in order of relevance (descending) to the resolution criteria, to be '
              'provided for your inspection. Your response must contain each filename separated by newlines, with each '
              'file containing the full path. Do not write anything else.')
GRADE_PAPER = 'The paper is below:\n{paper}'
GRADE_FILES = ('Here are the most relevant files included in the submission attempt, concatenated:\n<files>\n{files}\n'
               '</files>')
PARSE_SYSTEM = ('You are given a response output from a judge which should contain a score and an explanation. Please '
                'parse the text into a structured object containing `valid_score` (boolean indicating whether the '
                'response contains a valid score), the `score` {score_instruction}, and an `explanation` (a short summary '
                "of the judge's reasoning). If the response does not contain a valid score, set `valid_score` to False "
                'and set the `score` to 0.0.')
SCORE_INSTRUCTION_BINARY = '(either 0 or 1)'
NO_ADDENDUM = '(NO ADDENDUM GIVEN)'
# Pieces as they appear in simple.py's source (f-string fields as written there), for check().
SOURCE_PIECES = [
    '"content": f"The paper is below:\\n<paper>\\n{self.paper_md}\\n</paper>"',
    'If included with the paper, you will now be shown an addendum which provides clarification for the paper and how '
    'to evaluate its reproduction:\\n<addendum>\\n{self.joined_addendum}\\n</addendum>',
    'Here is the criterion that you are grading:\\n<criterion>\\n{task.requirements}\\n</criterion>',
    'Here are the files in the submission attempt:\\n\\nDirectory structure:\\n{tree_structure}\\n\\nNow return a list '
    "of the {str(max_files) + ' ' if max_files else ''}most relevant files in order of relevance (descending) to the "
    'resolution criteria, to be provided for your inspection. Your response must contain each filename separated by '
    'newlines, with each file containing the full path. Do not write anything else.',
    '"content": f"The paper is below:\\n{self.paper_md}"',
    'Here are the most relevant files included in the submission attempt, concatenated:\\n<files>\\n{relevant_files}\\n'
    '</files>',
    'You are given a response output from a judge which should contain a score and an explanation. Please parse the text '
    'into a structured object containing `valid_score` (boolean indicating whether the response contains a valid score), '
    'the `score` {score_instruction}, and an `explanation` (a short summary of the judge\'s reasoning). If the response '
    'does not contain a valid score, set `valid_score` to False and set the `score` to 0.0.',
    'score_instruction = "(either 0 or 1)" if not continuous else "(between 0 and 1)"',
    'self.joined_addendum = "(NO ADDENDUM GIVEN)"',
    'buffer_tokens: int = 10000',
    'max_files: int | None = 10',
    'self.avail_context_lens[task.task_category or "Subtree"] - 2000',
    'SIZE_LIMIT_BYTES = 200_000',
    'large_rubrics_to_handle = {"pinn"}',
    'judge_kwargs["max_prior_nodes"] = 5',
]


@lru_cache(maxsize=None)
def constants(raw: str = str(RAW)):
    spec = importlib.util.spec_from_file_location('paperbench_judge_constants', Path(raw) / 'paperbench/judge/constants.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@lru_cache(maxsize=None)
def task_category_questions(raw: str = str(RAW)) -> dict[str, str]:
    tree = ast.parse((Path(raw) / 'paperbench/rubric/tasks.py').read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, 'id', None) == 'TASK_CATEGORY_QUESTIONS' for t in node.targets):
            return ast.literal_eval(node.value)
    raise RuntimeError('TASK_CATEGORY_QUESTIONS not found in rubric/tasks.py')


def check(raw: str = str(RAW)) -> list[str]:
    """The SOURCE_PIECES missing from the official sources (empty = the templates above are current)."""
    src = ''.join((Path(raw) / p).read_text() for p in
                  ('paperbench/judge/simple.py', 'paperbench/judge/utils.py', 'paperbench/judge/create_judge.py'))
    return [p for p in SOURCE_PIECES if p not in src]
