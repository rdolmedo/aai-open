"""Frozen stratified leaf sample for the DeepSeek second judge (coordinator 12-04: a sample sized for the agreement CI,
not every leaf).

One set of Code-Dev leaves per (paper, attempt index), shared by both models, so the self-grading contrast (DS on
DeepSeek vs DS on Lightning, each against Qwen) compares the same rubric items. Within a set the leaves are stratified
by the rubric's finegrained_task_category: n is split over the categories in proportion to their sizes (largest
remainder, at least one per category while n allows), and each category's leaves are taken in sha256(seed, paper,
attempt, leaf id) order. A paper with at most n Code-Dev leaves is taken whole. Every leaf carries its inclusion
probability (taken / category size), so paper-level DS - Qwen differences are Horvitz-Thompson estimates over the
paired leaves (leaf weight in the tree / inclusion probability).

  python3 -m aa_evals.paperbench.sample --papers all.txt --attempts 3 --n 20 --seed 20261204 --out SAMPLE.json

The file is written once, before any DS call (it refuses to overwrite), and grade.py --leaf-sample reads it.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import time
from pathlib import Path

from .official import RAW
from .rubric import Node, code_only


def paper_id(task: str) -> str:
    return task.removeprefix('pbtest-').removeprefix('pbdev-')


def stratified(leaves: list[Node], n: int, key: str) -> dict[str, float]:
    """{leaf id: inclusion probability} for one (paper, attempt) set."""
    if len(leaves) <= n:
        return {l.id: 1.0 for l in leaves}
    by = collections.defaultdict(list)
    for l in leaves:
        by[l.finegrained_task_category or ''].append(l)
    cats = sorted(by, key=lambda c: (-len(by[c]), c))
    quota = {c: 0 for c in cats}
    if n >= len(cats):           # one per category first, the rest in proportion (largest remainder)
        for c in cats:
            quota[c] = 1
        rest = n - len(cats)
        spare = {c: len(by[c]) - 1 for c in cats}
    else:
        rest, spare = n, {c: len(by[c]) for c in cats}
    total = sum(spare.values())
    exact = {c: rest * spare[c] / total for c in cats}
    for c in cats:
        quota[c] += int(exact[c])
    left = n - sum(quota.values())
    for c in sorted(cats, key=lambda c: (-(exact[c] - int(exact[c])), c))[:left]:
        quota[c] += 1
    out = {}
    for c in cats:
        order = sorted(by[c], key=lambda l: hashlib.sha256(f'{key}:{l.id}'.encode()).hexdigest())
        for l in order[:quota[c]]:
            out[l.id] = quota[c] / len(by[c])
    return out


def build(tasks: list[str], attempts: int, n: int, seed: int, raw: Path = RAW) -> dict:
    sets = {}
    for t in tasks:
        pid = paper_id(t)
        leaves = code_only(Node.load(raw / 'data' / 'papers' / pid / 'rubric.json')).leaves()
        for a in range(attempts):
            sets[f'{t}__a{a}'] = {'task': t, 'paper_id': pid, 'attempt': a, 'n_leaves': len(leaves),
                                  'leaves': stratified(leaves, n, f'{seed}:{pid}:{a}')}
    return {'created_at': time.time(), 'seed': seed, 'n_per_attempt': n, 'attempts': attempts,
            'design': 'per (paper, attempt index), shared by both models; stratified by finegrained_task_category',
            'sets': sets}


def load(path) -> dict:
    return json.loads(Path(path).read_text())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--papers', required=True, help='task list (one task name per line)')
    ap.add_argument('--attempts', type=int, required=True)
    ap.add_argument('--n', type=int, default=20)
    ap.add_argument('--seed', type=int, default=20261204)
    ap.add_argument('--raw', default=str(RAW))
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f'{out} exists: a frozen sample is never rewritten')
    tasks = [l.strip() for l in Path(a.papers).read_text().splitlines() if l.strip()]
    s = build(tasks, a.attempts, a.n, a.seed, Path(a.raw))
    tmp = out.with_name(out.name + '.tmp')
    tmp.write_text(json.dumps(s, indent=1) + '\n')
    os.replace(tmp, out)
    print(f'{out}: {len(s["sets"])} sets, {sum(len(v["leaves"]) for v in s["sets"].values())} leaves per model')


if __name__ == '__main__':
    main()
