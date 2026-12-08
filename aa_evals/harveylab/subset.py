"""A frozen stratified subset of Harvey LAB (Harbor harveyai/lab, 1,251 tasks) for ev2, plus a disjoint pilot list.

Design (fixed before any result exists):
  - strata = the 24 practice areas; n is allocated to areas in proportion to their size (largest remainder, at least
    MIN_PER_AREA each);
  - inside an area, tasks are sorted by document-set size (tasks.doc_size) and drawn by systematic sampling from a
    seeded random start, so every area's sample spans its size range (implicit size strata, finer than fixed bins);
  - the seed is a string; the draw is a pure function of (index.jsonl, n, seed).
The pilot list is drawn the same way from the tasks NOT in the subset (pilot results never enter the headline), across
distinct areas and the full size range. The remaining tasks (complement minus pilot) are the dev pool, e.g. for
prototyping synth settings without touching the headline subset.

Usage:
  python3 -m aa_evals.harveylab.subset --index /data/aai/evals2/lab/tasks/v1/index.jsonl --n 250 \
      --seed ev2-lab-subset-v1 --pilot 10 --out /data/aai/evals2/lab/tasks/v1
writes <out>/subset<n>.txt, <out>/pilot<k>.txt, <out>/dev-pool.txt and <out>/subset<n>.json (the design, the
allocation, sha256 of the lists and a balance table subset vs full set).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import statistics as st
from pathlib import Path

MIN_PER_AREA = 2


def rng_for(seed: str, *parts) -> random.Random:
    h = hashlib.sha256('/'.join([seed, *map(str, parts)]).encode()).hexdigest()
    return random.Random(int(h, 16))


def allocate(sizes: dict[str, int], n: int, minimum: int = MIN_PER_AREA) -> dict[str, int]:
    total = sum(sizes.values())
    if n > total:
        raise ValueError(f'n={n} > {total} tasks')
    base = {a: max(min(minimum, s), int(n * s / total)) for a, s in sizes.items()}
    rem = n - sum(base.values())
    if rem < 0:
        raise ValueError('minimum per area exceeds n')
    order = sorted(sizes, key=lambda a: (-(n * sizes[a] / total - int(n * sizes[a] / total)), a))
    i = 0
    while rem > 0:
        a = order[i % len(order)]
        if base[a] < sizes[a]:
            base[a] += 1
            rem -= 1
        i += 1
    return base


def systematic(items: list, k: int, rng: random.Random) -> list:
    if k <= 0:
        return []
    step = len(items) / k
    start = rng.random() * step
    return [items[int(start + i * step)] for i in range(k)]


def draw(rows: list[dict], n: int, seed: str) -> tuple[list[str], dict[str, int]]:
    by_area = collections.defaultdict(list)
    for r in rows:
        by_area[r['area']].append(r)
    alloc = allocate({a: len(v) for a, v in by_area.items()}, n)
    picked = []
    for a in sorted(by_area):
        items = sorted(by_area[a], key=lambda r: (r['doc_size'], r['task']))
        picked += [r['task'] for r in systematic(items, alloc[a], rng_for(seed, 'area', a))]
    return sorted(picked), alloc


def draw_pilot(rows: list[dict], k: int, seed: str) -> list[str]:
    """k tasks from rows over the whole size range, at most one per area."""
    items = sorted(rows, key=lambda r: (r['doc_size'], r['task']))
    rng = rng_for(seed, 'pilot')
    out, areas = [], set()
    step = len(items) / k
    for i in range(k):
        lo, hi = int(i * step), int((i + 1) * step)
        cands = [r for r in items[lo:hi] if r['area'] not in areas] or items[lo:hi]
        r = rng.choice(cands)
        out.append(r['task'])
        areas.add(r['area'])
    return sorted(out)


def summary(rows: list[dict]) -> dict:
    ds = sorted(r['doc_size'] for r in rows)
    nc = sorted(r['n_criteria'] for r in rows)
    q = lambda v, p: v[min(len(v) - 1, int(p * len(v)))]
    wt = collections.Counter(r['work_type'] for r in rows)
    return {'n': len(rows), 'doc_size_q25_q50_q75_q90': [q(ds, .25), q(ds, .5), q(ds, .75), q(ds, .9)],
            'doc_size_mean': round(st.mean(ds)), 'criteria_q50_mean': [q(nc, .5), round(st.mean(nc), 1)],
            'criteria_total': sum(nc),
            'multi_deliverable_share': round(sum(len(r['artifacts']) > 1 for r in rows) / len(rows), 3),
            'xlsx_deliverable_share': round(sum(any(a.endswith('.xlsx') for a in r['artifacts']) for r in rows)
                                            / len(rows), 3),
            'non_us_share': round(sum(any(j != 'US' for j in r['jur']) for r in rows) / len(rows), 3),
            'work_type_share': {k: round(v / len(rows), 3) for k, v in sorted(wt.items())}}


def sha_text(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--index', required=True)
    ap.add_argument('--n', type=int, required=True)
    ap.add_argument('--seed', required=True)
    ap.add_argument('--pilot', type=int, default=10)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    rows = [json.loads(l) for l in Path(a.index).read_text().splitlines()]
    subset, alloc = draw(rows, a.n, a.seed)
    rest = [r for r in rows if r['task'] not in set(subset)]
    pilot = draw_pilot(rest, a.pilot, a.seed) if a.pilot else []
    dev = sorted(r['task'] for r in rest if r['task'] not in set(pilot))
    out = Path(a.out)
    texts = {f'subset{a.n}.txt': '\n'.join(subset) + '\n', f'pilot{a.pilot}.txt': '\n'.join(pilot) + '\n',
             'dev-pool.txt': '\n'.join(dev) + '\n'}
    for name, text in texts.items():
        (out / name).write_text(text)
    by = {r['task']: r for r in rows}
    design = {'index': a.index, 'index_sha256': hashlib.sha256(Path(a.index).read_bytes()).hexdigest(),
              'n': a.n, 'seed': a.seed, 'min_per_area': MIN_PER_AREA,
              'method': 'proportional allocation over 24 practice areas (largest remainder); systematic sampling '
                        'over doc_size-sorted tasks inside each area from a seeded start',
              'allocation': alloc, 'lists_sha256': {k: sha_text(v) for k, v in texts.items()},
              'balance': {'full': summary(rows), 'subset': summary([by[t] for t in subset]),
                          'pilot': summary([by[t] for t in pilot]) if pilot else None}}
    (out / f'subset{a.n}.json').write_text(json.dumps(design, indent=1))
    print(json.dumps(design['balance'], indent=1))


if __name__ == '__main__':
    main()
