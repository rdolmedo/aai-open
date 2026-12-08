"""A fixed stratified HealthBench subset for future student evals, and its projection to the full-5,000 score,
validated on fully graded runs (user decision D1, ev2 12-04).

  python3 -I m5/healthbench/eval/subset.py --n 1000 [--run <scored full run> ...] [--draws 2000]

Strata: theme (7) x single/multi-turn (14). Allocation proportional to stratum size (largest remainder), a seeded
random draw within each stratum (SUBSET_SEED, fixed). The ids depend only on the data and the seed, not on any score.
Writes ROOT/results/subset<N>.txt (prompt ids, one per line; generate.py --select file:<path>, grade.py --items) and
subset<N>.json (strata, allocation, and the validation when --run is given), plus two stratified halves
subset<N>-a.txt / -b.txt, and with --nested M a stratified subset<M>.txt inside subset<N> (same allocation rule).

Projections of a model's full score from its subset per-item scores s_i:
  * stratified: clip(sum_h W_h mean_h(s)), W_h = N_h / N  (unbiased for the unclipped full mean);
  * difference (control variate): stratified(s) + (full(r) - stratified_subset(r)), r = a reference model's per-item
    scores on all 5,000 (these teacher runs). It removes the part of the subset's luck that the reference shares.
    Validated leave-one-model-out: each run is projected with the other run(s) as reference.
Validation per run: the fixed subset's error for each projection; over --draws random stratified draws, the SD and
the 95th percentile of |error| (what the fixed subset's error is a sample from); the analytic stratified SE; and the
Hard-1,000 score vs full (Hard is a different population, not a projection).
"""
from __future__ import annotations

import argparse
import collections as C
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hbeval as H   # noqa: E402

SUBSET_SEED = 20261204


def strata(items: dict) -> dict:
    by = C.defaultdict(list)
    for pid in sorted(items):
        by[f"{H.theme(items[pid])}|{'multi' if H.n_user(items[pid]) > 1 else 'single'}"].append(pid)
    return dict(sorted(by.items()))


def allocate(sizes: dict, n: int) -> dict:
    total = sum(sizes.values())
    raw = {h: n * s / total for h, s in sizes.items()}
    out = {h: int(v) for h, v in raw.items()}
    for h in sorted(raw, key=lambda h: (-(raw[h] - out[h]), h))[:n - sum(out.values())]:
        out[h] += 1
    return out


def draw(by: dict, alloc: dict, rng: random.Random) -> dict:
    return {h: sorted(rng.sample(by[h], alloc[h])) for h in by}


def nested(fixed: dict, sizes: dict, m: int) -> list[str]:
    """A smaller subset inside the fixed one (ev2 12-05: the DS second judge on the added model rows): the same
    proportional allocation over the full strata, drawn within each stratum of the fixed subset (seed SUBSET_SEED + 3)."""
    alloc = allocate(sizes, m)
    rng = random.Random(SUBSET_SEED + 3)
    return sorted(p for h in fixed for p in rng.sample(fixed[h], alloc[h]))


def strat_mean(scores: dict, sub: dict, weights: dict) -> float:
    return float(sum(weights[h] * np.mean([scores[p] for p in ids]) for h, ids in sub.items()))


def clip(x: float) -> float:
    return float(min(1.0, max(0.0, x)))


def projections(scores: dict, refs: list[dict], sub: dict, weights: dict) -> dict:
    out = {'stratified': clip(strat_mean(scores, sub, weights))}
    if refs:
        ref = {p: float(np.mean([r[p] for r in refs])) for p in scores}
        out['difference'] = clip(strat_mean(scores, sub, weights) + np.mean(list(ref.values()))
                                 - strat_mean(ref, sub, weights))
    return out


def analytic_se(scores: dict, by: dict, alloc: dict, weights: dict) -> float:
    """SE of the stratified mean, without replacement (finite population correction)."""
    v = 0.0
    for h, ids in by.items():
        x = np.array([scores[p] for p in ids])
        n, N = alloc[h], len(ids)
        v += weights[h] ** 2 * x.var(ddof=1) / n * (1 - n / N)
    return float(np.sqrt(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=1000)
    ap.add_argument('--run', action='append', default=[], help='a scored (score.py run) full-5,000 run dir')
    ap.add_argument('--draws', type=int, default=2000)
    ap.add_argument('--out-dir', default=str(H.ROOT / 'results'))
    ap.add_argument('--nested', type=int, action='append', default=[],
                    help='also write subset<M>.txt, a stratified subset of size M inside the fixed one')
    a = ap.parse_args()
    items = H.load_items('full')
    hard = set(H.load_items('hard'))
    by = strata(items)
    sizes = {h: len(v) for h, v in by.items()}
    alloc = allocate(sizes, a.n)
    weights = {h: s / len(items) for h, s in sizes.items()}
    fixed = draw(by, alloc, random.Random(SUBSET_SEED))
    runs = {}
    for r in a.run:
        sc = json.loads((Path(r) / 'score.json').read_text())
        if sc['partial'] or sc['n_scored'] != len(items):
            raise SystemExit(f'{r}: not a complete full-5,000 run ({sc["n_scored"]} scored, partial={sc["partial"]})')
        runs[Path(r).name] = sc['per_item']
    rng = random.Random(SUBSET_SEED + 1)
    rand = [draw(by, alloc, rng) for _ in range(a.draws)]
    val = {}
    for name, s in runs.items():
        refs = [v for k, v in runs.items() if k != name]
        full = clip(float(np.mean(list(s.values()))))
        fx = projections(s, refs, fixed, weights)
        errs = C.defaultdict(list)
        for sub in rand:
            for k, v in projections(s, refs, sub, weights).items():
                errs[k].append(v - full)
        hard_ids = [p for p in s if p in hard]
        val[name] = {
            'full': full, 'fixed_subset': fx, 'fixed_error': {k: v - full for k, v in fx.items()},
            'random_draws': {k: {'sd': float(np.std(e)), 'abs_err_p95': float(np.percentile(np.abs(e), 95)),
                                 'mean': float(np.mean(e))} for k, e in errs.items()},
            'analytic_se_stratified': analytic_se(s, by, alloc, weights),
            'hard_1000': clip(float(np.mean([s[p] for p in hard_ids]))), 'hard_n': len(hard_ids),
        }
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = sorted(p for v in fixed.values() for p in v)
    (out_dir / f'subset{a.n}.txt').write_text('\n'.join(ids) + '\n')
    # Two stratified halves (each stratum split in a seeded order), so a slow grader (the DS second judge at the ds
    # pool's backfill tier) finishes a balanced half for every model before starting the other.
    halves = ([], [])
    hrng = random.Random(SUBSET_SEED + 2)
    for h in by:
        x = list(fixed[h])
        hrng.shuffle(x)
        k = (len(x) + 1) // 2
        halves[0].extend(x[:k])
        halves[1].extend(x[k:])
    for tag, part in zip('ab', halves):
        (out_dir / f'subset{a.n}-{tag}.txt').write_text('\n'.join(sorted(part)) + '\n')
    for m in a.nested:
        (out_dir / f'subset{m}.txt').write_text('\n'.join(nested(fixed, sizes, m)) + '\n')
    res = {'n': a.n, 'seed': SUBSET_SEED, 'strata': {h: {'N': sizes[h], 'n': alloc[h], 'weight': weights[h]} for h in by},
           'ids_file': str(out_dir / f'subset{a.n}.txt'), 'runs': list(runs), 'validation': val,
           'how_to_project': 'score.py run on a subset run gives per_item; projection = clip(sum_h W_h mean_h) '
                             '(stratified) or + (teacher full mean - teacher stratified subset mean) (difference, '
                             'teacher per_item from these runs)'}
    (out_dir / f'subset{a.n}.json').write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != 'strata'}, indent=1))


if __name__ == '__main__':
    main()
