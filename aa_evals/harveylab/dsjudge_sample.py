"""Frozen criterion sample for the DeepSeek second judge (ev2 lab, D3).

  python3 -m aa_evals.harveylab.dsjudge_sample --grades <dir> --arm deepseek=<arm F root> --arm lightning=<arm F root> \
      --n deepseek=1800 --n lightning=1200 --seed 20261204 --out <sample.json>

Frame, per model: the criteria of arm F's graded attempts that the headline judge (Qwen) actually judged, i.e. every
criterion except missing-file ones (no named file exists: they fail under both judges by rule, without a judge call).
The frame depends on the attempt outputs only, never on a verdict.

Allocation: n criteria per model, spread evenly over the frame's attempts (water-filling: an attempt with fewer criteria
than its share gives them all and the rest go to the others; the remainder goes to attempts in SHA-256 order). Inside
an attempt the criteria are taken in SHA-256(seed|model|task|attempt|criterion) order. The output names, per arm F
campaign, the criteria to judge for each <task>__a<k>; `grade.py --sample` judges exactly those.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path


def rank(*parts) -> str:
    return hashlib.sha256('|'.join(str(p) for p in parts).encode()).hexdigest()


def frame(grades_dir: Path) -> dict[str, list[str]]:
    """{<task>__a<k>: [judged criterion names]} from one campaign's headline grades."""
    out = {}
    for f in sorted(grades_dir.glob('*.json')):
        g = json.loads(f.read_text())
        names = [c['name'] for c in g.get('criteria') or [] if not c.get('missing')]
        if names:
            out[f.stem] = names
    return out


def allocate(sizes: dict[str, int], n: int, order: list[str]) -> dict[str, int]:
    """Spread n over attempts as evenly as their sizes allow (water-filling); remainder in `order`."""
    alloc = {k: 0 for k in sizes}
    left, open_ = n, [k for k in order if sizes[k] > 0]
    while left > 0 and open_:
        share = max(1, left // len(open_))
        nxt = []
        for k in open_:
            if left == 0:
                break
            take = min(share, sizes[k] - alloc[k], left)
            alloc[k] += take
            left -= take
            if alloc[k] < sizes[k]:
                nxt.append(k)
        open_ = nxt
    return alloc


def sample(frames: dict[str, dict[str, list[str]]], n: dict[str, int], seed: str) -> dict:
    picks, stats = {}, {}
    for model, fr in frames.items():
        order = sorted(fr, key=lambda k: rank(seed, model, k))
        alloc = allocate({k: len(v) for k, v in fr.items()}, n[model], order)
        chosen = {}
        for k, names in fr.items():
            if alloc[k]:
                chosen[k] = sorted(sorted(names, key=lambda c: rank(seed, model, k, c))[:alloc[k]])
        picks[model] = chosen
        stats[model] = {'frame_attempts': len(fr), 'frame_criteria': sum(map(len, fr.values())),
                        'sampled_attempts': len(chosen), 'sampled_criteria': sum(map(len, chosen.values())),
                        'requested': n[model]}
    return {'picks': picks, 'stats': stats}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--grades', required=True, help='headline (Qwen) grades dir: <grades>/<campaign>/<task>__a<k>.json')
    ap.add_argument('--arm', action='append', required=True, help='MODEL=<arm F campaign root>')
    ap.add_argument('--n', action='append', required=True, help='MODEL=<criteria>')
    ap.add_argument('--seed', default='20261204')
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    roots = dict(x.split('=', 1) for x in a.arm)
    n = {k: int(v) for k, v in (x.split('=', 1) for x in a.n)}
    if set(n) != set(roots):
        raise SystemExit('--n and --arm must name the same models')
    frames = {m: frame(Path(a.grades) / Path(r).name) for m, r in roots.items()}
    s = sample(frames, n, a.seed)
    doc = {'seed': a.seed, 'created': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'grades': a.grades,
           'rule': 'judged (non-missing-file) criteria of arm F headline-graded attempts; even allocation over attempts;'
                   ' SHA-256 order', 'stats': s['stats'],
           'campaigns': {Path(roots[m]).name: {'model': m, 'criteria': s['picks'][m]} for m in roots}}
    data = json.dumps(doc, indent=1, sort_keys=True).encode()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    (out.parent / (out.name + '.sha256')).write_text(hashlib.sha256(data).hexdigest() + '\n')
    print(json.dumps(s['stats'], indent=1))


if __name__ == '__main__':
    main()
