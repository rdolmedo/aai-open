"""HealthBench eval: rubric-item sampling on the frozen subset (ev2 12-06, evalcoord's design; user: "each call should
judge one rubric only", so the saving comes from judging a sample of the rubric items with the per-criterion grader).

  python3 -I m5/healthbench/eval/rubric_sample.py freeze [--length 60000]
  python3 -I m5/healthbench/eval/rubric_sample.py keys --k 3000 [--out <keys file>]
  python3 -I m5/healthbench/eval/rubric_sample.py estimate --k 3000 --row NAME=<run dir>[,<run dir>...] [--row ...]
      [--sens NAME:MODE=<dir>[,<dir>...] ...] [--frozen NAME ...] [--out <json>]

Frame: every rubric item (c, i) of the subset1000 conversations (results/subset1000.txt). Weight
w(c,i) = (W_h / n_h) * points_i / P_c, with W_h and n_h the subset's stratum weight and size (subset1000.json) and P_c
the conversation's sum of positive points, so that sum(w * m) over the frame is exactly the subset's stratified
projection (before the clip) of the official per-item scores (m = criteria_met).
Draw: one with-replacement sequence over the frame with probability q = |w| / sum|w|
(numpy default_rng(20261206).choice), frozen in results/rubric_sample-20261206.json. Every row uses the same sequence
(paired). The first K draws are graded (`keys`: their distinct items; a repeated draw reuses its grade), so K can grow
later without waste.
Estimator (Horvitz-Thompson): mean over the K draws of w * m / q = sum|w| * mean(sign(points) * m); a paired delta A - B
uses m_A - m_B on the same draws. SE_total^2 = SE_draws^2 + SE_conv^2, SE_draws = sum|w| * SD(sign * m) / sqrt(K).
SE_conv is the subset's conversation sampling, which the draw does not see; it is a proxy from the --frozen rows
(fully graded; a row with an unresolved subset grade is left out): their mean analytic stratified SE (no FPC) on the
full-item subset for a row, and their pairs' mean for a delta.
95% CI = estimate +- 1.96 SE_total; a row's score and CI are clipped to [0, 1] (official clip).
Sanity check (frozen rows): the K-draw estimate next to the full-item subset score of the same conversations; only the
draw term separates the two, so z = (estimate - full) / SE_draws.
--sens NAME:MODE: a sensitivity.py run of row NAME, its estimate and its paired difference from NAME on the same draws
(SE from the draws only). Prints JSON only (no item text).
"""
from __future__ import annotations

import argparse
import collections as C
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hbeval as H      # noqa: E402
import grading as G     # noqa: E402

SEED = 20261206
SUBSET = H.ROOT / 'results' / 'subset1000.txt'
FROZEN = H.ROOT / 'results' / f'rubric_sample-{SEED}.json'


def stratum(item) -> str:
    return f"{H.theme(item)}|{'multi' if H.n_user(item) > 1 else 'single'}"


def frame(items: dict, ids: list[str], spec: dict) -> list[tuple[str, int, float]]:
    """[(prompt_id, criterion index, w)] in subset-file order, criteria ascending."""
    out = []
    for pid in ids:
        st = spec['strata'][stratum(items[pid])]
        rub = items[pid]['rubrics']
        pos = sum(r['points'] for r in rub if r['points'] > 0)
        if pos <= 0:
            continue                       # no official item score (none in subset1000)
        for i, r in enumerate(rub):
            out.append((pid, i, st['weight'] / st['n'] * r['points'] / pos))
    return out


def freeze(length: int, out: Path = FROZEN, subset: Path = SUBSET) -> dict:
    if out.exists():
        raise SystemExit(f'{out} exists: the sequence is frozen')
    items = H.load_items('full')
    ids = [l.strip() for l in open(subset) if l.strip()]
    spec = json.loads(subset.with_suffix('.json').read_text())
    fr = frame(items, ids, spec)
    w = np.array([x[2] for x in fr])
    q = np.abs(w) / np.abs(w).sum()
    seq = np.random.default_rng(SEED).choice(len(fr), size=length, replace=True, p=q)
    rec = {'seed': SEED, 'subset': str(subset), 'n_frame': len(fr), 'sum_abs_w': float(np.abs(w).sum()),
           'length': length, 'frame': [[p, i, x] for p, i, x in fr], 'sequence': seq.tolist()}
    out.write_text(json.dumps(rec))
    return {k: v for k, v in rec.items() if k not in ('frame', 'sequence')}


def load(path: Path = FROZEN) -> dict:
    return json.loads(Path(path).read_text())


def draws(fz: dict, k: int) -> list[tuple[str, int, float]]:
    if k > fz['length']:
        raise SystemExit(f'K={k} > the frozen sequence length {fz["length"]}')
    return [tuple(fz['frame'][j]) for j in fz['sequence'][:k]]


def grades_of(dirs: list[Path]) -> dict:
    """(pid, i) -> criteria_met (True/False/None for unresolved) over the given run dirs' grades.jsonl, for answers
    with an ok response there (the latest resolved grade wins)."""
    out = {}
    for d in dirs:
        ok = {r['prompt_id'] for r in H.load_jsonl(d / 'responses.jsonl') if r.get('status') == 'ok'}
        gf = d / 'grades.jsonl'
        for g in H.load_jsonl(gf) if gf.exists() else []:
            key = (g['key'][0], g['key'][1])
            if key[0] in ok and (g.get('criteria_met') is not None or key not in out):
                out[key] = g.get('criteria_met')
    return out


def values(dr, grades: dict, sum_abs: float):
    """Per-draw sum|w| * sign * m, and the draws whose grade is missing or unresolved."""
    v, missing = [], []
    for p, i, w in dr:
        m = grades.get((p, i))
        if m is None:
            missing.append((p, i))
            v.append(np.nan)
        else:
            v.append(sum_abs * np.sign(w) * float(m))
    return np.array(v), missing


def full_item(fr, grades: dict, unresolved_as=None):
    """The stratified projection sum(w * m) over the whole frame (unclipped); None if any item is ungraded, or is
    unresolved and unresolved_as (0/1, for bounds) is not given."""
    tot = 0.0
    for p, i, w in fr:
        m = grades.get((p, i))
        if m is None:
            if (p, i) not in grades or unresolved_as is None:
                return None
            m = unresolved_as
        tot += w * float(m)
    return tot


def full_item_mid(fr, grades: dict):
    """(midpoint, [lo, hi]) of full_item over unresolved grades taken as not met / met, or None if any is ungraded."""
    a, b = full_item(fr, grades, 0), full_item(fr, grades, 1)
    if a is None:
        return None
    return (a + b) / 2, [min(a, b), max(a, b)]


def conv_se(per_item: dict, ids_by_h: dict, spec: dict) -> float:
    """Analytic SE of the stratified mean of per-conversation values over the subset (no finite-population correction:
    the conservative choice, and the one that matches the frozen pairs' ~0.0085 in evalcoord's sizing)."""
    v = 0.0
    for h, ids in ids_by_h.items():
        x = np.array([per_item[p] for p in ids])
        n, W = len(x), spec['strata'][h]['weight']
        v += W ** 2 * x.var(ddof=1) / n
    return float(np.sqrt(v))


def per_conversation(fr, grades: dict, spec: dict, items: dict) -> dict | None:
    """{pid: official item score} for a fully graded frame (for the SE_conv proxy)."""
    out = C.defaultdict(float)
    for p, i, w in fr:
        m = grades.get((p, i))
        if m is None:
            return None
        st = spec['strata'][stratum(items[p])]
        out[p] += w * float(m) / (st['weight'] / st['n'])        # = points_i * m / P_c
    return dict(out)


def sens_full_item(fr, head: dict, sens: dict, changed: set, spec: dict, items: dict) -> dict | None:
    """A sensitivity's full-item paired difference on the subset (sensitivity minus headline): every rubric item of the
    changed answers graded in both versions, unchanged answers contributing 0. Exact in items; the SE is the stratified
    conversation term over per-conversation differences (0 for unchanged), no FPC. None while any is ungraded."""
    d = C.defaultdict(float)
    for p, i, w in fr:
        if p not in changed:
            continue
        a, b = sens.get((p, i)), head.get((p, i))
        if a is None or b is None:
            return None
        st = spec['strata'][stratum(items[p])]
        d[p] += w * (float(a) - float(b)) / (st['weight'] / st['n'])
    by_h = C.defaultdict(list)
    for pid in dict.fromkeys(p for p, _, _ in fr):
        by_h[stratum(items[pid])].append(d.get(pid, 0.0))
    est = sum(spec['strata'][h]['weight'] * np.mean(v) for h, v in by_h.items())
    se = float(np.sqrt(sum(spec['strata'][h]['weight'] ** 2 * np.var(v, ddof=1) / len(v) for h, v in by_h.items())))
    return {'estimate': float(est), 'ci95': [float(est - 1.96 * se), float(est + 1.96 * se)], 'se_conv': se,
            'changed_conversations': len(changed),
            'note': 'every rubric item of the changed answers graded in both versions; SE from conversation sampling'}


def ci(est, se_draws, se_conv, clip):
    se = float(np.hypot(se_draws, se_conv))
    lo, hi = est - 1.96 * se, est + 1.96 * se
    f = (lambda x: float(min(1.0, max(0.0, x)))) if clip else float
    return {'estimate': f(est), 'ci95': [f(lo), f(hi)], 'se_total': se, 'se_draws': float(se_draws),
            'se_conv_proxy': float(se_conv)}


def estimate(fz: dict, k: int, rows: dict, sens: dict, frozen: list[str]) -> dict:
    items = H.load_items('full')
    spec = json.loads(Path(fz['subset']).with_suffix('.json').read_text())
    fr = [tuple(x) for x in fz['frame']]
    dr = draws(fz, k)
    S = fz['sum_abs_w']
    by_h = C.defaultdict(list)
    for pid in dict.fromkeys(p for p, _, _ in fr):
        by_h[stratum(items[pid])].append(pid)
    g = {name: grades_of(dirs) for name, dirs in rows.items()}
    vals = {}
    out = {'k': k, 'n_frame': fz['n_frame'], 'distinct_items_in_k': len(set((p, i) for p, i, _ in dr)), 'seed': fz['seed'],
           'rows': {}, 'pairs': {}, 'sensitivity': {}}
    # SE_conv proxies from the fully graded frozen rows
    conv = {n: per_conversation(fr, g[n], spec, items) for n in frozen}
    conv = {n: c for n, c in conv.items() if c is not None}
    row_se = float(np.mean([conv_se(c, by_h, spec) for c in conv.values()])) if conv else None
    names_f = list(conv)
    pair_se = [conv_se({p: conv[a][p] - conv[b][p] for p in conv[a]}, by_h, spec)
               for x, a in enumerate(names_f) for b in names_f[x + 1:]]
    pair_se = float(np.mean(pair_se)) if pair_se else None
    out['se_conv_proxy'] = {'row': row_se, 'pair': pair_se, 'from': names_f,
                            'what': 'mean analytic stratified SE of the frozen rows (and their pairs) on the full-item subset'}
    for name in rows:
        v, missing = values(dr, g[name], S)
        unresolved = [m for m in missing if m in g[name]]
        rec = {'graded_draws': int(np.isfinite(v).sum()), 'missing_draws': len(missing),
               'unresolved_draws': len(unresolved)}
        if not missing:
            rec.update(ci(float(v.mean()), float(v.std(ddof=1) / np.sqrt(k)), row_se or 0.0, clip=True))
            vals[name] = v
        elif len(missing) == len(unresolved):      # bounds: unresolved criteria as not met / met
            lo, hi = np.nan_to_num(v, nan=0.0), v.copy()
            for j, (p, i, w) in enumerate(dr):
                if not np.isfinite(hi[j]):
                    hi[j] = S * np.sign(w)
            rec['estimate_bounds'] = [float(min(lo.mean(), hi.mean())), float(max(lo.mean(), hi.mean()))]
        fm = full_item_mid(fr, g[name])
        full = fm[0] if fm else None
        if full is not None:
            rec['full_item_subset'] = float(min(1.0, max(0.0, full)))
            if fm[1][1] > fm[1][0]:
                rec['full_item_subset_bounds'] = fm[1]
            if name in conv:
                rec['full_item_subset_unweighted'] = float(np.mean(list(conv[name].values())))
            if 'estimate' in rec:
                rec['sanity_z_vs_full'] = (float(v.mean()) - full) / rec['se_draws']
        out['rows'][name] = rec
    names = list(vals)
    for x, a in enumerate(names):
        for b in names[x + 1:]:
            d = vals[a] - vals[b]
            rec = ci(float(d.mean()), float(d.std(ddof=1) / np.sqrt(k)), pair_se or 0.0, clip=False)
            fa, fb = out['rows'][a].get('full_item_subset'), out['rows'][b].get('full_item_subset')
            if fa is not None and fb is not None:
                rec['full_item_subset_delta'] = full_item_mid(fr, g[a])[0] - full_item_mid(fr, g[b])[0]
            out['pairs'][f'{a} - {b}'] = rec
    for key, dirs in sens.items():
        name, mode = key.split(':', 1)
        sg = grades_of(dirs)
        v, missing = values(dr, sg, S)
        rec = {'missing_draws': len(missing)}
        if not missing and name in vals:
            d = v - vals[name]
            rec.update(ci(float(v.mean()), float(v.std(ddof=1) / np.sqrt(k)), 0.0, clip=True))
            rec['minus_headline'] = ci(float(d.mean()), float(d.std(ddof=1) / np.sqrt(k)), 0.0, clip=False)
            rec['minus_headline']['note'] = 'SE from the draws only (same answers except the changed ones)'
        ch = {r['prompt_id'] for dd in dirs for r in H.load_jsonl(dd / 'responses.jsonl') if 'sensitivity' in r}
        ch &= {p for p, _, _ in fr}
        rec['changed_answers'] = len(ch)
        if name in g:
            full = sens_full_item(fr, g[name], sg, ch, spec, items)
            if full is not None:
                rec['minus_headline_full_item'] = full
        out['sensitivity'][key] = rec
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['freeze', 'keys', 'estimate'])
    ap.add_argument('--length', type=int, default=60000)
    ap.add_argument('--k', type=int, default=3000)
    ap.add_argument('--row', action='append', default=[], help='NAME=<run dir>[,<run dir>...]')
    ap.add_argument('--sens', action='append', default=[], help='NAME:MODE=<sensitivity dir>[,<dir>...]')
    ap.add_argument('--frozen', action='append', default=[], help='fully graded rows for the SE_conv proxy')
    ap.add_argument('--out')
    a = ap.parse_args()
    if a.cmd == 'freeze':
        print(json.dumps(freeze(a.length)))
        return
    fz = load()
    if a.cmd == 'keys':
        ks = sorted(set((p, i) for p, i, _ in draws(fz, a.k)))
        out = Path(a.out or H.ROOT / 'results' / f'rubric_sample-{SEED}-K{a.k}-keys.txt')
        out.write_text(''.join(f'{p}\t{i}\n' for p, i in ks))
        print(json.dumps({'k': a.k, 'distinct_items': len(ks), 'conversations': len({p for p, _ in ks}), 'out': str(out)}))
        return
    rows = {r.split('=', 1)[0]: [Path(x) for x in r.split('=', 1)[1].split(',')] for r in a.row}
    sens = {s.split('=', 1)[0]: [Path(x) for x in s.split('=', 1)[1].split(',')] for s in a.sens}
    res = estimate(fz, a.k, rows, sens, a.frozen)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
