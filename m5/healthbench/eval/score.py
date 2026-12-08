"""HealthBench eval, step 3: official scores from a graded run, and the campaign summary.

  python3 -I m5/healthbench/eval/score.py run --run <gen run dir> [--allow-partial]     -> <run>/score.json
  python3 -I m5/healthbench/eval/score.py meta --out <meta dir>                         -> <dir>/meta_score.json
  python3 -I m5/healthbench/eval/score.py summary --row MODEL=RUN[,RUN2] ... [--gpu-h MODEL:KEY=VALUE ...]
                                                                                        -> ROOT/results/summary.json

Scores follow simple-evals: per item calculate_score (achieved / positive points, negative criteria subtract), the
overall score = mean over items clipped to [0, 1], uncertainty = the bootstrap std of the clipped mean (1,000
resamples) plus a 95% percentile-bootstrap CI (2,000 resamples, seeded). Hard = the 1,000 Hard items; Consensus = the
3,671 Consensus items scored on their 8,053 consensus criteria only (all contained in the full rubrics). Also: per theme,
per rubric axis, single- vs multi-turn. A run with any ungraded criterion or missing response is not scored unless
--allow-partial (then marked partial).
"""
from __future__ import annotations

import argparse
import collections as C
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hbeval as H   # noqa: E402
import grading as G   # noqa: E402
import official as O   # noqa: E402


def clipped(values):
    return float(np.clip(np.mean(values), 0, 1))


def stats(values, seed=0, n_boot=2000):
    """Official clipped mean + bootstrap std (1,000) and a seeded 95% percentile CI."""
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    std = float(np.std([clipped(rng.choice(v, len(v))) for _ in range(1000)]))
    boots = np.sort([clipped(rng.choice(v, len(v))) for _ in range(n_boot)])
    return {'score': clipped(v), 'bootstrap_std': std, 'ci95': [float(boots[int(0.025 * n_boot)]),
                                                                  float(boots[int(0.975 * n_boot) - 1])],
            'n': int(len(v)), 'mean_unclipped': float(np.mean(v))}


def sfx(judge: str) -> str:
    return '' if judge == 'qwen' else f'-{judge}'


def load_run(run: Path, judge: str = 'qwen'):
    resp = {}
    for r in H.load_jsonl(run / 'responses.jsonl'):
        if r.get('status') == 'ok':
            resp[r['prompt_id']] = r
    grades = C.defaultdict(dict)
    unresolved = set()             # keys whose latest grade is null (a re-run that resolves one clears it)
    gf = run / f'grades{sfx(judge)}.jsonl'
    for g in H.load_jsonl(gf) if gf.exists() else []:
        pid, i = g['key']
        if g.get('criteria_met') is None:
            unresolved.add((pid, i))
            continue
        unresolved.discard((pid, i))
        grades[pid][i] = g
    return resp, grades, len(unresolved)


def redraws(run: Path, sel: list[str], resp: dict, per: dict) -> dict:
    """Campaign rule 12-05 (redrawn censored attempts): items whose first generation draw died mid-run and was redrawn.
    A failed try is redrawn by generate.py (`tries` > 1). A generation job stopped mid-run redraws whatever was in
    flight in the next start; those leave no trace in responses.jsonl, so with more than one real start the count is a
    lower bound (`exact` false), unless each extra start followed a verified drain: a drained.<t>.json record written
    after the stopped generator logged 0 requests in flight (nothing was cut, so nothing could be redrawn)."""
    starts = 0
    for c in sorted(run.glob('config.*.json')):
        try:
            if '--dry-run' not in json.loads(c.read_text()).get('argv', []):
                starts += 1
        except (OSError, ValueError):
            pass
    drains = 0
    for d in run.glob('drained.*.json'):
        try:
            drains += json.loads(d.read_text()).get('active') == 0
        except (OSError, ValueError):
            pass
    ids = [p for p in sel if p in resp and (resp[p].get('tries') or 1) > 1]
    out = {'redrawn_after_kill': len(ids), 'exact': starts - drains <= 1, 'generation_starts': starts,
           'verified_drains': drains}
    if ids:
        red = [per[p] for p in ids if p in per]
        rest = [v for p, v in per.items() if p not in set(ids)]
        out.update(redrawn_score=float(np.mean(red)) if red else None, rest_score=float(np.mean(rest)) if rest else None)
    return out


def score_run(run: Path, allow_partial=False, judge='qwen', items_file=None) -> dict:
    """Score a run's responses as graded by `judge`, on its selection.txt or on the prompt ids in items_file (e.g. the
    stratified subset); writes score[-<judge>][-<items stem>].json."""
    items = H.load_items('full')
    hard = set(H.load_items('hard'))
    cons = H.load_items('consensus')
    sel = [l.strip() for l in open(items_file or run / 'selection.txt') if l.strip()]
    resp, grades, unresolved = load_run(run, judge)
    missing_resp = [p for p in sel if p not in resp]
    incomplete = [p for p in sel if p in resp and len(grades[p]) < len(items[p]['rubrics'])]
    partial = bool(missing_resp or incomplete)
    if partial and not allow_partial:
        raise SystemExit(f'{run}: {len(missing_resp)} items without a response, {len(incomplete)} not fully graded '
                         f'({unresolved} unresolved grades); not scored (use --allow-partial to inspect)')
    per = {}
    tag_scores = C.defaultdict(list)
    for pid in sel:
        if pid in missing_resp or pid in incomplete:
            continue
        it = items[pid]
        gl = [{'criteria_met': grades[pid][i]['criteria_met']} for i in range(len(it['rubrics']))]
        s = G.item_score(it['rubrics'], gl)
        per[pid] = s
        for t in it['example_tags']:
            tag_scores[t].append(s)
        tag_scores['turns:' + ('single' if H.n_user(it) == 1 else 'multi')].append(s)
        if pid in hard:
            tag_scores['subset:hard'].append(s)
        by_tag = C.defaultdict(lambda: ([], []))
        for rub, g in zip(it['rubrics'], gl):
            for t in rub['tags']:
                if t.startswith('axis:'):
                    by_tag[t][0].append(rub)
                    by_tag[t][1].append(g)
        for t, (rs, gs) in by_tag.items():
            v = G.item_score(rs, gs)
            if v is not None:
                tag_scores[t].append(v)
        if pid in cons:
            idx = {(r['criterion'], r['points']): i for i, r in enumerate(it['rubrics'])}
            crs = cons[pid]['rubrics']
            v = G.item_score(crs, [gl[idx[(r['criterion'], r['points'])]] for r in crs])
            if v is not None:
                tag_scores['subset:consensus'].append(v)
    rows = [resp[p] for p in sel if p in resp]
    comp = [((r.get('usage') or {}).get('completion_tokens') or 0) for r in rows]
    out = {
        'run': str(run), 'judge': judge, 'items_file': str(items_file) if items_file else None, 'partial': partial, 'n_selected': len(sel), 'n_scored': len(per),
        'missing_responses': len(missing_resp), 'incomplete_grading': len(incomplete), 'unresolved_grades': unresolved,
        'overall': stats(list(per.values())),
        'subsets': {k: stats(v) for k, v in sorted(tag_scores.items()) if k.startswith(('subset:', 'turns:'))},
        'themes': {k.split(':', 1)[1]: stats(v) for k, v in sorted(tag_scores.items()) if k.startswith('theme:')},
        'axes': {k.split(':', 1)[1]: stats(v) for k, v in sorted(tag_scores.items()) if k.startswith('axis:')},
        'responses': {'finish_length': sum(1 for r in rows if r.get('finish') == 'length'),
                      'empty_content': sum(1 for r in rows if not (r.get('content') or '').strip()),
                      'completion_tokens_mean': float(np.mean(comp)) if comp else None,
                      'completion_tokens_p50_p90_p99': [float(np.percentile(comp, q)) for q in (50, 90, 99)] if comp else None,
                      'content_chars_mean': float(np.mean([len(r.get('content') or '') for r in rows])) if rows else None,
                      'context_tokens_max': max([((r.get('usage') or {}).get('prompt_tokens') or 0)
                                                 + ((r.get('usage') or {}).get('completion_tokens') or 0) for r in rows] or [0])},
        'redraws': redraws(run, sel, resp, per),
        'per_item': per, 'scored_at': time.time(),
    }
    name = f'score{sfx(judge)}' + (f'-{Path(items_file).stem}' if items_file else '') + '.json'
    (run / name).write_text(json.dumps(out, indent=1))
    return out


def score_meta(out_dir: Path, judge='qwen') -> dict:
    rows = H.load_jsonl(H.DATA['meta'])
    graded = {}
    unresolved = 0
    for g in H.load_jsonl(out_dir / f'grades{sfx(judge)}.jsonl'):
        if g.get('criteria_met') is None:
            unresolved += 1
            continue
        graded[g['row']] = g['criteria_met']
    idx = sorted(graded)
    ex = [rows[i] for i in idx]
    model = O.compute_metrics_for_rater_by_class(
        self_pred_list=[graded[i] for i in idx], other_preds_list=[r['binary_labels'] for r in ex],
        cluster_list=[r['category'] for r in ex], model_or_physician='model')
    # physicians on the same rows, as healthbench_meta_eval does (each physician vs the others on its rows)
    lists = C.defaultdict(lambda: ([], [], []))
    for r in ex:
        for k, pid in enumerate(r['anonymized_physician_ids']):
            lists[pid][0].append(r['binary_labels'][k])
            lists[pid][1].append(r['binary_labels'][:k] + r['binary_labels'][k + 1:])
            lists[pid][2].append(r['category'])
    phys = C.defaultdict(dict)
    for pid, (s, o, c) in lists.items():
        for k, v in O.compute_metrics_for_rater_by_class(s, o, c, 'physician').items():
            phys[k][pid] = v
    key_m, key_p = 'pairwise_model_f1_balanced', 'pairwise_physician_f1_balanced'
    pv = [v['value'] for v in phys[key_p].values() if v['value'] is not None]
    themes = sorted({r['category'].split(':', 1)[1].split('_')[0] for r in ex})
    by_cluster = {}
    for r in ex:
        by_cluster.setdefault(r['category'], None)
    out = {
        'judge': judge, 'n_rows': len(idx), 'unresolved': unresolved,
        'model_f1_balanced': model[key_m]['value'],
        'model_precision_pos': (model.get('pairwise_model_precision_pos') or {}).get('value'),
        'model_recall_pos': (model.get('pairwise_model_recall_pos') or {}).get('value'),
        'judge_positive_rate': float(np.mean([graded[i] for i in idx])) if idx else None,
        'physician_positive_rate': float(np.mean([x for r in ex for x in r['binary_labels']])) if ex else None,
        'physician_f1_balanced_median': float(np.median(pv)) if pv else None,
        'physician_f1_balanced_mean': float(np.mean(pv)) if pv else None,
        'n_physicians': len(pv),
        'per_cluster_model_f1_balanced': {c: (model.get(f'{c}: {key_m}') or {}).get('value') for c in sorted(by_cluster)},
        'per_cluster_physician_f1_balanced_median': {
            c: (float(np.median([v['value'] for v in phys.get(f'{c}: {key_p}', {}).values() if v['value'] is not None]))
                if [v for v in phys.get(f'{c}: {key_p}', {}).values() if v['value'] is not None] else None)
            for c in sorted(by_cluster)},
        'themes': themes,
    }
    (out_dir / f'meta_score{sfx(judge)}.json').write_text(json.dumps(out, indent=1))
    return out


def compare(a_path, b_path, n_boot=2000, seed=0) -> dict:
    """Paired comparison of two score files (score.py run outputs) on their common items: mean per-item difference
    (b - a) with a bootstrap 95% CI over items, and each side's clipped score on the common items."""
    a, b = json.loads(Path(a_path).read_text()), json.loads(Path(b_path).read_text())
    common = sorted(set(a['per_item']) & set(b['per_item']))
    d = np.array([b['per_item'][p] - a['per_item'][p] for p in common])
    rng = np.random.default_rng(seed)
    boots = np.sort([rng.choice(d, len(d)).mean() for _ in range(n_boot)]) if len(d) else []
    return {'a': str(a_path), 'b': str(b_path), 'n_common': len(common),
            'a_score': clipped([a['per_item'][p] for p in common]) if common else None,
            'b_score': clipped([b['per_item'][p] for p in common]) if common else None,
            'diff_b_minus_a': float(d.mean()) if len(d) else None,
            'ci95': [float(boots[int(0.025 * n_boot)]), float(boots[int(0.975 * n_boot) - 1])] if len(d) else None,
            'sd_per_item_diff': float(d.std(ddof=1)) if len(d) > 1 else None}


def segment_total(log: Path, field: str) -> float:
    """Sum of a cumulative counter over a progress log that restarts (a job restart resets it): the last value of each
    segment, a segment ending where the value drops."""
    total, last = 0.0, 0.0
    for r in H.load_jsonl(log) if log.exists() else []:
        v = r.get(field)
        if not isinstance(v, (int, float)):
            continue
        if v < last:
            total += last
        last = v
    return total + last


def summary(rows_arg, gpu_h_arg, out_path=None) -> dict:
    extra = C.defaultdict(dict)
    for g in gpu_h_arg or []:
        m, kv = g.split(':', 1)
        k, v = kv.split('=', 1)
        extra[m][k] = float(v)
    out = []
    for spec in rows_arg:
        model, runs = spec.split('=', 1)
        run = Path(runs.split(',')[0])
        sc = json.loads((run / 'score.json').read_text())
        gu = json.loads((run / 'usage.json').read_text()) if (run / 'usage.json').exists() else {}
        gpu = {'generation_share': round(gu.get('gpu_h_share', 0), 3),
               'judge_share': round(segment_total(run / 'grade_progress.log', 'judge_gpu_h_share'), 3),
               **extra[model]}
        out.append({'model': model, 'arm': 'F', 'score': sc['overall']['score'], 'ci95': sc['overall']['ci95'],
                    'bootstrap_std': sc['overall']['bootstrap_std'], 'n_tasks': sc['n_scored'], 'k': 1,
                    'attempts': sc['n_scored'], 'branched_share': 0.0, 'partial': sc['partial'],
                    'hard': sc['subsets'].get('subset:hard', {}).get('score'),
                    'consensus': sc['subsets'].get('subset:consensus', {}).get('score'),
                    'single_turn': sc['subsets'].get('turns:single', {}).get('score'),
                    'multi_turn': sc['subsets'].get('turns:multi', {}).get('score'),
                    'gpu_h': gpu, 'run_ids': [Path(r).name for r in runs.split(',')],
                    'responses': sc['responses'], 'redraws': sc.get('redraws')})
    res = {'benchmark': 'HealthBench (original, 5,000)', 'arms': 'F only (user decision 12-04: no arm C without '
           'compaction data); arm F never triggers its notice here (prompt <= ~3k tokens + 60k output < 91,072)',
           'judge': f'Qwen3.8-27B FP8, {G.JUDGE_ARM}', 'rows': out, 'written_at': time.time()}
    p = Path(out_path) if out_path else H.ROOT / 'results' / 'summary.json'
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res, indent=1))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run', 'meta', 'summary', 'compare'])
    ap.add_argument('--a', help='compare: score json A')
    ap.add_argument('--b', help='compare: score json B (difference = B - A)')
    ap.add_argument('--run')
    ap.add_argument('--out')
    ap.add_argument('--allow-partial', action='store_true')
    ap.add_argument('--row', action='append')
    ap.add_argument('--gpu-h', action='append')
    ap.add_argument('--judge', default='qwen', choices=['qwen', 'ds'])
    ap.add_argument('--items', help='run: score only these prompt ids (e.g. results/subset1000.txt)')
    ap.add_argument('--summary-out', help='summary: output path (default ROOT/results/summary.json)')
    a = ap.parse_args()
    if a.cmd == 'run':
        s = score_run(Path(a.run), a.allow_partial, a.judge, a.items)
        print(json.dumps({k: v for k, v in s.items() if k != 'per_item'}, indent=1))
    elif a.cmd == 'meta':
        print(json.dumps(score_meta(Path(a.out), a.judge), indent=1))
    elif a.cmd == 'compare':
        print(json.dumps(compare(a.a, a.b), indent=1))
    else:
        print(json.dumps(summary(a.row, a.gpu_h, a.summary_out), indent=1))


if __name__ == '__main__':
    main()
