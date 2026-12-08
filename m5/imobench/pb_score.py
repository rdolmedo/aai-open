"""IMO-ProofBench scoring for ev2: attempt records (m5/imobench/eval_gen.py = gen_flat.generate() records) -> judge
(pb_judge.py, the shared Qwen3.8 pool) -> results/summary.json rows.

Score = mean over the 60 problems of the mean points/7 over that problem's attempts (Marin #11967: points over 7), on
the 0-100 scale. The graded answer is gen_flat's `final_content` of the record (the first finishing attempt that ended
naturally, else the last: the synth protocol). Sensitivity: the first finishing attempt only (`score_attempt1`; it
differs only where finishing attempt 1 did not end naturally, which needs one more judge call per such record).
CIs (95%): `ci95` = fixed-task (the 60 problems fixed, within-problem sampling variance: sqrt(sum_i s_i^2 / k_i) / n;
the campaign convention, ops/v03_ci.py); `ci95_problem` = problems resampled (2,000 draws, seed 0), for reference.
A record whose judging failed (points null after retries) is excluded and counted (`judge_failures`); it is re-judged
on the next run. A run with > 2% judge failures is flagged invalid.

  python3 -I pb_score.py grade --attempts RUN/attempts.jsonl [...] --out RUN/grades.jsonl [--conc 256]
  python3 -I pb_score.py summary --attempts ... --grades RUN/grades.jsonl [...] --model M --arm F --run-id ID
      [--gpu-h JSON] --summary /data/aai/evals2/imopb/results/summary.json
"""
import argparse
import asyncio
import collections
import csv
import json
import math
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
from m5.ds.gen_flat import final_content  # noqa: E402
import pb_judge  # noqa: E402

PROOFBENCH = '/data/aai/aa_evals/data/imobench/raw_20261203/proofbench_v2.csv'
PROOFBENCH_SHA256 = 'aa8b813dbd4068137e3d165e5da228f6e0e1cc85a91c37883e1791b954e43af0'


def problems(path=PROOFBENCH):
    return {x['Problem ID']: x for x in csv.DictReader(open(path, newline=''))}


def load_attempts(paths):
    """Records by id (the first copy wins, as records.py keeps it); only imo_proof rows."""
    out = {}
    for p in paths:
        for line in open(p):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get('arm', 'imo_proof') == 'imo_proof' or r.get('suite') == 'imo_proof':
                out.setdefault(r['id'], r)
    return out


def attempt1_content(rec):
    """The first finishing attempt's last assistant content (None when the record was not cut, or attempt 1 is the
    chosen one: then it equals final_content)."""
    if not rec.get('cut') or rec.get('chosen', 0) == 0:
        return None
    a = rec['finishing'][0]
    return next((m.get('content') or '' for m in reversed(a['messages']) if m['role'] == 'assistant'), '')


def judge_rows(recs, probs):
    rows = []
    for rid, r in recs.items():
        p = probs[r['source_record']]
        base = {'problem_id': r['source_record'], 'problem': p['Problem'], 'solution': p['Solution'], 'guidelines': p['Grading guidelines']}
        rows.append({'id': rid, **base, 'candidate': final_content(r)})
        a1 = attempt1_content(r)
        if a1 is not None:
            rows.append({'id': rid + '@a1', **base, 'candidate': a1})
    return rows


def load_grades(paths):
    g = {}
    for p in paths:
        for line in open(p):
            x = json.loads(line)
            if x.get('points') is not None or x['id'] not in g:
                g[x['id']] = x
    return g


def stats(per_problem, draws=2000, seed=0):
    """per_problem: {pid: [scores in 0..1]} -> score, fixed-task CI, problem-resampled CI (0-100 scale)."""
    pids = sorted(p for p, v in per_problem.items() if v)
    n = len(pids)
    means = {p: sum(per_problem[p]) / len(per_problem[p]) for p in pids}
    score = sum(means.values()) / n
    var_sum = 0.0
    for p in pids:
        v, k = per_problem[p], len(per_problem[p])
        if k > 1:
            m = means[p]
            var_sum += sum((x - m) ** 2 for x in v) / (k - 1) / k
    se_fixed = math.sqrt(var_sum) / n
    rng = random.Random(seed)
    boot = sorted(sum(means[rng.choice(pids)] for _ in pids) / n for _ in range(draws))
    return {'score': 100 * score, 'ci95': [100 * (score - 1.96 * se_fixed), 100 * (score + 1.96 * se_fixed)],
            'se_fixed': 100 * se_fixed, 'ci95_problem': [100 * boot[int(0.025 * draws)], 100 * boot[int(0.975 * draws) - 1]],
            'n_tasks': n}


def summarize(recs, grades, probs):
    per, per_a1 = collections.defaultdict(list), collections.defaultdict(list)
    failed, no_answer, cut, natural_first = 0, 0, 0, 0
    for rid, r in recs.items():
        g = grades.get(rid)
        if g is None or g.get('points') is None:
            failed += 1
            continue
        s = g['points'] / 7
        per[r['source_record']].append(s)
        no_answer += bool(g.get('no_answer'))
        cut += bool(r.get('cut'))
        a1 = grades.get(rid + '@a1')
        if attempt1_content(r) is None:
            per_a1[r['source_record']].append(s)
        elif a1 is not None and a1.get('points') is not None:
            per_a1[r['source_record']].append(a1['points'] / 7)
        natural_first += bool(r.get('cut') and r.get('chosen', 0) == 0 and r['finishing'][0].get('natural'))
    graded = sum(len(v) for v in per.values())
    ks = collections.Counter(len(v) for v in per.values())
    out = {**stats(per), 'attempts': len(recs), 'graded': graded, 'judge_failures': failed,
           'k': max(ks) if ks else 0, 'k_hist': dict(sorted(ks.items())), 'no_answer': no_answer,
           'share_cut_at_warning': cut / graded if graded else None,
           'cut_finished_on_attempt1': natural_first, 'valid': failed <= 0.02 * max(1, len(recs))}
    if per_a1 and sum(len(v) for v in per_a1.values()) == graded:
        out['score_attempt1'] = stats(per_a1)['score']
    groups = {}
    for name, key in (('subset', lambda p: p.split('-')[1]), ('level', lambda p: probs[p]['Level']),
                      ('category', lambda p: probs[p]['Category'])):
        sub = collections.defaultdict(dict)
        for p, v in per.items():
            sub[key(p)][p] = v
        groups[name] = {g: {k2: round(v2, 3) if isinstance(v2, float) else v2 for k2, v2 in stats(d).items()
                            if k2 in ('score', 'ci95', 'n_tasks')} for g, d in sorted(sub.items())}
    out['groups'] = groups
    return out


def merge_summary(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = json.loads(path.read_text()) if path.exists() else {'benchmark': 'IMO-ProofBench', 'rows': []}
    doc['rows'] = [r for r in doc['rows'] if (r['model'], r['arm']) != (row['model'], row['arm'])] + [row]
    doc['rows'].sort(key=lambda r: (r['model'], r['arm']))
    doc.update(updated_at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), dataset='proofbench_v2.csv',
               dataset_sha256=PROOFBENCH_SHA256, metric='mean points/7 (0-100)',
               judge={'model': 'Qwen3.8-27B', 'arm': pb_judge.ARM,
                      'teacher': 'qwen38-27b-eval-h100 (every pool member that served; same FP8 checkpoint, template '
                                 'and sampling as qwen38-27b-eval-fast)',
                      'prompt': 'IMO-Bench B.5 ProofAutoGrader (Marin #11967 text)', 'candidate': 'final content only'})
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(doc, indent=1))
    tmp.replace(path)
    return doc


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    g = sp.add_parser('grade')
    g.add_argument('--attempts', nargs='+', required=True)
    g.add_argument('--out', required=True)
    g.add_argument('--judge', choices=sorted(pb_judge.JUDGES), default='qwen')
    g.add_argument('--pool', default='')
    g.add_argument('--conc', type=int, default=256)
    s = sp.add_parser('summary')
    s.add_argument('--attempts', nargs='+', required=True)
    s.add_argument('--grades', nargs='+', required=True)
    s.add_argument('--model', required=True)
    s.add_argument('--arm', default='F')
    s.add_argument('--run-id', nargs='+', required=True)
    s.add_argument('--gpu-h', default='', help='JSON {"gpu_h": x, "gpu": "B200|H100", "basis": "..."}')
    s.add_argument('--summary', required=True)
    a = ap.parse_args()
    probs = problems()
    recs = load_attempts(a.attempts)
    if a.cmd == 'grade':
        asyncio.run(pb_judge.grade(judge_rows(recs, probs), a.out, judge=a.judge, pool=a.pool or None, conc=a.conc,
                                   client='imopb'))
        return
    # arm F only (user 12-04: no arm C for IMO-PB), so no attempt branches
    row = {'model': a.model, 'arm': a.arm, **summarize(recs, load_grades(a.grades), probs), 'run_ids': a.run_id,
           'share_branched': 0.0}
    if a.gpu_h:
        row.update(json.loads(Path(a.gpu_h).read_text()))
    merge_summary(a.summary, row)
    print(json.dumps({k: v for k, v in row.items() if k != 'groups'}, indent=1))


if __name__ == '__main__':
    main()
