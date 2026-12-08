"""Score PaperBench Code-Dev runs: per model and arm, the replication score with CIs, share branched, tokens and GPU-h.

  python3 -m aa_evals.paperbench.score --pair deepseek:<arm F root>:<arm C root> [--pair lightning:...:...] \
      --grades /data/aai/evals2/paperb/grades [--pass 0] [--retest-pass 1] \
      [--ds-meter /data/aai/evals2/paperb/ops/pool-meter] [--engine lightning:<meter.jsonl>:<job id>[,<job id>]] \
      [--supplement deepseek:<F root>:<C root>[:pbtest-pinn=0>1]] [--server-log super:ev2-super] \
      --out /data/aai/evals2/paperb/results/summary.json [--md table.md]

Supplements (12-05): a model's slots can come from several campaign pairs. A supplement pair adds a task the production
pair lacks (Robust CLIP, restored to the frozen set) or re-runs production slots that an infra failure left without a
canonical attempt (TASK=A>B scores its attempt A as slot B). A slot canonical in two pairs is an error. Grades, branch
reports, tokens and run ids are merged per slot.

Score. An attempt's score is the official Code-Dev replication score of its graded tree (weighted mean of 0/1 leaves,
grade.py). A paper's score is the mean over its k attempts. The benchmark score is the unweighted mean over papers, as
the official PaperBench averages replication scores over papers. An attempt without a grade makes the row incomplete:
its score is then over the graded attempts only, and it says so.

CIs (D3: fixed-task headline + paper bootstrap):
- fixed-task: the papers are fixed and attempt sampling (agent + judge) is the only noise. SE = sqrt(sum_p s_p^2 / k_p)
  / P, with s_p^2 the unbiased within-paper variance; 95% = +-1.96 SE. A within-paper attempt bootstrap is reported as a
  check; it reads low at small k.
- paper bootstrap (secondary): papers resampled with replacement (10,000 draws, percentile). It answers "papers like
  these".
- C - F per model: paired per (paper, attempt), with the same fixed-task SE. Shared attempts are identical (difference 0).

Arm C state risk (coordinator 12-05): the headline uses synth.branch's report-time reclassification of forced
substitutions (main >= dfb565ed, #745, outcome-blind); slot_rows.as_replayed is the replay-time classification
(sensitivity).

Arm C slots (coordinator ruling 12-04, ev2-tb21 exact-context replay): only valid slots are arm-C samples, i.e. shared
(arm F ended before the branch point) or a replay that reached the branch with arm F's exact context. A replay that
diverged and went on live is not. The arm C score is over the headline slots (valid, no state risk), and C - F is
paired on them. Sensitivity (valid, state risk included) and all-slot scores are reported alongside.

Redrawn censored attempts (coordinator rule 12-05 15:00): every row reports censoring.redrawn_after_kill, the
slots whose first draw died after the agent started and was redrawn (any cause, synth infra retries included), and if
any, the redrawn slots' score vs the rest and bound_pp (each such slot scored like completed longer draws of its paper).
A draw that failed before any model request is counted as pre_agent_retries, not censored.

Test-retest (--retest-pass): over attempts graded in both passes, report the mean |diff|, the judge SD per attempt
(SD(diff) / sqrt 2), the correlation, and the judge's share of the within-paper variance.

GPU-h, all by token share (aa_evals.paperbench.meter):
- DeepSeek (ds pool): server GPU-h x our share of the generated tokens, from pool_gate's meter (<ds-meter>/<server>.jsonl).
- Lightning (own engine): engine job hours x GPUs x our share of the engine's lifetime generated tokens (from its
  meter's last sample; the engine is shared with imoab's backfill and our other campaigns).
- Super / Qwen4 (ev2-imoab's servers, --server-log): the servers' own cumulative counter log
  (<registry>/<name>/prompt-sources.<job>.jsonl, every 5 min since launch): server GPU-h over our campaigns' window
  (first attempt start to last end) x our share of the tokens generated in it.
- judge: pool GPU-h per generated token over the grading window (grades/_meter) x this arm's judge completion tokens.
Per arm, "actual" charges arm F with the shared prefix and arm C with its live suffix only (it replays the prefix
without inference, and its shared attempts reuse arm F's grade). "standalone" is what arm C would cost run alone:
prefix included, and its shared attempts' judge tokens included.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import random
import statistics
import subprocess
import time
from collections import defaultdict
from pathlib import Path

from aa_evals.paperbench import meter

REGISTRY = Path('/data/aai/tbench/tasksynth/serving')
SERVER_INFO = Path('/data/aai/evals2/paperb/ops/servers.json')   # job.json snapshots (registry dirs can go)
SEED = 20261204


def read(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def campaign_id(root) -> str:
    return read(Path(root) / 'ops' / 'campaign.json')['id']


# ------------------------------------------------------------------ scores
def arm_rows(root, grades: Path, pass_index: int, source_root=None) -> list[dict]:
    """One row per (task, attempt) of the campaign's eval manifest, with its grade (None if not graded yet)."""
    man = read(Path(root) / 'eval' / 'manifest.json', {})
    camp = campaign_id(root)
    src = campaign_id(source_root) if source_root else None
    rows = []
    for r in man.get('records', []):
        shared = bool(r.get('shared_from'))
        gcamp = src if shared else camp
        g = read(grades / gcamp / f'pass{pass_index}' / f'{r["task"]}__a{r["attempt"]}.json') if gcamp else None
        if g is not None and r.get('canonical_id') and g.get('uid') != r['canonical_id']:
            g = None    # a grade of another generation (re-run after an infra failure): not this attempt's
        rows.append({'task': r['task'], 'attempt': r['attempt'], 'uid': r.get('canonical_id'), 'camp': gcamp,
                     'resolved': bool(r.get('resolved')), 'shared': shared, 'grade': g,
                     'score': None if g is None else float(g['score'])})
    return rows


PRE_AGENT = ('PreAgentFailure', 'NoModelRequest')


def redraws(root, amap=None) -> list[dict]:
    """Slots whose canonical draw is a retry (coordinator rule 12-05 15:00, redrawn censored attempts). kind
    'killed_mid_run': an earlier draw of the slot died after the agent started (worker loss/EIO, kill, 503s): the
    redraw is unconditional while in-flight draws skew long, so it biases toward short attempts. kind 'pre_agent': the
    earlier draw failed before any model request (no length information; not censored)."""
    amap = amap or {}
    out = []
    for r in (read(Path(root) / 'eval' / 'manifest.json', {}) or {}).get('records', []):
        gens = sorted(r.get('generations') or [], key=lambda g: g.get('retry', 0))
        if len(gens) < 2:
            continue
        first = gens[0]
        cause = str(first.get('infrastructure_failure') or first.get('exception_type') or first.get('status'))
        pre = first.get('model_requests') is False or any(x in cause for x in PRE_AGENT)
        ran = None
        if first.get('assigned_at') is not None and first.get('finished_at') is not None:
            ran = first['finished_at'] - first['assigned_at']
        out.append({'task': r['task'], 'attempt': amap.get((r['task'], r['attempt']), r['attempt']), 'cause': cause,
                    'kind': 'pre_agent' if pre else 'killed_mid_run', 'killed_after_s': ran, 'draws': len(gens)})
    return out


def draw_seconds(root) -> dict:
    """(task, attempt) -> seconds of the canonical draw (assigned to finished)."""
    out = {}
    for r in (read(Path(root) / 'eval' / 'manifest.json', {}) or {}).get('records', []):
        for g in r.get('generations') or []:
            if (g.get('id') == r.get('canonical_id') and g.get('assigned_at') is not None
                    and g.get('finished_at') is not None):
                out[(r['task'], r['attempt'])] = g['finished_at'] - g['assigned_at']
    return out


def censoring(rows, redrawn: list[dict], seconds: dict) -> dict:
    """redrawn_after_kill and its sensitivity: the redrawn slots' mean score vs the rest, and a bound where each
    killed slot scores like the completed draws of its paper that ran longer than it had run when killed (all of the
    row's such draws if its paper has none). bound_pp = row score with those substitutions minus the row score."""
    killed = {(x['task'], x['attempt']): x for x in redrawn if x['kind'] == 'killed_mid_run'}
    out = {'redrawn_after_kill': len(killed), 'pre_agent_retries': sum(x['kind'] == 'pre_agent' for x in redrawn),
           'slots': redrawn}
    if not killed:
        return out
    graded = [r for r in rows if r['score'] is not None]
    red = [r['score'] for r in graded if (r['task'], r['attempt']) in killed]
    rest = [r['score'] for r in graded if (r['task'], r['attempt']) not in killed]
    out.update(redrawn_mean=statistics.fmean(red) if red else None, rest_mean=statistics.fmean(rest) if rest else None)
    subst = []
    for r in graded:
        key = (r['task'], r['attempt'])
        if key not in killed:
            subst.append(r)
            continue
        t_kill = killed[key]['killed_after_s'] or 0
        longer = [x for x in graded if (x['task'], x['attempt']) not in killed and (seconds.get((x['task'], x['attempt']))
                                                                                    or 0) > t_kill]
        same = [x['score'] for x in longer if x['task'] == r['task']]
        pool = same or [x['score'] for x in longer]
        subst.append({**r, 'score': statistics.fmean(pool) if pool else r['score']})
    base, bound = fixed_task(per_paper(graded))['mean'], fixed_task(per_paper(subst))['mean']
    out['bound_score'] = bound
    out['bound_pp'] = None if base is None or bound is None else 100 * (bound - base)
    return out


def per_paper(rows) -> dict[str, list[float]]:
    out = defaultdict(list)
    for r in rows:
        if r['score'] is not None:
            out[r['task']].append(r['score'])
    return dict(out)


def fixed_task(papers: dict[str, list[float]]) -> dict:
    """Mean over papers of within-paper means; fixed-task SE (analytic) + attempt-bootstrap CI."""
    if not papers:
        return {'mean': None}
    means = {p: statistics.fmean(v) for p, v in papers.items()}
    P = len(papers)
    pooled = [statistics.variance(v) for v in papers.values() if len(v) > 1]
    pooled_var = statistics.fmean(pooled) if pooled else None
    var_sum = 0.0
    for v in papers.values():
        s2 = statistics.variance(v) if len(v) > 1 else pooled_var
        if s2 is None:
            var_sum = None
            break
        var_sum += s2 / len(v)
    mean = statistics.fmean(means.values())
    se = None if var_sum is None else math.sqrt(var_sum) / P
    rng = random.Random(SEED)
    boot = sorted(statistics.fmean(statistics.fmean(rng.choices(v, k=len(v))) for v in papers.values())
                  for _ in range(10000))
    return {'mean': mean, 'se_fixed_task': se,
            'ci95_fixed_task': None if se is None else [mean - 1.96 * se, mean + 1.96 * se],
            'ci95_attempt_bootstrap': [boot[249], boot[9749]]}


def paper_bootstrap(papers: dict[str, list[float]]) -> list[float] | None:
    if len(papers) < 2:
        return None
    means = [statistics.fmean(v) for v in papers.values()]
    rng = random.Random(SEED + 1)
    boot = sorted(statistics.fmean(rng.choices(means, k=len(means))) for _ in range(10000))
    return [boot[249], boot[9749]]


def paired_diff(rows_f, rows_c) -> dict:
    f = {(r['task'], r['attempt']): r['score'] for r in rows_f}
    papers = defaultdict(list)
    for r in rows_c:
        a = f.get((r['task'], r['attempt']))
        if a is not None and r['score'] is not None:
            papers[r['task']].append(r['score'] - a)
    out = fixed_task(dict(papers))
    out['pairs'] = sum(len(v) for v in papers.values())
    out['ci95_paper_bootstrap'] = paper_bootstrap(dict(papers))
    return out


def retest(rows, grades: Path, camp: str, pass_b: int) -> dict:
    pairs = []
    for r in rows:
        if r['shared'] or r['score'] is None:
            continue
        # a supplement's row keeps its own campaign and attempt index for grade files (remap())
        g = read(grades / (r.get('camp') or camp) / f'pass{pass_b}'
                 / f'{r["task"]}__a{r.get("source_attempt", r["attempt"])}.json')
        if g is not None and g.get('uid') == r['uid']:
            pairs.append((r['task'], r['score'], float(g['score'])))
    return pairs


def retest_summary(pairs, within_var: float | None) -> dict:
    if len(pairs) < 2:
        return {'n': len(pairs)}
    d = [b - a for _, a, b in pairs]
    sd_diff = statistics.stdev(d)
    judge_sd = sd_diff / math.sqrt(2)
    a, b = [x for _, x, _ in pairs], [y for _, _, y in pairs]
    return {'n': len(pairs), 'mean_abs_diff': statistics.fmean(abs(x) for x in d), 'mean_diff': statistics.fmean(d),
            'judge_sd_per_attempt': judge_sd, 'pearson': statistics.correlation(a, b) if len(set(a)) > 1 else None,
            'judge_share_of_within_paper_var': (judge_sd ** 2 / within_var) if within_var else None}


# ------------------------------------------------------------------ tokens
def f_tokens(arm_f) -> dict:
    """Arm F's served tokens from its branch-record outcomes (prefix + suffix), as synth.branch.report counts them,
    for an F-only row: {'prompt', 'completion'}."""
    from synth import branch
    m = read(Path(arm_f) / 'eval' / 'manifest.json', {}) or {}
    total = {'prompt': 0, 'completion': 0}
    for task in m.get('tasks') or []:
        for att in range(int(m.get('attempts_per_task') or 0)):
            o = branch.read_outcome(Path(arm_f), task, att, True) or {}
            for kind in total:
                total[kind] += int(o.get(f'prefix_{kind}_tokens') or 0) + int(o.get(f'suffix_{kind}_tokens') or 0)
    return total


def contrast(row_a: dict, row_b: dict) -> dict:
    """B - A between two models' rows, paired by paper: the mean over common papers of the within-paper mean
    difference. Attempt indices are not shared randomness across models, so attempts are not paired. Fixed-task SE
    (both rows' within-paper variances), and a paper bootstrap CI."""
    pa = {p: v['scores'] for p, v in row_a['per_paper'].items()}
    pb = {p: v['scores'] for p, v in row_b['per_paper'].items()}
    common = sorted(set(pa) & set(pb))
    if not common:
        return {'papers': 0, 'mean': None}
    fa, fb = fixed_task({p: pa[p] for p in common}), fixed_task({p: pb[p] for p in common})
    mean = fb['mean'] - fa['mean']
    se = None if fa.get('se_fixed_task') is None or fb.get('se_fixed_task') is None else \
        math.sqrt(fa['se_fixed_task'] ** 2 + fb['se_fixed_task'] ** 2)
    diffs = [statistics.fmean(pb[p]) - statistics.fmean(pa[p]) for p in common]
    rng = random.Random(SEED + 2)
    boot = sorted(statistics.fmean(rng.choices(diffs, k=len(diffs))) for _ in range(10000)) if len(diffs) > 1 else None
    return {'a': f"{row_a['model']} {row_a['arm']}", 'b': f"{row_b['model']} {row_b['arm']}", 'papers': len(common),
            'mean': mean, 'se_fixed_task': se, 'ci95_fixed_task': None if se is None else [mean - 1.96 * se,
                                                                                          mean + 1.96 * se],
            'ci95_paper_bootstrap': [boot[249], boot[9749]] if boot else None,
            'papers_b_better': sum(d > 0 for d in diffs), 'papers_a_better': sum(d < 0 for d in diffs)}


def branch_report(arm_f, arm_c) -> dict | None:
    try:
        from synth import branch
    except ImportError:   # synth.branch arrives with ev2-tb21's PR
        return None
    return branch.report(Path(arm_f), Path(arm_c))


def report_slots(report: dict | None) -> list[dict]:
    """Per-slot rows of synth.branch's report: 'slots' since ev2-tb21 3ff52bd3 ('rows' became the paired
    headline/sensitivity/all summary), a list under 'rows' before."""
    if not report:
        return []
    if isinstance(report.get('slots'), list):
        return report['slots']
    return report['rows'] if isinstance(report.get('rows'), list) else []


def slot_flags(report: dict | None) -> dict:
    """{(task, attempt): {'valid', 'state_risk'}} for arm C (coordinator ruling 12-04, ev2-tb21 exact-context
    replay): a slot is a valid arm-C sample if it is shared (arm F ended before the branch point) or its replay
    reached the branch with arm F's exact context. A replay that diverged and went on live is not valid. state_risk:
    a forced substitution on a call that may have changed the sandbox (sensitivity row only). Reports from before
    3ff52bd3 have no 'valid' field: it is derived the same way."""
    out = {}
    for r in report_slots(report):
        valid = r.get('valid')
        if valid is None:
            valid = bool(r.get('shared')) or (bool(r.get('branched')) and r.get('replay_state') == 'branched')
        out[(r['task'], r['attempt'])] = {'valid': bool(valid), 'state_risk': bool(r.get('state_risk')),
                                          'state_risk_at_replay': bool(r.get('state_risk_at_replay',
                                                                             r.get('state_risk'))),
                                          'invalid_cause': None if valid else invalid_cause(r)}
    return out


def record_damage(arm_f, task: str, attempt: int) -> dict | None:
    """tools/record_check.py's finding on arm F's branch record of a slot (None: readable, or no record)."""
    from aa_evals.paperbench.tools.record_check import check
    record = Path(arm_f) / 'eval' / 'branch' / f'{task}__a{attempt}'
    try:
        return check(record) if record.is_dir() else None
    except OSError as error:
        return {'record': record.name, 'error': repr(error)[:200]}


def upstream_gaps(flags: dict) -> list[dict]:
    """Arm-C slots that arm F could not support (coordinator 12-05: listed as upstream gaps, out of the headline):
    an unreadable arm-F outcome, or a replay that ended before the branch point on a damaged arm-F record."""
    out = []
    for (task, att), f in sorted(flags.items()):
        if f['valid']:
            continue
        if f['invalid_cause'] == 'upstream' or (f['invalid_cause'] == 'ended_in_replay' and f.get('record_damage')):
            out.append({'task': task, 'attempt': att, 'source': f.get('source'), 'cause': f['invalid_cause'],
                        'record_damage': f.get('record_damage')})
    return out


def invalid_cause(slot: dict) -> str:
    """Why an arm-C slot is not a valid sample: 'diverged' (structural mismatch, went on live), 'upstream'
    (arm F's outcome or record unreadable), 'ended_in_replay' (the attempt ended before the branch point: the replay
    guard failed, e.g. on a damaged arm-F record, 12-05 DeepSeek), or 'other'."""
    if slot.get('upstream_invalid'):
        return 'upstream'
    state = slot.get('replay_state')
    if state == 'diverged':
        return 'diverged'
    if state in ('replaying', None) and slot.get('branched'):
        return 'ended_in_replay'
    return 'other'


def generated_tokens(report: dict | None) -> dict:
    """{'F': actual, 'C': actual (live suffix), 'C_standalone'} completion tokens from synth.branch's report."""
    if not report:
        return {}
    tf, tc = report['arms']['F']['tokens'], report['arms']['C']['tokens']
    live = tc.get('live_completion', 0)
    shared = sum(1 for r in report_slots(report) if not r.get('branched'))
    # arm C's tokens for shared attempts and for the replayed prefix were generated by arm F
    return {'F': tf.get('completion', 0), 'C': live, 'C_standalone': tc.get('completion', 0), 'shared_attempts': shared}


def judge_tokens(rows, own_only: bool) -> float:
    return sum(((r['grade'] or {}).get('tokens') or {}).get('completion', 0) for r in rows
               if r['grade'] and not (own_only and r['shared']))


# ------------------------------------------------------------------ GPU-h
def server_info(name: str) -> dict:
    snap = read(SERVER_INFO, {})
    job = read(REGISTRY / name / 'job.json') or snap.get(name)
    if job is None:
        raise SystemExit(f'no job.json for server {name}: add it to {SERVER_INFO}')
    if name not in snap:
        snap[name] = {k: job.get(k) for k in ('job_id', 'gpus', 'cuda_cap', 'teacher')}
        tmp = SERVER_INFO.with_suffix('.tmp')
        tmp.write_text(json.dumps(snap, indent=1))
        tmp.replace(SERVER_INFO)
    return job


def ds_rows(meter_dir: Path) -> list[dict]:
    rows = []
    for p in sorted(Path(meter_dir).glob('*.jsonl')):
        info = server_info(p.stem)
        for r in meter.read_jsonl(p):
            rows.append({**r, 'job_id': info.get('job_id'), 'gpus': info['gpus'], 'cuda_cap': str(info['cuda_cap'])})
    return rows


def job_hours(job_ids: list[str]) -> float:
    """Wall hours of condor jobs (finished: history; running: now - start)."""
    total = 0.0
    for j in job_ids:
        cid = j.split('.')[0]
        out = subprocess.run(['condor_q', cid, '-af', 'JobCurrentStartDate', 'JobStatus'], capture_output=True,
                             text=True).stdout.split()
        if out and out[1] == '2':
            total += (time.time() - float(out[0])) / 3600
            continue
        out = subprocess.run(['condor_history', cid, '-limit', '1', '-af', 'RemoteWallClockTime'], capture_output=True,
                             text=True).stdout.split()
        total += float(out[0]) / 3600 if out else 0.0
    return total


def engine_gpu_h(meter_path, job_ids, our_tokens: float) -> dict:
    rows = [r for r in meter.read_jsonl(meter_path) if 'gen_tokens' in r]
    if not rows:
        return {'gpu_h': None}
    by_job = defaultdict(float)
    for r in rows:   # the counter starts at 0 per job: its last value is the job's lifetime total
        by_job[r.get('job_id')] = max(by_job[r.get('job_id')], r['gen_tokens'])
    gpus = rows[-1]['gpus']
    hours = job_hours(job_ids)
    total = sum(by_job.values())
    share = min(1.0, our_tokens / total) if total else None
    return {'gpu_h': None if share is None else hours * gpus * share, 'engine_gpu_h': hours * gpus,
            'engine_gen_tokens': total, 'our_gen_tokens': our_tokens, 'share': share,
            'gpu_type': meter.GPU_TYPE.get(str(rows[-1]['cuda_cap']), rows[-1]['cuda_cap'])}


def judge_gpu_h(grades: Path, tokens: float) -> dict:
    rows = meter.read_jsonl(sorted((grades / '_meter').glob('judge.*.jsonl')))
    return meter.gpu_hours(rows, tokens)


def server_log_rows(names: list[str]) -> list[dict]:
    """Meter rows from serve_teacher's own counter log (<registry>/<name>/prompt-sources.<job>.jsonl, cumulative
    generation_tokens every 5 min since launch; ev2-imoab's servers): {t, url, job_id, gen_tokens, gpus, cuda_cap}."""
    rows = []
    for name in names:
        for path in sorted((REGISTRY / name).glob('prompt-sources.*.jsonl')):
            job = path.name[len('prompt-sources.'):-len('.jsonl')]
            info = server_info(name)
            for r in meter.read_jsonl(path):
                if 'generation_tokens' in r:
                    rows.append({'t': r['time'], 'url': name, 'job_id': job, 'gen_tokens': r['generation_tokens'],
                                 'gpus': info['gpus'], 'cuda_cap': str(info['cuda_cap'])})
    return rows


def campaign_window(roots) -> tuple[float | None, float | None]:
    """(first attempt start, last attempt end) over the campaigns' eval attempts."""
    t0 = t1 = None
    for root in roots:
        for d in (Path(root) / 'eval' / 'raw').glob('*'):
            start = read(d / 'worker-start.json', {}).get('time')
            end = read(d / 'worker-result.json', {}).get('finished_at')
            if start:
                t0 = start if t0 is None else min(t0, start)
            if end:
                t1 = end if t1 is None else max(t1, end)
    return t0, t1


def parse_supplement(text: str):
    """MODEL:F_ROOT:C_ROOT[:TASK=A>B,...] -> (model, f, c, {(task, A): B}): a supplement campaign pair (a task the
    production pair lacks, or a re-run of production slots left without a canonical attempt by an infra failure);
    TASK=A>B scores the supplement's attempt A as production attempt B. An empty C_ROOT (MODEL:F_ROOT::...) is an
    F-only supplement (12-06 Mochi rows)."""
    parts = text.split(':')
    model, f, c = parts[:3]
    c = c or None
    amap = {}
    for item in (parts[3].split(',') if len(parts) > 3 and parts[3] else []):
        task, ab = item.split('=')
        src, dst = ab.split('>')
        amap[(task, int(src))] = int(dst)
    return model, f, c, amap


def parse_infra_cut(text: str):
    """MODEL:TASK=A[,TASK=A...] -> [(model, task, A)]: production arm F slots whose canonical draw was cut by an
    infrastructure failure that synth scored as the agent's own outcome (12-06: a Lustre EIO on the worker host killed
    Pi mid-run; Harbor reports NonZeroAgentExitCodeError after model requests, which synth keeps). The draw leaves the
    headline (never scored 0), a supplement's re-run fills the slot, and it counts as redrawn_after_kill."""
    model, items = text.split(':', 1)
    out = []
    for item in items.split(','):
        task, att = item.split('=')
        out.append((model, task, int(att)))
    return out


def remap(rows, amap):
    return [{**r, 'attempt': amap.get((r['task'], r['attempt']), r['attempt']), 'source_attempt': r['attempt']}
            for r in rows]


def merge_rows(base, extra, what: str):
    """Supplement rows fill slots the production campaign lacks or left without a canonical attempt; a slot canonical
    in both is an error (the headline must not choose between two attempts)."""
    out = {(r['task'], r['attempt']): r for r in base}
    for r in extra:
        key = (r['task'], r['attempt'])
        if key in out and out[key]['uid'] is not None:
            raise ValueError(f'{what}: slot {key} is canonical in both the production and a supplement campaign')
        out[key] = r
    return sorted(out.values(), key=lambda r: (r['task'], r['attempt']))


# ------------------------------------------------------------------ main
def score_pair(model, arm_f, arm_c, a, engines) -> list[dict]:
    grades = Path(a.grades)
    parts = [(arm_f, arm_c, {})] + [(f, c, m) for mdl, f, c, m in (getattr(a, 'supplements', None) or [])
                                    if mdl == model]
    rf, rc, reps, flags, gen = [], [], [], {}, defaultdict(float)
    red = {'F': [], 'C': []}
    secs = {'F': {}, 'C': {}}
    for i, (pf, pc, amap) in enumerate(parts):
        for arm_, root_ in (('F', pf), ('C', pc)):
            if root_ is None:   # F-only row
                continue
            red[arm_] += redraws(root_, amap)
            secs[arm_].update({(t, amap.get((t, at), at)): v for (t, at), v in draw_seconds(root_).items()})
        f_rows = remap(arm_rows(pf, grades, a.pass_index), amap)
        if i == 0:   # operator-listed infra cuts of production slots (parse_infra_cut)
            cut = {(t, at) for mdl, t, at in (getattr(a, 'infra_cuts', None) or []) if mdl == model}
            for r in f_rows:
                key = (r['task'], r['attempt'])
                if key in cut and r['uid'] is not None:
                    red['F'].append({'task': key[0], 'attempt': key[1], 'cause': 'infra_cut (--infra-cut)',
                                     'kind': 'killed_mid_run', 'killed_after_s': secs['F'].get(key), 'draws': 2,
                                     'cut_uid': r['uid'], 'cut_score': r['score']})
                    r.update(uid=None, score=None, grade=None, infra_cut=True)
        rf = merge_rows(rf, f_rows, f'{model} F {campaign_id(pf)}')
        if pc is None:   # F-only row (e.g. 12-05 Mochi rows): arm F's tokens from its own branch-record outcomes
            tok_f = f_tokens(pf)
            gen['F'] += tok_f['completion']
            gen['F_prompt'] += tok_f['prompt']
            continue
        c_rows = remap(arm_rows(pc, grades, a.pass_index, source_root=pf), amap)
        rc = merge_rows(rc, c_rows, f'{model} C {campaign_id(pc)}')
        rep_i = branch_report(pf, pc)
        reps.append(rep_i)
        for (task, att), fl in slot_flags(rep_i).items():
            if fl['invalid_cause'] in ('ended_in_replay', 'upstream'):
                fl = {**fl, 'record_damage': record_damage(pf, task, att)}
            # a supplement's slot replaces the gap it fills
            flags[(task, amap.get((task, att), att))] = {**fl, 'source': campaign_id(pc), 'source_attempt': att}
        for key, v in generated_tokens(rep_i).items():
            gen[key] += v
    rep = reps[0] if reps and all(reps) else None
    gen = dict(gen)
    if rep and len(reps) > 1:   # share branched over every part's slots
        n = [len(report_slots(r)) for r in reps]
        share = sum(r['branching']['share_branched'] * k_ for r, k_ in zip(reps, n)) / max(1, sum(n))
        rep = {**rep, 'branching': {**rep['branching'], 'share_branched': share,
                                    'supplements': [r['branching'] for r in reps[1:]]}}
    k = int((read(Path(arm_f) / 'eval' / 'manifest.json', {}) or {}).get('attempts_per_task') or 0)
    rollout = {}
    server_logs = dict(getattr(a, 'server_logs', None) or {})
    if model in server_logs:   # shared servers of another worker: their counter log, over our campaigns' window
        rows = server_log_rows(server_logs[model])
        t0, t1 = campaign_window([r for p in parts for r in p[:2] if r])
        for arm in ('F', 'C', 'C_standalone'):
            rollout[arm] = meter.gpu_hours(rows, gen.get(arm, 0), t0, t1) if gen else {'gpu_h': None}
    elif model in engines:
        meter_path, jobs = engines[model]
        for arm in ('F', 'C', 'C_standalone'):
            rollout[arm] = engine_gpu_h(meter_path, jobs, gen.get(arm, 0)) if gen else {'gpu_h': None}
    elif a.ds_meter:
        rows = ds_rows(Path(a.ds_meter))
        for arm in ('F', 'C', 'C_standalone'):
            rollout[arm] = meter.gpu_hours(rows, gen.get(arm, 0)) if gen else {'gpu_h': None}
    out = []
    for arm, root, rows in (('F', arm_f, rf), ('C', arm_c, rc))[:1 if arm_c is None else 2]:
        papers = per_paper(rows)
        stats = fixed_task(papers)
        graded = [r for r in rows if r['score'] is not None]
        j_actual = judge_gpu_h(grades, judge_tokens(rows, own_only=(arm == 'C')))
        j_alone = judge_gpu_h(grades, judge_tokens(rows, own_only=False))
        r_actual = (rollout.get(arm) or {}).get('gpu_h')
        r_alone = (rollout.get('C_standalone' if arm == 'C' else 'F') or {}).get('gpu_h')
        total = None if r_actual is None or j_actual.get('gpu_h') is None else r_actual + j_actual['gpu_h']
        alone = None if r_alone is None or j_alone.get('gpu_h') is None else r_alone + j_alone['gpu_h']
        row = {'model': model, 'arm': arm, 'campaign': campaign_id(root), 'root': str(root),
               'score': stats['mean'], 'ci95': stats.get('ci95_fixed_task'), 'se': stats.get('se_fixed_task'),
               'ci95_attempt_bootstrap': stats.get('ci95_attempt_bootstrap'),
               'ci95_paper_bootstrap': paper_bootstrap(papers),
               'n_tasks': len({r['task'] for r in rows}), 'k': k, 'attempts': len(rows), 'graded': len(graded),
               'complete': bool(rows) and len(graded) == len(rows),
               'no_submission': sum(1 for r in graded if not r['grade'].get('submission_exists', True)),
               'invalid_leaf_share': (sum(r['grade'].get('num_invalid_leaf_nodes') or 0 for r in graded) /
                                      max(1, sum(r['grade'].get('num_leaf_nodes') or 0 for r in graded))),
               'share_branched': rep['branching']['share_branched'] if rep else None,
               'shared_attempts': sum(r['shared'] for r in rows) if arm == 'C' else None,
               'generated_tokens': {'actual': gen.get(arm), 'standalone': gen.get('C_standalone' if arm == 'C' else 'F')},
               'prompt_tokens': gen.get('F_prompt') if arm_c is None else None,   # F-only rows (served, prefix-cached included)
               'gpu_h': {'rollout': r_actual, 'judge': j_actual.get('gpu_h'), 'total': total,
                         'standalone_total': alone, 'rollout_detail': rollout.get(arm),
                         'judge_detail': {k2: v for k2, v in j_actual.items() if k2 != 'by_type'},
                         'judge_by_type': j_actual.get('by_type')},
               'run_ids': [campaign_id(p[0 if arm == 'F' else 1]) for p in parts],
               # graded slots whose manifest record has no canonical_id (12-06 mochi-6b pinn a2: a complete run whose
               # wire log an EIO damaged, so synth's export failed; graded with grade.py --all-generations)
               'graded_without_canonical': [f"{r['task']} a{r['attempt']}" for r in graded if r['uid'] is None],
               'censoring': censoring(rows, red[arm], secs[arm]),
               'per_paper': {p: {'mean': statistics.fmean(v), 'scores': v} for p, v in sorted(papers.items())}}
        if a.retest_pass is not None:
            pairs = retest(rows, grades, campaign_id(arm_f if arm == 'F' else arm_c), a.retest_pass)
            within = statistics.fmean([statistics.variance(v) for v in papers.values() if len(v) > 1] or [0]) or None
            row['retest'] = retest_summary(pairs, within)
        out.append(row)
    if arm_c is None:
        out[0]['c_minus_f'] = None
        return out
    diff = paired_diff(rf, rc)
    for row in out:
        row['c_minus_f'] = diff if row['arm'] == 'C' else None
    if rep:
        out[1]['branching'] = rep['branching']
        # arm C on valid slots only (ruling 12-04): headline = valid without state risk, sensitivity = valid; arm F on
        # the same slots for the paired difference. The arm C row's score becomes the headline-slot score.
        # headline: state_risk reclassified at report time (synth.branch >= dfb565ed, #745; coordinator 12-05: every
        # arm C row); as_replayed: the replay-time classification (sensitivity)
        keep = {'headline': lambda f: f['valid'] and not f['state_risk'],
                'as_replayed': lambda f: f['valid'] and not f['state_risk_at_replay'],
                'sensitivity': lambda f: f['valid'], 'all': lambda f: True}
        sel, sel_papers = {}, {}
        for name, ok in keep.items():
            slots = {key for key, f in flags.items() if ok(f)}
            c_sel = [r for r in rc if (r['task'], r['attempt']) in slots]
            f_sel = [r for r in rf if (r['task'], r['attempt']) in slots]
            sel_papers[name] = per_paper(c_sel)
            sc, sf = fixed_task(sel_papers[name]), fixed_task(per_paper(f_sel))
            sel[name] = {'slots': len(slots), 'graded_c': sum(r['score'] is not None for r in c_sel),
                         'papers': len(sel_papers[name]), 'C': sc['mean'], 'C_ci95': sc.get('ci95_fixed_task'),
                         'C_se': sc.get('se_fixed_task'), 'C_ci95_attempt_bootstrap': sc.get('ci95_attempt_bootstrap'),
                         'C_ci95_paper_bootstrap': paper_bootstrap(sel_papers[name]),
                         'F_same_slots': sf['mean'], 'c_minus_f': paired_diff(f_sel, c_sel)}
        sel['invalid_slots'] = sum(not f['valid'] for f in flags.values())
        sel['invalid_by_cause'] = dict(collections.Counter(f['invalid_cause'] for f in flags.values()
                                                           if not f['valid']))
        sel['upstream_gaps'] = upstream_gaps(flags)
        sel['state_risk_slots'] = sum(f['valid'] and f['state_risk'] for f in flags.values())
        sel['state_risk_slots_at_replay'] = sum(f['valid'] and f['state_risk_at_replay'] for f in flags.values())
        sel['reclassified'] = all(r is not None and 'reclassified_slots' in (r.get('branching') or {}) for r in reps)
        c = out[1]
        c['slot_rows'] = sel
        c['score_all_slots'], c['ci95_all_slots'] = c['score'], c['ci95']
        h = sel['headline']
        # every C-row statistic on the headline slots (the all-slot ones stay under 'all_slots')
        c['all_slots'] = {key: c[key] for key in ('se', 'ci95_attempt_bootstrap', 'ci95_paper_bootstrap', 'per_paper')}
        c['score'], c['ci95'], c['c_minus_f'] = h['C'], h['C_ci95'], h['c_minus_f']
        c['se'], c['ci95_attempt_bootstrap'] = h['C_se'], h['C_ci95_attempt_bootstrap']
        c['ci95_paper_bootstrap'] = h['C_ci95_paper_bootstrap']
        c['per_paper'] = {p_: {'mean': statistics.fmean(v), 'scores': v}
                          for p_, v in sorted(sel_papers['headline'].items())}
        rp = sel['as_replayed']
        c['score_basis'] = (f"headline slots: {h['slots']} valid without state risk of {len(flags)} "
                            f"({sel['invalid_slots']} invalid{' ' + str(sel['invalid_by_cause']) if sel['invalid_slots'] else ''}, "
                            f"{sel['state_risk_slots']} state-risk"
                            f"{', reclassified at report time' if sel['reclassified'] else ', as replayed'}); "
                            f"as replayed: {rp['slots']} slots ({sel['state_risk_slots_at_replay']} state-risk), "
                            f"C {fmt(rp['C'])}"
                            + (f"; upstream gaps (damaged arm-F record or outcome, out of the headline): "
                               + ', '.join(f"{g['task'].removeprefix('pbtest-')} a{g['attempt']}"
                                           for g in sel['upstream_gaps']) if sel['upstream_gaps'] else ''))
    return out


def fmt(x, pct=True):
    if x is None:
        return '-'
    return f'{100 * x:.1f}' if pct else f'{x:.2f}'


def markdown(rows) -> str:
    lines = ['| model | arm | score | 95% CI (fixed-task) | paper bootstrap | n_tasks | k | attempts | branched | '
             'GPU-h (rollout + judge) | run |', '|---|---|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        ci = r['ci95'] and f'{fmt(r["ci95"][0])}-{fmt(r["ci95"][1])}'
        pb = r['ci95_paper_bootstrap'] and f'{fmt(r["ci95_paper_bootstrap"][0])}-{fmt(r["ci95_paper_bootstrap"][1])}'
        g = r['gpu_h']
        gh = f'{fmt(g["total"], False)} ({fmt(g["rollout"], False)} + {fmt(g["judge"], False)})'
        lines.append(f'| {r["model"]} | {r["arm"]} | {fmt(r["score"])}{"" if r["complete"] else "*"} | {ci or "-"} | '
                     f'{pb or "-"} | {r["n_tasks"]} | {r["k"]} | {r["graded"]}/{r["attempts"]} | '
                     f'{fmt(r["share_branched"])}% | {gh} | {r["campaign"]} |')
    lines.append('\n(* incomplete: graded attempts only. Scores in % of the Code-Dev replication score.)')
    for r in rows:
        if r.get('score_basis'):
            sr = r['slot_rows']
            lines.append(f"- {r['model']} arm C: {r['score_basis']}; sensitivity (valid) {fmt(sr['sensitivity']['C'])}, "
                         f"all slots {fmt(sr['all']['C'])}; arm F on the headline slots {fmt(sr['headline']['F_same_slots'])}")
    return '\n'.join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pair', action='append', required=True,
                    help='MODEL:ARM_F_ROOT:ARM_C_ROOT, or MODEL:ARM_F_ROOT for an F-only row')
    ap.add_argument('--contrast', action='append', default=[], metavar='MODEL_A:MODEL_B[:ARM]',
                    help='B - A on ARM (default F), paired by paper, e.g. mochi6b:mochi2b')
    ap.add_argument('--grades', required=True)
    ap.add_argument('--pass', dest='pass_index', type=int, default=0)
    ap.add_argument('--retest-pass', type=int)
    ap.add_argument('--ds-meter', help='pool_gate meter dir (DeepSeek rows)')
    ap.add_argument('--engine', action='append', default=[], help='MODEL:METER_JSONL:JOB[,JOB] (own engines)')
    ap.add_argument('--supplement', action='append', default=[], metavar='MODEL:F_ROOT:C_ROOT[:TASK=A>B,...]',
                    help='supplement campaign pair merged into MODEL\'s production rows (parse_supplement)')
    ap.add_argument('--infra-cut', action='append', default=[], metavar='MODEL:TASK=A[,TASK=A]',
                    help='production arm F slots cut by an infrastructure failure synth kept (parse_infra_cut)')
    ap.add_argument('--server-log', action='append', default=[], metavar='MODEL:NAME[,NAME]',
                    help='rollout GPU-h from these registry servers\' prompt-sources counter logs')
    ap.add_argument('--out', required=True)
    ap.add_argument('--md')
    a = ap.parse_args(argv)
    a.supplements = [parse_supplement(s) for s in a.supplement]
    a.infra_cuts = [x for s in a.infra_cut for x in parse_infra_cut(s)]
    a.server_logs = {m: n.split(',') for m, n in (s.split(':') for s in a.server_log)}
    engines = {}
    for e in a.engine:
        model, path, jobs = e.split(':')
        engines[model] = (path, jobs.split(','))
    rows = []
    for p in a.pair:
        model, f, c = (p.split(':') + [''])[:3]
        rows += score_pair(model, f, c or None, a, engines)   # MODEL:F_ROOT alone: an F-only row
    out = {'generated_at': time.time(), 'pass': a.pass_index, 'grades': a.grades, 'rows': rows,
           'method': 'see aa_evals/paperbench/score.py docstring'}
    contrasts = []
    for spec in a.contrast:
        ma, mb, arm = (spec.split(':') + ['F'])[:3]
        ra = next((r for r in rows if r['model'] == ma and r['arm'] == arm), None)
        rb = next((r for r in rows if r['model'] == mb and r['arm'] == arm), None)
        if ra is None or rb is None:
            raise SystemExit(f'--contrast {spec}: no {arm} row for {ma if ra is None else mb}')
        contrasts.append(contrast(ra, rb))
    if contrasts:
        out['contrasts'] = contrasts
    path = Path(a.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(out, indent=1))
    tmp.replace(path)
    md = markdown(rows)
    for c in contrasts:
        ci = c.get('ci95_fixed_task') or [None, None]
        pb = c.get('ci95_paper_bootstrap') or [None, None]
        md += (f"\n- {c['b']} - {c['a']}: {fmt(c['mean'])} pp [{fmt(ci[0])}, {fmt(ci[1])}] fixed-task, "
               f"[{fmt(pb[0])}, {fmt(pb[1])}] paper bootstrap; {c['papers']} papers, "
               f"{c['papers_b_better']} better / {c['papers_a_better']} worse")
    if a.md:
        Path(a.md).write_text(md + '\n')
    print(md)


if __name__ == '__main__':
    main()
