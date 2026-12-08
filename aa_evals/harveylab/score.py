"""Score Harvey LAB runs: per model and arm, the all-pass rate (headline, D2) and the criterion pass rate (macro and
pooled) with 95% CIs, share branched, delivery, tokens and GPU-h -> results/summary.json (+ a markdown table).

  python3 -m aa_evals.harveylab.score --pair deepseek:<arm F root>:<arm C root> [--pair lightning:...:...] \
      --grades /data/aai/evals2/lab/grades [--judge qwen|ds] [--cut 7200] \
      [--ds-meter /data/aai/evals2/lab/ops/pool-meter] \
      [--engine lightning:<meter.jsonl>:<window start epoch>[:<window end epoch>]] \
      [--judge-meter [MODEL[/ARM]=]<judge pool meter.jsonl>[@T0:T1]] --out /data/aai/evals2/lab/results/summary.json [--md table.md]

Scores. An attempt's all_pass and criterion values come from aa_evals.harveylab.grade (rewardkit 0.1.4 port). A task's
value is the mean over its k attempts. Arm C attempts shared from arm F (ended before the branch point) take arm F's
grade (synth.branch; graded once).

CIs. The test set is the frozen stratified subset (subset.py: 24 areas, proportional allocation, systematic in document
size) of the 1,251 Harbor LAB tasks, so the estimate targets the full-set score:
  estimate = sum_h W_h ybar_h, W_h = N_h / N (area shares of the 1,251);
  SE^2 = sum_h W_h^2 (1 - n_h / N_h) s_h^2 / n_h (stratified, finite-population corrected; at k=1 s_h^2 holds both task
  and attempt variance); 95% CI = +-1.96 SE. Pooled criterion rate = ratio estimator (sum passed / sum criteria, each
  stratified), SE by linearization. C - F: the same on per-task paired differences (shared attempts differ by 0).
  A task list that is not the subset (the pilot) gets the unstratified version (one stratum, no FPC): illustrative.
Arm C validity (ev2 ruling 12-04, synth.branch.report): headline = valid slots without state risk (shared, or a replay
that reached the branch on arm F's exact context, with no forced substitution of a state-changing call); sensitivity =
all valid slots; all = every slot. Arm C's score and C - F use the headline slots (C - F pairs arm F on the same slots).
State risk is classified at report time under the current rules (synth >= dfb565ed, #745: outcome-blind
reclassification of the forced substitutions; coordinator 12-05: the headline for every benchmark); headline_as_replayed
uses the replay-time classification instead (the sensitivity).

GPU-h, by token share (the ev2 convention; aa_evals.harveylab.meter):
- DeepSeek (ds pool): server GPU-h x our share of the generated tokens, from pool_gate's meter (<ds-meter>/<server>.jsonl).
- Lightning (engine): engine GPU-h over our window x our share of its generated tokens (meter rows). Before the first
  meter row, our own tokens generated then stand in for the engine's (we were its only generator).
- Super, Qwen4 (ev2-imoab's shared engines, --shared-engine): our generated tokens x the engines' GPU-h per generated
  token over the metered part of each arm's window (the meter started ~50 min after arm F). Per arm, only the engines
  that arm used: an engine idle in the window would inflate the rate (Qwen4 F: 163k + r3; Qwen4 C: r3 from 17:04Z).
- Judge: pool GPU-h per generated token over the grading window x this arm's judge completion tokens (the meters
  of the grader runs that graded the model: prod for DeepSeek/Lightning, expansionF + expansionC for Super/Qwen4,
  each Super/Qwen4 arm windowed to its own grading, MODEL/ARM=PATH@T0:T1).
- Arm C "actual" = its live suffix only (its prefix is replayed without inference, shared attempts reuse arm F's grade);
  "standalone" = what arm C would cost alone.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

from aa_evals.harveylab import meter
from aa_evals.harveylab.grade import JUDGES, TASKS

REGISTRY = Path('/data/aai/tbench/tasksynth/serving')
SERVER_INFO = Path('/data/aai/evals2/lab/ops/servers.json')   # job.json snapshots (registry dirs can go)


def read(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def campaign_id(root) -> str:
    return read(Path(root) / 'ops' / 'campaign.json')['id']


def strata(tasks_dir: Path) -> tuple[dict, dict, set]:
    """task -> area, area -> N_h (all 1,251), and the subset's tasks."""
    area, N = {}, defaultdict(int)
    for line in (tasks_dir / 'index.jsonl').read_text().splitlines():
        r = json.loads(line)
        area[r['task']] = r['area']
        N[r['area']] += 1
    sub = set((tasks_dir / 'subset250.txt').read_text().split())
    return area, dict(N), sub


def judge_meter_rows(specs, model: str, arm: str) -> list[dict]:
    """The judge meter samples that set one model x arm's judge rate. A spec is [MODEL[/ARM]=]PATH[@T0:T1]; the most
    specific scope present wins (MODEL/ARM, then MODEL, then unscoped). Several meters (one per grader run, e.g.
    expansionF + expansionC) give one rate over all their samples (a sample both logged adds a zero-length interval).
    @T0:T1 is the client's window, that arm's grading: on a shared judge pool, the pool's rate while other clients
    used it later is not this arm's (12-05: Super's judge GPU-h rose 33% once Qwen4's grading tail reached its meters)."""
    parsed = []
    for spec in specs:
        key, path = spec.split('=', 1) if '=' in spec else ('', spec)
        path, _, win = path.partition('@')
        t0, t1 = ((float(x) if x else None) for x in win.split(':')) if win else (None, None)
        parsed.append((key, path, t0, t1))
    chosen = next(([x for x in parsed if x[0] == key] for key in (f'{model}/{arm}', model, '')
                   if any(x[0] == key for x in parsed)), [])
    return [r for _, path, t0, t1 in chosen for r in meter.read_jsonl(path)
            if (t0 is None or r['t'] >= t0) and (t1 is None or r['t'] <= t1)]


def arm_rows(root, grades: Path, tag: str, cut: int | None, source_root=None, include_recovered=False,
             as_at_cap=()) -> list[dict]:
    """One row per (task, attempt) of the eval manifest, with its grade (None if not graded yet). An unresolved slot
    graded with grade.py --recover counts when its output is the complete verifier tar (source 'final'); a flagged
    recovery (source 'harbor-artifacts') counts only with include_recovered. A slot named in as_at_cap
    (<task>__a<k>) counts whatever its recovered source: an attempt cut at a tool call that never returns, graded on its
    sandbox state at the cut, which is what the agent cap would grade (coordinator 12-05: LAB Qwen4 C)."""
    man = read(Path(root) / 'eval' / 'manifest.json', {})
    camp = campaign_id(root)
    src = campaign_id(source_root) if source_root else None
    rows = []
    for r in man.get('records', []):
        shared = bool(r.get('shared_from'))
        gcamp = src if shared else camp
        d = grades / f'{tag}{gcamp}'
        g = read((d / f'cut{cut}' if cut else d) / f'{r["task"]}__a{r["attempt"]}.json') if gcamp else None
        if g is not None and r.get('canonical_id') and g.get('uid') != r['canonical_id']:
            g = None   # a grade of another generation (re-run after an infra failure)
        rec = (g or {}).get('recovered')
        if g is not None and not r.get('canonical_id') and not rec:
            g = None   # an unresolved slot counts only through grade.py --recover
        at_cap = f"{r['task']}__a{r['attempt']}" in as_at_cap
        if rec and rec.get('source') != 'final' and not include_recovered and not at_cap:
            g = None
        if g is not None and rec and at_cap:
            rec = {**rec, 'graded_as_at_cap': 'cut at a hung tool call, graded as at the agent cap'}
        rows.append({'task': r['task'], 'attempt': r['attempt'], 'uid': r.get('canonical_id'), 'shared': shared,
                     'resolved': bool(r.get('resolved')), 'grade': g, 'recovered': rec if g is not None else None})
    return rows


def redraws(root) -> tuple[dict, dict]:
    """Redrawn censored attempts (ev2 rule 12-05): {(task, attempt): {'kill_sec', 'causes'}} for slots whose first draw
    died mid-run (any cause: worker lost, kill, interruption; not pre-agent failures) and was redrawn, and
    {(task, attempt): duration} of each slot's canonical draw (assigned -> finished, s)."""
    man = read(Path(root) / 'eval' / 'manifest.json', {}) or {}
    killed, dur = {}, {}
    for r in man.get('records', []):
        key, gens = (r['task'], r['attempt']), r.get('generations') or []
        canon = next((g for g in gens if g['id'] == r.get('canonical_id')), None)
        if canon and canon.get('finished_at') and canon.get('assigned_at'):
            dur[key] = canon['finished_at'] - canon['assigned_at']
        dead = [g for g in gens if g is not canon and g.get('failure_phase') not in (None, 'pre_agent')]
        if dead and canon:   # no canonical draw = not redrawn (12-05: Qwen4 C's tail cut, graded as at the cap)
            g = dead[0]
            killed[key] = {'kill_sec': (g.get('finished_at') or 0) - (g.get('assigned_at') or 0),
                           'causes': [x.get('infrastructure_failure') or x.get('failure_phase') for x in dead]}
    return killed, dur


def redraw_sensitivity(rows, killed: dict, dur: dict, area, N, use_strata) -> dict:
    """redrawn_after_kill for one row: the count, the redrawn slots' scores vs the rest, and the bound: each redrawn slot
    scored as the completed, never-killed slots that ran longer than its first draw did before it was killed (their
    mean); the row re-estimated with those values (shift = bound - estimate)."""
    graded = [r for r in rows if r['grade'] is not None]
    red = [r for r in graded if (r['task'], r['attempt']) in killed]
    rest = [r for r in graded if (r['task'], r['attempt']) not in killed]
    out = {'n': len(red), 'share': len(red) / len(graded) if graded else None,
           'causes': {}}
    for r in red:
        for c in killed[(r['task'], r['attempt'])]['causes']:
            out['causes'][c] = out['causes'].get(c, 0) + 1
    if not red:
        return out
    metrics = {'all_pass': lambda g: float(g['all_pass']), 'criterion_pass_rate_macro': lambda g: g['criterion_pass_rate']}
    mean = lambda xs: sum(xs) / len(xs) if xs else None   # noqa: E731
    for name, f in metrics.items():
        out[name] = {'redrawn_mean': mean([f(r['grade']) for r in red]), 'rest_mean': mean([f(r['grade']) for r in rest])}
        by_task, by_task_cf = defaultdict(list), defaultdict(list)
        for r in graded:
            k = (r['task'], r['attempt'])
            v = f(r['grade'])
            by_task[r['task']].append(v)
            if k in killed:
                longer = [f(x['grade']) for x in rest if dur.get((x['task'], x['attempt']), 0) > killed[k]['kill_sec']]
                v = mean(longer) if longer else v
            by_task_cf[r['task']].append(v)
        est = stratified({t: mean(v) for t, v in by_task.items()}, area, N, use_strata)['mean']
        cf = stratified({t: mean(v) for t, v in by_task_cf.items()}, area, N, use_strata)['mean']
        out[name].update(estimate=est, bound=cf, shift=cf - est)
    return out


def task_values(rows, key) -> dict[str, float]:
    by = defaultdict(list)
    for r in rows:
        if r['grade'] is not None:
            by[r['task']].append(float(key(r['grade'])))
    return {t: sum(v) / len(v) for t, v in by.items()}


def stratified(values: dict[str, float], area: dict, N: dict, use_strata: bool) -> dict:
    """Stratified estimate, SE and CI of a per-task value (see the module docstring)."""
    if not values:
        return {'mean': None}
    groups = defaultdict(list)
    for t, v in values.items():
        groups[area[t] if use_strata else 'all'].append(v)
    Ntot = sum(N.values()) if use_strata else len(values)
    est, var = 0.0, 0.0
    for h, ys in groups.items():
        Nh = N[h] if use_strata else len(values)
        W, n = Nh / Ntot, len(ys)
        m = sum(ys) / n
        s2 = sum((y - m) ** 2 for y in ys) / (n - 1) if n > 1 else 0.0
        est += W * m
        var += W * W * (1 - n / Nh if use_strata else 1) * s2 / n
    if not use_strata:   # unstratified: plain mean and SE over tasks
        ys = list(values.values())
        est = sum(ys) / len(ys)
        var = (sum((y - est) ** 2 for y in ys) / (len(ys) - 1) / len(ys)) if len(ys) > 1 else 0.0
    se = math.sqrt(var)
    return {'mean': est, 'se': se, 'ci95': [est - 1.96 * se, est + 1.96 * se], 'n_tasks': len(values),
            'unweighted_mean': sum(values.values()) / len(values), 'stratified': use_strata}


def pooled_rate(rows, area: dict, N: dict, use_strata: bool) -> dict:
    """sum passed / sum criteria over tasks (ratio estimator; linearized SE)."""
    passed, crit = task_values(rows, lambda g: g['n_passed']), task_values(rows, lambda g: g['n_criteria'])
    if not crit:
        return {'mean': None}
    yh, xh = stratified(passed, area, N, use_strata)['mean'], stratified(crit, area, N, use_strata)['mean']
    R = yh / xh
    resid = {t: (passed[t] - R * crit[t]) / xh for t in crit}
    s = stratified(resid, area, N, use_strata)
    return {'mean': R, 'se': s['se'], 'ci95': [R - 1.96 * s['se'], R + 1.96 * s['se']]}


def paired(rows_f, rows_c, key, area, N, use_strata) -> dict:
    f = {(r['task'], r['attempt']): r['grade'] for r in rows_f if r['grade'] is not None}
    by = defaultdict(list)
    for r in rows_c:
        a = f.get((r['task'], r['attempt']))
        if a is not None and r['grade'] is not None:
            by[r['task']].append(float(key(r['grade'])) - float(key(a)))
    out = stratified({t: sum(v) / len(v) for t, v in by.items()}, area, N, use_strata)
    out['pairs'] = sum(len(v) for v in by.values())
    return out


# ------------------------------------------------------------------ tokens and GPU-h
def branch_report(arm_f, arm_c) -> dict | None:
    try:
        from synth import branch
        return branch.report(Path(arm_f), Path(arm_c))
    except Exception as e:   # noqa: BLE001 (the report is diagnostics; scores do not depend on it)
        print(f'branch report unavailable: {type(e).__name__}: {e}')
        return None


def generated_tokens(rep: dict | None) -> dict:
    if not rep:
        return {}
    tf, tc = rep['arms']['F']['tokens'], rep['arms']['C']['tokens']
    return {'F': tf.get('completion', 0), 'C': tc.get('live_completion', 0), 'C_standalone': tc.get('completion', 0)}


def judge_tokens(rows, own_only: bool) -> dict:
    out = defaultdict(float)
    for r in rows:
        if r['grade'] and not (own_only and r['shared']):
            for k in ('prompt_tokens', 'completion_tokens', 'cached_tokens'):
                out[k] += (r['grade'].get('judge_usage') or {}).get(k, 0)
            out['calls'] += r['grade'].get('judge_calls', 0)
    return dict(out)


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
            rows.append({**r, 'name': p.stem, 'job_id': info.get('job_id'), 'gpus': info['gpus'],
                         'cuda_cap': str(info['cuda_cap'])})
    return rows


def engine_gpu_h(meter_path, t0: float, t1: float | None, our_tokens: float, pre_tokens: float = 0.0) -> dict:
    """Engine GPU-h over [t0, t1] x our share of the tokens it generated then. Before its first meter row the engine's
    tokens are not metered: pre_tokens (ours, generated then) stands in for them (we were its only generator)."""
    rows = [r for r in meter.read_jsonl(meter_path) if 'gen_tokens' in r]
    if not rows:
        return {'gpu_h': None}
    t1 = t1 or rows[-1]['t']
    g = meter.gpu_hours(rows, our_tokens, max(t0, rows[0]['t']), t1)
    gpus = rows[0]['gpus']
    hours = (t1 - t0) / 3600 * gpus
    total = (g['server_gen_tokens'] or 0) + pre_tokens
    share = min(1.0, our_tokens / total) if total else None
    return {'gpu_h': None if share is None else hours * share, 'engine_gpu_h': hours, 'engine_gen_tokens': total,
            'pre_meter_tokens': pre_tokens, 'our_gen_tokens': our_tokens, 'share': share,
            'gpu_type': meter.GPU_TYPE.get(str(rows[0].get('cuda_cap')), rows[0].get('cuda_cap'))}


def shared_engine_gpu_h(meter_path, names, t0: float, t1: float | None, our_tokens: float) -> dict:
    """Engines shared with other clients, metered from inside our window (ev2 12-05: Super, Qwen4 on ev2-imoab's
    engines): our generated tokens x the named engines' GPU-h per generated token over the metered part of [t0, t1]
    (pooled over the names; meter.gpu_hours). Before the first meter row the engines' rate is not observed: the metered
    window's rate stands in for it."""
    rows = [r for r in meter.read_jsonl(meter_path) if 'gen_tokens' in r and r.get('name') in names]
    if not rows:
        return {'gpu_h': None}
    g = meter.gpu_hours(rows, our_tokens, max(t0, min(r['t'] for r in rows)), t1)
    return {**g, 'engines': sorted(names), 'window': [t0, t1], 'method': 'rate over the metered window'}


# ------------------------------------------------------------------ main
def score_pair(model, arm_f, arm_c, a, strata_info) -> list[dict]:
    area, N, sub = strata_info
    grades, tag = Path(a.grades), JUDGES[a.judge]['tag']
    rf = arm_rows(arm_f, grades, tag, a.cut, include_recovered=a.include_recovered, as_at_cap=set(a.as_at_cap))
    rc = arm_rows(arm_c, grades, tag, a.cut, source_root=arm_f, include_recovered=a.include_recovered,
                  as_at_cap=set(a.as_at_cap)) if arm_c else []
    tasks = {r['task'] for r in rf}
    use_strata = bool(tasks) and tasks <= sub and len(tasks) >= 0.9 * len(sub)
    rep = branch_report(arm_f, arm_c) if arm_c else None
    gen = generated_tokens(rep)
    k = int((read(Path(arm_f) / 'eval' / 'manifest.json', {}) or {}).get('attempts_per_task') or 0)
    rollout = {}
    for arm in ('F', 'C', 'C_standalone'):
        if model in a.engines and gen:
            path, t0, t1, pre = a.engines[model]
            rollout[arm] = engine_gpu_h(path, t0, t1, gen.get(arm, 0), pre)
        elif (shared := a.shared_engines.get(f'{model}/{arm[0]}') or a.shared_engines.get(model)) and gen:
            path, names, t0, t1 = shared   # MODEL/F, MODEL/C (C_standalone uses C's): each arm on its own engines
            rollout[arm] = shared_engine_gpu_h(path, names, t0, t1, gen.get(arm, 0))
        elif a.ds_meter and gen and model == 'deepseek':
            rollout[arm] = meter.gpu_hours(ds_rows(Path(a.ds_meter)), gen.get(arm, 0))
    slots = {(r['task'], r['attempt']): r for r in (rep or {}).get('slots', [])}
    killed_f, dur_f = redraws(arm_f)
    if arm_c:   # arm C inherits arm F's redraws (shared slots are F's draw; replays follow the redraw's prefix)
        killed_c, dur_c = redraws(arm_c)
        killed_c = {**killed_f, **killed_c}
        dur_c = {**dur_f, **{k: v for k, v in dur_c.items() if k not in dur_f}}
    for r in rc:   # a recovered slot: validity from its own replay summary (the report has none for unresolved slots)
        if r['recovered']:
            rp = r['recovered'].get('replay') or {}
            slots[r['task'], r['attempt']] = {'valid': rp.get('state') == 'branched' and not rp.get('diverged'),
                                              'state_risk': bool(rp.get('state_risk'))}   # replay-time (no log rerun)
    at_replay = lambda s: s.get('state_risk_at_replay', s['state_risk'])   # noqa: E731
    keep = {'headline': lambda r: (lambda s: s is None or (s['valid'] and not s['state_risk']))(slots.get((r['task'], r['attempt']))),
            'headline_as_replayed': lambda r: (lambda s: s is None or (s['valid'] and not at_replay(s)))(
                slots.get((r['task'], r['attempt']))),
            'sensitivity': lambda r: (lambda s: s is None or s['valid'])(slots.get((r['task'], r['attempt']))),
            'all': lambda r: True}
    out = []
    for arm, root, rows_all in (('F', arm_f, rf), ('C', arm_c, rc)):
        if not root:
            continue
        rows = [r for r in rows_all if keep['headline'](r)] if arm == 'C' else rows_all
        graded = [r for r in rows if r['grade'] is not None]
        allpass = stratified(task_values(rows, lambda g: g['all_pass']), area, N, use_strata)
        macro = stratified(task_values(rows, lambda g: g['criterion_pass_rate']), area, N, use_strata)
        pooled = pooled_rate(rows, area, N, use_strata)
        jt_actual, jt_alone = judge_tokens(rows, own_only=(arm == 'C')), judge_tokens(rows, own_only=False)
        jrows = judge_meter_rows(a.judge_meter, model, arm)
        j_actual = meter.gpu_hours(jrows, jt_actual.get('completion_tokens', 0)) if jrows else {'gpu_h': None}
        j_alone = meter.gpu_hours(jrows, jt_alone.get('completion_tokens', 0)) if jrows else {'gpu_h': None}
        r_actual = (rollout.get(arm) or {}).get('gpu_h')
        r_alone = (rollout.get('C_standalone' if arm == 'C' else 'F') or {}).get('gpu_h')
        add = lambda x, y: None if x is None or y is None else x + y
        row = {'model': model, 'arm': arm, 'judge': a.judge, 'cut': a.cut, 'campaign': campaign_id(root),
               'score': allpass.get('mean'), 'ci95': allpass.get('ci95'), 'se': allpass.get('se'),
               'all_pass': allpass, 'criterion_pass_rate_macro': macro, 'criterion_pass_rate_pooled': pooled,
               'n_tasks': len({r['task'] for r in rows}), 'k': k, 'attempts': len(rows), 'graded': len(graded),
               'complete': bool(rows) and len(graded) == len(rows),
               'n_missing_criteria': sum(r['grade']['n_missing'] for r in graded),
               'n_criteria': sum(r['grade']['n_criteria'] for r in graded),
               'n_parse_errors': sum(r['grade']['n_parse_errors'] for r in graded),
               'no_output_attempts': sum(1 for r in graded if not r['grade'].get('output_files')),
               'share_branched': (rep or {}).get('branching', {}).get('share_branched'),
               'shared_attempts': sum(r['shared'] for r in rows) if arm == 'C' else None,
               'generated_tokens': {'actual': gen.get(arm), 'standalone': gen.get('C_standalone' if arm == 'C' else 'F')},
               'judge_tokens': {'actual': jt_actual, 'standalone': jt_alone},
               'gpu_h': {'rollout': r_actual, 'judge': j_actual.get('gpu_h'), 'total': add(r_actual, j_actual.get('gpu_h')),
                         'standalone_total': add(r_alone, j_alone.get('gpu_h')), 'rollout_detail': rollout.get(arm),
                         'judge_detail': {k2: v for k2, v in j_actual.items() if k2 != 'by_type'}},
               'run_ids': [campaign_id(root)],
               'recovered_slots': [{'task': r['task'], 'attempt': r['attempt'], 'source': r['recovered'].get('source'),
                                    **({'graded_as_at_cap': r['recovered']['graded_as_at_cap']}
                                       if r['recovered'].get('graded_as_at_cap') else {})}
                                   for r in rows if r['recovered']],
               'include_recovered': a.include_recovered,
               'redrawn_after_kill': redraw_sensitivity(rows, killed_f if arm == 'F' else killed_c,
                                                        dur_f if arm == 'F' else dur_c, area, N, use_strata)}
        if arm == 'C':
            row['slots'] = {v: sum(keep[v](r) for r in rows_all) for v in keep}
            row['all_pass_by_slots'] = {v: stratified(task_values([r for r in rows_all if keep[v](r)],
                                                                  lambda g: g['all_pass']), area, N, use_strata)
                                        for v in ('headline_as_replayed', 'sensitivity', 'all')}
            row['criteria_macro_by_slots'] = {v: stratified(task_values([r for r in rows_all if keep[v](r)],
                                                                        lambda g: g['criterion_pass_rate']),
                                                            area, N, use_strata)
                                              for v in ('headline_as_replayed', 'sensitivity', 'all')}
            br = (rep or {}).get('branching') or {}
            row['state_risk'] = {'reclassified': br.get('state_risk_slots'),
                                 'as_replayed': br.get('state_risk_slots_at_replay'),
                                 'reclassified_slots': br.get('reclassified_slots')}
        out.append(row)
    if arm_c and len(out) == 2:
        out[1]['c_minus_f'] = {
            v: {'all_pass': paired(rf, [r for r in rc if keep[v](r)], lambda g: g['all_pass'], area, N, use_strata),
                'criterion_pass_rate_macro': paired(rf, [r for r in rc if keep[v](r)], lambda g: g['criterion_pass_rate'],
                                                    area, N, use_strata)}
            for v in keep}
        if rep:
            out[1]['branching'] = rep.get('branching')
    return out


def fmt(x, pct=True):
    return '-' if x is None else (f'{100 * x:.1f}' if pct else f'{x:.2f}')


def ci(d):
    return '-' if not d or not d.get('ci95') else f'{fmt(d["ci95"][0])}-{fmt(d["ci95"][1])}'


def markdown(rows) -> str:
    lines = ['| model | arm | all-pass % | 95% CI | criteria passed % (macro) | 95% CI | pooled % | n_tasks | k | '
             'graded | branched | GPU-h (rollout + judge) | run |', '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        g = r['gpu_h']
        lines.append(
            f'| {r["model"]} | {r["arm"]} | {fmt(r["score"])}{"" if r["complete"] else "*"} | {ci(r["all_pass"])} | '
            f'{fmt(r["criterion_pass_rate_macro"].get("mean"))} | {ci(r["criterion_pass_rate_macro"])} | '
            f'{fmt(r["criterion_pass_rate_pooled"].get("mean"))} | {r["n_tasks"]} | {r["k"]} | {r["graded"]}/{r["attempts"]} | '
            f'{fmt(r["share_branched"])}% | {fmt(g["total"], False)} ({fmt(g["rollout"], False)} + '
            f'{fmt(g["judge"], False)}) | {r["campaign"]} |')
    lines.append('\n(* incomplete: graded attempts only.)')
    cs = [r for r in rows if r['arm'] == 'C' and r.get('state_risk')]
    if cs:
        lines += ['', 'Arm C state risk (synth #745): headline = classified at report time; as replayed = the sensitivity.',
                  '', '| model | state-risk slots (report / replay) | slots | all-pass % | criteria macro % | C - F all-pass pp '
                  '| C - F criteria pp |', '|---|---|---|---|---|---|---|']
        for r in cs:
            sr, cmf = r['state_risk'], r.get('c_minus_f') or {}
            for v, ap, cr in (('headline', r['all_pass'], r['criterion_pass_rate_macro']),
                              ('headline_as_replayed', r['all_pass_by_slots']['headline_as_replayed'],
                               r['criteria_macro_by_slots']['headline_as_replayed'])):
                d = cmf.get(v) or {}
                lines.append(f"| {r['model']} {'' if v == 'headline' else '(as replayed)'} | "
                             f"{sr['reclassified']} / {sr['as_replayed']} | {r['slots'][v]} | {fmt(ap.get('mean'))} | "
                             f"{fmt(cr.get('mean'))} | {fmt((d.get('all_pass') or {}).get('mean'))} | "
                             f"{fmt((d.get('criterion_pass_rate_macro') or {}).get('mean'))} |")
    red = [r for r in rows if (r.get('redrawn_after_kill') or {}).get('n')]
    if red:
        lines += ['', 'Redrawn censored attempts (first draw killed mid-run, redrawn; arm C inherits arm F\'s). Bound = each '
                  'redrawn slot scored as the never-killed draws longer than its kill time.', '',
                  '| model | arm | redrawn | causes | all-pass: redrawn / rest % | all-pass bound shift pp | '
                  'criteria macro: redrawn / rest % | criteria bound shift pp |', '|---|---|---|---|---|---|---|---|']
        for r in red:
            x = r['redrawn_after_kill']
            ap, cr = x['all_pass'], x['criterion_pass_rate_macro']
            lines.append(f"| {r['model']} | {r['arm']} | {x['n']} ({fmt(x['share'])}%) | "
                         f"{', '.join(f'{k} {v}' for k, v in x['causes'].items())} | {fmt(ap['redrawn_mean'])} / "
                         f"{fmt(ap['rest_mean'])} | {100 * ap['shift']:+.2f} | {fmt(cr['redrawn_mean'])} / "
                         f"{fmt(cr['rest_mean'])} | {100 * cr['shift']:+.2f} |")
    return '\n'.join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pair', action='append', required=True, help='MODEL:ARM_F_ROOT[:ARM_C_ROOT]')
    ap.add_argument('--grades', required=True)
    ap.add_argument('--judge', choices=sorted(JUDGES), default='qwen')
    ap.add_argument('--cut', type=int)
    ap.add_argument('--note', action='append', help='a note for summary.json (notes) and the markdown')
    ap.add_argument('--include-recovered', action='store_true', help="count flagged recoveries (grade.py --recover, source 'harbor-artifacts')")
    ap.add_argument('--as-at-cap', action='append', default=[], metavar='TASK__aK',
                    help='count this recovered slot whatever its source: cut at a hung tool call, graded on its state '
                         'at the cut (= at the agent cap)')
    ap.add_argument('--tasks', default=str(TASKS))
    ap.add_argument('--ds-meter')
    ap.add_argument('--engine', action='append', default=[],
                    help='MODEL:METER_JSONL:T0[:T1[:PRE_TOKENS]] (epoch window; our tokens generated before the meter)')
    ap.add_argument('--shared-engine', action='append', default=[],
                    help='MODEL[/ARM]:METER_JSONL:NAME[,NAME...]:T0[:T1] (shared engines: rate over the metered window; '
                         'MODEL/F, MODEL/C give each arm its own engines and window)')
    ap.add_argument('--judge-meter', action='append', default=[],
                    help='[MODEL[/ARM]=]judge pool meter jsonl[@T0:T1] (repeatable; MODEL= or MODEL/ARM= scopes it, '
                         '@T0:T1 limits it to that client\'s grading window)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--md')
    a = ap.parse_args(argv)
    a.shared_engines = {}
    for e in a.shared_engine:
        parts = e.split(':')
        a.shared_engines[parts[0]] = (parts[1], set(parts[2].split(',')), float(parts[3]),
                                      float(parts[4]) if len(parts) > 4 and parts[4] else None)
    a.engines = {}
    for e in a.engine:
        parts = e.split(':')
        a.engines[parts[0]] = (parts[1], float(parts[2]), float(parts[3]) if len(parts) > 3 and parts[3] else None,
                               float(parts[4]) if len(parts) > 4 else 0.0)
    info = strata(Path(a.tasks))
    rows = []
    for p in a.pair:
        model, f, *c = p.split(':')
        rows += score_pair(model, f, c[0] if c else None, a, info)
    out = {'generated_at': time.time(), 'judge': a.judge, 'cut': a.cut, 'grades': a.grades, 'rows': rows,
           'method': 'see aa_evals/harveylab/score.py docstring', 'notes': a.note or [],
           'include_recovered': a.include_recovered, 'graded_as_at_cap': a.as_at_cap}
    path = Path(a.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(out, indent=1))
    tmp.replace(path)
    md = markdown(rows) + ''.join(f'\n\nNote: {n}' for n in a.note or [])
    if a.md:
        Path(a.md).write_text(md + '\n')
    print(md)


if __name__ == '__main__':
    main()
