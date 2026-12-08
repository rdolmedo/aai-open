"""DeepSWE eval summary (ev2): one row per (model, arm) -> results/summary.json and a markdown table.

  python -m ev2.deepswe.summarize --regrade <final regrade dir> \
      --row "<model>|<arm F root>[+<rerun F root>@<a>=<A>]|<arm C root>[,<arm C root>[@<a>=<A>]...]|<own|pool|shared>[|attempts=0[,1..]]" \
      [--row ...] [--pair "<model A>|<model B>" ...] --out /data/aai/evals2/deepswe/results/summary.json

An arm C may span several campaigns: the main arm C plus supplements (a task restored later, or the arm C of a rerun).
Each arm C is reported against its own arm F (its frozen branch.replay_from). A campaign suffixed @<a>=<A> (several
pairs joined by ':') runs attempt <a> standing for the row's attempt <A>: a rerun of slots the main run lost (Super F,
12-05: 23 slots a duplicate worker left unresolved, rerun as fresh draws). Its records replace the main run's for those
slots; they are counted in `rerun_mcar`, and `sensitivity_gap_only` reports the row without them. Use "-" for a model
whose arm C has not run. Grades come from one regrade dir (ev2.deepswe.regrade, after
collect), where each attempt's patches are graded in DeepSWE v1.1's own pristine verifier. The replay accounting
(validity, state risk, branching, tokens) comes from synth.branch.report.

Scores. User, 12-04: the headline is v1.1 graded on all work, with the official committed-only score always reported
next to it. Both are at the benchmark's 10,800 s limit, over the frozen 113 tasks × k=4.
  score            HEADLINE pass@1 (reward >= 1) on all work at 10,800 s: the worktree diff graded as if committed
                   (regrade cell allwork_10800), over graded slots. `coverage` = graded / expected. `lower_bound`
                   counts every ungraded slot as a failure. `missing` says why each ungraded slot has no grade.
                   A regrade that hits the task's own verifier limit (v1.1: 1,800 s) is a failure, as in the
                   benchmark: counted in `verifier_timeouts_as_fail` (the oracle passes those tasks in time), with
                   `score_without_verifier_timeouts` as the sensitivity (coordinator 12-05, every model).
  ci_fixed_task_95 95% half-width with the task set fixed: 1.96 * sqrt(sum_t p_t(1-p_t)/(n_t-1)) / T (as v0.3)
  ci_task_bootstrap_95  task bootstrap of per-task rates (synth.branch.bootstrap, 10,000 resamples)
  official_committed_10800, committed_21600, allwork_21600: the other three cells, same statistics
  arm C            scored on valid slots without state risk: replays that reached the branch with arm F's exact
                   context, plus slots shared from arm F. State risk is as reclassified at report time under the
                   current rules (#745; coordinator 12-05: the headline for every benchmark). `paired` gives arm F on
                   the same slots and the difference. Sensitivities: `sensitivity_as_replayed` (state risk as
                   classified at replay) and `sensitivity_with_state_risk` (every valid slot).
  rerun_mcar       slots taken from a rerun campaign (above): missing completely at random (lost by worker index and
                   time, before any outcome), so not a censored redraw (coordinator 12-05).
  armF_record_damage  arm C slots whose arm F record cannot be replayed (synth.branch.report: record_unreplayable or an
                   unreadable record): upstream gaps, no repair (coordinator 12-05).
  tail_cut_as_cap  slots whose attempt hung in a tool call (no model request for >= 2 h) and was cut by the tail rule,
                   not redrawn (coordinator 12-05). Harbor's cancellation runs no collect hook, so the 10,800 s
                   snapshot is graded: exact for the 10,800 s cells, as at the 21,600 s cap for the final cells (the
                   agent's last activity precedes the snapshot). Arm C validity from the cut generation's replay
                   (state risk as replayed). `sensitivity_without_tail_cut` leaves them out, and the slots of
                   `tail_cut_after_snapshot` (the agent acted after the snapshot: only the 10,800 s cells are known).
  redrawn_after_kill (rule of 12-05): slots whose earlier generation died mid-run (worker loss, interrupt, backend)
                   and was redrawn. Pre-agent failures (no model request yet) are counted apart: they censor nothing.
                   bound_pp: each redrawn slot scored like the completed slots that ran at least as long as its killed
                   draw had run, minus the reported score.
  gpu_h            own serving (Lightning): engine wall hours × GPUs from condor, split between the arms by completion
                   tokens. pool (DeepSeek): completion tokens at ds's rating of one 4×B200 server (18,000 gen tok/s).
                   shared (Super, Qwen4 on ev2-imoab's engines): not attributed; tokens are given.
"""
import argparse
import collections
import json
import math
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from synth.branch import _items, bootstrap, read_outcome, report, upstream_complete  # noqa: E402

POOL_TOK_S, POOL_GPUS = 18000.0, 4
NOOP_GATES = '/data/aai/evals2/deepswe/gate'   # the oracle/no-op gate runs: jobs/nop/<task>__*/verifier/reward.json
CELLS = ('allwork_10800', 'committed_10800', 'committed_final', 'allwork_final')


def read(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def cell_stats(values, expected):
    """values: [(task, 0/1 or None)] for every slot of the arm -> score over graded slots, CIs, coverage, bound."""
    by_task = collections.defaultdict(list)
    for task, v in values:
        if v is not None:
            by_task[task].append(int(v >= 1))
    graded = sum(len(v) for v in by_task.values())
    passed = sum(sum(v) for v in by_task.values())
    if not graded:
        return {'score': None, 'passed': 0, 'graded': 0, 'expected': expected, 'coverage': 0.0, 'lower_bound': 0.0,
                'ci_fixed_task_95': None, 'ci_task_bootstrap_95': None}
    means = {t: sum(v) / len(v) for t, v in by_task.items()}
    var = sum(means[t] * (1 - means[t]) / (len(by_task[t]) - 1) for t in means if len(by_task[t]) > 1)
    single = max(len(v) for v in by_task.values()) == 1
    if single:   # k = 1: no within-task variance to estimate; the binomial over tasks bounds the fixed-task SE
        p = passed / graded
        var = p * (1 - p) * len(means)
    return {'score': passed / graded, 'passed': passed, 'graded': graded, 'expected': expected,
            'coverage': graded / expected if expected else None, 'lower_bound': passed / expected if expected else None,
            'task_mean': sum(means.values()) / len(means),
            'ci_fixed_task_95': 1.96 * math.sqrt(var) / len(means),
            **({'ci_fixed_task_basis': 'k=1: binomial over tasks (an upper bound on the fixed-task SE)'} if single else {}),
            'ci_task_bootstrap_95': bootstrap(list(means.values()))}


def regrade_index(regrade_dir):
    """(campaign root, task, attempt) -> regrade row, with each cell's reward filled from regrades.json by key."""
    doc = read(Path(regrade_dir) / 'attempts.json', {}) or {}
    grades = read(Path(regrade_dir) / 'regrades.json', {}) or {}
    out = {}
    for r in doc.get('rows', []):
        if not r.get('task'):
            continue
        for c in CELLS:
            cell = r.get(c)
            if isinstance(cell, dict) and cell.get('reward') is None and cell.get('key') in grades:
                grade = grades[cell['key']]
                if grade.get('reward') is not None:
                    cell['reward'] = grade['reward']
                elif grade.get('exception') == 'VerifierTimeoutError':
                    # the task's own verifier limit (v1.1 task.toml [verifier] timeout_sec = 1800): the patch's tests
                    # did not finish, which the benchmark scores as a failure; the oracle passes in time (gate g1)
                    cell['reward'], cell['how'] = 0, 'verifier_timeout'
        out[(str(Path(r['campaign'])), r['task'], r['attempt'])] = r
    return out


class TestIndex:
    """Where each graded patch's own test counts live (v1.1's verifier/reward.json: f2p = the task's new tests,
    p2p = its base tests): regrade keys -> trial (this regrade first, then the sibling batches it reused), and the
    no-op gate's result per task (an empty patch's base tests)."""

    def __init__(self, regrade_dir):
        here = Path(regrade_dir)
        self.trials = {}
        for d in [here] + sorted(p for p in here.parent.iterdir() if p.is_dir() and p != here):
            for key, g in (read(d / 'regrades.json', {}) or {}).items():
                if g.get('reward') is not None and g.get('trial') and key not in self.trials:
                    self.trials[key] = g['trial']
        self.noop = {}
        for rj in sorted(Path(NOOP_GATES).glob('g*/jobs/nop/*/verifier/reward.json')):
            self.noop.setdefault(rj.parents[1].name.rsplit('__', 1)[0], read(rj))


def green(rj):
    return bool(rj) and (not rj.get('p2p_total') or rj.get('p2p_passed') == rj.get('p2p_total'))


def tests_detail(idx, row, col='allwork_10800'):
    """The graded cell's test counts: {'f2p', 'all_new', 'base_green', 'source'}, {'missing': ...}, or None when the
    cell is not graded. A verifier timeout is a failure on all three (as in the headline); an empty patch passes no new
    test, its base tests as the untouched repo (no-op gate)."""
    if row is None or not row.get('resolved'):
        return None
    cell = row.get(col)
    if not isinstance(cell, dict) or cell.get('reward') is None:
        return None
    how = cell.get('how') or ''
    if how == 'verifier_timeout':
        return {'f2p': 0.0, 'all_new': False, 'base_green': False, 'source': 'verifier_timeout'}
    if how.endswith('empty'):
        return {'f2p': 0.0, 'all_new': False, 'base_green': green(idx.noop.get(row['task'])), 'source': 'empty'}
    key = cell.get('key') or cell.get('prior_key')
    if key:
        trial, source = idx.trials.get(key), 'regrade'
    elif how.startswith('ended_before_cut') or how in ('same_as_final', 'run'):
        trial, source = row.get('trial'), 'run'
    else:
        trial, source = None, how
    rj = read(Path(trial) / 'verifier' / 'reward.json') if trial else None
    if not rj or not rj.get('f2p_total'):
        return {'missing': source}
    return {'f2p': rj['f2p_passed'] / rj['f2p_total'], 'all_new': rj['f2p_passed'] == rj['f2p_total'],
            'base_green': green(rj), 'source': source}


def tests_row(idx, rg, recs, sel):
    """Secondary metric (ev2-mochi 12-06): the task's new tests passing (mean fraction), all new tests passing, base
    tests staying green, on the headline cell, per task and overall."""
    by_task, missing = collections.defaultdict(list), collections.Counter()
    for s in sel:
        d = tests_detail(idx, graded(rg, recs, s))
        if d is None:
            continue
        if 'missing' in d:
            missing[d['missing']] += 1
            continue
        by_task[s[0]].append(d)
    if not by_task:
        return None, {}
    per_task = {t: {m: sum(float(d[m]) for d in v) / len(v) for m in ('f2p', 'all_new', 'base_green')} | {'n': len(v)}
                for t, v in by_task.items()}
    out = {'graded': sum(len(v) for v in by_task.values()), 'missing': dict(missing)}
    for m, name in (('f2p', 'new_tests_pass_fraction'), ('all_new', 'all_new_tests_pass'),
                    ('base_green', 'base_tests_green')):
        vals = [float(d[m]) for v in by_task.values() for d in v]
        out[name] = {'mean': sum(vals) / len(vals), 'task_mean': sum(pt[m] for pt in per_task.values()) / len(per_task),
                     'ci_task_bootstrap_95': bootstrap([pt[m] for pt in per_task.values()])}
    return out, per_task


def paired_models(a, b):
    """Row a minus row b by task (each task's mean over its graded attempts; k=1 against k=4 compares a draw with the
    per-task mean, unbiased for the per-task expectation), over the tasks both rows graded; task bootstrap."""
    out = {'a': a['model'], 'b': b['model']}
    for name, key in (('headline', 'headline'), ('new_tests_pass_fraction', 'f2p'), ('all_new_tests_pass', 'all_new'),
                      ('base_tests_green', 'base_green')):
        pa, pb = a.get('per_task') or {}, b.get('per_task') or {}
        common = sorted(t for t in pa if t in pb and pa[t].get(key) is not None and pb[t].get(key) is not None)
        if not common:
            out[name] = None
            continue
        diffs = [pa[t][key] - pb[t][key] for t in common]
        out[name] = {'tasks': len(common), 'a': sum(pa[t][key] for t in common) / len(common),
                     'b': sum(pb[t][key] for t in common) / len(common), 'a_minus_b': sum(diffs) / len(diffs),
                     'ci_task_bootstrap_95': bootstrap(diffs)}
    return out


def f_only_report(arm_f, attempts=None):
    """An arm-F-only row's slots and tokens (what synth.branch.report gives for arm F, without an arm C: report(F, F)
    reads arm F's own generations as replays). Tokens: the branch outcomes' prefix + suffix, over the row's attempts;
    tokens_all_attempts over every attempt the campaign ran (k=1 rows: the extras and the cancelled draws too)."""
    mf, rf = _items(arm_f)
    tasks, k = mf.get('tasks') or [], int(mf.get('attempts_per_task') or 0)
    complete = upstream_complete(arm_f)
    slots, tok, tok_all = [], collections.Counter(), collections.Counter()
    for task in tasks:
        for a in range(k):
            o = read_outcome(arm_f, task, a, complete) or {}
            used = dict(prompt=int(o.get('prefix_prompt_tokens') or 0) + int(o.get('suffix_prompt_tokens') or 0),
                        completion=int(o.get('prefix_completion_tokens') or 0) + int(o.get('suffix_completion_tokens') or 0))
            tok_all.update(used)
            if attempts is None or a in attempts:
                tok.update(used)
                slots.append({'task': task, 'attempt': a, 'branched': o.get('branched'), 'valid': True,
                              'state_risk': False})
    return {'slots': slots, 'k': len(attempts) if attempts is not None else k, 'branching': {},
            'arms': {'F': {'tokens': dict(tok), 'tokens_all_attempts': dict(tok_all)}}}


def value(row, col):
    """(reward or None, why ungraded)."""
    if row is None:
        return None, 'no_regrade_row'
    if not row.get('resolved'):
        return None, f"unresolved:{row.get('unresolved_reason') or 'unknown'}"
    cell = row.get(col)
    if not isinstance(cell, dict):
        return None, 'no_cell'
    return cell.get('reward'), (None if cell.get('reward') is not None else cell.get('how') or 'pending')


def parse_root(spec):
    """'<root>[@<a>=<A>[:<a>=<A>...]]' -> (root, {a: A}): the campaign's attempt a stands for the row's attempt A."""
    root, _, amap = spec.strip().partition('@')
    return str(Path(root)), {int(a): int(b) for a, b in (x.split('=') for x in amap.split(':') if x)}


def records(roots):
    """(task, row attempt) -> (campaign root, canonical-or-last record). roots: [(root, attempt map)], later campaigns
    (supplements, reruns) replacing earlier ones on the same slot. The record keeps its campaign's own attempt."""
    out = {}
    for root, amap in roots:
        for r in (read(Path(root) / 'eval' / 'manifest.json', {}) or {}).get('records', []):
            out[(r['task'], amap.get(r['attempt'], r['attempt']))] = (root, r)
    return out


def graded(rg, recs, s):
    """The regrade row of slot s (by its campaign's own attempt), or None."""
    if s not in recs:
        return None
    root, r = recs[s]
    return rg.get((root, s[0], r['attempt']))


def midrun(g):
    return g.get('failure_phase') != 'pre_agent' or bool(g.get('model_requests')) or bool(g.get('interrupted'))


def duration(g):
    if g.get('assigned_at') and g.get('finished_at'):
        return g['finished_at'] - g['assigned_at']
    return None


def redraws(recs, outcome):
    """redrawn_after_kill and its sensitivity bound. outcome: (task, attempt) -> headline 0/1 or None."""
    mid, pre, killed_after = [], 0, {}
    done = []   # (duration of the canonical draw, outcome) of graded slots that were not redrawn mid-run
    for key, (_, r) in recs.items():
        gens = r.get('generations') or []
        early = [g for g in gens if g.get('id') != r.get('canonical_id')] if r.get('resolved') else gens[:-1]
        killed = [g for g in early if midrun(g)]
        if killed:
            mid.append(key)
            killed_after[key] = max(duration(g) or 0 for g in killed)
        elif early:
            pre += 1
        if not killed and outcome.get(key) is not None:
            canon = next((g for g in gens if g.get('id') == r.get('canonical_id')), None)
            if canon and duration(canon) is not None:
                done.append((duration(canon), outcome[key]))
    graded_mid = [k for k in mid if outcome.get(k) is not None]
    rest = [outcome[k] for k in outcome if outcome[k] is not None and k not in set(mid)]
    out = {'mid_run': len(mid), 'mid_run_graded': len(graded_mid), 'pre_agent_only': pre,
           'score_redrawn': (sum(outcome[k] for k in graded_mid) / len(graded_mid)) if graded_mid else None,
           'score_rest': (sum(rest) / len(rest)) if rest else None, 'bound_pp': 0.0}
    if graded_mid and rest:
        def p_long(d):
            longer = [o for t, o in done if t >= d]
            return sum(longer) / len(longer) if longer else 1.0   # no completed draw that long: assume a pass
        actual = (sum(rest) + sum(outcome[k] for k in graded_mid)) / (len(rest) + len(graded_mid))
        bound = (sum(rest) + sum(p_long(killed_after[k]) for k in graded_mid)) / (len(rest) + len(graded_mid))
        out['bound_pp'] = 100 * (bound - actual)
    return out


def condor_hours(job_ids):
    """GPU-hours of finished or running jobs: (end - start) × RequestGpus, from condor_q / condor_history."""
    total, jobs = 0.0, []
    for jid in job_ids:
        out = ''
        for cmd in (['condor_q', jid, '-af', 'JobCurrentStartDate', 'EnteredCurrentStatus', 'JobStatus', 'RequestGpus'],
                    ['condor_history', jid, '-limit', '1', '-af', 'JobCurrentStartDate', 'EnteredCurrentStatus',
                     'JobStatus', 'RequestGpus']):
            try:
                out = subprocess.run(cmd, capture_output=True, text=True, timeout=120).stdout.strip()
            except (OSError, subprocess.TimeoutExpired):
                out = ''
            if out:
                break
        if not out:
            jobs.append({'job_id': jid, 'hours': None})
            continue
        start, entered, status, gpus = (out.split() + ['undefined'] * 4)[:4]
        if start in ('undefined', '0'):
            jobs.append({'job_id': jid, 'hours': 0.0, 'note': 'never started'})
            continue
        end = time.time() if status == '2' else float(entered)
        h = max(0.0, end - float(start)) / 3600 * float(gpus if gpus not in ('undefined', '') else 1)
        total += h
        jobs.append({'job_id': jid, 'gpu_hours': round(h, 3), 'running': status == '2'})
    return total, jobs


def serving_jobs(root):
    return [r['job_id'] for r in (read(p) for p in sorted((Path(root) / 'ops' / 'jobs').glob('serving-*-submission.json')))
            if r and r.get('job_id')]


def arm_row(model, arm, roots, rg, rep_rows, keep, tokens, tasks, k, attempts=None, tidx=None):
    """One table row. roots: [(root, attempt map)]; rep_rows: report rows keyed (task, attempt) -> (C campaign root,
    row); keep: slot filter; attempts: the row's attempt indices (k=1 rows: {0}); tidx: TestIndex for the secondary
    metric."""
    recs = {s: v for s, v in records(roots).items() if attempts is None or s[1] in attempts}
    reruns = {root for root, amap in roots if amap}
    slots = sorted(recs)
    sel = [s for s in slots if keep(s)]
    cells, missing = {}, {}
    for col in CELLS:
        vals, why = [], collections.Counter()
        for s in sel:
            v, reason = value(graded(rg, recs, s), col)
            vals.append((s[0], v))
            if v is None:
                why[reason] += 1
        cells[col] = cell_stats(vals, len(sel))
        cells[col]['verifier_timeouts_as_fail'] = n_to = sum(
            ((graded(rg, recs, s) or {}).get(col) or {}).get('how') == 'verifier_timeout' for s in sel)
        # sensitivity (coordinator 12-05): the timeouts left out rather than scored 0
        cells[col]['score_without_verifier_timeouts'] = (cells[col]['passed'] / (cells[col]['graded'] - n_to)
                                                         if cells[col]['graded'] > n_to else None)
        missing[col] = dict(why.most_common())
    head = {s: value(graded(rg, recs, s), 'allwork_10800')[0] for s in sel}
    unc = [g.get('uncommitted') for g in (graded(rg, recs, s) for s in sel) if g]
    frozen = [read(Path(r) / 'ops' / 'campaign.json', {}) or {} for r, _ in roots]
    tests, per_task = tests_row(tidx, rg, recs, sel) if tidx else (None, {})
    head_task = collections.defaultdict(list)
    for s, v in head.items():
        if v is not None:
            head_task[s[0]].append(int(v >= 1))
    for t, v in head_task.items():
        per_task.setdefault(t, {})['headline'] = sum(v) / len(v)
        per_task[t]['n_headline'] = len(v)
    return {'model': model, 'arm': arm, 'score_basis': 'all work at 10,800 s (worktree diff graded as if committed, '
            'DeepSWE v1.1 verifier), pass@1 over graded slots',
            **{key: cells['allwork_10800'][key] for key in ('score', 'ci_fixed_task_95', 'ci_task_bootstrap_95',
                                                             'coverage', 'lower_bound', 'passed', 'graded',
                                                             'expected', 'verifier_timeouts_as_fail',
                                                             'score_without_verifier_timeouts')},
            'missing': missing['allwork_10800'],
            'official_committed_10800': {**cells['committed_10800'], 'missing': missing['committed_10800']},
            'committed_21600': {**cells['committed_final'], 'missing': missing['committed_final']},
            'allwork_21600': {**cells['allwork_final'], 'missing': missing['allwork_final']},
            'uncommitted_share': (sum(bool(u) for u in unc if u is not None) / max(1, sum(u is not None for u in unc)))
            if unc else None,
            'n_tasks': len(tasks), 'k': k, 'slots': {'frozen': len(tasks) * k, 'in_row': len(sel)},
            'attempts': {'expected': len(slots), 'resolved': sum(bool(recs[s][1].get('resolved')) for s in slots)},
            'redrawn_after_kill': redraws({s: recs[s] for s in sel}, {s: (None if v is None else int(v >= 1))
                                                                     for s, v in head.items()}),
            'redrawn_after_kill_all_slots': redraws(recs, {})['mid_run'],
            'rerun_mcar': sum(recs[s][0] in reruns for s in sel),
            **{key: sum(bool((graded(rg, recs, s) or {}).get(key)) for s in sel)
               for key in ('tail_cut_as_cap', 'tail_cut_after_snapshot')},
            'tokens': tokens, 'run_ids': [f.get('id') for f in frozen], 'roots': [r for r, _ in roots],
            **({'attempts_in_row': sorted(attempts)} if attempts is not None else {}),
            'secondary_tests': tests, 'per_task': dict(sorted(per_task.items()))}


def gap_only(row):
    """The row's headline without its rerun slots (coordinator 12-05: the gap-only value as a sensitivity)."""
    return {key: row[key] for key in ('score', 'graded', 'expected', 'ci_fixed_task_95', 'ci_task_bootstrap_95')}


def summarize(specs, regrade_dir, out, pairs=()):
    """regrade_dir: one dir, or several (rows from different regrades, e.g. the frozen rows' final regrade next to a
    later row's; each campaign's rows come from the regrade that holds them)."""
    dirs = [regrade_dir] if isinstance(regrade_dir, (str, Path)) else list(regrade_dir)
    rg = {}
    for d in dirs:
        rg.update(regrade_index(d))
    tidx = TestIndex(dirs[0])
    regrade_dir = dirs[0] if len(dirs) == 1 else [str(d) for d in dirs]
    table = []
    for spec in specs:
        model, f_field, c_field, serving, *opts = spec.split('|')
        opts = dict(o.split('=', 1) for o in opts if '=' in o)
        attempts = {int(x) for x in opts['attempts'].split(',')} if opts.get('attempts') else None
        f_roots = [parse_root(x) for x in f_field.split('+')]
        arm_f = f_roots[0][0]
        c_roots = [] if c_field.strip() in ('', '-') else [parse_root(x) for x in c_field.split(',')]
        reruns = {r for r, amap in f_roots + c_roots if amap}
        # each arm C against its own arm F (branch.replay_from: the main arm F, or a rerun's)
        reps = []
        for c, amap in c_roots:
            replay_from = ((read(Path(c) / 'ops' / 'campaign.json', {}) or {}).get('branch') or {}).get('replay_from')
            reps.append((c, amap, report(Path(replay_from or arm_f), Path(c))))
        if not reps:
            reps = [(None, amap, f_only_report(Path(f), attempts)) for f, amap in f_roots]
        rows = {}
        for c, amap, rep in reps:   # later campaigns (supplements, reruns) replace earlier ones on a slot
            for r in rep['slots']:
                rows[(r['task'], amap.get(r['attempt'], r['attempt']))] = (c, r)
        f_recs = records(f_roots)
        c_recs = records(c_roots)
        # a tail-cut arm C attempt (coordinator 12-05) has no canonical generation, so the report finds no replay for
        # it; its validity comes from the cut generation's replay summary, which the regrade row carries
        def cut(g):
            return bool(g) and bool(g.get('tail_cut_as_cap') or g.get('tail_cut_after_snapshot'))

        tail = {'F': {s for s in f_recs if cut(graded(rg, f_recs, s))}, 'C': set()}
        for s, (c, r) in list(rows.items()):
            g = graded(rg, c_recs, s) if c else None
            if cut(g):
                tail['C'].add(s)
                rows[s] = (c, {**r, 'tail_cut': True, 'state_risk': bool(g.get('state_risk')),
                               'valid': not r.get('upstream_invalid') and g.get('replay_state') == 'branched'})
        tasks = sorted({t for t, _ in rows} | {t for t, _ in f_recs})
        k = max((rep['k'] for _, amap, rep in reps if not amap), default=0)
        tok = {a: collections.Counter() for a in ('F', 'C')}
        for c, _, rep in reps:
            tok['F'].update(rep['arms']['F']['tokens'])
            if c:
                tok['C'].update(rep['arms']['C']['tokens'])
        comp = {a: tok[a].get('completion', 0) for a in ('F', 'C')}
        if serving == 'own':
            hours, jobs = condor_hours(serving_jobs(arm_f))
            gpu = {a: {'gpu_h': hours * comp[a] / max(1, sum(comp.values())), 'gpu_basis': 'H100 engine hours split '
                       'by completion tokens', 'engine_gpu_h_total': hours, 'serving_jobs': jobs} for a in ('F', 'C')}
        elif serving == 'pool':
            gpu = {a: {'gpu_h': comp[a] / POOL_TOK_S / 3600 * POOL_GPUS, 'gpu_basis': f'B200 share of the ds pool '
                       f'at {POOL_TOK_S:.0f} gen tok/s per {POOL_GPUS}-GPU server'} for a in ('F', 'C')}
        else:
            gpu = {a: {'gpu_h': None, 'gpu_basis': "shared engine (ev2-imoab); see tokens"} for a in ('F', 'C')}
        k = len(attempts) if attempts is not None else k
        f_row = arm_row(model, 'F', f_roots, rg, rows, lambda s: True, dict(tok['F']), tasks, k, attempts, tidx)
        f_row.update(gpu['F'])
        if not c_roots:
            all_tok = collections.Counter()
            for _, _, rep in reps:
                all_tok.update(rep['arms']['F'].get('tokens_all_attempts') or {})
            f_row['tokens_all_attempts'] = dict(all_tok)
        rerun_slots = {s for s, (root, _) in f_recs.items() if root in reruns}
        if tail['F']:
            f_row['sensitivity_without_tail_cut'] = gap_only(arm_row(model, 'F', f_roots, rg, rows,
                                                                     lambda s: s not in tail['F'], {}, tasks, k,
                                                                     attempts))
        if rerun_slots:
            f_row['sensitivity_gap_only'] = gap_only(arm_row(model, 'F', [x for x in f_roots if not x[1]], rg, rows,
                                                             lambda s: s not in rerun_slots, {}, tasks, k, attempts))
        branching = collections.Counter()
        for c, _, rep in reps:
            if c:
                for key in ('attempts', 'branched', 'replayed', 'reused_to_branch', 'early_divergence', 'invalid_diverged',
                            'invalid_upstream', 'state_risk_slots', 'state_risk_slots_at_replay', 'reclassified_slots',
                            'upstream_record_unreplayable', 'unresolved_replays'):   # the last two from #748
                    branching[key] += rep['branching'].get(key) or 0
        f_row['share_branched'] = (sum(r['branched'] is True for _, r in rows.values()) / len(rows)) if rows else None
        table.append(f_row)
        if not c_roots:
            continue
        # state risk under the current rules (#745, synth.branch report's default reclassification) is the headline;
        # as classified at replay time is the sensitivity (coordinator, 12-05), as is keeping every valid slot
        sets = {'reclassified': {s for s, (_, r) in rows.items() if r['valid'] and not r['state_risk']},
                'as_replayed': {s for s, (_, r) in rows.items()
                                if r['valid'] and not r.get('state_risk_at_replay', r['state_risk'])},
                'with_state_risk': {s for s, (_, r) in rows.items() if r['valid']}}

        def paired(slots):
            """arm F and arm C both graded (headline cell) on the same slots, and the difference."""
            pairs = []
            for s in sorted(slots):
                fv = value(graded(rg, f_recs, s), 'allwork_10800')[0]
                cv = value(graded(rg, c_recs, s), 'allwork_10800')[0]
                if fv is not None and cv is not None:
                    pairs.append((s[0], int(fv >= 1), int(cv >= 1)))
            if not pairs:
                return None
            by_task = collections.defaultdict(list)
            for t, fv, cv in pairs:
                by_task[t].append(cv - fv)
            return {'slots': len(pairs), 'F': sum(p[1] for p in pairs) / len(pairs),
                    'C': sum(p[2] for p in pairs) / len(pairs),
                    'C_minus_F': sum(p[2] - p[1] for p in pairs) / len(pairs),
                    'C_minus_F_task_bootstrap_95': bootstrap([sum(v) / len(v) for v in by_task.values()])}

        c_row = arm_row(model, 'C', c_roots, rg, rows, lambda s: s in sets['reclassified'], dict(tok['C']), tasks, k,
                        None, tidx)
        c_row.update(gpu['C'])
        c_row['score_basis'] += ('; valid exact replays without state risk under the current rules (#745 report-time '
                                 'reclassification), and shared slots')
        c_row['paired'] = paired(sets['reclassified'])
        for name in ('as_replayed', 'with_state_risk'):
            alt = arm_row(model, 'C', c_roots, rg, rows, lambda s, n=name: s in sets[n], {}, tasks, k)
            c_row[f'sensitivity_{name}'] = {**{key: alt[key] for key in ('score', 'graded', 'expected',
                                                                         'ci_fixed_task_95')},
                                            'paired': paired(sets[name])}
        c_rerun = {s for s, (root, _) in rows.items() if root in reruns}
        if c_rerun:
            keep = sets['reclassified'] - c_rerun
            alt = arm_row(model, 'C', [x for x in c_roots if not x[1]], rg, rows, lambda s: s in keep, {}, tasks, k)
            c_row['sensitivity_gap_only'] = {**gap_only(alt), 'paired': paired(keep)}
        if tail['C']:
            keep = sets['reclassified'] - tail['C']
            alt = arm_row(model, 'C', c_roots, rg, rows, lambda s: s in keep, {}, tasks, k)
            c_row['sensitivity_without_tail_cut'] = {**gap_only(alt), 'paired': paired(keep)}
        damaged = sorted((s, r.get('upstream_invalid')) for s, (_, r) in rows.items()
                         if r.get('record_unreplayable') or 'record' in str(r.get('upstream_invalid') or ''))
        c_row['armF_record_damage'] = {'count': len(damaged), 'slots': [{'task': t, 'attempt': a, 'reason': why}
                                                                        for (t, a), why in damaged]}
        c_row['share_branched'] = f_row['share_branched']
        c_row['branching'] = dict(branching)
        c_row['harbor_equivalent'] = next((rep.get('harbor_equivalent') for _, _, rep in reps
                                           if rep.get('harbor_equivalent')), None)
        table.append(c_row)
    by_model = {r['model']: r for r in table if r['arm'] == 'F'}
    pair_rows = [paired_models(by_model[a], by_model[b]) for a, b in (x.split('|') for x in pairs)
                 if a in by_model and b in by_model]
    doc = {'benchmark': 'DeepSWE v1.1 (datacurve-ai/deep-swe @0b9fabbb), 113 tasks × k=4', 'updated_at': time.time(),
           'regrade': str(regrade_dir), 'rows': table, 'pairs': pair_rows}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(doc, indent=1) + '\n')
    md = markdown(table) + '\n' + markdown_secondary(table, pair_rows)
    Path(out).with_suffix('.md').write_text(md)
    print(md)
    return doc


def pct(x):
    return '-' if x is None else f'{100 * x:.1f}'


def markdown(rows):
    lines = ['| model | arm | **all work 10,800 s** (headline) | ±fixed-task | bootstrap 95% | graded/slots (timeouts as 0) | '
             'lower bound | official committed 10,800 s | committed 21,600 s | all work 21,600 s | C paired: F / Δ | C as replayed: C / Δ | '
             'n_tasks | k | resolved/expected | share branched | redrawn mid-run (bound pp) | GPU-h | run id |',
             '|' + '---|' * 19]
    for r in rows:
        bs, off = r['ci_task_bootstrap_95'], r['official_committed_10800']
        p = r.get('paired')
        q = (r.get('sensitivity_as_replayed') or {}).get('paired')
        rd = r['redrawn_after_kill']
        lines.append(
            f"| {r['model']} | {r['arm']} | **{pct(r['score'])}** | {pct(r['ci_fixed_task_95'])} | "
            f"{'-' if not bs else pct(bs[0]) + '-' + pct(bs[1])} | {r['graded']}/{r['expected']} ({r['verifier_timeouts_as_fail']}) | {pct(r['lower_bound'])} | "
            f"{pct(off['score'])} | {pct(r['committed_21600']['score'])} | {pct(r['allwork_21600']['score'])} | "
            f"{'-' if not p else pct(p['F']) + ' / ' + ('+' if p['C_minus_F'] >= 0 else '') + pct(p['C_minus_F'])} | "
            f"{'-' if not q else pct(q['C']) + ' / ' + ('+' if q['C_minus_F'] >= 0 else '') + pct(q['C_minus_F'])} | "
            f"{r['n_tasks']} | {r['k']} | {r['attempts']['resolved']}/{r['attempts']['expected']} | "
            f"{pct(r.get('share_branched'))} | {rd['mid_run']} ({rd['bound_pp']:+.1f}){'; rerun ' + str(r['rerun_mcar']) if r.get('rerun_mcar') else ''}{'; tail cut ' + str(r['tail_cut_as_cap']) if r.get('tail_cut_as_cap') else ''} | "
            f"{'-' if r.get('gpu_h') is None else format(r['gpu_h'], '.2f')} | {', '.join(x for x in r['run_ids'] if x)} |")
    return '\n'.join(lines) + '\n'


def markdown_secondary(rows, pairs):
    """Secondary metric (the task's own tests on the headline cell) and model pairs."""
    lines = ['Secondary (headline cell, v1.1 reward.json): new tests passing (mean fraction) | all new tests pass | '
             'base tests green, each with its task bootstrap 95%.', '',
             '| model | arm | k | new tests passing | all new pass | base green | graded |', '|---|---|---|---|---|---|---|']
    for r in rows:
        t = r.get('secondary_tests')
        if not t:
            continue
        cell = lambda m: f"{pct(t[m]['mean'])} [{pct(t[m]['ci_task_bootstrap_95'][0])}, {pct(t[m]['ci_task_bootstrap_95'][1])}]"
        lines.append(f"| {r['model']} | {r['arm']} | {r['k']} | {cell('new_tests_pass_fraction')} | "
                     f"{cell('all_new_tests_pass')} | {cell('base_tests_green')} | {t['graded']} |")
    if pairs:
        lines += ['', 'Paired by task (A − B; per-task means, tasks both graded; task bootstrap 95%):', '',
                  '| A | B | tasks | headline A − B | new tests passing A − B | all new pass A − B | base green A − B |',
                  '|---|---|---|---|---|---|---|']
        for p in pairs:
            def d(name):
                x = p.get(name)
                return '-' if not x else (f"{100 * x['a_minus_b']:+.1f} [{100 * x['ci_task_bootstrap_95'][0]:+.1f}, "
                                          f"{100 * x['ci_task_bootstrap_95'][1]:+.1f}]")
            n = (p.get('headline') or {}).get('tasks', '-')
            lines.append(f"| {p['a']} | {p['b']} | {n} | {d('headline')} | {d('new_tests_pass_fraction')} | "
                         f"{d('all_new_tests_pass')} | {d('base_tests_green')} |")
    return '\n'.join(lines) + '\n'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--row', action='append', required=True,
                   help='"model|arm F root|arm C root[,arm C root...] or -|own|pool|shared"')
    p.add_argument('--regrade', action='append', required=True,
                   help='the final regrade dir (attempts.json + regrades.json); repeat for rows from several regrades')
    p.add_argument('--pair', action='append', default=[], help='"<model A>|<model B>": arm F rows, A - B by task')
    p.add_argument('--out', required=True)
    a = p.parse_args()
    summarize(a.row, a.regrade if len(a.regrade) > 1 else a.regrade[0], a.out, a.pair)


if __name__ == '__main__':
    main()
