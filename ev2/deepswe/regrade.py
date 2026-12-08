"""Grade the patches of finished DeepSWE eval attempts in the benchmark's own pristine verifier (ev2).

Four cells per attempt (user, 12-04: the headline is v1.1 graded on the working tree; official committed-only second,
both always reported; the official limit is 10,800 s):
  allwork_10800    HEADLINE. All work at 10,800 s of agent time: the worktree diff (committed or not, untracked files
                   included) from the patch snapshot (<trial>/agent/patch-snapshot/model.10800s.patch, the task's own
                   collect hooks run in the sandbox; synth/collect_snapshot.py), graded as if committed.
  committed_10800  OFFICIAL v1.1. The committed diff (`git diff <base> HEAD`) at 10,800 s.
  committed_final  The run's own reward: the committed diff at the end of the harness's 21,600 s limit.
  allwork_final    The final worktree diff, graded as if committed.
An attempt whose agent ended before the cut has the same patches at the cut as at the end.

Worktree diffs are cleaned against the task's no-op run (gate g1): files that are tracked but match .gitignore read as
deletions under the diagnostic hook's first, empty private index (15 of 70 images), so a section byte-equal to the
no-op's is dropped. (Bundles built after 12-04 seed that index from the repository's own; the cleaning then finds
nothing.)

A candidate byte-equal to the final committed diff reuses the run's reward. An empty one scores 0 (the gate: every
untouched repository scores 0). Every other candidate becomes an oracle task: the eval task plus solution/solve.sh,
which applies the candidate to the base and commits it as upstream's reference solve.sh does, then the task's own
collect hook and separate verifier grade it (the official path, unchanged). A candidate that does not apply leaves its
cell unresolved (`apply_exit`), never 0.

  python -m ev2.deepswe.regrade plan --campaign <root> [...] --bundle <eval tar> --noop-gate <gate dir> [--regrade-all TASK ...] --out <dir>
      -> <dir>/attempts.json (one row per canonical attempt) and <dir>/regrade.tar (tasks/<task>__<key>/ ...)
  python -m ev2.deepswe.regrade submit --out <dir> [--nconc 12] [--dry-run]   (CPU condor job, oracle agent)
  python -m ev2.deepswe.regrade collect --out <dir>   -> <dir>/regrades.json; fills attempts.json rewards
"""
import argparse
import hashlib
import io
import json
import math
import re
import tarfile
from datetime import datetime
from pathlib import Path

from synth.collect_snapshot import split

CUT = 10800
CELLS = ('allwork_10800', 'committed_10800', 'committed_final', 'allwork_final')
HEADLINE, OFFICIAL = 'allwork_10800', 'committed_10800'
SOLVE = '''#!/bin/bash
# ev2 regrade: the candidate patch (a `git diff <base> HEAD` or worktree diff of an eval attempt), committed the way
# upstream's reference solve.sh commits the reference patch. Only committed work is graded (v1.1).
cd /app
git config --global --add safe.directory /app
git apply --binary --whitespace=nowarn /solution/candidate.patch
echo "ev2-apply-exit $?"
git checkout -b ev2/regrade 2>/dev/null || true
git add -A
git -c user.name="ev2" -c user.email="ev2@local" commit -q --no-verify -m "ev2 regrade candidate" || true
'''


def read(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def trial_dir(raw):
    """The Harbor trial of an attempt's raw dir (the one with a result.json)."""
    hits = sorted(Path(raw).glob('*/*/result.json')) or sorted(Path(raw).glob('**/result.json'))
    hits = [h for h in hits if (h.parent / 'verifier').exists() or (h.parent / 'agent').exists()]
    return hits[-1].parent if hits else None


def blob(path):
    try:
        return Path(path).read_bytes()
    except OSError:
        return None


def final_artifact(trial, name):
    """A final collect-hook output: Harbor copies /logs/artifacts to <trial>/artifacts/logs/artifacts/."""
    for rel in ('artifacts/logs/artifacts', 'artifacts'):
        data = blob(Path(trial) / rel / name)
        if data is not None:
            return data
    return None


def sections(patch):
    """A git diff split into its per-file sections (each starting at `diff --git `)."""
    if not patch:
        return []
    starts = [m.start() for m in re.finditer(rb'(?m)^diff --git ', patch)]
    if not starts or starts[0] != 0:
        starts = [0] + starts
    return [patch[a:b] for a, b in zip(starts, starts[1:] + [len(patch)])]


def clean(patch, noop):
    """`patch` without the sections byte-equal to one of the task's no-op worktree diff."""
    if patch is None or not noop:
        return patch
    drop = set(sections(noop))
    return b''.join(s for s in sections(patch) if s not in drop)


def noop_patches(gates):
    """{task: no-op worktree.patch bytes} from oracle-gate dirs (jobs/nop/<trial>/), by result.json task_name."""
    out = {}
    for gate in gates or []:
        for res in sorted(Path(gate).glob('jobs/nop/*/result.json')):
            r = read(res) or {}
            data = final_artifact(res.parent, 'worktree.patch')
            if r.get('task_name') and data is not None:
                out[r['task_name'].split('/')[-1]] = data
    return out


def agent_seconds(trial):
    """The agent's run time from the trial's result.json (agent_execution started_at -> finished_at), or None."""
    ae = (read(Path(trial) / 'result.json', {}) or {}).get('agent_execution') or {}
    try:
        start, end = (datetime.fromisoformat(ae[k].replace('Z', '+00:00')) for k in ('started_at', 'finished_at'))
    except (KeyError, TypeError, AttributeError, ValueError):
        return None
    return (end - start).total_seconds()


def candidates(trial, noop=None):
    """Final committed and worktree diffs, and the cut's, with the snapshot state; worktree diffs cleaned (clean).
    An unreadable snapshot.json (a Lustre EIO can leave it 0-byte) loses the cut state; when the trial's own result.json
    shows the agent ended well before the cut, the state is agent_ended_first all the same (cut_inferred)."""
    t = Path(trial)
    snap = read(t / 'agent' / 'patch-snapshot' / 'snapshot.json', {}) or {}
    cut = next((c for c in snap.get('cuts', []) if int(c.get('cut_sec', 0)) == CUT), None)
    framed = blob(t / 'agent' / 'patch-snapshot' / f'model.{CUT}s.patch')
    at_cut = split(framed) if framed is not None else {}
    state, inferred = cut and cut.get('state'), False
    if not snap:
        ran = agent_seconds(t)
        if ran is not None and 0 <= ran < CUT - 60:
            state, inferred = 'agent_ended_first', True
    return {'final_model': final_artifact(t, 'model.patch'),
            'final_worktree': clean(final_artifact(t, 'worktree.patch'), noop),
            'cut_state': state, 'cut_inferred': inferred, 'cut_model': at_cut.get('model.patch'),
            'cut_worktree': clean(at_cut.get('worktree.patch'), noop)}


def last_activity(raw, trial):
    """Epoch of the attempt's last model request (the Pi proxy's requests.jsonl) or Pi session write, whichever is
    later; None if neither is readable."""
    times = []   # the proxy logs live in raw/.pi-cont16k/<harbor dir>/ during the run, in raw/harbor/pi-cont16k/ after it
    for log in [*Path(raw).glob('.pi-cont16k/*/requests.jsonl'), *Path(raw).glob('harbor/pi-cont16k/requests.jsonl')]:
        try:
            lines = log.read_text().strip().splitlines()
            times.append(float(json.loads(lines[-1])['t']))
        except (OSError, ValueError, KeyError, IndexError):
            pass
    for session in Path(trial).glob('agent/pi/sessions/*.jsonl'):
        try:
            times.append(session.stat().st_mtime)
        except OSError:
            pass
    return max(times) if times else None


def tail_cut(raw, latest):
    """A live attempt the tail rule cut while its agent hung in a tool call (coordinator 12-05: no model request for
    >= 2 h; the cut is not redrawn). Harbor's cancellation skips the task's collect hooks, so the 10,800 s snapshot is
    its only state. When the agent's last activity precedes the snapshot, the snapshot is also its state at the cut and
    at the 21,600 s cap (the model cannot act while the tool hangs): tail_cut_as_cap. Otherwise only the 10,800 s cells
    are known (tail_cut_after_snapshot); without a taken snapshot nothing is."""
    trial = trial_dir(raw)
    if not trial:
        return None
    snap = read(trial / 'agent' / 'patch-snapshot' / 'snapshot.json', {}) or {}
    cut = next((c for c in snap.get('cuts', []) if int(c.get('cut_sec', 0)) == CUT), None)
    if not cut or cut.get('state') != 'taken':
        return None
    last, taken = last_activity(raw, trial), snap.get('updated_at')
    as_cap = last is not None and bool(taken) and last < taken
    return latest, raw, None, 'tail_cut_as_cap' if as_cap else 'tail_cut_after_snapshot'


def recover_attempt(root, record):
    """Find a finished rollout with lost export or grading and preserved patch artifacts, or a tail-cut hung one."""
    generations = record.get('generations') or []
    if not generations or any(g.get('status') == 'active' for g in generations):
        return None
    latest = max(generations, key=lambda g: g.get('retry', 0))
    if latest.get('infrastructure_failure') == 'TailCut':
        return tail_cut(root / 'eval' / 'raw' / latest['id'], latest)
    if latest.get('status') != 'finished' or latest.get('infrastructure_failure') or latest.get('interrupted'):
        return None
    if latest.get('exception_type') not in (None, 'VerifierTimeoutError', 'OSError'):
        return None
    raw = root / 'eval' / 'raw' / latest['id']
    result_path = latest.get('result_path')
    if not result_path or not Path(result_path).is_relative_to(raw):
        return None
    trial = Path(result_path).parent
    result = read(result_path, {}) or {}
    if (result.get('task_name', '').split('/')[-1] != record['task'] or not result.get('finished_at')
            or not (result.get('agent_execution') or {}).get('finished_at')):
        return None
    if any(final_artifact(trial, name) is None for name in ('model.patch', 'worktree.patch')):
        return None
    error = result.get('exception_info') or {}
    exception = error.get('exception_type')
    if latest.get('exception_type') != exception:
        return None
    reward = ((result.get('verifier_result') or {}).get('rewards') or {}).get('reward')
    if exception is None:
        if not isinstance(reward, (int, float)) or not math.isfinite(reward) or reward != latest.get('reward'):
            return None
        return latest, raw, reward, 'export_missing'
    if exception == 'VerifierTimeoutError':
        return latest, raw, None, 'verifier_timeout'
    traceback = error.get('exception_traceback') or ''
    if ('[Errno 5]' in (error.get('exception_message') or '') and 'in _run_separate_verifier' in traceback
            and 'in upload_artifacts' in traceback and (result.get('verifier') or {}).get('finished_at')):
        return latest, raw, None, 'verifier_artifact_io'
    return None


def attempts(root, *, recover_finished=False):
    """Canonical attempts of one campaign's eval manifest: (task, attempt, uid, raw dir, reward, shared_from)."""
    root = Path(root)
    m = read(root / 'eval' / 'manifest.json') or {}
    frozen = read(root / 'ops' / 'campaign.json') or {}
    source = Path(((frozen.get('branch') or {}).get('replay_from')) or root)
    for r in m.get('records', []):
        slot = {'task': r['task'], 'attempt': r['attempt']}
        if not r.get('resolved'):
            recovered = recover_attempt(root, r) if recover_finished else None
            if not recovered:
                status = (r.get('generations') or [{}])[-1]
                yield {**slot, 'resolved': False, 'unresolved_reason': status.get('infrastructure_failure')
                       or status.get('exception_type') or status.get('status') or 'not_run'}
                continue
            generation, raw, reward, recovery = recovered
            uid = generation['id']
        else:
            uid, reward, recovery = r['canonical_id'], r.get('reward'), None
            raw = next((p for p in (root / 'eval' / 'raw' / uid, source / 'eval' / 'raw' / uid) if p.exists()), None)
            generation = next((g for g in r.get('generations', []) if g['id'] == uid), {})
        replay = generation.get('branch') or {}
        if not replay and source != root and not r.get('shared_from') and raw:
            from synth.branch import replay_summary
            try:
                replay = replay_summary(raw) or {}
            except (OSError, ValueError):
                replay = {}
        yield {**slot, 'resolved': True, 'uid': uid, 'raw': raw and str(raw), 'reward': reward,
               'shared_from': r.get('shared_from'), 'recovery': recovery,
               'replay_state': replay.get('state'), 'state_risk': bool(replay.get('state_risk')),
               'requires_replay': source != root and not r.get('shared_from')}


def decide(final_reward, final_model, candidate):
    """(reward or None, how): reuse, empty, or regrade."""
    if candidate is None:
        return None, 'missing'
    if final_model is not None and candidate == final_model:
        return final_reward, 'same_as_final'
    if not candidate.strip():
        return 0.0, 'empty'
    return None, 'regrade'


def plan(campaigns, bundle, out, noop_gates=(), regrade_all=(), *,
         recover_finished=False, exclude_tasks=(), reuse_grades=()):
    """regrade_all: tasks whose run rewards are not to be trusted (a verifier defect in the run: harbor_ns kept the
    cluster proxy variables in v1.1's no-network verifier, which zeroed 6 oracles, PR #730). Every cell of theirs is
    graded by the regrade job, the final committed diff included, never taken from the run."""
    out = Path(out)
    regrade_all = set(regrade_all)
    exclude_tasks = set(exclude_tasks)
    previous = {}
    for path in reuse_grades:
        for key, result in json.loads(Path(path).read_text()).items():
            if result.get('reward') is not None or result.get('apply_exit') not in (None, 0):
                previous[key] = result
    out.mkdir(parents=True, exist_ok=True)
    src = tarfile.open(bundle)
    task_files = {}
    for m in src.getmembers():
        parts = m.name.split('/')
        if m.isfile() and len(parts) >= 3 and parts[0] == 'tasks':
            task_files.setdefault(parts[1], {})['/'.join(parts[2:])] = (m, src.extractfile(m).read())
    noops = noop_patches(noop_gates)
    rows, jobs = [], {}
    for root in campaigns:
        for a in attempts(root, recover_finished=recover_finished):
            row = {'campaign': str(root), **a}
            rows.append(row)
            reason = None
            if a['task'] in exclude_tasks:
                reason = 'scope_exclusion'
            elif a.get('requires_replay') and a.get('replay_state') != 'branched':
                reason = 'invalid_replay' if a['replay_state'] == 'diverged' else 'missing_replay_evidence'
            if reason:
                row.update({col: {'reward': None, 'how': reason} for col in CELLS})
                continue
            if not a['resolved'] or not a.get('raw'):
                continue
            trial = trial_dir(a['raw'])
            row['trial'] = trial and str(trial)
            if not trial:
                row.update({c: {'how': 'no_trial'} for c in CELLS})
                continue
            noop = noops.get(a['task'])
            row['noop_reference'] = noop is not None
            c = candidates(trial, noop)
            if a.get('recovery') == 'tail_cut_as_cap':   # the snapshot stands for the final state (tail_cut above)
                c.update(final_model=c['cut_model'], final_worktree=c['cut_worktree'])
                row['tail_cut_as_cap'] = True
            elif a.get('recovery') == 'tail_cut_after_snapshot':   # no final state: the final cells stay missing
                row['tail_cut_after_snapshot'] = True
            fm, fr = c['final_model'], a['reward']
            rerun = a['task'] in regrade_all or a.get('recovery') in ('verifier_timeout', 'verifier_artifact_io',
                                                                     'tail_cut_as_cap', 'tail_cut_after_snapshot')

            def dec(cand):
                if not rerun:
                    return decide(fr, fm, cand)
                return (None, 'missing') if cand is None else (0.0, 'empty') if not cand.strip() else (None, 'regrade')

            row['cut_state'] = c['cut_state']
            if c['cut_inferred']:
                row['cut_inferred'] = True   # snapshot.json unreadable; the agent ended before the cut (result.json)
            row['run_reward_regraded'] = rerun
            row['committed_final'] = dict(zip(('reward', 'how'), dec(fm))) if rerun else {'reward': fr, 'how': 'run'}
            row['allwork_final'] = dict(zip(('reward', 'how'), dec(c['final_worktree'])))
            row['uncommitted'] = None if c['final_worktree'] is None or fm is None else c['final_worktree'] != fm
            if c['cut_state'] == 'agent_ended_first':
                cut_model, cut_worktree = fm, c['final_worktree']
                row['committed_10800'] = ({'reward': row['committed_final']['reward'],
                                           'how': f"ended_before_cut:{row['committed_final']['how']}"} if rerun
                                          else {'reward': fr, 'how': 'ended_before_cut'})
            elif c['cut_state'] == 'taken':
                cut_model, cut_worktree = c['cut_model'], c['cut_worktree']
                row['committed_10800'] = dict(zip(('reward', 'how'), dec(cut_model)))
            else:   # no snapshot (failed, timed out, never written): the cut is unknown
                cut_model = cut_worktree = None
                row['committed_10800'] = {'reward': None, 'how': f'snapshot_{c["cut_state"]}'}
            row['allwork_10800'] = (dict(zip(('reward', 'how'), dec(cut_worktree))) if cut_worktree is not None
                                    else {'reward': None, 'how': row['committed_10800']['how'] if cut_model is None
                                          else 'missing'})
            if c['cut_state'] == 'agent_ended_first' and row['allwork_10800']['how'] != 'missing':
                row['allwork_10800']['how'] = f"ended_before_cut:{row['allwork_10800']['how']}"
            if noop is None:   # without the task's no-op diff a worktree diff may carry spurious deletions
                for col in ('allwork_10800', 'allwork_final'):
                    if row[col].get('how', '').endswith('regrade'):
                        row[col] = {'reward': None, 'how': 'no_noop_reference'}
            cands = {'committed_10800': cut_model, 'allwork_10800': cut_worktree, 'allwork_final': c['final_worktree'],
                     'committed_final': fm}
            for col, cand in cands.items():
                if not row[col].get('how', '').endswith('regrade'):
                    continue
                digest = hashlib.sha256(cand).hexdigest()
                key = f"{a['task']}__{digest[:16]}"   # the same patch of the same task is graded once
                if key in previous:
                    prior = previous[key]
                    row[col].update(reward=prior.get('reward'), prior_key=key,
                                    how='previous_regrade', apply_exit=prior.get('apply_exit'))
                    continue
                row[col]['key'] = key
                jobs.setdefault(key, (a['task'], cand))
    local = out / '.regrade.tar.partial'
    with tarfile.open(local, 'w') as tar:
        for key, (task, cand) in sorted(jobs.items()):
            files = {rel: data for rel, (m, data) in task_files[task].items() if not rel.startswith('solution/')}
            files['solution/solve.sh'] = SOLVE.encode()
            files['solution/candidate.patch'] = cand
            for rel, data in sorted(files.items()):
                info = tarfile.TarInfo(f'tasks/{key}/{rel}')
                info.size, info.mtime = len(data), 0
                info.mode = 0o755 if rel.endswith('.sh') else 0o644
                tar.addfile(info, io.BytesIO(data))
    local.replace(out / 'regrade.tar')
    (out / 'attempts.json').write_text(json.dumps({'campaigns': [str(c) for c in campaigns], 'bundle': str(bundle),
                                                   'cut_sec': CUT, 'cells': CELLS, 'headline': HEADLINE,
                                                   'official': OFFICIAL, 'noop_gates': [str(g) for g in noop_gates],
                                                   'noop_tasks': len(noops), 'regrade_all': sorted(regrade_all),
                                                   'n_regrade_tasks': len(jobs), 'rows': rows},
                                                  indent=1) + '\n')
    print(json.dumps({'attempts': len(rows), 'regrade_tasks': len(jobs)}))
    return rows, jobs


def apply_exit(trial):
    """The `ev2-apply-exit N` solve.sh printed (agent/oracle.txt), or None."""
    text = blob(Path(trial) / 'agent' / 'oracle.txt') or b''
    m = re.findall(rb'ev2-apply-exit (\d+)', text)
    return int(m[-1]) if m else None


def trial_key(result):
    """The regrade task dir (<task>__<sha16>) a trial ran: its task path. Not task_name, which is task.toml's
    `datacurve/<task>` and so the same for every candidate of a task."""
    for path in ((result.get('task_id') or {}).get('path'), ((result.get('config') or {}).get('task') or {}).get('path')):
        if path:
            return Path(path).name
    return None


def collect(out):
    """Oracle trials of the regrade job -> {key: reward}; fills attempts.json. A candidate that did not apply stays
    unresolved."""
    out = Path(out)
    res = {}
    for p in sorted((out / 'jobs').glob('*/*/result.json')):
        r = read(p) or {}
        if not r.get('trial_name') or r.get('finished_at') is None:
            continue
        key = trial_key(r)
        if key is None:
            continue
        exc = (r.get('exception_info') or {}).get('exception_type')
        reward = ((r.get('verifier_result') or {}).get('rewards') or {}).get('reward')
        code = apply_exit(p.parent)
        if exc or reward is None or code != 0:
            res.setdefault(key, {'reward': None, 'exception': exc, 'apply_exit': code, 'trial': str(p.parent)})
        else:
            res[key] = {'reward': reward, 'exception': None, 'apply_exit': 0, 'trial': str(p.parent)}
    (out / 'regrades.json').write_text(json.dumps(res, indent=1) + '\n')
    doc = read(out / 'attempts.json')
    for row in doc['rows']:
        for col in CELLS:
            cell = row.get(col) or {}
            if cell.get('key'):
                got = res.get(cell['key']) or {}
                cell['reward'] = got.get('reward')
                if got.get('apply_exit') not in (None, 0):
                    cell['apply_exit'] = got['apply_exit']
    (out / 'attempts.json').write_text(json.dumps(doc, indent=1) + '\n')
    missing = sum(1 for row in doc['rows'] for col in CELLS
                  if (row.get(col) or {}).get('key') and (row.get(col) or {}).get('reward') is None)
    bad_apply = sum(1 for r in res.values() if r.get('apply_exit') not in (None, 0))
    print(json.dumps({'graded': len(res), 'still_missing': missing, 'did_not_apply': bad_apply}))
    return res


def submit(out, nconc, cpus, memory_gib, disk_gib, bid, dry_run=False, extra_env=None, code_tar=None):
    """The gate's job (oracle agent only) over regrade.tar, from a frozen copy of the committed code (or code_tar: an
    earlier frozen copy, so a later batch grades with exactly the verifier code an earlier one used)."""
    from ev2.deepswe import gate
    return gate.submit(out, Path(out) / 'regrade.tar', None, nconc, cpus, memory_gib, disk_gib, bid, dry_run=dry_run,
                       script='ev2/deepswe/regrade_job.sh', batch='ev2-deepswe-regrade', extra_env=extra_env,
                       code_tar=code_tar)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('plan')
    s.add_argument('--campaign', action='append', required=True)
    s.add_argument('--bundle', required=True, help='the EVAL bundle tar the campaigns ran')
    s.add_argument('--noop-gate', action='append', default=[], help='oracle-gate dir with the no-op runs (jobs/nop)')
    s.add_argument('--regrade-all', action='append', default=[], metavar='TASK',
                   help="grade every cell of TASK in the regrade job, the run's own reward included (verifier defect)")
    s.add_argument('--recover-finished', action='store_true',
                   help='recover finished rollouts from Harbor when their export or verifier failed')
    s.add_argument('--exclude-task', action='append', default=[], metavar='TASK')
    s.add_argument('--reuse-grades', action='append', default=[], metavar='REGRADES_JSON')
    s.add_argument('--out', required=True)
    j = sub.add_parser('submit')
    j.add_argument('--out', required=True)
    j.add_argument('--nconc', type=int, default=12)
    j.add_argument('--cpus', type=int, default=32)
    j.add_argument('--memory-gib', type=int, default=512)
    j.add_argument('--disk-gib', type=int, default=1500)
    j.add_argument('--bid', type=int, default=61)
    j.add_argument('--env', action='append', default=[], help='KEY=VALUE for the job (e.g. HARBOR_NS_OFFLINE_NO_PROXY=1)')
    j.add_argument('--code-tar', help='an earlier frozen code tar (/data/aai/evals2/deepswe/code/<sha>.tar)')
    j.add_argument('--dry-run', action='store_true')
    c = sub.add_parser('collect')
    c.add_argument('--out', required=True)
    a = p.parse_args()
    if a.cmd == 'plan':
        plan(a.campaign, a.bundle, a.out, a.noop_gate, a.regrade_all, recover_finished=a.recover_finished,
             exclude_tasks=a.exclude_task, reuse_grades=a.reuse_grades)
    elif a.cmd == 'submit':
        submit(a.out, a.nconc, a.cpus, a.memory_gib, a.disk_gib, a.bid, a.dry_run, dict(e.split('=', 1) for e in a.env),
               a.code_tar)
    else:
        collect(a.out)


if __name__ == '__main__':
    main()
