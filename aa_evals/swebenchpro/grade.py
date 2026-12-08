"""SWE-bench Pro V2 grading for the ev2 two-arm eval: collect the agents' diffs from synth campaigns, re-grade them on
pristine images with the official verifier (V2's PatchReplay protocol), and score per model and arm.

  python -m aa_evals.swebenchpro.grade collect --grade-dir G --model NAME --arm F=<root> [--arm C=<root>]
  python -m aa_evals.swebenchpro.grade regrade --grade-dir G --v2 V2_DIR --run-id ID [--workers N --max-concurrent N]
  python -m aa_evals.swebenchpro.grade score --grade-dir G [--out summary.json]
  python -m aa_evals.swebenchpro.grade redrawn --grade-dir G --arm F=<prod root> [--arm C=<prod root>] [--out F]
  python -m aa_evals.swebenchpro.grade between --base G_A --other G_B [--arm F] [--out F]

collect  reads each campaign's eval/manifest.json (the resolved attempt per (task, attempt); arm C's shared rows point
         at arm F's attempt) and the attempt's trial dir:
           verifier/model.patch + capture.json   the final diff (tests/test.sh capture prefix, aa_evals/swebenchpro/bundle.py)
           verifier/reward.txt                   the in-sandbox official verifier (secondary)
           agent/patch-snapshot/                 the diff at the official 3,000 s cut (tb_agents/patch_snapshot.py)
           result.json                           agent start/finish (wall time)
         -> G/attempts.jsonl (one row per arm/task/attempt; rewritten each time).
regrade  builds a tar of re-grade task dirs for every non-empty patch not graded yet (key = <task>__<patch sha12>, so
         identical diffs are graded once) and starts a harbor_mswea `--agent oracle` run on it (pristine image, the
         official tests/test.sh, 1 CPU / 4 GB as declared). An empty patch scores 0 without a run.
score    joins attempts with the re-grade outcomes of every run in G/runs.json -> rows per (model, arm):
         pass@1 over tasks with the fixed-task 95% CI (headline; v0.3 rule) and a task-bootstrap CI, the official-cut
         (<= 3,000 s) score, the in-sandbox score and its agreement with the re-grade, the 99-task row without the
         infra-broken task, the listed flaky task, the share of attempts that reached the notice (F) / branched (C),
         missing grades; and per model the paired C - F difference with its fixed-task CI.
redrawn  campaign rule 12-05 (redrawn censored attempts): per row, the slots whose draw died mid-run and was
         redrawn (arm C inherits arm F's), their score against the rest, and the bound where each scores like
         the completed draws longer than its killed draw (pooled and same-task; agent start and assignment).
between  two models (one grade dir each, e.g. mochi-2b minus mochi-6b): the per-task mean difference over the tasks
         both graded, with the fixed-task 95% CI (both models' attempt noise; attempts are not paired across models).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

CUT_SEC = 3000          # V2 locked protocol: 50-minute agent budget
REPO = Path(__file__).resolve().parents[2]


def read(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(text)
    tmp.replace(path)


def sha(path: Path | None) -> str | None:
    if not path or not path.exists() or path.stat().st_size == 0:
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def iso(t):
    return datetime.fromisoformat(t.replace('Z', '+00:00')).timestamp() if t else None


def trial_dir(raw: Path) -> Path | None:
    """raw/<uid>/harbor/<task>__<suffix>/ (the Harbor trial dir; the newest if several)."""
    found = sorted((p for p in (raw / 'harbor').glob('*__*') if p.is_dir() and (p / 'result.json').exists()),
                   key=lambda p: p.stat().st_mtime)
    return found[-1] if found else None


# Install / network attempts in the agent phase (coordinator's package-proxy check, 12-04). The agent sandbox has no
# network (V2 task.toml agent.network_mode = "no-network"; harbor_ns: private netns, no slirp4netns, no package proxy),
# so every such command should fail; `reached` counts outputs that look like a download succeeded.
NET_CMD = re.compile(
    r'\b(pip3?|uv\s+pip|python3?\s+-m\s+pip)\s+(install|download)\b(?![^\n;&|]*(--no-index|\s-e\s+\.|\s--editable\s+\.))'
    r'|\b(npm|pnpm)\s+(install|i|ci|add)\b|\byarn\s+(add|install)\b|\bgo\s+(get|install|mod\s+download)\b'
    r'|\bcargo\s+(fetch|install|add)\b|\bgem\s+install\b|\bbundle\s+install\b|\bcomposer\s+(install|require)\b'
    r'|\bapt(-get)?\s+(update|install)\b|\bapk\s+add\b|\bcurl\s|\bwget\s|\bgit\s+(clone|fetch|pull)\s'
    r'|\bpoetry\s+(add|install)\b|\bconda\s+install\b')
NET_FAIL = re.compile(r'Temporary failure in name resolution|Could not resolve|Network is unreachable|Failed to establish'
                      r'|ENOTFOUND|EAI_AGAIN|dial tcp|Connection refused|No matching distribution|Could not fetch URL'
                      r'|Failed to connect|getaddrinfo|ECONNREFUSED|NewConnectionError|unable to access|Name or service',
                      re.I)
NET_OK = re.compile(r'Successfully installed|added \d+ packages?|Downloading https?://|Get:\d+ http|Saved \[|'
                    r'go: downloading|Fetched \d|Setting up \S+ \(|\d+ newly installed', re.I)


def net_scan(trial: Path) -> dict:
    """Bash commands of the agent's trajectory that install packages or reach the network, and whether any output
    looks like a download succeeded."""
    traj = read(trial / 'agent' / 'trajectory.json') or {}
    cmds = reached = failed = 0
    examples = []
    for step in traj.get('steps') or []:
        outs = {r.get('source_call_id'): str(r.get('content'))
                for r in ((step.get('observation') or {}).get('results') or [])}
        for call in step.get('tool_calls') or []:
            cmd = str((call.get('arguments') or {}).get('command') or '')
            if not NET_CMD.search(cmd):
                continue
            cmds += 1
            out = outs.get(call.get('tool_call_id'), '')
            ok, bad = bool(NET_OK.search(out)), bool(NET_FAIL.search(out))
            reached += ok and not bad
            failed += bad
            if len(examples) < 3:
                examples.append({'cmd': cmd[:200], 'ok': ok, 'fail': bad, 'out': out[-200:]})
    return {'commands': cmds, 'reached': reached, 'failed': failed, 'examples': examples}


def attempt_row(root: Path, uid: str, arm: str, trial: Path | None = None) -> dict:
    raw = root / 'eval' / 'raw' / uid
    t = trial or trial_dir(raw)
    row = {'uid': uid, 'campaign_root': str(root), 'raw': str(raw), 'trial': str(t) if t else None}
    if t is None:
        return {**row, 'error': 'no trial dir'}
    res = read(t / 'result.json', {}) or {}
    ae = res.get('agent_execution') or {}
    start, end = iso(ae.get('started_at')), iso(ae.get('finished_at'))
    row['agent_wall_sec'] = (end - start) if start and end else None
    vr = ((res.get('verifier_result') or {}).get('rewards') or {}).get('reward')
    row['insandbox_reward'] = vr
    final = t / 'verifier' / 'model.patch'
    row['final_patch'] = str(final) if final.exists() else None
    row['final_sha'] = sha(final)
    row['capture'] = read(t / 'verifier' / 'capture.json')
    snap = read(t / 'agent' / 'patch-snapshot' / 'snapshot.json')
    cut = None
    if snap:
        recs = snap.get('cuts') if isinstance(snap, dict) and 'cuts' in snap else snap
        for r in (recs if isinstance(recs, list) else [recs]):
            if r and float(r.get('cut_sec', -1)) == CUT_SEC:
                cut = r
    row['cut_state'] = (cut or {}).get('state') if snap else 'no_snapshot'
    cp = t / 'agent' / 'patch-snapshot' / f'model.{CUT_SEC}s.patch'
    row['cut_patch'] = str(cp) if cp.exists() else None
    row['cut_sha'] = sha(cp)
    row['net'] = net_scan(t)
    br = read(next(iter(sorted(raw.glob('harbor/**/branch-replay.json'))), None) or '/nonexistent')
    if br:
        row['branch_replay'] = {k: br.get(k) for k in ('state', 'served', 'diverged', 'branched', 'live_requests')}
    return row


def last_request(root: Path, rec: dict) -> float | None:
    """Epoch of an arm-F slot's last model request: the branch record's exchanges, else the Pi proxy's requests.jsonl
    of its latest draw; None if neither is readable."""
    times = []
    try:
        for line in open(root / 'eval' / 'branch' / f"{rec['task']}__a{rec['attempt']}" / 'exchanges.jsonl',
                         errors='replace'):
            try:
                times.append(float(json.loads(line)['time']))
            except (ValueError, KeyError, TypeError):
                pass
    except OSError:
        pass
    if not times:
        gens = rec.get('generations') or []
        if gens:
            latest = max(gens, key=lambda g: g.get('retry', 0))
            for log in (root / 'eval' / 'raw' / latest['id']).glob('.pi-cont16k/*/requests.jsonl'):
                try:
                    times.append(float(json.loads(log.read_text().strip().splitlines()[-1])['t']))
                except (OSError, ValueError, KeyError, IndexError):
                    pass
    return max(times) if times else None


def tail_cut_row(root: Path, rec: dict, arm: str, loops: frozenset = frozenset()) -> dict | None:
    """An attempt the tail rule cut (evalcoord 12-06: at campaign end every live attempt had made no model request
    for >= 2 h and had its 3,000 s snapshot; cut, not redrawn). Harbor's cancellation skips the collect hook, so the
    3,000 s snapshot is its only state. When its last model request precedes the snapshot, the snapshot is also its
    state at the cut and at the 6 h cap (the model cannot act while a tool call hangs): tail_cut_as_cap, both cells
    graded from it. Otherwise only the 3,000 s cell is known: tail_cut_after_snapshot (final cell missing).
    loops: uids verified as identical read-only call loops (evalcoord 12-06: every tool call since the snapshot the
    same read-only command, >= 200 in a row, the only thing holding the replica): their tree at the cut is the
    snapshot's, so tail_cut_loop, both cells graded from it although they still made requests.
    An empty snapshot patch (no edits) is a taken snapshot: an empty diff, graded 0.
    None: not a tail cut, or no taken snapshot."""
    gens = rec.get('generations') or []
    if not gens:
        return None
    latest = max(gens, key=lambda g: g.get('retry', 0))
    if latest.get('infrastructure_failure') != 'TailCut':
        return None
    raw = root / 'eval' / 'raw' / latest['id']
    snapped = sorted((p for p in (raw / 'harbor').glob('*__*') if (p / 'agent' / 'patch-snapshot' / 'snapshot.json').exists()),
                     key=lambda p: p.stat().st_mtime)   # a cancelled trial normally writes result.json; if not, this
    row = attempt_row(root, latest['id'], arm, trial=trial_dir(raw) or (snapped[-1] if snapped else None))
    if row.get('error') or row.get('cut_state') != 'taken' or not row.get('cut_patch'):
        return None
    snap = read(Path(row['trial']) / 'agent' / 'patch-snapshot' / 'snapshot.json', {}) or {}
    last, taken = last_request(root, rec), snap.get('updated_at')
    row.update(last_request_at=last, snapshot_at=taken)
    if latest['id'] in loops:
        row.update(final_sha=row['cut_sha'], final_patch=row['cut_patch'], state='tail_cut_loop')
    elif last is not None and taken and last < taken:
        row.update(final_sha=row['cut_sha'], final_patch=row['cut_patch'], state='tail_cut_as_cap')
    else:
        row.update(final_sha=None, final_patch=None, final_missing=True, state='tail_cut_after_snapshot')
    return row


def reclassified(root: Path, uid: str) -> dict | None:
    """An arm C replay's forced substitutions under the current shell-aware classes (#745 `pi_branch.reclassify`:
    outcome-blind, it reads the tool calls and both tool results only), or None: a checkout without it, no replay log,
    or a replay it cannot redo (the replay-time classes then stand)."""
    try:
        from tb_agents import pi_branch
    except ImportError:
        return None
    redo = getattr(pi_branch, 'reclassify', None)
    logs = sorted((root / 'eval' / 'raw' / str(uid)).glob('harbor/**/branch-replay.json')) if redo else []
    return redo(logs[-1].parent) if logs else None


def collect(grade_dir: Path, model: str, arms: dict[str, Path], recovered: Path | None = None,
            reruns: dict[str, Path] | None = None, rerun_slots: Path | None = None,
            tail_cut_loops: Path | None = None) -> dict:
    """attempts.jsonl: one row per (arm, task, attempt) slot of the production manifests.
    recovered: an eligibility file (rows of task, attempt, uid, eligible_final) of arm-F slots that ran in full and
    captured a patch but failed trajectory export (manifest: unresolved). They are graded from their raw attempt dir.
    reruns + rerun_slots: slots re-run under the SAME campaign id (same seeds) in another root; for those slots BOTH
    arms come from the reruns, so arm C pairs with the arm-F trajectory it replayed.
    tail_cut_loops: JSON list of tail-cut uids verified as identical read-only call loops (tail_cut_row)."""
    grade_dir.mkdir(parents=True, exist_ok=True)
    reruns = reruns or {}
    targets = {(t, int(a)) for t, a in (json.loads(Path(rerun_slots).read_text()) if rerun_slots else [])}
    loops = frozenset(json.loads(Path(tail_cut_loops).read_text())) if tail_cut_loops else frozenset()
    rec_rows = {(r['task'], int(r['attempt'])): r for r in (read(recovered, {}) or {}).get('rows', [])
                if r.get('eligible_final')} if recovered else {}
    rows = []
    for arm, prod_root in arms.items():
        manifests = {'prod': read(prod_root / 'eval' / 'manifest.json')}
        if not manifests['prod']:
            raise SystemExit(f'no eval manifest in {prod_root}')
        if targets:
            manifests['rerun'] = read(reruns[arm] / 'eval' / 'manifest.json') or {'records': []}
        by_slot = {('prod', r['task'], r['attempt']): r for r in manifests['prod']['records']}
        by_slot.update({('rerun', r['task'], r['attempt']): r for r in manifests.get('rerun', {}).get('records', [])})
        for prod_rec in manifests['prod']['records']:
            slot = (prod_rec['task'], prod_rec['attempt'])
            source = 'rerun' if slot in targets else 'prod'
            rec = by_slot.get((source, *slot)) or {'task': slot[0], 'attempt': slot[1], 'resolved': False}
            root = reruns[arm] if source == 'rerun' else prod_root
            f_root = (reruns.get('F') if source == 'rerun' else arms.get('F')) or None
            base = {'model': model, 'arm': arm, 'campaign': (manifests[source] or {}).get('campaign'),
                    'campaign_source': source, 'task': rec['task'], 'attempt': rec['attempt'],
                    'resolved': rec['resolved'], 'synth_reward': rec.get('reward')}
            if not rec['resolved']:
                if arm == 'F' and source == 'prod' and slot in rec_rows:
                    # ran in full, captured a patch, export failed (coordinator 12-05 (a): included, footnoted)
                    row = attempt_row(root, rec_rows[slot]['uid'], arm)
                    oc = read(root / 'eval' / 'branch' / f"{rec['task']}__a{rec['attempt']}" / 'outcome.json', {}) or {}
                    rows.append({**base, **row, 'state': 'recovered', 'branched': False,
                                 'reached_notice': oc.get('branched')})
                elif arm == 'F' and (tc := tail_cut_row(root, rec, arm, loops)) is not None:
                    oc = read(root / 'eval' / 'branch' / f"{rec['task']}__a{rec['attempt']}" / 'outcome.json', {}) or {}
                    rows.append({**base, **tc, 'branched': False, 'reached_notice': oc.get('branched')})
                else:
                    rows.append({**base, 'state': 'unresolved'})
                continue
            if rec.get('shared_from'):   # arm C: arm F ended before the branch point; its attempt counts for both
                # shared_from names arm F's campaign; canonical_id is arm F's attempt uid
                src = Path(f_root or Path(rec['branch_record']).parents[2])
                row = attempt_row(src, rec['canonical_id'], arm)
                rows.append({**base, **row, 'state': 'shared', 'branched': False, 'valid': True, 'state_risk': False})
            else:
                row = attempt_row(root, rec['canonical_id'], arm)
                if arm == 'F':   # [branch] record: did this attempt reach its first notice (arm C branches there)?
                    oc = read(root / 'eval' / 'branch' / f"{rec['task']}__a{rec['attempt']}" / 'outcome.json', {}) or {}
                    row['reached_notice'] = oc.get('branched')
                else:   # arm C replay (#735 exact context): the slot's validity as synth.branch report() defines it
                    gen = next((g for g in rec.get('generations') or [] if g.get('id') == rec['canonical_id']), {})
                    replay = gen.get('branch') or {}
                    branch_dir = (Path(rec['branch_record']) if rec.get('branch_record') else
                                  Path(f_root) / 'eval' / 'branch' / f"{rec['task']}__a{rec['attempt']}")
                    oc = read(branch_dir / 'outcome.json', {}) or {}   # arm F's record of this slot
                    row.update(replay_state=replay.get('state'), forced_by_class=replay.get('forced_by_class') or {},
                               state_risk=bool(replay.get('state_risk')),
                               # a replay that reached the branch with arm F's exact context; a structural mismatch
                               # ('diverged') then live is never a valid sample (coordinator 12-04)
                               valid=bool(oc.get('branched')) and replay.get('state') == 'branched')
                    redo = reclassified(root, rec['canonical_id']) if row['forced_by_class'] else None
                    if redo is not None:   # #745: the current classes; the replay-time ones kept
                        row.update(state_risk_at_replay=row['state_risk'], forced_by_class_at_replay=row['forced_by_class'],
                                   state_risk=redo['state_risk'], forced_by_class=redo['forced_by_class'],
                                   forced_now_cosmetic=redo['cosmetic'], forced_unresolved=redo['unresolved'])
                rows.append({**base, **row, 'state': 'own', 'branched': arm == 'C'})
    atomic_write(grade_dir / 'attempts.jsonl', ''.join(json.dumps(r) + '\n' for r in rows))
    return {'rows': len(rows), 'by_arm': {a: sum(r['arm'] == a for r in rows) for a in arms},
            'unresolved': sum(r['state'] == 'unresolved' for r in rows),
            'recovered': sum(r['state'] == 'recovered' for r in rows),
            'tail_cut_as_cap': sum(r['state'] == 'tail_cut_as_cap' for r in rows),
            'tail_cut_after_snapshot': sum(r['state'] == 'tail_cut_after_snapshot' for r in rows),
            'tail_cut_loop': [r['uid'] for r in rows if r['state'] == 'tail_cut_loop'],
            'from_reruns': sum(r['campaign_source'] == 'rerun' for r in rows)}


def to_grade(rows: list[dict]) -> dict[str, dict]:
    """key -> {key, task, patch} for every distinct non-empty patch (final and cut)."""
    out = {}
    for r in rows:
        for which in ('final', 'cut'):
            s, p = r.get(f'{which}_sha'), r.get(f'{which}_patch')
            if s and p:
                key = f'{r["task"]}__{s[:12]}'
                out.setdefault(key, {'key': key, 'task': r['task'], 'patch': p, 'sha256': s})
    return out


def graded(grade_dir: Path) -> dict[str, dict]:
    """key -> the harbor_mswea outcome (score, infra) over every re-grade run listed in runs.json."""
    out = {}
    for run in read(grade_dir / 'runs.json', []) or []:
        for f in sorted((Path(run['run_dir']) / 'queue' / 'done').glob('*.json')):
            d = read(f)
            if d and d.get('task'):
                prev = out.get(d['task'])
                if prev is None or (prev.get('infrastructure_failure') and not d.get('infrastructure_failure')):
                    out[d['task']] = d
    return out


def regrade(grade_dir: Path, v2: Path, run_id: str, workers: int, max_concurrent: int, cpu_bid: int,
            no_submit: bool) -> dict:
    sys.path.insert(0, str(REPO))
    from aa_evals.swebenchpro.bundle import build_regrade
    rows = [json.loads(x) for x in (grade_dir / 'attempts.jsonl').read_text().splitlines() if x.strip()]
    done = graded(grade_dir)
    todo = [v for k, v in sorted(to_grade(rows).items())
            if k not in done or done[k].get('infrastructure_failure')]
    if not todo:
        return {'todo': 0}
    tar = grade_dir / 'regrade' / f'{run_id}.tar'
    info = build_regrade(v2, todo, tar)
    cmd = [sys.executable, '-m', 'aa_evals.common.harbor_mswea.run', '--bench', 'swebenchpro',
           '--tasks', str(tar), '--agent', 'oracle', '--run-id', run_id, '--repeats', '1',
           '--max-concurrent', str(max_concurrent), '--workers', str(workers), '--worker-cpus', '32',
           '--worker-mem-gb', '160', '--worker-disk-gb', '400', '--cpu-bid', str(cpu_bid)]
    if no_submit:
        cmd.append('--no-submit')
    subprocess.run(cmd, check=True, cwd=REPO)
    runs = [r for r in read(grade_dir / 'runs.json', []) or [] if r.get('run_id') != run_id]  # a rerun of the id
    runs.append({'run_id': run_id, 'run_dir': f'/data/aai/aa_evals/runs/swebenchpro/{run_id}',  # replaces it
                 'tasks': len(todo), 'tar': str(tar), 'at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})
    atomic_write(grade_dir / 'runs.json', json.dumps(runs, indent=1) + '\n')
    return {'todo': len(todo), **info}


# Oracle gate on the 100 (gate-s100-oracle-1204 + reruns, 12-04): kept in the set (coordinator), listed.
INFRA_BROKEN = {   # gold patch fails on every run on our infra: scores 0 for every model and arm -> 99-task row
    'instance_qutebrowser__qutebrowser-5cef49ff3074f9eab1da6937a141a39a20828502-v02ad04386d5238fe2d1a1be450df257370de4b6a',
}
FLAKY = {          # gold patch passes 3 of 4 runs (Jest findByTestId, 1 s timeout at 1 CPU)
    'instance_element-hq__element-web-a692fe21811f88d92e8f7047fc615e4f1f986b0f-vnan',
}


def within(groups: dict[str, list[float]]) -> tuple[float | None, float | None]:
    """(mean over tasks of the per-task attempt means, its fixed-task SE): SE^2 = sum_t s_t^2 / k_t / T^2, s_t^2 with
    ddof 1, a task with one attempt takes the pooled within-task variance (the v0.1-v0.3 AAI-open rule,
    m5/prereg_aai_open/ladder_index_errbars.py within()). Tasks are fixed: only attempt noise."""
    gs = [v for v in groups.values() if v]
    if not gs:
        return None, None

    def var(v):
        m = sum(v) / len(v)
        return sum((x - m) ** 2 for x in v) / (len(v) - 1)
    multi = [var(v) for v in gs if len(v) > 1]
    pooled = sum(multi) / len(multi) if multi else 0.0
    v = sum((var(g) if len(g) > 1 else pooled) / len(g) for g in gs) / len(gs) ** 2
    return sum(sum(g) / len(g) for g in gs) / len(gs), v ** 0.5


def ci(groups):
    m, se = within(groups)
    return {'mean': m, 'se': se, 'ci95': [m - 1.96 * se, m + 1.96 * se] if m is not None else None,
            'n_tasks': len([g for g in groups.values() if g])}


def between(a: dict[str, list[float]], b: dict[str, list[float]]) -> dict:
    """b - a over the tasks both graded, paired by task (two models' attempts are independent draws: the attempt index
    pairs nothing): mean over tasks of the per-task mean difference, SE^2 = sum_t (s_a,t^2 / k_a,t + s_b,t^2 / k_b,t)
    / T^2, each model's single-attempt tasks taking its pooled within-task variance (as within())."""
    tasks = sorted(t for t in set(a) & set(b) if a[t] and b[t])
    if not tasks:
        return {'mean': None, 'se': None, 'ci95': None, 'n_tasks': 0}

    def var(v):
        m = sum(v) / len(v)
        return sum((x - m) ** 2 for x in v) / (len(v) - 1)

    def pooled(g):
        multi = [var(g[t]) for t in tasks if len(g[t]) > 1]
        return sum(multi) / len(multi) if multi else 0.0
    pa, pb = pooled(a), pooled(b)
    mean = sum(sum(b[t]) / len(b[t]) - sum(a[t]) / len(a[t]) for t in tasks) / len(tasks)
    v = sum((var(a[t]) if len(a[t]) > 1 else pa) / len(a[t]) + (var(b[t]) if len(b[t]) > 1 else pb) / len(b[t])
            for t in tasks) / len(tasks) ** 2
    return {'mean': mean, 'se': v ** 0.5, 'ci95': [mean - 1.96 * v ** 0.5, mean + 1.96 * v ** 0.5], 'n_tasks': len(tasks),
            'attempts': [sum(len(a[t]) for t in tasks), sum(len(b[t]) for t in tasks)]}


def per_task(grade_dir: Path, arm: str = 'F') -> dict[str, dict[str, list[float]]]:
    """model -> task -> official re-grade outcomes of one arm's resolved, graded attempts (as score())."""
    done = graded(grade_dir)
    out = {}
    for x in (grade_dir / 'attempts.jsonl').read_text().splitlines():
        r = json.loads(x) if x.strip() else None
        if not r or r['arm'] != arm or r.get('state') == 'unresolved' or r.get('error'):
            continue
        v = None if r.get('final_missing') else official(done, r['task'], r.get('final_sha'))
        if v is not None:
            out.setdefault(r['model'], {}).setdefault(r['task'], []).append(v)
    return out


def compare(base: Path, other: Path, arm: str = 'F') -> dict:
    """other's model minus base's model on one arm (one model per grade dir), paired by task."""
    (ma, a), = per_task(base, arm).items()
    (mb, b), = per_task(other, arm).items()
    common = set(a) & set(b)
    return {'arm': arm, 'base': ma, 'other': mb, 'difference': f'{mb} - {ma}',
            'base_score_common': ci({t: a[t] for t in common}), 'other_score_common': ci({t: b[t] for t in common}),
            'delta': between(a, b), 'tasks_only_base': sorted(set(a) - common), 'tasks_only_other': sorted(set(b) - common),
            'note': 'per-task mean difference over the tasks both models graded; fixed-task 95% CI (attempt noise of '
                    'both models, tasks fixed)'}


def bootstrap(values: list[float], n: int = 10000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    k = len(values)
    if not k:
        return (float('nan'), float('nan'))
    means = sorted(sum(values[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def official(done: dict, task: str, s: str | None) -> float | None:
    """The re-graded reward of a patch (None: not graded yet or an infra failure)."""
    if not s:
        return 0.0   # empty diff: nothing to apply, the verifier's tests fail (nop gate: 0/642)
    d = done.get(f'{task}__{s[:12]}')
    if d is None or d.get('infrastructure_failure'):
        return None
    return float(d.get('score') or 0.0)


def score(grade_dir: Path) -> list[dict]:
    rows = [json.loads(x) for x in (grade_dir / 'attempts.jsonl').read_text().splitlines() if x.strip()]
    done = graded(grade_dir)

    def outcome(task, s):
        return official(done, task, s)

    out = []
    for (model, arm) in sorted({(r['model'], r['arm']) for r in rows}):
        rs = [r for r in rows if (r['model'], r['arm']) == (model, arm)]
        per_task, cut_task, ins_task, no_tail = {}, {}, {}, {}
        missing = cut_missing = 0
        for r in rs:
            if r.get('state') == 'unresolved' or r.get('error'):
                missing += 1
                continue
            v = None if r.get('final_missing') else outcome(r['task'], r.get('final_sha'))
            if v is None:
                missing += 1
            else:
                per_task.setdefault(r['task'], []).append(v)
                if not str(r.get('state', '')).startswith('tail_cut'):
                    no_tail.setdefault(r['task'], []).append(v)
            st = r.get('cut_state')
            if st == 'taken':
                c = outcome(r['task'], r.get('cut_sha'))
            elif st == 'agent_ended_first' or (st == 'no_snapshot' and (r.get('agent_wall_sec') or 1e9) <= CUT_SEC):
                c = v
            else:
                c = None
            if c is None:
                cut_missing += 1
            else:
                cut_task.setdefault(r['task'], []).append(c)
            if r.get('insandbox_reward') is not None:
                ins_task.setdefault(r['task'], []).append(float(r['insandbox_reward']))
        vals = [sum(v) / len(v) for v in per_task.values()]
        cvals = [sum(v) / len(v) for v in cut_task.values()]
        ivals = [sum(v) / len(v) for v in ins_task.values()]
        agree = [(outcome(r['task'], r.get('final_sha')), r.get('insandbox_reward')) for r in rs
                 if r.get('insandbox_reward') is not None and outcome(r['task'], r.get('final_sha')) is not None]
        lo, hi = bootstrap(vals)
        clo, chi = bootstrap(cvals)
        fixed, fixed_cut = ci(per_task), ci(cut_task)
        resolved = [r for r in rs if r.get('state') != 'unresolved']
        out.append({
            'model': model, 'arm': arm, 'score': sum(vals) / len(vals) if vals else None,
            'ci95_fixed_task': fixed['ci95'], 'se_fixed_task': fixed['se'],
            'ci95': [lo, hi], 'ci95_kind': 'ci95_fixed_task = headline (attempt noise, tasks fixed); ci95 = task bootstrap',
            'score_excl_infra_broken': ci({t: v for t, v in per_task.items() if t not in INFRA_BROKEN}),
            'infra_broken_tasks': sorted(INFRA_BROKEN & set(per_task)),
            'flaky_tasks': {t: per_task[t] for t in sorted(FLAKY & set(per_task))},
            'ci95_fixed_task_cut': fixed_cut['ci95'],
            'n_tasks': len(per_task), 'k': max((len(v) for v in per_task.values()), default=0),
            'attempts': sum(len(v) for v in per_task.values()), 'attempts_missing_grade': missing,
            'attempts_recovered_export_failed': sum(1 for r in rs if r.get('state') == 'recovered'),
            'tail_cut_as_cap': sum(1 for r in rs if r.get('state') == 'tail_cut_as_cap'),
            'tail_cut_after_snapshot': sum(1 for r in rs if r.get('state') == 'tail_cut_after_snapshot'),
            'tail_cut_loop': sum(1 for r in rs if r.get('state') == 'tail_cut_loop'),
            'tail_cut_loop_uids': [r['uid'] for r in rs if r.get('state') == 'tail_cut_loop'],
            # sensitivity (evalcoord 12-06): the headline without the tail-cut attempts
            'score_excl_tail_cut': ci(no_tail) if any(str(r.get('state', '')).startswith('tail_cut') for r in rs) else None,
            'attempts_from_reruns': sum(1 for r in rs if r.get('campaign_source') == 'rerun'),
            'share_branched': (sum(1 for r in resolved if r.get('branched')) / len(resolved)) if arm == 'C' and resolved else None,
            'share_reached_notice': (sum(1 for r in resolved if r.get('reached_notice')) / len(resolved))
            if arm == 'F' and resolved else None,
            'score_official_cut_3000s': sum(cvals) / len(cvals) if cvals else None, 'ci95_cut': [clo, chi],
            'n_tasks_cut': len(cut_task), 'attempts_cut_missing': cut_missing,
            'score_insandbox': sum(ivals) / len(ivals) if ivals else None,
            'regrade_vs_insandbox_agreement': (sum(a == b for a, b in agree) / len(agree)) if agree else None,
            'agent_wall_over_cut': sum(1 for r in rs if (r.get('agent_wall_sec') or 0) > CUT_SEC),
            'head_moved': sum(1 for r in rs if (r.get('capture') or {}).get('head_moved')),
            'attempts_with_net_commands': sum(1 for r in rs if (r.get('net') or {}).get('commands')),
            'attempts_net_reached': sum(1 for r in rs if (r.get('net') or {}).get('reached')),
            'campaigns': sorted({r['campaign'] for r in rs}),
            'regrade_runs': [x['run_id'] for x in read(grade_dir / 'runs.json', []) or []],
        })
    for model in sorted({r['model'] for r in rows}):
        val, slot = {}, {}
        for r in rows:
            if r['model'] == model and r.get('state') != 'unresolved' and not r.get('error'):
                v = outcome(r['task'], r.get('final_sha'))
                if v is not None:
                    val[(r['arm'], r['task'], r['attempt'])] = v
            if r['model'] == model and r['arm'] == 'C':
                slot[(r['task'], r['attempt'])] = r
        # paired rows on the same (task, attempt) slots, official re-grade outcomes; slot validity as synth.branch
        # report(): headline = valid without state risk, sensitivity = all valid (a forced 'other' substitution may
        # have changed the sandbox), all = every slot. Invalid = the replay hit a structural mismatch before the
        # branch and continued live (coordinator 12-04: never a valid sample)
        # state_risk is #745's reclassification when collect had it; 'headline as replayed' keeps the classes the
        # replay ran with (a sensitivity; coordinator 12-05)
        rows_def = [('headline', lambda r: r.get('valid') and not r.get('state_risk'))]
        if any('state_risk_at_replay' in r for r in slot.values()):
            rows_def.append(('headline as replayed',
                             lambda r: r.get('valid') and not r.get('state_risk_at_replay', r.get('state_risk'))))
        rows_def += [('sensitivity', lambda r: r.get('valid')), ('all', lambda r: True)]
        for name, keep in rows_def:
            f_g, c_g, d_g = {}, {}, {}
            for (task, att), r in slot.items():
                f, c = val.get(('F', task, att)), val.get(('C', task, att))
                if f is None or c is None or not keep(r):
                    continue
                f_g.setdefault(task, []).append(f)
                c_g.setdefault(task, []).append(c)
                d_g.setdefault(task, []).append(c - f)
            if not d_g:
                continue
            out.append({'model': model, 'arm': f'C-F {name}', 'paired_slots': sum(len(v) for v in d_g.values()),
                        'F': ci(f_g), 'C': ci(c_g), 'C_minus_F': ci(d_g),
                        'C_minus_F_excl_infra_broken': ci({t: v for t, v in d_g.items() if t not in INFRA_BROKEN}),
                        'note': 'per-slot C minus F, fixed-task CI; shared slots (arm F ended before the notice) '
                                'count for both arms (difference 0)'})
        own = [r for r in slot.values() if r.get('state') == 'own']
        if own:
            forced = {}
            for r in own:
                for k, n in (r.get('forced_by_class') or {}).items():
                    forced[k] = forced.get(k, 0) + n
            out.append({'model': model, 'arm': 'C replay', 'slots': len(slot), 'branched': len(own),
                        'replay_states': {st: sum(r.get('replay_state') == st for r in own)
                                          for st in sorted({str(r.get('replay_state')) for r in own})},
                        'invalid_diverged': sum(r.get('replay_state') == 'diverged' for r in own),
                        'valid_branched': sum(bool(r.get('valid')) for r in own),
                        'state_risk_slots': sum(bool(r.get('state_risk')) for r in own),
                        'state_risk_slots_at_replay': sum(bool(r.get('state_risk_at_replay', r.get('state_risk')))
                                                          for r in own),
                        'reclassified_slots': sum('state_risk_at_replay' in r for r in own),
                        'forced_now_cosmetic': sum(r.get('forced_now_cosmetic') or 0 for r in own),
                        'slots_with_forced': sum(bool(r.get('forced_by_class')) for r in own),
                        'forced_by_class': forced})
    return out


def pi_session_start(root: Path, gen_id: str) -> float | None:
    """The epoch time of a draw's first Pi session entry (the agent's start)."""
    first = None
    for f in (root / 'eval' / 'raw' / gen_id).glob('harbor/*/agent/pi/sessions/*.jsonl'):
        try:
            with f.open(errors='replace') as h:
                line = h.readline()
            t = datetime.fromisoformat(json.loads(line)['timestamp'].replace('Z', '+00:00')).timestamp()
        except (OSError, ValueError, KeyError, TypeError):
            continue
        first = t if first is None else min(first, t)
    return first


def lengths(root: Path, g: dict) -> dict:
    """A draw's length: killed_sec = its Pi session start to its recorded end (the end the controller recorded:
    for a lost worker ~30-40 s after the worker died, so a small overstatement) and assigned_sec = assignment to
    that end (adds the sandbox setup: an upper end). killed_sec falls back to assigned_sec without a session."""
    end, assigned = float(g['finished_at']), float(g['finished_at']) - float(g['assigned_at'])
    start = pi_session_start(root, g['id'])
    return {'killed_sec': end - start if start is not None else assigned, 'assigned_sec': assigned,
            'killed_from': 'pi_session' if start is not None else 'assigned'}


def redraws(root: Path) -> dict[tuple[str, int], dict]:
    """(task, attempt) -> lengths() of the longest killed draw + causes, for every slot of a campaign whose draw died
    mid-run (an infrastructure failure after the agent had started: phase mid_run or model requests made;
    OwnedWorkerLost, backend unreachable, ...) and was drawn again. Pre-agent failures (no model request) are left
    out: they end before anything about the attempt is known."""
    m = read(root / 'eval' / 'manifest.json', {}) or {}
    out = {}
    for r in m.get('records', []):
        gens = sorted(r.get('generations', []), key=lambda g: int(g.get('retry', 0)))
        killed = [g for g in gens[:-1] if g.get('infrastructure_failure')
                  and (g.get('failure_phase') == 'mid_run' or g.get('model_requests'))]
        if killed:
            ls = [lengths(root, g) for g in killed]
            out[(r['task'], int(r['attempt']))] = {**max(ls, key=lambda x: x['killed_sec']),
                                                   'causes': sorted({g['infrastructure_failure'] for g in killed})}
    return out


def last_draws(root: Path) -> dict[tuple[str, int], dict]:
    """(task, attempt) -> lengths() of the slot's last draw in a campaign's manifest."""
    m = read(root / 'eval' / 'manifest.json', {}) or {}
    out = {}
    for r in m.get('records', []):
        gens = sorted(r.get('generations', []), key=lambda g: int(g.get('retry', 0)))
        if gens and gens[-1].get('finished_at'):
            out[(r['task'], int(r['attempt']))] = lengths(root, gens[-1])
    return out


def redrawn(grade_dir: Path, arms: dict[str, Path], min_pool: int = 10) -> list[dict]:
    """Campaign rule 12-05 "redrawn censored attempts": per (model, arm) row, the slots whose first draw died mid-run
    and was redrawn (redrawn_after_kill), their score against the rest, and a sensitivity bound: each redrawn slot
    scores like the completed draws that ran longer than its killed draw had (the censored draw was at least that
    long), i.e. the mean re-graded reward of the row's non-redrawn graded slots with agent wall > the killed length
    (the min_pool longest when fewer exceed it); *_task uses the same task's such slots when there are any. Bounds
    for both lengths of lengths(): killed_sec (agent start to kill; `bound`) and assigned_sec (`bound_assigned`, upper).
    Arm C replays arm F's final draw, so a slot redrawn in F is redrawn for C too (inherited_from_f); C's own
    redraws condition on C's agent wall, inherited ones on F's (the draw that was censored). Slots taken from a
    same-id rerun (the production draw ended without a result) count as redrawn, conditioned on that draw's length.
    `arms` are the production campaign roots."""
    rows = [json.loads(x) for x in (grade_dir / 'attempts.jsonl').read_text().splitlines() if x.strip()]
    done = graded(grade_dir)
    slot = {}
    for r in rows:
        v = None if (r.get('state') == 'unresolved' or r.get('error')) else official(done, r['task'], r.get('final_sha'))
        slot.setdefault((r['model'], r['arm']), {})[(r['task'], int(r['attempt']))] = (r, v)

    def own(arm, cells, inherited=()):
        red = {k: {**d, 'via': 'own'} for k, d in redraws(arms[arm]).items()}
        # a rerun slot whose arm F draw was rerun is arm F's redraw (arm C took the rerun to stay paired with it)
        reruns = [k for k, (r, _) in cells.items() if r.get('campaign_source') == 'rerun' and k not in red
                  and k not in inherited]
        if reruns:
            last = last_draws(arms[arm])
            for k in reruns:
                d = last.get(k, {'killed_sec': 0.0, 'assigned_sec': 0.0, 'killed_from': 'none'})
                red[k] = {**d, 'causes': ['no result (same-id rerun)'], 'via': 'own'}
        return red

    def row_score(values):
        per = {}
        for (task, _), v in values.items():
            if v is not None:
                per.setdefault(task, []).append(v)
        vals = [sum(v) / len(v) for v in per.values()]
        return sum(vals) / len(vals) if vals else None

    def pct(x):
        return None if x is None else round(x, 6)

    out = []
    for (model, arm), cells in sorted(slot.items()):
        from_f = own('F', slot[(model, 'F')]) if arm == 'C' and (model, 'F') in slot else {}
        red = own(arm, cells, inherited=from_f)
        for k, d in from_f.items():
            red.setdefault(k, {**d, 'via': 'inherited_from_f'})
        f_cells = slot.get((model, 'F'), {})

        def wall(k, via):
            r = (f_cells if via == 'inherited_from_f' else cells).get(k, (None, None))[0]
            return float(r['agent_wall_sec']) if r and r.get('agent_wall_sec') is not None else 0.0

        values = {k: v for k, (_, v) in cells.items()}
        rest = {k: v for k, v in values.items() if k not in red and v is not None}
        base = row_score(values)
        row = {'model': model, 'arm': arm, 'score': base,
               'redrawn_after_kill': sum(1 for d in red.values() if d['via'] == 'own'),
               'inherited_from_f': sum(1 for d in red.values() if d['via'] == 'inherited_from_f'),
               'causes': {c: sum(1 for d in red.values() if c in d['causes'])
                          for c in sorted({c for d in red.values() for c in d['causes']})},
               'killed_from': {s: sum(1 for d in red.values() if d.get('killed_from') == s)
                               for s in sorted({d.get('killed_from') for d in red.values()})}}
        rv = [values[k] for k in red if values.get(k) is not None]
        row.update({'redrawn_score': sum(rv) / len(rv) if rv else None, 'redrawn_graded': len(rv),
                    'rest_score': sum(rest.values()) / len(rest) if rest else None, 'rest_graded': len(rest)})
        detail = {k: {'task': k[0], 'attempt': k[1], 'via': d['via'], 'causes': d['causes'],
                      'killed_sec': round(d['killed_sec'], 1), 'assigned_sec': round(d['assigned_sec'], 1),
                      'reward': values.get(k)} for k, d in sorted(red.items())}
        for name, length in (('bound', 'killed_sec'), ('bound_assigned', 'assigned_sec')):
            pooled, by_task = dict(values), dict(values)
            for k, d in red.items():
                pool = sorted(((wall(k2, d['via']), v) for k2, v in rest.items()), key=lambda x: x[0])
                longer = [v for w, v in pool if w > d[length]]
                if len(longer) < min_pool:
                    longer = [v for _, v in pool[-min_pool:]]
                same = [v for k2, v in rest.items() if k2[0] == k[0] and wall(k2, d['via']) > d[length]]
                pooled[k] = sum(longer) / len(longer)
                by_task[k] = sum(same) / len(same) if same else pooled[k]
                detail[k].update({f'{name}_reward': pct(pooled[k]), f'{name}_pool': len(longer),
                                  f'{name}_task_reward': pct(by_task[k]), f'{name}_same_task_pool': len(same)})
            b, bt = row_score(pooled), row_score(by_task)
            row.update({f'{name}_score': b, f'{name}_delta': None if b is None or base is None else b - base,
                        f'{name}_task_score': bt, f'{name}_task_delta': None if bt is None or base is None else bt - base})
        row['slots'] = list(detail.values())
        out.append(row)
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('collect')
    c.add_argument('--grade-dir', required=True, type=Path)
    c.add_argument('--model', required=True)
    c.add_argument('--arm', action='append', required=True, help='F=<campaign root> or C=<campaign root>')
    c.add_argument('--recovered', type=Path, help='eligibility JSON of export-failed arm-F slots to include')
    c.add_argument('--rerun', action='append', default=[], help='F=<rerun root> / C=<rerun root> (same campaign ids)')
    c.add_argument('--rerun-slots', type=Path, help='JSON list of [task, attempt] taken from the reruns (both arms)')
    c.add_argument('--tail-cut-loops', type=Path, help='JSON list of verified identical-call-loop uids the tail cut')
    r = sub.add_parser('regrade')
    r.add_argument('--grade-dir', required=True, type=Path)
    r.add_argument('--v2', required=True, type=Path)
    r.add_argument('--run-id', required=True)
    r.add_argument('--workers', type=int, default=1)
    r.add_argument('--max-concurrent', type=int, default=32)
    r.add_argument('--cpu-bid', type=int, default=61)
    r.add_argument('--no-submit', action='store_true')
    s = sub.add_parser('score')
    s.add_argument('--grade-dir', required=True, type=Path)
    s.add_argument('--out', type=Path)
    d = sub.add_parser('redrawn')
    d.add_argument('--grade-dir', required=True, type=Path)
    d.add_argument('--arm', action='append', required=True, help='F=<production root> / C=<production root>')
    d.add_argument('--out', type=Path)
    b = sub.add_parser('between')
    b.add_argument('--base', required=True, type=Path, help='grade dir of the reference model (one model)')
    b.add_argument('--other', required=True, type=Path, help='grade dir of the compared model (one model)')
    b.add_argument('--arm', default='F')
    b.add_argument('--out', type=Path)
    a = ap.parse_args(argv)
    if a.cmd == 'collect':
        arms = dict(x.split('=', 1) for x in a.arm)
        reruns = dict(x.split('=', 1) for x in a.rerun)
        print(json.dumps(collect(a.grade_dir, a.model, {k: Path(v) for k, v in arms.items()}, recovered=a.recovered,
                                 reruns={k: Path(v) for k, v in reruns.items()}, rerun_slots=a.rerun_slots,
                                 tail_cut_loops=a.tail_cut_loops), indent=1))
    elif a.cmd == 'regrade':
        print(json.dumps(regrade(a.grade_dir, a.v2, a.run_id, a.workers, a.max_concurrent, a.cpu_bid, a.no_submit),
                         indent=1))
    else:
        if a.cmd == 'redrawn':
            arms = dict(x.split('=', 1) for x in a.arm)
            rows = redrawn(a.grade_dir, {k: Path(v) for k, v in arms.items()})
        elif a.cmd == 'between':
            rows = compare(a.base, a.other, a.arm)
        else:
            rows = score(a.grade_dir)
        text = json.dumps(rows, indent=1) + '\n'
        if a.out:
            atomic_write(a.out, text)
        print(text)


if __name__ == '__main__':
    main()
