"""Grade SWE-bench Science eval attempts with the release's own verifier images (ev2, 2026-12-04).

Each grade is a Harbor 0.24 trial of the release task, unmodified, in its separate-verifier mode, on harbor_ns: the
replay agent (evals2.swesci.replay_agent) puts the recorded patch at /logs/artifacts/model.patch in the environment
image, Harbor collects that declared artifact and starts the verifier image, whose own /tests/test.sh resets its clean
workspace, applies the patch and runs the public reproduction and the private tests (release grader.py, mounted by the
task's compose override as Pier does). reward = 1 iff both pass.

What is graded, per resolved (task, attempt) of an eval campaign (eval/manifest.json):
  final      <trial>/verifier/model.patch, written by the agent-stage stub with the release's pre_artifacts.sh
  cut<sec>   <trial>/agent/patch-snapshot/model.<sec>s.patch (D1 official time limit), when that snapshot was taken;
             a cut the agent never reached is the final grade (summarize resolves it)
Arm C rows that arm F shared (`shared_from`) point at arm F's attempt and are graded there once.

Outcomes (grades.jsonl, one line per grade):
  reward 0/1 + public/private counts from the verifier's reward.json;
  verifier ran but wrote no reward (e.g. `git apply` failed under set -e, timeout): reward 0, `failure` says why;
  the verifier never ran (image pull, sandbox start): infrastructure, retried up to --max-tries, never scored.
Identical patches of one task are graded once (`cached_from`).

  python -m evals2.swesci.grade nop --ids all                 # empty patch on every task: expect reward 0 (sanity,
                                                              # and pulls all 238 images into the shared store)
  python -m evals2.swesci.grade campaigns ROOT [ROOT ...] [--follow]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HARBOR = '/opt/aai/venvs/harbor/bin/harbor'
RELEASE = Path('/data/aai/evals2/swesci/hf')
OUT = Path('/data/aai/evals2/swesci/grades')
COPY = ('task.toml', 'instruction.md', 'pre_artifacts.sh', 'tests', 'environment/Dockerfile')


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def append(path: Path, rows):
    with open(path, 'a') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
        f.flush()
        os.fsync(f.fileno())


def load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            pass   # a torn last line (killed writer): ignored, its grade reruns
    return out


# ------------------------------------------------------------------ attempt files (unpacked dir or packed shard)
class Attempts:
    """Files of a campaign's eval attempts, from raw/<uid>/ or, once packed, from attempts/raw-*.zip."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self._zips = {}

    def files(self, uid: str, suffixes: tuple[str, ...]) -> dict[str, bytes]:
        """{relative path under raw/<uid>/: bytes} for files whose path ends with one of `suffixes`."""
        d = self.root / 'eval' / 'raw' / uid
        out = {}
        if d.is_dir():
            for p in d.rglob('*'):
                rel = p.relative_to(d).as_posix()
                if p.is_file() and not p.is_symlink() and rel.endswith(suffixes):
                    out[rel] = p.read_bytes()
            return out
        index = self.root / 'eval' / 'attempts' / 'index.json'
        if not index.exists():
            return out
        idx = json.loads(index.read_text())
        entry = idx.get('attempts', {}).get(uid)
        if entry is None:
            return out
        zname = idx['shards'][str(entry[0])]['zip']
        z = self._zips.get(zname)
        if z is None:
            z = self._zips[zname] = zipfile.ZipFile(self.root / 'eval' / 'attempts' / zname)
        prefix = f'{uid}/'
        for n in z.namelist():
            if n.startswith(prefix) and n.endswith(suffixes):
                out[n[len(prefix):]] = z.read(n)
        return out


def attempt_patches(att: Attempts, uid: str) -> dict:
    """{'final': bytes | None, 'pre_artifacts_exit': int | None, 'cuts': {sec: {'state', 'patch'}}}"""
    f = att.files(uid, ('verifier/model.patch', 'verifier/pre_artifacts.exit', 'patch-snapshot/snapshot.json',
                        's.patch'))
    out = {'final': None, 'pre_artifacts_exit': None, 'cuts': {}}
    for rel, data in f.items():
        if rel.endswith('verifier/model.patch'):
            out['final'] = data
        elif rel.endswith('verifier/pre_artifacts.exit'):
            try:
                out['pre_artifacts_exit'] = int(data.decode().strip())
            except ValueError:
                pass
    raw = next((d for r, d in f.items() if r.endswith('patch-snapshot/snapshot.json')), None)
    try:
        snap = json.loads(raw) if raw is not None else None
    except ValueError:   # Lustre EIO can leave a 0-byte or NUL-holed record: every cut's state is unknown
        snap, out['cuts']['5400'] = None, {'state': 'record_unreadable', 'patch': None}
    for rec in (snap or {}).get('cuts', []):
        label = str(int(rec['cut_sec'])) if float(rec['cut_sec']).is_integer() else str(rec['cut_sec'])
        patch = next((d for r, d in f.items() if r.endswith(f'patch-snapshot/model.{label}s.patch')), None)
        out['cuts'][label] = {'state': rec['state'], 'patch': patch}
    return out


# ------------------------------------------------------------------ specs
def release_id(task: str) -> str:
    return task.rsplit('-', 1)[-1]


def shared_root(root: Path, record: dict) -> Path:
    """Arm F's campaign root for an arm-C row taken from arm F. `shared_from` is arm F's campaign id (synth/branch.py
    Upstream.shared); its branch_record is <arm F root>/eval/branch/<task>__a<n>. Without one, the id is taken as a
    sibling of arm C's root (both campaigns share [campaign] root)."""
    if Path(record['shared_from']).is_absolute():
        return Path(record['shared_from'])
    if record.get('branch_record'):
        return Path(record['branch_record']).parents[2]
    return Path(root).parent / record['shared_from']


def campaign_specs(roots: list[Path]) -> tuple[list[dict], list[dict]]:
    """(grade specs, attempt rows) for the resolved attempts of the campaigns' eval manifests."""
    specs, rows = [], []
    for root in roots:
        mpath = root / 'eval' / 'manifest.json'
        if not mpath.exists():
            continue   # not started yet (--follow picks it up later)
        manifest = json.loads(mpath.read_text())
        for r in manifest['records']:
            if not r.get('resolved'):
                continue
            src_root = shared_root(root, r) if r.get('shared_from') else root
            uid = r['canonical_id']
            row = {'campaign': str(root), 'task': r['task'], 'attempt': r['attempt'], 'uid': uid,
                   'source_root': str(src_root), 'shared': bool(r.get('shared_from'))}
            rows.append(row)
            if r.get('shared_from'):
                continue   # graded under arm F's root
            p = attempt_patches(Attempts(src_root), uid)
            row.update(final_patch=p['final'] is not None, pre_artifacts_exit=p['pre_artifacts_exit'],
                       cuts={label: c['state'] for label, c in p['cuts'].items()})
            base = {'source_root': str(src_root), 'uid': uid, 'task': r['task'], 'release_id': release_id(r['task']),
                    'pre_artifacts_exit': p['pre_artifacts_exit']}
            if p['final'] is None:
                specs.append({**base, 'variant': 'final', 'patch': None, 'missing': True})
            else:
                specs.append({**base, 'variant': 'final', 'patch': p['final']})
            for label, c in p['cuts'].items():
                if c['state'] == 'taken' and c['patch'] is not None:
                    specs.append({**base, 'variant': f'cut{label}', 'patch': c['patch']})
    return specs, rows


RECOVER_CLASSES = ('stop', 'timeout', 'compaction_failed')
# evalcoord 12-05 (the user's standing preference, 10-18: no GPUs held for hung tails): an attempt with no model request
# for >= 2 h (a tool call that never returns) is cut by the tail rule, never redrawn, and graded as at its cap. The model
# cannot act while the tool hangs, so the state at the cap is the state during the hang: its 5,400 s snapshot, taken
# after the hang began (a cut kills Harbor before pre_artifacts.sh runs). Rows come from the cut's evidence file
# (results/tail-cut-as-cap-*.json), never from audit_terminal.py; summarize reports the sensitivity without them.
TAIL_CUT_CLASS = 'tail_cut_as_cap'


def recovery_specs(audit: list[dict], classes=RECOVER_CLASSES) -> tuple[list[dict], list[dict]]:
    """(grade specs, rows) for slots the controller never resolved (the trajectory export failed) whose agent ended
    normally (audit_terminal.py class in `classes`): their final patch is graded as is (coordinator 12-05, option
    (a)). Infrastructure-cut slots are re-run instead (reruns.py), never graded from here. Rows of class
    TAIL_CUT_CLASS take their final patch from the 5,400 s snapshot taken during the hang."""
    specs, rows = [], []
    for r in audit:
        if r.get('resolved') or r.get('class') not in (*classes, TAIL_CUT_CLASS) or not r.get('uid'):
            continue
        root = Path(r['campaign'])
        att = Attempts(root)
        try:
            p = attempt_patches(att, r['uid'])
        except json.JSONDecodeError:   # an unreadable snapshot record: the final patch alone (as Codex's recover.py)
            files = att.files(r['uid'], ('verifier/model.patch', 'verifier/pre_artifacts.exit'))
            patch = next((d for f, d in files.items() if f.endswith('verifier/model.patch')), None)
            code = next((d for f, d in files.items() if f.endswith('verifier/pre_artifacts.exit')), None)
            p = {'final': patch, 'pre_artifacts_exit': int(code) if code is not None else None, 'cuts': {}}
        tail_cut = r['class'] == TAIL_CUT_CLASS
        if tail_cut:   # the snapshot taken during the hang stands for the cap (the cut left no verifier patch)
            snap = p['cuts'].get('5400') or {}
            p = {**p, 'final': snap.get('patch') if snap.get('state') == 'taken' else None}
        row = {'campaign': str(root), 'task': r['task'], 'attempt': r['attempt'], 'uid': r['uid'],
               'source_root': str(root), 'shared': False, 'recovered': True, 'terminal': r['class'],
               'final_patch': p['final'] is not None, 'pre_artifacts_exit': p['pre_artifacts_exit'],
               'cuts': {label: c['state'] for label, c in p['cuts'].items()},
               **({'tail_cut_as_cap': True, 'final_from': 'cut5400 snapshot taken during the hang',
                   'hang': r.get('hang')} if tail_cut else {})}
        rows.append(row)
        base = {'source_root': str(root), 'uid': r['uid'], 'task': r['task'], 'release_id': release_id(r['task']),
                'pre_artifacts_exit': p['pre_artifacts_exit']}
        specs.append({**base, 'variant': 'final', 'patch': p['final'], **({'missing': True} if p['final'] is None else {})})
        for label, c in p['cuts'].items():
            if c['state'] == 'taken' and c['patch'] is not None:
                specs.append({**base, 'variant': f'cut{label}', 'patch': c['patch']})
    return specs, rows


def replay_states(root: Path, reclassify: bool = True, extra_uids=()) -> dict[str, dict]:
    """Arm C: {canonical uid: replay summary} for its own (not shared) resolved attempts.

    Read from the eval manifest's generation record (synth/controller.py copies the guard's branch-replay.json there),
    else from the attempt's harbor/pi-cont16k/branch-replay.json. Arm F and other campaigns have no entries.
    Summary keys:
      state   'branched' (reused arm F's prefix up to the branch point), 'diverged' or 'exhausted' (left it earlier),
              'replaying' (never got further), or 'unreadable' (an unusable fallback artifact)
      reason  why the replay left arm F's record or why its fallback could not be used
      match   at the branch request: 'equal', 'cosmetic', 'mismatch' (the last tool result differed) or
              'compacted' (a guard >= #748 a62224bf checked Pi's compaction at the branch: valid) or
              'compacted_unverified' (reclassify: an older guard's mismatch after Pi compacted at the branch, from the
              log; not valid until checked; state_at_replay / match_at_replay keep what the guard recorded)
      state_risk, forced_by_class   exact-context replay (#735): a forced substitution of a material tool-result
              difference, by the call's class (read / test / other); a forced `other` may leave the sandbox unlike
              the transcript (state_risk). reclassify (default): under the current rules of tb_agents.pi_branch
              (#745, report time; state_risk_at_replay / forced_by_class_at_replay keep the replay-time values)
    A diverged slot is not a valid arm-C sample (coordinator, 12-04): summarize.py flags it and leaves it out of the
    headline. extra_uids: arm C attempts the manifest never resolved whose final patch is graded anyway (recovery:
    the agent ended normally, the trajectory export failed; option (a)), read from their generation or artifact."""
    mpath = Path(root) / 'eval' / 'manifest.json'
    if not mpath.exists():
        return {}
    att, out = Attempts(root), {}
    records = json.loads(mpath.read_text())['records']
    generations = {g.get('id'): g for r in records for g in r.get('generations') or []}
    todo = [(r['canonical_id'], next((g for g in r.get('generations') or [] if g.get('id') == r['canonical_id']), {}))
            for r in records if r.get('resolved') and not r.get('shared_from')]
    todo += [(uid, generations.get(uid) or {}) for uid in extra_uids]
    for uid, gen in todo:
        if uid in out:
            continue
        b = gen.get('branch') if isinstance(gen.get('branch'), dict) and 'state' in gen['branch'] else None
        if b is None:
            try:
                fallbacks = att.files(uid, ('pi-cont16k/branch-replay.json',))
            except (OSError, ValueError, zipfile.BadZipFile):
                fallbacks = None
            for data in (fallbacks or {}).values():
                try:
                    candidate = json.loads(data)
                except ValueError:
                    continue
                if (isinstance(candidate, dict) and isinstance(candidate.get('state'), str)
                        and all(candidate.get(key) is None or isinstance(candidate[key], dict)
                                for key in ('diverged', 'branched', 'forced_by_class'))):
                    b = candidate
                    break
            if b is None and (fallbacks is None or fallbacks):
                b = {'state': 'unreadable', 'diverged': {'reason': 'unreadable fallback branch replay artifact'}}
        if b is None:
            continue
        div = b.get('diverged') or {}
        source_uid = gen.get('branch_source_uid')
        if source_uid is None and gen.get('branch_replay'):
            try:
                source_uid = json.loads((Path(gen['branch_replay']) / 'outcome.json').read_text()).get('uid')
            except (OSError, ValueError, AttributeError):
                pass
        out[uid] = {'state': b.get('state'), 'reason': div.get('reason') or div.get('where'),
                    'match': (b.get('branched') or {}).get('match'), 'served': b.get('served'),
                    'replayable': b.get('replayable_exchanges'), 'state_risk': bool(b.get('state_risk')),
                    'exact': b.get('exact'), 'source_uid': source_uid,
                    'forced_by_class': b.get('forced_by_class') or {}}
        st = out[uid]
        st['state_risk_at_replay'], st['forced_by_class_at_replay'] = st['state_risk'], st['forced_by_class']
        log_dir = replay_log_dir(root, uid) if reclassify and st['forced_by_class'] else None
        if log_dir is not None:
            redo = reclassifier()(log_dir)
            if redo is not None:
                st.update(state_risk=bool(redo['state_risk']), forced_by_class=dict(redo['forced_by_class']),
                          reclassified=True)
        mismatch_at_branch = ((st['state'] == 'branched' and st['match'] == 'mismatch')
                              or (st['state'] == 'diverged' and div.get('where') == 'branch_request'))
        branch_log = replay_log_dir(root, uid) if reclassify and mismatch_at_branch else None
        if branch_log is not None and compacted_at_branch(branch_log):
            # Pi compacted at the branch (arm F's branch context already past arm C's reserve). That is the treatment
            # (#748 a62224bf, ev2-lab), but guards before a62224bf called the compacted branch request a mismatch
            # (branched/'mismatch' on 676c7225, Super/Qwen4 C; diverged/branch_request on 3532a658) and never learned
            # its diffs: messages new in it (the newest tool results) went live with arm C's text. The log alone
            # does not show that arm C's context at the branch was arm F's (tb21 12-05), so the slot stays out of
            # the paired rows as 'compacted_unverified' until its branch request is checked (compacted_match on the
            # attempt's wire.jsonl, no forced diffs) and listed in the summary. 0 such replays at 16:15
            st.update(state_at_replay=st['state'], match_at_replay=st['match'], state='branched',
                      match='compacted_unverified', reason='compacted at the branch (old guard): unverified',
                      compacted_at_branch=True)
    return out


def compacted_at_branch(log_dir: Path) -> bool | None:
    """Whether a finished replay's Pi compacted at the branch point: a live summary request while still replaying,
    after every recorded exchange was served, before 'branched' (branch-replay.jsonl); None if unreadable.
    tb_agents.pi_branch.compacted_at_branch when the path has it (#748 a62224bf), else the same rule here."""
    from tb_agents import pi_branch
    if hasattr(pi_branch, 'compacted_at_branch'):
        return pi_branch.compacted_at_branch(log_dir)
    from tb_agents.jsonlog import read as read_jsonl
    try:
        j = json.loads((Path(log_dir) / 'branch-replay.json').read_text()).get('replayable_exchanges')
        events = read_jsonl(Path(log_dir) / 'branch-replay.jsonl').records
    except (OSError, ValueError):
        return None
    for e in events:
        if e.get('event') == 'branched':
            return False
        if e.get('event') == 'live' and e.get('summary') and e.get('state') == 'replaying' and e.get('j') == j:
            return True
    return False


def reclassifier():
    """tb_agents.pi_branch.reclassify (#745, main >= dfb565ed): forced substitutions of a finished replay under the
    current outcome-blind rules. Report-time only (evalcoord 12-05: the headline paired row uses it; as-replayed is
    the sensitivity). An older pi_branch on the path is an error, never a silent fallback to the replay-time values."""
    from tb_agents import pi_branch
    if not hasattr(pi_branch, 'reclassify'):
        raise RuntimeError(f'{pi_branch.__file__} predates #745 (no reclassify): put main >= dfb565ed on PYTHONPATH '
                           'or pass reclassify=False (as replayed)')
    return pi_branch.reclassify


def replay_log_dir(root: Path, uid: str) -> Path | None:
    """The guard's log directory of arm C's attempt (harbor/**/branch-replay.json), as synth.branch.replay_log_dir."""
    paths = sorted((root / 'eval' / 'raw' / uid).glob('harbor/**/branch-replay.json'))
    return paths[-1].parent if paths else None


def key(spec: dict) -> str:
    return f"{spec['source_root']}|{spec['uid']}|{spec['variant']}"


# ------------------------------------------------------------------ one Harbor batch
def stage(specs: list[dict], batch_dir: Path) -> dict[str, dict]:
    """Copy the release task + grade/model.patch per spec into batch_dir/<gid>; -> {gid: spec}."""
    batch_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    for s in specs:
        gid = f"{s['release_id']}-{sha(key(s).encode())[:10]}"
        src = RELEASE / 'tasks' / f"task_{s['release_id']}"
        dst = batch_dir / gid
        for rel in COPY:
            p, q = src / rel, dst / rel
            q.parent.mkdir(parents=True, exist_ok=True)
            if p.is_dir():
                shutil.copytree(p, q, dirs_exist_ok=True)
            else:
                shutil.copy2(p, q)
        (dst / 'grade').mkdir(exist_ok=True)
        (dst / 'grade' / 'model.patch').write_bytes(s['patch'] or b'')
        out[gid] = s
    return out


def harbor_env() -> dict:
    scratch = os.environ.get('_CONDOR_SCRATCH_DIR') or os.environ.get('TMPDIR') or '/tmp'
    env = dict(os.environ)
    env.update({'PYTHONPATH': str(REPO), 'PYTHONNOUSERSITE': '1',
                'HARBOR_NS_LOCAL': env.get('HARBOR_NS_LOCAL') or f'{scratch}/harbor_ns',
                'HARBOR_NS_SHARED': env.get('HARBOR_NS_SHARED') or '/data/aai/tbench/harbor_ns'})
    no_proxy = env.get('no_proxy', '')
    env['no_proxy'] = env['NO_PROXY'] = f"{no_proxy + ',' if no_proxy else ''}localhost,127.0.0.1,.internal.cluster.internal"
    return env


REPLAY = 'evals2.swesci.replay_agent:PatchReplayAgent'
PROBE = 'evals2.swesci.probe_agent:NetworkProbeAgent'


def harbor_cmd(batch_dir: Path, jobs_dir: Path, name: str, concurrency: int, agent: str = REPLAY) -> list[str]:
    return [HARBOR, 'run', '-p', str(batch_dir), '-o', str(jobs_dir), '--job-name', name, '-n', str(concurrency),
            '-y', '-q', '--env', 'harbor_ns.environment:NsEnvironment',
            '-a', agent, '--environment-build-timeout-multiplier', '3']


def run_batch(batch_dir: Path, jobs_dir: Path, name: str, concurrency: int, log: Path, agent: str = REPLAY,
              extra_env: dict | None = None) -> int:
    cmd = harbor_cmd(batch_dir, jobs_dir, name, concurrency, agent)
    with open(log, 'a') as f:
        f.write(f'# {time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())} {" ".join(cmd)}\n')
        f.flush()
        return subprocess.run(cmd, env={**harbor_env(), **(extra_env or {})}, stdout=f, stderr=subprocess.STDOUT,
                              cwd=str(REPO)).returncode


def cgroup_memory() -> tuple[int | None, Path | None]:
    """(bytes, cgroup dir) of this condor job's memory cgroup (v1): rss + shmem, i.e. what a memory bomb grows and what
    condor holds on (tmpfs counts; clean page cache never holds)."""
    try:
        rel = next(l.split(':', 2)[2].strip() for l in open('/proc/self/cgroup') if l.split(':')[1] == 'memory')
        d = Path('/sys/fs/cgroup/memory') / rel.lstrip('/')
        st = dict(l.split() for l in (d / 'memory.stat').read_text().splitlines())
        return int(st['total_rss']) + int(st['total_shmem']), d
    except (OSError, StopIteration, KeyError, ValueError, IndexError):
        return None, None


def kill_cgroup_except_self(d: Path):
    """SIGKILL every process of the job's cgroup but this grader and its ancestors (harbor_ns sandboxes run in their
    own sessions, so killing harbor's process group is not enough)."""
    keep, pid = set(), os.getpid()
    while pid > 1:
        keep.add(pid)
        try:
            pid = int(Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            break
    for line in (d / 'cgroup.procs').read_text().split():
        if int(line) not in keep:
            try:
                os.kill(int(line), signal.SIGKILL)
            except OSError:
                pass


def run_isolated(spec: dict, out: Path, limit_bytes: int, log: Path, memory=cgroup_memory,
                 launch=None, poll_sec: float = 2.0) -> dict:
    """Grade one spec alone (1 verifier) while watching the job's memory. Over `limit_bytes` the trial is killed and
    scored as the official harness would: the verifier container's memory_mb (8 GB) OOM-kills it, no reward.json,
    reward 0 (outcome verifier_oom, flagged). The trial's peak is recorded either way."""
    name = f'iso-{time.strftime("%Y%m%dT%H%M%S", time.gmtime())}-{os.urandom(2).hex()}'
    batch = out / 'batches' / name
    (gid, s), = stage([spec], batch).items()
    cmd = harbor_cmd(batch, out / 'jobs', name, 1)
    base_mem = memory()[0] or 0
    with open(log, 'a') as f:
        f.write(f'# {time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())} isolated {gid}: {" ".join(cmd)}\n')
        f.flush()
        p = (launch or (lambda: subprocess.Popen(cmd, env=harbor_env(), stdout=f, stderr=subprocess.STDOUT,
                                                 cwd=str(REPO), start_new_session=True)))()
        peak, killed = 0, False
        while p.poll() is None:
            m, d = memory()
            if m is not None:
                peak = max(peak, m - base_mem)
                if m - base_mem > limit_bytes and not killed:
                    killed = True
                    f.write(f'# {gid}: memory {m - base_mem} > {limit_bytes}: killing the trial\n')
                    f.flush()
                    if d is not None:
                        kill_cgroup_except_self(d)
                    else:
                        p.kill()
            time.sleep(poll_sec)
    t = trial_dirs(out / 'jobs' / name).get(gid)
    ps = sha(s['patch'] or b'')
    row = {'key': key(s), **{k: s[k] for k in ('source_root', 'uid', 'task', 'release_id', 'variant')},
           'pre_artifacts_exit': s.get('pre_artifacts_exit'), 'patch_sha256': ps, 'patch_bytes': len(s['patch'] or b''),
           'gid': gid, 'batch': name, 'harbor_rc': p.returncode, 'time': time.time(), 'isolated': True,
           'peak_mem_bytes': peak, 'mem_limit_bytes': limit_bytes}
    if killed:
        row.update(outcome='verifier_oom', reward=0, flag='verifier_oom',
                   failure=f'verifier memory over {limit_bytes / 2**30:.0f} GiB (the official verifier has 8 GiB): '
                           f'OOM-killed there, no reward.json', trial=str(t) if t else None)
    else:
        row.update(parse_trial(t) if t else {'outcome': 'infrastructure', 'reward': None, 'exception': 'no trial dir'})
    shutil.rmtree(batch, ignore_errors=True)
    return row


def parse_trial(trial: Path) -> dict:
    """The grade of one trial dir: reward and the verifier's counts, or why there is none."""
    res = json.loads((trial / 'result.json').read_text()) if (trial / 'result.json').exists() else {}
    exc = res.get('exception_info') or {}
    vr = res.get('verifier_result') or {}
    native = trial / 'verifier' / 'reward.json'
    ran = (trial / 'verifier' / 'test-stdout.txt').exists() or native.exists()
    out = {'trial': str(trial), 'exception': exc.get('exception_type'), 'exception_message': (exc.get('exception_message') or '')[:500]}
    if native.exists():
        rj = json.loads(native.read_text())
        out.update(reward=int(rj['reward']), public=rj.get('public'), private=rj.get('private'), outcome='graded')
        rewards = vr.get('rewards') or {}
        if rewards and int(float(rewards.get('reward', rj['reward']))) != int(rj['reward']):
            out['harbor_reward_mismatch'] = rewards
    elif ran:
        out.update(reward=0, outcome='verifier_no_reward', failure=out['exception'] or 'no reward.json')
    else:
        out.update(reward=None, outcome='infrastructure')
    return out


def trial_dirs(job: Path) -> dict[str, Path]:
    """{gid: trial dir} from a Harbor job dir (each trial's config names its task path)."""
    out = {}
    for t in job.iterdir() if job.exists() else []:
        cfg = t / 'config.json'
        if not t.is_dir() or not cfg.exists():
            continue
        c = json.loads(cfg.read_text())
        path = ((c.get('task') or {}).get('path')) or ''
        if path:
            out[Path(path).name] = t
    return out


def cached_row(s: dict, hit: dict) -> dict:
    return {'key': key(s), **{f: s[f] for f in ('source_root', 'uid', 'task', 'release_id', 'variant')},
            'pre_artifacts_exit': s.get('pre_artifacts_exit'), 'patch_sha256': hit['patch_sha256'],
            'patch_bytes': hit['patch_bytes'], 'cached_from': hit['key'],
            **{f: hit.get(f) for f in ('reward', 'public', 'private', 'outcome', 'failure')}, 'time': time.time()}


def harvest(out: Path, todo: list[dict], recorded: set) -> list[dict]:
    """Grades of `todo` specs that an earlier pass's Harbor finished but never recorded: the grader was killed (e.g. held
    over memory) after the trials ran and before the batch's rows were appended. A batch dir is removed once recorded,
    so every batch dir left whose name has no row is such a pass. Matched by gid (derived from the key) and the staged
    patch; only trials whose verifier wrote reward.json count (one cut mid-verifier is graded again, never scored 0)."""
    want = {f"{s['release_id']}-{sha(key(s).encode())[:10]}": s for s in todo}
    rows = []
    for batch in sorted((out / 'batches').iterdir()) if (out / 'batches').exists() else []:
        if batch.name in recorded:
            continue
        for gid, t in trial_dirs(out / 'jobs' / batch.name).items():
            s, staged = want.get(gid), batch / gid / 'grade' / 'model.patch'
            if s is None or not staged.exists() or sha(staged.read_bytes()) != sha(s['patch'] or b''):
                continue
            try:
                res = parse_trial(t)
            except (OSError, ValueError, KeyError):
                continue
            if res.get('outcome') != 'graded':
                continue
            rows.append({'key': key(s), **{f: s[f] for f in ('source_root', 'uid', 'task', 'release_id', 'variant')},
                         'pre_artifacts_exit': s.get('pre_artifacts_exit'), 'patch_sha256': sha(s['patch'] or b''),
                         'patch_bytes': len(s['patch'] or b''), 'gid': gid, 'batch': batch.name, 'harvested': True,
                         'time': time.time(), **res})
            del want[gid]
    return rows


def grade(specs: list[dict], out: Path, concurrency: int, max_tries: int, label: str,
          isolate_bytes: int | None = None) -> list[dict]:
    """Grade `specs` (skipping keys already graded or cached by patch); append to out/grades.jsonl. isolate_bytes: grade
    each distinct patch alone under that memory limit (run_isolated) instead of one Harbor batch."""
    out.mkdir(parents=True, exist_ok=True)
    gfile = out / 'grades.jsonl'
    done = load(gfile)
    # patch_missing is re-checked on every pass (an attempt read while its directory was being packed); it is logged
    # once per key
    final = {g['key']: g for g in done if g['outcome'] not in ('infrastructure', 'patch_missing')}
    logged_missing = {g['key'] for g in done if g['outcome'] == 'patch_missing'}
    tries = {}
    for g in done:
        if g['outcome'] == 'infrastructure':
            tries[g['key']] = tries.get(g['key'], 0) + 1
    by_patch = {(g['release_id'], g['patch_sha256']): g for g in final.values() if g.get('patch_sha256')}
    todo, rows = [], []
    for s in specs:
        k = key(s)
        if k in final or tries.get(k, 0) >= max_tries:
            continue
        base = {'key': k, **{f: s[f] for f in ('source_root', 'uid', 'task', 'release_id', 'variant')},
                'pre_artifacts_exit': s.get('pre_artifacts_exit')}
        if s.get('missing'):
            if k not in logged_missing:
                rows.append({**base, 'outcome': 'patch_missing', 'reward': None, 'time': time.time()})
            continue
        ps = sha(s['patch'] or b'')
        hit = by_patch.get((s['release_id'], ps))
        if hit:
            rows.append({**base, 'patch_sha256': ps, 'patch_bytes': len(s['patch'] or b''), 'cached_from': hit['key'],
                         **{f: hit.get(f) for f in ('reward', 'public', 'private', 'outcome', 'failure')}, 'time': time.time()})
            continue
        todo.append(s)
    append(gfile, rows)
    found = harvest(out, todo, {g.get('batch') for g in done})
    if found:
        hits = {(g['release_id'], g['patch_sha256']): g for g in found}
        keys = {g['key'] for g in found}
        rest = []
        for s in todo:
            hit = hits.get((s['release_id'], sha(s['patch'] or b'')))
            if key(s) in keys:
                continue
            if hit:
                found.append(cached_row(s, hit))
            else:
                rest.append(s)
        append(gfile, found)
        rows, todo = rows + found, rest
    # one grade per distinct (task, patch) in this batch; the rest are cached from it afterwards
    first, dupes = {}, []
    for s in todo:
        kk = (s['release_id'], sha(s['patch'] or b''))
        (dupes.append(s) if kk in first else first.__setitem__(kk, s))
    if not first:
        return rows
    if isolate_bytes:
        new = []
        for s in first.values():
            new.append(run_isolated(s, out, isolate_bytes, out / 'harbor.log'))
            append(gfile, [new[-1]])
            print(f"isolated {new[-1]['gid']}: {new[-1]['outcome']} reward {new[-1]['reward']} "
                  f"peak {new[-1]['peak_mem_bytes'] / 2**30:.1f} GiB", flush=True)
        return rows + new + cache_dupes(gfile, new, dupes)
    name = f'{label}-{time.strftime("%Y%m%dT%H%M%S", time.gmtime())}-{os.urandom(2).hex()}'   # unique per pass
    batch = out / 'batches' / name
    staged = stage(list(first.values()), batch)
    rc = run_batch(batch, out / 'jobs', name, concurrency, out / 'harbor.log')
    trials = trial_dirs(out / 'jobs' / name)
    new = []
    for gid, s in staged.items():
        ps = sha(s['patch'] or b'')
        base = {'key': key(s), **{f: s[f] for f in ('source_root', 'uid', 'task', 'release_id', 'variant')},
                'pre_artifacts_exit': s.get('pre_artifacts_exit'), 'patch_sha256': ps, 'patch_bytes': len(s['patch'] or b''),
                'gid': gid, 'batch': name, 'harbor_rc': rc, 'time': time.time()}
        t = trials.get(gid)
        new.append({**base, **(parse_trial(t) if t else {'outcome': 'infrastructure', 'reward': None,
                                                          'exception': 'no trial dir'})})
    append(gfile, new)
    cached = cache_dupes(gfile, new, dupes)
    shutil.rmtree(batch, ignore_errors=True)
    return rows + new + cached


def cache_dupes(gfile: Path, new: list[dict], dupes: list[dict]) -> list[dict]:
    hits = {(g['release_id'], g['patch_sha256']): g for g in new if g['outcome'] != 'infrastructure'}
    cached = [cached_row(s, hits[s['release_id'], sha(s['patch'] or b'')]) for s in dupes
              if (s['release_id'], sha(s['patch'] or b'')) in hits]
    append(gfile, cached)
    return cached


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    n = sub.add_parser('nop', help='grade the empty patch (baseline) of release tasks')
    n.add_argument('--ids', default='all')
    n.add_argument('--round-wait-sec', type=int, default=1200, help='wait before re-running infrastructure failures')
    pr = sub.add_parser('probe', help='leak check: network probes in the env sandbox of release tasks')
    pr.add_argument('--ids', default='001,061')
    c = sub.add_parser('campaigns', help='grade the resolved attempts of eval campaigns')
    c.add_argument('roots', nargs='+', type=Path)
    c.add_argument('--follow', action='store_true', help='keep grading until every campaign has completion.json')
    c.add_argument('--poll-sec', type=int, default=120)
    c.add_argument('--isolate-mem-gb', type=float, default=None,
                   help='grade each remaining patch alone, killing (verifier_oom, reward 0) one over this memory')
    rc = sub.add_parser('recover', help='grade unresolved slots that ended normally (audit_terminal.py output)')
    rc.add_argument('--audit', type=Path, required=True)
    rc.add_argument('--seed', type=Path, action='append', default=[],
                    help='grades.jsonl to reuse for identical (task, patch) pairs')
    for p in (n, c, pr, rc):
        p.add_argument('--out', type=Path, default=None)
        p.add_argument('--concurrency', type=int, default=12)
        p.add_argument('--max-tries', type=int, default=3)
    a = ap.parse_args()
    if a.cmd == 'recover':
        out = a.out or OUT / 'recovery'
        out.mkdir(parents=True, exist_ok=True)
        specs, rows = recovery_specs(json.loads(a.audit.read_text()))
        (out / 'attempts.json').write_text(json.dumps(rows, indent=1) + '\n')
        if a.seed and not (out / 'grades.jsonl').exists():   # identical patches graded once (as campaigns)
            want = {(s['release_id'], sha(s['patch'])) for s in specs if s.get('patch') is not None}
            seen = [g for path in a.seed for g in load(path)
                    if g.get('reward') is not None and (g['release_id'], g.get('patch_sha256')) in want]
            append(out / 'grades.jsonl', seen)
        for _ in range(a.max_tries):
            grade(specs, out, a.concurrency, a.max_tries, 'recover')
        done = {g['key'] for g in load(out / 'grades.jsonl') if g.get('reward') is not None}
        print(f'{sum(key(s) in done for s in specs)}/{len(specs)} patch variants graded, {len(rows)} slots')
        return
    if a.cmd == 'probe':
        out = a.out or OUT / 'probe'
        specs = [{'source_root': 'probe', 'uid': f'probe-{i}', 'task': f'swesci-{i}', 'release_id': i, 'variant': 'probe',
                  'patch': b''} for i in a.ids.split(',')]
        name = f'probe-{time.strftime("%Y%m%dT%H%M%S", time.gmtime())}'
        stage(specs, out / 'batches' / name)
        # the synth workers' sandbox network settings (synth/worker.py): offline, proxy variables kept with the
        # offline bypass list, no package proxy
        rc = run_batch(out / 'batches' / name, out / 'jobs', name, a.concurrency, out / 'harbor.log', agent=PROBE,
                       extra_env={'HARBOR_NS_OFFLINE_BYPASS': '1'})
        res = {}
        for gid, t in trial_dirs(out / 'jobs' / name).items():
            p = t / 'agent' / 'probe.json'
            res[gid] = json.loads(p.read_text()) if p.exists() else None
        (out / f'{name}.json').write_text(json.dumps({'harbor_rc': rc, 'probes': res}, indent=1) + '\n')
        print(json.dumps(res, indent=1)[:4000])
        return
    if a.cmd == 'nop':
        out = a.out or OUT / 'nop'
        ids = sorted(p.name.split('_')[1] for p in (RELEASE / 'tasks').iterdir()) if a.ids == 'all' else a.ids.split(',')
        specs = [{'source_root': 'nop', 'uid': f'empty-{i}', 'task': f'swesci-{i}', 'release_id': i, 'variant': 'empty',
                  'patch': b''} for i in ids]
        for i in range(a.max_tries):
            rows = grade(specs, out, a.concurrency, a.max_tries, 'nop')
            if not any(r['outcome'] == 'infrastructure' for r in rows):
                break
            if i + 1 < a.max_tries:
                time.sleep(a.round_wait_sec)   # e.g. Docker Hub's pull limit (~100/h authenticated): let it refill
        latest = {g['key']: g for g in load(out / 'grades.jsonl')}
        summary = {'tasks': len(specs), 'outcomes': {}, 'reward1': sorted(g['release_id'] for g in latest.values() if g.get('reward') == 1)}
        for g in latest.values():
            summary['outcomes'][g['outcome']] = summary['outcomes'].get(g['outcome'], 0) + 1
        (out / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
        print(json.dumps(summary))
        return
    out = a.out or OUT / 'campaigns'
    while True:
        specs, rows = campaign_specs(a.roots)
        (out).mkdir(parents=True, exist_ok=True)
        (out / 'attempts.json').write_text(json.dumps(rows) + '\n')
        iso = int(a.isolate_mem_gb * 2**30) if a.isolate_mem_gb else None
        grade(specs, out, a.concurrency, a.max_tries, 'c', isolate_bytes=iso)
        if not a.follow or all((r / 'ops' / 'completion.json').exists() for r in a.roots):
            specs, rows = campaign_specs(a.roots)   # the last attempts resolved before completion
            (out / 'attempts.json').write_text(json.dumps(rows) + '\n')
            grade(specs, out, a.concurrency, a.max_tries, 'c', isolate_bytes=iso)
            break
        time.sleep(a.poll_sec)


if __name__ == '__main__':
    sys.exit(main())
