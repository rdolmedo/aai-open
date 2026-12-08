"""Grade Harvey LAB attempts of synth eval campaigns with the rewardkit port (aa_evals.harveylab.judge) on the shared
judge pools. Run with the grader venv (/data/aai/evals2/lab/venv-grade: rewardkit 0.1.4, markitdown 0.1.5, aiohttp)
and PYTHONPATH = the repo snapshot.

  python -m aa_evals.harveylab.grade --campaign <root> [--campaign ...] --out /data/aai/evals2/lab/grades \
      [--judge qwen|ds] [--cut 7200] [--follow 120]

For every canonical eval attempt (eval/manifest.json canonical_id) the verifier snapshot
harbor/<trial>/verifier/output.tar.gz (test.sh: tar of /workspace/output) is unpacked into node-local scratch (tarfile
`data` filter: agent-written, untrusted) and each criterion of the task's official tests/judge.toml
(<tasks>/judge/<task>.toml) is judged. With --cut S the snapshot is the output tar taken at S seconds of agent wall time
(agent/patch-snapshot/model.<S>s.patch; `agent_ended_first` -> the final snapshot). An attempt without a snapshot has
no deliverable: every criterion fails without a call.
Results (resumable; an existing result is kept):
  <out>/<judge tag><campaign id>[/cut<S>]/<task>__a<attempt>.json   summary + per-criterion verdicts and reasoning
A judge infrastructure failure leaves no result (a re-run grades it); exit 3 if any attempt failed.
--follow N re-reads the manifests every N s until every campaign has ops/completion.json or ops/CANCELLED.json.
Arm C (shared prefix): an attempt shared from arm F (`shared_from`) is the same output, graded once, under arm F.
"""
from __future__ import annotations

import argparse
import asyncio
import io
import json
import os
import shutil
import socket
import sys
import tarfile
import tempfile
import time
import tomllib
import traceback
import zipfile
from pathlib import Path

from aa_evals.harveylab import judge as J

TASKS = Path('/data/aai/evals2/lab/tasks/v1')
SNAPSHOT = 'verifier/output.tar.gz'
JUDGES = {
    'qwen': {'arm': 'qwen38-27b-medium-pin', 'tag': ''},
    'ds': {'arm': 'dsv41-flash-max-pin', 'tag': 'dsv41max-'},
}


def atomic_write(path: Path, data: bytes):
    tmp = path.with_name(path.name + f'.tmp{os.getpid()}')
    tmp.write_bytes(data)
    os.replace(tmp, path)


def campaign_attempts(root: Path, kind: str = 'eval') -> list[dict]:
    """[{uid, task, attempt, retry[, shared_from]}] of the canonical attempts."""
    path = root / kind / 'manifest.json'
    if not path.exists():
        return []
    man = json.loads(path.read_text())
    out = []
    for r in man.get('records', []):
        if r.get('canonical_id'):
            g = next((g for g in r['generations'] if g['id'] == r['canonical_id']), {})
            out.append({'uid': r['canonical_id'], 'task': r['task'], 'attempt': r['attempt'], 'retry': g.get('retry'),
                        **({'shared_from': r['shared_from']} if r.get('shared_from') else {})})
    return out


def _members(root: Path, kind: str, uid: str):
    """(names, reader) over an attempt's files: its raw directory, else its archive shard."""
    raw = root / kind / 'raw' / uid
    if raw.is_dir():
        names = [str(p.relative_to(raw)) for p in raw.rglob('*') if p.is_file()]
        return names, lambda n: (raw / n).read_bytes()
    index = json.loads((root / kind / 'attempts' / 'index.json').read_text())
    loc = index['attempts'].get(uid)
    if loc is None:
        raise FileNotFoundError(f'{uid} is neither a directory nor in the archive index')
    z = zipfile.ZipFile(root / kind / 'attempts' / index['shards'][str(loc[0])]['zip'])
    pre = uid + '/'
    names = [n[len(pre):] for n in z.namelist() if n.startswith(pre) and not n.endswith('/')]
    return names, lambda n: z.read(pre + n)


def read_output(root: Path, kind: str, uid: str, cut: int | None = None) -> tuple[bytes | None, str]:
    """The /workspace/output tar of an attempt (final, or at the --cut) -> (bytes or None, source)."""
    names, read = _members(root, kind, uid)
    if cut:
        snaps = sorted(n for n in names if n.endswith('agent/patch-snapshot/snapshot.json'))
        if snaps:
            recs = json.loads(read(snaps[-1]))
            recs = recs if isinstance(recs, list) else recs.get('cuts', [recs])
            rec = next((r for r in recs if int(r.get('cut_sec', -1)) == cut), None)
            if rec and rec.get('state') == 'taken':
                tar = sorted(n for n in names if n.endswith(f'agent/patch-snapshot/model.{cut}s.patch'))
                return (read(tar[-1]), f'cut{cut}') if tar else (None, f'cut{cut}-missing')
            if rec and rec.get('state') not in ('agent_ended_first', 'before_start'):
                return None, f'cut{cut}-{rec.get("state")}'
    hits = sorted(n for n in names if n.startswith('harbor/') and n.endswith(SNAPSHOT))
    return (read(hits[-1]), 'final') if hits else (None, 'none')


def unresolved_attempts(root: Path, wanted: set, kind: str = 'eval') -> list[dict]:
    """Recovery (--recover): [{uid, task, attempt, retry, recover}] for unresolved manifest slots named in `wanted`
    (<task>__a<k>), each standing for the slot's last generation (an attempt whose agent finished but whose post-
    processing failed, e.g. a quarantined export or a verifier timeout)."""
    path = root / kind / 'manifest.json'
    if not path.exists():
        return []
    out = []
    for r in json.loads(path.read_text()).get('records', []):
        if r.get('canonical_id') or f"{r['task']}__a{r['attempt']}" not in wanted or not r.get('generations'):
            continue
        g = r['generations'][-1]
        out.append({'uid': g['id'], 'task': r['task'], 'attempt': r['attempt'], 'retry': g.get('retry'),
                    'recover': True})
    return out


def recover_output(root: Path, kind: str, uid: str) -> tuple[bytes | None, str, dict | None]:
    """An unresolved slot's /workspace/output: the verifier's tar if it reads whole ('final'), else a tar rebuilt from
    Harbor's artifacts copy of /workspace/output ('harbor-artifacts', a flagged recovery). Also the arm-C replay
    summary (branch-replay.json) for the slot's validity, or None."""
    names, read = _members(root, kind, uid)
    rep = sorted(n for n in names if n.startswith('harbor/') and n.endswith('branch-replay.json'))
    replay = json.loads(read(rep[-1])) if rep else None
    replay = {k: replay.get(k) for k in ('state', 'served', 'replayable_exchanges', 'diverged', 'forced_by_class',
                                         'state_risk', 'exact')} if replay else None
    hits = sorted(n for n in names if n.startswith('harbor/') and n.endswith(SNAPSHOT))
    if hits:
        data = read(hits[-1])
        try:
            with tarfile.open(fileobj=io.BytesIO(data)) as t:
                for m in t.getmembers():
                    if m.isfile():
                        t.extractfile(m).read()
            return data, 'final', replay
        except (tarfile.TarError, OSError, EOFError):
            pass
    marker = '/artifacts/workspace/output/'
    art = sorted(n for n in names if n.startswith('harbor/') and marker in n)
    if not art:
        return None, 'none', replay
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w') as t:
        for n in art:
            b = read(n)
            ti = tarfile.TarInfo('output/' + n.split(marker, 1)[1])
            ti.size = len(b)
            t.addfile(ti, io.BytesIO(b))
    return buf.getvalue(), 'harbor-artifacts', replay


def unpack(data: bytes, dest: Path) -> int:
    """Unpack an output tar (gz or plain) under dest (-> dest/output/...); unsafe members are skipped."""
    dest.mkdir(parents=True)
    tmp = dest.parent / (dest.name + '.tar')
    tmp.write_bytes(data)
    n = 0
    try:
        with tarfile.open(tmp) as t:
            for m in t.getmembers():
                try:
                    t.extract(m, dest, filter='data')
                    n += m.isfile()
                except (tarfile.FilterError, OSError):
                    pass
    except tarfile.TarError:
        pass   # an empty or truncated snapshot: no output
    tmp.unlink()
    return n


def campaign_finished(root: Path) -> bool:
    return (root / 'ops' / 'completion.json').exists() or (root / 'ops' / 'CANCELLED.json').exists()


class Grader:
    def __init__(self, a):
        from aa_evals.judges.arms import ARMS
        self.a = a
        self.cfg = JUDGES[a.judge]
        if a.judge == 'ds':
            from tbshared.ds_judge_pool import DsJudgePool
            self.pool = DsJudgePool(client='lab', tier='backfill')
        else:
            from tbshared.judge_pool import JudgePool
            self.pool = JudgePool(a.pool, client='lab') if a.pool else JudgePool(client='lab')
        self.body = dict(ARMS[self.cfg['arm']].extra)
        self.crit_sem = asyncio.Semaphore(a.criterion_concurrency)
        self.attempt_sem = asyncio.Semaphore(a.attempt_concurrency)
        self.session = None
        self.failed = 0
        self.scratch = Path(a.scratch or os.environ.get('_CONDOR_SCRATCH_DIR') or tempfile.gettempdir())
        self.criteria_cache: dict[str, list] = {}
        # --sample (dsjudge_sample.py): {campaign: {<task>__a<k>: [criterion names]}}; only those are judged
        self.sample = None
        if a.sample:
            doc = json.loads(Path(a.sample).read_text())
            self.sample = {c: v['criteria'] for c, v in doc['campaigns'].items()}

    def criteria(self, task: str) -> list:
        if task not in self.criteria_cache:
            path = Path(self.a.tasks) / 'judge' / f'{task}.toml'
            self.criteria_cache[task] = J.criteria_from_toml(tomllib.loads(path.read_text()))
        return self.criteria_cache[task]

    async def chat(self, body: dict, key: str | None) -> dict:
        try:
            return await self.pool.chat(self.session, body, key=key, timeout=self.a.request_timeout)
        except RuntimeError as e:
            raise J.JudgeInfraError(str(e)) from e

    def out_dir(self, root: Path) -> Path:
        d = Path(self.a.out) / f'{self.cfg["tag"]}{root.name}'
        if self.a.sample:
            stem = Path(self.a.sample).stem
            d = d / (stem if stem.startswith('sample') else f'sample-{stem}')
        return d / f'cut{self.a.cut}' if self.a.cut else d

    async def grade_one(self, root: Path, item: dict, out_dir: Path):
        name = f"{item['task']}__a{item['attempt']}"
        res_path = out_dir / f'{name}.json'
        if res_path.exists():
            return
        async with self.attempt_sem:
            t0 = time.time()
            base = {'campaign': root.name, 'task': item['task'], 'attempt': item['attempt'], 'uid': item['uid'],
                    'retry': item['retry'], 'judge': self.a.judge, 'judge_arm': self.cfg['arm'], 'cut': self.a.cut,
                    'host': socket.gethostname()}
            criteria = self.criteria(item['task'])
            if self.sample is not None:
                keep = set(self.sample[root.name][name])
                criteria = [c for c in criteria if c.name in keep]
                if len(criteria) != len(keep):
                    raise ValueError(f'{name}: sample names criteria the task does not have')
            if item.get('recover'):
                data, source, replay = recover_output(root, 'eval', item['uid'])
                base['recovered'] = {'source': source, 'replay': replay,
                                     'rule': 'unresolved slot graded from its own outputs (coordinator 12-05); '
                                             "'final' = complete verifier tar, 'harbor-artifacts' = flagged recovery"}
            else:
                data, source = read_output(root, 'eval', item['uid'], self.a.cut)
            work = Path(tempfile.mkdtemp(prefix='labgrade-', dir=self.scratch))
            try:
                files = unpack(data, work / 'ws') if data else 0
                renderer = J.Renderer(work / 'ws')
                present = sorted(str(p.relative_to(work / 'ws')) for p in (work / 'ws').rglob('*') if p.is_file()) \
                    if data else []
                res = await J.judge_attempt(criteria, renderer, self.chat, self.body, key=None,
                                            semaphore=self.crit_sem)
            except J.JudgeInfraError as e:
                self.failed += 1
                print(f'{name}: JUDGE INFRA FAILURE, not scored: {e}', flush=True)
                return
            finally:
                shutil.rmtree(work, ignore_errors=True)
            res = {**base, 'source': source, 'output_files': present, 'n_output_files': files, **res,
                   'seconds': round(time.time() - t0, 1)}
            atomic_write(res_path, json.dumps(res, indent=1).encode())
            u = res['judge_usage']
            print(f"{name}: {res['n_passed']}/{res['n_criteria']} all_pass={res['all_pass']} source={source} "
                  f"calls={res['judge_calls']} prompt={u.get('prompt_tokens', 0)} out={u.get('completion_tokens', 0)} "
                  f"({res['seconds']} s)", flush=True)

    async def pass_once(self) -> bool:
        """Grade what is ready; True when every campaign is finished and graded."""
        done = True
        jobs = []
        for c in self.a.campaign:
            root = Path(c)
            finished = campaign_finished(root)
            out_dir = self.out_dir(root)
            out_dir.mkdir(parents=True, exist_ok=True)
            items = [i for i in campaign_attempts(root) if not i.get('shared_from')]
            if self.sample is not None:
                picked = self.sample.get(root.name, {})
                items = [i for i in items if f"{i['task']}__a{i['attempt']}" in picked]
            if self.a.recover:
                items += unresolved_attempts(root, set(self.a.recover))
            if self.a.attempts:
                keep = set(self.a.attempts)
                items = [i for i in items if f"{i['task']}__a{i['attempt']}" in keep]
            for item in items:
                jobs.append(self.grade_one(root, item, out_dir))
            done &= finished
        results = await asyncio.gather(*jobs, return_exceptions=True)
        for r in results:
            if isinstance(r, BaseException):
                self.failed += 1
                traceback.print_exception(r)
        return done

    async def run(self):
        import aiohttp
        conn = aiohttp.TCPConnector(limit=0)
        async with aiohttp.ClientSession(connector=conn) as self.session:
            while True:
                done = await self.pass_once()
                if not self.a.follow or done:
                    break
                await asyncio.sleep(self.a.follow)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--campaign', action='append', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--tasks', default=str(TASKS))
    ap.add_argument('--judge', choices=sorted(JUDGES), default='qwen')
    ap.add_argument('--pool', help='judge pool file (qwen; default tbshared.judge_pool.POOL)')
    ap.add_argument('--cut', type=int, help='grade the output snapshot at this many seconds of agent wall time')
    ap.add_argument('--attempts', nargs='*', help='only these <task>__a<k>')
    ap.add_argument('--recover', nargs='*', help='also grade these unresolved slots (<task>__a<k>) from their own '
                                                 'outputs (recover_output); the grade records `recovered`')
    ap.add_argument('--sample', help='criterion sample (dsjudge_sample.py): judge only its criteria, into '
                                     '<out>/<tag><campaign>/<sample stem>/')
    ap.add_argument('--criterion-concurrency', type=int, default=256)
    ap.add_argument('--attempt-concurrency', type=int, default=16)
    ap.add_argument('--request-timeout', type=float, default=1800)
    ap.add_argument('--follow', type=int, default=0)
    ap.add_argument('--scratch')
    a = ap.parse_args()
    g = Grader(a)
    asyncio.run(g.run())
    if g.failed:
        print(f'{g.failed} attempt(s) not graded (judge infra); re-run to grade them', flush=True)
        sys.exit(3)


if __name__ == '__main__':
    main()
