"""Grade PaperBench Code-Dev attempts of synth eval campaigns with the shared Qwen3.8 judge pool (tbshared.judge_pool).

  python3 -m aa_evals.paperbench.grade --campaign /data/aai/tbench/synth/<id> [--campaign ...] \
      --out /data/aai/evals2/paperb/grades [--pass 0] [--leaf-concurrency 192] [--attempt-concurrency 6]

For every canonical eval attempt (eval/manifest.json `canonical_id`; with --all-generations every finished generation)
the verifier snapshot harbor/<trial>/verifier/submission_dir.tar.gz (the whole /home/submission without .git and files
over 10 MB: Code-Dev grades the submission as left, `git clean` runs only before reproduce.sh, which Code-Dev never
runs) is unpacked into node-local scratch with tarfile's `data` filter (agent-written content is untrusted) and graded
by judge.CodeDevJudge. An attempt without a snapshot has no submission: score 0 without judge calls (official
early_exit_grade). Results, resumable (an existing result is kept):
  <out>/<campaign id>/pass<P>/<task>__a<attempt>.json        summary + graded tree
  <out>/<campaign id>/pass<P>/<task>__a<attempt>.leaves.jsonl.gz   per-leaf judge records (rank/grade/parse outputs)
A judge infrastructure failure leaves no result (re-run grades it again); the run exits 3 if any attempt failed.
--follow N re-reads the manifests every N s and grades attempts as they finish, until every campaign has
ops/completion.json or ops/CANCELLED.json (one grader job per campaign group while it runs).

Judge GPU-h: while it runs, the grader samples the judge pool members' vLLM counters every minute into
<out>/_meter/judge.<host>.<pid>.jsonl (aa_evals.paperbench.meter); score.py charges each campaign its share of the
judge tokens generated (completion tokens in its grade files).

Affinity: one attempt's calls go to one judge member (key paper:uid), so the paper prefix stays cached there while a
paper's attempts spread over the members (keying on the paper alone put a 306-leaf paper's every attempt on one member).

Arm C (ev2-tb21 shared prefix): an attempt whose arm F run ended before the notice is shared (`shared_from` in arm C's
manifest, canonical_id = arm F's uid). It is the same submission, so it is not graded again here: score.py takes arm
F's grade for it (same uid checked).
"""
from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import os
import shutil
import socket
import sys
import tarfile
import tempfile
import time
import traceback
import zipfile
from pathlib import Path

from aa_evals.paperbench import judge as J
from aa_evals.paperbench import meter
from aa_evals.paperbench.official import RAW

TOKENIZER = '/data/aai/models/Qwen3.8-27B-FP8/tokenizer.json'
JUDGE_CONTEXT = 262_144          # judge max_model_len (aa_evals grade.py judge protocol)
ARM = 'qwen38-27b-medium-pin'
PARSE_ARM = 'qwen38-27b-nothink-cap4k'
DS_CHECKPOINT = '/data/aai/tbench/synth/shared/checkpoints/deepseek-v41-flash-1017/1bae0e1088993b9b82de08f59de5be5a34e42170'
# --judge: the headline judge (Qwen3.8 pool) or the second judge (user decision 12-04: DeepSeek V4.1 Flash on the ds pool
# at the lowest priority, tbshared.ds_judge_pool.DsJudgePool, #727). Both use the same official prompts; the structured parse is
# always Qwen3.8 nothink on the Qwen pool (a fixed parser, as official uses gpt-4o for every judge), so the judges
# differ only in the file-ranking and grading calls. The DS server's max-model-len (132,000) leaves the DS judge a
# smaller code budget than Qwen's: each leaf record says whether its files were truncated.
JUDGES = {
    'qwen': {'arm': ARM, 'tokenizer': TOKENIZER, 'context': JUDGE_CONTEXT, 'tag': '', 'meter': 'judge'},
    'ds': {'arm': 'dsv41-flash-max-pin', 'tokenizer': f'{DS_CHECKPOINT}/tokenizer.json', 'context': 132_000,
           'pool': '/data/aai/tbench/tasksynth/ds-pool.json', 'tag': 'dsv41max-', 'meter': 'dsjudge'},
}
SNAPSHOT = 'verifier/submission_dir.tar.gz'


def paper_id_of(task: str) -> str:
    for p in ('pbtest-', 'pbdev-', 'pb-'):
        if task.startswith(p):
            return task[len(p):]
    return task


def read_partial(path: Path, uid: str) -> dict:
    """Leaf records an earlier run of this grader wrote for this attempt (uid must match: a re-run attempt is
    another submission). A line cut by a crash or a 0-byte Lustre write is skipped (that leaf is graded again)."""
    done = {}
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return done
    for line in lines:
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if d.get('uid') == uid and isinstance(d.get('rec'), dict) and 'leaf' in d['rec']:
            done[d['rec']['leaf']] = d['rec']
    return done


def append_partial(path: Path, uid: str, rec: dict):
    """Best effort: the resume file never stops grading."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'a') as f:
            f.write(json.dumps({'uid': uid, 'rec': rec}) + '\n')
    except OSError:
        pass


class Both:
    """Async context manager holding two semaphores, acquired in order (the member's first, so a leaf waiting for
    its member holds no global permit) and released in reverse."""

    def __init__(self, first: asyncio.Semaphore, second: asyncio.Semaphore):
        self.first, self.second = first, second

    async def __aenter__(self):
        await self.first.acquire()
        try:
            await self.second.acquire()
        except BaseException:
            self.first.release()
            raise
        return self

    async def __aexit__(self, *exc):
        self.second.release()
        self.first.release()
        return False


def atomic_write(path: Path, data: bytes, tries: int = 3):
    """tmp + rename, then read back: on 12-04 a Lustre EIO left two 0-byte leaves files after the rename (fre a1,
    semantic a1), with no error raised. A short or differing read-back is rewritten, up to `tries` times."""
    for i in range(tries):
        tmp = path.with_name(path.name + f'.tmp{os.getpid()}')
        tmp.write_bytes(data)
        os.replace(tmp, path)
        try:
            if path.read_bytes() == data:
                return
        except OSError:
            pass
        print(f'{path.name}: read-back differs after write {i + 1}/{tries}; rewriting', flush=True)
    raise OSError(f'{path}: could not write {len(data)} bytes intact after {tries} tries')


def campaign_attempts(root: Path, kind: str = 'eval', all_generations: bool = False) -> list[dict]:
    """[{uid, task, attempt, retry[, shared_from]}] of the attempts to grade."""
    man = json.loads((root / kind / 'manifest.json').read_text())
    out = []
    for r in man['records']:
        if all_generations:
            for g in r['generations']:
                if g.get('status') != 'active' and not g.get('infrastructure_failure'):
                    out.append({'uid': g['id'], 'task': r['task'], 'attempt': r['attempt'], 'retry': g.get('retry')})
        elif r.get('canonical_id'):
            g = next((g for g in r['generations'] if g['id'] == r['canonical_id']), {})
            out.append({'uid': r['canonical_id'], 'task': r['task'], 'attempt': r['attempt'], 'retry': g.get('retry'),
                        **({'shared_from': r['shared_from']} if r.get('shared_from') else {})})
    return out


def read_snapshot(root: Path, kind: str, uid: str) -> bytes | None:
    """The attempt's submission_dir.tar.gz bytes (directory first, then its archive shard), None if it has none."""
    raw = root / kind / 'raw' / uid
    if raw.is_dir():
        hits = sorted(raw.glob(f'harbor/*/{SNAPSHOT}')) + sorted(raw.glob(f'harbor/trial/*/{SNAPSHOT}'))
        return hits[-1].read_bytes() if hits else None
    index = json.loads((root / kind / 'attempts' / 'index.json').read_text())
    loc = index['attempts'].get(uid)
    if loc is None:
        raise FileNotFoundError(f'{uid} is neither a directory nor in the archive index')
    with zipfile.ZipFile(root / kind / 'attempts' / index['shards'][str(loc[0])]['zip']) as z:
        names = sorted(n for n in z.namelist() if n.startswith(uid + '/harbor/') and n.endswith(SNAPSHOT))
        return z.read(names[-1]) if names else None


def unpack(data: bytes, dest: Path) -> int:
    dest.mkdir(parents=True)
    tmp = dest.parent / (dest.name + '.tar.gz')
    tmp.write_bytes(data)
    n = 0
    with tarfile.open(tmp) as t:
        for m in t.getmembers():
            try:
                t.extract(m, dest, filter='data')
                n += m.isfile()
            except (tarfile.FilterError, OSError):
                pass   # unsafe (absolute, outside, device) or unwritable member: skipped
    tmp.unlink()
    return n


def campaign_finished(root: Path) -> bool:
    return (root / 'ops' / 'completion.json').exists() or (root / 'ops' / 'CANCELLED.json').exists()


def progress_line(name: str, out: dict, tok: dict, dt: float) -> str:
    """One graded attempt; a leaf-sample result has no paper score (sample.py)."""
    sc = 'sample' if out.get('score') is None else f"{out['score']:.4f}"
    return (f"{name}: score {sc} leaves {out.get('num_graded_leaves', out['num_leaf_nodes'])} invalid "
            f"{out['num_invalid_leaf_nodes']} calls {tok['calls']} prompt {tok['prompt']} completion {tok['completion']} "
            f"{dt:.0f}s")


class Grader:
    def __init__(self, a):
        from aa_evals.judges.arms import ARMS
        from tbshared.judge_pool import JudgePool
        self.a = a
        self.cfg = JUDGES[a.judge]
        self.pool = JudgePool(a.pool, client='paperb') if a.pool else JudgePool(client='paperb')   # Qwen: parse (+judge)
        if a.judge == 'ds':
            try:
                from tbshared.ds_judge_pool import DsJudgePool
            except ImportError as e:
                raise SystemExit('--judge ds needs tbshared.ds_judge_pool (ev2-imopb, #727)') from e
            self.jpool = DsJudgePool(client='paperb', tier='backfill')
        else:
            self.jpool = self.pool
        self.tok = J.Tok.from_file(a.tokenizer or self.cfg['tokenizer'])
        self.body = dict(ARMS[self.cfg['arm']].extra)
        self.parse_body = dict(ARMS[PARSE_ARM].extra)
        self.n_ctx = (a.judge_context or self.cfg['context']) - self.body['max_tokens']
        self.leaf_sem = asyncio.Semaphore(a.leaf_concurrency)
        # per judge member (12-05): one global semaphore let leaves queued at congested members (they hold a permit
        # while the gate queues them) take every permit, so attempts pinned to idle members never ran (pb4, lab1, lab2
        # idle while pb2/pb3/pb5 held ~1,100 queued paperb requests)
        self.member_sems: dict[str, asyncio.Semaphore] = {}
        # per judge member attempt slots (12-05): attempts pinned to congested members held every attempt slot while
        # attempts for idle members waited (4 of 15 members idle); an attempt now waits for its member's slot first
        self.member_attempt_sems: dict[str, asyncio.Semaphore] = {}
        # --leaf-sample: grade only a frozen stratified leaf sample (sample.py), into <tag>sample-pass<P>
        self.sample = json.loads(Path(a.leaf_sample).read_text()) if a.leaf_sample else None
        self.attempt_sem = asyncio.Semaphore(a.attempt_concurrency)
        self.session = None
        self.failed = 0
        self.errors = 0
        self.scratch = Path(a.scratch or os.environ.get('_CONDOR_SCRATCH_DIR') or tempfile.gettempdir())

    def member_url(self, key: str):
        try:
            return self.jpool.url(key) if hasattr(self.jpool, 'url') else None
        except Exception:   # noqa: BLE001  (pool momentarily unreadable)
            return None

    def attempt_gate(self, key: str):
        """The attempt's slot: its judge member's (--attempts-per-member), then the global --attempt-concurrency."""
        url = self.member_url(key) if self.a.attempts_per_member else None
        if not url:
            return self.attempt_sem
        sem = self.member_attempt_sems.setdefault(url, asyncio.Semaphore(self.a.attempts_per_member))
        return Both(sem, self.attempt_sem)

    def leaf_gate(self, key: str):
        """The attempt's leaf semaphore: its judge member's (the key's rendezvous URL), then the global cap."""
        url = self.member_url(key) if self.a.leaf_concurrency_per_member else None
        if not url:
            return self.leaf_sem
        sem = self.member_sems.setdefault(url, asyncio.Semaphore(self.a.leaf_concurrency_per_member))
        return Both(sem, self.leaf_sem)

    async def chat(self, body: dict, key: str | None) -> dict:
        try:
            return await self.jpool.chat(self.session, body, key=key, timeout=self.a.request_timeout)
        except RuntimeError as e:
            raise J.JudgeInfraError(str(e)) from e

    async def parse_chat(self, body: dict, key: str | None) -> dict:
        try:
            return await self.pool.chat(self.session, body, key=key, timeout=self.a.request_timeout)
        except RuntimeError as e:
            raise J.JudgeInfraError(str(e)) from e

    async def safe_grade_one(self, root: Path, camp: str, item: dict, out_dir: Path):
        """A bug in one attempt's bookkeeping fails that attempt (not scored, re-run on the next start), not the
        whole grader and every attempt in flight (12-04: a None score in the progress line killed a DS sample run)."""
        try:
            await self.grade_one(root, camp, item, out_dir)
        except Exception:   # noqa: BLE001
            self.errors += 1
            print(f"{item['task']}__a{item['attempt']}: GRADER ERROR, not scored:\n{traceback.format_exc()}", flush=True)

    async def grade_one(self, root: Path, camp: str, item: dict, out_dir: Path):
        name = f"{item['task']}__a{item['attempt']}"
        res_path = out_dir / f'{name}.json'
        if res_path.exists():
            return
        pid = paper_id_of(item['task'])
        async with self.attempt_gate(f"{pid}:{item['uid']}"):
            if res_path.exists():   # graded by another grader while this one waited for a slot
                return
            t0 = time.time()
            base = {'campaign': camp, 'task': item['task'], 'paper_id': pid, 'attempt': item['attempt'],
                    'uid': item['uid'], 'retry': item['retry'], 'pass': self.a.pass_index, 'judge': self.a.judge,
                    'judge_arm': self.cfg['arm'], 'parse_arm': PARSE_ARM,
                    'judge_pool': str(getattr(self.jpool, 'path', self.cfg.get('pool'))), 'parse_pool': str(self.pool.path)}
            sset = self.sample['sets'][name] if self.sample else None
            if sset:
                base['leaf_sample'] = {'path': str(self.a.leaf_sample), 'seed': self.sample['seed'],
                                       'n_per_attempt': self.sample['n_per_attempt'], 'n_sampled': len(sset['leaves'])}
            data = read_snapshot(root, 'eval', item['uid'])
            if not data:
                res = {**base, 'score': 0.0, 'submission_exists': False, 'num_leaf_nodes': None,
                       'num_invalid_leaf_nodes': 0, 'judge_output_valid': True, 'graded_tree': None}
                atomic_write(res_path, json.dumps(res, indent=1).encode())
                print(f'{name}: no submission snapshot -> 0', flush=True)
                return
            partial = out_dir / '.partial' / f'{name}.jsonl'
            done = read_partial(partial, item['uid'])
            work = Path(tempfile.mkdtemp(prefix='pbgrade-', dir=self.scratch))
            try:
                files = unpack(data, work / 'sub')
                jd = J.CodeDevJudge(paper_dir=Path(self.a.raw) / 'data' / 'papers' / pid, submission=work / 'sub',
                                    chat=self.chat, tok=self.tok, n_ctx=self.n_ctx, body=self.body,
                                    parse_body=self.parse_body, key=f"{pid}:{item['uid']}",
                                    leaf_semaphore=self.leaf_gate(f"{pid}:{item['uid']}"),
                                    parse_chat=self.parse_chat,
                                    only_leaves=frozenset(sset['leaves']) if sset else None,
                                    done=done, on_leaf=lambda r: append_partial(partial, item['uid'], r))
                out = await jd.judge()
            except J.JudgeInfraError as e:
                self.failed += 1
                print(f'{name}: JUDGE INFRA FAILURE, not scored: {e}', flush=True)
                return
            finally:
                shutil.rmtree(work, ignore_errors=True)
            recs = sorted(jd.records, key=lambda r: r['leaf'])
            if sset:
                for r in recs:
                    r['incl_prob'] = sset['leaves'][r['leaf']]
            tok, jtok, ptok = ({'prompt': 0, 'completion': 0, 'cached': 0, 'calls': 0, 'length_stops': 0}
                               for _ in range(3))
            for r in recs:
                for kind, u in [('j', r.get('rank_usage')), ('j', r.get('grade_usage')),
                                *(('p', x) for x in (r.get('parse_usage') or []))]:
                    if u:
                        for t in (tok, jtok if kind == 'j' else ptok):
                            t['calls'] += 1
                            t['prompt'] += u.get('prompt') or 0
                            t['completion'] += u.get('completion') or 0
                            t['cached'] += u.get('cached') or 0
                            t['length_stops'] += u.get('finish') == 'length'
            trunc = sum(1 for r in recs if r.get('files_truncated'))
            # judge()'s leaf_sample flag (True) must not replace the sample's description in base
            res = {**base, **{k: v for k, v in out.items() if not (k == 'leaf_sample' and 'leaf_sample' in base)},
                   'submission_exists': True, 'submission_files': files, 'tokens': tok,
                   'judge_tokens': jtok, 'parse_tokens': ptok, 'leaves_files_truncated': trunc,
                   'wall_sec': time.time() - t0, 'graded_at': time.time()}
            atomic_write(out_dir / f'{name}.leaves.jsonl.gz',
                         gzip.compress(''.join(json.dumps(r) + '\n' for r in recs).encode()))
            atomic_write(res_path, json.dumps(res, indent=1).encode())
            partial.unlink(missing_ok=True)
            print(progress_line(name, out, tok, time.time() - t0) + (f' (resumed {len(done)} leaves)' if done else ''),
                  flush=True)

    async def meter_loop(self, period=60):
        d = Path(self.a.out) / '_meter'
        d.mkdir(parents=True, exist_ok=True)
        path = d / f'{self.cfg["meter"]}.{socket.gethostname().split(".")[0]}.{os.getpid()}.jsonl'
        while True:
            try:
                rows = await asyncio.to_thread(meter.sample, self.cfg.get('pool') or self.pool.path)
                with open(path, 'a') as f:
                    f.write(''.join(json.dumps(r) + '\n' for r in rows))
            except Exception as e:   # noqa: BLE001 - metering never stops grading
                print(f'meter: {type(e).__name__}: {e}', flush=True)
            await asyncio.sleep(period)

    async def run(self):
        import aiohttp
        conn = aiohttp.TCPConnector(limit=0)
        metering = asyncio.create_task(self.meter_loop())
        async with aiohttp.ClientSession(connector=conn) as self.session:
            started, jobs, was_done = set(), [], False
            while True:
                all_done = True
                for c in self.a.campaign:
                    root = Path(c)
                    camp = json.loads((root / 'ops' / 'campaign.json').read_text())['id']
                    all_done &= campaign_finished(root)
                    out_dir = Path(self.a.out) / camp / (f'{self.cfg["tag"]}{"sample-" if self.sample else ""}'
                                                         f'pass{self.a.pass_index}')
                    out_dir.mkdir(parents=True, exist_ok=True)
                    try:
                        items = campaign_attempts(root, 'eval', self.a.all_generations)
                    except (OSError, ValueError):   # manifest not written yet
                        all_done = False
                        continue
                    shared = [i for i in items if i.get('shared_from')]
                    items = [i for i in items if not i.get('shared_from')]
                    if self.a.tasks:
                        keep = set(self.a.tasks.split(','))
                        items = [i for i in items if i['task'] in keep]
                    if self.a.attempts:
                        keep_a = {int(x) for x in self.a.attempts.split(',')}
                        items = [i for i in items if i['attempt'] in keep_a]
                    if self.sample:
                        items = [i for i in items if f"{i['task']}__a{i['attempt']}" in self.sample['sets']]
                    new = [i for i in items if (camp, i['task'], i['attempt'], i['uid']) not in started]
                    if new or not self.a.follow:
                        print(f'{camp}: {len(new)} new attempts to grade -> {out_dir}'
                              + (f' ({len(shared)} shared from {shared[0]["shared_from"]}: graded there)'
                                 if shared else ''), flush=True)
                    for i in new:
                        started.add((camp, i['task'], i['attempt'], i['uid']))
                        jobs.append(asyncio.create_task(self.safe_grade_one(root, camp, i, out_dir)))
                if not self.a.follow or (all_done and was_done):   # one more scan after the last completion
                    break
                was_done = all_done
                await asyncio.sleep(self.a.follow)
            await asyncio.gather(*jobs)
        metering.cancel()
        rows = meter.sample(self.cfg.get('pool') or self.pool.path)    # a final sample closes the last interval
        with open(Path(self.a.out) / '_meter' /
                  f'{self.cfg["meter"]}.{socket.gethostname().split(".")[0]}.{os.getpid()}.jsonl', 'a') as f:
            f.write(''.join(json.dumps(r) + '\n' for r in rows))
        print(f'done; {self.failed} attempts failed on judge infrastructure, {self.errors} on grader errors; '
              f'pool stats {dict(self.pool.stats)}'
              + (f'; judge pool stats {dict(self.jpool.stats)}' if self.jpool is not self.pool else ''), flush=True)
        return 3 if (self.failed or self.errors) else 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--campaign', action='append', required=True, help='synth campaign root (repeatable)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--pass', dest='pass_index', type=int, default=0, help='grading pass (test-retest: 0, 1)')
    ap.add_argument('--raw', default=str(RAW))
    ap.add_argument('--pool', help='judge pool file (default tbshared.judge_pool.POOL)')
    ap.add_argument('--judge', choices=sorted(JUDGES), default='qwen',
                    help='qwen = headline (Qwen3.8 pool); ds = second judge (DeepSeek on the ds pool, backfill tier)')
    ap.add_argument('--tokenizer', help="default: the judge's")
    ap.add_argument('--judge-context', type=int, help="judge max_model_len; default: the judge's")
    ap.add_argument('--leaf-concurrency', type=int, default=192)
    ap.add_argument('--attempt-concurrency', type=int, default=8)
    ap.add_argument('--request-timeout', type=float, default=3600)
    ap.add_argument('--all-generations', action='store_true')
    ap.add_argument('--tasks', help='comma-separated task names')
    ap.add_argument('--attempts-per-member', type=int, default=0,
                    help='attempts in flight per judge member, taken before the global --attempt-concurrency (0: off)')
    ap.add_argument('--leaf-concurrency-per-member', type=int, default=64,
                    help='leaves in flight per judge member (0: the global --leaf-concurrency only)')
    ap.add_argument('--attempts', help='comma-separated attempt indices (e.g. 0 for a test-retest subset)')
    ap.add_argument('--leaf-sample', help='frozen leaf sample (sample.py): grade only its leaves, out <tag>sample-pass<P>')
    ap.add_argument('--scratch')
    ap.add_argument('--follow', type=float, default=0,
                    help='re-scan every N seconds and grade attempts as they finish, until every campaign is done')
    a = ap.parse_args(argv)
    try:
        return asyncio.run(Grader(a).run())
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())
