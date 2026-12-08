"""ev2 eval generation for IMO-AnswerBench / IMO-ProofBench (shared by ev2-imoab and ev2-imopb): the synth protocol by
construction. Every attempt is m5/ds/gen_flat.generate(), unchanged (the function that made the imobench-synth traces;
m5/ds is byte-identical to their frozen checkout d4cf1bcf), with the suites set as m5/imobench/gen_traces.py sets
them (no train cap of their own: the near-window warning binds at 131,072 - prompt - 32,000 - 512 Super tokens; CUT
+ harness notice; 32,000 finishing allowance; up to 4 finishing attempts from the same cut).

Only the client differs from gen_traces.py: an object with gen_flat.Client's interface (prompt_tokens, chat) that
  - speaks to the frozen DeepSeek V4.1 Flash and Lightning request profiles, or the shared Nemotron Super and
    Qwen4 profiles with their own reasoning history formats;
  - pins each attempt to one (server url, DP rank) for all its requests (X-data-parallel-rank on a DP>1 server), so
    the finishing turns hit the phase-1 prefix in cache; a pin to a server that left is moved to a live one;
  - admits a new request only while the server has room by its own /metrics (eval_gate.py: running+waiting, waiting,
    tok/s per running request), so several clients share a server without overfilling it; continuations of a running
    attempt go before new attempts;
  - re-reads the members every 60 s (ds-pool.json for DeepSeek, serving names otherwise): a member that leaves
    gets nothing new, its in-flight requests run on (rotation.json shows what is still there); a request cut by infra
    is re-sent by gen_flat's own retry (6 tries, re-pinned), and an attempt that still fails writes nothing and is
    regenerated on resume, never scored.

Input: JSONL rows {"id", "problem", "suite": "imo_answer"|"imo_proof", ["k"], ...}. Attempt ids <id>#k<j>, j = 1..k
(a row's own "k" overrides --k: AnswerBench 4 and ProofBench 8 run in one process).
Output: OUT/attempts.jsonl (gen_flat's record + model fields + 'meta' + 'targets'), resumable; OUT/metrics.jsonl
(server snapshots for occupancy and GPU-h shares); OUT/rotation.json; OUT/control.json (optional, re-read every poll:
{"max_inflight": N, "paused": bool, "stop_new": bool, "gate": {...}} to tune a live run). "paused" holds every request,
finishing turns included; "stop_new" only keeps attempts that have sent nothing yet from starting (every suite), so
in-flight ones finish and the job ends with exit 0. Dispatch is attempt-major, but first requests are not admitted in
order (tokenize, gate waits), so a #k3 can start before a #k2 that is still waiting: to complete k=K after a stop, clear
the flag and resume with --k K (runs exactly the missing #k<=K). Pre-commit k at launch (--k) where possible.

  python -m m5.imobench.eval_gen --tasks ROWS --out DIR --model deepseek|lightning|super|qwen4|mochi|marin
         [--registry NAMES] [--k 4] [--max-inflight 600] [--limit N]
"""
import argparse
import asyncio
import collections
import copy
import hashlib
import json
import os
import queue
import random
import threading
import time
from pathlib import Path

import httpx

from m5.ds import common
from m5.ds import gen_flat
from m5.imobench import eval_gate as G

for _s in ('imo_answer', 'imo_proof'):
    common.TRAIN_CAP[_s] = 10 ** 9      # near-window bound only (= gen_traces.py)
    common.ALLOW[_s] = 32000

DS_POOL = os.environ.get('IMO_DS_POOL') or '/data/aai/tbench/tasksynth/ds-pool.json'   # env: tests only
SERVING = Path(os.environ.get('TASKSYNTH_SERVING_ROOT') or '/data/aai/tbench/tasksynth/serving')
PROFILES = {
    'deepseek': {
        'pool': DS_POOL,
        'body': {'reasoning_effort': 'max', 'temperature': 1.0, 'top_p': 0.95,
                 'chat_template_kwargs': {'thinking': True, 'reasoning_effort': 'max', 'drop_thinking': False}},
        'effort': 'max',
        'gate': dict(G.DS_RULES),
    },
    'lightning': {
        'pool': None,
        'body': {'temperature': 1.0, 'top_p': 0.95,
                 'chat_template_kwargs': {'enable_thinking': True, 'truncate_history_thinking': False}},
        'effort': None,
        'gate': dict(G.OWN_RULES),
    },
    'super': {
        'pool': None,
        'shared': True,
        'inline_reasoning': True,
        'body': {'temperature': 1.0, 'top_p': 0.95, 'chat_template_kwargs': {
            'enable_thinking': True, 'medium_effort': False, 'truncate_history_thinking': False}},
        'effort': None,
        'gate': dict(G.OWN_RULES),
    },
    'qwen4': {
        'pool': None,
        'shared': True,
        # Match the serving worker's pinned Qwen4 BF16 request overrides.
        'body': {'temperature': 1.0, 'top_p': 0.95, 'top_k': 20, 'min_p': 0.0, 'presence_penalty': 0.0,
                 'repetition_penalty': 1.0, 'reasoning_effort': 'high',
                 'chat_template_kwargs': {'preserve_thinking': True, 'reasoning_effort': 'high'}},
        'effort': 'high',
        'gate': dict(G.OWN_RULES),
    },
    # Both Mochi LoRA SFT rows (mochi-6b, mochi-2b): one profile, so the rows differ only in --registry/--served-name/
    # --numerics-sha256 and stay paired. Student sampling (mv3-6b-lk). The snowball template opens <think> in the
    # generation prompt and, with preserve_thinking, renders history reasoning_content (a server-side reasoning parser
    # returns it separately). Serve at >= 163,840: Mochi needs up to 1.058x Super's tokens on IMO text.
    'mochi': {
        'pool': None,
        'shared': True,
        'body': {'temperature': 1.0, 'top_p': 0.95,
                 'chat_template_kwargs': {'enable_thinking': True, 'preserve_thinking': True}},
        'effort': None,
        'gate': dict(G.OWN_RULES),
    },
    # Marin's released Mochi SFT (marin-sft; teacher marin-mochi-sft-eval, served_name marin-mochi): Marin's own
    # template, thinking on ("Reasoning: /think" header; the model opens <|start_think|> itself), datakit parsers. The
    # template renders every assistant turn's reasoning_content as <|start_think|>...<|end_think|>, with no history
    # truncation switch. Same sampling as the Mochi rows. Same BPE as Mochi (vocab, merges, pre-tokenizer): serve at
    # >= 163,840.
    'marin': {
        'pool': None,
        'shared': True,
        'body': {'temperature': 1.0, 'top_p': 0.95, 'chat_template_kwargs': {'enable_thinking': True}},
        'effort': None,
        'gate': dict(G.OWN_RULES),
    },
}
STALE = 120
REFRESH = 60
RETRY_BASE = 30   # seconds; gen_flat's backoff: min(600, RETRY_BASE x 2^k) x U(0.5, 1.5)


def dp_size(name):
    """DP ranks behind the single URL of a dp-internal vLLM server (decontam/judge.py's rule): 1 otherwise."""
    try:
        argv = json.loads((SERVING / name / 'launch.json').read_text())['argv']
        if any(a in argv for a in ('--data-parallel-external-lb', '--data-parallel-hybrid-lb', '--data-parallel-rank')):
            return 1
        return max(1, int(argv[argv.index('--data-parallel-size') + 1]))
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        return 1


class Members:
    """The live servers [(name, url, dp)] from ds-pool.json or --registry, with fresh endpoint records."""

    def __init__(self, pool, names, served=None, numerics_sha256=None):
        self.pool, self.names, self.t, self.live, self.served, self.meta = pool, names, 0.0, [], served, {}
        self.numerics_sha256 = numerics_sha256
        self.caps = {}                                 # member -> max of our requests on it (member file `max=N`)

    def get(self):
        if time.time() - self.t < REFRESH and self.live:
            return self.live
        names = self.names
        if len(names) == 1 and names[0].startswith('file:'):   # a member file: one serving name per line, re-read
            try:                                               # (engines join or leave a running job by editing it;
                rows = [x.split('#')[0].split() for x in Path(names[0][5:]).read_text().splitlines()]
                rows = [x for x in rows if x]                  # `NAME max=64` caps our requests on a borrowed one)
                names = [x[0] for x in rows]
                self.caps = {x[0]: int(o[4:]) for x in rows for o in x[1:] if o.startswith('max=')}
            except (OSError, ValueError):
                names = [n for n, _, _ in self.live]
        if self.pool:
            try:
                names = json.loads(Path(self.pool).read_text())['names']
            except (OSError, ValueError, KeyError):
                names = [n for n, _, _ in self.live] or names   # unreadable: keep the last live set
        live = []
        for n in names:
            p = SERVING / n / 'endpoints.json'
            try:
                e = json.loads(p.read_text())
            except (OSError, ValueError):
                continue
            if time.time() - float(e.get('updated_at') or p.stat().st_mtime) > STALE:
                continue
            if self.served and e['served_name'] != self.served:
                raise SystemExit(f'member {n} serves {e["served_name"]}, not {self.served}')
            if self.numerics_sha256 and e.get('numerics_sha256') != self.numerics_sha256:
                raise SystemExit(f'member {n} no longer matches the verified serving configuration')
            self.served = e['served_name']
            self.meta[n] = {'numerics_sha256': e.get('numerics_sha256'), 'job_id': e.get('job_id'),
                            'weights_quantization': e.get('weights_quantization')}
            urls = e['urls']
            dp = dp_size(n) if len(urls) == 1 else 1
            live += [(n, u.rstrip('/'), dp) for u in urls]
        if live:
            self.live = live
        elif self.live:
            print(time.strftime('%H:%M:%S'), 'no live members; waiting', flush=True)
            self.live = []
        self.t = time.time()
        return self.live


class StopNew(Exception):
    """control.json "stop_new": an attempt that has sent no request yet does not start (nothing written; a resume runs
    it). Attempts already started, including ones re-pinned after a cut, carry on."""


class Client:
    """gen_flat.Client's interface over pinned targets (url, DP rank) behind a server-metrics gate."""

    def __init__(self, profile, members, out, max_inflight):
        self.p, self.members, self.out = profile, members, out
        self.max_inflight = max_inflight
        # unbounded pool: control.json can raise max_inflight past the launch value, and a bounded pool would then
        # queue requests inside httpx. The gate polls on its own client, so a full request pool never stalls /metrics
        # (12-04: 1,561 in flight on a 1,264 pool -> PoolTimeout polls -> stale snapshots -> a new engine got nothing).
        self.http = httpx.AsyncClient(trust_env=False, timeout=httpx.Timeout(6 * 3600, connect=60),
                                      limits=httpx.Limits(max_connections=None, max_keepalive_connections=max_inflight))
        self.gate = G.Gate(httpx.AsyncClient(trust_env=False, timeout=httpx.Timeout(30)), profile['gate'],
                           out / 'metrics.jsonl')
        self.pins = {}                               # attempt key -> (url, rank)
        self.used = collections.defaultdict(list)    # attempt key -> [[name, url, rank, t]] per request
        self.inflight = collections.Counter()        # (url, rank) -> ours in flight
        self.cv = asyncio.Condition()
        self.waiting_cont = collections.Counter()    # url -> continuations waiting for room
        self.tok = None
        self.tok_sem = asyncio.Semaphore(64)
        self.control = {}
        self.load_control()   # now, not at the first poll: a job resumed under "stop_new" must start nothing

    def load_control(self):
        try:
            self.control = json.loads((self.out / 'control.json').read_text())
            self.gate.override(self.control.get('gate') or {})
        except (OSError, ValueError):
            self.control = {}

    # ------------------------------------------------------------------ targets
    def targets(self):
        return [(n, u, r if dp > 1 else None) for n, u, dp in self.members.get() for r in range(dp)]

    def name_of(self, url):
        return next((n for n, u, _ in self.members.get() if u == url), None)

    def within_member_cap(self, name, url):
        limit = self.members.caps.get(name)
        if limit is None:
            return True
        if self.p.get('shared'):
            return sum(self.gate.ours[u] for n, u, _ in self.members.get() if n == name) < limit
        return self.gate.ours[url] < limit

    def pick(self, key, cont):
        """The target for `key`: its pin while that server is live; else the least loaded live target with room."""
        live = self.targets()
        if not live:
            return None
        live_set = {(u, r) for _, u, r in live}
        pin = self.pins.get(key)
        shared = self.p.get('shared')
        if pin in live_set:
            has_allocation = not shared or self.within_member_cap(self.name_of(pin[0]), pin[0])
            return pin if has_allocation and self.gate.room(pin[0], cont=True) and self.total() < self.cap() else None
        ok = [(u, r) for n, u, r in live if self.gate.room(u, cont=cont) and (cont or not self.waiting_cont[u])
              and ((cont and not shared) or self.within_member_cap(n, u))]
        if not ok or self.total() >= self.cap():
            return None
        h = int(hashlib.sha256(key.encode()).hexdigest(), 16)
        best = min(ok, key=lambda t: (self.inflight[t], (h + hash(t)) % 1009))
        self.pins[key] = best
        return best

    def total(self):
        return sum(self.inflight.values())

    def cap(self):
        limit = int(self.control.get('max_inflight', self.max_inflight))
        return min(limit, self.max_inflight) if self.p.get('shared') else limit

    async def acquire(self, key):
        base = key.split('#retry')[0]
        cont = base in self.pins
        counted = None                                # the url whose waiting-continuation count we raised
        async with self.cv:
            while True:
                if self.control.get('stop_new') and not self.used.get(base):
                    self.cv.notify(1)   # pass on the wake-up this waiter may have taken (a slot handed over)
                    raise StopNew(base)
                if not self.control.get('paused'):
                    t = self.pick(base, cont)
                    if t is not None:
                        break
                if cont and counted is None and self.pins.get(base):
                    counted = self.pins[base][0]
                    self.waiting_cont[counted] += 1
                try:
                    await asyncio.wait_for(self.cv.wait(), 5)
                except asyncio.TimeoutError:
                    pass
            if counted is not None:
                self.waiting_cont[counted] -= 1
            self.inflight[t] += 1
            self.gate.admitted(t[0])
            if self.total() < self.cap():
                self.cv.notify(1)
        return t

    async def release(self, t):
        self.inflight[t] -= 1
        self.gate.finished(t[0])
        async with self.cv:
            self.cv.notify(2)

    async def ticker(self):
        """Wakes waiters after every metrics poll (room changes with other clients' load) and re-reads control.json."""
        while True:
            await asyncio.sleep(G.POLL)
            await asyncio.to_thread(self.load_control)
            async with self.cv:
                self.cv.notify_all()
            live = {u for _, u, _ in self.targets()}
            gone = collections.Counter()
            for (u, r), n in self.inflight.items():
                if n and u not in live:
                    gone[u] += n
            await asyncio.to_thread(self._rotation, {'t': time.time(), 'live': sorted(live),
                                                     'inflight_on_departed': gone, 'inflight_total': self.total()})

    def _rotation(self, d):
        try:
            tmp = self.out / 'rotation.json.tmp'
            tmp.write_text(json.dumps(d))
            os.replace(tmp, self.out / 'rotation.json')
        except OSError:
            pass

    # ------------------------------------------------------------------ gen_flat interface
    def request_messages(self, msgs):
        wire = copy.deepcopy(msgs)
        for m in wire:
            if m.get('role') != 'assistant' or not m.get('reasoning_content'):
                continue
            if self.p.get('inline_reasoning'):
                # The Super template renders native reasoning exactly this way. Inline also survives /tokenize.
                reasoning = m.pop('reasoning_content')
                m['content'] = '<think>\n' + reasoning + '</think>' + (m.get('content') or '')
            else:
                # vLLM reads reasoning from request history. Retain the native field for Qwen4's encoder.
                m['reasoning'] = m['reasoning_content']
        return wire

    async def chat(self, key, msgs, max_tokens):
        body = {'model': self.members.served, 'messages': self.request_messages(msgs),
                'max_tokens': max(1, int(max_tokens)), 'stream': False, **copy.deepcopy(self.p['body'])}
        base = key.split('#retry')[0]
        err = None
        for k in range(6):
            t = await self.acquire(key if not k else key + f'#retry{k}')
            url, rank = t
            headers = {} if rank is None else {'X-data-parallel-rank': str(rank)}
            body['model'] = self.members.served
            self.used[base].append([self.name_of(url), url, rank, round(time.time(), 1)])
            try:
                r = await self.http.post(url + '/chat/completions', json=body, headers=headers)
                if r.status_code == 200:
                    return r.json()
                err = f'HTTP {r.status_code}: {r.text[:300]}'
                if r.status_code == 400:
                    raise ValueError(err)
                if r.status_code in (429, 503) and self.pins.get(base) == t:   # an engine gate at capacity: the
                    del self.pins[base]                                       # next try may go to another member
            except (httpx.TransportError, httpx.TimeoutException) as e:
                err = f'{type(e).__name__}: {e}'
                if self.pins.get(base) == t:   # a server that cut us: re-pin on the next try (dead ones leave the live set)
                    del self.pins[base]
            finally:
                await self.release(t)
            await asyncio.sleep(min(600, RETRY_BASE * 2 ** k) * (0.5 + random.random()))
        raise RuntimeError(err)

    async def prompt_tokens(self, key, msgs):
        async with self.tok_sem:
            try:
                live = self.targets()
                if not live:
                    raise ValueError('no live tokenizer endpoint')
                _, url, _ = live[int(hashlib.sha256(key.encode()).hexdigest(), 16) % len(live)]
                wire = self.request_messages(msgs) if self.p.get('shared') else msgs
                r = await self.http.post(url.removesuffix('/v1') + '/tokenize',
                                         json={'model': self.members.served, 'messages': wire,
                                               'add_generation_prompt': True,
                                               'chat_template_kwargs': self.p['body']['chat_template_kwargs']},
                                         timeout=600)
                r.raise_for_status()
                count = int(r.json()['count'])
                if self.p.get('shared') and count <= 0:
                    raise ValueError('invalid native prompt token count')
                return count
            except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as err:
                if self.p.get('shared'):
                    raise RuntimeError(f'native prompt tokenization failed: {err}') from err
                # = gen_flat's fallback: the message text in DeepSeek tokens + 256 template slack
                if self.tok is None:
                    from tokenizers import Tokenizer
                    self.tok = Tokenizer.from_file(gen_flat.DS_TOKENIZER)
                return sum(len(self.tok.encode(m.get('content') or '', add_special_tokens=False).ids)
                           for m in msgs) + 256


def load_done(path):
    done = set()
    if path.exists():
        for line in path.open():
            r = common.parse_line(line)
            if r:
                done.add(r['id'])
    return done


async def run(a):
    prof = PROFILES[a.model]
    shared = prof.get('shared')
    expected_model = a.served_name if shared else None
    expected_numerics = getattr(a, 'numerics_sha256', None)
    members = Members(prof['pool'], [x for x in (a.registry or '').split(',') if x], expected_model, expected_numerics)
    if not members.get():
        if shared:
            raise SystemExit('no live members in the allocated serving registry')
        print('no live members yet; waiting', flush=True)
    gen_flat.KW['reasoning_effort'] = prof['effort']   # recorded in each record as 'effort' (gen_flat)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'attempts.jsonl'
    if path.exists() and path.stat().st_size:          # a job killed mid-write: never append onto a torn line
        with path.open('rb') as f:
            f.seek(-1, 2)
            torn = f.read(1) != b'\n'
        if torn:
            with path.open('a') as f:
                f.write('\n')
    done = load_done(path)
    rows = [json.loads(l) for l in open(a.tasks)]
    if a.limit:
        rows = rows[:a.limit]
    items = []
    kmax = max([a.k] + [int(r.get('k') or 0) for r in rows])
    for j in range(1, kmax + 1):           # attempt-major order: every item's k=1 before any k=2 (an early stop is unbiased)
        for r in rows:
            if j > int(r.get('k') or a.k):  # a row's own 'k' (e.g. ProofBench 8) overrides --k
                continue
            aid = f"{r['id']}#k{j}"
            if aid not in done:
                items.append({'id': aid, 'rid': r['id'], 'group': r['id'], 'trace': j, 'suite': r['suite'],
                              'messages': [{'role': 'user', 'content': r['problem']}],
                              'meta': {k2: v for k2, v in r.items() if k2 != 'problem'}})
    cfg = {'model': a.model, 'profile': prof['body'], 'effort': prof['effort'], 'tasks': os.path.abspath(a.tasks),
           'k': a.k, 'registry': a.registry, 'pool': prof['pool'], 'gate': prof['gate'], 'started': time.time(),
           'git': os.environ.get('IMO_EVAL_GIT', ''), 'code': os.path.dirname(os.path.abspath(__file__)),
           'protocol': {'window': common.WINDOW, 'allow': 32000, 'margin': gen_flat.MARGIN,
                        'overshoot': gen_flat.OVERSHOOT, 'attempts': common.ATTEMPTS, 'max_turns': gen_flat.MAX_TURNS,
                        'counting': 'super'}}
    if shared:
        cfg.update(served_name=expected_model, max_inflight=a.max_inflight, numerics_sha256=expected_numerics)
    with (out / 'config.jsonl').open('a') as f:
        f.write(json.dumps(cfg) + '\n')
    print(f'{len(rows)} items x k={a.k}: {len(items)} attempts to do ({len(done)} done)', flush=True)

    q = queue.Queue()

    def writer():
        with path.open('a') as fh:
            while True:
                batch = [q.get()]
                while True:
                    try:
                        batch.append(q.get_nowait())
                    except queue.Empty:
                        break
                stop = None in batch
                fh.write(''.join(x for x in batch if x is not None))
                fh.flush()
                if stop:
                    return
    wt = threading.Thread(target=writer, daemon=True)
    wt.start()
    c = Client(prof, members, out, a.max_inflight)
    stats = collections.Counter()
    t0 = time.time()
    # Shared allocations cover whole sessions, including prompt tokenization and finishing turns.
    sem = asyncio.Semaphore(a.max_inflight if shared else a.max_inflight * 2)

    async def one(it):
        async with sem:
            ts = time.time()
            if c.control.get('stop_new') and not c.used.get(it['id']):
                stats['not_started'] += 1
                return
            try:
                rec = await gen_flat.generate(c, it, it['suite'])
            except StopNew:
                stats['not_started'] += 1
                return
            except Exception as e:  # noqa: BLE001 - nothing written: regenerated on resume
                stats['error'] += 1
                print('error', it['id'], type(e).__name__, str(e)[:300], flush=True)
                return
            names = {x[0] for x in c.used.get(it['id'], [])}
            rec.update(model=a.model, served_name=members.served, k=it['trace'], meta=it['meta'],
                       targets=c.used.pop(it['id'], []), started=round(ts, 1), finished=round(time.time(), 1),
                       numerics={n: members.meta.get(n) for n in names if n})
            c.pins.pop(it['id'], None)
            q.put(json.dumps(rec, ensure_ascii=False) + '\n')
            stats['written'] += 1
            stats['cut'] += rec['cut']
            stats['gen_tokens'] += sum((u.get('completion_tokens') or 0) for u in rec['usage'])

    async def progress():
        while True:
            await asyncio.sleep(120)
            print(time.strftime('%H:%M:%S'), f'{time.time() - t0:.0f}s', 'inflight', c.total(), json.dumps(stats),
                  json.dumps(c.gate.brief()), flush=True)
    tasks = [asyncio.create_task(c.gate.poll_loop(members)), asyncio.create_task(c.ticker()),
             asyncio.create_task(progress())]
    await asyncio.gather(*(one(it) for it in items))
    for t in tasks:
        t.cancel()
    q.put(None)
    wt.join()
    await c.http.aclose()
    print('DONE', json.dumps(stats), flush=True)
    if shared and stats['error']:
        raise SystemExit(f"{stats['error']} attempts incomplete; resume after resolving the backend errors")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tasks', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--model', required=True, choices=sorted(PROFILES))
    ap.add_argument('--registry', default='', help='serving names or file:PATH (one per line, re-read every 60 s); '
                                                    'DeepSeek reads ds-pool.json')
    ap.add_argument('--served-name', help='verified model ID advertised by the shared Super or Qwen4 endpoint')
    ap.add_argument('--numerics-sha256', help='require this verified serving configuration on registry refreshes')
    ap.add_argument('--k', type=int, default=4)
    ap.add_argument('--max-inflight', type=int, help='allocated cap on our requests in flight across all servers')
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    prof = PROFILES[a.model]
    if not prof['pool'] and not a.registry:
        ap.error(f'--registry is required for {a.model}')
    if prof.get('shared') and (not a.served_name or a.max_inflight is None):
        ap.error('shared serving requires --served-name and an explicit --max-inflight allocation')
    if a.max_inflight is None:
        a.max_inflight = 600
    if a.max_inflight < 1:
        ap.error('--max-inflight must be positive')
    asyncio.run(run(a))


if __name__ == '__main__':
    main()
