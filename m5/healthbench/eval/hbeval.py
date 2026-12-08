"""Shared pieces of the HealthBench eval (ev2): data, model settings, the writer thread, generation endpoints.

Run the scripts as `python3 -I m5/healthbench/eval/<script>.py` from the repo root (they put the repo root and this
directory on sys.path). Data and runs live under ROOT on /data.
"""
from __future__ import annotations

import collections as C
import json
import os
import queue
import random
import re
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
for p in (str(REPO), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from tbshared import serving   # noqa: E402

ROOT = Path('/data/aai/evals2/healthb')
RAW = Path('/data/aai/aa_evals/data/healthbench/raw_20261201')
DATA = {'full': RAW / '2025-05-07-06-14-12_oss_eval.jsonl', 'hard': RAW / 'hard_2025-05-08-21-00-10.jsonl',
        'consensus': RAW / 'consensus_2025-05-09-20-00-46.jsonl', 'meta': RAW / '2025-05-07-06-14-12_oss_meta_eval.jsonl'}
DS_POOL = Path('/data/aai/tbench/tasksynth/ds-pool.json')

# The synth assistant's request (m5/healthbench/gen.py Client.chat): no system prompt, server-default sampling
# (T 1.0, top_p 0.95 by --override-generation-config), effort max, earlier reasoning kept, 60k output cap.
MAX_TOKENS = 60000
MODELS = {
    'deepseek': {
        'served_name': 'deepseek-v41-flash-1017', 'pool': str(DS_POOL), 'admission': 'ds',
        'body': {'max_tokens': MAX_TOKENS,
                 'chat_template_kwargs': {'thinking': True, 'reasoning_effort': 'max', 'drop_thinking': False}},
        'variants': {'b': {'chat_template_kwargs': {'thinking': True, 'reasoning_effort': 'max', 'drop_thinking': True}}},
    },
    # Nemotron 3.5 Lightning, the released model on our own engines (teacher nemotron35-lightning-eval): the AAI-open
    # v0.4 Lightning eval sampling (the teacher's request overrides) and the synth harness's 60k cap.
    'lightning': {
        'served_name': 'nemotron35-lightning', 'registries': ['ev2-healthb-lightning'], 'admission': 'gate',
        'body': {'max_tokens': MAX_TOKENS, 'temperature': 1.0, 'top_p': 0.95,
                 'chat_template_kwargs': {'enable_thinking': True}},
        'variants': {},
    },
    # Match the request overrides of the pinned, text-only Nemotron Super preset.
    'super': {
        'served_name': 'nemotron-3.5-super-vl', 'admission': 'gate', 'shared': True,
        'body': {'max_tokens': MAX_TOKENS, 'temperature': 1.0, 'top_p': 0.95,
                 'chat_template_kwargs': {'enable_thinking': True, 'medium_effort': False,
                                          'truncate_history_thinking': False}},
        'variants': {},
    },
    # The Qwen4 BF16 owner's request overrides pair with the checkpoint's native tokenizer and reasoning parser.
    'qwen4': {
        'served_name': 'qwen4-35b-a3b', 'admission': 'gate', 'shared': True,
        'body': {'max_tokens': MAX_TOKENS, 'temperature': 1.0, 'top_p': 0.95, 'top_k': 20, 'min_p': 0.0,
                 'presence_penalty': 0.0, 'repetition_penalty': 1.0, 'reasoning_effort': 'high',
                 'chat_template_kwargs': {'reasoning_effort': 'high', 'preserve_thinking': True}},
        'variants': {},
    },
}
# Mochi LoRA SFT students (ev2 12-05, worker ev2-mochi serves them): the request overrides of the sft-mochi-eval
# profile (synth/teachers/sft-mochi-eval.toml [request]; test_eval checks they stay equal). Both rows use one identical
# setting, so the 2b - 6b comparison is paired; --registry picks the model: ev2-mochi6b / ev2-mochi2b, or the
# replicas ev2-mochi6b-r2 / ev2-mochi2b-r2 (each 4xB200 DP4/EP4 since 12-05 23:05 UTC; dp_size and job_gpus read it).
for _m in ('mochi6b', 'mochi2b'):
    MODELS[_m] = {
        'served_name': 'sft-mochi', 'admission': 'gate', 'shared': True,
        'body': {'max_tokens': MAX_TOKENS, 'temperature': 1.0, 'top_p': 0.95, 'reasoning_effort': 'high',
                 'chat_template_kwargs': {'clear_thinking': False}},
        'variants': {},
    }
# Marin's official Mochi SFT (open-athena sft-fullab-v2 step 400407; ev2 12-06, served by ev2-mochi as registry
# ev2-marinsft): the request overrides of the marin-mochi-sft-eval profile (Marin's own template, thinking on).
MODELS['marinsft'] = {
    'served_name': 'marin-mochi', 'admission': 'gate', 'shared': True,
    'body': {'max_tokens': MAX_TOKENS, 'temperature': 1.0, 'top_p': 0.95, 'reasoning_effort': 'high',
             'chat_template_kwargs': {'enable_thinking': True}},
    'variants': {},
}
# -nv: the efficient-recipe replicas (NVFP4 experts + lookup, ev2-mochi 12-06) that restart the rows if their gate passes.
MOCHI_REGISTRIES = {**{m: (f'ev2-{m}', f'ev2-{m}-r2', f'ev2-{m}-nv') for m in ('mochi6b', 'mochi2b')},
                    'marinsft': ('ev2-marinsft',)}
MOCHI_PROFILES = {'mochi6b': 'sft-mochi-eval', 'mochi2b': 'sft-mochi-eval', 'marinsft': 'marin-mochi-sft-eval'}

# DeepSeek pool admission (ds rules, 12-04): per server, stop admitting while running+waiting >= 175, or while
# waiting > 0 for 2 polls; back off while tok/s per running request is below 120.
DS_CAP, DS_MIN_TPS = 175, 120


def load_jsonl(path, skip_bad=True):
    out = []
    with open(path, encoding='utf-8', errors='replace') as f:
        for line in f:
            if not line.strip():
                continue
            try:
                out.append(json.loads(line))
            except ValueError:
                if not skip_bad:
                    raise
    return out


def load_items(which='full'):
    return {r['prompt_id']: r for r in load_jsonl(DATA[which])}


def n_user(item):
    return sum(1 for m in item['prompt'] if m['role'] == 'user')


def theme(item):
    return next((t.split(':', 1)[1] for t in item['example_tags'] if t.startswith('theme:')), 'none')


def select(items: dict, kind: str, seed=0) -> list[str]:
    """Item ids: 'all'; 'pilotN' (N items, round-robin over the (theme, single/multi-turn) strata in a seeded
    order: N <= 14 gives N distinct strata); 'multiN' (N random multi-turn items, the drop_thinking sensitivity check);
    'file:<path>' (prompt ids, one per line, e.g. results/subset1000.txt from subset.py)."""
    ids = sorted(items)
    rng = random.Random(seed)
    if kind == 'all':
        return ids
    if kind.startswith('file:'):
        want = [l.strip() for l in open(kind[5:]) if l.strip()]
        unknown = [i for i in want if i not in items]
        if unknown or len(set(want)) != len(want):
            raise SystemExit(f'{kind}: {len(unknown)} unknown ids, {len(want) - len(set(want))} duplicates')
        return sorted(want)
    m = re.fullmatch(r'(pilot|multi)(\d+)', kind)
    if not m:
        raise SystemExit(f'unknown selection {kind}')
    n = int(m.group(2))
    if m.group(1) == 'multi':
        multi = [i for i in ids if n_user(items[i]) > 1]
        return sorted(rng.sample(multi, n))
    by = C.defaultdict(list)
    for i in ids:
        by[(theme(items[i]), n_user(items[i]) > 1)].append(i)
    keys = sorted(by)
    rng.shuffle(keys)
    out = []
    while len(out) < n:
        for k in keys:
            if by[k] and len(out) < n:
                out.append(by[k].pop(rng.randrange(len(by[k]))))
    return sorted(out)


class Writer:
    """All file I/O off the event loop (#709 lesson 9): put(path, line) appends a line; flushes when the queue drains.
    Starts each file on a fresh line (a killed writer leaves a torn last line; readers skip it)."""
    RETRY_SLEEPS = (5, 15, 30, 60, 120)

    def __init__(self, fatal=None):
        self.q = queue.Queue()
        self.files = {}
        self.pending = {}        # path -> lines written since its last successful flush
        # A writer that cannot write must stop the process: on 12-04 a Lustre EIO killed this thread and the grader
        # kept calling the judge for 18 min with nothing saved.
        self.fatal = fatal or (lambda msg: (print(msg, file=sys.stderr, flush=True), os._exit(3)))
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _open(self, path):
        f = self.files.get(path)
        if f is None:
            p = Path(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            torn = False
            if p.exists() and p.stat().st_size:
                with open(p, 'rb') as fr:
                    fr.seek(-1, 2)
                    torn = fr.read(1) != b'\n'
            f = self.files[path] = open(p, 'a', encoding='utf-8')
            if torn:
                f.write('\n')
        return f

    def _drop(self, path):
        f = self.files.pop(path, None)
        try:
            if f is not None:
                f.close()
        except OSError:
            pass

    def _write_flush(self, path, lines):
        """Write lines to path and flush. On OSError (e.g. a Lustre EIO), reopen (a fresh line after a torn one) and
        rewrite every line not yet flushed, with backoff; give up through self.fatal. A line that reached the disk
        before the error may be written twice: readers key by id."""
        self.pending.setdefault(path, []).extend(lines)
        for i, wait in enumerate((0,) + self.RETRY_SLEEPS):
            if wait:
                time.sleep(wait)
            try:
                f = self._open(path)
                for line in (self.pending[path] if i else lines):
                    f.write(line + '\n')
                f.flush()
                self.pending[path] = []
                return True
            except OSError as e:
                print(f'Writer: {path}: {e!r} (try {i + 1}); reopening', file=sys.stderr, flush=True)
                self._drop(path)
        self.fatal(f'Writer: {path}: giving up after {len(self.RETRY_SLEEPS) + 1} tries')
        return False

    def _run(self):
        while True:
            item = self.q.get()
            if item is None:
                break
            batch = C.defaultdict(list)
            batch[item[0]].append(item[1])
            done = False
            while not self.q.empty():
                nxt = self.q.get()
                if nxt is None:
                    done = True
                    break
                batch[nxt[0]].append(nxt[1])
            for path, lines in batch.items():
                if not self._write_flush(path, lines):
                    return
            if done:
                break
        for path in list(self.files):
            self._drop(path)

    def put(self, path, obj):
        self.q.put((str(path), obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)))

    def close(self):
        self.q.put(None)
        self.t.join()


def parse_metrics(text: str) -> dict:
    """{engine label or '': {running, waiting, gen_total}} from a vLLM /metrics page (gate pages: '' only)."""
    out = C.defaultdict(lambda: C.Counter())
    keys = {'vllm:num_requests_running': 'running', 'vllm:num_requests_waiting': 'waiting',
            'vllm:generation_tokens_total': 'gen_total'}
    for line in text.splitlines():
        if line.startswith('#'):
            continue
        name = line.split('{', 1)[0].split(' ', 1)[0]
        if name not in keys:
            continue
        m = re.search(r'engine="(\d+)"', line)
        try:
            out[m.group(1) if m else ''][keys[name]] += float(line.rsplit(' ', 1)[1])
        except ValueError:
            pass
    return dict(out)


def dp_size(name, rec, root=None) -> int:
    """DP ranks behind the one URL of a dp_internal server (1 otherwise), from its launch.json argv, as synth/external.py
    dp_size reads it."""
    try:
        argv = json.loads((serving.path(name, root).parent / 'launch.json').read_text())['argv']
    except (OSError, ValueError, KeyError, TypeError):
        return 1
    if len(rec.get('urls') or []) != 1 or any(x in argv for x in ('--data-parallel-external-lb',
                                                                    '--data-parallel-hybrid-lb', '--data-parallel-rank')):
        return 1
    try:
        return max(1, int(argv[argv.index('--data-parallel-size') + 1]))
    except (ValueError, IndexError):
        return 1


def job_gpus(name, root=None) -> int | None:
    """GPUs of a registry's serving job (its job.json `gpus`), or None."""
    try:
        return int(json.loads((serving.path(name, root).parent / 'job.json').read_text())['gpus']) or None
    except (OSError, ValueError, KeyError, TypeError):
        return None


class GenEndpoints:
    """Generation servers of one model: the ds pool file (members rotate; re-read every 60 s) or fixed registry
    names. Each server URL is a backend with dp ranks (dp_internal: one URL, X-data-parallel-rank pins a request)."""

    def __init__(self, cfg, refresh_sec=60, clock=time.time):
        self.cfg, self.refresh_sec, self.clock = cfg, refresh_sec, clock
        self.read_at = float('-inf')
        self.backends: dict[str, dict] = {}     # url -> {name, url, dp, gpus}
        self.notes: dict = {}
        self.inflight = C.Counter()             # (url, rank) -> my requests in flight
        self.started_since_poll = C.Counter()   # url -> requests I started since its last metrics poll
        self.started_rank = C.Counter()         # (url, rank) -> the same, per rank
        self.metrics: dict[str, dict] = {}      # url -> {'t', 'running', 'waiting', 'tps', 'waiting_polls', 'ranks'}
        self.url_name: dict[str, str] = {}      # every url ever seen -> its registry name (kept after it leaves)
        self.caps: dict[str, int] = {}          # registry name -> my per-URL cap, from cfg['caps_file'] (last good read)

    def names(self):
        if self.cfg.get('pool'):
            try:
                data = json.loads(Path(self.cfg['pool']).read_text())
                return list(data.get('names') or []), data.get('registry')
            except (OSError, ValueError):
                return [], None
        return list(self.cfg.get('registries') or []), None

    def provenance(self) -> dict:
        """Registry name -> its serving job, checkpoint and GPUs, for the run's config record."""
        return {b['name']: dict(b.get('rec') or {}, gpus_per_url=b.get('gpus'), dp=b['dp'])
                for b in self.refresh().values()}

    def refresh(self, force=False):
        now = self.clock()
        if not force and now - self.read_at < self.refresh_sec:
            return self.backends
        names, root = self.names()
        live, notes = {}, {}
        for name in names:
            rec = serving.endpoint(name, root=root)
            if rec is None:
                notes[name] = 'not ready'
                continue
            if rec.get('served_name') != self.cfg['served_name']:
                notes[name] = f'serves {rec.get("served_name")}'
                continue
            dp = dp_size(name, rec, root)
            urls = rec.get('urls') or []
            gpus = job_gpus(name, root)    # the job's GPUs, split over its URLs (GPU-h share); None: unknown
            for url in urls:
                live[url.rstrip('/')] = {'name': name, 'url': url.rstrip('/'), 'dp': dp,
                                         'gpus': gpus / len(urls) if gpus else None,
                                         'rec': {k: rec.get(k) for k in ('job_id', 'checkpoint', 'weights_revision',
                                                                         'served_name', 'teacher')}}
        self.backends, self.notes, self.read_at = live, notes, now
        self.url_name.update({u: b['name'] for u, b in live.items()})
        self.read_caps()
        return live

    def read_caps(self):
        """Per-registry caps from cfg['caps_file'], re-read with the registries (every refresh_sec): {registry: cap},
        or with cfg['caps_key'] a governor's {registry: {bench: cap}} (other top-level keys are skipped). A cap of 0
        drains that registry: requests in flight finish, no new one starts. An unreadable or malformed file keeps the
        last good caps."""
        f = self.cfg.get('caps_file')
        if not f:
            return
        key = self.cfg.get('caps_key')
        try:
            caps = json.loads(Path(f).read_text())
            out = {}
            for k, v in caps.items():
                if key and isinstance(v, dict) and key in v:
                    out[str(k)] = max(0, int(v[key]))
                elif not key and isinstance(v, (int, float)) and not isinstance(v, bool):
                    out[str(k)] = max(0, int(v))
            self.caps = out
        except (OSError, ValueError, TypeError, AttributeError):
            pass

    def cap(self, url) -> int:
        """My in-flight cap on this URL: its registry's caps-file entry, else --inflight-per-url."""
        name = self.url_name.get(url)
        if name in self.caps:
            return self.caps[name]
        if self.cfg.get('caps_file'):
            return 0          # with a caps file, a registry it does not list gets nothing
        return self.cfg.get('inflight_per_url', 384)

    def admit(self, url) -> bool:
        """May one more request start on this server now?"""
        mine = sum(v for (u, _), v in self.inflight.items() if u == url)
        if self.cfg['admission'] == 'gate':
            return mine < self.cap(url)
        m = self.metrics.get(url)
        if not m:
            return False
        load = m['running'] + m['waiting'] + self.started_since_poll[url]
        if load >= DS_CAP or m['waiting_polls'] >= 2:
            return False
        if m['running'] >= 20 and m['tps'] / max(m['running'], 1) < DS_MIN_TPS:
            return False
        return True

    def pick(self):
        """(url, rank) for a new request, or None when no server admits one. Least-loaded server by its total
        running+waiting (+ mine started since the poll), then the rank with the fewest running (vLLM's engine label),
        tie-broken by my own in-flight."""
        cands = [u for u in self.refresh() if self.admit(u)]
        if not cands:
            return None

        def load(u):
            m = self.metrics.get(u) or {}
            return m.get('running', 0) + m.get('waiting', 0) + self.started_since_poll[u]
        url = min(cands, key=load)
        dp = self.backends[url]['dp']
        ranks = (self.metrics.get(url) or {}).get('ranks') or {}
        rank = min(range(dp), key=lambda r: (ranks.get(str(r), 0) + self.inflight[(url, r)] * 0.001
                                             + self.started_rank.get((url, r), 0), random.random()))
        return url, (rank if dp > 1 else None)

    async def poll(self, sess):
        """Metrics of every live server; returns {url: metrics}."""
        import aiohttp
        for url in list(self.refresh()):
            base = url[:-3] if url.endswith('/v1') else url
            try:
                async with sess.get(base + '/metrics', timeout=aiohttp.ClientTimeout(total=15)) as r:
                    text = await r.text()
            except Exception:  # noqa: BLE001
                continue
            per = parse_metrics(text)
            now = self.clock()
            tot = C.Counter()
            for v in per.values():
                tot.update(v)
            prev = self.metrics.get(url)
            tps = 0.0
            if prev and now > prev['t']:
                tps = max(0.0, (tot['gen_total'] - prev['gen_total']) / (now - prev['t']))
            waiting_polls = (prev['waiting_polls'] + 1 if prev and tot['waiting'] > 0 else (1 if tot['waiting'] > 0 else 0))
            self.metrics[url] = {'t': now, 'running': tot['running'], 'waiting': tot['waiting'], 'tps': tps,
                                 'gen_total': tot['gen_total'], 'waiting_polls': waiting_polls,
                                 'ranks': {k: v['running'] + v['waiting'] for k, v in per.items() if k}}
            self.started_since_poll[url] = 0
            for k in [k for k in self.started_rank if k[0] == url]:
                self.started_rank[k] = 0
        return self.metrics
