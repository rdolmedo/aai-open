"""Admission from the server's own /metrics (eval_gen.py): a client admits a request to a server only while that
server has room by what it reports, so several clients (ours and other workers') share it without overfilling it.

DeepSeek pool rules (ds, 2026-12-04): per server, stop admitting while running+waiting >= 175, or while waiting > 0
on 2 consecutive polls; back off (no new attempts, continuations still go) while gen tok/s per running request stays
below 120 over the last minute. Our own engines (Lightning): running+waiting cap, waiting rule, and a KV-usage cap
(single-turn contexts keep growing after admission).

The load on a server = the other clients' share at the last poll (its running+waiting minus ours in flight when the
poll went out) + ours in flight now: our own admissions count at once, even before the server has seen them.
A server whose /metrics failed for longer than STALE seconds gets nothing new.
"""
import collections
import json
import re
import time

POLL = 10
STALE = 60
DS_RULES = {'max_load': 175, 'waiting_polls': 2, 'min_tps_per_running': 120, 'tps_window': 60, 'kv_max': 1.01}
OWN_RULES = {'max_load': 400, 'waiting_polls': 2, 'min_tps_per_running': 0, 'tps_window': 60, 'kv_max': 0.85}
_LINE = re.compile(r'^(vllm:[a-z_]+)(\{[^}]*\})?\s+([0-9.eE+-]+|NaN)\s*$')


def parse(text):
    """{'running', 'waiting', 'gen_tokens', 'kv'} summed (kv: max) over a server's engines."""
    out = collections.defaultdict(float)
    kv = []
    for line in text.splitlines():
        m = _LINE.match(line)
        if not m:
            continue
        name, val = m.group(1), m.group(3)
        try:
            v = float(val)
        except ValueError:
            continue
        if name == 'vllm:num_requests_running':
            out['running'] += v
        elif name == 'vllm:num_requests_waiting':
            out['waiting'] += v
        elif name == 'vllm:generation_tokens_total':
            out['gen_tokens'] += v
        elif name == 'vllm:kv_cache_usage_perc':
            kv.append(v)
    out['kv'] = max(kv) if kv else 0.0
    return dict(out)


class Gate:
    def __init__(self, http, rules, log_path):
        self.http, self.rules, self.log_path = http, dict(rules), log_path
        self.snap = {}                                   # url -> latest parsed metrics + 't'
        self.hist = collections.defaultdict(collections.deque)   # url -> (t, gen_tokens)
        self.wait_streak = collections.Counter()
        self.ours = collections.Counter()                # url -> our requests in flight
        self.base = dict(rules)

    def override(self, d):
        self.rules = {**self.base, **{k: v for k, v in d.items() if k in self.base}}

    def tps(self, url):
        h = self.hist.get(url)
        if not h or len(h) < 2 or h[-1][0] - h[0][0] < 1:
            return None
        return (h[-1][1] - h[0][1]) / (h[-1][0] - h[0][0])

    def room(self, url, cont=False):
        s = self.snap.get(url)
        if not s or time.time() - s['t'] > STALE:
            return False
        r = self.rules
        if s['others'] + self.ours[url] >= r['max_load']:
            return False
        if self.wait_streak[url] >= r['waiting_polls']:
            return False
        if s.get('kv', 0) >= r['kv_max']:
            return False
        if not cont and r['min_tps_per_running'] and s.get('running', 0) >= 8:
            t = self.tps(url)
            if t is not None and t / max(1.0, s.get('running', 0)) < r['min_tps_per_running']:
                return False
        return True

    def admitted(self, url):
        self.ours[url] += 1

    def finished(self, url):
        self.ours[url] -= 1

    def brief(self):
        out = {}
        for u, s in self.snap.items():
            t = self.tps(u)
            out[u.split('//')[-1].split('.')[0]] = {'run': int(s.get('running', 0)), 'wait': int(s.get('waiting', 0)),
                                                    'kv': round(s.get('kv', 0), 3), 'ours': self.ours[u],
                                                    'tps': None if t is None else int(t),
                                                    'room': self.room(u)}
        return out

    async def poll_once(self, urls):
        now = time.time()
        rows = []
        for u in urls:
            o0 = self.ours[u]
            try:
                r = await self.http.get(u.removesuffix('/v1') + '/metrics', timeout=10)
                r.raise_for_status()
                m = parse(r.text)
            except Exception as e:  # noqa: BLE001 - a failed poll leaves the old snapshot to go stale
                rows.append({'t': round(now, 1), 'url': u, 'error': f'{type(e).__name__}: {str(e)[:100]}'})
                continue
            m['t'] = now
            m['others'] = max(0.0, m.get('running', 0.0) + m.get('waiting', 0.0) - o0)
            self.snap[u] = m
            self.wait_streak[u] = self.wait_streak[u] + 1 if m['waiting'] > 0 else 0
            h = self.hist[u]
            h.append((now, m.get('gen_tokens', 0.0)))
            while h and now - h[0][0] > self.rules['tps_window']:
                h.popleft()
            rows.append({'t': round(now, 1), 'url': u, 'running': m.get('running', 0.0), 'waiting': m.get('waiting', 0.0),
                         'gen_tokens': m.get('gen_tokens'), 'kv': m['kv'], 'ours': self.ours[u]})
        import asyncio
        # off the event loop: a stalled /data write (12-04, gpu107: balance_dirty_pages) must not freeze the requests or
        # let the snapshots go stale
        await asyncio.to_thread(self._log, ''.join(json.dumps(x) + '\n' for x in rows))

    def _log(self, text):
        try:
            with open(self.log_path, 'a') as f:
                f.write(text)
        except OSError:
            pass

    async def poll_loop(self, members):
        import asyncio
        while True:
            try:
                urls = sorted({u for _, u, _ in members.get()})
                await self.poll_once(urls)
            except Exception as e:  # noqa: BLE001 - never let the poller die
                print('gate poll error', type(e).__name__, e, flush=True)
            await asyncio.sleep(POLL)
