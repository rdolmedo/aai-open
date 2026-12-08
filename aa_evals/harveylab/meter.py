"""(Copied from ev2-paperb aa_evals/paperbench/meter.py, 12-04.) GPU-h accounting for shared servers: poll each member's vLLM counters, then charge a client its token share.

Convention (ev2, as imoab): a client's GPU-h on a server = the server's GPU-h over the client's window x the client's
share of the tokens the server generated in that window. Several members: GPU-h per generated token is pooled over the
members (sum of GPU-h / sum of generated tokens), split by GPU type (B200 = CUDA 10.0, H100 = 9.0).

  python3 -m aa_evals.harveylab.meter --pool POOL.json --out METER.jsonl [--poll 60] [--until-gone]
POOL.json is a pool file ({"names": [...], "registry": ...}, e.g. the judge or ds pool) or {"names": ["<registry name>"]}
for one engine. One line per poll and member: {t, name, url, job_id, gpus, cuda_cap, gen_tokens, prompt_tokens,
running, waiting}.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

REGISTRY = Path('/data/aai/tbench/tasksynth/serving')
LINE = re.compile(r'^(vllm:[a-z_]+)\{[^}]*\}\s+([0-9.eE+-]+)\s*$', re.M)
GPU_TYPE = {'10.0': 'B200', '9.0': 'H100'}


def counters(url: str, timeout: float = 10) -> dict:
    text = urllib.request.urlopen(url.rstrip('/').removesuffix('/v1') + '/metrics', timeout=timeout).read().decode()
    out = collections.Counter()
    for name, v in LINE.findall(text):
        key = {'vllm:generation_tokens_total': 'gen_tokens', 'vllm:prompt_tokens_total': 'prompt_tokens',
               'vllm:num_requests_running': 'running', 'vllm:num_requests_waiting': 'waiting'}.get(name)
        if key:
            out[key] += float(v)
    return dict(out)


def members(pool_path) -> list[dict]:
    pool = json.loads(Path(pool_path).read_text())
    reg = Path(pool.get('registry', REGISTRY))
    out = []
    for name in pool.get('names', []):
        try:
            ep = json.loads((reg / name / 'endpoints.json').read_text())
            job = json.loads((reg / name / 'job.json').read_text())
        except (OSError, ValueError):
            continue
        if time.time() - ep.get('updated_at', 0) > 120:
            continue
        for url in ep.get('engine_urls') or ep.get('urls') or []:
            out.append({'name': name, 'url': url, 'job_id': job.get('job_id'),
                        'gpus': job.get('gpus') / max(1, len(ep.get('engine_urls') or ep.get('urls') or [1])),
                        'cuda_cap': str(job.get('cuda_cap'))})
    return out


def sample(pool_path) -> list[dict]:
    rows = []
    for m in members(pool_path):
        try:
            rows.append({'t': round(time.time(), 1), **m, **counters(m['url'])})
        except Exception as e:   # noqa: BLE001 - a missed sample only widens the next interval
            rows.append({'t': round(time.time(), 1), **m, 'error': f'{type(e).__name__}: {str(e)[:120]}'})
    return rows


def intervals(rows, t0: float | None = None, t1: float | None = None):
    """Per member (url, job): [(t_a, t_b, gen_delta, gpus, cuda_cap)] between consecutive good samples inside
    [t0, t1]; a counter that went down (restart) gives no interval."""
    by = collections.defaultdict(list)
    for r in rows:
        if 'error' in r or 'gen_tokens' not in r:
            continue
        if (t0 is not None and r['t'] < t0) or (t1 is not None and r['t'] > t1):
            continue
        by[r['url'], r.get('job_id')].append(r)
    out = []
    for rs in by.values():
        rs.sort(key=lambda r: r['t'])
        for a, b in zip(rs, rs[1:]):
            d = b['gen_tokens'] - a['gen_tokens']
            if d >= 0 and b['t'] - a['t'] < 900:     # a gap over 15 min (meter down) is not charged
                out.append((a['t'], b['t'], d, a['gpus'], a['cuda_cap']))
    return out


def gpu_hours(rows, our_gen_tokens: float, t0=None, t1=None) -> dict:
    """{'gpu_h', 'by_type', 'server_gpu_h', 'server_gen_tokens', 'share', 'window_h'} for a client that generated
    our_gen_tokens on these members inside [t0, t1]."""
    iv = intervals(rows, t0, t1)
    gpu_h = collections.Counter()
    gen = 0.0
    for ta, tb, d, gpus, cap in iv:
        gpu_h[GPU_TYPE.get(cap, cap)] += gpus * (tb - ta) / 3600
        gen += d
    total = sum(gpu_h.values())
    share = min(1.0, our_gen_tokens / gen) if gen else None
    return {'gpu_h': None if share is None else total * share,
            'by_type': {k: v * share for k, v in gpu_h.items()} if share is not None else None,
            'server_gpu_h': total, 'server_gen_tokens': gen, 'our_gen_tokens': our_gen_tokens, 'share': share,
            'window_h': (max(tb for _, tb, *_ in iv) - min(ta for ta, *_ in iv)) / 3600 if iv else 0}


def read_jsonl(path) -> list[dict]:
    out = []
    for p in ([path] if isinstance(path, (str, Path)) else path):
        p = Path(p)
        if p.exists():
            for line in p.read_text().splitlines():
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass   # a line cut by a crash
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--pool', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--poll', type=float, default=60)
    ap.add_argument('--until-gone', action='store_true', help='exit once no member is listed and fresh for 30 min')
    a = ap.parse_args(argv)
    gone_since = None
    while True:
        rows = sample(a.pool)
        with open(a.out, 'a') as f:
            for r in rows:
                f.write(json.dumps(r) + '\n')
        if rows:
            gone_since = None
        else:
            gone_since = gone_since or time.time()
            if a.until_gone and time.time() - gone_since > 1800:
                return 0
        time.sleep(a.poll)


if __name__ == '__main__':
    sys.exit(main())
