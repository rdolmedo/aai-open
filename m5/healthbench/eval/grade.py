"""HealthBench eval, step 2: grade with the official rubric grader on the shared Qwen3.8 judge pool.

  python3 -I m5/healthbench/eval/grade.py responses --run <gen run dir> [--concurrency 1024]
  python3 -I m5/healthbench/eval/grade.py meta --out <dir> [--sample N] [--concurrency 1024]

`responses`: one judge call per (item, rubric criterion) for every ok response in <run>/responses.jsonl, written to
<run>/grades.jsonl; resumable by (prompt_id, criterion index). --follow keeps reloading responses.jsonl every minute
and grades new ones until the generation run has FINISHED (grading tracks a running generation). `meta`: the physician meta-eval rows
(oss_meta_eval: prompt + completion + one rubric criterion, 2+ physician labels) graded the same way, to <out>/grades.jsonl.

A grade that is not valid JSON with a boolean criteria_met (or ran into the judge's max_tokens) is re-asked up to
grading.BAD_JSON_TRIES times (official: forever); one still invalid is written with criteria_met null and counted.
Requests go through tbshared.judge_pool (X-Gate-Client: healthbench; affinity key = the item, so an item's criteria
share its conversation + response prefix on one engine). Every 60 s progress.log gets counts, rates, and the judge
GPU-h share (my completion tokens / the engines' generated tokens over the interval x GPUs).
"""
from __future__ import annotations

import argparse
import asyncio
import collections as C
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hbeval as H   # noqa: E402
import grading as G   # noqa: E402

from tbshared import judge_pool, serving   # noqa: E402


_ITEMS = {}


def response_tasks(run: Path, only=None, keys=None):
    if 'full' not in _ITEMS:
        _ITEMS['full'] = H.load_items('full')
    items = _ITEMS['full']
    resp = {}
    path = run / 'responses.jsonl'   # absent until the generation writes its first answer (--follow starts early)
    for r in (H.load_jsonl(path) if path.exists() else []):
        if r.get('status') == 'ok' and (only is None or r['prompt_id'] in only):
            resp[r['prompt_id']] = r
    tasks = []
    for pid in sorted(resp):
        it = items[pid]
        for i, rub in enumerate(it['rubrics']):
            if keys is not None and (pid, i) not in keys:
                continue
            tasks.append({'key': (pid, i), 'affinity': f'{run.name}/{pid}',
                          'args': (it['prompt'], resp[pid]['content'], G.rubric_str(rub))})
    return tasks


def meta_tasks(sample: int, seed: int):
    rows = H.load_jsonl(H.DATA['meta'])
    idx = list(range(len(rows)))
    if sample and sample < len(rows):
        idx = sorted(random.Random(seed).sample(idx, sample))
    tasks = []
    for i in idx:
        r = rows[i]
        tasks.append({'key': (r['completion_id'], r['rubric']), 'row': i, 'affinity': f'meta/{r["completion_id"]}',
                      'args': (r['prompt'], r['completion'], r['rubric'])})
    tasks.sort(key=lambda t: t['affinity'])
    return tasks


def load_keys(path) -> set:
    """(prompt_id, criterion index) pairs, one `prompt_id<TAB>index` per line (rubric_sample.py keys)."""
    out = set()
    for line in open(path):
        if line.strip():
            pid, i = line.rstrip('\n').split('\t')
            out.add((pid, int(i)))
    return out


def generation_finished(run: Path) -> bool:
    """The generation run's progress.log ends with its FINISHED record."""
    p = run / 'progress.log'
    try:
        tail = p.read_bytes()[-4000:].decode('utf-8', 'replace').strip().splitlines()
    except OSError:
        return False
    return bool(tail) and '"FINISHED"' in tail[-1]


async def engine_gen_total(sess, pool_file):
    """Generated tokens so far summed over a pool file's live members (endpoints.json engine_urls), and their GPUs
    (job.json gpus), for the GPU-h share."""
    import aiohttp
    total, gpus = 0.0, 0
    raw = judge_pool.read_pool(pool_file)
    for name in raw.get('names') or []:
        rec = serving.endpoint(name, root=raw.get('registry'))
        if not rec:
            continue
        urls = rec.get('engine_urls') or rec.get('urls') or []
        try:
            n_gpu = int(json.loads((serving.path(name, raw.get('registry')).parent / 'job.json').read_text())['gpus'])
        except (OSError, ValueError, KeyError, TypeError):
            n_gpu = len(urls)
        for u in urls:
            base = u.rstrip('/')
            base = base[:-3] if base.endswith('/v1') else base
            try:
                async with sess.get(base + '/metrics', timeout=aiohttp.ClientTimeout(total=15)) as r:
                    per = H.parse_metrics(await r.text())
                total += sum(v['gen_total'] for v in per.values())
                gpus += n_gpu / max(1, len(urls))
            except Exception:  # noqa: BLE001
                pass
    return total, gpus


async def run(a):
    only = set(H.select(H.load_items('full'), 'file:' + a.items)) if a.items else None
    keys = load_keys(a.keys) if a.keys else None
    if keys is not None:
        kp = {p for p, _ in keys}
        only = kp if only is None else only & kp
    if a.cmd == 'responses':
        run_dir = Path(a.run)
        out = run_dir
        tasks = response_tasks(run_dir, only, keys)
    else:
        out = Path(a.out)
        tasks = meta_tasks(a.sample, a.seed)
    out.mkdir(parents=True, exist_ok=True)
    sfx = '' if a.judge == 'qwen' else f'-{a.judge}'
    gf = out / f'grades{sfx}.jsonl'
    done = set()
    if gf.exists():
        for g in H.load_jsonl(gf):
            if g.get('criteria_met') is not None:
                done.add(tuple(g['key']))
    todo = [t for t in tasks if t['key'] not in done]
    print(f'{len(tasks)} judge tasks, {len(done)} done, {len(todo)} to run', flush=True)
    if a.dry_run:
        b = G.judge_body(G.grader_prompt(*todo[0]['args']), a.judge) if todo else {}
        b['messages'] = [f"{m['role']}: {len(m['content'])} chars" for m in b.get('messages', [])]   # never print items
        print(json.dumps(b, indent=1))
        print(judge_pool.status(a.pool) if a.judge == 'qwen' else f'judge {a.judge}: {G.JUDGES[a.judge][0]}')
        return
    import aiohttp
    if a.judge == 'qwen':
        pool, pool_file = judge_pool.JudgePool(a.pool, client='healthbench'), a.pool
    else:   # the shared DS judge client (tbshared.ds_judge_pool, #727): ds pool, backfill tier, client-side admission
        from tbshared import ds_judge_pool
        pool, pool_file = ds_judge_pool.DsJudgePool(client='healthbench', tier='backfill'), H.DS_POOL
    W = H.Writer()
    stats = C.Counter()
    acc = C.Counter()
    sem = asyncio.Semaphore(a.concurrency)

    async def one(sess, t):
        async with sem:
            tries, last = 0, None
            while tries < G.BAD_JSON_TRIES:
                tries += 1
                try:
                    j = await pool.chat(sess, G.judge_body(G.grader_prompt(*t['args']), a.judge), key=t['affinity'],
                                        timeout=3 * 3600)
                except RuntimeError as e:
                    stats['judge_error'] += 1
                    last = str(e)[:300]
                    await asyncio.sleep(30)
                    continue
                ch = j['choices'][0]
                u = j.get('usage') or {}
                acc['prompt_tokens'] += u.get('prompt_tokens', 0)
                acc['completion_tokens'] += u.get('completion_tokens', 0)
                d = G.parse_grade(ch['message'].get('content') or '') if ch.get('finish_reason') != 'length' else None
                if d is not None:
                    rec = {'key': list(t['key']), 'criteria_met': d['criteria_met'],
                           'explanation': str(d.get('explanation', ''))[:4000], 'tries': tries,
                           'usage': {k: u.get(k) for k in ('prompt_tokens', 'completion_tokens')},
                           'reasoning_tokens': ((u.get('completion_tokens_details') or {}).get('reasoning_tokens'))}
                    if 'row' in t:
                        rec['row'] = t['row']
                    W.put(gf, rec)
                    stats['ok'] += 1
                    stats['retried'] += tries > 1
                    return
                stats['bad_json'] += 1
                last = f"finish={ch.get('finish_reason')} content={str(ch['message'].get('content'))[:200]!r}"
            W.put(gf, {'key': list(t['key']), 'criteria_met': None, 'tries': tries, 'error': last,
                       **({'row': t['row']} if 'row' in t else {})})
            stats['unresolved'] += 1

    async with aiohttp.ClientSession(trust_env=False, connector=aiohttp.TCPConnector(limit=0)) as sess:
        prev_total, gpus = await engine_gen_total(sess, pool_file)
        prev_mine, t_prev = 0, time.time()
        t0 = time.time()
        pending = [asyncio.create_task(one(sess, t)) for t in todo]
        scheduled = done | {t['key'] for t in todo}
        follow = a.cmd == 'responses' and a.follow
        gen_done = not follow
        while True:
            alive = [p for p in pending if not p.done()]
            await asyncio.sleep(min(60, a.log_sec) if alive or not gen_done else 0)
            if not gen_done:
                gen_done = generation_finished(run_dir)          # before the reload: the last reload sees every response
                new = [t for t in await asyncio.to_thread(response_tasks, run_dir, only, keys)
                       if t['key'] not in scheduled]
                scheduled |= {t['key'] for t in new}
                todo += new
                pending += [asyncio.create_task(one(sess, t)) for t in new]
                alive = [p for p in pending if not p.done()]
            total, gpus = await engine_gen_total(sess, pool_file)
            dt = time.time() - t_prev
            d_eng, d_mine = total - prev_total, acc['completion_tokens'] - prev_mine
            if d_eng > 0 and gpus:
                acc['judge_gpu_h_share'] += min(1.0, d_mine / d_eng) * gpus * dt / 3600
            prev_total, prev_mine, t_prev = total, acc['completion_tokens'], time.time()
            n_done = stats['ok'] + stats['unresolved']
            rate = n_done / max(1, time.time() - t0)
            line = {'t': time.strftime('%H:%M:%S'), 'done': n_done, 'todo': len(todo), 'stats': dict(stats),
                    **({'generation_finished': gen_done} if follow else {}),
                    'per_s': round(rate, 2), 'eta_min': round((len(todo) - n_done) / max(rate, 1e-9) / 60, 1),
                    'completion_M': round(acc['completion_tokens'] / 1e6, 2),
                    'judge_gpu_h_share': round(acc['judge_gpu_h_share'], 3), 'pool': dict(getattr(pool, 'stats', {})),
                    'live': [m['name'] if isinstance(m, dict) else str(m) for m in getattr(pool, 'live', [])]}
            W.put(out / f'grade_progress{sfx}.log', line)
            print(json.dumps(line), flush=True)
            await asyncio.to_thread((out / f'grade_usage{sfx}.json').write_text,
                                    json.dumps({**acc, 'judge': G.JUDGES[a.judge][0]}, indent=1))
            if not alive and gen_done:
                break
    W.put(out / f'grade_progress{sfx}.log', {'t': time.strftime('%H:%M:%S'), 'FINISHED': dict(stats)})
    W.close()
    print('FINISHED', dict(stats), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['responses', 'meta'])
    ap.add_argument('--run', help='responses: the generation run dir')
    ap.add_argument('--out', help='meta: output dir')
    ap.add_argument('--sample', type=int, default=0, help='meta: random rows (0 = all 29,511)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--concurrency', type=int, default=1024)
    ap.add_argument('--pool', default=str(judge_pool.POOL))
    ap.add_argument('--judge', choices=sorted(G.JUDGES), default='qwen',
                    help='qwen (headline, the shared Qwen3.8 pool) or ds (second judge, DeepSeek on the ds pool, lowest '
                         'tier); ds writes grades-ds.jsonl, grade_progress-ds.log, grade_usage-ds.json')
    ap.add_argument('--items', help='responses: grade only these prompt ids (file, one per line, e.g. subset1000.txt)')
    ap.add_argument('--keys', help='responses: grade only these rubric items (file of prompt_id<TAB>criterion index, '
                                   'e.g. a rubric_sample.py draw)')
    ap.add_argument('--log-sec', type=float, default=60)
    ap.add_argument('--follow', action='store_true',
                    help='responses: keep grading new responses as the generation run writes them, until its '
                         'progress.log ends with FINISHED')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    if a.cmd == 'responses' and not a.run or a.cmd == 'meta' and not a.out:
        ap.error('responses needs --run, meta needs --out')
    asyncio.run(run(a))


if __name__ == '__main__':
    main()
