"""HealthBench eval, step 1: the model writes the final assistant turn of each conversation (one request per item).

  python3 -I m5/healthbench/eval/generate.py --model deepseek|lightning|super|qwen4|mochi6b|mochi2b|marinsft --run <run dir>
      [--select all|pilot10|multi200|file:<path>] [--registry NAME[,NAME]]
      [--variant a|b] [--max-inflight 2000] [--inflight-per-url N] [--caps-file <json>] [--dry-run]

Same request body as the synth assistant (m5/healthbench/gen.py): the benchmark's messages as given (no system
prompt), effort/thinking per model (hbeval.MODELS), max_tokens 60,000. Variant b (DeepSeek only) is the
drop_thinking=true sensitivity arm.

DeepSeek servers come from the ds pool file (re-read every 60 s): new requests go only to listed members with a
fresh endpoints.json, each pinned to its least-loaded DP rank (X-data-parallel-rank); admission follows the ds rules
(hbeval.DS_CAP / DS_MIN_TPS). A request cut by a server stop (rotation) or any infra error is retried on a live
member; one that fails every try is written as status infra_error and re-run by the next invocation (never scored).
Model failures (finish=length, empty content) are results, written as returned.

Shared servers: --max-inflight caps my total and --inflight-per-url my requests per URL. --caps-file instead gives a
cap per registry ({"ev2-mochi6b": 12, "ev2-mochi6b-r2": 0}), re-read every 60 s: lowering one to 0 drains that
server (in-flight requests finish, nothing new starts there), so the allocation can move between replicas without
a restart. Registries the file does not list get no new requests. With --caps-key K it follows a serving owner's
governor file {registry: {K: cap, ...}} (ev2-mochi's caps.json, rewritten every 60 s).

Outputs in <run>: responses.jsonl (one line per finished item; resumable: finished ids are skipped), progress.log
(every 60 s: counts, per-server load, my share), usage.json (GPU-h share of the shared servers, tokens, also per
registry), serving.json (provenance of every server used).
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

TRIES = 8


def body_for(cfg, variant, messages):
    body = json.loads(json.dumps(cfg['body']))
    if variant != 'a':
        body.update(json.loads(json.dumps(cfg['variants'][variant])))
    body['model'] = cfg['served_name']
    body['messages'] = [{'role': m['role'], 'content': m['content']} for m in messages]
    return body


async def one(sess, eps: H.GenEndpoints, cfg, variant, pid, item, slot):
    """Generate one item; returns the record. `slot` = (url, rank) already admitted and counted."""
    import aiohttp
    rec = {'prompt_id': pid, 'model': cfg['served_name'], 'variant': variant, 't0': time.time(), 'tries': 0,
           'infra_errors': []}
    body = body_for(cfg, variant, item['prompt'])
    url, rank = slot
    while True:
        rec['tries'] += 1
        headers = {'X-data-parallel-rank': str(rank)} if rank is not None else {}
        try:
            async with sess.post(url + '/chat/completions', json=body, headers=headers) as r:
                text = await r.text()
            if r.status != 200:
                raise RuntimeError(f'HTTP {r.status} {text[:200]}')
            j = json.loads(text)
            ch = j['choices'][0]
            m = ch['message']
            rec.update(status='ok', url=url, rank=rank, finish=ch.get('finish_reason'),
                       content=m.get('content') or '',
                       reasoning=m.get('reasoning_content') or m.get('reasoning') or '',
                       usage=j.get('usage') or {}, t1=time.time())
            return rec
        except (aiohttp.ClientError, asyncio.TimeoutError, RuntimeError, ValueError, KeyError) as e:
            rec['infra_errors'].append(f'{url} r{rank}: {type(e).__name__}: {str(e)[:200]}')
        finally:
            eps.inflight[(url, rank)] -= 1
        if rec['tries'] >= TRIES:
            rec.update(status='infra_error', t1=time.time())
            return rec
        await asyncio.sleep(10 + 20 * random.random() * rec['tries'])
        eps.refresh(force=True)
        while True:   # wait for an admitting server
            slot = eps.pick()
            if slot:
                break
            await asyncio.sleep(5)
        url, rank = slot
        eps.inflight[(url, rank)] += 1
        eps.started_since_poll[url] += 1
        eps.started_rank[(url, rank)] += 1


async def run(a):
    cfg = dict(H.MODELS[a.model])
    if cfg.get('shared'):
        if not a.dry_run and (not a.registry or not a.max_inflight or a.max_inflight < 1):
            raise SystemExit('Shared generation needs --registry and the allocated positive --max-inflight.')
        regs = [r for r in (a.registry or '').split(',') if r]   # NAME or NAME,NAME (e.g. both replicas of a model)
        if regs:
            cfg['registries'] = regs
        want = H.MOCHI_REGISTRIES.get(a.model)   # both Mochi rows serve as sft-mochi: the registry tells them apart
        for r in regs if want else ():
            if r not in want:
                raise SystemExit(f'{a.model} is served by registry {" or ".join(want)}, not {r}.')
    elif a.registry:
        raise SystemExit('--registry is for the shared models (Super, Qwen4, Mochi, Marin SFT).')
    max_inflight = a.max_inflight if a.max_inflight is not None else 2000
    if a.inflight_per_url:
        cfg['inflight_per_url'] = a.inflight_per_url
    if a.caps_file:
        cfg['caps_file'] = str(Path(a.caps_file).resolve())
        if a.caps_key:
            cfg['caps_key'] = a.caps_key
    if a.variant != 'a' and a.variant not in cfg['variants']:
        raise SystemExit(f'{a.model} has no variant {a.variant}')
    eps = H.GenEndpoints(cfg)
    if cfg.get('shared') and not a.dry_run and not eps.refresh(force=True):
        raise SystemExit(f'No ready registry for {cfg["served_name"]}: {eps.notes}')
    items = H.load_items('full')
    ids = H.select(items, a.select, seed=a.seed)
    out = Path(a.run)
    out.mkdir(parents=True, exist_ok=True)
    resp_f = out / 'responses.jsonl'
    done = set()
    if resp_f.exists():
        for r in H.load_jsonl(resp_f):
            if r.get('status') == 'ok':
                done.add(r['prompt_id'])
    todo = [i for i in ids if i not in done]
    meta = {'model': a.model, 'variant': a.variant, 'select': a.select, 'seed': a.seed, 'n_selected': len(ids),
            'cfg': cfg, 'argv': sys.argv, 'started': time.time(), 'serving': eps.provenance()}
    (out / f'config.{int(time.time())}.json').write_text(json.dumps(meta, indent=1))
    (out / 'selection.txt').write_text('\n'.join(ids) + '\n')
    print(f'{len(ids)} selected, {len(done)} done, {len(todo)} to run; servers {list(eps.refresh(force=True))} '
          f'notes {eps.notes}', flush=True)
    if a.dry_run:
        b = body_for(cfg, a.variant, items[todo[0]]['prompt']) if todo else {}
        b['messages'] = [f"{m['role']}: {len(m['content'])} chars" for m in b.get('messages', [])]   # never print items
        print(json.dumps(b, indent=1))
        return
    import aiohttp
    W = H.Writer()
    stats = C.Counter()
    usage_f = out / 'usage.json'
    usage = json.loads(usage_f.read_text()) if usage_f.exists() else {}
    acc = C.Counter({k: v for k, v in usage.items() if isinstance(v, (int, float))})
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=4 * 3600), trust_env=False,
                                     connector=aiohttp.TCPConnector(limit=0)) as sess:
        active: set[asyncio.Task] = set()

        async def task(pid, slot):
            rec = await one(sess, eps, cfg, a.variant, pid, items[pid], slot)
            stats[rec['status']] += 1
            if rec['status'] == 'ok':
                u = rec.get('usage') or {}
                acc['prompt_tokens'] += u.get('prompt_tokens', 0)
                acc['completion_tokens'] += u.get('completion_tokens', 0)
                name = eps.url_name.get(rec.get('url'), 'unknown')
                acc['prompt_tokens_' + name] += u.get('prompt_tokens', 0)
                acc['completion_tokens_' + name] += u.get('completion_tokens', 0)
                stats['finish_' + str(rec.get('finish'))] += 1
            W.put(resp_f, rec)

        await eps.poll(sess)
        last_poll = last_log = time.time()
        serving_f = out / 'serving.json'
        seen = json.loads(serving_f.read_text()) if serving_f.exists() else {}
        queue_ = list(todo)
        while queue_ or active:
            now = time.time()
            while queue_ and len(active) < max_inflight:
                slot = eps.pick()
                if not slot:
                    break
                url, rank = slot
                eps.inflight[(url, rank)] += 1
                eps.started_since_poll[url] += 1
                eps.started_rank[(url, rank)] += 1
                t = asyncio.create_task(task(queue_.pop(0), slot))
                active.add(t)
                t.add_done_callback(active.discard)
            await asyncio.sleep(1)
            if time.time() - last_poll >= a.poll_sec:
                dt = time.time() - last_poll
                await eps.poll(sess)
                last_poll = time.time()
                # GPU-h share: my in-flight / the server's running+waiting, times its GPUs, over the interval
                for url, b in eps.backends.items():
                    m = eps.metrics.get(url) or {}
                    mine = sum(v for (u, _), v in eps.inflight.items() if u == url)
                    tot = max(m.get('running', 0) + m.get('waiting', 0), mine, 1)
                    gpus = b.get('gpus') or (b['dp'] if a.model == 'deepseek' else 1)
                    acc['gpu_h_share'] += mine / tot * gpus * dt / 3600
                    acc['gpu_h_wall_' + b['name']] += gpus * dt / 3600 if mine else 0
            if time.time() - last_log >= 60:
                last_log = time.time()
                srv = {b['name']: {k: round(v, 1) for k, v in (eps.metrics.get(u) or {}).items()
                                   if k in ('running', 'waiting', 'tps')}
                       | {'mine': sum(v for (uu, _), v in eps.inflight.items() if uu == u), 'cap': eps.cap(u)}
                       for u, b in eps.backends.items()}
                prov = eps.provenance()
                if any(seen.get(k) != v for k, v in prov.items()):
                    seen.update(prov)
                    await asyncio.to_thread(serving_f.write_text, json.dumps(seen, indent=1))
                line = {'t': time.strftime('%H:%M:%S'), 'queued': len(queue_), 'active': len(active),
                        'stats': dict(stats), 'servers': srv, 'notes': eps.notes,
                        'gpu_h_share': round(acc['gpu_h_share'], 3),
                        'completion_M': round(acc['completion_tokens'] / 1e6, 2)}
                W.put(out / 'progress.log', line)
                print(json.dumps(line), flush=True)
                await asyncio.to_thread(usage_f.write_text, json.dumps(dict(acc), indent=1))
    usage_f.write_text(json.dumps(dict(acc), indent=1))
    W.put(out / 'progress.log', {'t': time.strftime('%H:%M:%S'), 'FINISHED': dict(stats)})
    W.close()
    print('FINISHED', dict(stats), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, choices=sorted(H.MODELS))
    ap.add_argument('--run', required=True)
    ap.add_argument('--select', default='all')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--variant', default='a')
    ap.add_argument('--registry', help='verified shared registry, or several joined by commas (Super, Qwen4; '
                    'Mochi: ev2-mochi6b / ev2-mochi2b / ev2-marinsft)')
    ap.add_argument('--max-inflight', type=int, help='allocated total concurrency for a shared model, otherwise 2000')
    ap.add_argument('--inflight-per-url', type=int, default=0, help='gate-admitted servers: my cap per URL')
    ap.add_argument('--caps-file', help='JSON {registry: my per-URL cap}, re-read every 60 s; 0 drains a registry')
    ap.add_argument('--caps-key', help="with --caps-file: read a governor's {registry: {KEY: cap}} (e.g. healthb)")
    ap.add_argument('--poll-sec', type=float, default=15)
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    asyncio.run(run(a))


if __name__ == '__main__':
    main()
