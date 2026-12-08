"""eval_gen against two mock vLLM servers: pinning (finishing turns stay on their phase-1 target, DP rank header),
the metrics gate (never more than max_load per server), a rotation (a member leaves ds-pool.json and dies mid-run:
nothing new goes there, cut requests are re-sent elsewhere, every attempt ends with one record), and control.json
"stop_new" (started attempts finish, nothing new starts, a resume runs the rest).

  PYTHONPATH=<repo>:<testdeps> python -m pytest -q m5/imobench/test_eval_gen.py
"""
import argparse
import asyncio
import json
import os
import socket
import time
from pathlib import Path

import pytest

aiohttp = pytest.importorskip('aiohttp')
from aiohttp import web  # noqa: E402

from m5.imobench import eval_gen as E  # noqa: E402
from m5.imobench import eval_gate as G  # noqa: E402
from tb_agents import response_budget as B  # noqa: E402

if not (Path(B.SUPER_TOKENIZER).exists() and Path(B.TOKENIZER).exists() and Path(B.TEMPLATE).exists()):
    pytest.skip('Super/Snowball tokenizer files not on this machine', allow_module_level=True)


def free_port():
    s = socket.socket()
    s.bind(('127.0.0.1', 0))
    p = s.getsockname()[1]
    s.close()
    return p


class Mock:
    """A vLLM-like server: /v1/chat/completions (phase 1 of ids ending in an even k is a length stop: the cut path),
    /tokenize, /metrics (running = its in-flight requests)."""

    def __init__(self, name, max_seen):
        self.name, self.running, self.max_seen, self.log = name, 0, max_seen, []
        self.port = free_port()
        self.runner = None

    async def chat(self, req):
        body = await req.json()
        self.running += 1
        self.max_seen[self.name] = max(self.max_seen.get(self.name, 0), self.running)
        try:
            await asyncio.sleep(0.3)
            first = len(body['messages']) == 1
            prob = body['messages'][0]['content']
            cut = first and prob.endswith('even')
            self.log.append({'rank': req.headers.get('X-data-parallel-rank'), 'first': first, 'prob': prob,
                             'kw': body.get('chat_template_kwargs'), 'messages': body['messages'],
                             'sampling': {k: body.get(k)
                                          for k in ('temperature', 'top_p', 'top_k', 'reasoning_effort')}})
            msg = {'role': 'assistant', 'reasoning_content': 'thinking ' * 20,
                   'content': '' if cut else 'The answer is \\boxed{3}.'}
            return web.json_response({'model': body['model'], 'choices': [{'message': msg,
                                      'finish_reason': 'length' if cut else 'stop'}],
                                      'usage': {'prompt_tokens': 50, 'completion_tokens': 30}})
        finally:
            self.running -= 1

    async def tokenize(self, req):
        return web.json_response({'count': 50})

    async def metrics(self, req):
        return web.Response(text=f'vllm:num_requests_running{{engine="0"}} {self.running}.0\n'
                                 f'vllm:num_requests_waiting{{engine="0"}} 0.0\n'
                                 f'vllm:generation_tokens_total{{engine="0"}} 1e9\n'
                                 f'vllm:kv_cache_usage_perc{{engine="0"}} 0.1\n')

    async def start(self):
        app = web.Application()
        app.router.add_post('/v1/chat/completions', self.chat)
        app.router.add_post('/tokenize', self.tokenize)
        app.router.add_get('/metrics', self.metrics)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        await web.TCPSite(self.runner, '127.0.0.1', self.port).start()

    async def stop(self):
        await self.runner.cleanup()


def register(root, name, port, dp):
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    (d / 'endpoints.json').write_text(json.dumps({'served_name': 'mock-ds', 'urls': [f'http://127.0.0.1:{port}/v1'],
                                                  'updated_at': time.time(), 'numerics_sha256': 'x' + name}))
    (d / 'launch.json').write_text(json.dumps({'argv': ['vllm', '--data-parallel-size', str(dp)]}))


def test_pinning_gate_rotation(tmp_path, monkeypatch):
    root = tmp_path / 'serving'
    pool = tmp_path / 'ds-pool.json'
    monkeypatch.setattr(E, 'SERVING', root)
    monkeypatch.setitem(E.PROFILES['deepseek'], 'pool', str(pool))
    monkeypatch.setitem(E.PROFILES['deepseek'], 'gate', {**G.DS_RULES, 'max_load': 6, 'min_tps_per_running': 0})
    monkeypatch.setattr(E, 'REFRESH', 0.3)
    monkeypatch.setattr(E, 'RETRY_BASE', 0.05)
    monkeypatch.setattr(G, 'POLL', 0.1)
    rows = tmp_path / 'rows.jsonl'
    with rows.open('w') as f:
        for i in range(12):
            f.write(json.dumps({'id': f'p{i}', 'problem': f'problem {i} ' + ('even' if i % 2 == 0 else 'odd'),
                                'suite': 'imo_answer', 'reference': '3'}) + '\n')
    out = tmp_path / 'out'
    max_seen = {}

    async def main():
        a, b = Mock('a', max_seen), Mock('b', max_seen)
        await a.start()
        await b.start()
        register(root, 'a', a.port, 2)
        register(root, 'b', b.port, 1)
        pool.write_text(json.dumps({'names': ['a', 'b']}))

        async def rotate():   # after the first few requests: a leaves the pool, then dies
            while len(a.log) + len(b.log) < 10:
                await asyncio.sleep(0.05)
            pool.write_text(json.dumps({'names': ['b']}))
            await asyncio.sleep(0.5)
            await a.stop()

        async def keep_fresh():
            while True:
                register(root, 'b', b.port, 1)
                await asyncio.sleep(1)
        rt, kf = asyncio.create_task(rotate()), asyncio.create_task(keep_fresh())
        args = argparse.Namespace(tasks=str(rows), out=str(out), model='deepseek', registry='', k=2,
                                  max_inflight=50, limit=0)
        await asyncio.wait_for(E.run(args), 120)
        kf.cancel()
        await rt
        await b.stop()
        return a, b

    a, b = asyncio.run(main())
    recs = [json.loads(l) for l in (out / 'attempts.jsonl').open()]
    assert sorted(r['id'] for r in recs) == sorted(f'p{i}#k{j}' for i in range(12) for j in (1, 2))
    assert max(max_seen.values()) <= 6                                   # the gate's max_load per server
    assert all(x['rank'] in ('0', '1') for x in a.log) and all(x['rank'] is None for x in b.log)
    assert all(x['kw'] == {'thinking': True, 'reasoning_effort': 'max', 'drop_thinking': False} for x in a.log + b.log)
    for r in recs:
        assert r['model'] == 'deepseek' and r['effort'] == 'max'
        if r['cut']:                                                     # phase 1 + finishing turns, one target
            assert r['finishing'] and r['finishing'][r['chosen']]['natural']
            t = [(x[1], x[2]) for x in r['targets']]
            if all(x[0] == 'b' for x in r['targets']) or all(x[0] == 'a' for x in r['targets']):
                assert len(set(t)) == 1
    late = [r for r in recs if r['started'] > 0 and any(x[0] == 'a' for x in r['targets'])]
    assert len(b.log) > 0 and len(late) < len(recs)                      # work moved to b after the rotation


@pytest.mark.parametrize('model', ['super', 'qwen4', 'mochi', 'marin'])
def test_shared_wrapup_reasoning(tmp_path, monkeypatch, model):
    root = tmp_path / 'serving'
    monkeypatch.setattr(E, 'SERVING', root)
    monkeypatch.setattr(G, 'POLL', 0.1)
    tasks = tmp_path / 'tasks.jsonl'
    tasks.write_text(json.dumps({'id': 'proof', 'problem': 'problem even', 'suite': 'imo_proof'}) + '\n')
    out = tmp_path / 'out'

    async def main():
        backend = Mock(model, {})
        await backend.start()
        try:
            register(root, model, backend.port, 1)
            args = argparse.Namespace(tasks=str(tasks), out=str(out), model=model, registry=model, k=1,
                                      max_inflight=1, limit=0, served_name='mock-ds')
            await asyncio.wait_for(E.run(args), 15)
            return backend.log
        finally:
            await backend.stop()

    first, finishing = asyncio.run(main())
    assert first['first'] and not finishing['first']
    replay = finishing['messages'][1]
    if model == 'super':
        assert finishing['kw']['truncate_history_thinking'] is False
        assert 'reasoning_content' not in replay and 'reasoning' not in replay
        assert replay['content'] == '<think>\n' + 'thinking ' * 20 + '</think>'
    elif model == 'marin':   # Marin's template: thinking switch only; it renders every turn's reasoning_content
        assert finishing['kw'] == {'enable_thinking': True}
        assert finishing['sampling'] == {'temperature': 1.0, 'top_p': 0.95, 'top_k': None, 'reasoning_effort': None}
        assert replay['reasoning_content'] == 'thinking ' * 20 and replay['content'] == ''
    else:
        assert finishing['kw']['preserve_thinking'] is True
        if model == 'qwen4':
            assert finishing['kw']['reasoning_effort'] == 'high'
        else:   # mochi: the snowball template's own switches only, same body for both Mochi rows
            assert finishing['kw'] == {'enable_thinking': True, 'preserve_thinking': True}
            assert finishing['sampling'] == {'temperature': 1.0, 'top_p': 0.95, 'top_k': None, 'reasoning_effort': None}
        assert replay['reasoning_content'] == replay['reasoning'] == 'thinking ' * 20
        assert replay['content'] == ''
    result = json.loads((out / 'attempts.jsonl').read_text())
    assert result['model'] == model and result['cut']
    assert E.gen_flat.final_content(result) == 'The answer is \\boxed{3}.'


def test_stop_new_trims_k(tmp_path, monkeypatch):
    """control.json "stop_new" mid-run: attempts already started (cut ones included: their finishing turns are
    continuations) finish with one record each, nothing new starts, and the job ends. A job started while the flag is
    set starts nothing. Cleared, a resume with the same command runs exactly the rest."""
    root = tmp_path / 'serving'
    monkeypatch.setattr(E, 'SERVING', root)
    monkeypatch.setattr(G, 'POLL', 0.1)
    tasks = tmp_path / 'tasks.jsonl'
    with tasks.open('w') as f:
        for i in range(8):
            f.write(json.dumps({'id': f'p{i}', 'problem': f'problem {i} ' + ('even' if i % 2 == 0 else 'odd'),
                                'suite': 'imo_answer', 'reference': '3'}) + '\n')
    out = tmp_path / 'out'
    out.mkdir()
    control = out / 'control.json'
    args = argparse.Namespace(tasks=str(tasks), out=str(out), model='mochi', registry='m', k=2, max_inflight=3,
                              limit=0, served_name='mock-ds')

    def records():
        return [json.loads(l) for l in (out / 'attempts.jsonl').open()]

    async def main():
        backend = Mock('m', {})
        await backend.start()
        try:
            register(root, 'm', backend.port, 1)

            async def stop_when_busy():
                while backend.running < 3:
                    await asyncio.sleep(0.01)
                control.write_text(json.dumps({'stop_new': True}))
            st = asyncio.create_task(stop_when_busy())
            await asyncio.wait_for(E.run(args), 30)
            await st
            first_run = (len(records()), sum(x['first'] for x in backend.log))
            n_log = len(backend.log)
            await asyncio.wait_for(E.run(args), 30)          # flag still set: starts nothing
            assert len(backend.log) == n_log and len(records()) == first_run[0]
            control.unlink()
            await asyncio.wait_for(E.run(args), 30)          # cleared: the rest
            return first_run
        finally:
            await backend.stop()

    (n_rec, n_started) = asyncio.run(main())
    assert 3 <= n_rec < 16 and n_rec == n_started             # every started attempt has its record, no more
    recs = records()
    assert sorted(r['id'] for r in recs) == sorted(f'p{i}#k{j}' for i in range(8) for j in (1, 2))
    assert all(r['finishing'] for r in recs if r['cut'])
    assert all(r['k'] == 1 for r in recs[:n_rec])             # attempt-major: the trimmed run holds k=1 only
