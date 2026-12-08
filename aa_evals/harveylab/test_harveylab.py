"""Tests for the Harvey LAB eval (ev2). The judge tests need the grader venv (rewardkit 0.1.4 + markitdown 0.1.5):

  /data/aai/evals2/lab/venv-grade/bin/python -m pytest aa_evals/harveylab/test_harveylab.py
"""
import asyncio
import io
import json
import tarfile
import tomllib
from pathlib import Path

import pytest

from aa_evals.harveylab import subset, tasks

JUDGE_TOML = '''[judge]
judge = "anthropic/claude-sonnet-4-6"
mode = "individual"

[scoring]
aggregation = "all_pass"

[[criterion]]
name = "c-001"
description = """Deliverable exists

PASS if the memo exists. FAIL otherwise."""
type = "binary"
files = ["/workspace/output/memo.md"]

[[criterion]]
name = "c-002"
description = """Second file

PASS if the table names the parties."""
type = "binary"
files = ["/workspace/output/table.md"]
'''


def test_task_toml_matches_synth_layout():
    official = {'artifacts': ['/workspace/output/a.docx'], 'task': {'name': 'harveyai/x', 'authors': [{'name': 'Harvey AI'}],
                'keywords': ['legal']}, 'metadata': {'work_type': 'draft'}, 'agent': {'timeout_sec': 7200.0}}
    t = tasks.task_toml(official)
    d = tomllib.loads(t)
    assert d['artifacts'] == ['/workspace/output/a.docx']
    assert d['environment'] == {'network_mode': 'no-network', 'build_timeout_sec': 1800, 'cpus': 2, 'memory_mb': 8192,
                                'storage_mb': 10240, 'gpus': 0}
    assert d['agent']['timeout_sec'] == 7200.0 and d['verifier']['timeout_sec'] == 120.0
    assert '\n\n[environment]\n' in t


def test_synth_files_byte_identical():
    # the harveylab synth stream's first task (frozen records): Dockerfile identical, task.toml tail identical
    chunk = Path('/data/aai/harveylab-synth/traces/stream-p1/chunks/0000.tar')
    if not chunk.exists():
        pytest.skip('synth stream not available')
    with tarfile.open(chunk) as t:
        names = t.getnames()
        tid = next(n.split('/')[1] for n in names if n.endswith('/environment/Dockerfile'))
        dockerfile = t.extractfile(f'tasks/{tid}/environment/Dockerfile').read().decode()
        toml = t.extractfile(f'tasks/{tid}/task.toml').read().decode()
    assert dockerfile == tasks.DOCKERFILE
    assert toml.endswith(tasks.ENVIRONMENT)


def test_subset_allocation_and_determinism():
    rows = [{'task': f'{a}-{i}', 'area': a, 'doc_size': i * 7 % 50, 'n_criteria': 10, 'artifacts': ['x.docx'],
             'jur': ['US'], 'work_type': 'draft'} for a, n in (('a', 50), ('b', 30), ('c', 5)) for i in range(n)]
    s1, alloc = subset.draw(rows, 20, 'seed')
    s2, _ = subset.draw(rows, 20, 'seed')
    assert s1 == s2 and len(s1) == 20 and sum(alloc.values()) == 20
    assert alloc['c'] >= subset.MIN_PER_AREA
    assert subset.draw(rows, 20, 'other')[0] != s1
    with pytest.raises(ValueError):   # floors + minimums above n: refused (the frozen subset250 rule)
        subset.draw(rows, 17, 'seed')
    rest = [r for r in rows if r['task'] not in set(s1)]
    pilot = subset.draw_pilot(rest, 3, 'seed')
    assert len(pilot) == 3 and not set(pilot) & set(s1)


rk = pytest.importorskip('rewardkit')


def _fake_chat(verdicts, calls):
    async def chat(body, key):
        calls.append(body)
        name = 'c-001' if 'c-001' in body['messages'][0]['content'] else 'c-002'
        v = verdicts[name]   # 'yes' / 'no', or ('raw', text) for an unparsable reply
        content = v[1] if isinstance(v, tuple) else json.dumps({'score': v, 'reasoning': 'r'})
        return {'choices': [{'message': {'content': content}}], 'usage': {'prompt_tokens': 100, 'completion_tokens': 7}}
    return chat


def _ws(tmp_path, files):
    for rel, text in files.items():
        p = tmp_path / 'ws' / 'output' / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    return tmp_path / 'ws'


def test_judge_messages_are_rewardkits(tmp_path):
    from aa_evals.harveylab import judge as J
    from rewardkit import judges as rj
    crits = J.criteria_from_toml(tomllib.loads(JUDGE_TOML))
    r = J.Renderer(_ws(tmp_path, {'memo.md': 'hello memo'}))
    body = J.request_body(crits[0], r, {'temperature': 1.0})
    assert body['messages'][0] == {'role': 'system', 'content': rj.build_prompt([crits[0]])}
    assert body['messages'][1]['content'] == [{'type': 'text', 'text': '--- /workspace/output/memo.md ---\nhello memo'}]
    assert body['response_format']['json_schema']['schema'] == rj._build_response_schema([crits[0]])
    assert body['temperature'] == 1.0


def test_all_pass_missing_and_retry(tmp_path):
    from aa_evals.harveylab import judge as J
    crits = J.criteria_from_toml(tomllib.loads(JUDGE_TOML))
    # c-002's file is missing: failed without a call; c-001 passes
    calls = []
    r = J.Renderer(_ws(tmp_path / 'a', {'memo.md': 'm'}))
    res = asyncio.run(J.judge_attempt(crits, r, _fake_chat({'c-001': 'yes'}, calls), {}, None))
    assert len(calls) == 1 and res['n_passed'] == 1 and res['n_missing'] == 1 and not res['all_pass']
    # both present, both yes -> all_pass
    calls = []
    r = J.Renderer(_ws(tmp_path / 'b', {'memo.md': 'm', 'table.md': 't'}))
    res = asyncio.run(J.judge_attempt(crits, r, _fake_chat({'c-001': 'yes', 'c-002': 'yes'}, calls), {}, None))
    assert res['all_pass'] and res['reward'] == 1.0 and res['judge_usage']['prompt_tokens'] == 200
    # an unparsable reply is retried 3 times, then fails the criterion with an error
    calls = []
    res = asyncio.run(J.judge_attempt(crits, r, _fake_chat({'c-001': 'yes', 'c-002': ('raw', 'not json')}, calls), {}, None))
    c2 = next(c for c in res['criteria'] if c['name'] == 'c-002')
    assert c2['calls'] == 3 and c2['value'] == 0.0 and 'error' in c2 and res['n_parse_errors'] == 1
    assert len(calls) == 4


def test_unpack_output_tar(tmp_path):
    from aa_evals.harveylab import grade
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:gz') as t:
        for name, data in (('output/memo.md', b'x'), ('../evil', b'y')):
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            t.addfile(ti, io.BytesIO(data))
    n = grade.unpack(buf.getvalue(), tmp_path / 'ws')
    assert n == 1 and (tmp_path / 'ws' / 'output' / 'memo.md').read_bytes() == b'x'
    assert not (tmp_path / 'evil').exists()


def test_dsjudge_sample_allocation_and_determinism(tmp_path):
    from aa_evals.harveylab import dsjudge_sample as S
    # water-filling: small attempts give all they have, the rest is spread evenly
    alloc = S.allocate({'a': 2, 'b': 50, 'c': 50, 'd': 0}, 30, ['a', 'b', 'c', 'd'])
    assert alloc['a'] == 2 and alloc['d'] == 0 and sum(alloc.values()) == 30 and abs(alloc['b'] - alloc['c']) <= 1
    assert sum(S.allocate({'a': 3, 'b': 4}, 100, ['a', 'b']).values()) == 7   # frame smaller than n
    # frame: missing-file criteria excluded; attempts with nothing judged dropped
    g = tmp_path / 'camp'
    g.mkdir()
    for k, crit in {'t1__a0': [('c-001', False), ('c-002', True), ('c-003', False)],
                    't2__a0': [('c-001', True)], 't3__a0': [(f'c-{i:03d}', False) for i in range(1, 21)]}.items():
        (g / f'{k}.json').write_text(json.dumps({'criteria': [{'name': n, 'missing': m} for n, m in crit]}))
    fr = S.frame(g)
    assert fr == {'t1__a0': ['c-001', 'c-003'], 't3__a0': [f'c-{i:03d}' for i in range(1, 21)]}
    s1 = S.sample({'m': fr}, {'m': 8}, 'seed')
    assert s1 == S.sample({'m': fr}, {'m': 8}, 'seed')
    assert s1['stats']['m']['sampled_criteria'] == 8 and s1['picks']['m']['t1__a0'] == ['c-001', 'c-003']
    assert len(s1['picks']['m']['t3__a0']) == 6
    assert S.sample({'m': fr}, {'m': 8}, 'other')['picks'] != s1['picks']


def test_agreement_kappa_and_difference():
    from aa_evals.harveylab import agreement as A
    # 8 pairs: 6 agree; marginals 0.5/0.5 -> pe 0.5, po 0.75, kappa 0.5
    pairs = [(1, 1), (1, 1), (1, 1), (0, 0), (0, 0), (0, 0), (1, 0), (0, 1)]
    assert abs(A.kappa(pairs) - 0.5) < 1e-12
    assert A.kappa([(1, 1), (1, 1)]) is None and A.kappa([]) is None
    clusters = {('t1', 0): pairs[:4], ('t2', 0): pairs[4:]}
    r = A.summarize(clusters, {}, {'t1': 'x', 't2': 'x'}, {'x': 2}, set())
    assert r['n_pairs'] == 8 and r['agreement'] == 0.75 and r['qwen_yes_second_no'] == 1 == r['qwen_no_second_yes']
    assert r['second_minus_qwen']['mean'] == 0.0 and r['second_minus_qwen']['stratified'] is False
    lo, hi = r['kappa_ci95']
    assert lo <= 0.5 <= hi


def test_recover_output_prefers_whole_verifier_tar_else_artifacts(tmp_path):
    import io
    import tarfile
    from aa_evals.harveylab import grade as G
    raw = tmp_path / 'eval' / 'raw' / 'uid1'
    trial = raw / 'harbor' / 'task__x'
    (trial / 'verifier').mkdir(parents=True)
    (trial / 'artifacts' / 'workspace' / 'output').mkdir(parents=True)
    (trial / 'artifacts' / 'workspace' / 'output' / 'memo.docx').write_bytes(b'DOCX' * 100)
    (trial / 'branch-replay.json').write_text(json.dumps({'state': 'branched', 'diverged': None, 'state_risk': False}))
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:gz') as t:
        ti = tarfile.TarInfo('output/memo.docx')
        ti.size = 400
        t.addfile(ti, io.BytesIO(b'DOCX' * 100))
    whole = buf.getvalue()
    (trial / 'verifier' / 'output.tar.gz').write_bytes(whole)
    data, source, replay = G.recover_output(tmp_path, 'eval', 'uid1')
    assert source == 'final' and data == whole and replay['state'] == 'branched'
    (trial / 'verifier' / 'output.tar.gz').write_bytes(whole[:60])   # truncated (verifier timeout)
    data, source, _ = G.recover_output(tmp_path, 'eval', 'uid1')
    assert source == 'harbor-artifacts'
    with tarfile.open(fileobj=io.BytesIO(data)) as t:
        assert t.getnames() == ['output/memo.docx'] and t.extractfile('output/memo.docx').read() == b'DOCX' * 100


def test_redraw_sensitivity_bound():
    from aa_evals.harveylab import score as S
    g = lambda ap, cr: {'all_pass': ap, 'criterion_pass_rate': cr}   # noqa: E731
    rows = [{'task': f't{i}', 'attempt': 0, 'grade': g(v, v)} for i, v in enumerate([1, 1, 0, 0])]
    # t0 was killed at 100 s and redrawn (its redraw scored 1); the never-killed slots longer than 100 s are t2, t3 (0)
    killed = {('t0', 0): {'kill_sec': 100.0, 'causes': ['OwnedWorkerLost']}}
    dur = {('t0', 0): 50.0, ('t1', 0): 60.0, ('t2', 0): 300.0, ('t3', 0): 400.0}
    area = {f't{i}': 'a' for i in range(4)}
    r = S.redraw_sensitivity(rows, killed, dur, area, {'a': 4}, False)
    assert r['n'] == 1 and r['causes'] == {'OwnedWorkerLost': 1}
    ap = r['all_pass']
    assert ap['redrawn_mean'] == 1.0 and abs(ap['rest_mean'] - 1 / 3) < 1e-12
    assert ap['estimate'] == 0.5 and ap['bound'] == 0.25 and ap['shift'] == -0.25
    assert S.redraw_sensitivity(rows, {}, dur, area, {'a': 4}, False) == {'n': 0, 'share': 0.0, 'causes': {}}


def test_shared_engine_gpu_h_filters_names_and_charges_the_metered_rate(tmp_path):
    from aa_evals.harveylab import score as S
    row = lambda t, name, gen: {'t': t, 'name': name, 'url': f'http://{name}', 'job_id': name, 'gpus': 1.0,   # noqa: E731
                                'cuda_cap': '10.0', 'running': 1.0, 'waiting': 0.0, 'prompt_tokens': 0.0, 'gen_tokens': gen}
    path = tmp_path / 'meter.jsonl'
    path.write_text(''.join(json.dumps(r) + '\n' for k in range(7)   # 10-min samples (the meter skips gaps > 15 min)
                            for r in (row(1000 + 600 * k, 'a', 1000 * k / 6), row(1000 + 600 * k, 'other', 9000 * k / 6))))
    # our window starts before the meter: the metered hour's rate (1 GPU-h per 1,000 tokens on 'a') stands in
    g = S.shared_engine_gpu_h(path, {'a'}, 0, 4600, 100)
    assert abs(g['gpu_h'] - 0.1) < 1e-9 and abs(g['server_gpu_h'] - 1.0) < 1e-9 and g['server_gen_tokens'] == 1000
    assert S.shared_engine_gpu_h(path, {'missing'}, 0, 4600, 100) == {'gpu_h': None}


def test_arm_rows_counts_an_as_at_cap_slot_only_when_named(tmp_path):
    from aa_evals.harveylab import score as S
    root = tmp_path / 'runs' / 'camp-armC'
    (root / 'eval').mkdir(parents=True)
    (root / 'ops').mkdir()
    (root / 'ops' / 'campaign.json').write_text(json.dumps({'id': 'camp-armC'}))
    (root / 'eval' / 'manifest.json').write_text(json.dumps({'records': [
        {'task': 't1', 'attempt': 0, 'canonical_id': 'u1', 'resolved': True},
        {'task': 't2', 'attempt': 0, 'canonical_id': None, 'resolved': False, 'generations': [{'id': 'u2'}]}]}))
    grades = tmp_path / 'grades'
    d = grades / S.campaign_id(root)
    d.mkdir(parents=True)
    (d / 't1__a0.json').write_text(json.dumps({'uid': 'u1', 'all_pass': True}))
    (d / 't2__a0.json').write_text(json.dumps({'uid': 'u2', 'all_pass': False,
                                                'recovered': {'source': 'none', 'replay': {'state': 'branched'}}}))
    rows = {r['task']: r for r in S.arm_rows(root, grades, '', None)}
    assert rows['t1']['grade'] and rows['t2']['grade'] is None          # a 'none' recovery is not counted by default
    rows = {r['task']: r for r in S.arm_rows(root, grades, '', None, as_at_cap={'t2__a0'})}
    assert rows['t2']['grade'] is not None and rows['t2']['recovered']['graded_as_at_cap']


def test_judge_meter_rows_scope_and_window(tmp_path):
    from aa_evals.harveylab import score as S
    for name, ts in (('prod', (1, 2)), ('expF', (10, 20, 30, 40))):
        (tmp_path / f'{name}.jsonl').write_text(''.join(json.dumps({'t': t, 'gen_tokens': t}) + '\n' for t in ts))
    specs = [str(tmp_path / 'prod.jsonl'), f"super={tmp_path / 'expF.jsonl'}", f"qwen4/F={tmp_path / 'expF.jsonl'}@15:35"]
    assert [r['t'] for r in S.judge_meter_rows(specs, 'deepseek', 'F')] == [1, 2]        # unscoped
    assert [r['t'] for r in S.judge_meter_rows(specs, 'super', 'C')] == [10, 20, 30, 40]  # MODEL=
    assert [r['t'] for r in S.judge_meter_rows(specs, 'qwen4', 'F')] == [20, 30]          # MODEL/ARM= and its window
    assert [r['t'] for r in S.judge_meter_rows(specs, 'qwen4', 'C')] == [1, 2]            # no qwen4/C or qwen4= scope


def test_redraws_counts_only_slots_with_a_canonical_redraw(tmp_path):
    from aa_evals.harveylab import score as S
    (tmp_path / 'eval').mkdir()
    dead = lambda i: {'id': i, 'failure_phase': 'agent', 'infrastructure_failure': 'X', 'assigned_at': 0, 'finished_at': 60}  # noqa: E731
    ok = lambda i: {'id': i, 'failure_phase': None, 'assigned_at': 100, 'finished_at': 400}  # noqa: E731
    (tmp_path / 'eval' / 'manifest.json').write_text(json.dumps({'records': [
        {'task': 'redrawn', 'attempt': 0, 'canonical_id': 'b', 'generations': [dead('a'), ok('b')]},
        {'task': 'cut', 'attempt': 0, 'canonical_id': None, 'generations': [dead('c')]}]}))
    killed, dur = S.redraws(tmp_path)
    assert set(killed) == {('redrawn', 0)} and killed['redrawn', 0]['kill_sec'] == 60 and dur == {('redrawn', 0): 300}
