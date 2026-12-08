"""Offline tests: PYTHONPATH=. python3 -m pytest -q aa_evals/paperbench (no judge server needed)."""
import asyncio
import io
import json
import tarfile
from pathlib import Path

import pytest

from aa_evals.paperbench import grade, judge as J, official, rubric, tasks

RAW = official.RAW
needs_raw = pytest.mark.skipif(not RAW.exists(), reason='PaperBench raw checkout not mounted')


class CharTok:
    """1 token per character: makes the token budgets easy to reason about."""
    def encode(self, text):
        return [ord(c) for c in text]

    def decode(self, ids):
        return ''.join(chr(i) for i in ids)


@needs_raw
def test_official_templates_current():
    assert official.check() == []
    assert 'ONE specific criterion' in official.constants().build_judge_task_prompt(True)
    assert 'reproduce.sh' not in official.constants().build_judge_task_prompt(True)
    assert official.task_category_questions()['Code Development'].startswith('Does the code in the submission')


def tree():
    return rubric.Node.from_dict({'id': 'A', 'requirements': 'root', 'weight': 1, 'sub_tasks': [
        {'id': 'B', 'requirements': 'b', 'weight': 3, 'sub_tasks': [
            {'id': 'D', 'requirements': 'd', 'weight': 1, 'sub_tasks': [], 'task_category': 'Code Development'},
            {'id': 'E', 'requirements': 'e', 'weight': 1, 'sub_tasks': [], 'task_category': 'Result Analysis'}]},
        {'id': 'C', 'requirements': 'c', 'weight': 1, 'sub_tasks': [
            {'id': 'F', 'requirements': 'f', 'weight': 2, 'sub_tasks': [], 'task_category': 'Code Development'},
            {'id': 'G', 'requirements': 'g', 'weight': 1, 'sub_tasks': [], 'task_category': 'Code Development'}]},
        {'id': 'H', 'requirements': 'h', 'weight': 5, 'sub_tasks': [
            {'id': 'I', 'requirements': 'i', 'weight': 1, 'sub_tasks': [], 'task_category': 'Code Execution'}]}]})


def test_code_only_prior_nodes_and_aggregate():
    t = rubric.code_only(tree())
    assert [l.id for l in t.leaves()] == ['D', 'F', 'G']
    assert [n.id for n in t.sub_tasks] == ['B', 'C']          # H had no Code Development leaf
    g = t.sub_tasks[1].sub_tasks[1]
    assert [n.id for n in g.get_prior_nodes(t)] == ['A', 'B', 'C', 'F']
    assert [n.id for n in g.get_prior_nodes(t, 2)] == ['C', 'F']
    out = rubric.aggregate(t, {'D': {'score': 1, 'valid_score': True}, 'F': {'score': 0, 'valid_score': True},
                                'G': {'score': 1, 'valid_score': True}})
    # B = 1.0 (weight 3), C = (0*2 + 1*1)/3 (weight 1) -> (3 + 1/3) / 4
    assert abs(out['score'] - (3 + 1 / 3) / 4) < 1e-12


@needs_raw
def test_real_rubrics_code_dev_counts():
    total = sum(len(rubric.code_only(rubric.Node.load(RAW / 'data/papers' / p / 'rubric.json')).leaves())
                for p in tasks.split_papers(RAW, 'all'))
    assert total == 3671


def test_whitelist_tree_and_depth(tmp_path):
    s = tmp_path / 'sub'
    for f in ['README.md', 'src/model.py', 'src/data/x.bin', '.git/config', 'venv/lib/a.py', 'a/b/c/d/e/deep.py',
              'my.github/x.py', 'results.csv']:
        (s / f).parent.mkdir(parents=True, exist_ok=True)
        (s / f).write_text('x')
    files = [p.relative_to(s).as_posix() for p in J.whitelisted_files(s)]
    assert files == ['README.md', 'a/b/c/d/e/deep.py', 'src/model.py']   # .github substring and venv skipped
    files4 = [p.relative_to(s).as_posix() for p in J.whitelisted_files(s, 4)]
    assert 'a/b/c/d/e/deep.py' not in files4
    t = J.tree_structure([Path(f) for f in files])
    assert t.splitlines()[0] == '├── README.md' and '└── model.py' in t


def stub_chat(log, grade_text='# Score\n1', rank_text='src/model.py\nREADME.md\nmissing.py'):
    async def chat(body, key):
        log.append((body, key))
        sys = body['messages'][0]['content']
        if sys.startswith('You are judging an attempt'):        # FILE_RANKING_PROMPT
            text = rank_text
        elif sys.startswith('You are given a response output'):  # parse
            assert body['response_format']['type'] == 'json_schema'
            text = json.dumps({'valid_score': True, 'score': 1 if body['messages'][1]['content'].endswith('1') else 0,
                               'explanation': 'ok'})
        else:
            text = grade_text
        return {'choices': [{'message': {'content': text}, 'finish_reason': 'stop'}],
                'usage': {'prompt_tokens': 10, 'completion_tokens': 2}}
    return chat


def fake_paper(tmp_path, judge_addendum=True):
    p = tmp_path / 'papers' / 'toy'
    p.mkdir(parents=True)
    (p / 'paper.md').write_text('# Toy paper\n' + 'text ' * 50)
    (p / 'addendum.md').write_text('addendum text')
    if judge_addendum:
        (p / 'judge.addendum.md').write_text('judge only')
    (p / 'rubric.json').write_text(json.dumps({'id': 'r', 'requirements': 'root', 'weight': 1, 'sub_tasks': [
        {'id': 'l1', 'requirements': 'implement model', 'weight': 2, 'sub_tasks': [], 'task_category': 'Code Development'},
        {'id': 'l2', 'requirements': 'run it', 'weight': 1, 'sub_tasks': [], 'task_category': 'Code Execution'},
        {'id': 'l3', 'requirements': 'implement data', 'weight': 1, 'sub_tasks': [], 'task_category': 'Code Development'}]}))
    s = tmp_path / 'sub'
    (s / 'src').mkdir(parents=True)
    (s / 'src' / 'model.py').write_text('import torch\nclass M: pass\n')
    (s / 'README.md').write_text('readme')
    return p, s


def make_judge(p, s, chat, n_ctx=100_000):
    return J.CodeDevJudge(paper_dir=p, submission=s, chat=chat, tok=CharTok(), n_ctx=n_ctx,
                          body={'max_tokens': 32768, 'temperature': 1.0}, parse_body={'max_tokens': 4096}, key='toy')


def test_judge_end_to_end_messages(tmp_path):
    p, s = fake_paper(tmp_path)
    log = []
    out = asyncio.run(make_judge(p, s, stub_chat(log)).judge())
    assert out['num_leaf_nodes'] == 2 and out['score'] == 1.0 and out['num_invalid_leaf_nodes'] == 0
    ranks = [b for b, k in log if b['messages'][0]['content'].startswith('You are judging an attempt')]
    grades = [b for b, k in log if b['messages'][0]['content'].startswith("You are judging a candidate")]
    assert len(ranks) == 2 and len(grades) == 2 and all(k == 'toy' for _, k in log)
    m = grades[0]['messages']
    assert [x['role'] for x in m] == ['system'] + ['user'] * 5
    assert m[2]['content'].endswith('<addendum>\naddendum text\njudge only\n</addendum>')
    assert '<FILE:src/model.py>\nimport torch' in m[3]['content'] and '<FILE:README.md>' in m[3]['content']
    assert 'The criterion you are grading is of type Code Development - Does the code' in m[4]['content']
    assert ' -> root\n' in m[4]['content']
    assert m[5]['content'] == official.constants().GRADING_PROMPT(continuous=False)


def test_judge_unparseable_scores_zero_invalid(tmp_path):
    p, s = fake_paper(tmp_path, judge_addendum=False)

    async def chat(body, key):
        sys = body['messages'][0]['content']
        text = 'src/model.py' if sys.startswith('You are judging an attempt') else (
            'not json' if sys.startswith('You are given') else '# Score\nunclear')
        return {'choices': [{'message': {'content': text}}]}
    jd = make_judge(p, s, chat)
    out = asyncio.run(jd.judge())
    assert out['score'] == 0.0 and out['num_invalid_leaf_nodes'] == 2 and not out['judge_output_valid']
    assert jd.joined_addendum == 'addendum text'


def test_judge_infra_error_propagates(tmp_path):
    p, s = fake_paper(tmp_path)

    async def chat(body, key):
        raise J.JudgeInfraError('pool down')
    with pytest.raises(J.JudgeInfraError):
        asyncio.run(make_judge(p, s, chat).judge())


def test_file_budget_truncation(tmp_path):
    p, s = fake_paper(tmp_path)
    (s / 'src' / 'model.py').write_text('line\n' * 5000)
    log = []
    jd = make_judge(p, s, stub_chat(log), n_ctx=len((p / 'paper.md').read_text()) + J.BUFFER_TOKENS + 2000 + 300)
    asyncio.run(jd.judge())
    files_msg = next(b for b, _ in log if b['messages'][0]['content'].startswith('You are judging a candidate'))
    body = files_msg['messages'][3]['content']
    inner = body.split('<files>\n', 1)[1].rsplit('\n</files>', 1)[0]
    assert len(inner) <= 300 and inner.endswith('line')   # cut in token space, then to the last full line


def test_unpack_filters_unsafe_members(tmp_path):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:gz') as t:
        for name, data in [('./ok.py', b'x'), ('../evil.py', b'y'), ('/abs.py', b'z')]:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
        link = tarfile.TarInfo('./link.py')
        link.type = tarfile.SYMTYPE
        link.linkname = '/etc/passwd'
        t.addfile(link)
    n = grade.unpack(buf.getvalue(), tmp_path / 'sub')
    assert (tmp_path / 'sub' / 'ok.py').exists() and not (tmp_path / 'evil.py').exists()
    assert not (tmp_path / 'sub' / 'link.py').exists()
    assert n >= 1


def test_paper_id_of():
    assert grade.paper_id_of('pbtest-lca-on-the-line') == 'lca-on-the-line'
    assert grade.paper_id_of('pbdev-self-expansion') == 'self-expansion'


# ------------------------------------------------------------------ score + meter
from aa_evals.paperbench import meter, score  # noqa: E402


def test_fixed_task_and_paper_bootstrap():
    papers = {'a': [0.2, 0.4], 'b': [0.6, 0.6, 0.9]}
    out = score.fixed_task(papers)
    assert abs(out['mean'] - (0.3 + 0.7) / 2) < 1e-12
    se = (0.02 / 2 + 0.03 / 3) ** 0.5 / 2      # s2: a 0.02, b 0.03
    assert abs(out['se_fixed_task'] - se) < 1e-12
    lo, hi = out['ci95_attempt_bootstrap']
    assert lo <= out['mean'] <= hi
    assert score.paper_bootstrap({'a': [0.1]}) is None


def test_arm_rows_shared_takes_arm_f_grade(tmp_path):
    def camp(name, records):
        root = tmp_path / name
        (root / 'ops').mkdir(parents=True)
        (root / 'eval').mkdir()
        (root / 'ops' / 'campaign.json').write_text(json.dumps({'id': name}))
        (root / 'eval' / 'manifest.json').write_text(json.dumps({'attempts_per_task': 1, 'records': records}))
        return root
    f = camp('F', [{'task': 't', 'attempt': 0, 'canonical_id': 'uF', 'resolved': True}])
    c = camp('C', [{'task': 't', 'attempt': 0, 'canonical_id': 'uF', 'resolved': True, 'shared_from': 'F'},
                   {'task': 'u', 'attempt': 0, 'canonical_id': 'uC', 'resolved': True}])
    g = tmp_path / 'grades'
    for cid, task, uid, s in (('F', 't', 'uF', 0.5), ('C', 'u', 'uC', 0.25), ('C', 't', 'stale', 0.9)):
        (g / cid / 'pass0').mkdir(parents=True, exist_ok=True)
        (g / cid / 'pass0' / f'{task}__a0.json').write_text(json.dumps({'uid': uid, 'score': s}))
    rows = score.arm_rows(c, g, 0, source_root=f)
    assert [(r['task'], r['shared'], r['score']) for r in rows] == [('t', True, 0.5), ('u', False, 0.25)]
    d = score.paired_diff(score.arm_rows(f, g, 0), rows)
    assert d['pairs'] == 1 and d['mean'] == 0.0


def test_meter_gpu_hours_share_and_restart():
    rows = [{'t': 0, 'url': 'u', 'job_id': 'j', 'gpus': 4, 'cuda_cap': '10.0', 'gen_tokens': 0},
            {'t': 450, 'url': 'u', 'job_id': 'j', 'gpus': 4, 'cuda_cap': '10.0', 'gen_tokens': 1000},
            {'t': 1500, 'url': 'u', 'job_id': 'j', 'gpus': 4, 'cuda_cap': '10.0', 'gen_tokens': 10},    # restart
            {'t': 1600, 'url': 'u', 'job_id': 'j', 'gpus': 4, 'cuda_cap': '10.0', 'error': 'x'},
            {'t': 9000, 'url': 'u', 'job_id': 'j', 'gpus': 4, 'cuda_cap': '10.0', 'gen_tokens': 50}]    # meter gap
    out = meter.gpu_hours(rows, our_gen_tokens=250)
    assert out['server_gpu_h'] == 0.5 and out['server_gen_tokens'] == 1000      # only the first 15-min interval
    assert abs(out['gpu_h'] - 0.125) < 1e-12 and out['by_type'] == {'B200': 0.125}


def _leaves(spec):
    from aa_evals.paperbench.rubric import Node
    out = []
    for cat, n in spec.items():
        out += [Node(id=f'{cat}-{i}', requirements='r', weight=1, task_category='Code Development',
                     finegrained_task_category=cat) for i in range(n)]
    return out


def test_sample_stratified_allocation_and_probs():
    from aa_evals.paperbench.sample import stratified
    leaves = _leaves({'A': 50, 'B': 30, 'C': 15, 'D': 5})
    s = stratified(leaves, 20, 'seed:paper:0')
    assert len(s) == 20
    by = {}
    for lid, p in s.items():
        by.setdefault(lid.split('-')[0], []).append(p)
    assert set(by) == {'A', 'B', 'C', 'D'}            # every category represented
    assert sum(len(v) for v in by.values()) == 20
    for cat, ps in by.items():                         # inclusion prob = taken / category size
        size = {'A': 50, 'B': 30, 'C': 15, 'D': 5}[cat]
        assert all(abs(p - len(ps) / size) < 1e-12 for p in ps)
    assert len(by['A']) > len(by['B']) > len(by['D'])  # proportional


def test_sample_deterministic_and_attempt_specific():
    from aa_evals.paperbench.sample import stratified
    leaves = _leaves({'A': 40, 'B': 40})
    assert stratified(leaves, 20, 'k:p:0') == stratified(leaves, 20, 'k:p:0')
    assert set(stratified(leaves, 20, 'k:p:0')) != set(stratified(leaves, 20, 'k:p:1'))


def test_sample_small_paper_whole():
    from aa_evals.paperbench.sample import stratified
    leaves = _leaves({'A': 10, 'B': 5})
    s = stratified(leaves, 20, 'k:p:0')
    assert len(s) == 15 and set(s.values()) == {1.0}


def test_sample_real_rubric_counts():
    from aa_evals.paperbench.sample import build
    s = build(['pbtest-mechanistic-understanding', 'pbtest-fre'], 2, 20, 7)
    assert set(s['sets']) == {f'{t}__a{a}' for t in ('pbtest-mechanistic-understanding', 'pbtest-fre') for a in (0, 1)}
    assert all(len(v['leaves']) == 20 for v in s['sets'].values())
    assert s['sets']['pbtest-fre__a0']['n_leaves'] == 306


def test_judge_only_leaves_and_parse_chat(tmp_path):
    p, s = fake_paper(tmp_path)
    log, plog = [], []
    jd = make_judge(p, s, stub_chat(log))
    jd.only_leaves = frozenset({'l3'})
    jd.parse_chat = stub_chat(plog)
    out = asyncio.run(jd.judge())
    assert out['leaf_sample'] and out['score'] is None and out['num_graded_leaves'] == 1 and out['num_leaf_nodes'] == 2
    assert [r['leaf'] for r in jd.records] == ['l3']
    assert all(not b['messages'][0]['content'].startswith('You are given a response output') for b, _ in log)
    assert len(plog) == 1 and plog[0][0]['messages'][0]['content'].startswith('You are given a response output')
    jd2 = make_judge(p, s, stub_chat([]))
    jd2.only_leaves = frozenset({'l2'})       # a Code Execution leaf is not in the Code-Dev tree
    with pytest.raises(ValueError):
        asyncio.run(jd2.judge())


def test_agree_effective_weights_and_ht():
    from aa_evals.paperbench.agree import effective_weights
    from aa_evals.paperbench.rubric import Node, aggregate
    t = Node.from_dict({'id': 'r', 'requirements': '', 'weight': 1, 'sub_tasks': [
        {'id': 'a', 'requirements': '', 'weight': 3, 'sub_tasks': [
            {'id': 'a1', 'requirements': '', 'weight': 1, 'sub_tasks': []},
            {'id': 'a2', 'requirements': '', 'weight': 1, 'sub_tasks': []}]},
        {'id': 'b', 'requirements': '', 'weight': 1, 'sub_tasks': []}]})
    w = effective_weights(t)
    assert abs(sum(w.values()) - 1) < 1e-12 and abs(w['a1'] - 0.375) < 1e-12 and abs(w['b'] - 0.25) < 1e-12
    grades = {'a1': {'score': 1, 'valid_score': True}, 'a2': {'score': 0, 'valid_score': True},
              'b': {'score': 1, 'valid_score': True}}
    assert abs(aggregate(t, grades)['score'] - sum(w[k] * g['score'] for k, g in grades.items())) < 1e-12


def test_agree_kappa():
    from aa_evals.paperbench.agree import kappa
    k = kappa([(1, 1)] * 40 + [(0, 0)] * 40 + [(1, 0)] * 10 + [(0, 1)] * 10)
    assert abs(k['agreement'] - 0.8) < 1e-12 and abs(k['kappa'] - 0.6) < 1e-12
    assert k['qwen_only'] == 10 and k['ds_only'] == 10
    assert kappa([])['kappa'] is None


def test_grade_progress_line_sample_and_full():
    from aa_evals.paperbench.grade import progress_line
    tok = {'calls': 3, 'prompt': 10, 'completion': 2}
    full = progress_line('t__a0', {'score': 0.5, 'num_leaf_nodes': 4, 'num_invalid_leaf_nodes': 0}, tok, 1.0)
    assert 'score 0.5000 leaves 4' in full
    samp = progress_line('t__a0', {'score': None, 'num_leaf_nodes': 40, 'num_graded_leaves': 20,
                                   'num_invalid_leaf_nodes': 1}, tok, 1.0)
    assert 'score sample leaves 20 invalid 1' in samp


def test_score_slot_flags_new_and_old_reports():
    from aa_evals.paperbench.score import slot_flags, report_slots
    new = {'rows': {'headline': {}}, 'slots': [
        {'task': 't', 'attempt': 0, 'valid': True, 'state_risk': False},
        {'task': 't', 'attempt': 1, 'valid': True, 'state_risk': True},
        {'task': 't', 'attempt': 2, 'valid': False, 'state_risk': False},
        {'task': 't', 'attempt': 3, 'valid': True, 'state_risk': False, 'state_risk_at_replay': True}]}   # #745
    f = slot_flags(new)
    assert f[('t', 0)] == {'valid': True, 'state_risk': False, 'state_risk_at_replay': False, 'invalid_cause': None}
    assert f[('t', 1)]['state_risk'] and f[('t', 1)]['state_risk_at_replay'] and not f[('t', 2)]['valid']
    assert not f[('t', 3)]['state_risk'] and f[('t', 3)]['state_risk_at_replay']   # reclassified: headline again
    old = {'rows': [{'task': 't', 'attempt': 0, 'shared': True, 'branched': False, 'replay_state': None},
                    {'task': 't', 'attempt': 1, 'shared': False, 'branched': True, 'replay_state': 'branched'},
                    {'task': 't', 'attempt': 2, 'shared': False, 'branched': True, 'replay_state': 'diverged'}]}
    g = slot_flags(old)
    assert [g[('t', a)]['valid'] for a in range(3)] == [True, True, False]
    assert report_slots(None) == [] and len(report_slots(new)) == 4


def test_agree_tree_leaves_fallback():
    from aa_evals.paperbench.agree import tree_leaves
    res = {'graded_tree': {'id': 'r', 'score': 0.5, 'sub_tasks': [
        {'id': 'a', 'score': '1.0', 'explanation': 'ok', 'sub_tasks': []},
        {'id': 'b', 'score': 0.5, 'sub_tasks': [{'id': 'c', 'score': 0.0, 'explanation': 'no', 'sub_tasks': []}]}]}}
    got = tree_leaves(res)
    assert set(got) == {'a', 'c'} and got['a']['score'] == 1.0 and got['c']['explanation'] == 'no'
    assert tree_leaves(None) == {}


def test_atomic_write_reads_back(tmp_path):
    from aa_evals.paperbench.grade import atomic_write
    p = tmp_path / 'x.json'
    atomic_write(p, b'{"a": 1}')
    assert p.read_bytes() == b'{"a": 1}' and not list(tmp_path.glob('*.tmp*'))


def test_grade_per_member_semaphore_no_head_of_line():
    import asyncio
    from aa_evals.paperbench.grade import Both

    async def run():
        glob, hot, idle = asyncio.Semaphore(4), asyncio.Semaphore(2), asyncio.Semaphore(2)
        release = asyncio.Event()
        done = []

        async def leaf(sem, name):
            async with Both(sem, glob):
                if name.startswith('hot'):
                    await release.wait()      # queued at a congested member
                done.append(name)

        hot_tasks = [asyncio.create_task(leaf(hot, f'hot{i}')) for i in range(10)]
        await asyncio.sleep(0)
        idle_tasks = [asyncio.create_task(leaf(idle, f'idle{i}')) for i in range(3)]
        await asyncio.wait_for(asyncio.gather(*idle_tasks), 1.0)   # idle member's leaves run despite 10 hot ones
        assert sum(n.startswith('idle') for n in done) == 3 and glob._value >= 0
        release.set()
        await asyncio.gather(*hot_tasks)
        assert len(done) == 13 and glob._value == 4 and hot._value == 2 and idle._value == 2

    asyncio.run(run())


def test_score_supplement_merge_remap_and_retest(tmp_path):
    def camp(name, records):
        root = tmp_path / name
        (root / 'ops').mkdir(parents=True)
        (root / 'eval').mkdir()
        (root / 'ops' / 'campaign.json').write_text(json.dumps({'id': name}))
        (root / 'eval' / 'manifest.json').write_text(json.dumps({'attempts_per_task': 2, 'records': records}))
        return root
    prod = camp('P', [{'task': 'p', 'attempt': 0, 'canonical_id': 'u0'},
                      {'task': 'p', 'attempt': 1, 'canonical_id': None}])      # terminal infra gap
    gap = camp('G', [{'task': 'p', 'attempt': 0, 'canonical_id': 'g0'}])      # re-run of p a1
    rc = camp('R', [{'task': 'r', 'attempt': 0, 'canonical_id': 'r0'}])       # a task production lacks
    g = tmp_path / 'grades'
    for cid, task, att, uid, s in (('P', 'p', 0, 'u0', 0.5), ('G', 'p', 0, 'g0', 0.25), ('R', 'r', 0, 'r0', 1.0)):
        for ps, sc in ((0, s), (1, s / 2)):
            (g / cid / f'pass{ps}').mkdir(parents=True, exist_ok=True)
            (g / cid / f'pass{ps}' / f'{task}__a{att}.json').write_text(json.dumps({'uid': uid, 'score': sc}))
    _, _, _, amap = score.parse_supplement(f'ds:{gap}:{gap}:p=0>1')
    assert amap == {('p', 0): 1}
    rows = score.merge_rows(score.arm_rows(prod, g, 0), score.remap(score.arm_rows(gap, g, 0), amap), 'F')
    rows = score.merge_rows(rows, score.remap(score.arm_rows(rc, g, 0), {}), 'F')
    assert [(r['task'], r['attempt'], r['uid'], r['score']) for r in rows] == [
        ('p', 0, 'u0', 0.5), ('p', 1, 'g0', 0.25), ('r', 0, 'r0', 1.0)]
    # retest reads each row's own campaign and attempt index
    pairs = score.retest(rows, g, 'P', 1)
    assert sorted(b for _, _, b in pairs) == [0.125, 0.25, 0.5]
    with pytest.raises(ValueError):   # a slot canonical in both is never silently chosen
        score.merge_rows(rows, score.remap(score.arm_rows(gap, g, 0), {}), 'F')


def test_score_server_log_rows_and_window(tmp_path, monkeypatch):
    reg = tmp_path / 'reg'
    (reg / 's').mkdir(parents=True)
    (reg / 's' / 'job.json').write_text(json.dumps({'job_id': '9.0', 'gpus': 1, 'cuda_cap': '10.0'}))
    (reg / 's' / 'prompt-sources.9.0.jsonl').write_text(''.join(
        json.dumps({'time': t, 'generation_tokens': g}) + '\n' for t, g in ((0, 0), (300, 1000), (600, 3000))))
    monkeypatch.setattr(score, 'REGISTRY', reg)
    monkeypatch.setattr(score, 'SERVER_INFO', tmp_path / 'servers.json')
    rows = score.server_log_rows(['s'])
    assert [(r['t'], r['gen_tokens'], r['job_id']) for r in rows] == [(0, 0, '9.0'), (300, 1000, '9.0'), (600, 3000, '9.0')]
    out = score.meter.gpu_hours(rows, 1500, 300, 600)    # window: one interval, 2,000 tokens, 300 s on 1 GPU
    assert out['share'] == 0.75 and abs(out['gpu_h'] - 0.75 * 300 / 3600) < 1e-12
    root = tmp_path / 'camp'
    for n, (s0, e0) in enumerate(((100.0, 400.0), (50.0, None))):
        d = root / 'eval' / 'raw' / f'a{n}'
        d.mkdir(parents=True)
        (d / 'worker-start.json').write_text(json.dumps({'time': s0}))
        if e0:
            (d / 'worker-result.json').write_text(json.dumps({'finished_at': e0}))
    assert score.campaign_window([root]) == (50.0, 400.0)


def test_score_censoring_redrawn_after_kill(tmp_path):
    root = tmp_path / 'F'
    (root / 'eval').mkdir(parents=True)
    def gen(uid, retry, t0, t1, **kw):
        return {'id': uid, 'retry': retry, 'assigned_at': t0, 'finished_at': t1, **kw}
    recs = [
        {'task': 'p', 'attempt': 0, 'canonical_id': 'k1', 'generations': [   # killed at 100 s, redrawn
            gen('k0', 0, 0, 100, infrastructure_failure='OwnedWorkerLost', interrupted=True), gen('k1', 1, 200, 250)]},
        {'task': 'p', 'attempt': 1, 'canonical_id': 'a', 'generations': [gen('a', 0, 0, 500)]},    # long
        {'task': 'p', 'attempt': 2, 'canonical_id': 'b', 'generations': [gen('b', 0, 0, 50)]},     # short
        {'task': 'q', 'attempt': 0, 'canonical_id': 'q1', 'generations': [                         # pre-agent
            gen('q0', 0, 0, 30, exception_type='PreAgentFailure/NoModelRequest', model_requests=False),
            gen('q1', 1, 40, 900)]},
    ]
    (root / 'eval' / 'manifest.json').write_text(json.dumps({'records': recs}))
    rows = [{'task': 'p', 'attempt': 0, 'score': 0.1}, {'task': 'p', 'attempt': 1, 'score': 0.9},
            {'task': 'p', 'attempt': 2, 'score': 0.2}, {'task': 'q', 'attempt': 0, 'score': 0.5}]
    red = score.redraws(root)
    assert [(x['task'], x['kind']) for x in red] == [('p', 'killed_mid_run'), ('q', 'pre_agent')]
    out = score.censoring(rows, red, score.draw_seconds(root))
    assert out['redrawn_after_kill'] == 1 and out['pre_agent_retries'] == 1
    assert out['redrawn_mean'] == 0.1
    # bound: p a0 scores like p's completed draws longer than 100 s (only a1: 0.9). p mean 0.4 -> 2/3; row (p, q) mean
    # 0.45 -> (2/3 + 0.5) / 2
    assert abs(out['bound_pp'] - 100 * ((2 / 3 + 0.5) / 2 - 0.45)) < 1e-9
    assert score.censoring(rows, [x for x in red if x['kind'] == 'pre_agent'], {})['redrawn_after_kill'] == 0


def test_judge_resume_skips_done_leaves_and_reports_new(tmp_path):
    p, s = fake_paper(tmp_path)
    log, seen = [], []
    done = {'l1': {'leaf': 'l1', 'requirements': 'implement model', 'score': 0, 'valid_score': True,
                   'explanation': 'from an earlier run'}}
    jd = make_judge(p, s, stub_chat(log))
    jd.done, jd.on_leaf = done, seen.append
    out = asyncio.run(jd.judge())
    grades = [b for b, k in log if b['messages'][0]['content'].startswith("You are judging a candidate")]
    assert len(grades) == 1                                  # only l3 called the judge
    assert [r['leaf'] for r in seen] == ['l3']               # only the new leaf goes to the resume file
    assert out['num_leaf_nodes'] == 2 and out['score'] == 1 / 3   # l1 (weight 2) kept its earlier 0


def test_grade_partial_file_roundtrip(tmp_path):
    from aa_evals.paperbench.grade import append_partial, read_partial
    path = tmp_path / '.partial' / 'p__a0.jsonl'
    append_partial(path, 'u1', {'leaf': 'a', 'score': 1})
    append_partial(path, 'u2', {'leaf': 'b', 'score': 1})      # another generation of the slot: ignored
    with open(path, 'a') as f:
        f.write('{"uid": "u1", "rec": {"leaf": "c", "sco')    # a line cut by a crash
    assert read_partial(path, 'u1') == {'a': {'leaf': 'a', 'score': 1}}
    assert read_partial(tmp_path / 'missing.jsonl', 'u1') == {}


def test_agree_campaign_spec_and_relabel():
    from aa_evals.paperbench.agree import parse_campaign, relabel
    assert parse_campaign('deepseek:/r/x-F') == ('deepseek', '/r/x-F', {})
    m, root, amap = parse_campaign('deepseek:/r/gap-F:pbtest-pinn=0>1')
    assert (m, root, amap) == ('deepseek', '/r/gap-F', {('pbtest-pinn', 0): 1})
    rows = [{'name': 'pbtest-pinn__a0', 'attempt': 0}, {'name': 'pbtest-test-time-model-adaptation__a0', 'attempt': 0}]
    out = relabel(rows, amap)
    assert out[0] == {'name': 'pbtest-pinn__a0', 'attempt': 1, 'source_attempt': 0} and out[1] == rows[1]


def test_score_invalid_cause():
    from aa_evals.paperbench.score import slot_flags
    rep = {'rows': {'headline': {}}, 'slots': [
        {'task': 't', 'attempt': 0, 'valid': False, 'branched': True, 'replay_state': 'diverged'},
        {'task': 't', 'attempt': 1, 'valid': False, 'branched': True, 'replay_state': 'replaying'},   # guard failed
        {'task': 't', 'attempt': 2, 'valid': False, 'branched': False, 'upstream_invalid': 'arm F outcome unreadable'},
        {'task': 'u', 'attempt': 0, 'valid': True, 'branched': True, 'replay_state': 'branched'}]}
    f = slot_flags(rep)
    assert [f[('t', a)]['invalid_cause'] for a in range(3)] == ['diverged', 'ended_in_replay', 'upstream']
    assert f[('u', 0)]['invalid_cause'] is None


def test_score_upstream_gaps(tmp_path):
    import json
    from aa_evals.paperbench.score import record_damage, upstream_gaps
    rec = tmp_path / 'eval' / 'branch' / 't__a1'
    rec.mkdir(parents=True)
    (rec / 'responses.bin').write_bytes(b'')
    (rec / 'messages.jsonl').write_text(json.dumps({'sha': 'a', 'message': {}}) + '\n')
    (rec / 'exchanges.jsonl').write_text(json.dumps({'i': 0, 'messages': ['a', 'b']}) + '\n')   # 'b' lost
    dmg = record_damage(tmp_path, 't', 1)
    assert dmg['missing_message_shas'] == 1 and dmg['first_damaged'] == 0
    assert record_damage(tmp_path, 't', 2) is None
    flags = {('t', 1): {'valid': False, 'invalid_cause': 'ended_in_replay', 'record_damage': dmg, 'source': 'c'},
             ('t', 2): {'valid': False, 'invalid_cause': 'ended_in_replay', 'record_damage': None},
             ('t', 0): {'valid': False, 'invalid_cause': 'diverged'}, ('u', 0): {'valid': True, 'invalid_cause': None}}
    gaps = upstream_gaps(flags)
    assert [(g['task'], g['attempt']) for g in gaps] == [('t', 1)] and gaps[0]['source'] == 'c'


def test_score_contrast_by_paper():
    from aa_evals.paperbench.score import contrast
    a = {'model': 'm6', 'arm': 'F', 'per_paper': {'p': {'scores': [0.1, 0.2, 0.3]}, 'q': {'scores': [0.5, 0.5, 0.5]},
                                                  'only_a': {'scores': [1.0]}}}
    b = {'model': 'm2', 'arm': 'F', 'per_paper': {'p': {'scores': [0.3, 0.4, 0.5]}, 'q': {'scores': [0.4, 0.4, 0.4]}}}
    c = contrast(a, b)
    assert c['papers'] == 2 and abs(c['mean'] - (0.2 - 0.1) / 2) < 1e-9
    assert c['papers_b_better'] == 1 and c['papers_a_better'] == 1
    assert c['ci95_fixed_task'][0] < c['mean'] < c['ci95_fixed_task'][1] and c['a'] == 'm6 F'


def test_score_infra_cut_with_f_only_supplement(tmp_path, monkeypatch):
    """12-06 Mochi rows: a production slot whose draw a Lustre EIO killed (synth kept it as the agent's outcome) leaves
    the headline and an F-only supplement's re-run fills it (TASK=0>2); it counts as redrawn_after_kill."""
    import argparse
    import json
    from aa_evals.paperbench import score
    monkeypatch.setattr(score, 'judge_gpu_h', lambda grades, tokens: {'gpu_h': None})

    def campaign(name, records):
        root = tmp_path / name
        (root / 'ops').mkdir(parents=True)
        (root / 'eval').mkdir()
        (root / 'ops' / 'campaign.json').write_text(json.dumps({'id': name}))
        man = {'attempts_per_task': 3 if name == 'prod' else 1, 'tasks': ['p'], 'records': [
            {'task': t, 'attempt': a, 'canonical_id': f'{name}-{t}-{a}', 'resolved': True,
             'generations': [{'id': f'{name}-{t}-{a}', 'retry': 0, 'assigned_at': 0, 'finished_at': secs}]}
            for t, a, secs in records]}
        (root / 'eval' / 'manifest.json').write_text(json.dumps(man))
        return root

    grades = tmp_path / 'grades'
    def grade(camp, task, att, s):
        d = grades / camp / 'pass0'
        d.mkdir(parents=True, exist_ok=True)
        (d / f'{task}__a{att}.json').write_text(json.dumps({'uid': f'{camp}-{task}-{att}', 'score': s}))
    prod = campaign('prod', [('p', 0, 3000), ('p', 1, 3000), ('p', 2, 120)])
    supp = campaign('supp', [('p', 0, 3100)])
    for att, s in ((0, 0.6), (1, 0.8), (2, 0.0)):   # a2: killed after 2 min, graded 0 on an empty submission
        grade('prod', 'p', att, s)
    grade('supp', 'p', 0, 0.7)
    a = argparse.Namespace(grades=str(grades), pass_index=0, retest_pass=None, ds_meter=None, server_logs={},
                           supplements=[score.parse_supplement(f'm6:{supp}::p=0>2')],
                           infra_cuts=score.parse_infra_cut('m6:p=2'))
    row, = score.score_pair('m6', prod, None, a, {})
    assert row['per_paper']['p']['scores'] == [0.6, 0.8, 0.7] and abs(row['score'] - 0.7) < 1e-9
    cens = row['censoring']
    assert cens['redrawn_after_kill'] == 1 and cens['slots'][0]['cut_score'] == 0.0
    assert cens['slots'][0]['killed_after_s'] == 120 and row['run_ids'] == ['prod', 'supp']
    assert row['graded_without_canonical'] == []
    # without the supplement the cut slot is an ungraded gap, never a 0
    a.supplements = []
    row, = score.score_pair('m6', prod, None, a, {})
    assert row['per_paper']['p']['scores'] == [0.6, 0.8] and not row['complete']
