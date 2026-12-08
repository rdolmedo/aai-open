"""Grade ev2 IMO-AnswerBench attempts: the paper's A.5 AnswerAutoGrader prompt with Marin #11764's hedged-answer rule
(answer_grader_prompt.txt, byte-identical to Marin's template), judged by the shared Qwen3.8-27B pool at the pinned
medium arm (user decision 12-04: `qwen38-27b-medium-pin`, tbshared/judge_pool).

Candidate = the attempt's final content only (Marin's `final_only`; gen_flat.final_content: phase 1's content, or the
chosen finishing attempt's last assistant content); never the reasoning. An empty candidate is Incorrect without a
judge call (the prompt's "No Answers" rule). Verdict = the last \\boxed{Correct|Incorrect} (any case) after removing
<think>/<thinking> blocks. A reply without a verdict is re-asked up to 3 times; then the row is a judge error
(reported, excluded from the score, never scored 0).

Each attempt is graded as chosen (the protocol's answer). For a cut attempt whose chosen finishing attempt is not the
first, the first finishing attempt's answer is graded too (kind 'first': the D4 sensitivity, first-attempt-only).

Output: RUN/grades_ab.jsonl {id, rid, k, kind, correct (true/false/null), empty, verdict_text, usage}; resumable.

Second judge (user decision 12-04): `--judge ds` grades the same candidates with the same prompt on DeepSeek V4.1 Flash
through the shared DS judge arm (tbshared.ds_judge_pool.DsJudgePool, #727; ds pool, lowest 'backfill' tier), effort max as for
ProofBench; output RUN/grades_ab_ds.jsonl. Qwen3.8 stays the headline; eval_agree.py compares the two.

Format sensitivities (evalcoord 12-06): `--sens` grades, with the same judge and prompt, only the attempts whose final
matches one of formats.py's parser patterns (unclosed / unopened reasoning block; own close marker in the content,
rule 2b), on the candidate formats.py gives; kinds 'sens_unclosed' / 'sens_unopened' / 'sens_marker' in
RUN/grades_ab_sens.jsonl (a separate file: it runs next to the
headline grader). The headline is unchanged.

  python -m m5.imobench.eval_grade --run RUN_DIR [--judge qwen|ds] [--sens] [--conc 64] [--follow GEN_JOB_ID]
"""
import argparse
import asyncio
import collections
import json
import os
import re
import time
from pathlib import Path

from aa_evals.judges.arms import ARMS
from m5.ds import gen_flat
from m5.imobench import formats
from tbshared import judge_pool

ARM = 'qwen38-27b-medium-pin'
# the module's own loader reads its sibling file from a checkout or from the frozen zip (m5.imobench is a namespace
# package, so pkgutil.get_data returns None)
TEMPLATE = __loader__.get_data(os.path.join(os.path.dirname(__file__), 'answer_grader_prompt.txt')).decode()
VERDICT = re.compile(r'\\boxed\{\s*(correct|incorrect)\s*\}', re.I)
THINK = re.compile(r'<(think|thinking)>.*?</\1>', re.S | re.I)
ASKS = 3
DS_BODY = {'temperature': 1.0, 'top_p': 0.95, 'max_tokens': 32768, 'reasoning_effort': 'max',
           'chat_template_kwargs': {'thinking': True, 'reasoning_effort': 'max'}}
OUT = {'qwen': 'grades_ab.jsonl', 'ds': 'grades_ab_ds.jsonl'}
SENS_OUT = 'grades_ab_sens.jsonl'


def prompt(problem, candidate, reference):
    return TEMPLATE.replace('{question}', problem).replace('{candidate}', candidate).replace('{reference}', reference)


def verdict(text):
    m = VERDICT.findall(THINK.sub('', text or ''))
    return None if not m else m[-1].lower() == 'correct'


def last_content(attempt):
    return next((m.get('content') or '' for m in reversed(attempt['messages']) if m['role'] == 'assistant'), '')


def candidates(rec):
    """[(kind, text)]: the chosen answer, plus the first finishing attempt's when it differs (D4 sensitivity)."""
    out = [('chosen', gen_flat.final_content(rec) or '')]
    if rec.get('cut') and rec.get('chosen', 0) != 0:
        out.append(('first', last_content(rec['finishing'][0])))
    return out


async def run(a):
    run_dir = Path(a.run)
    problems = {json.loads(l)['id']: json.loads(l) for l in open(a.tasks)} if a.tasks else {}
    recs, seen = [], set()
    for line in (run_dir / 'attempts.jsonl').open():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get('arm') == 'imo_answer' and r['id'] not in seen:   # first copy of an id wins (records.py's rule:
            seen.add(r['id'])                                      # a second writer, e.g. a zombie job, duplicates)
            recs.append(r)
    out = run_dir / (SENS_OUT if getattr(a, 'sens', False) else OUT[a.judge])
    done = set()
    if out.exists():
        for line in out.open():
            try:
                g = json.loads(line)
            except ValueError:
                continue
            if g.get('correct') is not None or g.get('empty'):
                done.add((g['id'], g['kind']))
    todo = []
    for r in recs:
        prob = r['prompt'][0]['content']
        ref = r['meta']['reference']
        if getattr(a, 'sens', False):
            cands = [(k, c, {'truncated': tr, 'candidate_chars': len(c)}) for k, c, tr in formats.sensitivities(r)]
        else:
            cands = [(kind, cand, {}) for kind, cand in candidates(r)]
        for kind, cand, extra_fields in cands:
            if (r['id'], kind) not in done:
                todo.append((r, kind, cand, prob, ref, extra_fields))
    print(f'{len(recs)} AB attempts; {len(todo)} grades to do ({len(done)} done)', flush=True)
    import aiohttp
    if a.judge == 'qwen':
        pool, extra, arm = judge_pool.JudgePool(client='imoab'), dict(ARMS[ARM].extra), ARM
    else:
        from tbshared.ds_judge_pool import DsJudgePool   # PR #727 (ev2-imopb), shared with PB and HealthBench
        pool, extra, arm = DsJudgePool(client='imoab', tier='backfill'), dict(DS_BODY), 'deepseek-max'
    sem = asyncio.Semaphore(a.conc)
    stats = collections.Counter()
    fh = out.open('a')

    async def one(sess, r, kind, cand, prob, ref, extra_fields):
        row = {'id': r['id'], 'rid': r['source_record'], 'k': r['trace'], 'model': r.get('model'), 'kind': kind,
               'arm': arm, 'empty': not cand.strip(), **extra_fields}
        if row['empty']:
            row.update(correct=False, verdict_text='')
        else:
            body = {'messages': [{'role': 'user', 'content': prompt(prob, cand, ref)}], **extra}
            v, txt, usage = None, '', []
            for _ in range(ASKS):
                async with sem:
                    try:
                        res = await pool.chat(sess, body, key=f"{r['source_record']}")
                    except Exception as e:  # noqa: BLE001 - recorded as a judge error, re-graded on resume
                        txt = f'ERROR {type(e).__name__}: {str(e)[:200]}'
                        continue
                msg = res['choices'][0]['message']
                txt = msg.get('content') or ''
                usage.append(res.get('usage') or {})
                v = verdict(txt)
                if v is not None:
                    break
            row.update(correct=v, verdict_text=txt[-400:], usage=usage, judge=res.get('model') if v is not None else None)
        stats['correct' if row['correct'] else ('error' if row['correct'] is None else 'incorrect')] += 1
        fh.write(json.dumps(row, ensure_ascii=False) + '\n')
        fh.flush()

    t0 = time.time()
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600), trust_env=False) as sess:
        await asyncio.gather(*(one(sess, *x) for x in todo))
    fh.close()
    print('DONE', json.dumps(stats), f'{time.time() - t0:.0f}s', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--tasks', default='')
    ap.add_argument('--conc', type=int, default=64)
    ap.add_argument('--judge', choices=sorted(OUT), default='qwen')
    ap.add_argument('--sens', action='store_true', help="format sensitivities only (formats.py) -> grades_ab_sens.jsonl")
    ap.add_argument('--follow', default='', help='condor id of the generating job: grade new attempts every 5 min '
                                                 'until it leaves the queue, then one last pass')
    a = ap.parse_args()
    if a.sens and a.judge != 'qwen':
        ap.error('--sens grades with the headline judge (qwen) only')
    if not a.follow:
        asyncio.run(run(a))
        return
    from m5.imobench.release_watch import in_queue
    while True:
        live = in_queue(a.follow)
        asyncio.run(run(a))
        if not live:
            break
        time.sleep(300)


if __name__ == '__main__':
    main()
