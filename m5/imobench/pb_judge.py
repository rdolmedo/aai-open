"""IMO-ProofBench grading with the paper's ProofAutoGrader prompt (appendix B.5; the text Marin #11967 uses, verbatim in
proof_grader_prompt.txt): 7, 6, 1 or 0 points, score = points / 7. The judge sees the problem, the reference solution,
the problem's grading guidelines and the candidate's final answer text only (Marin: response_selection final_only).

Judge (user decision 2026-12-04, `--judge qwen`, the headline): Qwen3.8-27B with the AAI-open judge arm `qwen38-27b-medium-pin`
(aa_evals/judges/arms.py: T 1.0, top_p 0.95, top_k 20, min_p 0, thinking on, effort medium, 32,768 max tokens), served
by teacher qwen38-27b-eval-fast (or its H100 fallback qwen38-27b-eval-h100: same FP8 checkpoint, template and sampling).
The servers are the shared ev2 judge pool (tbshared/judge_pool.py, #723; pool file /data/aai/evals2/judge-pool.json):
requests carry X-Gate-Client so the gate shares the servers fairly with the other benchmarks' judging (a gate 503 waits),
and one problem's gradings share an affinity key (its long prompt prefix stays on one engine).
Second judge (user decision 2026-12-04, `--judge ds`): DeepSeek V4.1 Flash with arm `dsv41-flash-max-pin` (max effort,
the synth setting: T 1.0, top_p 0.95, thinking, drop_thinking false, 32,768 max tokens), the same prompt, on the shared
ds pool at the lowest priority (tbshared/ds_judge_pool.py: backfill admission; the problem id pins one DP engine).
Deviation: max_tokens 65,536 instead of the arm's 32,768 (see JUDGES).

Input rows {"id", "problem", "solution", "guidelines", "candidate"}; `--gradingbench` builds them from
IMO-GradingBench instead (agreement with the human grades, a property of the judge; never model input).
Output OUT (JSONL, appended, resumable: ids with a parsed grade are skipped, failed ones retried):
  {"id", "points": 7|6|1|0|null, "arm", "served_name", "url", "finish_reason", "usage", "seconds", "tries",
   "content", "reasoning_chars", "error"}
An empty candidate gets 0 points without a judge call ("no_answer": true).
A reply without a valid <points> line is retried (up to --tries), then recorded with points null: a judge failure,
reported and re-run, never scored as 0.

Usage: python3 -I pb_judge.py (--data rows.jsonl | --gradingbench CSV) --out OUT.jsonl [--judge qwen|ds]
       [--pool FILE] [--conc 256] [--limit N] [--ids FILE] [--client imopb]
"""
import argparse
import asyncio
import csv
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))   # the repo root (for aa_evals.judges.arms)
from aa_evals.judges.arms import ARMS  # noqa: E402
from tbshared.judge_pool import POOL as POOL_PATH, JudgePool  # noqa: E402
from tbshared.ds_judge_pool import DS_POOL, DsJudgePool  # noqa: E402

ARM = 'qwen38-27b-medium-pin'
POOL = str(POOL_PATH)
JUDGES = {'qwen': {'arm': ARM, 'pool': POOL, 'cls': JudgePool, 'model': 'Qwen3.8-27B'},
          'ds': {'arm': 'dsv41-flash-max-pin', 'pool': str(DS_POOL), 'cls': DsJudgePool,
                 'model': 'DeepSeek V4.1 Flash 1017', 'max_tokens': 65536}}
# DeepSeek at max effort on GradingBench: 3 of the first 200 gradings hit the arm's 32,768 cap on all three tries with
# no verdict (12-04). The ds judge runs with a 65,536 cap instead (prompt <= ~10k of the server's 132k), for every row:
# a grading that ends under 32k is the same under either cap, so all rows share one setting.
TEMPLATE = (HERE / 'proof_grader_prompt.txt').read_text()
POINTS = (7, 6, 1, 0)
POINTS_RE = re.compile(r'<points>\s*(\d+)\s*out\s+of\s+7\s*</points>', re.I)
PLACEHOLDER_RE = re.compile(r'\{(question|reference|guidelines|candidate)\}')


def prompt(r):
    """The B.5 template with the four fields substituted verbatim, in one pass (guidelines carry LaTeX braces, and a
    field's text is never searched for the other placeholders)."""
    fields = {'question': r['problem'], 'reference': r['solution'], 'guidelines': r['guidelines'],
              'candidate': r['candidate']}
    return PLACEHOLDER_RE.sub(lambda m: fields[m.group(1)], TEMPLATE)


def parse_points(content):
    """The first <points>N out of 7</points> block (the paper: "parsed based on the first <points> block"); None when
    there is none or N is not one of 7, 6, 1, 0."""
    m = POINTS_RE.search(content or '')
    if not m:
        return None
    n = int(m.group(1))
    return n if n in POINTS else None


def request_body(r, arm=ARM, max_tokens=None):
    extra = {k: v for k, v in ARMS[arm].extra.items() if v is not None}
    if max_tokens:
        extra['max_tokens'] = max_tokens
    return {'messages': [{'role': 'user', 'content': prompt(r)}], 'stream': False, **extra}


def gradingbench_rows(path):
    out = []
    for x in csv.DictReader(open(path, newline='')):
        out.append({'id': x['Grading ID'], 'problem': x['Problem'], 'solution': x['Solution'],
                    'guidelines': x['Grading guidelines'], 'candidate': x['Response'],
                    'human_points': int(x['Points']), 'human_class': x['Reward'], 'problem_id': x['Problem ID']})
    return out


async def judge_one(session, pool, r, tries, timeout, arm=ARM, max_tokens=None):
    """One grading: the pool's chat (gate backpressure waits; transport errors retry inside it), then the <points>
    parse; a reply without a valid <points> line is asked again, up to `tries` replies."""
    t0 = time.time()
    rec = {'id': r['id'], 'arm': arm}
    if not (r.get('candidate') or '').strip():
        return {**rec, 'points': 0, 'no_answer': True, 'tries': 0, 'seconds': 0.0}
    body = request_body(r, arm, max_tokens)
    key = r.get('problem_id') or r['problem'][:200]   # prefix affinity: one problem's prompt prefix on one engine
    last = None
    for k in range(1, tries + 1):
        try:
            j = await pool.chat(session, body, key=key, timeout=timeout)
        except RuntimeError as e:
            last = str(e)[:300]
            continue
        ch = j['choices'][0]
        msg = ch['message']
        content = msg.get('content') or ''
        reasoning = msg.get('reasoning_content') or msg.get('reasoning') or ''
        pts = parse_points(content)
        rec.update(served_name=j.get('model'), finish_reason=ch.get('finish_reason'), usage=j.get('usage'),
                   content=content[-4000:], reasoning_chars=len(reasoning), tries=k)
        if pts is not None:
            return {**rec, 'points': pts, 'seconds': round(time.time() - t0, 1)}
        last = f"no valid <points> line (finish_reason={ch.get('finish_reason')})"
    return {**rec, 'points': None, 'error': last, 'tries': tries, 'seconds': round(time.time() - t0, 1)}


def load_done(out):
    done = set()
    if out.exists():
        for line in out.open():
            try:
                x = json.loads(line)
            except ValueError:
                continue
            if x.get('points') is not None:
                done.add(x['id'])
    return done


async def grade(rows, out, *, judge='qwen', pool=None, conc=256, tries=3, timeout=3600, client='imopb'):
    """Grade `rows` into `out` (appended; rows already graded there are skipped) with judge 'qwen' (the shared
    Qwen3.8 pool) or 'ds' (DeepSeek on the ds pool, backfill). Returns the counts."""
    j = JUDGES[judge]
    pool, arm = pool or j['pool'], j['arm']
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(out)
    todo = [r for r in rows if r['id'] not in done]
    print(f'{len(rows)} rows, {len(done)} graded, {len(todo)} to grade ({arm}, pool {pool})', flush=True)
    jp = j['cls'](pool, client=client)
    sem = asyncio.Semaphore(conc)
    stats = {'graded': 0, 'failed': 0}
    t0 = time.time()
    import aiohttp
    async with aiohttp.ClientSession(trust_env=False, connector=aiohttp.TCPConnector(limit=conc + 16)) as session:
        with out.open('a') as fh:
            async def one(r):
                async with sem:
                    x = await judge_one(session, jp, r, tries, timeout, arm, j.get('max_tokens'))
                fh.write(json.dumps(x, ensure_ascii=False) + '\n')
                fh.flush()
                stats['graded' if x['points'] is not None else 'failed'] += 1

            async def progress():
                while True:
                    await asyncio.sleep(120)
                    print(time.strftime('%H:%M:%S'), f'{time.time() - t0:.0f}s', json.dumps(stats),
                          json.dumps(dict(jp.stats)), flush=True)
            pt = asyncio.create_task(progress())
            await asyncio.gather(*(one(r) for r in todo))
            pt.cancel()
    print('DONE', json.dumps(stats), flush=True)
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='')
    ap.add_argument('--gradingbench', default='')
    ap.add_argument('--out', required=True)
    ap.add_argument('--judge', choices=sorted(JUDGES), default='qwen')
    ap.add_argument('--pool', default='', help='pool file (default: the judge\'s)')
    ap.add_argument('--client', default='imopb', help='X-Gate-Client header')
    ap.add_argument('--conc', type=int, default=256)
    ap.add_argument('--tries', type=int, default=3)
    ap.add_argument('--timeout', type=float, default=3600)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--ids', default='', help='file of ids to grade (whitespace-separated)')
    a = ap.parse_args()
    if bool(a.data) == bool(a.gradingbench):
        ap.error('give exactly one of --data / --gradingbench')
    rows = gradingbench_rows(a.gradingbench) if a.gradingbench else [json.loads(l) for l in open(a.data)]
    if a.ids:
        keep = set(Path(a.ids).read_text().split())
        rows = [r for r in rows if r['id'] in keep]
    if a.limit:
        rows = rows[:a.limit]
    asyncio.run(grade(rows, a.out, judge=a.judge, pool=a.pool or None, conc=a.conc, tries=a.tries,
                      timeout=a.timeout, client=a.client))


if __name__ == '__main__':
    main()
