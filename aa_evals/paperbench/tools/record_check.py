"""Integrity check of arm F's branch records (tb_agents/pi_branch.Recorder) before arm C replays them.

  python3 aa_evals/paperbench/tools/record_check.py <arm F root> [<arm F root> ...]

The recorder appends to responses.bin and messages.jsonl without a check. A lost append (12-05, DeepSeek production
F: 4 of 57 records written 12:48-12:54Z) leaves a record that arm C's replay guard cannot read: responses.bin shorter
than its exchanges' offsets (gzip members past the hole fail to decode) or message shas with no line in
messages.jsonl. The guard then fails mid-replay (KeyError / EOFError -> HTTP 500), the attempt ends before the branch
point and the slot is invalid ('ended_in_replay' in score.py). Run this when arm F finishes: a damaged slot cannot be
replayed exactly.

Prints one line per campaign and one per damaged record: bad responses, missing message shas, the first damaged
pre-branch exchange, and the branch exchange.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import sys
from pathlib import Path


def check(record: Path) -> dict | None:
    """None if the record's pre-branch exchanges are all readable, else what is damaged."""
    raw = (record / 'responses.bin').read_bytes()
    have = set()
    with open(record / 'messages.jsonl', errors='replace') as f:
        for line in f:
            try:
                have.add(json.loads(line)['sha'])
            except (ValueError, KeyError, TypeError):
                pass
    bad = missing = 0
    first = None
    with open(record / 'exchanges.jsonl') as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                bad += 1
                continue
            if r.get('after_branch'):
                continue
            damaged = False
            lost = [s for s in r.get('messages') or [] if s not in have]
            if lost:
                missing += len(lost)
                damaged = True
            if 'offset' in r:
                try:
                    data = gzip.decompress(raw[r['offset']:r['offset'] + r['length']])
                    if hashlib.sha256(data).hexdigest() != r['response_sha256']:
                        raise ValueError('sha mismatch')
                except (OSError, EOFError, ValueError):
                    bad += 1
                    damaged = True
            if damaged and first is None:
                first = r.get('i')
    if not bad and not missing:
        return None
    branch = record / 'branch.json'
    return {'record': record.name, 'bad_responses': bad, 'missing_message_shas': missing, 'first_damaged': first,
            'branch_exchange': json.loads(branch.read_text()).get('exchanges') if branch.exists() else None}


def main(argv=None):
    roots = [Path(p) for p in (argv if argv is not None else sys.argv[1:])]
    damaged_total = 0
    for root in roots:
        records = sorted(p for p in (root / 'eval' / 'branch').glob('*__a*') if p.is_dir() and '.superseded-' not in p.name)
        damaged = [d for d in (check(r) for r in records) if d]
        damaged_total += len(damaged)
        print(f'{root.name}: {len(records)} records, {len(damaged)} damaged')
        for d in damaged:
            print('  ' + json.dumps(d))
    return 1 if damaged_total else 0


if __name__ == '__main__':
    sys.exit(main())
