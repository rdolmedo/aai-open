"""ev2 eval rows from the official IMO-Bench CSVs (google-deepmind/superhuman, raw copy in
/data/aai/aa_evals/data/imobench/raw_20261203/): {"id", "problem", "suite", ...} for eval_gen.py.

AnswerBench: answerbench_v2.csv (sha256 275877a9..., = Marin #11764), the four categories only (Marin's filter: drops
the malformed algebra-036 row), 399 items. The problem text goes to the model verbatim as the only user message.

  python -I -m m5.imobench.eval_prep ab --out ROWS.jsonl [--pilot N]   (pilot: N per category, first by id)
"""
import argparse
import csv
import hashlib
import json

RAW = '/data/aai/aa_evals/data/imobench/raw_20261203'
AB_SHA = '275877a9d988d85278fad3a5f8a41d7f83393a60bf259531ec0a5161e6b21cf9'
AB_CATEGORIES = ('Algebra', 'Combinatorics', 'Geometry', 'Number theory')


def ab_rows(path=f'{RAW}/answerbench_v2.csv'):
    data = open(path, 'rb').read()
    if hashlib.sha256(data).hexdigest() != AB_SHA:
        raise SystemExit(f'{path}: sha256 mismatch')
    out = []
    for r in csv.DictReader(data.decode().splitlines()):
        if r['Category'] not in AB_CATEGORIES:
            continue
        out.append({'id': r['Problem ID'], 'problem': r['Problem'], 'suite': 'imo_answer', 'bench': 'imo-answerbench',
                    'reference': r['Short Answer'], 'category': r['Category'], 'subcategory': r['Subcategory'],
                    'source': r['Source']})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('bench', choices=['ab'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--pilot', type=int, default=0, help='N items per category, spread over the id order')
    a = ap.parse_args()
    rows = ab_rows()
    if a.pilot:
        pick = []
        for c in AB_CATEGORIES:
            rs = [r for r in rows if r['category'] == c]
            step = len(rs) // a.pilot
            pick += rs[::step][:a.pilot]
        rows = pick
    with open(a.out, 'w') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(len(rows), 'rows ->', a.out)


if __name__ == '__main__':
    main()
