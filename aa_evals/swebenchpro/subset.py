"""The ev2 SWE-bench Pro V2 eval subset: 100 of the 642 tasks, stratified by repo and language, fixed seed.

  python -m aa_evals.swebenchpro.subset --v2 V2_DIR [--n 100 --min-per-repo 3 --seed 20261204] --out OUT.txt

USER DECISION 2026-12-04 (via the ev2 coordinator): 642 is overkill; a 100-problem subset, stratified by repo
(proportional over the 11 repos, at least 3 each) and by language, with a fixed seed, built before any pilot result
was looked at. Selection reads only task names: no scores, pass rates or pilot outcomes.

Language is a property of the repo in SWE-bench Pro (`repo_language` of ScaleAI/SWE-bench_Pro on Hugging Face:
each repo has one value, see LANGUAGE), so the repo strata nest in the language strata and a proportional repo
allocation is also proportional by language, except that the 3-task floor lifts tutanota (4 tasks, the only `ts`).

Allocation: each repo gets max(min_per_repo, its share), using the largest-remainder rule (Hamilton) over the repos
above the floor, so the total is exactly n. Within a repo: `random.Random(f"{seed}:{repo}").sample(sorted(names), k)`.
That is per-repo seeded, so one repo's draw does not depend on the others.
Writes OUT (one instance id per line, sorted) and OUT.json (seed, allocation, per-language counts, sha256 of the list
and of this script).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

# repo_language per repo, from ScaleAI/SWE-bench_Pro (default config, 642 rows = the V2 task set), 2026-12-04
LANGUAGE = {
    'NodeBB/NodeBB': 'js', 'ansible/ansible': 'python', 'element-hq/element-web': 'js', 'flipt-io/flipt': 'go',
    'future-architect/vuls': 'go', 'gravitational/teleport': 'go', 'internetarchive/openlibrary': 'python',
    'navidrome/navidrome': 'go', 'protonmail/webclients': 'js', 'qutebrowser/qutebrowser': 'python',
    'tutao/tutanota': 'ts',
}


def repo_of(name: str) -> str:
    """instance_<owner>__<repo>-<sha>[-v...] -> owner/repo (element-hq/element-web keeps its dash)."""
    owner, rest = name.removeprefix('instance_').split('__', 1)
    for repo in LANGUAGE:
        o, r = repo.split('/')
        if o == owner and (rest == r or rest.startswith(r + '-')):
            return repo
    raise ValueError(f'unknown repo for {name}')


def allocate(sizes: dict[str, int], n: int, floor: int) -> dict[str, int]:
    alloc = {r: min(floor, s) for r, s in sizes.items()}
    fixed = {r for r, s in sizes.items() if s * n / sum(sizes.values()) <= floor}   # floor binds: keep the floor
    free = {r: s for r, s in sizes.items() if r not in fixed}
    left = n - sum(alloc[r] for r in fixed)
    total = sum(free.values())
    quota = {r: left * s / total for r, s in free.items()}
    out = {r: alloc[r] for r in fixed}
    out.update({r: int(q) for r, q in quota.items()})
    for r in sorted(free, key=lambda r: (-(quota[r] - int(quota[r])), r))[:left - sum(int(q) for q in quota.values())]:
        out[r] += 1
    assert sum(out.values()) == n and all(out[r] <= sizes[r] for r in out)
    return out


def select(names: list[str], n: int, floor: int, seed: int) -> tuple[list[str], dict]:
    by = {}
    for t in names:
        by.setdefault(repo_of(t), []).append(t)
    sizes = {r: len(v) for r, v in sorted(by.items())}
    alloc = allocate(sizes, n, floor)
    chosen = []
    for r in sorted(by):
        chosen += random.Random(f'{seed}:{r}').sample(sorted(by[r]), alloc[r])
    return sorted(chosen), {'sizes': sizes, 'allocation': alloc}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--v2', required=True, type=Path)
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--min-per-repo', type=int, default=3)
    ap.add_argument('--seed', type=int, default=20261204)
    ap.add_argument('--out', required=True, type=Path)
    a = ap.parse_args(argv)
    names = sorted(d.name for d in (a.v2 / 'tasks').iterdir() if (d / 'task.toml').exists())
    chosen, info = select(names, a.n, a.min_per_repo, a.seed)
    text = ''.join(t + '\n' for t in chosen)
    a.out.write_text(text)
    lang_all = Counter(LANGUAGE[repo_of(t)] for t in names)
    lang_sub = Counter(LANGUAGE[repo_of(t)] for t in chosen)
    rec = {'n': len(chosen), 'of': len(names), 'seed': a.seed, 'min_per_repo': a.min_per_repo, **info,
           'language_full': dict(sorted(lang_all.items())), 'language_subset': dict(sorted(lang_sub.items())),
           'list': str(a.out), 'list_sha256': hashlib.sha256(text.encode()).hexdigest(),
           'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           'rule': 'proportional by repo (largest remainder), floor min_per_repo; per-repo seeded sample'}
    a.out.with_suffix('.json').write_text(json.dumps(rec, indent=1) + '\n')
    print(json.dumps(rec, indent=1))


if __name__ == '__main__':
    main()
