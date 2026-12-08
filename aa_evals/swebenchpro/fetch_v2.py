"""Fetch scaleapi/SWE-bench_Pro-os `v2/` at a pinned commit and verify it against v2/SHA256SUMS.

  python -m aa_evals.swebenchpro.fetch_v2 --commit 66f92766bba642462d4bbe5479e83f91f9211862 --out DIR [--threads 16]

Files come from raw.githubusercontent.com (CDN, ~3 MB/s per stream through the cluster proxy). git clone and codeload
tarballs crawl at ~30 KB/s through it (2026-12-04). The file list and modes come from the git trees API (`gh api`).
Writes are temp file + os.replace, so a re-run resumes. Exits non-zero unless every file matches SHA256SUMS.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = 'scaleapi/SWE-bench_Pro-os'


def tree(commit: str) -> list[dict]:
    r = subprocess.run(['gh', 'api', f'repos/{REPO}/git/trees/{commit}:v2?recursive=1'], capture_output=True,
                       text=True, check=True)
    t = json.loads(r.stdout)
    if t.get('truncated'):
        raise SystemExit('git tree listing truncated')
    return [e for e in t['tree'] if e['type'] == 'blob']


def fetch(commit: str, out: Path, entry: dict) -> int:
    dst = out / entry['path']
    if dst.exists() and dst.stat().st_size == entry['size']:
        return 0
    url = f'https://raw.githubusercontent.com/{REPO}/{commit}/v2/{entry["path"]}'
    for attempt in range(6):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                data = r.read()
            if len(data) != entry['size']:
                raise OSError(f'size {len(data)} != {entry["size"]}')
            break
        except OSError:
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + f'.tmp{os.getpid()}')
    tmp.write_bytes(data)
    if entry['mode'] == '100755':
        tmp.chmod(0o755)
    os.replace(tmp, dst)
    return len(data)


def verify(out: Path) -> list[str]:
    bad = []
    for line in (out / 'SHA256SUMS').read_text().splitlines():
        h, p = line.split(None, 1)
        p = p.lstrip('*')
        f = out / p
        if not f.exists() or hashlib.sha256(f.read_bytes()).hexdigest() != h:
            bad.append(p)
    return bad


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--commit', required=True)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--threads', type=int, default=16)
    a = ap.parse_args(argv)
    entries = tree(a.commit)
    t0, n = time.time(), 0
    with ThreadPoolExecutor(a.threads) as ex:
        for i, b in enumerate(ex.map(lambda e: fetch(a.commit, a.out, e), entries)):
            n += b
            if i % 1000 == 999:
                print(f'{i + 1}/{len(entries)} files, {n / 1e6:.1f} MB, {time.time() - t0:.0f} s', flush=True)
    bad = verify(a.out)
    rec = {'repo': REPO, 'commit': a.commit, 'files': len(entries), 'sha256sums_mismatch': bad[:20],
           'n_mismatch': len(bad), 'fetched_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    (a.out / 'FETCHED.json').write_text(json.dumps(rec, indent=1) + '\n')
    print(json.dumps(rec, indent=1))
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
