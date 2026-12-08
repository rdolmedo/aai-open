"""Own-package exposure of the DeepSWE tasks IF a campaign enabled synth's package proxy (coordinator, 12-04).

The DeepSWE eval (like the synth DeepSWE traces) runs fully offline: every v1.1 task declares no-network, and
synth.package_proxy is on only with `harbor.package_proxy`, which those campaigns do not set. So nothing here is
reachable in our runs. This module records what WOULD be exposed with the proxy's allowlist (the Ubuntu archive, PyPI,
the npm registry; not the Go module proxy, crates.io or GitHub): an agent could install a newer release of the task's
own project, which might already contain the requested feature. HTTPS goes through a CONNECT tunnel, so the proxy sees
hosts, not package names, and cannot block one package. v1.1 grades only the committed diff of /app in a pristine
verifier container, so an installed package would help only if its code were copied into /app.

This module answers which tasks are exposed at all: for each task, the packages its repository publishes at the base
commit (package.json names of the root and workspaces, pyproject/setup.cfg/setup.py names; go.mod modules and Cargo
crates recorded as unreachable), and whether the registry has releases uploaded after the base commit.

  python -m ev2.deepswe.exposure --manifest <bundle manifest.json> --scratch <local dir> --out exposure.json

Needs network (cluster proxy) and git; clones are blob-less, in --scratch (node-local disk).
"""
import argparse
import collections
import datetime as dt
import json
import re
import subprocess
import sys
import tomllib
import urllib.parse
import urllib.request
from pathlib import Path

REACHABLE = {'pypi': True, 'npm': True, 'go': False, 'cargo': False}   # under synth.package_proxy DEFAULT_ALLOW (if on)
SKIP_DIRS = re.compile(r'(^|/)(node_modules|vendor|third_party|\.git)(/|$)')


def git(repo, *args):
    return subprocess.run(['git', '-C', str(repo), *args], check=True, capture_output=True, text=True).stdout


def fetch_json(url, timeout=60):
    req = urllib.request.Request(url, headers={'Accept': 'application/json', 'User-Agent': 'ev2-exposure'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def clone(url, scratch):
    dest = Path(scratch) / re.sub(r'[^A-Za-z0-9_.-]', '_', url.rstrip('/').split('github.com/')[-1])
    if not (dest / 'HEAD').exists() and not (dest / '.git').exists():
        subprocess.run(['git', 'clone', '-q', '--filter=blob:none', '--no-checkout', '--bare', url, str(dest)],
                       check=True, capture_output=True, timeout=1800)
    return dest


def manifests(repo, base):
    """(ecosystem, name, path) of the packages the repository defines at base."""
    out = []
    for path in git(repo, 'ls-tree', '-r', '--name-only', base).split('\n'):
        if not path or SKIP_DIRS.search(path) or path.count('/') > 3:
            continue
        leaf = path.rsplit('/', 1)[-1]
        if leaf not in ('package.json', 'pyproject.toml', 'setup.cfg', 'setup.py', 'go.mod', 'Cargo.toml'):
            continue
        try:
            text = git(repo, 'show', f'{base}:{path}')
        except subprocess.CalledProcessError:
            continue
        try:
            if leaf == 'package.json':
                d = json.loads(text)
                if isinstance(d, dict) and d.get('name') and not d.get('private'):
                    out.append(('npm', d['name'], path))
            elif leaf == 'pyproject.toml':
                d = tomllib.loads(text)
                name = (d.get('project') or {}).get('name') or ((d.get('tool') or {}).get('poetry') or {}).get('name')
                if name:
                    out.append(('pypi', name, path))
            elif leaf == 'setup.cfg':
                m = re.search(r'^\[metadata\][^\[]*?^name\s*=\s*(\S+)', text, re.M | re.S)
                if m:
                    out.append(('pypi', m.group(1), path))
            elif leaf == 'setup.py':
                m = re.search(r'\bname\s*=\s*[\'"]([A-Za-z0-9_.\-]+)[\'"]', text)
                if m:
                    out.append(('pypi', m.group(1), path))
            elif leaf == 'go.mod':
                m = re.search(r'^module\s+(\S+)', text, re.M)
                if m:
                    out.append(('go', m.group(1), path))
            elif leaf == 'Cargo.toml':
                name = (tomllib.loads(text).get('package') or {}).get('name')
                if name:
                    out.append(('cargo', name, path))
        except (ValueError, tomllib.TOMLDecodeError):
            continue
    return sorted(set(out))


def releases_after(eco, name, since):
    """(published, versions uploaded after `since`, newest version, its date) from PyPI / npm."""
    if eco == 'pypi':
        d = fetch_json(f'https://pypi.org/pypi/{urllib.parse.quote(name)}/json')
        times = {v: min(f['upload_time_iso_8601'] for f in files) for v, files in d.get('releases', {}).items() if files}
    elif eco == 'npm':
        d = fetch_json('https://registry.npmjs.org/' + name.replace('/', '%2F'))   # @scope/name -> @scope%2Fname
        times = {v: t for v, t in (d.get('time') or {}).items() if v not in ('created', 'modified')}
    else:
        return None
    parse = lambda s: dt.datetime.fromisoformat(s.replace('Z', '+00:00'))
    newer = sorted(((parse(t), v) for v, t in times.items() if parse(t) > since))
    newest = max(((parse(t), v) for v, t in times.items()), default=None)
    return {'published': bool(times), 'versions_after_base': len(newer),
            'first_after_base': newer[0][1] if newer else None,
            'newest': newest and newest[1], 'newest_date': newest and newest[0].isoformat()}


def run(manifest, scratch, out):
    m = json.loads(Path(manifest).read_text())
    Path(scratch).mkdir(parents=True, exist_ok=True)
    res, summary = {}, collections.Counter()
    for task, meta in sorted(m['tasks'].items()):
        row = {'language': meta.get('language'), 'repository_url': meta.get('repository_url')}
        try:
            repo = clone(meta['repository_url'], scratch)
            base = meta.get('base_commit_hash')
            full = git(repo, 'rev-parse', f'{base}^{{commit}}').strip()
            since = dt.datetime.fromisoformat(git(repo, 'show', '-s', '--format=%cI', full).strip())
            row.update(base=full, base_date=since.isoformat(), packages=[])
            for eco, name, path in manifests(repo, full):
                p = {'ecosystem': eco, 'name': name, 'path': path, 'reachable_via_proxy': REACHABLE[eco]}
                if REACHABLE[eco]:
                    try:
                        p.update(releases_after(eco, name, since) or {})
                    except Exception as e:   # 404 = not published
                        p.update(published=False, error=str(e)[:200])
                row['packages'].append(p)
            row['exposed'] = any(p.get('reachable_via_proxy') and p.get('versions_after_base') for p in row['packages'])
        except Exception as e:
            row['error'] = str(e)[:300]
            row['exposed'] = None
        summary['exposed' if row['exposed'] else 'error' if row['exposed'] is None else 'not_exposed'] += 1
        res[task] = row
        print(task, row.get('exposed'), [(p['ecosystem'], p['name'], p.get('versions_after_base')) for p in row.get('packages', [])][:6],
              row.get('error', ''), flush=True)
    doc = {'manifest': str(manifest), 'reachable_registries': REACHABLE, 'summary': dict(summary),
           'exposed_tasks': sorted(t for t, r in res.items() if r.get('exposed')), 'tasks': res}
    Path(out).write_text(json.dumps(doc, indent=1) + '\n')
    print(json.dumps(doc['summary']))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--manifest', required=True)
    p.add_argument('--scratch', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    run(a.manifest, a.scratch, a.out)


if __name__ == '__main__':
    sys.exit(main())
