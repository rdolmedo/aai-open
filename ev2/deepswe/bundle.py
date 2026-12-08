"""DeepSWE (Datacurve) test set -> Harbor bundles for synth eval campaigns (ev2).

Source: the upstream task repository github.com/datacurve-ai/deep-swe (v1.1 since 2026-08: separate verifier
environment, `[[verifier.collect]]` -> /logs/artifacts/model.patch from the agent's commits, graded in a pristine
container). Read straight from the clone's git objects at a pinned commit (`git archive`), so a half-checked-out
working tree on Lustre cannot leak into the bundle.

Two bundles, identical except for `solution/`:
  <out>/deepswe-<ver>-<sha12>-eval.tar     tasks/<id>/{task.toml, instruction.md, environment/, tests/}  (no solution)
  <out>/deepswe-<ver>-<sha12>-oracle.tar   the same plus solution/{solve.sh, solution.patch}         (oracle gate only)
plus <name>.tasks.txt (sorted task ids), <name>.sha256 and <out>/deepswe-<ver>-<sha12>-manifest.json.

One change to each task.toml, recorded in the manifest: a second collect hook after the official one writes
/logs/artifacts/worktree.patch, the agent's final working tree (committed or not, untracked files included) against
the base commit, through a private copy of the repository's index (`git add -A` there: what committing everything
would commit), so the repository's own index is untouched. Grading never reads it; it lets
the summary count attempts that left work uncommitted (v1.1 grades committed work only). Everything else is verbatim
upstream; synth.prepare later rewrites the agent timeout (21,600 s, the synth traces' limit; user decision D2).

  python -m ev2.deepswe.bundle build --repo /data/aai/evals2/deepswe/upstream/deep-swe \
      --out /data/aai/evals2/deepswe/bundles [--parquet <hf test parquet> (cross-check vs v1.0)]
"""
import argparse
import hashlib
import io
import json
import re
import subprocess
import tarfile
import time
from pathlib import Path

WORKTREE_HOOK_MARK = '# ev2-deepswe: worktree diagnostic'
COMMIT_LINE = 'IMPORTANT: Please work on this in a new branch from main and commit everything when you are done.'


def git(repo, *args, text=True):
    return subprocess.run(['git', '-C', str(repo), *args], check=True, capture_output=True, text=text).stdout


def base_commit(toml_text):
    """The base ref exactly as the official collect hook diffs against (3 tasks use abbreviated SHAs: eicrud 68dafce,
    langchain 7cef35b, koota a 39-character one; metadata base_commit_hash and tests/config.json agree with it)."""
    m = re.search(r'git diff --binary (\S+) HEAD > /logs/artifacts/model\.patch', toml_text)
    if not m or not re.fullmatch(r'[0-9a-f]{7,40}', m.group(1)):
        raise ValueError('task.toml has no official model.patch collect hook with a base commit')
    return m.group(1)


def worktree_hook(base):
    """The diagnostic collect hook (TOML), appended after the official [[verifier.collect]]."""
    command = ('cd /app && mkdir -p /logs/artifacts && git config --global --add safe.directory /app; '
               'git --no-optional-locks status --porcelain=v1 > /logs/artifacts/git-status.txt 2>&1; '
               'git log --oneline -n 50 > /logs/artifacts/git-log.txt 2>&1; '
               # the private index starts as a copy of the repository's own: an empty one drops tracked files that
               # match .gitignore, which then read as deletions (15 of the first 70 v1.1 images, gate g1 no-op runs)
               'export GIT_INDEX_FILE=/tmp/ev2-worktree.idx; '
               'cp "$(git rev-parse --git-dir)/index" "$GIT_INDEX_FILE" 2>/dev/null || rm -f "$GIT_INDEX_FILE"; '
               'git add -A -- . >/dev/null 2>&1; '
               f'git diff --cached --binary {base} > /logs/artifacts/worktree.patch; rm -f "$GIT_INDEX_FILE"; true')
    return f'\n{WORKTREE_HOOK_MARK}\n[[verifier.collect]]\ncommand = {json.dumps(command)}\ntimeout_sec = 300.0\n'


def add_worktree_hook(toml_text):
    """Insert the diagnostic hook right after the last official [[verifier.collect]] table (before [agent])."""
    if WORKTREE_HOOK_MARK in toml_text:
        return toml_text
    base = base_commit(toml_text)
    starts = [m.start() for m in re.finditer(r'^\[\[verifier\.collect\]\]\s*$', toml_text, re.M)]
    if not starts:
        raise ValueError('task.toml has no [[verifier.collect]] (not a v1.1 task?)')
    body = toml_text.index('\n', starts[-1]) + 1                 # after the last official hook's header line
    nxt = re.search(r'^\[', toml_text[body:], re.M)               # the next table header
    cut = body + nxt.start() if nxt else len(toml_text)
    return toml_text[:cut].rstrip('\n') + '\n' + worktree_hook(base) + '\n' + toml_text[cut:]


def build(repo, out, parquet=None):
    repo, out = Path(repo), Path(out)
    commit = git(repo, 'rev-parse', 'HEAD').strip()
    when = git(repo, 'log', '-1', '--format=%cI').strip()
    raw = git(repo, 'archive', '--format=tar', 'HEAD', 'tasks/', text=False)
    src = tarfile.open(fileobj=io.BytesIO(raw))
    members = [m for m in src.getmembers() if m.isfile()]
    tasks = {}
    for m in members:
        parts = m.name.split('/')
        if len(parts) >= 3 and parts[0] == 'tasks':
            tasks.setdefault(parts[1], {})['/'.join(parts[2:])] = src.extractfile(m).read()
    tasks = {k: v for k, v in tasks.items() if 'task.toml' in v and 'instruction.md' in v}
    version = 'v1.1' if all(b'environment_mode = "separate"' in v['task.toml'] for v in tasks.values()) else 'v1.0'
    stem = f'deepswe-{version}-{commit[:12]}'
    out.mkdir(parents=True, exist_ok=True)
    manifest = {'source': 'https://github.com/datacurve-ai/deep-swe', 'commit': commit, 'committed_at': when,
                'version': version, 'built_at': time.time(), 'n_tasks': len(tasks), 'tasks': {},
                'modifications': ['task.toml: + diagnostic [[verifier.collect]] writing /logs/artifacts/worktree.patch '
                                  '(final working tree vs base), git-status.txt, git-log.txt; never graded'],
                'excluded_from_eval_bundle': ['solution/']}
    files_out = {}
    for name in sorted(tasks):
        files = dict(tasks[name])
        toml = files['task.toml'].decode()
        files['task.toml'] = add_worktree_hook(toml).encode()
        meta = {k: (re.search(rf'^{k}\s*=\s*"([^"]*)"', toml, re.M) or [None, None])[1]
                for k in ('language', 'category', 'repository_url', 'base_commit_hash', 'docker_image')}
        instr = files['instruction.md'].decode()
        manifest['tasks'][name] = {**meta, 'instruction_has_commit_line': COMMIT_LINE in instr,
                                   'files': {p: hashlib.sha256(b).hexdigest() for p, b in sorted(files.items())},
                                   'upstream_task_toml_sha256': hashlib.sha256(toml.encode()).hexdigest()}
        files_out[name] = files
    if parquet:
        manifest['v1_0_crosscheck'] = crosscheck(files_out, parquet)
    import tempfile
    stage = tempfile.TemporaryDirectory(prefix='ev2-deepswe-bundle-')   # local disk: page-cached writes to Lustre crawl
    for kind in ('eval', 'oracle'):
        path = out / f'{stem}-{kind}.tar'
        local = Path(stage.name) / path.name
        tmp = path.with_name(f'.{path.name}.partial')
        with tarfile.open(local, 'w') as tar:
            for name in sorted(files_out):
                for rel, data in sorted(files_out[name].items()):
                    if kind == 'eval' and rel.startswith('solution/'):
                        continue
                    info = tarfile.TarInfo(f'tasks/{name}/{rel}')
                    info.size, info.mtime = len(data), 0
                    info.mode = 0o755 if rel.endswith('.sh') else 0o644
                    tar.addfile(info, io.BytesIO(data))
        digest = hashlib.sha256(local.read_bytes()).hexdigest()
        copy_direct(local, tmp)
        tmp.replace(path)
        path.with_name(path.name + '.sha256').write_text(f'{digest}  {path.name}\n')
        path.with_name(path.name + '.tasks.txt').write_text('\n'.join(sorted(files_out)) + '\n')
        manifest[f'{kind}_bundle'] = {'path': str(path), 'sha256': digest}
    (out / f'{stem}-manifest.json').write_text(json.dumps(manifest, indent=1, sort_keys=True) + '\n')
    print(json.dumps({k: manifest[k] for k in ('commit', 'version', 'n_tasks', 'eval_bundle', 'oracle_bundle')}, indent=1))
    return manifest


def copy_direct(src, dst):
    """dd with O_DIRECT (cluster rule: plain writes to /data through the page cache run at ~20 MB/s or stall)."""
    subprocess.run(['dd', f'if={src}', f'of={dst}', 'bs=64M', 'oflag=direct', 'status=none'], check=True)
    size = Path(src).stat().st_size
    if Path(dst).stat().st_size != size:   # O_DIRECT needs aligned sizes; dd writes the tail buffered, check anyway
        raise IOError(f'{dst}: {Path(dst).stat().st_size} bytes, expected {size}')


def crosscheck(files_out, parquet):
    """Differences from the HF parquet (v1.0): instruction (= v1.0 + the commit line?), test.patch, solution."""
    import pyarrow.parquet as pq
    rows = {r['task_id']: r for r in pq.read_table(parquet).to_pylist()}
    res = {'missing_in_upstream': sorted(set(rows) - set(files_out)), 'extra_in_upstream': sorted(set(files_out) - set(rows)),
           'instruction_is_v1_0_plus_commit_line': 0, 'instruction_other': [], 'test_patch_changed': [],
           'solution_changed': []}
    for name, files in files_out.items():
        r = rows.get(name)
        if not r:
            continue
        instr = files['instruction.md'].decode()
        if instr.replace(COMMIT_LINE, '').rstrip('\n') == r['problem_statement'].rstrip('\n'):
            res['instruction_is_v1_0_plus_commit_line'] += 1
        else:
            res['instruction_other'].append(name)
        if files.get('tests/test.patch', b'').decode() != r['test_patch']:
            res['test_patch_changed'].append(name)
        if files.get('solution/solution.patch', b'').decode() != r['reference_patch']:
            res['solution_changed'].append(name)
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build')
    b.add_argument('--repo', required=True)
    b.add_argument('--out', required=True)
    b.add_argument('--parquet')
    a = p.parse_args()
    if a.cmd == 'build':
        build(a.repo, a.out, a.parquet)


if __name__ == '__main__':
    main()
