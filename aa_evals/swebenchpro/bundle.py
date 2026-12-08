"""SWE-bench Pro V2 bundles for the ev2 two-arm eval (synth controller rollouts + the official V2 verifier).

  python -m aa_evals.swebenchpro.bundle agent --v2 V2_DIR --out OUT_DIR [--include a,b] [--name NAME] [--original]
  python -m aa_evals.swebenchpro.bundle regrade --v2 V2_DIR --patches PATCHES.jsonl --out OUT.tar

V2_DIR is scaleapi/SWE-bench_Pro-os `v2/` at a pinned commit (tasks/<instance_id>/, SHA256SUMS).

`agent` writes the rollout bundle `<name>.tar` (tasks/<id>/...), its task list `<name>-tasks.txt` with sha256, and
`image_groups.json` (task -> repo, for `workers.affinity`). Per task, versus the official directory:
  * solution/ is left out (the agent never needs the reference patch; Harbor would not upload it anyway);
  * tests/test.sh gets CAPTURE right after its shebang: the agent's diff as /logs/verifier/model.patch, the locked
    protocol's capture command (v2/tooling/locked_*.py: `git add -A; git diff --cached; git reset -q`), so the
    patch can be re-graded on a pristine image. The official reset/apply/run/parse logic that follows is unchanged.
Everything else (instruction.md, task.toml, environment/, the other tests/ files) is byte-identical.

`regrade` writes a tar of Harbor task directories, one per captured patch: the ORIGINAL V2 task (its unmodified verifier) with
solution/ replaced by `model.patch` and a solve.sh that applies it the way v2/tooling/patch_replay.py does
(`git apply --verbose || git apply --3way || patch --fuzz=3 -p1`; an empty or missing patch applies nothing).
Harbor's oracle agent then runs it on a pristine image and the official verifier grades it (= V2's reported score).
PATCHES.jsonl lines: {"key": unique dir name, "task": instance_id, "patch": path or null}.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import tarfile
import tomllib
from pathlib import Path

CAPTURE_MARK = '# ev2 capture (aa_evals/swebenchpro/bundle.py)'
# Same command as v2/tooling/locked_mini_swe.py _CAPTURE (repo root, git add -A, git diff --cached, git reset -q),
# written to the verifier's log dir instead of /logs/agent. Additions, neither of which changes the captured diff:
# `-c safe.directory=*` per command (no persistent git config, so the official logic below runs as it would
# without the capture) and a stale index.lock removed first (the official verifier removes it too, a few lines later).
CAPTURE = CAPTURE_MARK + r'''
(
  repo=$(git -c safe.directory='*' -C /app rev-parse --show-toplevel 2>/dev/null \
      || git -c safe.directory='*' -C /testbed rev-parse --show-toplevel 2>/dev/null || echo /app)
  mkdir -p /logs/verifier
  cd "$repo" && rm -f .git/index.lock 2>/dev/null
  git -c safe.directory='*' add -A 2>/dev/null
  git -c safe.directory='*' diff --cached > /logs/verifier/model.patch 2>/dev/null
  git -c safe.directory='*' reset -q 2>/dev/null
  # HEAD at capture: an agent that committed its work moved HEAD off base_commit, and the official capture (diff vs
  # HEAD) then misses the committed part. Recorded so the scorer can count such attempts.
  echo "{\"model_patch_bytes\": $(wc -c < /logs/verifier/model.patch), \"head\": \"$(git -c safe.directory='*' rev-parse HEAD 2>/dev/null)\"}" > /logs/verifier/capture.json
) || true
# end ev2 capture
'''

SOLVE = r'''#!/bin/bash
# ev2 re-grade (aa_evals/swebenchpro/bundle.py): apply the agent's captured diff exactly as
# scaleapi/SWE-bench_Pro-os v2/tooling/patch_replay.py PatchReplayAgent does, then the official verifier runs.
cd /app 2>/dev/null || cd /testbed
if [ ! -s /solution/model.patch ]; then
  echo "empty or missing model.patch: applying nothing"
  exit 0
fi
git apply --verbose /solution/model.patch || git apply --3way /solution/model.patch \
  || patch --fuzz=3 -p1 -i /solution/model.patch
rc=$?
git --no-pager diff --stat | tail -n 40; echo ---; git status --short | wc -l
echo "apply_rc=$rc"
exit 0
'''


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def verify_v2(v2: Path) -> int:
    """Check every file of v2/ against its SHA256SUMS; returns the number of files checked."""
    n = 0
    for line in (v2 / 'SHA256SUMS').read_text().splitlines():
        h, p = line.split(None, 1)
        p = p.lstrip('*')
        if sha256(v2 / p) != h:
            raise SystemExit(f'SHA256SUMS mismatch: {p}')
        n += 1
    return n


def task_names(v2: Path, include: str = '') -> list[str]:
    names = sorted(d.name for d in (v2 / 'tasks').iterdir() if (d / 'task.toml').exists())
    if include:
        want = [x for x in include.split(',') if x]
        missing = set(want) - set(names)
        if missing:
            raise SystemExit(f'unknown tasks: {sorted(missing)}')
        names = [n for n in names if n in want]
    return names


def with_capture(test_sh: str) -> str:
    if CAPTURE_MARK in test_sh:
        raise ValueError('test.sh already has the capture')
    first, nl, rest = test_sh.partition('\n')
    if not first.startswith('#!'):
        raise ValueError('test.sh has no shebang line')
    return first + nl + CAPTURE + rest


def repo_of(task_dir: Path) -> str:
    """owner/name from the instance id (instance_<owner>__<name>-<sha>[-v<env>])."""
    body = task_dir.name.removeprefix('instance_')
    owner, rest = body.split('__', 1)
    return f'{owner}/{rest.split("-", 1)[0]}'


def add_bytes(tf: tarfile.TarFile, name: str, data: bytes, mode: int) -> None:
    ti = tarfile.TarInfo(name)
    ti.size, ti.mode, ti.mtime = len(data), mode, 0
    tf.addfile(ti, io.BytesIO(data))


def build_agent(v2: Path, out: Path, name: str, include: str = '', original: bool = False) -> dict:
    """original=True: the official task dirs unchanged (solution/ kept, no capture), for the oracle/nop gate."""
    n_checked = verify_v2(v2)
    names = task_names(v2, include)
    out.mkdir(parents=True, exist_ok=True)
    tar_path = out / f'{name}.tar'
    tmp = tar_path.with_name(tar_path.name + f'.tmp{os.getpid()}')
    groups = {}
    with tarfile.open(tmp, 'w', format=tarfile.PAX_FORMAT) as tf:
        for t in names:
            d = v2 / 'tasks' / t
            tomllib.loads((d / 'task.toml').read_text())   # parses
            groups[t] = f'repo:{repo_of(d)}'
            for f in sorted(p for p in d.rglob('*') if p.is_file()):
                rel = f.relative_to(d)
                if rel.parts[0] == 'solution' and not original:
                    continue
                data = f.read_bytes()
                if rel.as_posix() == 'tests/test.sh' and not original:
                    data = with_capture(data.decode()).encode()
                add_bytes(tf, f'tasks/{t}/{rel.as_posix()}', data, f.stat().st_mode & 0o777)
    os.replace(tmp, tar_path)
    tasks_txt = out / f'{name}-tasks.txt'
    tasks_txt.write_text(''.join(t + '\n' for t in names))
    (out / 'image_groups.json').write_text(json.dumps(groups, indent=0, sort_keys=True) + '\n')
    rec = {'bundle': str(tar_path), 'bundle_sha256': sha256(tar_path), 'tasks': str(tasks_txt),
           'tasks_sha256': sha256(tasks_txt), 'n_tasks': len(names), 'image_groups': str(out / 'image_groups.json'),
           'v2_dir': str(v2), 'v2_files_verified': n_checked,
           'changes': 'none (official task dirs)' if original else 'solution/ dropped; tests/test.sh + capture'}
    (out / f'{name}.json').write_text(json.dumps(rec, indent=1) + '\n')
    return rec


def build_regrade(v2: Path, rows: list[dict], out_tar: Path) -> dict:
    """One tar (tasks/<key>/...; one file on Lustre instead of ~12 per task) of re-grade task dirs. rows: {"key",
    "task", "patch" (path or null)}: the ORIGINAL task with solution/ = model.patch + SOLVE."""
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_tar.with_name(out_tar.name + f'.tmp{os.getpid()}')
    n = empty = 0
    with tarfile.open(tmp, 'w', format=tarfile.PAX_FORMAT) as tf:
        for r in rows:
            src = v2 / 'tasks' / r['task']
            if not (src / 'task.toml').is_file():   # a wrong --v2 root otherwise yields solution-only tasks that stage 0
                raise FileNotFoundError(f'{src}: no V2 task (task.toml); --v2 is the fetched V2 root that holds tasks/')
            for f in sorted(p for p in src.rglob('*') if p.is_file()):
                rel = f.relative_to(src)
                if rel.parts[0] == 'solution':
                    continue
                add_bytes(tf, f'tasks/{r["key"]}/{rel.as_posix()}', f.read_bytes(), f.stat().st_mode & 0o777)
            p = Path(r['patch']) if r.get('patch') else None
            data = p.read_bytes() if p and p.exists() else b''
            empty += not data
            add_bytes(tf, f'tasks/{r["key"]}/solution/model.patch', data, 0o644)
            add_bytes(tf, f'tasks/{r["key"]}/solution/solve.sh', SOLVE.encode(), 0o755)
            add_bytes(tf, f'tasks/{r["key"]}/solution/source.json', (json.dumps(r) + '\n').encode(), 0o644)
            n += 1
    os.replace(tmp, out_tar)
    return {'out': str(out_tar), 'tasks': n, 'empty_patches': empty}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('agent')
    a.add_argument('--v2', required=True, type=Path)
    a.add_argument('--out', required=True, type=Path)
    a.add_argument('--name', default='v2-agent')
    a.add_argument('--include', default='')
    a.add_argument('--original', action='store_true', help='official task dirs unchanged (oracle/nop gate)')
    r = sub.add_parser('regrade')
    r.add_argument('--v2', required=True, type=Path)
    r.add_argument('--patches', required=True, type=Path)
    r.add_argument('--out', required=True, type=Path, help='output tar')
    args = ap.parse_args(argv)
    if args.cmd == 'agent':
        print(json.dumps(build_agent(args.v2, args.out, args.name, args.include, args.original), indent=1))
    else:
        rows = [json.loads(x) for x in args.patches.read_text().splitlines() if x.strip()]
        print(json.dumps(build_regrade(args.v2, rows, args.out), indent=1))


if __name__ == '__main__':
    main()
