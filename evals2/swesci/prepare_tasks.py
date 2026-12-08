"""SWE-bench Science release -> the Harbor task bundle our synth eval campaigns run (ev2, 2026-12-04).

The release (HF OpenMOSS-Team/SWE-bench-Science, Pier task schema 1.3) runs each task in two images: the agent in the
environment image, then a separate verifier image that applies the agent's `model.patch` (made by the task's
`pre_artifacts.sh` right after the agent exits) to a clean workspace and runs the public reproduction and the private
tests. Harbor 0.24 runs separate verifiers but not Pier's pre-artifact hook, and synth campaigns grade in the agent's
sandbox. So the eval splits in two, with each half as official as it can be:

  agent stage (synth campaign, this bundle): the release's task.toml with the verifier switched to shared mode, and a
      stub tests/test.sh that runs the release's own pre_artifacts.sh in the agent's sandbox after the agent exits
      (timeouts included), writing /logs/verifier/model.patch; reward 0 (placeholder). This is the format of the
      swesci synthesis traces' tasks (stub test.sh recording model.patch), so the synth worker needs no change.
  grading (evals2.swesci.grade): the release task, unmodified, in Harbor's separate-verifier mode: a replay agent puts
      the recorded patch at /logs/artifacts/model.patch and the verifier image's own /tests/test.sh grades it.

Everything else is the release's: instruction.md (verbatim), environment image (digest-pinned), workdir, CPU, memory,
storage, network (none), agent timeout (5,400 s; synth.prepare rewrites it to the protocol's agent_timeout_sec and
records the original). Task names: swesci-<release id>.

  python -m evals2.swesci.prepare_tasks --release /data/aai/evals2/swesci/hf --out /data/aai/evals2/swesci/bundle
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import tarfile
import tomllib
from pathlib import Path

REVISION = '997408298e8e4d09978b1120b95c4540d1a71bcb'   # HF main on 2026-12-04 (= Marin #12109's pin)
PRE_ARTIFACTS_SHA256 = None   # checked for uniformity across tasks instead (all 119 identical on REVISION)

STUB_TEST = """#!/bin/sh
# SWE-bench Science eval (ev2), agent stage: record the patch the release's pre_artifacts.sh makes (git add -A; binary
# diff from the baseline root commit), as Pier does right after the agent exits. The official verifier image grades it
# in a separate job (evals2.swesci.grade). The reward here is a placeholder.
mkdir -p /logs/verifier
SCI_BENCH_TASK_DIR={workdir} ENV_ARTIFACTS_PATH=/logs/verifier sh /tests/pre_artifacts.sh > /logs/verifier/pre_artifacts.log 2>&1
echo $? > /logs/verifier/pre_artifacts.exit
echo 0 > /logs/verifier/reward.txt
"""


def task_name(release_id: str) -> str:
    return f'swesci-{release_id}'


def agent_task_toml(text: str, verifier_timeout: float = 600.0) -> str:
    """The release task.toml for the agent stage: no artifacts (the stub writes the patch under /logs/verifier),
    verifier in shared mode (the stub runs in the agent's sandbox), no [task] table (its name `openmoss/...` would name
    the trials; synth tasks are named by their directory), everything else unchanged."""
    lines = text.splitlines()
    out, section = [], None
    for line in lines:
        m = re.match(r'^\s*\[([^\]]+)\]\s*$', line)
        if m:
            section = m.group(1).strip()
            if section in ('verifier.environment', 'task'):
                continue
            out.append(line)
            continue
        if section is None and re.match(r'^\s*artifacts\s*=', line):
            continue
        if section in ('verifier.environment', 'task'):   # [task]: trial names come from the directory, as synth's
            continue
        if section == 'verifier' and re.match(r'^\s*environment_mode\s*=', line):
            out.append('environment_mode = "shared"')
            continue
        if section == 'verifier' and re.match(r'^\s*timeout_sec\s*=', line):
            out.append(f'timeout_sec = {verifier_timeout}')
            continue
        out.append(line)
    return '\n'.join(out).rstrip() + '\n'


def pilot(rows: list[dict]) -> list[str]:
    """The ev2 pilot's 10 tasks: in a seeded hash order, the first 7 default-96 Python tasks, the first default-96 task
    in another language (a compiled toolchain) and the first 2 restricted-license tasks."""
    order = sorted(rows, key=lambda r: hashlib.sha256(f"ev2-swesci-pilot:{r['release_id']}".encode()).hexdigest())
    py = [r for r in order if r['default96'] and r['language'] == 'python'][:7]
    other = [r for r in order if r['default96'] and r['language'] != 'python'][:1]
    restricted = [r for r in order if not r['default96']][:2]
    return sorted(r['task'] for r in py + other + restricted)


def build(release: Path, out: Path, ids: list[str] | None = None) -> dict:
    tasks_root = release / 'tasks'
    manifest = {r['release_id']: r for r in map(json.loads, (release / 'manifests' / 'tasks.jsonl').read_text().splitlines())}
    default96 = set(json.loads((release / 'selections' / 'default-96.json').read_text())['task_ids'])
    ids = ids or sorted(manifest)
    pre_hashes = set()
    rows = []
    out.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w') as tar:
        def add(path: str, data: bytes, mode: int = 0o644):
            ti = tarfile.TarInfo(path)
            ti.size, ti.mode, ti.mtime = len(data), mode, 0
            tar.addfile(ti, io.BytesIO(data))

        def add_dir(path: str):
            ti = tarfile.TarInfo(path)
            ti.type, ti.mode, ti.mtime = tarfile.DIRTYPE, 0o755, 0
            tar.addfile(ti)

        add_dir('tasks')
        for rid in ids:
            src = tasks_root / f'task_{rid}'
            text = (src / 'task.toml').read_text()
            cfg = tomllib.loads(text)
            meta = manifest[rid]
            env, ver = cfg['environment'], cfg['verifier']
            assert env['docker_image'] == meta['environment_image'], rid
            assert ver['environment']['docker_image'] == meta['verifier_image'], rid
            assert ver.get('environment_mode') == 'separate' and cfg['artifacts'] == ['/logs/artifacts/model.patch'], rid
            pre = (src / 'pre_artifacts.sh').read_bytes()
            pre_hashes.add(hashlib.sha256(pre).hexdigest())
            new_toml = agent_task_toml(text)
            new_cfg = tomllib.loads(new_toml)
            assert new_cfg['verifier']['environment_mode'] == 'shared' and 'environment' not in new_cfg['verifier']
            assert new_cfg['environment'] == env and new_cfg['agent'] == cfg['agent']
            name = task_name(rid)
            instruction = (src / 'instruction.md').read_bytes()
            for d in (name, f'{name}/environment', f'{name}/tests'):
                add_dir(f'tasks/{d}')
            add(f'tasks/{name}/task.toml', new_toml.encode())
            add(f'tasks/{name}/instruction.md', instruction)
            # a forced build gives the same image (harbor_ns uses docker_image unless --force-build)
            add(f'tasks/{name}/environment/Dockerfile', f'FROM {env["docker_image"]}\n'.encode())
            add(f'tasks/{name}/tests/pre_artifacts.sh', pre, 0o755)
            add(f'tasks/{name}/tests/test.sh', STUB_TEST.format(workdir=env['workdir']).encode(), 0o755)
            rows.append({'task': name, 'release_id': rid, 'default96': rid in default96,
                         'restricted_license': meta['restricted_license'], 'gpl_family': meta['gpl_family'],
                         'language': meta['language'], 'domain': meta['domain'], 'title': meta['title'],
                         'environment_image': env['docker_image'], 'verifier_image': meta['verifier_image'],
                         'workdir': env['workdir'], 'agent_timeout_sec': cfg['agent']['timeout_sec'],
                         'verifier_timeout_sec': ver['timeout_sec'],
                         'instruction_sha256': hashlib.sha256(instruction).hexdigest(),
                         'release_task_dir': str(src)})
    if len(pre_hashes) != 1:
        raise RuntimeError(f'pre_artifacts.sh differs across tasks: {pre_hashes}')
    data = buf.getvalue()
    (out / 'tasks.tar').write_bytes(data)
    names = [r['task'] for r in rows]
    (out / 'tasks-all.txt').write_text('\n'.join(names) + '\n')
    (out / 'tasks-default96.txt').write_text('\n'.join(r['task'] for r in rows if r['default96']) + '\n')
    (out / 'tasks-pilot10.txt').write_text('\n'.join(pilot(rows)) + '\n')
    record = {'release': str(release), 'revision': REVISION, 'tasks': len(rows), 'default96': sum(r['default96'] for r in rows),
              'tasks_tar_sha256': hashlib.sha256(data).hexdigest(), 'pre_artifacts_sha256': pre_hashes.pop(),
              'rows': rows}
    (out / 'manifest.json').write_text(json.dumps(record, indent=1) + '\n')
    return record


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--release', type=Path, default=Path('/data/aai/evals2/swesci/hf'))
    ap.add_argument('--out', type=Path, default=Path('/data/aai/evals2/swesci/bundle'))
    ap.add_argument('--ids', help='comma-separated release ids (default: all)')
    a = ap.parse_args()
    rec = build(a.release, a.out, a.ids.split(',') if a.ids else None)
    print(json.dumps({k: v for k, v in rec.items() if k != 'rows'}, indent=1))


if __name__ == '__main__':
    main()
