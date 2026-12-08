"""Harvey LAB (Harbor `harveyai/lab`, 1,251 tasks) as Harbor tasks built exactly as the LAB synth tasks
(branch harveylab-synth, task_synthesis/harveylab/build.py @47647c8d), so eval rollouts run in the sandbox the SFT
traces were made in.

A task is the official instruction.md (verbatim) + the official documents (verbatim, /workspace/documents) + the
synth Dockerfile (local/harveylab-base:1 = ghcr.io/harveyai/lab-sandbox@sha256:cf4dac01..., the image the official
Dockerfile pins), the synth task.toml [verifier]/[agent]/[environment] block (no network, 2 CPUs, 8 GiB, 10 GiB disk)
with the official `artifacts` list, and the synth test.sh (snapshot of /workspace/output, reward 0). The official
tests/judge.toml (rubric) stays out of the bundle: only the grader reads it, from <out>/judge/<task>.toml.

Usage:
  python3 -m aa_evals.harveylab.tasks --out /data/aai/evals2/lab/tasks/v1
writes <out>/tasks.tar (a synth bundle_source, tasks/<name>/...), <out>/judge/<name>.toml (official rubric, verbatim),
<out>/all.txt, <out>/index.jsonl (per task: area, work type, deliverables, n_criteria, document size) and
<out>/build.json (sha256 of the raw tar and of every generated file template).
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

RAW = Path('/data/aai/harveylab-synth/raw/harbor_lab_20261204.tar')
PROFILE = Path('/data/aai/harveylab-synth/profile/harbor_profile.jsonl')
OFFICIAL_IMAGE = 'ghcr.io/harveyai/lab-sandbox@sha256:cf4dac013b4cbae0fe417074a0180109fe1a3cccb6ec8b149909e3f8b87b4cb3'

# --- the synth task files (task_synthesis/harveylab/build.py @47647c8d on branch harveylab-synth), byte for byte
#     where the agent can see a difference; test.sh runs after the agent (only its comment differs).
BASE = 'local/harveylab-base:1'
DOCKERFILE = f"""# The Harvey LAB agent sandbox (ghcr.io/harveyai/lab-sandbox@sha256:cf4dac01..., MIT harness), as a shared base

FROM {BASE}

COPY documents/ /workspace/documents/
"""
TEST_SH = """#!/bin/bash
# Harvey LAB eval (ev2): no in-sandbox grader (graded offline: aa_evals.harveylab.grade). Snapshot the deliverables; reward 0.
mkdir -p /logs/verifier
ls -la /workspace/output > /logs/verifier/output_ls.txt 2>&1
tar czf /logs/verifier/output.tar.gz -C /workspace output 2>/dev/null
echo 0 > /logs/verifier/reward.txt
"""
ENVIRONMENT = ('[environment]\nnetwork_mode = "no-network"\nbuild_timeout_sec = 1800\ncpus = 2\nmemory_mb = 8192\n'
               'storage_mb = 10240\ngpus = 0\n')


def toml_str(s) -> str:
    return '"' + str(s).replace('\\', '\\\\').replace('"', '\\"') + '"'


def task_toml(official: dict) -> str:
    """The synth task.toml layout with the official task's artifacts, name, keywords and work type. The agent limit
    (7,200 s here, as both the official and the synth task.toml) is rewritten by synth.prepare to the campaign's
    agent_timeout_sec (21,600 s, as in the synth campaigns)."""
    t = official.get('task', {})
    out = ['schema_version = "1.0"',
           'artifacts = [' + ', '.join(toml_str(a) for a in official['artifacts']) + ']', '',
           '[task]', f'name = {toml_str(t["name"])}',
           'authors = [' + ', '.join('{ name = ' + toml_str(a['name']) + ' }' for a in t.get('authors', [])) + ']',
           'keywords = [' + ', '.join(toml_str(k) for k in t.get('keywords', [])) + ']', '',
           '[metadata]', f'work_type = {toml_str(official.get("metadata", {}).get("work_type", ""))}', '',
           '[verifier]', 'timeout_sec = 120.0', '',
           '[agent]', 'timeout_sec = 7200.0', '']
    return '\n'.join(out) + '\n' + ENVIRONMENT


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def doc_size(profile_row: dict) -> int:
    """A document-set size in 'words': prose words + 2 per spreadsheet cell (xlsx cells are short; the profile counts
    their words as 0)."""
    return int(profile_row['doc_words']) + 2 * sum(int(d.get('cells', 0) or 0) for d in profile_row['docs'])


def read_profile(path: Path = PROFILE) -> dict[str, dict]:
    return {r['id']: r for r in map(json.loads, path.read_text().splitlines())}


def build(raw: Path, out: Path, profile: Path = PROFILE) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    (out / 'judge').mkdir(exist_ok=True)
    prof = read_profile(profile)
    files: dict[str, dict[str, bytes]] = {}
    docs: dict[str, list[tuple[tarfile.TarInfo, bytes]]] = {}
    with tarfile.open(raw) as src:
        for m in src:
            parts = Path(m.name).parts
            if len(parts) < 3 or parts[0] != 'lab' or not m.isfile():
                continue
            name, rel = parts[1], '/'.join(parts[2:])
            data = src.extractfile(m).read()
            if rel.startswith('environment/documents/'):
                docs.setdefault(name, []).append((m, data))
            else:
                files.setdefault(name, {})[rel] = data
    names = sorted(files)
    tmp = out / 'tasks.tar.partial'
    index = []
    with tarfile.open(tmp, 'w') as dst:
        def add(path: str, data: bytes, mode: int = 0o644):
            ti = tarfile.TarInfo(path)
            ti.size, ti.mode, ti.mtime = len(data), mode, 0
            dst.addfile(ti, io.BytesIO(data))
        for n in names:
            f = files[n]
            official = tomllib.loads(f['task.toml'].decode())
            dockerfile = f['environment/Dockerfile'].decode()
            if OFFICIAL_IMAGE not in dockerfile or 'COPY documents/ /workspace/documents/' not in dockerfile:
                raise ValueError(f'{n}: unexpected official Dockerfile')
            judge = tomllib.loads(f['tests/judge.toml'].decode())
            criteria = judge['criterion']
            if judge['scoring'].get('aggregation') != 'all_pass' or judge['judge'].get('mode') != 'individual':
                raise ValueError(f'{n}: judge.toml is not individual/all_pass')
            arts = official['artifacts']
            for c in criteria:
                if not set(c.get('files', [])) <= set(arts):
                    raise ValueError(f'{n}: criterion {c["name"]} reads a file outside the artifacts')
            add(f'tasks/{n}/instruction.md', f['instruction.md'])
            add(f'tasks/{n}/task.toml', task_toml(official).encode())
            add(f'tasks/{n}/environment/Dockerfile', DOCKERFILE.encode())
            add(f'tasks/{n}/tests/test.sh', TEST_SH.encode(), 0o755)
            for m, data in sorted(docs.get(n, []), key=lambda x: x[0].name):
                rel = '/'.join(Path(m.name).parts[2:])
                add(f'tasks/{n}/{rel}', data)
            (out / 'judge' / f'{n}.toml').write_bytes(f['tests/judge.toml'])
            p = prof[n]
            index.append({'task': n, 'area': p['tags'][1], 'work_type': official.get('metadata', {}).get('work_type'),
                          'artifacts': arts, 'n_criteria': len(criteria), 'n_docs': len(docs.get(n, [])),
                          'doc_words': p['doc_words'], 'doc_size': doc_size(p), 'jur': p['jur'],
                          'instruction_sha256': sha256_bytes(f['instruction.md']),
                          'judge_sha256': sha256_bytes(f['tests/judge.toml'])})
    tmp.replace(out / 'tasks.tar')
    (out / 'all.txt').write_text('\n'.join(names) + '\n')
    (out / 'index.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in index))
    meta = {'raw': str(raw), 'raw_sha256': sha256_file(raw), 'profile': str(profile), 'base_image': BASE,
            'official_image': OFFICIAL_IMAGE, 'dockerfile_sha256': sha256_bytes(DOCKERFILE.encode()),
            'test_sh_sha256': sha256_bytes(TEST_SH.encode()), 'environment': ENVIRONMENT,
            'tasks': len(names), 'criteria': sum(r['n_criteria'] for r in index),
            'tasks_tar_sha256': sha256_file(out / 'tasks.tar')}
    (out / 'build.json').write_text(json.dumps(meta, indent=1))
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', default=str(RAW))
    ap.add_argument('--profile', default=str(PROFILE))
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    meta = build(Path(a.raw), Path(a.out), Path(a.profile))
    print(f'built {meta["tasks"]} tasks ({meta["criteria"]} criteria) -> {a.out}/tasks.tar '
          f'({meta["tasks_tar_sha256"][:12]})')


if __name__ == '__main__':
    main()
