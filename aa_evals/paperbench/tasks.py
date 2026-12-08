"""PaperBench Code-Dev test tasks as Harbor tasks, built exactly as the synth tasks (task_synthesis/paperbench/
build_tasks.py), so eval rollouts run in the sandbox the SFT traces were made in.

A task is the official paper directory (paper.md, paper.pdf, addendum.md, blacklist.txt and assets/, which the
official harness uploads to /home/paper) + the synth instruction (official code_only_instructions.txt verbatim and the
offline/CPU-cap note) + the synth Dockerfile (local/paperbench-base:3), task.toml environment and test.sh snapshot of
/home/submission. The rubric and judge.addendum.md stay out of the sandbox; only the grader reads them.

Usage:
  python3 -m aa_evals.paperbench.tasks --split all --split dev --out /data/aai/evals2/paperb/tasks/v1
writes <out>/tasks/<name>/..., <out>/tasks.tar (a synth bundle_source), <out>/<split>.txt task lists and
<out>/build.json (sha256 of every input file).
"""
import argparse
import hashlib
import json
import shutil
import tarfile
import tomllib
from pathlib import Path

from task_synthesis.paperbench import build_tasks as synth_build

RAW = Path('/data/aai/aa_evals/data/paperbench/raw_20261203/repo/project/paperbench')
PAPER_FILES = ('paper.md', 'paper.pdf', 'addendum.md', 'blacklist.txt')
PREFIX = {'all': 'pbtest-', 'dev': 'pbdev-'}


def task_name(paper_id: str, split: str) -> str:
    return PREFIX.get(split, 'pb-') + paper_id


def split_papers(raw: Path, split: str) -> list[str]:
    return [p for p in (raw / 'experiments' / 'splits' / f'{split}.txt').read_text().split() if p]


def task_toml(paper_id: str, split: str) -> str:
    # The synth task.toml with the same [verifier]/[agent]/[environment] values (agent timeout is rewritten by
    # synth.prepare to the protocol's 21,600 s, as for the synth tasks).
    return f'''schema_version = "1.0"

[metadata]
author_name = "paperbench-official"
category = "paper_replication_code_dev"
tags = ["paperbench", "code_dev", "{split}"]
paper_id = "{paper_id}"
split = "{split}"

[verifier]
timeout_sec = 600.0

[agent]
timeout_sec = 10800.0

[environment]
network_mode = "no-network"
build_timeout_sec = 1800
cpus = 2
memory_mb = 8192
storage_mb = 20480
gpus = 0
'''


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def build_task(raw: Path, paper_id: str, split: str, out: Path) -> dict:
    src = raw / 'data' / 'papers' / paper_id
    t = out / 'tasks' / task_name(paper_id, split)
    if t.exists():
        shutil.rmtree(t)
    paper = t / 'environment' / 'paper'
    paper.mkdir(parents=True)
    (t / 'tests').mkdir()
    inputs = {}
    for f in PAPER_FILES:
        shutil.copy(src / f, paper / f)
        inputs[f] = sha256(src / f)
    assets = sorted((src / 'assets').glob('*')) if (src / 'assets').is_dir() else []
    if assets:
        (paper / 'assets').mkdir()
        for a in assets:
            shutil.copy(a, paper / 'assets' / a.name)
            inputs[f'assets/{a.name}'] = sha256(a)
    (t / 'environment' / 'Dockerfile').write_text(f'FROM {synth_build.BASE}\nCOPY paper/ /home/paper/\nWORKDIR /home\n')
    (t / 'instruction.md').write_text(synth_build.instruction())
    (t / 'tests' / 'test.sh').write_text(synth_build.TEST_SH)
    (t / 'tests' / 'test.sh').chmod(0o755)
    (t / 'task.toml').write_text(task_toml(paper_id, split))
    tomllib.loads((t / 'task.toml').read_text())
    return {'task': t.name, 'paper_id': paper_id, 'split': split, 'inputs': inputs, 'assets': len(assets)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', default=str(RAW))
    ap.add_argument('--split', action='append', required=True, help='PaperBench split(s): all, dev, lite, ...')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out)
    (out / 'tasks').mkdir(parents=True, exist_ok=True)
    records, names = [], []
    for split in a.split:
        lst = []
        for pid in split_papers(raw, split):
            rec = build_task(raw, pid, split, out)
            records.append(rec)
            lst.append(rec['task'])
        (out / f'{split}.txt').write_text('\n'.join(lst) + '\n')
        names += lst
    if len(set(names)) != len(names):
        raise SystemExit('duplicate task names across splits')
    (out / 'tasks.txt').write_text('\n'.join(names) + '\n')
    tmp = out / 'tasks.tar.partial'
    with tarfile.open(tmp, 'w') as tar:
        for n in names:
            tar.add(out / 'tasks' / n, arcname=f'tasks/{n}')
    tmp.replace(out / 'tasks.tar')
    meta = {'raw': str(raw), 'base_image': synth_build.BASE, 'instruction_sha256':
            hashlib.sha256(synth_build.instruction().encode()).hexdigest(),
            'test_sh_sha256': hashlib.sha256(synth_build.TEST_SH.encode()).hexdigest(),
            'tasks_tar_sha256': sha256(out / 'tasks.tar'), 'tasks': records}
    (out / 'build.json').write_text(json.dumps(meta, indent=1))
    print(f'built {len(names)} tasks -> {out}/tasks.tar ({meta["tasks_tar_sha256"][:12]})')


if __name__ == '__main__':
    main()
