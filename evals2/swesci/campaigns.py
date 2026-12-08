"""The SWE-bench Science eval campaign TOMLs (ev2): model x arm, one generator so every setting stays in step.

  python -m evals2.swesci.campaigns --stage pilot --date 20261204      # writes synth/campaigns/ev2-swesci-*.toml

Arms (synth/branch.py, user decision 12-04: exactly the swesci-prod-s1 / -s2 protocols):
  F  swesci-prod-s1: 131,072 window, v4 sticky finish notice, no compaction; records each attempt to its branch point.
  C  swesci-prod-s2: capped compaction (max 2, the same final notice and limits); replays arm F's record from t=0 in a
     fresh sandbox (pace 1.0, pace_cap 3600, so its clock and the 5,400 s cut fall where they would have).
Both: 21,600 s agent limit (D1 headline) plus a patch snapshot at the official 5,400 s (tb_agents/patch_snapshot.py:
the release's pre_artifacts.sh rule on a temporary index), offline sandboxes (no package proxy, as prod-s), the
release's 2 CPU / 8 GB / 20 GB under synth's sandbox guard (24 GiB PSS, 60 GiB disk).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from tb_agents.patch_snapshot import git_patch_command  # noqa: E402

DATA = Path('/data/aai/evals2/swesci')
BUNDLE = DATA / 'bundle' / 'tasks.tar'
TASKS = {'pilot': DATA / 'bundle' / 'tasks-pilot10.txt', 'prod': DATA / 'bundle' / 'tasks-all.txt'}
ATTEMPTS = {'pilot': 2, 'prod': 4}
# 5,400 s = the official agent limit (D1). The pilot adds 900 s, which most attempts reach, to check the snapshot on
# real images and runs (graded too; invisible to the agent).
CUTS = {'pilot': [900, 5400], 'prod': [5400]}
SMOKE_TASK = 'swesci-067'   # a pilot task; the capped smoke only checks the path (reasoning, truncation, the window)
# the release's pre_artifacts.sh (git add -A; git diff --cached --binary <the one root commit>) in /app/task_NNN, on a
# temporary index and object dir so the agent's repository is untouched
SNAPSHOT_CMD = 'cd /app/task_[0-9][0-9][0-9] || exit 3; ' + git_patch_command('.', 'ROOT', binary=True)
G107 = 'gpu107'   # ev2 coordinator 12-04: excluded from every condor job (also in bad-nodes.txt)
LIGHTNING_SERVING_EXCLUDE = ["cpu203", "cpu205", "cpu207", "cpu208", "gpu110", "gpu132", "gpu166", "gpu123", "gpu143", "gpu172", G107]

MODELS = {
    'deepseek': {'teacher': 'deepseek-v41-flash-1017'},
    'lightning': {'teacher': 'nemotron35-lightning-eval'},
    'super': {'teacher': 'nemotron35-super-mm-text', 'shared_cap': 48},
    'qwen4': {'teacher': 'qwen4-35b-a3b-eval', 'shared_cap': 32},
    # Mochi LoRA SFTs (evalcoord 12-05 18:50; ev2-mochi serves both as teacher sft-mochi-eval, registries
    # ev2-mochi6b / ev2-mochi2b). One teacher, so the id carries the model, and the campaign pins the merged export:
    # synth.external does not compare a server's checkpoint, and the export tokenizer is {checkpoint}/tokenizer.json.
    'mochi6b': {'teacher': 'sft-mochi-eval', 'id_name': 'mochi6b-s2861', 'shared_cap': 48,
                'checkpoint': '/data/aai/evals2/mochi/ckpt/mochi6b-s2861-bf16'},
    'mochi2b': {'teacher': 'sft-mochi-eval', 'id_name': 'mochi2b-s953', 'shared_cap': 48,
                'checkpoint': '/data/aai/evals2/mochi/ckpt/mochi2b-s953-bf16'},
    # Marin's official Mochi SFT (ev2-mochi 12-06: sft-fullab-v2 step 400407, registry ev2-marinsft, served as
    # marin-mochi with Marin's template and parsers; arm F only). Its teacher pins the checkpoint; pinned here too.
    'marinsft': {'teacher': 'marin-mochi-sft-eval', 'id_name': 'marinsft-s400407', 'shared_cap': 48,
                 'checkpoint': '/data/aai/mochi/ckpt/marin-sft-fullab-v2-step-400407'},
}

PROTOCOL = '''[protocol]
pi_cache = "/data/aai/tbench/agent_cache_pi_cont_reasoning_v1"
pi_bundle_sha256 = "fb2aabdf0c016d4d00aab7aa306d58100e0fbe25efee7f405afe6d0b1b3cdf2b"
glibc_compat_archive = "/data/aai/tbench/synth/shared/pi-runtime/glibc-compat.tar"
'''
COMPACTION = '''
[protocol.compaction]   # = swesci-prod-s2
max = 2
final_notice = "This is your final compaction, please finish now"
reserve_tokens = 16384
keep_recent_tokens = 20000
summary_max_tokens = 16384
'''


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def campaign_id(date: str, model: str, stage: str, arm: str, tag: str = '') -> str:
    spec = MODELS[model]
    return f'{date}-{spec.get("id_name", spec["teacher"])}-ev2-swesci-{stage}-arm{arm}' + (f'-{tag}' if tag else '')


def workers(model: str, stage: str, ds_workers: int) -> list[str]:
    """Pilot: one job of 24 slots. Prod: 48 slots per job (as swesci-prod-s1), 16 CPUs / 256 GB (RAM = CPUs x 16 GB);
    Lightning 4 jobs = 192 slots, about the engine's kv_fit admission limit (~189 in the pilot); DeepSeek as agreed
    with ds (external_max_agents x servers / 48). Super and Qwen4 use two workers subject to pool admission."""
    if stage == 'pilot':
        count, slots = 1, 24
    else:
        count, slots = {'lightning': 4, 'deepseek': ds_workers}.get(model, 2), 48
    return ['[workers]', f'count = {count}', f'slots = {slots}', 'cpus = 16', 'memory_gib = 256', 'disk_gib = 640',
            'bid = 61', f'exclude_nodes = ["gpu132", "gpu110", "cpu105", "cpu301", "cpu208", "gpu158", "{G107}"]', '']


def toml(date: str, model: str, stage: str, arm: str, ds_max_agents: int, ds_workers: int = 1, tag: str = '',
         adopt: bool = True) -> str:
    """tag: suffix of arm C's id (a second arm C on the same arm F records: the 12-04 exact-context re-pilot);
    adopt: Lightning arm C serves from arm F's engine (False: its own engine, when arm F's is gone)."""
    spec = MODELS[model]
    teacher = spec['teacher']
    cid = campaign_id(date, model, stage, arm, tag)
    arm_f_root = DATA / 'runs' / campaign_id(date, model, stage, 'F')
    n = len(TASKS[stage].read_text().split())
    head = (f'# ev2 SWE-bench Science eval (HF OpenMOSS-Team/SWE-bench-Science @9974083; evals2/swesci), {stage.upper()} '
            f'({n} tasks x {ATTEMPTS[stage]}), {spec.get("id_name", teacher)}, ARM {arm} = the swesci-prod-s{1 if arm == "F" else 2} protocol.\n'
            '# Generated by evals2/swesci/campaigns.py; graded afterwards by evals2/swesci/grade.py with the release\'s '
            'verifier images.\n')
    out = [head, f'id = "{cid}"', f'teacher = "{teacher}"', f'root = "{DATA / "runs"}"', 'export_interval_sec = 120', '']
    if 'checkpoint' in spec:
        out += ['[teacher_overrides]',
                f'checkpoint = "{spec["checkpoint"]}"   # check each listed server\'s endpoints.json checkpoint before it starts',
                '']
    if model == 'lightning':
        out += ['[teacher_overrides.request]',
                'pi_thinking = "max"   # what the v0.4 Lightning evals sent (ev2-deepswe does the same); synth default "high"',
                '']
    out += [PROTOCOL.rstrip()]
    out += ['', '[protocol.patch_snapshot]   # D1: the official 5,400 s agent limit, graded from this snapshot',
            f'at_sec = {json.dumps(CUTS[stage])}', f'command = {json.dumps(SNAPSHOT_CMD)}', 'timeout_sec = 600']
    if arm == 'C':
        out += [COMPACTION.rstrip()]
    out += ['', '[train]', 'enabled = false', '',
            '[eval]', f'tasks = "{TASKS[stage]}"', f'tasks_sha256 = "{sha(TASKS[stage])}"',
            f'bundle_source = "{BUNDLE}"   # sha256 {sha(BUNDLE)[:16]}', f'attempts_per_task = {ATTEMPTS[stage]}', '']
    if arm == 'F':
        out += ['[branch]', 'record = true', '']
    else:
        out += ['[branch]', f'replay_from = "{arm_f_root}"', 'pace = 1.0',
                'pace_cap = 3600   # replayed model time as recorded: the 21,600 s limit and 5,400 s cut fall where they would have', '']
    window = 32768 if arm == 'F' else 65536   # arm C's window must exceed the compaction room (52,768)
    out += ['[smoke]', f'attempts = [{{ task = "{SMOKE_TASK}", kind = "eval", cap = 128, context_window = {window} }}]', '']
    if model == 'deepseek':
        cap_note = 'per server, subject to ds admission' if (stage, arm) == ('prod', 'C') else 'per server, agreed with ds'
        out += ['[serving]', 'external = "/data/aai/tbench/tasksynth/ds-pool.json"',
                f'external_max_agents = {ds_max_agents}   # {cap_note}', '']
        out += workers(model, stage, ds_workers)
    elif 'shared_cap' in spec:
        # Only approved members go into this per-arm pool file. synth.external waits if it is absent or empty.
        gate = DATA / 'admission' / f'{model}-{stage}-arm{arm}.json'
        out += ['[serving]', f'external = "{gate}"',
                f'external_max_agents = {spec["shared_cap"]}   # proposed per server, subject to allocation', '']
        out += workers(model, stage, ds_workers)
    else:
        out += ['[serving]', 'jobs = 1', 'gpus_per_job = 1', 'bid = 61',
                f'exclude_nodes = {json.dumps(LIGHTNING_SERVING_EXCLUDE)}']
        if arm == 'C' and adopt:
            out += [f'adopt_ops = "{arm_f_root / "ops"}"   # arm F\'s engine']
        out += ['']
        out += workers(model, stage, ds_workers)
        out += ['[admission]', 'mode = "kv_fit"',
                'kv_target_fraction_offload = 1.5   # the Lightning eval profile\'s gate (target 1.5 / floor 1.0 with the CPU tier)',
                'kv_target_min_offload = 1.0', 'agent_tokens_prior = 60000', '']
    out += ['[controller]', 'bid = 61', f'exclude_nodes = ["gpu132", "cpu101", "gpu106", "{G107}"]', '']
    out += ['[harbor]', 'resource_guard = true', 'verifier_infra_retries = 3', '']
    out += ['[tail]   # ev2 rule (12-04): an eval never TailCuts live attempts; the default cuts the slowest = the hardest',
            'idle_fraction = 0.0', 'max_remaining_fraction = 0.0', 'hold_minutes = 5   # closes 5 min after nothing in flight and nothing to start',
            'starved_minutes = 1000000', '']
    out += ['[archive]   # coordinator 12-04: grade.py reads eval/raw; #737 packing deletes it (not before the readers use synth.archive)',
            'pack_on_complete = false', '']
    return '\n'.join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stage', choices=sorted(TASKS), required=True)
    ap.add_argument('--date', required=True)
    ap.add_argument('--ds-max-agents', type=int, default=20)
    ap.add_argument('--ds-workers', type=int, default=2, help='prod DeepSeek worker jobs (48 slots each)')
    ap.add_argument('--models', default='deepseek,lightning')
    ap.add_argument('--arms', default='FC', help='F, C or FC (arm C is prepared later from the replay-fix commit)')
    ap.add_argument('--tag', default='', help="arm C id suffix (e.g. 'exact': a second arm C on the same arm F)")
    ap.add_argument('--no-adopt', action='store_true', help="Lightning arm C: its own engine, not arm F's")
    a = ap.parse_args()
    for model in a.models.split(','):
        for arm in a.arms:
            tag = a.tag if arm == 'C' else ''
            path = REPO / 'synth' / 'campaigns' / f'ev2-swesci-{model}-{a.stage}-arm{arm}{"-" + tag if tag else ""}.toml'
            path.write_text(toml(a.date, model, a.stage, arm, a.ds_max_agents, a.ds_workers, tag, not a.no_adopt))
            print(path)


if __name__ == '__main__':
    main()
