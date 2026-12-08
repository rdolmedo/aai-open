"""Oracle gate for the DeepSWE eval bundle: every task's official verifier, under harbor_ns, must score the
reference solution 1 and the untouched repository 0 (with its tests actually run).

  python -m ev2.deepswe.gate summarize --jobs <dir with the oracle and nop Harbor jobs> --out gate.json

Reads <jobs>/<job>/<trial>/result.json (Harbor) and the verifier's reward.json / ctrf.json. A task passes the gate
when some oracle trial has reward 1 and some nop trial has reward 0 with tests run, and no trial raised.
"""
import argparse
import collections
import glob
import json
from pathlib import Path


def tests_ran(trial):
    """The verifier's suites executed: ctrf.json (v1.1's canonical report) lists tests, or reward.json has
    pass fractions."""
    v = Path(trial) / 'verifier'
    try:
        if json.loads((v / 'ctrf.json').read_text())['results']['summary'].get('tests', 0) > 0:
            return True
    except (OSError, ValueError, KeyError, TypeError):
        pass
    try:
        r = json.loads((v / 'reward.json').read_text())
        return any(k != 'reward' and isinstance(x, (int, float)) for k, x in r.items())
    except (OSError, ValueError, AttributeError):
        return False


def trials(jobs):
    for path in sorted(glob.glob(f'{jobs}/*/*/result.json')):
        try:
            r = json.loads(Path(path).read_text())
        except (OSError, ValueError):
            continue
        if not r.get('trial_name') or r.get('finished_at') is None:
            continue
        agent = (r.get('agent_info') or {}).get('name') or Path(path).parent.parent.name
        rewards = (r.get('verifier_result') or {}).get('rewards') or {}
        exc = r.get('exception_info') or {}
        yield {'task': r['task_name'].split('/')[-1], 'agent': str(agent).lower(), 'reward': rewards.get('reward'),
               'rewards': rewards, 'exception': exc.get('exception_type'),
               'exception_message': (exc.get('exception_message') or '')[:300],
               'tests_ran': tests_ran(Path(path).parent), 'trial': str(Path(path).parent)}


def summarize(jobs, out, tasks_file=None):
    by = collections.defaultdict(lambda: {'oracle': [], 'nop': []})
    for t in trials(jobs):
        kind = 'oracle' if 'oracle' in t['agent'] else 'nop' if 'nop' in t['agent'] else None
        if kind:
            by[t['task']][kind].append(t)
    expected = Path(tasks_file).read_text().split() if tasks_file else sorted(by)
    rows, verdict = {}, collections.Counter()
    for task in expected:
        o, n = by[task]['oracle'], by[task]['nop']
        ok_o = any(x['reward'] == 1 and not x['exception'] for x in o)
        ok_n = any(x['reward'] == 0 and x['tests_ran'] and not x['exception'] for x in n)
        status = ('pass' if ok_o and ok_n else 'not_run' if not o and not n else
                  'oracle_fail' if not ok_o and ok_n else 'nop_fail' if ok_o and not ok_n else 'both_fail')
        verdict[status] += 1
        rows[task] = {'status': status,
                      'oracle': [{k: x[k] for k in ('reward', 'exception', 'exception_message', 'tests_ran', 'trial')} for x in o],
                      'nop': [{k: x[k] for k in ('reward', 'exception', 'exception_message', 'tests_ran', 'trial')} for x in n]}
    res = {'jobs': str(jobs), 'n_tasks': len(expected), 'verdict': dict(verdict),
           'failing': sorted(t for t, r in rows.items() if r['status'] != 'pass'), 'tasks': rows}
    Path(out).write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps({k: res[k] for k in ('n_tasks', 'verdict', 'failing')}, indent=1))
    return res


REPO = Path(__file__).resolve().parents[2]
PROXY = {'http_proxy': 'http://proxy.internal:8080', 'https_proxy': 'http://proxy.internal:8080', 'HTTP_PROXY': 'http://proxy.internal:8080',
         'HTTPS_PROXY': 'http://proxy.internal:8080', 'no_proxy': 'localhost,127.0.0.1,localnet,.internal.cluster.internal'}


FREEZE_PATHS = ('ev2', 'gen', 'harbor_ns', 'synth', 'tb_agents', 'tbshared', 'inference')


def freeze_code(dest_root, paths=FREEZE_PATHS):
    """git archive of HEAD (committed code only, the listed top-level dirs) -> <dest_root>/<sha12>.tar, written
    locally and copied with O_DIRECT (page-cached /data writes stall on the shared host). The job unpacks it into its
    own scratch, so a running job never sees later edits."""
    import subprocess
    import tempfile
    sha = subprocess.run(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], check=True, capture_output=True,
                         text=True).stdout.strip()
    dest = Path(dest_root) / f'{sha[:12]}.tar'
    if not dest.exists():
        Path(dest_root).mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp) / dest.name
            subprocess.run(['git', '-C', str(REPO), 'archive', '--format=tar', '-o', str(local), 'HEAD', *paths],
                           check=True)
            part = dest.with_name(f'.{dest.name}.partial')
            subprocess.run(['dd', f'if={local}', f'of={part}', 'bs=64M', 'oflag=direct', 'status=none'], check=True)
            assert part.stat().st_size == local.stat().st_size
            part.replace(dest)
    return dest


def submit(out, bundle_tar, manifest, nconc, cpus, memory_gib, disk_gib, bid, tasks=None, dry_run=False,
           script='ev2/deepswe/gate_job.sh', batch='ev2-deepswe-gate', extra_env=None, code_tar=None):
    import subprocess
    sys_path = str(REPO)
    import sys
    if sys_path not in sys.path:
        sys.path.insert(0, sys_path)
    from tbshared.condor_cost import bad_nodes
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    code_tar = code_tar or freeze_code('/data/aai/evals2/deepswe/code')   # code_tar: an earlier freeze (A/B)
    exclude = sorted(set(bad_nodes()) | {'gpu132', 'gpu110', 'cpu105', 'cpu301', 'cpu208', 'gpu158'})
    req = ' && '.join(f'(TARGET.UtsnameNodename != "{n}")' for n in exclude)
    # extra_env: e.g. HARBOR_NS_OFFLINE_NO_PROXY=1, offline sandboxes (agent and verifier) without the cluster proxy
    # variables, which leak into tests that read them (httpx/gql/kombu: 6 oracle failures in gate g1)
    env = {'USER': 'user', 'PATH': '/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin', **PROXY, **(extra_env or {})}
    tail = ' '.join([str(out), str(bundle_tar), str(manifest or '-'), str(nconc)] + ([str(tasks)] if tasks else []))
    shell = ('C=$_CONDOR_SCRATCH_DIR/code; mkdir -p $C && tar -xf ' + str(code_tar) +
             f' -C $C && exec bash $C/{script} $C ' + tail)
    sub = out / ('gate.sub' if batch == 'ev2-deepswe-gate' else f'{batch.rsplit("-", 1)[-1]}.sub')
    sub.write_text(f'''universe = vanilla
executable = /bin/bash
arguments = "-c '{shell}'"
initialdir = {out}
output = {out}/condor.$(Cluster).out
error = {out}/condor.$(Cluster).err
log = {out}/condor.log
request_cpus = {cpus}
request_memory = {int(memory_gib * 1024)}
request_disk = {int(disk_gib)}G
+JobBatchName = "{batch}"
+MaxRuntime = 86400
+BypassLXCfs = "true"
getenv = false
environment = "{' '.join(f"{k}='{v}'" for k, v in env.items())}"
requirements = {req}
queue
''')
    print(sub.read_text())
    if dry_run:
        r = subprocess.run(['condor_submit', '-dry-run', '-', str(sub)], capture_output=True, text=True)
        print(r.stdout[-2000:], r.stderr[-2000:])
        return None
    r = subprocess.run(['condor_submit_bid', str(bid), str(sub)], capture_output=True, text=True, check=True)
    print(r.stdout)
    return r.stdout


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('summarize')
    s.add_argument('--jobs', required=True)
    s.add_argument('--out', required=True)
    s.add_argument('--tasks', help='task list file (expected tasks)')
    j = sub.add_parser('submit', help='submit the gate job (CPU) from a frozen copy of the committed code')
    j.add_argument('--out', required=True)
    j.add_argument('--bundle', required=True, help='the ORACLE bundle tar (with solution/)')
    j.add_argument('--manifest', required=True)
    j.add_argument('--tasks', help='subset task list')
    j.add_argument('--nconc', type=int, default=8, help='concurrent trials per agent (oracle and nop run side by side)')
    j.add_argument('--cpus', type=int, default=32)
    j.add_argument('--memory-gib', type=int, default=512)   # = cpus x 16: free under max(CPUs, GB/16)
    j.add_argument('--disk-gib', type=int, default=1500)
    j.add_argument('--bid', type=int, default=61)
    j.add_argument('--env', action='append', default=[], help='KEY=VALUE for the job (e.g. HARBOR_NS_OFFLINE_NO_PROXY=1)')
    j.add_argument('--code-tar', help='run an earlier frozen code tar instead of HEAD (code A/B probes)')
    j.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    if a.cmd == 'summarize':
        summarize(a.jobs, a.out, a.tasks)
    else:
        submit(a.out, a.bundle, a.manifest, a.nconc, a.cpus, a.memory_gib, a.disk_gib, a.bid, a.tasks, a.dry_run,
               extra_env=dict(e.split('=', 1) for e in a.env), code_tar=a.code_tar)


if __name__ == '__main__':
    main()
