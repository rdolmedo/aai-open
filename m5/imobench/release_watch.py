"""Release our Lightning engines when generation ends (runs as a condor job, never a local loop).

Every 60 s:
  - when none of the --jobs (the eval_gen jobs using the engines) is in the queue any more, release every engine in
    --names (tbshared.serving.release: condor_rm of its job.json job, only if ours) and exit;
  - an engine whose /metrics show nothing running or waiting for > --idle-min minutes while it is ready is released
    early (the cluster rule: an engine idle > 15 min is released), unless --keep-idle.

  python -m m5.imobench.release_watch --names A,B --jobs 18069644,18069591 [--idle-min 15]
  --jobs file:PATH re-reads the job ids (one per line) every minute, so a later resume job can be added.
"""
import argparse
import json
import subprocess
import time
import urllib.request

from tbshared import serving


def in_queue(job):
    r = subprocess.run(['condor_q', str(job), '-af', 'JobStatus'], capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        return True          # unknown: assume still there
    st = r.stdout.split()
    return bool(st) and st[0] not in ('3', '4')   # 3 removed, 4 completed


def busy(name):
    """(ready, running+waiting) of an engine; (False, None) when not ready."""
    e = serving.endpoint(name)
    if not e:
        return False, None
    total = 0.0
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for u in e['urls']:
        try:
            text = opener.open(u.rstrip('/').removesuffix('/v1') + '/metrics', timeout=20).read().decode()
        except OSError:
            return True, None
        for line in text.splitlines():
            if line.startswith(('vllm:num_requests_running', 'vllm:num_requests_waiting{')):
                try:
                    total += float(line.rsplit(' ', 1)[1])
                except ValueError:
                    pass
    return True, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--names', required=True)
    ap.add_argument('--jobs', required=True)
    ap.add_argument('--idle-min', type=float, default=15)
    ap.add_argument('--keep-idle', action='store_true')
    a = ap.parse_args()
    names = a.names.split(',')
    idle_since = {}
    released = set()
    jobs = []
    while True:
        if a.jobs.startswith('file:'):
            try:
                jobs = [x.split('#')[0].strip() for x in open(a.jobs[5:]).read().splitlines()]
                jobs = [x for x in jobs if x]
            except OSError:
                pass                       # unreadable: keep the last list
        else:
            jobs = a.jobs.split(',')
        live = [j for j in jobs if in_queue(j)]
        if not live:
            for n in names:
                if n not in released:
                    print(time.strftime('%H:%M:%S'), 'release', n, json.dumps(serving.release(n, 'ev2-imoab generation ended')), flush=True)
            print('DONE: all eval_gen jobs left the queue', flush=True)
            return
        for n in names:
            if n in released:
                continue
            ready, load = busy(n)
            if ready and load == 0:
                idle_since.setdefault(n, time.time())
                if not a.keep_idle and time.time() - idle_since[n] > a.idle_min * 60:
                    print(time.strftime('%H:%M:%S'), 'release idle', n,
                          json.dumps(serving.release(n, f'ev2-imoab idle > {a.idle_min} min')), flush=True)
                    released.add(n)
            else:
                idle_since.pop(n, None)
        time.sleep(60)


if __name__ == '__main__':
    main()
