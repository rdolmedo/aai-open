"""How each eval attempt's agent ended, for every slot of a campaign: the infra-failure audit (coordinator, 12-05).

Sources, per attempt (`eval/raw/<uid>/harbor/<trial>/`):
- Pi's native session file `agent/pi/sessions/*.jsonl`, written by Pi itself: the last assistant message's
  `stopReason` ('stop', 'toolUse', 'error' + `errorMessage`). This is the arbiter.
- `agent/pi.txt`, Pi's stdout through `tee`. When Lustre fails a write (`tee: /logs/agent/pi.txt: Input/output
  error`), tee exits, Pi's stdout breaks and Pi dies mid-task (NonZeroAgentExitCodeError). pi.txt then stops early,
  so it is a fallback only. An attempt whose session ended with 'stop' before such a failure finished normally.
- `result.json` exception_info: AgentTimeoutError, and the agent's stderr (the tee EIO).

Classes:
  stop               the agent finished on its own
  timeout            AgentTimeoutError: the 21,600 s limit, graded as officially
  compaction_failed  arm C only: the guard answered an overflow ("compact the conversation and continue") and Pi's
                     summary request hit the summary token cap, so Pi stopped with the error. The protocol's own end
                     (the model failed to summarize within budget), graded as is
  eio                Lustre EIO killed the agent: infrastructure, re-run, never scored
  endpoint_error     the model endpoint failed (connection error, HTTP 5xx): infrastructure, re-run
  error              anything else (reason given): reviewed by hand
  unknown            no readable terminal event

Arm C rows shared from arm F are skipped (they are arm F's attempt).

  python -m evals2.swesci.audit_terminal ROOT... --out results/terminal-audit.json
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

def lines(path: Path):
    """Every line (the final agent_end line holds the whole conversation, so a tail misses the last message_end)."""
    with path.open('rb') as f:
        for raw in f:
            yield raw.decode('utf-8', 'replace').rstrip('\n')


def last_assistant(events) -> dict | None:
    last = None
    for ev in events:
        m = ev.get('message') or {}
        if ev.get('type') in ('message', 'message_end') and m.get('role') == 'assistant':
            last = m
    return last


def json_lines(path: Path, prefix: str | None = None):
    for line in lines(path):
        if prefix and not line.startswith(prefix):
            continue
        try:
            yield json.loads(line)
        except ValueError:
            continue


def terminal(raw: Path) -> dict:
    trials = sorted(p for p in (raw / 'harbor').glob('*__*') if p.is_dir()) if (raw / 'harbor').is_dir() else []
    if not trials:
        return {'class': 'unknown', 'reason': 'no harbor trial dir'}
    trial = trials[-1]
    out = {'trial': trial.name}
    exc_type, exc_msg = None, ''
    try:
        info = json.loads((trial / 'result.json').read_text()).get('exception_info') or {}
        exc_type, exc_msg = info.get('exception_type'), info.get('exception_message') or ''
    except (OSError, ValueError):
        pass
    tee_eio = 'Input/output error' in exc_msg
    out.update(exception=exc_type, tee_eio=tee_eio or None)
    if exc_type == 'AgentTimeoutError':
        return {**out, 'class': 'timeout'}
    sessions = sorted((trial / 'agent' / 'pi' / 'sessions').glob('*.jsonl'))
    last, source = None, None
    if sessions:
        last, source = last_assistant(json_lines(sessions[-1])), 'session'
    stdout_last = None
    if (last is None or last.get('stopReason') != 'stop') and (trial / 'agent' / 'pi.txt').is_file():
        # Pi's own write can fail too (EIO on the session file): then only its stdout has the error
        stdout_last = last_assistant(json_lines(trial / 'agent' / 'pi.txt', '{"type":"message_end"'))
        if last is None:
            last, source = stdout_last, 'pi.txt'
    if last is None:
        return {**out, 'class': 'eio' if tee_eio else 'unknown', 'reason': 'no assistant message'}
    stop, err = last.get('stopReason'), last.get('errorMessage') or ''
    if stop != 'stop' and stdout_last and (stdout_last.get('stopReason') == 'stop'
                                           or (stdout_last.get('errorMessage') and not err)):
        # the session file stopped early (its write failed) but stdout has the real end
        stop, err, source = stdout_last.get('stopReason'), stdout_last.get('errorMessage') or '', 'pi.txt'
    out.update(source=source, stop_reason=stop, error=err[:200] or None)
    if stop == 'stop':
        return {**out, 'class': 'stop'}
    if 'EIO' in err or 'i/o error' in err.lower() or tee_eio:
        return {**out, 'class': 'eio'}
    if 'exceeds the context window' in err:
        return {**out, 'class': 'compaction_failed'}
    if 'Connection error' in err or err.startswith('5') or exc_type == 'NetworkConnectionError':
        return {**out, 'class': 'endpoint_error'}
    return {**out, 'class': 'error', 'reason': f'{stop}: {err[:120]} ({exc_type})'}


def canonical_generation(rec: dict) -> dict | None:
    gens = rec.get('generations') or []
    if rec.get('canonical_id'):
        g = next((g for g in gens if g.get('id') == rec['canonical_id']), None)
        if g:
            return g
    done = [g for g in gens if g.get('reward') is not None and not g.get('infrastructure_failure')]
    return done[-1] if done else None


def audit(root: Path) -> list[dict]:
    man = json.loads((root / 'eval' / 'manifest.json').read_text())
    rows = []
    for rec in man['records']:
        base = {'campaign': str(root), 'task': rec['task'], 'attempt': rec['attempt'], 'resolved': bool(rec.get('resolved'))}
        if rec.get('shared_from'):
            rows.append({**base, 'class': 'shared'})
            continue
        g = canonical_generation(rec)
        if g is None:
            rows.append({**base, 'class': 'unknown', 'reason': 'no finished generation'})
            continue
        exp = g.get('trajectory_export') or {}
        rows.append({**base, 'uid': g['id'], 'export_usable': exp.get('usable'),
                     **terminal(root / 'eval' / 'raw' / g['id'])})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('roots', nargs='+', type=Path)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    rows = [r for root in a.roots for r in audit(root)]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_suffix('.partial')
    tmp.write_text(json.dumps(rows, indent=1) + '\n')
    tmp.rename(a.out)
    for root in a.roots:
        mine = [r for r in rows if r['campaign'] == str(root)]
        print(root.name, dict(collections.Counter(r['class'] for r in mine)))
        for r in mine:
            if r['class'] not in ('stop', 'timeout', 'shared'):
                print(f"  {r['task']} a{r['attempt']} {r['class']} resolved={r['resolved']} "
                      f"{(r.get('reason') or r.get('error') or '')[:90]}")


if __name__ == '__main__':
    main()
