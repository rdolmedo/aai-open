#!/bin/bash
# Oracle gate job (CPU condor job; ev2.deepswe.gate submit writes the .sub). Runs, from a FROZEN code copy:
#   1. ev2.deepswe.exposure  (own-package exposure IF the package proxy were on; cluster proxy; in the background)
#   2. Harbor oracle and nop trials over every task of the oracle bundle, harbor_ns, in parallel
#   3. ev2.deepswe.gate summarize -> $OUT/gate.json
# usage: gate_job.sh CODE_DIR OUT ORACLE_TAR MANIFEST NCONC_EACH [TASK_LIST]  (CODE_DIR: the frozen tar unpacked in job scratch)
set -uo pipefail
CODE=$1; OUT=$2; TAR=$3; MANIFEST=$4; NCONC=${5:-8}; LIST=${6:-}
SCR=${_CONDOR_SCRATCH_DIR:-/tmp/$USER/ev2-deepswe-gate}
PY=/opt/aai/venvs/harbor/bin/python
export HARBOR_NS_LOCAL=$SCR/harbor_ns TMPDIR=$SCR/tmp HARBOR_NS_SHARED=/data/aai/tbench/harbor_ns
export PYTHONPATH=$CODE PYTHONNOUSERSITE=1
mkdir -p "$TMPDIR" "$SCR/b" "$OUT"
echo "gate start $(date -u +%FT%TZ) host $(hostname) code $CODE tar $TAR nconc $NCONC" | tee -a "$OUT/job.log"
tar -xf "$TAR" -C "$SCR/b"
if [ -n "$LIST" ]; then   # subset: keep only the listed tasks
  for d in "$SCR"/b/tasks/*; do grep -qx "$(basename "$d")" "$LIST" || rm -rf "${d:?}"; done
fi
ls "$SCR/b/tasks" > "$OUT/tasks.txt"
cd "$CODE" || exit 2
"$PY" -m ev2.deepswe.exposure --manifest "$MANIFEST" --scratch "$SCR/repos" --out "$OUT/exposure.json" \
  > "$OUT/exposure.log" 2>&1 &
EXPO=$!
AGENT=oracle bash gen/run_harbor.sh "$SCR/b/tasks" "$OUT/jobs" oracle http://127.0.0.1:9/v1 "$NCONC" \
  > "$OUT/oracle.log" 2>&1 &
ORA=$!
AGENT=nop bash gen/run_harbor.sh "$SCR/b/tasks" "$OUT/jobs" nop http://127.0.0.1:9/v1 "$NCONC" \
  > "$OUT/nop.log" 2>&1 &
NOP=$!
wait $ORA; echo "oracle exit $? $(date -u +%FT%TZ)" | tee -a "$OUT/job.log"
wait $NOP; echo "nop exit $? $(date -u +%FT%TZ)" | tee -a "$OUT/job.log"
wait $EXPO; echo "exposure exit $? $(date -u +%FT%TZ)" | tee -a "$OUT/job.log"
"$PY" -m ev2.deepswe.gate summarize --jobs "$OUT/jobs" --out "$OUT/gate.json" --tasks "$OUT/tasks.txt" \
  | tee -a "$OUT/job.log"
df -h "$SCR" | tee -a "$OUT/job.log"
du -sh "$HARBOR_NS_LOCAL" 2>/dev/null | tee -a "$OUT/job.log"
echo "gate done $(date -u +%FT%TZ)" | tee -a "$OUT/job.log"
