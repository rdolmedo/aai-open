#!/bin/bash
# Regrade job (CPU condor job; ev2.deepswe.regrade submit writes the .sub): Harbor's oracle agent over regrade.tar,
# whose tasks commit a candidate patch so the task's own collect hook and separate verifier grade it. From a FROZEN
# code copy unpacked in job scratch, as the gate job.
# usage: regrade_job.sh CODE_DIR OUT REGRADE_TAR - NCONC
set -uo pipefail
CODE=$1; OUT=$2; TAR=$3; NCONC=${5:-12}
SCR=${_CONDOR_SCRATCH_DIR:-/tmp/$USER/ev2-deepswe-regrade}
PY=/opt/aai/venvs/harbor/bin/python
export HARBOR_NS_LOCAL=$SCR/harbor_ns TMPDIR=$SCR/tmp HARBOR_NS_SHARED=/data/aai/tbench/harbor_ns
export PYTHONPATH=$CODE PYTHONNOUSERSITE=1
mkdir -p "$TMPDIR" "$SCR/b" "$OUT"
echo "regrade start $(date -u +%FT%TZ) host $(hostname) tar $TAR nconc $NCONC" | tee -a "$OUT/job.log"
tar -xf "$TAR" -C "$SCR/b"
ls "$SCR/b/tasks" | wc -l | sed 's/^/tasks /' | tee -a "$OUT/job.log"
cd "$CODE" || exit 2
AGENT=oracle bash gen/run_harbor.sh "$SCR/b/tasks" "$OUT/jobs" oracle http://127.0.0.1:9/v1 "$NCONC" > "$OUT/oracle.log" 2>&1
echo "oracle exit $? $(date -u +%FT%TZ)" | tee -a "$OUT/job.log"
"$PY" -m ev2.deepswe.regrade collect --out "$OUT" | tee -a "$OUT/job.log"
echo "regrade done $(date -u +%FT%TZ)" | tee -a "$OUT/job.log"
