#!/bin/bash
# Run a command with the GPU's SMs capped by CUDA MPS (emulates a smaller GPU of the same architecture, e.g. 64% of the
# 1660 SUPER's 22 SMs = 14 SMs = GTX 1650). Memory bandwidth is NOT capped. Private pipe dir: other CUDA processes are unaffected.
# usage: mps_sm.sh PERCENT cmd...
pct=$1; shift
S=${TMPDIR:-/tmp}/bantam-mps; mkdir -p $S/pipe $S/log
export CUDA_MPS_PIPE_DIRECTORY=$S/pipe CUDA_MPS_LOG_DIRECTORY=$S/log
nvidia-cuda-mps-control -d || { echo "MPS daemon failed"; exit 1; }
export CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=$pct
"$@"; rc=$?
echo quit | nvidia-cuda-mps-control
exit $rc
