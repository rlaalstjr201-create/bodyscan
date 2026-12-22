#!/bin/bash
# fold_probe.py on the GPU host; beside host.sh
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd)
bash $here/host.sh setup
rel=/content/ppf/ppf-contact-solver-2026-12-11-12-23-linux-x86_64; out=/kaggle/working
cd $rel; ln -sfn $rel/bend_memory.txt /content/bend_memory.txt
export PYTHONPATH=$rel PYTHONUNBUFFERED=1 LD_LIBRARY_PATH=$rel/bin:$LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=uuid --format=csv,noheader | sed -n 1p)
rm -f fold_probe.npz $out/fold_probe.npz; PYTHONPATH=$PYTHONPATH:$here python/bin/python3 $here/fold_probe.py fold_probe.npz 2>&1 | grep -E "^[a-z0-9]+: |Error|assert" | tee $out/log.txt; cp fold_probe.npz $out/
