#!/bin/bash
# bash tape.sh <fabric> <times> <job name> ...   tape.py on garments worn before (<job name>_worn.npz beside host.sh)
set -e
here=$(cd "$(dirname "$0")" && pwd); fabric=$1; times=$2; shift 2
bash $here/host.sh setup
rel=/content/ppf/ppf-contact-solver-2026-12-11-12-23-linux-x86_64; out=/kaggle/working; [ -d $out ] || out=/content
cd $rel; ln -sfn $rel/bend_memory.txt /content/bend_memory.txt
export PYTHONPATH=$rel:$here PYTHONUNBUFFERED=1 LD_LIBRARY_PATH=$rel/bin:$LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=uuid --format=csv,noheader | sed -n 1p)
bad=0; for j in "$@"; do rm -f $out/${j}_worn.npz; cp $here/${j}_worn.npz .
  python/bin/python3 $here/tape.py $here/$j.npz $fabric ${j}_worn.npz $times > $out/log_$j.txt 2>&1 || { tail -5 $out/log_$j.txt; bad=1; continue; }
  grep -E "^(points|crumple|wear|done)" $out/log_$j.txt; cp ${j}_worn.npz $out/; done; exit $bad
