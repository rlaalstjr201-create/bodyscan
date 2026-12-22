#!/bin/bash
# bash redress.sh <job name> <fabric> "<out name> <memory> <lift> <friction> [pose.npz or -] [seam depth]" ...   redress.py for each, one after another
set -e
here=$(cd "$(dirname "$0")" && pwd); j=$1; fabric=$2; shift 2
bash $here/host.sh setup
rel=/content/ppf/ppf-contact-solver-2026-12-11-12-23-linux-x86_64; out=/kaggle/working; [ -d $out ] || out=/content
cd $rel; ln -sfn $rel/bend_memory.txt /content/bend_memory.txt
export PYTHONPATH=$rel:$here PYTHONUNBUFFERED=1 LD_LIBRARY_PATH=$rel/bin:$LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=uuid --format=csv,noheader | sed -n 1p)
bad=0; for v in "$@"; do set -- $v; n=$1; pose=${5:--}; [ "$pose" = - ] || pose=$here/$pose; beside=${6:-0}
  python/bin/python3 $here/redress.py $here/$j.npz $fabric $here/${j}_worn.npz $n.npz $2 $3 $4 $pose $beside > $out/log_$n.txt 2>&1 || { echo "== $n"; tail -5 $out/log_$n.txt; bad=1; continue; }
  echo "== $n"; grep -E "^(crumple|wear|done)" $out/log_$n.txt; cp $n.npz $out/; done; exit $bad
