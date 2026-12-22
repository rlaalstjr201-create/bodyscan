#!/bin/bash
# crumple.py's host side: crumple.sh <job> <fabric> <radius:memory> ...   (dresses the job first unless <job>_worn.npz came along)
set -e
here=$(pwd); out=/kaggle/working; job=$1; fab=$2; shift 2
bash host.sh setup; rel=/content/ppf/ppf-contact-solver-2026-12-11-12-23-linux-x86_64
if [ ! -e ${job}_worn.npz ]; then bash host.sh garment $job $fab; cp $out/${job}_worn.npz .; fi
tar xzf memory_solver.tgz -C $rel/target/cuda/release; chmod 755 $rel/target/cuda/release/ppf-contact-solver
cd $rel; export PYTHONPATH=$rel PYTHONUNBUFFERED=1 LD_LIBRARY_PATH=$rel/bin:$LD_LIBRARY_PATH; ln -sfn $out got;      # straight to where it comes down from: what is done is kept if the time runs out
 ln -sf $rel/bend_memory.txt /content/bend_memory.txt; rm -f bend_memory.txt; echo 1 > bend_memory.txt
export CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=uuid --format=csv,noheader | head -1)
python/bin/python3 $here/crumple.py $here/$job.npz $here/${job}_worn.npz $fab got "$@" > $out/log.txt 2>&1 || { tail -c 3000 $out/log.txt; exit 1; }
grep -E '^(crumple|wear)' $out/log.txt
