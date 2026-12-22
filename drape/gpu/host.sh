#!/bin/bash
# The GPU host's side, the same on Colab and Kaggle (its files unpacked beside this one, the solver's tgz too):
#   bash host.sh setup                       the solver: release, our build of it (solver_rest_from_uv.tgz)
#   bash host.sh garment <job name> <fabric>  -> <out>/<job name>_worn.npz, _film.npz, log_<job name>.txt; if it fails, the films made so far (_sew_film, _film)
#   bash host.sh tests                       -> <out>/gpu_evidence.txt (for gates.py gpu)
set -e
here=$(cd "$(dirname "$0")" && pwd); rel=/content/ppf/ppf-contact-solver-2026-12-11-12-23-linux-x86_64; out=/kaggle/working; [ -d $out ] || out=/content
ours=target/cuda/release/rest_from_uv.txt      # what our build was made with; a machine still open may have an older one
if [ "$1" = setup ] && [ -e $rel/$ours ] && [ "$(cut -d" " -f2 $rel/$ours)" != "$(cd $here && python3 -c 'import build_solver; print(build_solver.mark("build_solver.py").split()[1])')" ]; then
  tar xzf $here/solver_rest_from_uv.tgz -C $rel/target/cuda/release; chmod 755 $rel/target/cuda/release/ppf-contact-solver
fi
if [ "$1" = setup ] && [ ! -e $rel/$ours ]; then
  mkdir -p /content/ppf; cd /content/ppf; curl -sSLO https://github.com/st-tech/ppf-contact-solver/releases/download/2026-12-11-12-23/$(basename $rel).tar.gz
  echo "5aa25047dd5a9cd120c53c608ec3fbadbee9b651292f4063155420a8e760b09a  $(basename $rel).tar.gz" | sha256sum -c; tar xzf $(basename $rel).tar.gz
  tar xzf $here/solver_rest_from_uv.tgz -C $rel/target/cuda/release; chmod 755 $rel/target/cuda/release/ppf-contact-solver
fi
cd $rel; ln -sfn $rel/bend_memory.txt /content/bend_memory.txt      # the share of its folds a cloth remembers: written here by ppf_crumple.py and ppf_tests.py (Python here may write only in this folder)
export PYTHONPATH=$rel PYTHONUNBUFFERED=1 LD_LIBRARY_PATH=$rel/bin:$LD_LIBRARY_PATH      # added to, not replaced: nvidia-smi needs what is there
export CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=uuid --format=csv,noheader | sed -n "${GPU:-1}p")      # Kaggle has two, the solver wants one named: GPU=2 for the other. One garment at a time: the solver refuses a second run, and there is one bend_memory.txt
target/cuda/release/ppf-contact-solver --probe
case $1 in
garment) rm -f $2_worn* $out/$2_worn*      # an earlier run of the same name must not be handed over as this one's
  python/bin/python3 $here/ppf_garment.py $here/$2.npz $3 $2_worn.npz > $out/log_$2.txt 2>&1 || { tail -5 $out/log_$2.txt; cp $2_worn_*film.npz $out/ || true; exit 1; }
  python/bin/python3 $here/ppf_crumple.py $here/$2.npz $3 $2_worn.npz >> $out/log_$2.txt 2>&1 || { tail -5 $out/log_$2.txt; cp $2_worn_*film.npz $out/ || true; exit 1; }
  grep -E '^(params|sew|seams|weld|wear|fine|settle|crumple|done)' $out/log_$2.txt; cp $2_worn.npz $2_worn_film.npz $out/;;
tests) : > $out/gpu_evidence.txt; for t in "- 0" "- 1" "bend 0" "stretch 0" "rest 0" "memory 0" "hem 0"; do set -- $t; f=$1; [ $f = - ] && f=
    echo "== FAULT=$f test $2" >> $out/gpu_evidence.txt; FAULT=$f python/bin/python3 $here/ppf_tests.py test $2 2>&1 | grep -v '^$' | grep -vE 'progress|build s|scene checks|>>>' >> $out/gpu_evidence.txt || true; tail -2 $out/gpu_evidence.txt; done;;
esac
