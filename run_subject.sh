#!/bin/sh
# One People Snapshot subject end to end: prepare views, fit shape+pose, compare with researchers, outline overlay.
# (fit_detail.py is optional: on 4 subjects it raised silhouette overlap but made girths worse, see docs/body-measurement-notes.md.)
# Usage: sh run_subject.sh <subject> <run_name>
set -e
S=data/people_snapshot_public/$1; R=runs/$2
python prep_snapshot.py $S $R
python fit_real2.py $R $S
python compare_real.py $R $S
python overlay_real.py $R $S $R/overlay_fit.png
echo FINISHED $1
