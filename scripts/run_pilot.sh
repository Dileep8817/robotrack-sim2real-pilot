#!/usr/bin/env bash
# Pilot: fine-tune alltracker_kub.pth on the 50/50 Kubric + RoboTrack-15M recipe (400 updates x 8 clips, 1 GPU),
# score on RoboTrack-Bench (no Ego-Exo4D), commit logs + results.
# Before running, on a fresh Lambda 1x A100:
#   ssh ubuntu@<ip>
#   tmux new -s pilot
#   sudo apt-get install -y gh            # if gh is missing
#   gh auth login                         # HTTPS, "authenticate Git" = yes
#   git config --global user.name "<name>" && git config --global user.email "<email>"
#   git clone https://github.com/Dileep8817/robotrack-sim2real-pilot.git && cd robotrack-sim2real-pilot
#   bash scripts/run_pilot.sh
# Afterwards, terminate the instance.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
RT="$HOME/robotrack"
RT_COMMIT=a731bd9f1fe4fe742929cf14c7b58300c19899c3
EXP=pilot_5050_400x8
STEPS=400
VWS=8
mkdir -p "$REPO/logs" "$REPO/results"
trap 'cd "$REPO" && git add logs results && git commit -qm "Pilot logs (failed run)" && git push -q origin main' ERR

# 1. RoboTrack code at the pinned commit
[ -d "$RT/.git" ] || git clone https://github.com/allenai/robotrack.git "$RT"
git -C "$RT" checkout "$RT_COMMIT"
cd "$RT"

# 2. venv on top of Lambda's torch
python3 -m venv --system-site-packages .venv || { sudo apt-get update && sudo apt-get install -y python3-venv && python3 -m venv --system-site-packages .venv; }
source .venv/bin/activate
pip install -U pip setuptools wheel
pip install -e ".[train]"
pip install -U "huggingface_hub[cli]"
pip install -U brotli zstandard
pip uninstall -y numpy || true; pip install --no-deps "opencv-python<4.11"  # Lambda torch/scipy need NumPy 1.x

# 3. Data and start weights, pinned revisions
hf download allenai/RoboTrack-15M --repo-type dataset \
  --revision b2d8d2417b70c4ed87e76c8d7e682e491548dbb7 --local-dir data/RoboTrack-15M
if [ ! -d data/alltracker/kubric_au ] || [ ! -d data/alltracker/ce64/kublong ]; then
  hf download aharley/alltracker_data kubric_au.tar.gz ce64_kub_aa ce64_kub_ab ce64_kub_ac --repo-type dataset \
    --revision 6a9e547d577532988445eb7eea7e059b26a2b021 --local-dir data/alltracker_tars
  mkdir -p data/alltracker
  cat data/alltracker_tars/ce64_kub_a{a,b,c} > data/alltracker_tars/ce64_kub.tar.gz
  tar xf data/alltracker_tars/kubric_au.tar.gz -C data/alltracker
  tar xf data/alltracker_tars/ce64_kub.tar.gz -C data/alltracker
  rm -rf data/alltracker_tars
fi
test -d data/alltracker/kubric_au && test -d data/alltracker/ce64/kublong
hf download aharley/alltracker alltracker_kub.pth \
  --revision c8ba31225828cab9ec512d0627f0f826e641a877 --local-dir ckpt
# bench.download() has no revision arg, so fetch the pinned revision here and run eval without --download
hf download allenai/RoboTrack-Bench --repo-type dataset --exclude "*/point_tracks_preview.mp4" \
  --revision bc0dc38cafc0737505c42592401efa342c3f4fa5 --local-dir data/RoboTrack-Bench

# 4. Train (1 GPU, 8 virtual ranks = 8 clips per update), GPU util logged alongside
nvidia-smi dmon -s u > "$REPO/logs/gpu_util.log" &
DMON=$!
trap 'kill $DMON 2>/dev/null || true' EXIT
T0=$(date +%s)
torchrun --nproc_per_node=1 -m robotrack.training.train \
  kubric_root=data/alltracker robotrack15m_root=data/RoboTrack-15M \
  checkpoint.restore_ckpt=ckpt/alltracker_kub.pth distributed.virtual_world_size=$VWS \
  training.num_steps=$STEPS checkpoint.save_every_n_steps=200 exp_name=$EXP 2>&1 | tee "$REPO/logs/train.log"
TRAIN_S=$(( $(date +%s) - T0 ))
kill $DMON 2>/dev/null || true

# 5. Evaluate on RoboTrack-Bench (265 clips without Ego-Exo4D)
T0=$(date +%s)
python -m robotrack.eval_alltracker --checkpoint runs/$EXP/checkpoints/final_model.pth \
  --data-root data/RoboTrack-Bench --skip-missing-egoexo4d \
  --out "$REPO/results/$EXP.json" 2>&1 | tee "$REPO/logs/eval.log"
EVAL_S=$(( $(date +%s) - T0 ))

# 6. Summary
SCORES=$(python3 -c "import json,sys; d=json.load(open(sys.argv[1])); m=d['mean']; \
print(f\"{m['aj']:.2f} {m['d_avg']:.2f} {m['oa']:.2f} {d['n_clips']}\")" "$REPO/results/$EXP.json")
read -r AJ DAVG OA NCLIPS <<< "$SCORES"
{
  echo "experiment: $EXP (alltracker_kub.pth, 50/50 Kubric + RoboTrack-15M, $STEPS updates x $VWS clips)"
  echo "RoboTrack-Bench ($NCLIPS clips, no Ego-Exo4D): AJ $AJ  d_avg $DAVG  OA $OA"
  echo "train wall time: ${TRAIN_S} s"
  echo "s/update: $(awk "BEGIN{printf \"%.2f\", $TRAIN_S/$STEPS}")"
  echo "s/clip: $(awk "BEGIN{printf \"%.3f\", $TRAIN_S/($STEPS*$VWS)}")"
  echo "eval wall time: ${EVAL_S} s"
  echo "gpu: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
  echo "robotrack commit: $(git -C "$RT" rev-parse HEAD)"
} | tee "$REPO/results/summary.txt"

# 7. Commit logs + results only
cd "$REPO"
git add results/ logs/
git commit -m "Pilot: 50/50 recipe, 400x8 from alltracker_kub"
git push origin main
