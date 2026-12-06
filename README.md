# robotrack-sim2real-pilot

Pilot study for an OpenRSI task proposal built on Ai2's [RoboTrack](https://github.com/allenai/robotrack) (commit `a731bd9`).
It fine-tunes AllTracker from the Kubric-only checkpoint `alltracker_kub.pth` with Ai2's 50/50 Kubric + RoboTrack-15M recipe,
truncated to 400 updates x 8 clips (3,200 clips) on one A100 via gradient accumulation (`distributed.virtual_world_size=8`).
The result is scored on RoboTrack-Bench without Ego-Exo4D (265 clips) and becomes the task's baseline.
Training and eval wall times give the cost per round; all data, model and benchmark downloads are pinned to fixed revisions.

## Run

On a fresh Lambda 1x A100 instance (Lambda Stack):

```bash
tmux new -s pilot
gh auth login                                   # install with `sudo apt-get install -y gh` if missing
git config --global user.name "<name>" && git config --global user.email "<email>"
git clone https://github.com/Dileep8817/robotrack-sim2real-pilot.git && cd robotrack-sim2real-pilot
bash scripts/run_pilot.sh
```

The script sets up `~/robotrack`, downloads data (~60 GB), trains, evaluates, writes `results/summary.txt`,
and commits `results/` and `logs/` to `main`. Terminate the instance afterwards.
