# robotrack-sim2real-pilot

A pilot for an [OpenRSI](https://github.com/OpenRSI-Foundation/OpenRSI-Index) task proposal on choosing a training-data mix for point tracking.

We fine-tune an AllTracker model from it's Kubric-only checkpoint (`alltracker_kub.pth`) using Ai2's 50/50 Kubric + RoboTrack-15M recipe from [RoboTrack](https://github.com/allenai/robotrack) (commit `a731bd9`). The run is cut to 400 gradient updates of 8 clips each. Both models are scored on RoboTrack-Bench without Ego-Exo4D (265 clips). The fine-tuned model is the proposed task's reference baseline.

## Results

| Model | AJ | δavg | OA |
|---|---|---|---|
| `alltracker_kub.pth` (start, no fine-tuning) | 61.90 | 75.12 | 84.30 |
| 50/50 recipe, 400 × 8 clips | **62.56** | **76.07** | 84.30 |
| Change | +0.67 | +0.95 | 0.00 |

**By robot type (AJ):**

| Source | Clips | Ai2 reported (start) | Start (ours) | 50/50 | Change |
|---|---|---|---|---|---|
| DROID (Franka) | 167 | 60.19 | 60.14 | 61.08 | +0.94 |
| MolmoAct2 YAM | 24 | 68.66 | 68.67 | 69.19 | +0.52 |
| MolmoAct2 SO-100 | 24 | 61.10 | 61.14 | 60.68 | −0.46 |
| EgoVerse EVA (robot) | 25 | 66.71 | 66.84 | 67.80 | +0.96 |
| EgoVerse human | 25 | 62.78 | 62.89 | 62.69 | −0.21 |

- **The evaluation reproduces Ai2's numbers.** Our score for the unchanged start checkpoint matches Ai2's reported overall AJ for this clip set (61.90). Every robot type is within 0.13 AJ of their table.
- **The gain is not clip-sampling luck.** A bootstrap that resamples whole recordings gives a 95% interval of +0.09 to +1.12 AJ. Clips cut from the same recording move together, which is why the bootstrap resamples recordings rather than clips.
- **Every accuracy threshold improves.** δ improves from 1 to 16 px, with the largest gains at 2–8 px. OA is unchanged on average: it changes clip by clip, but the changes cancel out.

## Analysis

- **Where the gains are.** They concentrate on robot-arm video: DROID Franka +0.94, EVA +0.96, YAM +0.52. Human-hand video (−0.21) and SO-100 (−0.46) dip slightly.
- **Why that pattern fits.** RoboTrack-15M is Franka-only and contains no human hands. So a short fine-tune shifts the model toward arm motion and appearance.
- **Room for a data recipe.** Ai2's full 10k-step fine-tune reaches higher, with sim-to-real gains that vary by robot type. This is the space the proposed OpenRSI task asks an agent to explore by changing only the training mix.

## Setup

**Protocol**
- Start from `alltracker_kub.pth`.
- Ai2's 50/50 mix in four groups (`kubric_long`, `kubric_short`, `robotrack15m_long`, `robotrack15m_short`), 2 of 8 clip slots each.
- 400 weight updates, each accumulating 8 single-clip passes (`distributed.virtual_world_size=8`), for 3,200 clips total.
- No failed or skipped clips.

**Pinned revisions**
- RoboTrack: `a731bd9f1fe4fe742929cf14c7b58300c19899c3`
- RoboTrack-15M: `b2d8d24`
- AllTracker data: `6a9e547`
- AllTracker weights: `c8ba312`
- RoboTrack-Bench: `bc0dc38`

**Hardware and time**
- Compute: 1× A100-SXM4-40GB, 30 vCPUs, 200 GB RAM.
- Training: 36.8 min (5.52 s/update, 0.69 s/clip).
- Scoring: 65.5 min for 265 clips, while sharing the GPU with the start-checkpoint evaluation.

## Files

- `scripts/run_pilot.sh`: the full pipeline.
- `results/summary.txt`: headline scores and timing.
- `results/*.json`: per-clip scores for both models.
- `logs/train.log`, `logs/eval.log`, `logs/start_eval.log`, `logs/gpu_util.log`: run logs.
- `viz/*.mp4`: predicted tracks of the fine-tuned model drawn on 5 benchmark clips.

## Limitations

- **One training run.** The interval above covers which clips are in the benchmark, not run-to-run variation from sample order.
- **No compute-matched Kubric-only control.** Ai2's paper reports that continued Kubric-only training from the same checkpoint barely moves AJ, but this pilot did not rerun that.
- **Ego-Exo4D clips excluded.** Those videos need a separate licence, so the averages cover 265 of the benchmark's clips.
- **Short run.** 400 updates is a small fraction of Ai2's fine-tune, so larger gains are likely with further training.

## Credits and licenses

- Code, models and data: [RoboTrack](https://github.com/allenai/robotrack) and RoboTrack-15M / RoboTrack-Bench (Ai2), and [AllTracker](https://github.com/aharley/alltracker) (Harley et al.). See their repositories for terms.
- Videos in `viz/` are benchmark clips with predicted tracks drawn on top:
  - Four come from [DROID](https://droid-dataset.github.io/) (CC BY 4.0).
  - `human_scale_bimanual_*.mp4` comes from EgoVerse (CC BY-SA 4.0) and is shared under CC BY-SA 4.0.
- Scripts in this repository: MIT.