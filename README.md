# Rocket thrust from plume video: does ML help?

Follow-up (2026-12-25) to https://x.com/astrorahul_/status/2136292307087290383, where Opus 5.6
estimated a Launcher E-2 engine at 25,800 +/- 2,400 lbf from video alone.

The code, analysis and this README were produced by Claude (Opus 5.6, in Claude Code), directed by goruck.

## Conclusion
No demonstrated gain from neural nets on real footage. A full-plume net halved the plume-to-thrust
error on simulated plumes (7.3% -> 3.5%), but was worse than plain shock matching on real telemetry.
One calibrated firing helps far more than a better network.

### Scored against telemetry (Launcher, Mojave, 2024-12-12; thrust 22.56 -> 24.82 klbf, +10.0%)
Assumes 400 mm nozzle, 91.5 kPa. Calibration used the last 8 s of the same shot.

| Method | Climb | Absolute error | Error after 1-point calibration |
|---|---|---|---|
| Simulation matching (post's approach) | +7.3% | -8% | 0.9% |
| Physics-aware net, shocks only | +7.2..7.4% | -7..-8% | 0.9-1.0% |
| Hardened net, shocks + outline | +6.4..7.8% | -7..-8% | 1.2-2.2% |
| Hardened full-plume net | +7.4..10.6% | -12..-14% | 1.3-1.6% |
| Original full-plume net | +3.1..6.8% | -12..-14% | 1.8-2.9% |
| Textbook (Prandtl-Pack) | +5.0% | -19% | 1.9% |
| Constant thrust | 0% | n/a | 4.1% |

### Time series (simulated)
Exact limit: single frame 7.3%; 300 frames with independent noise 6.2%; with mostly fixed noise 7.4%.
The GRU did not beat this. The "average all frames" net in ts.py was undertrained; use lim.py instead.

## Facts found
- Nozzle exit: 410 mm published (2019; inside/outside not stated); post measured 395 +/- 8 mm;
  from Isp 290 s SL / 327 s vac about 396-405 mm. Inside diameter not confirmed.
- Test site for the post's footage is almost certainly Mojave (~850 m, ~91.5 kPa), NOT Stennis.
- The telemetry firing is probably not the same firing as the post's footage.

## Limits
One firing, one camera. Viewing angle came from the nozzle rim (3% scale error = ~4% thrust).
The solver is inviscid and steady, and fails for strongly over-expanded jets.
The "physics-aware" net has the thrust equation built in; it is not a full PDE-residual PINN.
real.py / results/real*.log report lbf at SEA LEVEL (wrong site): multiply by 0.903 for Mojave.

## Layout
- jet/solver.py   batched GPU jet solver; check.py validates it against the post's candidates
- jet/gen.py      training simulations -> jet/d*.pt (seeds 2-6 used; d0/d1 are the shorter first run)
- jet/est.py      simulated comparison; ts.py, lim.py time-series tests
- jet/extract.py, real.py       post's footage
- jet/tele.py, tele2.py, telenet.py, telebase.py   telemetry firing
- video/, launcher/   source videos and extracted frames;  results/   logs

## Rerun
    PY=~/src/gpu-bench/vllm-venv/bin/python      # torch, numpy, opencv
    P=~/src/plume-thrust
    CUDA_VISIBLE_DEVICES=0 $PY -I $P/jet/telenet.py $P/jet 0 orig     # or: hard
    $PY -I $P/jet/telebase.py $P/jet 0 orig                          # baselines
    # to redo frame extraction first:
    cd $P/launcher && mkdir -p fr && ffmpeg -i o.mp4 -vf fps=4 fr/%04d.png
    $PY -I $P/jet/tele.py && $PY -I $P/jet/tele2.py $P/jet

## Files not in git
- `jet/d*.pt` (simulated jets): `$PY -I $P/jet/gen.py $P/jet SEED 16384` for seeds 2-6 (about 15-40 s each).
  gen.py now uses the 12-diameter domain; the original d0/d1 used 10, and only diag.py reads d0.
- `video/v.mp4`: video from the X post linked at the top. `launcher/o.mp4`: video from
  https://x.com/launcher/status/1890262090776211858
- Extracted frames (`*.png`): made from those videos with ffmpeg. extract.py reads
  `video/r/s66.png` and `video/r/w{122,124,126,128,130,132,134,162,164,166}.png`, where the
  number is the time in seconds: `ffmpeg -ss 66 -i v.mp4 -frames:v 1 r/s66.png`

## License
MIT, see [LICENSE](LICENSE). The source videos are not included and belong to their owners.
