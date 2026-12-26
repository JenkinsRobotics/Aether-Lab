# Series: Games: Drive

Levels 1 and 2 are built and measured. Levels 3 to 6 are planned.

The 19-neuron worm-layout network first became known for steering a car ("Neural circuit policies", Lechner, Hasani
and others, 2020), built from **liquid** neurons: neurons whose time constant follows their input. This series
rebuilds that demo with our own neuron, starting simple and getting harder, and compares the liquid setting with the
capacitor and no-leak settings on the same road.

## Levels

Every game in Aether Lab is a ladder of levels. A level adds one difficulty; a brain is only moved up when it passes
the level below, and each level keeps the same scorecard so brains can be compared across levels.

| Level | The road | What it adds |
|---|---|---|
| 1 | a straight lane, a few distance sensors to each edge | hold the middle |
| 2 | gentle curves at a fixed speed | steer ahead of the bend |
| 3 | sharp curves and changing lane width | a time constant that has to adapt |
| 4 | sensor noise and a sensor that drops out | staying steady when the input is wrong |
| 5 | the brain also sets its speed | two outputs, and a trade between fast and safe |
| 6 | a camera strip in place of distance sensors | seeing, as in the original demo |

## Episodes

Each has a `LESSON.md` (lesson plan and measured results) and a `SCRIPT.md` (video script plan). The game, the brains
and the scoring for every level are in [`drive.py`](drive.py); each episode folder has a `run.py` that runs its level.

| # | Episode | Level | Question | Headline measured result (200 unseen roads, real neuron, mean of 3 evolution seeds) |
|---|---|---|---|---|
| 1 | [Hold the lane](ep01_hold_the_lane/LESSON.md) | 1 | Can 19 neurons hold a car in the middle of a straight road, and does the neuron body matter? | Every evolved brain of every body completes 100.0% of roads. Offset from the centre: no leak 0.036 m, capacitor 0.057, liquid arms 0.079, liquid 0.096, capacitor arms 0.123; the hand-written rule 0.015. |
| 2 | [Curves](ep02_curves/LESSON.md) | 2 | Which body follows a bending road best, and which still drives with noisy sensors or at a speed it never practised? | At the evolved speed (10 m/s) offset: no leak 0.050 m, capacitor 0.056, liquid 0.129, liquid arms 0.139, capacitor arms 0.145; hand rule 0.018. Roads completed at 20 m/s, never driven: no leak 85.0%, hand rule 41.0%, capacitor 23.7%, liquid 11.5%, capacitor arms and liquid arms 0.0%. At sensor noise 0.1: liquid 100.0%, the other evolved bodies 95.0% to 97.7%, hand rule 26.0%. |
| 3 | [Output levels](ep03_output_levels/LESSON.md) | 2 | Is the −1 / 0 / +1 output what keeps the evolved brain jerkier and less centred than the hand rule? (weights stay −1 / 0 / +1) | Offset and steering change per step: band 0.050 m and 0.237; decimal motor only 0.047 and 0.248; graded on every neuron 0.022 and 0.009; bounded 0..1 0.021 and 0.011; signed bounded 0.024 and 0.011; hand rule 0.018 and 0.011. Roads completed at sensor noise 0.1: band 95.0%, graded 68.7%, bounded 0..1 97.2%, signed bounded 99.3%. With the capacitor, offset: band 0.056, graded 0.042, bounded 0..1 0.034, signed bounded 0.027. A tanh stand-in (not the real neuron): 0.017 and 0.010. |

What `liquid` means in this neuron: the decay of each capacitor arm on the senses is found by evolution instead of fixed.
It is a learned constant, one per arm for the whole layer; it does not follow the input as the paper's liquid
time-constant neuron does. Both lessons say this in full.

## Brains to compare at every level

- the 19-neuron worm layout with **liquid** neurons (the `liquid` knob of `neuron/universal_neuron.py`)
- the same layout with capacitor neurons (fixed leak) and with no-leak neurons
- larger and differently wired brains, from the size and structure sweep in Games: Worm

## What each episode will report

Distance driven before leaving the lane, time off-centre, steering smoothness, and how each holds up under the
level's own difficulty - measured by the real neuron on roads the brain never saw.
