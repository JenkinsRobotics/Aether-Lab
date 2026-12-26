# Games: Drive, episode 3: Output levels

**Difficulty:** 3 of 5

## The question

Every brain in this series so far sends −1, 0 or +1 from every neuron, the motor neuron included, so the car can only be told "hard left", "straight" or "hard right" (averaged over 4 ticks). Is that what keeps the evolved brains less centred and far jerkier than the hand-written rule? Does a neuron need to send a number?

This is a question about what a neuron **sends**. The weights stay −1 / 0 / +1 in every arm.

## The idea

Take episode 2's road, its 19-neuron worm layout and its evolution, unchanged, and change one thing: the output rule. Then add the owner's two follow-up ideas: an output that is bounded with a nominal middle level, and the same outputs together with the capacitor.

The owner's reasoning for the bounded outputs, in plain words: the neuron's default output was meant to be a level between 0 and 1. If a neuron only ever sends 0 or 1 (or −1 / 0 / +1), the neuron after it gets no use from its capacitor: it has to keep its capacitor short just to see the sender's maximum. If instead a neuron normally sits around 0.5 to 0.7, it has headroom: it can jump to 1 for something intense, and that jump forces the next neuron to notice. So a bounded output with a nominal middle level should work with the downstream capacitor. The episode measures whether evolved brains do this.

## Lesson plan

| Step | What happens |
|---|---|
| Concept | The same charge can be sent as three levels, as a level of 0 or above, or as a bounded level. What reaches the next neuron, and the steering, is different in each case. |
| See | The steering command of each brain on the same road, and a bar for every neuron's output level. |
| Touch | Switch the output rule; switch between no leak and capacitor; add sensor noise; change the speed. |
| Prove | Read offset from the centre and steering change against the hand-written rule, then the noise and speed tables. |

## Run it

```bash
python3 labs/games-drive/ep03_output_levels/run.py            # evolve + score (CPU, 2 processes)
python3 labs/games-drive/ep03_output_levels/run.py tables     # results.json as the tables below
```

Code: `run.py` in this folder runs the section "EPISODE 3" of `../drive.py`. Numbers the script prints are saved in `results.json`; the printed output of the run is in `log.txt`. The tables below are the output of `run.py tables`.

What was run for this lesson: one run of `run.py` on 2 CPU processes. `log.txt` prints 2464 s for the evolutions and 424 s for scoring 31 drivers.

## Saved networks

In `models/`: `champions.pt` (the champion of every arm and evolution seed, and each arm's training history).

## The output rules

`v` is a neuron's charge, `T` its threshold.

| Rule | What the neuron sends | Where it comes from |
|---|---|---|
| band | −1 / 0 / +1 | the Universal neuron's `steady band` |
| graded ("decimal") | relu(v − T): 0 below the threshold, then a level with no upper limit | the Universal neuron's `graded` |
| bounded 0..1 | clamp(v / 2T, 0, 1): 0.5 exactly at the threshold, 1 at twice the threshold | built from 2 real `graded` neurons per unit |
| signed bounded | clamp(v / 2T, −1, +1): +0.5 at the threshold, −0.5 at minus the threshold, ±1 at twice | built from 4 real `graded` neurons per unit |
| tanh | tanh(v / T), between −1 and +1 | **a stand-in, not the real neuron** |

**How the bounded outputs are built from the real neuron.** The neuron file is not edited. Each unit is its own small layer of real `graded` Universal neurons with threshold 1. The layer's −1 / 0 / +1 weights carry the scale 1.5 / 2T (one scale per layer is the neuron's own weight rule) and its bias is b / 2T, so its charge is c = v / 2T. Then

- bounded 0..1 = relu(c) − relu(c − 1): two graded neurons;
- signed bounded = [relu(c) − relu(c − 1)] − [relu(−c) − relu(−c − 1)]: positive part minus negative part, each clamped, four graded neurons.

relu(c) is a graded neuron with 1 added to its bias and a starting charge of 1. A neuron that reads the unit reads its 2 or 4 neurons with weights +w and −w. This is exact arithmetic, so these arms carry the "measured with the real neuron" guarantee. The cost is in the table: 40 real neurons for the bounded 0..1 brain and 76 for the signed bounded brain, against 19 or 20.

**The tanh arm is NOT the real Universal neuron.** tanh is curved, a relu is straight, so tanh(v / T) cannot be built exactly from graded neurons. It runs on a few lines of this project's own code (`ArmCopy` in `drive.py`: the same charge arithmetic as the no-leak neuron, with a different last line). Its numbers do not carry the "measured with the real neuron" guarantee. It is shown only as an indication of whether such an output is worth adding. The signed bounded arm is its straight-line relative and is real.

## The arms

All use the worm layout (12 inter → 6 command with a loop → motor), every weight −1 / 0 / +1, and are evolved exactly as episode 2: 128 brains per generation, the best 16 kept, 8 new roads per generation, 100 generations, score = closeness to the centre, 3 evolution seeds, level 2 roads at 10 m/s with clean sensors. Steering smoothness is not part of the score.

| Arm | Inter and command neurons send | Motor | Body |
|---|---|---|---|
| band | −1 / 0 / +1 | 1 motor, −1 / 0 / +1 | no leak |
| decimal motor | −1 / 0 / +1 | 2 graded motors, steering = first − second, clipped to −1 … +1 | no leak |
| decimal all | graded | 2 graded motors | no leak |
| bounded 0..1 | bounded 0..1 | 2 bounded motors, steering = first − second | no leak |
| signed bounded | signed bounded | 1 motor, steering = its output | no leak |
| band + capacitor | −1 / 0 / +1 | 1 motor | capacitor: each neuron's leak chosen by evolution from 0.05, 1, 2, 4, 8 ticks |
| decimal all + capacitor | graded | 2 graded motors | capacitor |
| bounded 0..1 + capacitor | bounded 0..1 | 2 bounded motors | capacitor |
| signed bounded + capacitor | signed bounded | 1 motor | capacitor |
| tanh stand-in | tanh | 1 motor | no leak |

- The **band** arm was evolved again by this episode's code. The script checks it against episode 2 and prints that the champion is the same brain, number for number, as episode 2's "no leak" champion for all 3 evolution seeds.
- **band + capacitor** was not evolved again: it is episode 2's saved "capacitor" champions (the same evolution settings), scored here with this episode's measures.
- The steering command is averaged over the 4 ticks of a step in every arm.

## Measured results

Every number below was printed by the script in this folder.

- **Scores are from real `Universal` neurons** on 200 roads the evolution never saw, for every arm except the tanh stand-in. The batched copy used by evolution drove the same distance as the real neurons on 200 of 200 roads for every real-neuron brain, with the same mean offset to 1 mm on 200 of 200 for every one of them but one, which has 196 of 200 (signed bounded + capacitor, seed 1). On random senses the largest difference in the steering command was 0.0e+00 for the band and graded arms and at most 2.2e-11 for the bounded arms (their real build adds and subtracts in a different order).
- **Hand rule:** as in episode 2, KP = 4.0, the best of the printed sweep on 200 roads used for nothing else.
- "Steer change" is the mean absolute change of the steering command per step. "Different steering values" counts the distinct steering commands given over the test roads, to 6 decimals; three levels averaged over 4 ticks can give at most 9.

### The level as evolved: 10 m/s, no noise (mean of the 3 evolution seeds)

| Brain | Real neurons | Distance (m) | Completed | Offset from centre (m) | Steer change | Different steering values (range over seeds) | Batched copy agrees: same distance; also same offset to 1 mm (range over seeds) |
|---|---|---|---|---|---|---|---|
| hand rule (KP 4.0) | - | 400.0 | 100.0% | 0.018 | 0.011 | 70708 | - |
| band | 19 | 400.0 | 100.0% | 0.050 | 0.237 | 8 to 9 | 200 of 200; 200 of 200 |
| decimal motor | 20 | 400.0 | 100.0% | 0.047 | 0.248 | 32 to 43 | 200 of 200; 200 of 200 |
| decimal all | 20 | 400.0 | 100.0% | 0.022 | 0.009 | 70555 to 70988 | 200 of 200; 200 of 200 |
| bounded 0..1 | 40 | 400.0 | 100.0% | 0.021 | 0.011 | 71174 to 71403 | 200 of 200; 200 of 200 |
| signed bounded | 76 | 400.0 | 100.0% | 0.024 | 0.011 | 71241 to 71330 | 200 of 200; 200 of 200 |
| band + capacitor | 19 | 400.0 | 100.0% | 0.056 | 0.277 | 9 | 200 of 200; 200 of 200 |
| decimal all + capacitor | 20 | 400.0 | 100.0% | 0.042 | 0.112 | 70589 to 74665 | 200 of 200; 200 of 200 |
| bounded 0..1 + capacitor | 40 | 400.0 | 100.0% | 0.034 | 0.014 | 71454 to 71981 | 200 of 200; 200 of 200 |
| signed bounded + capacitor | 76 | 400.0 | 100.0% | 0.027 | 0.082 | 71392 to 75829 | 200 of 200; 196 to 200 of 200 |
| tanh stand-in (stand-in, not the real neuron) | none | 400.0 | 100.0% | 0.017 | 0.010 | 71227 to 71377 | - |

### Every evolution seed

| Brain | Evo seed | Distance (m) | Worst road (m) | Completed | Offset (m) | Steer change | Links | Different steering values | to 2 decimals | At full lock | Exactly 0 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| hand rule (KP 4.0) | - | 400.0 | 400.0 | 100.0% | 0.018 | 0.011 | - | 70708 | 201 | 0.9% | 0.0% |
| band | 0 | 400.0 | 400.0 | 100.0% | 0.063 | 0.301 | 120 | 9 | 9 | 0.8% | 32.1% |
| band | 1 | 400.0 | 400.0 | 100.0% | 0.040 | 0.194 | 117 | 9 | 9 | 2.4% | 48.2% |
| band | 2 | 400.0 | 400.0 | 100.0% | 0.047 | 0.216 | 117 | 8 | 8 | 0.0% | 41.2% |
| decimal motor | 0 | 400.0 | 400.0 | 100.0% | 0.044 | 0.334 | 128 | 41 | 39 | 1.0% | 1.9% |
| decimal motor | 1 | 400.0 | 400.0 | 100.0% | 0.047 | 0.247 | 132 | 43 | 40 | 0.0% | 5.5% |
| decimal motor | 2 | 400.0 | 400.0 | 100.0% | 0.050 | 0.164 | 131 | 32 | 32 | 0.0% | 0.5% |
| decimal all | 0 | 400.0 | 400.0 | 100.0% | 0.026 | 0.011 | 134 | 70762 | 150 | 0.0% | 0.0% |
| decimal all | 1 | 400.0 | 400.0 | 100.0% | 0.020 | 0.008 | 132 | 70555 | 101 | 0.0% | 0.0% |
| decimal all | 2 | 400.0 | 400.0 | 100.0% | 0.020 | 0.009 | 129 | 70988 | 136 | 0.0% | 0.0% |
| bounded 0..1 | 0 | 400.0 | 400.0 | 100.0% | 0.024 | 0.012 | 130 | 71403 | 147 | 0.0% | 0.0% |
| bounded 0..1 | 1 | 400.0 | 400.0 | 100.0% | 0.018 | 0.011 | 129 | 71174 | 145 | 0.0% | 0.0% |
| bounded 0..1 | 2 | 400.0 | 400.0 | 100.0% | 0.021 | 0.010 | 125 | 71361 | 187 | 0.1% | 0.0% |
| signed bounded | 0 | 400.0 | 400.0 | 100.0% | 0.018 | 0.014 | 132 | 71311 | 199 | 0.1% | 0.0% |
| signed bounded | 1 | 400.0 | 400.0 | 100.0% | 0.031 | 0.009 | 130 | 71330 | 167 | 0.0% | 0.0% |
| signed bounded | 2 | 400.0 | 400.0 | 100.0% | 0.025 | 0.011 | 125 | 71241 | 200 | 0.1% | 0.0% |
| band + capacitor | 0 | 400.0 | 400.0 | 100.0% | 0.059 | 0.341 | 120 | 9 | 9 | 9.7% | 46.0% |
| band + capacitor | 1 | 400.0 | 400.0 | 100.0% | 0.059 | 0.348 | 117 | 9 | 9 | 10.6% | 32.0% |
| band + capacitor | 2 | 400.0 | 400.0 | 100.0% | 0.050 | 0.142 | 122 | 9 | 9 | 0.5% | 63.3% |
| decimal all + capacitor | 0 | 400.0 | 400.0 | 100.0% | 0.030 | 0.010 | 126 | 70780 | 197 | 0.1% | 0.5% |
| decimal all + capacitor | 1 | 400.0 | 400.0 | 100.0% | 0.058 | 0.310 | 135 | 74665 | 201 | 1.3% | 2.7% |
| decimal all + capacitor | 2 | 400.0 | 400.0 | 100.0% | 0.037 | 0.015 | 132 | 70589 | 201 | 0.5% | 0.6% |
| bounded 0..1 + capacitor | 0 | 400.0 | 400.0 | 100.0% | 0.037 | 0.008 | 121 | 71454 | 122 | 0.0% | 0.0% |
| bounded 0..1 + capacitor | 1 | 400.0 | 400.0 | 100.0% | 0.027 | 0.021 | 127 | 71981 | 164 | 0.0% | 0.0% |
| bounded 0..1 + capacitor | 2 | 400.0 | 400.0 | 100.0% | 0.037 | 0.013 | 119 | 71840 | 118 | 0.0% | 0.0% |
| signed bounded + capacitor | 0 | 400.0 | 400.0 | 100.0% | 0.026 | 0.011 | 130 | 71392 | 199 | 0.1% | 0.0% |
| signed bounded + capacitor | 1 | 400.0 | 400.0 | 100.0% | 0.035 | 0.223 | 125 | 75829 | 199 | 0.1% | 0.0% |
| signed bounded + capacitor | 2 | 400.0 | 400.0 | 100.0% | 0.021 | 0.013 | 130 | 71436 | 174 | 0.0% | 0.0% |
| tanh stand-in (stand-in, not the real neuron) | 0 | 400.0 | 400.0 | 100.0% | 0.015 | 0.012 | 123 | 71294 | 199 | 0.0% | 0.0% |
| tanh stand-in (stand-in, not the real neuron) | 1 | 400.0 | 400.0 | 100.0% | 0.018 | 0.009 | 119 | 71227 | 151 | 0.0% | 0.0% |
| tanh stand-in (stand-in, not the real neuron) | 2 | 400.0 | 400.0 | 100.0% | 0.018 | 0.010 | 129 | 71377 | 180 | 0.0% | 0.0% |

### Sensor noise the brains never met

Each cell: roads completed, offset from the centre (m), steer change.

| Brain | Noise 0.0 | Noise 0.05 | Noise 0.1 |
|---|---|---|---|
| hand rule (KP 4.0) | 100.0%, 0.02, 0.01 | 99.5%, 0.28, 0.41 | 26.0%, 0.91, 0.34 |
| band (mean of 3 seeds) | 100.0%, 0.05, 0.24 | 99.8%, 0.24, 0.33 | 95.0%, 0.50, 0.35 |
| decimal motor (mean of 3 seeds) | 100.0%, 0.05, 0.25 | 100.0%, 0.22, 0.30 | 99.0%, 0.41, 0.33 |
| decimal all (mean of 3 seeds) | 100.0%, 0.02, 0.01 | 100.0%, 0.21, 0.22 | 68.7%, 0.46, 0.25 |
| bounded 0..1 (mean of 3 seeds) | 100.0%, 0.02, 0.01 | 100.0%, 0.19, 0.23 | 97.2%, 0.42, 0.29 |
| signed bounded (mean of 3 seeds) | 100.0%, 0.02, 0.01 | 100.0%, 0.17, 0.22 | 99.3%, 0.40, 0.31 |
| band + capacitor (mean of 3 seeds) | 100.0%, 0.06, 0.28 | 100.0%, 0.24, 0.49 | 97.7%, 0.43, 0.51 |
| decimal all + capacitor (mean of 3 seeds) | 100.0%, 0.04, 0.11 | 99.8%, 0.28, 0.32 | 50.0%, 0.66, 0.37 |
| bounded 0..1 + capacitor (mean of 3 seeds) | 100.0%, 0.03, 0.01 | 99.8%, 0.22, 0.13 | 99.0%, 0.48, 0.15 |
| signed bounded + capacitor (mean of 3 seeds) | 100.0%, 0.03, 0.08 | 100.0%, 0.19, 0.25 | 83.0%, 0.52, 0.30 |
| tanh stand-in (stand-in, not the real neuron) (mean of 3 seeds) | 100.0%, 0.02, 0.01 | 100.0%, 0.16, 0.28 | 99.5%, 0.38, 0.33 |

Roads completed, per evolution seed:

| Brain | Seed | 0.0 | 0.05 | 0.1 |
|---|---|---|---|---|
| band | 0 | 100.0% | 99.5% | 85.0% |
| band | 1 | 100.0% | 100.0% | 100.0% |
| band | 2 | 100.0% | 100.0% | 100.0% |
| decimal motor | 0 | 100.0% | 100.0% | 100.0% |
| decimal motor | 1 | 100.0% | 100.0% | 97.0% |
| decimal motor | 2 | 100.0% | 100.0% | 100.0% |
| decimal all | 0 | 100.0% | 100.0% | 10.0% |
| decimal all | 1 | 100.0% | 100.0% | 100.0% |
| decimal all | 2 | 100.0% | 100.0% | 96.0% |
| bounded 0..1 | 0 | 100.0% | 100.0% | 100.0% |
| bounded 0..1 | 1 | 100.0% | 100.0% | 97.5% |
| bounded 0..1 | 2 | 100.0% | 100.0% | 94.0% |
| signed bounded | 0 | 100.0% | 100.0% | 100.0% |
| signed bounded | 1 | 100.0% | 100.0% | 100.0% |
| signed bounded | 2 | 100.0% | 100.0% | 98.0% |
| band + capacitor | 0 | 100.0% | 100.0% | 94.5% |
| band + capacitor | 1 | 100.0% | 100.0% | 99.5% |
| band + capacitor | 2 | 100.0% | 100.0% | 99.0% |
| decimal all + capacitor | 0 | 100.0% | 99.5% | 16.5% |
| decimal all + capacitor | 1 | 100.0% | 100.0% | 34.5% |
| decimal all + capacitor | 2 | 100.0% | 100.0% | 99.0% |
| bounded 0..1 + capacitor | 0 | 100.0% | 100.0% | 98.5% |
| bounded 0..1 + capacitor | 1 | 100.0% | 99.5% | 98.5% |
| bounded 0..1 + capacitor | 2 | 100.0% | 100.0% | 100.0% |
| signed bounded + capacitor | 0 | 100.0% | 100.0% | 51.0% |
| signed bounded + capacitor | 1 | 100.0% | 100.0% | 100.0% |
| signed bounded + capacitor | 2 | 100.0% | 100.0% | 98.0% |
| tanh stand-in (stand-in, not the real neuron) | 0 | 100.0% | 100.0% | 100.0% |
| tanh stand-in (stand-in, not the real neuron) | 1 | 100.0% | 100.0% | 100.0% |
| tanh stand-in (stand-in, not the real neuron) | 2 | 100.0% | 100.0% | 98.5% |

### Speeds the brains never drove at

Evolved at 10 m/s only. Each cell: roads completed, offset from the centre (m), steer change.

| Brain | 5.0 m/s | 7.5 m/s | 10.0 m/s | 15.0 m/s | 20.0 m/s |
|---|---|---|---|---|---|
| hand rule (KP 4.0) | 100.0%, 0.02, 0.00 | 100.0%, 0.02, 0.01 | 100.0%, 0.02, 0.01 | 61.0%, 0.09, 0.03 | 41.0%, 0.12, 0.06 |
| band (mean of 3 seeds) | 100.0%, 0.05, 0.21 | 100.0%, 0.05, 0.22 | 100.0%, 0.05, 0.24 | 100.0%, 0.12, 0.29 | 85.0%, 0.41, 0.31 |
| decimal motor (mean of 3 seeds) | 100.0%, 0.05, 0.22 | 100.0%, 0.04, 0.23 | 100.0%, 0.05, 0.25 | 100.0%, 0.08, 0.29 | 98.7%, 0.19, 0.30 |
| decimal all (mean of 3 seeds) | 100.0%, 0.02, 0.00 | 100.0%, 0.02, 0.01 | 100.0%, 0.02, 0.01 | 99.2%, 0.03, 0.02 | 88.8%, 0.11, 0.11 |
| bounded 0..1 (mean of 3 seeds) | 100.0%, 0.02, 0.01 | 100.0%, 0.02, 0.01 | 100.0%, 0.02, 0.01 | 99.7%, 0.04, 0.03 | 66.3%, 0.37, 0.14 |
| signed bounded (mean of 3 seeds) | 100.0%, 0.03, 0.01 | 100.0%, 0.02, 0.01 | 100.0%, 0.02, 0.01 | 94.8%, 0.05, 0.02 | 54.5%, 0.18, 0.06 |
| band + capacitor (mean of 3 seeds) | 100.0%, 0.06, 0.25 | 100.0%, 0.05, 0.26 | 100.0%, 0.06, 0.28 | 98.5%, 0.17, 0.37 | 23.7%, 0.62, 0.37 |
| decimal all + capacitor (mean of 3 seeds) | 100.0%, 0.03, 0.10 | 100.0%, 0.04, 0.11 | 100.0%, 0.04, 0.11 | 46.0%, 0.47, 0.11 | 0.7%, 0.93, 0.26 |
| bounded 0..1 + capacitor (mean of 3 seeds) | 100.0%, 0.03, 0.00 | 100.0%, 0.03, 0.01 | 100.0%, 0.03, 0.01 | 66.3%, 0.49, 0.10 | 52.2%, 0.76, 0.15 |
| signed bounded + capacitor (mean of 3 seeds) | 100.0%, 0.02, 0.08 | 100.0%, 0.02, 0.08 | 100.0%, 0.03, 0.08 | 69.2%, 0.14, 0.12 | 16.2%, 0.68, 0.25 |
| tanh stand-in (stand-in, not the real neuron) (mean of 3 seeds) | 100.0%, 0.02, 0.00 | 100.0%, 0.02, 0.01 | 100.0%, 0.02, 0.01 | 90.0%, 0.08, 0.04 | 38.8%, 0.41, 0.13 |

Roads completed, per evolution seed:

| Brain | Seed | 5.0 | 7.5 | 10.0 | 15.0 | 20.0 |
|---|---|---|---|---|---|---|
| band | 0 | 100.0% | 100.0% | 100.0% | 100.0% | 57.5% |
| band | 1 | 100.0% | 100.0% | 100.0% | 100.0% | 99.0% |
| band | 2 | 100.0% | 100.0% | 100.0% | 100.0% | 98.5% |
| decimal motor | 0 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| decimal motor | 1 | 100.0% | 100.0% | 100.0% | 100.0% | 96.0% |
| decimal motor | 2 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| decimal all | 0 | 100.0% | 100.0% | 100.0% | 97.5% | 67.0% |
| decimal all | 1 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| decimal all | 2 | 100.0% | 100.0% | 100.0% | 100.0% | 99.5% |
| bounded 0..1 | 0 | 100.0% | 100.0% | 100.0% | 100.0% | 99.5% |
| bounded 0..1 | 1 | 100.0% | 100.0% | 100.0% | 100.0% | 99.5% |
| bounded 0..1 | 2 | 100.0% | 100.0% | 100.0% | 99.0% | 0.0% |
| signed bounded | 0 | 100.0% | 100.0% | 100.0% | 99.5% | 30.0% |
| signed bounded | 1 | 100.0% | 100.0% | 100.0% | 100.0% | 93.0% |
| signed bounded | 2 | 100.0% | 100.0% | 100.0% | 85.0% | 40.5% |
| band + capacitor | 0 | 100.0% | 100.0% | 100.0% | 96.0% | 1.5% |
| band + capacitor | 1 | 100.0% | 100.0% | 100.0% | 100.0% | 19.0% |
| band + capacitor | 2 | 100.0% | 100.0% | 100.0% | 99.5% | 50.5% |
| decimal all + capacitor | 0 | 100.0% | 100.0% | 100.0% | 74.5% | 2.0% |
| decimal all + capacitor | 1 | 100.0% | 100.0% | 100.0% | 0.0% | 0.0% |
| decimal all + capacitor | 2 | 100.0% | 100.0% | 100.0% | 63.5% | 0.0% |
| bounded 0..1 + capacitor | 0 | 100.0% | 100.0% | 100.0% | 100.0% | 69.0% |
| bounded 0..1 + capacitor | 1 | 100.0% | 100.0% | 100.0% | 0.0% | 0.0% |
| bounded 0..1 + capacitor | 2 | 100.0% | 100.0% | 100.0% | 99.0% | 87.5% |
| signed bounded + capacitor | 0 | 100.0% | 100.0% | 100.0% | 54.5% | 0.0% |
| signed bounded + capacitor | 1 | 100.0% | 100.0% | 100.0% | 99.5% | 48.5% |
| signed bounded + capacitor | 2 | 100.0% | 100.0% | 100.0% | 53.5% | 0.0% |
| tanh stand-in (stand-in, not the real neuron) | 0 | 100.0% | 100.0% | 100.0% | 99.5% | 4.5% |
| tanh stand-in (stand-in, not the real neuron) | 1 | 100.0% | 100.0% | 100.0% | 100.0% | 99.5% |
| tanh stand-in (stand-in, not the real neuron) | 2 | 100.0% | 100.0% | 100.0% | 70.5% | 12.5% |

### What the neurons send

Share of all outputs of the 18 inter and command neurons, every tick, on the test roads (mean of 3 seeds).

| Brain | -0.95 or less | -0.95 to -0.05 | -0.05 to 0.05 | 0.05 to 0.95 | 0.95 to 1.05 | above 1.05 | Exactly 0 | Exactly -1 or +1 | Size 0.4 to 0.8 | Mean level | Mean size |
|---|---|---|---|---|---|---|---|---|---|---|---|
| band | 21.9% | 0.0% | 49.1% | 0.0% | 29.0% | 0.0% | 49.1% | 50.9% | 0.0% | 0.071 | 0.509 |
| decimal motor | 25.8% | 0.0% | 50.1% | 0.0% | 24.1% | 0.0% | 50.1% | 49.9% | 0.0% | -0.018 | 0.499 |
| decimal all | 0.0% | 0.0% | 69.5% | 18.5% | 2.8% | 9.3% | 69.4% | 0.0% | 11.6% | 0.285 | 0.285 |
| bounded 0..1 | 0.0% | 0.0% | 51.3% | 41.1% | 7.6% | 0.0% | 49.7% | 7.5% | 18.1% | 0.254 | 0.254 |
| signed bounded | 10.5% | 36.0% | 6.5% | 39.4% | 7.5% | 0.0% | 0.0% | 17.5% | 24.5% | -0.048 | 0.480 |
| band + capacitor | 32.3% | 0.0% | 38.3% | 0.0% | 29.5% | 0.0% | 38.3% | 61.7% | 0.0% | -0.028 | 0.617 |
| decimal all + capacitor | 0.0% | 0.0% | 65.3% | 17.7% | 0.5% | 16.5% | 63.0% | 0.0% | 10.3% | 0.379 | 0.379 |
| bounded 0..1 + capacitor | 0.0% | 0.0% | 49.1% | 41.3% | 9.6% | 0.0% | 45.8% | 8.2% | 18.9% | 0.296 | 0.296 |
| signed bounded + capacitor | 22.6% | 31.6% | 6.9% | 25.8% | 13.0% | 0.0% | 0.0% | 32.6% | 21.3% | -0.096 | 0.606 |
| tanh stand-in (stand-in, not the real neuron) | 17.4% | 23.3% | 4.4% | 26.8% | 28.2% | 0.0% | 0.0% | 2.8% | 13.6% | 0.128 | 0.745 |

Per evolution seed:

| Brain | Seed | -0.05 to 0.05 | 0.05 to 0.95 | 0.95 to 1.05 | Exactly 0 | Exactly -1 or +1 | Size 0.4 to 0.8 | Mean size |
|---|---|---|---|---|---|---|---|---|
| band | 0 | 46.5% | 0.0% | 22.7% | 46.5% | 53.5% | 0.0% | 0.535 |
| band | 1 | 45.2% | 0.0% | 37.4% | 45.2% | 54.8% | 0.0% | 0.548 |
| band | 2 | 55.6% | 0.0% | 26.9% | 55.6% | 44.4% | 0.0% | 0.444 |
| decimal motor | 0 | 48.1% | 0.0% | 19.3% | 48.1% | 51.9% | 0.0% | 0.519 |
| decimal motor | 1 | 50.4% | 0.0% | 26.7% | 50.4% | 49.6% | 0.0% | 0.496 |
| decimal motor | 2 | 51.7% | 0.0% | 26.3% | 51.7% | 48.3% | 0.0% | 0.483 |
| decimal all | 0 | 75.0% | 11.0% | 5.5% | 75.0% | 0.0% | 4.3% | 0.331 |
| decimal all | 1 | 55.6% | 30.6% | 2.9% | 55.5% | 0.0% | 22.5% | 0.347 |
| decimal all | 2 | 77.8% | 13.8% | 0.0% | 77.8% | 0.0% | 8.0% | 0.177 |
| bounded 0..1 | 0 | 60.8% | 33.5% | 5.8% | 59.3% | 5.7% | 14.7% | 0.201 |
| bounded 0..1 | 1 | 44.4% | 38.7% | 16.9% | 44.4% | 16.7% | 23.8% | 0.397 |
| bounded 0..1 | 2 | 48.9% | 51.1% | 0.1% | 45.5% | 0.1% | 15.7% | 0.163 |
| signed bounded | 0 | 7.3% | 39.2% | 5.6% | 0.0% | 22.3% | 24.0% | 0.473 |
| signed bounded | 1 | 5.3% | 43.2% | 5.6% | 0.0% | 17.4% | 19.7% | 0.519 |
| signed bounded | 2 | 6.8% | 35.9% | 11.3% | 0.0% | 13.0% | 29.7% | 0.448 |
| band + capacitor | 0 | 34.2% | 0.0% | 33.2% | 34.2% | 65.8% | 0.0% | 0.658 |
| band + capacitor | 1 | 45.8% | 0.0% | 16.6% | 45.8% | 54.2% | 0.0% | 0.542 |
| band + capacitor | 2 | 34.7% | 0.0% | 38.5% | 34.7% | 65.3% | 0.0% | 0.653 |
| decimal all + capacitor | 0 | 61.1% | 27.8% | 0.0% | 55.8% | 0.0% | 16.5% | 0.292 |
| decimal all + capacitor | 1 | 59.7% | 11.5% | 1.4% | 58.2% | 0.0% | 4.5% | 0.568 |
| decimal all + capacitor | 2 | 75.0% | 13.9% | 0.0% | 75.0% | 0.0% | 9.9% | 0.278 |
| bounded 0..1 + capacitor | 0 | 58.6% | 30.3% | 11.2% | 55.2% | 7.5% | 6.3% | 0.236 |
| bounded 0..1 + capacitor | 1 | 44.1% | 44.5% | 11.4% | 38.0% | 11.2% | 19.3% | 0.311 |
| bounded 0..1 + capacitor | 2 | 44.5% | 49.3% | 6.2% | 44.1% | 6.0% | 31.1% | 0.340 |
| signed bounded + capacitor | 0 | 0.1% | 28.5% | 16.0% | 0.0% | 27.9% | 41.4% | 0.696 |
| signed bounded + capacitor | 1 | 5.9% | 31.2% | 6.4% | 0.0% | 20.2% | 13.5% | 0.490 |
| signed bounded + capacitor | 2 | 14.9% | 17.7% | 16.7% | 0.0% | 49.6% | 8.8% | 0.633 |
| tanh stand-in (stand-in, not the real neuron) | 0 | 3.0% | 34.6% | 28.9% | 0.0% | 2.8% | 15.5% | 0.726 |
| tanh stand-in (stand-in, not the real neuron) | 1 | 1.1% | 32.1% | 22.4% | 0.0% | 5.5% | 21.5% | 0.758 |
| tanh stand-in (stand-in, not the real neuron) | 2 | 9.2% | 13.6% | 33.2% | 0.0% | 0.0% | 3.8% | 0.750 |

### The leaks evolution chose (capacitor bodies)

Number of the 18 inter and command neurons with each time constant, in ticks (0.05 = no leak).

| Brain | Seed | 0.05 | 1.0 | 2.0 | 4.0 | 8.0 | Mean time constant (ticks) |
|---|---|---|---|---|---|---|---|
| band + capacitor | 0 | 5 | 3 | 3 | 1 | 6 | 3.40 |
| band + capacitor | 1 | 4 | 6 | 4 | 2 | 2 | 2.12 |
| band + capacitor | 2 | 6 | 6 | 4 | 1 | 1 | 1.46 |
| band + capacitor | all 3 | 15 | 15 | 11 | 4 | 9 | 2.33 |
| decimal all + capacitor | 0 | 1 | 2 | 6 | 4 | 5 | 3.89 |
| decimal all + capacitor | 1 | 7 | 4 | 2 | 3 | 2 | 2.02 |
| decimal all + capacitor | 2 | 2 | 2 | 5 | 5 | 4 | 3.56 |
| decimal all + capacitor | all 3 | 10 | 8 | 13 | 12 | 11 | 3.16 |
| bounded 0..1 + capacitor | 0 | 9 | 6 | 0 | 1 | 2 | 1.47 |
| bounded 0..1 + capacitor | 1 | 6 | 0 | 7 | 3 | 2 | 2.35 |
| bounded 0..1 + capacitor | 2 | 4 | 4 | 5 | 2 | 3 | 2.57 |
| bounded 0..1 + capacitor | all 3 | 19 | 10 | 12 | 6 | 7 | 2.13 |
| signed bounded + capacitor | 0 | 8 | 2 | 3 | 3 | 2 | 2.02 |
| signed bounded + capacitor | 1 | 3 | 4 | 4 | 3 | 4 | 3.12 |
| signed bounded + capacitor | 2 | 5 | 6 | 3 | 0 | 4 | 2.46 |
| signed bounded + capacitor | all 3 | 16 | 12 | 10 | 6 | 10 | 2.53 |

### Training curves

Score of the best brain of a generation on that generation's 8 new roads (mean of 3 seeds).

| Brain | Gen 1 | Gen 10 | Gen 25 | Gen 50 | Gen 75 | Gen 100 | Mean of last 20 | Mean of the 20 before | Slope per generation, last 20 |
|---|---|---|---|---|---|---|---|---|---|
| band | 0.485 | 0.918 | 0.971 | 0.975 | 0.981 | 0.982 | 0.9826 | 0.9786 | -0.00000 |
| decimal motor | 0.571 | 0.958 | 0.976 | 0.981 | 0.984 | 0.984 | 0.9842 | 0.9834 | +0.00001 |
| decimal all | 0.247 | 0.879 | 0.984 | 0.992 | 0.992 | 0.992 | 0.9926 | 0.9921 | -0.00006 |
| bounded 0..1 | 0.683 | 0.945 | 0.982 | 0.990 | 0.992 | 0.992 | 0.9924 | 0.9916 | -0.00002 |
| signed bounded | 0.719 | 0.953 | 0.989 | 0.991 | 0.991 | 0.990 | 0.9915 | 0.9911 | -0.00005 |
| band + capacitor | 0.191 | 0.825 | 0.954 | 0.970 | 0.979 | 0.981 | 0.9805 | 0.9776 | +0.00009 |
| decimal all + capacitor | 0.171 | 0.817 | 0.967 | 0.981 | 0.985 | 0.986 | 0.9863 | 0.9845 | +0.00000 |
| bounded 0..1 + capacitor | 0.505 | 0.951 | 0.971 | 0.982 | 0.986 | 0.988 | 0.9889 | 0.9850 | -0.00004 |
| signed bounded + capacitor | 0.655 | 0.949 | 0.975 | 0.987 | 0.990 | 0.990 | 0.9909 | 0.9894 | -0.00003 |
| tanh stand-in (stand-in, not the real neuron) | 0.578 | 0.959 | 0.988 | 0.992 | 0.994 | 0.993 | 0.9940 | 0.9931 | -0.00007 |

## What the numbers say

**Was the three-level output holding the brain back? Yes, but not at the motor.**

- **A decimal motor alone does not close the gap.** With only the motor changed, the brain used 32 to 43 different steering values instead of 8 to 9, and nothing improved at the evolved speed: offset 0.047 m against 0.050 m for the band brain, steer change 0.248 against 0.237. The hand rule is at 0.018 m and 0.011. What the decimal motor did improve is driving outside what was practised: 99.0% of roads at sensor noise 0.1 against 95.0%, and 98.7% at 20 m/s against 85.0%.
- **A decimal output on every neuron closes it.** With every neuron sending a level (weights still −1 / 0 / +1), the mean offset is 0.022 m (graded), 0.021 m (bounded 0..1) and 0.024 m (signed bounded), and the steer change is 0.009, 0.011 and 0.011. That is the hand rule's 0.018 m and 0.011, from a band brain at 0.050 m and 0.237. Every seed of these three arms is at or below 0.031 m and 0.014. So the limit was what the inter and command neurons could tell each other, not the motor's three levels.
- **Training was finished, not cut short.** The straight-line slope of every arm's training score over the last 20 generations is within ±0.00012 per generation (one band + capacitor seed: +0.00042). The mean score of the last 20 generations is 0.9826 (band), 0.9842 (decimal motor), 0.9926 (decimal all), 0.9924 (bounded 0..1), 0.9915 (signed bounded). The band arms levelled off lower; they are not still catching up.

**Does decimal everywhere hurt robustness? The unbounded one does; the bounded ones mostly do not.**

- **Sensor noise 0.1:** graded on every neuron completes 68.7% of roads on the mean, because one seed falls to 10.0% (the others 100.0% and 96.0%); the band brain completes 95.0%. The bounded outputs hold: bounded 0..1 97.2%, signed bounded 99.3%. The hand rule completes 26.0%.
- **20 m/s, never driven:** band 85.0%, decimal motor 98.7%, graded everywhere 88.8%, bounded 0..1 66.3%, signed bounded 54.5%. The spread between seeds is large: bounded 0..1 is 99.5%, 99.5% and 0.0%; signed bounded is 30.0%, 93.0% and 40.5%. At 15 m/s all five no-leak arms complete 94.8% or more. On these three seeds the bounded outputs are worse than the band brain at twice the practised speed, and the count is too small to say more than that.
- **Smoothness survives the noise.** At noise 0.1 the steer change is 0.25 to 0.31 for the three decimal-everywhere arms against 0.35 for the band brain.

**The capacitor: the owner's idea that a bounded level with a nominal middle makes the downstream capacitor useful.**

- **The evolved brains do not sit at a middle level.** In the bounded 0..1 brains, 49.7% of all inter and command outputs are exactly 0, 7.5% are exactly 1, and 18.1% are between 0.4 and 0.8; the mean level is 0.254. With the capacitor: 45.8% exactly 0, 8.2% exactly 1, 18.9% between 0.4 and 0.8, mean 0.296. The top level is used for a small share of ticks, as the idea predicts, but the resting level is 0, not a middle. Nothing in this evolution asks a neuron to idle at 0.5: every neuron is born with bias 0 and threshold 1, so it is born silent.
- **The capacitor did not help centring with any output rule.** Offset with and without it: band 0.056 against 0.050 m, graded 0.042 against 0.022, bounded 0..1 0.034 against 0.021, signed bounded 0.027 against 0.024.
- **A graded output did not lead evolution to clearly longer time constants.** Mean time constant of the 18 inter and command neurons, in ticks: band 2.33, graded 3.16, bounded 0..1 2.13, signed bounded 2.53. Neurons left with no leak, summed over the 3 seeds: band 15, graded 10, bounded 0..1 19, signed bounded 16. The unbounded graded output moved furthest toward long time constants; the bounded 0..1 output moved the other way.
- **One part of the idea does show.** Bounded 0..1 with the capacitor is the steadiest brain under noise: at noise 0.1 it completes 99.0% of roads with a steer change of 0.15, against 97.2% and 0.29 without the capacitor, 97.7% and 0.51 for band + capacitor, and 50.0% and 0.37 for graded + capacitor. So the bounded output is the one the capacitor works with under noise; the unbounded graded output with a capacitor is the most fragile combination measured (noise 0.1: 16.5%, 34.5% and 99.0% by seed).
- **The capacitor still costs speed range,** as in episode 2: at 15 m/s the capacitor arms complete 46.0% (graded), 66.3% (bounded 0..1) and 69.2% (signed bounded), against 99.2%, 99.7% and 94.8% without it.

**Is a signed decimal output worth adding to the Universal Perceptron? A bounded decimal output is; tanh in particular is not needed.**

- The tanh stand-in drives at 0.017 m and 0.010, completes 99.5% at noise 0.1 and 38.8% at 20 m/s. The signed bounded arm, which is real, drives at 0.024 m and 0.011, 99.3% and 54.5%. The two are near relatives (tanh is curved and reaches ±1 only in the limit; signed bounded is straight and reaches ±1 at twice the threshold) and on three seeds their results cannot be told apart: tanh is a little more centred, signed bounded finishes more roads at 20 m/s, both within the spread between seeds.
- The straight-line version needs no exponential and is exact from the neuron's existing arithmetic. Today it costs 4 real neurons per unit (76 for a 19-unit brain; 40 for the 0..1 version). As an output rule of the neuron it would cost one.
- What this episode supports adding: a bounded decimal output, 0..1 and signed. What it does not support: that the bound must be a tanh. This agrees with the earlier static test that retired "tanh with −1 / 0 / +1 weights" as the worst function fitter; that test was about fitting a function with tanh, this one is about sending a level.

## Limits

- Three evolution seeds per arm. At noise 0.1 and at 20 m/s single seeds range from 0.0% to 100.0% of roads; the robustness ranking of the decimal arms is not settled.
- One road type, one speed and clean sensors in evolution. Level 2 does not need memory (episode 2), so this is a weak test of anything a capacitor is for. The capacitor claim needs a level where remembering pays.
- The score rewards only closeness to the centre. No arm was asked to be smooth, and no arm was asked to keep a nominal middle level; a brain born with a positive bias, or scored for it, was not tried. The middle-level idea was measured as "does evolution find it unprompted", and the answer to that was no.
- The arms whose output is 0 or above use 2 motor neurons (20 units) and the signed ones use 1 (19 units). Graded and bounded 0..1 therefore differ from band in two ways at once; signed bounded differs in the output rule only.
- The tanh arm is a stand-in on this project's own lines, not the real neuron.
- Only evolution was used. Whether these outputs train as well by gradient was not tested.
- The bounded arms are evolved on a batched copy that computes the clamp directly; the real build agrees on 200 of 200 roads for distance, and on 196 to 200 for offset to 1 mm.
