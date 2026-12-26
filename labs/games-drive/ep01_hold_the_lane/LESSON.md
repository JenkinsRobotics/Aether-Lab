# Games: Drive, episode 1: Hold the lane

**Difficulty:** 2 of 5

## The question

Can 19 neurons, wired like a worm's brain, hold a car in the middle of a straight road, and does it matter whether the neurons are no-leak, capacitor or liquid?

## The idea

Five distance rays and the steering angle go into twelve inter neurons, six command neurons talk to each other in a loop, and one motor neuron steers. Nobody wires it: evolution keeps the brains that stay closest to the middle of the road. The same layout is evolved five times with five different neuron bodies.

## Lesson plan

| Step | What happens |
|---|---|
| Concept | A neuron body can react only to now (no leak), keep a fading charge (capacitor), or keep several fading copies of its input (arms). The liquid setting lets evolution choose how fast the sense arms fade. |
| See | The car from above with its five rays, every neuron's output and the steering command live beside it. |
| Touch | Start the car further from the centre and at a steeper angle; switch between the bodies. |
| Prove | Read the mean distance from the centre line for each body against the hand-written rule. |

## Run it

```bash
python3 labs/games-drive/ep01_hold_the_lane/run.py
```

Code: `run.py` in this folder runs level 1 of `../drive.py`, which holds the game, the brains and the scoring for every level. Numbers the script prints are saved in `results.json`; the printed output of the run is in `log.txt`.

## Saved networks

In `models/`: `champions.pt` (the champion of every body and evolution seed).

## The game

- **Road:** straight, 6 m wide. **Car:** 10 m/s, simulated in steps of 0.1 s (1 m per step). It starts up to 1.5 m off the centre with a heading error of up to 0.15 rad.
- **Steering:** each step the brain gives a command from −1 to +1. The steering angle follows it by at most 0.25 per step; at full lock the car turns on a 12.5 m radius.
- **End:** the car leaves the road, or has driven 400 m.
- **Senses, all analogue:** 5 rays at −60°, −30°, 0°, +30°, +60° from the heading, each reporting 1 / (1 + distance to the road edge / 5 m), looking at most 20 m; and the current steering angle.
- **Brain:** 4 neuron ticks per step. Every neuron's output is −1 / 0 / +1 (`steady band`), every weight −1 / 0 / +1. The steering command is the motor neuron's output averaged over the 4 ticks of the step, so it is one of −1, −0.75 … +1.

## The five bodies

An **arm** is a capacitor on a neuron's input: a fading copy of the weighted input. Each tick the arm keeps a share `d` of what it held and takes in a share `1 − d` of the new input. An arm with `d = 0` is the input itself; an arm with a time constant of 8 ticks is the input smoothed over about 8 ticks (2 steps of the car). A neuron with 3 arms has 3 weights on every connection, one per arm, each −1 / 0 / +1, and adds the arms up. So it can listen to a sense now, to its recent average, or to the difference between the two (+1 on the instant arm and −1 on a slow arm is "how fast is this changing").

| Body | What a neuron has |
|---|---|
| no leak | charge = this tick's sum |
| capacitor | a leak on its charge, chosen by evolution per neuron from 0.05, 1, 2, 4, 8 ticks |
| capacitor arms (a control) | capacitor + 3 arms with fixed time constants 0, 8, 64 ticks |
| liquid | capacitor + the same 3 arms + the neuron's `liquid` knob |
| liquid arms | capacitor + 4 arms (0, 2, 8, 32 ticks at birth) + the `liquid` knob |

**What `liquid=True` computes in `universal_neuron.py`.** It adds one number per arm (`dlogit`). The decay used for the arms on the neuron's inputs (`d_in`) becomes `sigmoid(dlogit)` for every arm whose built-in time constant is not 0; the instant arm stays instant. Nothing else changes. In plain words: how fast each input capacitor fades stops being a fixed constant and becomes a number that is found (here by evolution) along with the weights. Three things follow from the code and are easy to miss:

- With no arms (`taus=(0,)`) the knob does nothing, which is why the liquid bodies here have arms.
- There is one decay per arm for the whole layer, shared by all 19 neurons, not one per neuron or per connection. The 3-arm liquid body has 2 such numbers, the 4-arm one has 3.
- Only the arms on the layer's inputs (the senses) get it. The arms on the neurons' own outputs keep their fixed time constants. In the worm layout only the 12 inter neurons read senses, so the learned decays act there only.

**How this is and is not the paper's liquid neuron.** In the liquid time-constant neuron of "Neural circuit policies" the time constant of a neuron moves from moment to moment with its input: a strong input makes the neuron faster. Here the time constant is found once and then stays fixed while the car drives; it never follows the input. What the two share is only that the time constant is fitted rather than set by hand. This episode therefore tests "learned fixed time constants on the sense arms", not an input-dependent time constant.

## Measured results

Every number below was printed by the script in this folder.

- **Learned, not wired:** weights, thresholds, biases, leaks and the liquid decays are found by evolution: 128 brains per generation, the best 16 kept and mutated, 8 new roads every generation, 100 generations, no sensor noise, 3 evolution seeds per body. A brain's score on a road is the sum over the steps it stays on the road of (1 − offset / 3 m), divided by 400. Steering smoothness is not part of the score.
- **Scores are from the real `Universal` neuron** on 200 roads the evolution never saw. Evolution runs a batched copy of the neuron's arithmetic. The copy drove the same distance as the real neuron on 200 of 200 roads for all 15 brains, with the same mean offset to 1 mm on 200 of 200. Tick by tick on random senses, the largest difference in any neuron's charge was 1.4e-14 and 0 of 182400 outputs differed, for each body.
- **Hand rule:** steer = −KP × ((left 30° + left 60° rays) − (right 30° + right 60° rays)), clipped to −1 … +1. KP = 4.0 was the best of a printed sweep of six values on 200 roads used for nothing else.

Level 1, 200 unseen straight roads, 400 m cap. "Steer change" is the mean absolute change of the steering command per step.

| Brain | Evo seed | Distance (m) | Completed | Offset from centre (m) | Steer change | Links |
|---|---|---|---|---|---|---|
| Hand rule (KP 4.0) | - | 400.0 | 100.0% | 0.015 | 0.008 | - |
| no leak | 0 | 400.0 | 100.0% | 0.042 | 0.465 | 115 |
| no leak | 1 | 400.0 | 100.0% | 0.033 | 0.311 | 130 |
| no leak | 2 | 400.0 | 100.0% | 0.033 | 0.382 | 137 |
| capacitor | 0 | 400.0 | 100.0% | 0.060 | 0.359 | 124 |
| capacitor | 1 | 400.0 | 100.0% | 0.055 | 0.737 | 119 |
| capacitor | 2 | 400.0 | 100.0% | 0.055 | 0.910 | 125 |
| capacitor arms | 0 | 400.0 | 100.0% | 0.163 | 0.388 | 365 |
| capacitor arms | 1 | 400.0 | 100.0% | 0.107 | 0.277 | 363 |
| capacitor arms | 2 | 400.0 | 100.0% | 0.101 | 0.576 | 381 |
| liquid | 0 | 400.0 | 100.0% | 0.098 | 0.296 | 368 |
| liquid | 1 | 400.0 | 100.0% | 0.080 | 0.283 | 361 |
| liquid | 2 | 400.0 | 100.0% | 0.110 | 0.464 | 352 |
| liquid arms | 0 | 400.0 | 100.0% | 0.087 | 0.640 | 479 |
| liquid arms | 1 | 400.0 | 100.0% | 0.088 | 0.384 | 478 |
| liquid arms | 2 | 400.0 | 100.0% | 0.061 | 0.257 | 516 |

Mean of the 3 evolution seeds:

| Brain | Distance (m) | Completed | Offset (m) | Steer change |
|---|---|---|---|---|
| no leak | 400.0 | 100.0% | 0.036 | 0.386 |
| capacitor | 400.0 | 100.0% | 0.057 | 0.669 |
| capacitor arms | 400.0 | 100.0% | 0.123 | 0.414 |
| liquid | 400.0 | 100.0% | 0.096 | 0.347 |
| liquid arms | 400.0 | 100.0% | 0.079 | 0.427 |

The sense-arm time constants evolution chose (in ticks), and the same brain with those decays put back to their birth values:

| Brain | Seed | At birth | Evolved | Offset (m) | With birth decays: distance, completed, offset |
|---|---|---|---|---|---|
| liquid | 0 | 8 / 64 | 1.51 / 35.55 | 0.098 | 400.0 m, 100.0%, 0.167 m |
| liquid | 1 | 8 / 64 | 8.25 / 11.93 | 0.080 | 340.7 m, 84.5%, 0.228 m |
| liquid | 2 | 8 / 64 | 10.43 / 47.83 | 0.110 | 400.0 m, 100.0%, 0.117 m |
| liquid arms | 0 | 2 / 8 / 32 | 10.88 / 38.84 / 23.75 | 0.087 | 400.0 m, 100.0%, 0.299 m |
| liquid arms | 1 | 2 / 8 / 32 | 1.21 / 2.75 / 46.04 | 0.088 | 398.1 m, 99.5%, 0.140 m |
| liquid arms | 2 | 2 / 8 / 32 | 7.37 / 5.45 / 15.36 | 0.061 | 400.0 m, 100.0%, 0.079 m |

- **Every brain holds the lane.** All 15 evolved brains drove all 200 unseen roads to the 400 m cap. Level 1 does not separate the bodies on distance; only on how close to the centre they stay.
- **The hand rule is the best driver here.** It stays 0.015 m from the centre with a steer change of 0.008. No evolved brain matches it: the closest is 0.033 m, and the smallest steer change of any evolved brain is 0.257. The brains steer by switching the motor between −1, 0 and +1; smoothness was not in the score.
- **No leak stays closest to the centre** (0.036 m, mean of seeds), then capacitor (0.057), liquid arms (0.079), liquid (0.096), capacitor arms (0.123). All three no-leak brains beat all three capacitor brains, and both beat every brain with arms.
- **The liquid setting helps the arms, and the arms do not help the brain.** With the same 3 arms, the learned decays (liquid, 0.096) beat the fixed 8 / 64 ticks (capacitor arms, 0.123) on the mean, but the seeds overlap (0.080 to 0.110 against 0.101 to 0.163). The brains use their evolved decays: put back to the birth values, every liquid brain is further from the centre and two of six no longer finish every road. But the bodies with arms have more connections to search (352 to 516 against 115 to 137) and after the same 100 generations are further from the centre than the bodies without arms.
- **Limits:** three seeds per body. 100 generations for every body; a longer evolution was not run, and `log.txt` shows the training score of every body with arms still rising between generation 50 and 100 (for example capacitor arms seed 0: 0.930 to 0.959). A straight road needs a reaction, not a memory, so this level cannot show what a time constant is for. The decays the liquid knob learns are fixed while driving; an input-dependent time constant, as in the paper, is not something this neuron has and was not tested.
