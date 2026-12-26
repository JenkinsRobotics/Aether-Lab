# Perceptron, episode 9: A liquid neuron against the Universal Perceptron

**Difficulty:** 4 of 5

## The question

The Universal Perceptron has a knob called `liquid`. Is that what a published liquid neuron does, and which is better: ours, the liquid neuron, or a hybrid of the two?

## The idea

A capacitor neuron fades its charge at a fixed speed. A **liquid** neuron has no fixed speed: every incoming synapse is a gate, and the more gates are open, the faster the neuron moves. Its time constant follows its input. Because it is written as an equation in real time, it can also be told how much time has passed since the last tick.

The Universal Perceptron's `liquid` knob does not do this. It makes each input arm's decay a learned constant (`dlogit` in `universal_neuron.py`); the decay never looks at the input.

## The three equations

`v` is the neuron's charge, `I` its weighted input, `dt` the real time since the last tick.

| Neuron | Rule per tick | What sets its speed |
|---|---|---|
| Universal capacitor | `I = W x + bias + R z` (W, R are −1 / 0 / +1); `v ← a·v + (1 − a)·I` | `a`, one constant per neuron. `dt` is not an input. |
| LTC (liquid) | `C dv/dt = −g (v − vleak) − Σ w·s(v_sender)·(v − E)`, `s = sigmoid(sigma·(v_sender − mu))`; solved 6 times per tick: `v ← (cm_t·v + g·vleak + Σ w·s·E) / (cm_t + g + Σ w·s)`, `cm_t = C / (dt / 6)` | `(g + Σ w·s) / C`: it rises when the sending neurons open the gates. `dt` is in the equation. Every number is a decimal. |
| Hybrid | `I` as the Universal; `leak = sigmoid(a + b·|I|)`; `v ← leak^dt·v + (1 − leak^dt)·I` | `a` and `b`, two learned decimals per neuron. `b = 0` is the Universal capacitor exactly. |

`LTCTrinary` is the LTC with each synapse strength held to −1 / 0 / +1 times one scale per matrix; the sign is the sign of the reversal potential `E`. `CfC` is the closed-form liquid cell, without its backbone layer: `h ← tanh(F1 u)(1 − s) + s·tanh(F2 u)`, `s = sigmoid((Ta u)·dt + Tb u)`, `u = [x, h]`.

LTC and CfC were written from the published equations (Hasani and others, 2021 and 2022; Lechner and others, 2020). The authors' `ncps` package is not installed on this machine, so **they were not checked against the reference library**; the starting ranges of the LTC's numbers are from memory of that library. The LTC was checked against its own equation (below).

## Lesson plan

| Step | What happens |
|---|---|
| Concept | A liquid neuron's time constant follows its input; a capacitor neuron's is a constant. |
| See | One neuron of each kind given a weak and a strong push: how long each takes to settle. |
| Touch | Change the sampling rate of a rhythm task, with "tell the neuron the time step" on and off. |
| Prove | Find the task where the liquid neuron wins, the one where it loses, and what the hybrid recovers. |

## Run it

```bash
python3 labs/neuron/liquid_neuron.py                                              # the neurons' own checks
python3 labs/perceptron/ep09_liquid_vs_universal/liquid_vs_universal.py           # everything, 2 processes, CPU
python3 labs/perceptron/ep09_liquid_vs_universal/liquid_vs_universal.py report    # print the tables again
```

Code: `liquid_vs_universal.py` here and `labs/neuron/liquid_neuron.py`. Numbers are saved in `results.json`, the printed tables in `log.txt`.

## Saved networks

`models/T1.pt`, `T2.pt`, `T3.pt`, `T4.pt`, `T6.pt`: for each task, the seed-0 network of every contender (a dictionary from contender name to `state_dict`; rebuild with `Net(kind, senses, answers)` in the script). T5 uses the T2 networks.

## The neurons' own checks

Printed by `python3 labs/neuron/liquid_neuron.py`:

```
liquid_neuron.py checks (the reference library `ncps` is not installed: LTC and CfC follow the published equations and were not cross-checked against it)
  Hybrid with b = 0 == Universal capacitor neuron: outputs and charges bit for bit over 60 ticks; output rules graded, steady band, spike, signed; with and without recurrent weights; elapsed left out and = 1   OK
  the learning signal on every shared number agrees to rounding (largest difference 2.6e-07 of the largest value)   OK
  and with b = -0.5 it is a different neuron: largest change in a charge after one tick 7.186   OK
  step response of ONE neuron (time to cover 63.2% of the way to where it settles)
    LTC, leak g = 0.1, C = 1, one sense synapse w = 1, mu = 0.5, sigma = 5, E = 1; time step 0.01
      input 0.3: measured 2.72   C / (g + w s(x)) = 2.71   settles at 0.729 (the equation's resting point 0.729)
      input 0.5: measured 1.67   C / (g + w s(x)) = 1.67   settles at 0.833 (the equation's resting point 0.833)
      input 1.0: measured 0.98   C / (g + w s(x)) = 0.98   settles at 0.902 (the equation's resting point 0.902)
      one tick of elapsed 1 (6 sub-steps) reaches 0.552; 100 ticks of elapsed 0.01 reach 0.578
    Universal capacitor (leak e^-1/8, weight 0.91), and the Hybrid on the same neuron with b = -1; in ticks
      input 0.3: Universal 8 ticks   Hybrid 7 ticks   Hybrid told each tick is 0.5 long: 13 ticks
      input 1.0: Universal 8 ticks   Hybrid 4 ticks   Hybrid told each tick is 0.5 long: 7 ticks
      input 3.0: Universal 8 ticks   Hybrid 1 ticks   Hybrid told each tick is 0.5 long: 2 ticks
    Hybrid with a leak that rounds to exactly 0 and elapsed 0.4: the learning signal is finite   OK
  LTC's time constant follows its input; the Universal capacitor's does not; the Hybrid's does   OK
  stability: 5000 ticks, input = 10 x random, elapsed drawn from 0.001 to 1000 every tick, 4 runs, 19 neurons
    LTC                largest |v| 0.831   (cannot pass 1.000)   OK
    LTCTrinary         largest |v| 0.771   (cannot pass 1.000)   OK
    LTC, worm layout   largest |v| 0.806   (cannot pass 1.000)   OK
    CfC                largest |v| 1.000   (cannot pass 1.000)   OK
    Hybrid b = -1      largest |charge| 78.5   (the charge is a mix of the old charge and the drive, so it stays inside the drive's range; recurrent weights can make that range large)   finite: OK
    Hybrid b = +1      largest |charge| 4.6   (the charge is a mix of the old charge and the drive, so it stays inside the drive's range; recurrent weights can make that range large)   finite: OK
  worm layout (6 senses -> 12 inter -> 6 command, looped -> 1 motor): 186 synapses; with 1 sub-step a change of the senses reaches the 12 inter neurons and no other; LTCTrinary's synapses are -1 / 0 / +1 x one scale   OK
```

## Measured results

Every number below was printed by the script in this folder. Eight contenders, each one layer of 19 neurons; the settings, tasks and every design choice are in the docstring of `liquid_vs_universal.py`. Contender **g** was added to split two things the liquid neuron does at once: g is the Universal capacitor neuron told the elapsed time, with a constant leak.

```
ONE LAYER OF 19 NEURONS + a decimal scale and offset per answer neuron. Adam, learning rate 0.01, batch 64, gradient clipped to norm 1, seeds (0, 1, 2). Each cell: mean of the 3 seeds (lowest to highest seed).

SIZE AND COST (fully connected, 4 senses, 2 answers; time: batch 64, answering only, CPU, one thread, best of 15 runs of 200 ticks)
  neuron                        numbers  -1/0/+1  decimal  us / tick  ns / neuron-tick    x a   work per neuron per tick, counted from the equations
  a Universal, no leak              462      437       25       86.8              71.4   1.00   23 signed adds, 2 decimal multiplies, 0 sigmoid / tanh / power, 0 divides
  b Universal, capacitor            462      437       25       92.1              75.8   1.06   23 signed adds, 4 decimal multiplies, 0 sigmoid / tanh / power, 0 divides
  c Universal, learned arms        1396     1311       85      134.0             110.2   1.54   69 signed adds, 34 decimal multiplies, 0 sigmoid / tanh / power, 0 divides
  d LTC                            1817        0     1817      516.1             424.4   5.95   236 signed adds, 366 decimal multiplies, 118 sigmoid / tanh / power, 6 divides
  e LTCTrinary                     1819      437     1382      519.8             427.5   5.99   236 signed adds, 250 decimal multiplies, 118 sigmoid / tanh / power, 6 divides
  f Hybrid                          538      437      101       71.7              59.0   0.83   24 signed adds, 5 decimal multiplies, 2 sigmoid / tanh / power, 0 divides
  g capacitor + elapsed             519      437       82       70.6              58.0   0.81   23 signed adds, 4 decimal multiplies, 1 sigmoid / tanh / power, 0 divides
  h CfC                            1828        0     1828       65.5              53.8   0.75   92 signed adds, 95 decimal multiplies, 3 sigmoid / tanh / power, 0 divides
  us / tick = the whole layer, the whole batch; ns / neuron-tick = that / 19 neurons / 64 in the batch. PyTorch's fixed cost per operation is most of these times at this size, and -1 / 0 / +1 weights are stored and multiplied as decimals here.

T1 CONTROL - which of 4 patterns is on the last tick (chance 25%); 300 training steps
  neuron                                        right   loss, first / last 10%
  a Universal, no leak              98.8% (98 to 100)       1.484 / 0.062
  b Universal, capacitor             93.3% (90 to 97)       1.348 / 0.242
  c Universal, learned arms          98.7% (98 to 99)       1.363 / 0.077
  d LTC                             99.3% (99 to 100)       1.113 / 0.023
  e LTCTrinary                       99.1% (99 to 99)       1.165 / 0.024
  f Hybrid                           98.3% (98 to 99)       1.374 / 0.080
  g capacitor + elapsed              98.1% (96 to 99)       1.383 / 0.084
  h CfC                             99.5% (99 to 100)       0.799 / 0.039

T2 TIME-SCALE CHANGE - which of 4 periods (chance 25%); trained at 1 sample per time unit only, 800 steps; tested at a sample every ... time units (d to h are told the gap)
  neuron                                          0.5                   0.75                    1.0                    1.5                    2.0
  a Universal, no leak               23.3% (23 to 23)       33.9% (25 to 51)    100.0% (100 to 100)       34.8% (29 to 46)        19.6% (2 to 28)
  b Universal, capacitor             23.3% (23 to 23)       42.2% (25 to 51)    100.0% (100 to 100)       25.3% (25 to 25)       28.4% (28 to 28)
  c Universal, learned arms          23.3% (23 to 23)       33.7% (25 to 47)    100.0% (100 to 100)       25.3% (25 to 25)       28.4% (28 to 28)
  d LTC                              42.8% (13 to 90)      50.3% (16 to 100)      54.8% (17 to 100)       57.4% (18 to 99)       55.3% (22 to 79)
  e LTCTrinary                       77.7% (60 to 96)      90.5% (74 to 100)      97.0% (91 to 100)      96.8% (94 to 100)       87.9% (78 to 94)
  f Hybrid                           81.5% (75 to 89)      92.4% (79 to 100)    100.0% (100 to 100)       93.0% (91 to 94)       68.7% (57 to 78)
  g capacitor + elapsed             93.8% (88 to 100)     99.8% (100 to 100)    100.0% (100 to 100)       93.5% (91 to 97)       72.2% (63 to 79)
  h CfC                              23.3% (23 to 23)       45.8% (36 to 64)      83.5% (50 to 100)       31.9% (19 to 48)        26.0% (0 to 49)
  the same test with the gap NOT told to d - h (every tick treated as 1 time unit)
  d LTC                              19.9% (13 to 23)       26.6% (15 to 39)      54.8% (17 to 100)       40.5% (26 to 67)       31.5% (29 to 34)
  e LTCTrinary                       15.5% (12 to 23)       31.7% (28 to 38)      97.0% (91 to 100)       47.3% (31 to 61)       26.4% (22 to 29)
  f Hybrid                           23.3% (23 to 23)       25.2% (25 to 25)    100.0% (100 to 100)       25.3% (25 to 25)       28.4% (28 to 28)
  g capacitor + elapsed              23.3% (23 to 23)       25.8% (25 to 27)    100.0% (100 to 100)       25.3% (25 to 25)       28.4% (28 to 28)
  h CfC                              23.3% (23 to 23)       46.9% (35 to 70)      83.5% (50 to 100)       32.1% (22 to 48)        25.7% (0 to 49)

T5 NOISE - the T2 networks at the trained rate, test noise (sd; the sine has height 1; trained at 0.05)
  neuron                                         0.05                    0.2                    0.4                    0.8
  a Universal, no leak            100.0% (100 to 100)      99.4% (99 to 100)       91.0% (89 to 92)       65.4% (62 to 69)
  b Universal, capacitor          100.0% (100 to 100)       96.1% (91 to 99)       77.5% (59 to 91)       44.5% (34 to 56)
  c Universal, learned arms       100.0% (100 to 100)       94.8% (93 to 96)       68.1% (59 to 75)       38.5% (35 to 41)
  d LTC                             52.6% (15 to 100)       52.6% (20 to 94)       43.7% (17 to 74)       33.0% (22 to 48)
  e LTCTrinary                      97.2% (92 to 100)       85.9% (75 to 92)       66.1% (56 to 72)       45.6% (38 to 50)
  f Hybrid                        100.0% (100 to 100)       95.4% (93 to 98)       65.3% (55 to 74)       35.6% (33 to 38)
  g capacitor + elapsed           100.0% (100 to 100)       97.7% (96 to 99)       73.9% (69 to 78)       39.5% (38 to 42)
  h CfC                             83.2% (50 to 100)       81.1% (49 to 99)       76.4% (50 to 94)       61.2% (48 to 68)

T3 IRREGULAR SAMPLING - the same task, gaps drawn from 0.4 to 1.6 time units in training and in testing; 800 steps
  neuron                               irregular gaps           gap not told       even gaps of 0.5       even gaps of 1.0       even gaps of 2.0
  a Universal, no leak               83.8% (70 to 95)                      -       25.2% (25 to 25)       91.4% (79 to 99)       25.1% (24 to 26)
  b Universal, capacitor             93.7% (88 to 98)                      -       25.0% (25 to 25)      99.0% (97 to 100)       25.1% (25 to 25)
  c Universal, learned arms          97.5% (96 to 99)                      -       25.0% (25 to 25)    100.0% (100 to 100)       25.1% (25 to 25)
  d LTC                             97.8% (93 to 100)       92.7% (85 to 96)      97.8% (94 to 100)      98.7% (96 to 100)       71.2% (64 to 81)
  e LTCTrinary                     99.8% (100 to 100)       92.6% (89 to 95)       91.0% (82 to 98)     99.9% (100 to 100)       81.5% (50 to 98)
  f Hybrid                        100.0% (100 to 100)       94.3% (90 to 97)      96.3% (90 to 100)    100.0% (100 to 100)       91.9% (83 to 99)
  g capacitor + elapsed             99.7% (99 to 100)       94.1% (92 to 95)      98.9% (97 to 100)    100.0% (100 to 100)      96.7% (92 to 100)
  h CfC                             99.5% (99 to 100)       97.7% (97 to 99)       24.9% (25 to 25)    100.0% (100 to 100)        12.5% (3 to 25)

T4 MEMORY - hold one value for N silent ticks. Squared error as a share of always answering 0 (1.00 = nothing remembered); trained with N from 1 to 32, 800 steps; N = 64 and 128 were never trained
  neuron                                      N = 2                N = 4                N = 8               N = 16               N = 32               N = 64              N = 128    holds
  a Universal, no leak          0.04 (0.02 to 0.06)  0.06 (0.02 to 0.10)  0.08 (0.02 to 0.12)  0.17 (0.02 to 0.36)  0.56 (0.03 to 1.50)  3.84 (0.08 to 11.11) 63.10 (0.24 to 187.80)        8
  b Universal, capacitor        0.37 (0.04 to 0.95)  0.41 (0.03 to 0.99)  0.48 (0.02 to 1.00)  0.57 (0.02 to 1.00)  0.69 (0.07 to 1.00)  1.03 (0.48 to 1.63)  2.67 (1.00 to 3.91)        0
  c Universal, learned arms     0.58 (0.54 to 0.63)  0.59 (0.55 to 0.64)  0.66 (0.63 to 0.70)  0.81 (0.78 to 0.84)  0.97 (0.94 to 0.98)  1.00 (1.00 to 1.00)  1.00 (1.00 to 1.01)        0
  d LTC                         0.99 (0.98 to 1.00)  1.00 (0.99 to 1.00)  1.00 (1.00 to 1.00)  1.00 (1.00 to 1.00)  1.00 (1.00 to 1.00)  1.00 (1.00 to 1.00)  1.00 (1.00 to 1.00)        0
  e LTCTrinary                  1.00 (1.00 to 1.00)  1.00 (1.00 to 1.00)  1.00 (1.00 to 1.01)  1.00 (1.00 to 1.00)  1.00 (1.00 to 1.01)  1.00 (1.00 to 1.00)  1.00 (1.00 to 1.00)        0
  f Hybrid                      0.40 (0.22 to 0.60)  0.38 (0.19 to 0.64)  0.35 (0.15 to 0.73)  0.36 (0.11 to 0.85)  0.47 (0.19 to 0.98)  0.69 (0.52 to 1.01)  0.93 (0.87 to 1.02)        0
  g capacitor + elapsed         0.80 (0.74 to 0.87)  0.83 (0.79 to 0.89)  0.89 (0.86 to 0.93)  0.94 (0.94 to 0.96)  0.99 (0.98 to 0.99)  1.00 (1.00 to 1.00)  1.00 (1.00 to 1.00)        0
  h CfC                         0.43 (0.12 to 1.01)  0.44 (0.12 to 1.00)  0.47 (0.14 to 0.99)  0.47 (0.16 to 0.99)  0.47 (0.17 to 0.99)  0.47 (0.17 to 0.98)  0.48 (0.19 to 0.99)        0

WHAT THE HYBRID LEARNED: b in leak = sigmoid(a + b |drive|), per training (0 at birth: the Universal capacitor)
  T1: seed 0: mean |b| 0.40, from -1.38 to +0.31   seed 1: mean |b| 0.34, from -1.30 to +0.23   seed 2: mean |b| 0.30, from -1.02 to +0.19
  T2: seed 0: mean |b| 0.14, from -1.08 to +0.19   seed 1: mean |b| 0.15, from -1.05 to +0.21   seed 2: mean |b| 0.16, from -0.76 to +0.21
  T3: seed 0: mean |b| 0.20, from -1.11 to +0.22   seed 1: mean |b| 0.18, from -0.77 to +0.23   seed 2: mean |b| 0.16, from -0.87 to +0.16
  T4: seed 0: mean |b| 0.15, from -2.18 to +0.22   seed 1: mean |b| 0.17, from -2.29 to +0.22   seed 2: mean |b| 0.04, from -0.84 to +0.00
  T6: seed 0: mean |b| 0.07, from -0.13 to +0.12   seed 1: mean |b| 0.73, from -2.20 to +0.59   seed 2: mean |b| 0.93, from -2.29 to +0.25

T6 DRIVING - copy the hand rule (KP 4.0) from 224 pushed drives (12% of the pushed cars finished), windows of 20 steps, 400 training steps; then drive 200 test roads to a 400 m cap, 4 ticks per step
  each cell: distance m, completed, offset m (mean of the 3 seeds). The first column is the trained condition; d - h are told the control step (elapsed = step / 0.1 s)
  driver                       copy error     10 m/s, step 0.1 s      5 m/s, step 0.1 s     15 m/s, step 0.1 s     20 m/s, step 0.1 s    10 m/s, step 0.05 s     10 m/s, step 0.2 s
  hand rule                             -     400.0 100.0%  0.02     400.0 100.0%  0.02     262.3  61.0%  0.09     184.8  41.0%  0.12     400.0 100.0%  0.02     400.0 100.0%  0.03
  a Universal, no leak             0.0407     400.0 100.0%  0.10     400.0 100.0%  0.10     394.0  98.0%  0.11     275.7  64.5%  0.16     400.0 100.0%  0.10     400.0 100.0%  0.09
  b Universal, capacitor           0.1317     400.0 100.0%  0.28     400.0 100.0%  0.29     189.3  38.5%  0.50      35.1   0.0%  0.99     400.0 100.0%  0.29      44.0   0.0%  1.08
  c Universal, learned arms        0.0758     400.0 100.0%  0.23     400.0 100.0%  0.24     342.6  83.2%  0.25      91.6  11.7%  0.66     400.0 100.0%  0.25     204.2  33.3%  0.72
  d LTC                            0.0008     400.0 100.0%  0.03     400.0 100.0%  0.03     260.0  59.8%  0.11     181.4  40.0%  0.14     400.0 100.0%  0.03     400.0 100.0%  0.03
  e LTCTrinary                     0.0013     400.0 100.0%  0.04     400.0 100.0%  0.04     254.3  58.2%  0.13     172.1  37.5%  0.16     400.0 100.0%  0.04     400.0 100.0%  0.04
  f Hybrid                         0.2630     280.2  66.7%  0.55     280.3  66.7%  0.56     140.0  25.0%  0.88      53.1   2.3%  0.94     280.2  66.7%  0.55     279.9  66.7%  0.61
  g capacitor + elapsed            0.2718     280.2  66.7%  0.49     280.5  66.7%  0.50     174.7  31.7%  0.83      38.2   0.0%  1.04     280.2  66.7%  0.49     279.9  66.7%  0.53
  h CfC                            0.0033     400.0 100.0%  0.04     400.0 100.0%  0.04     224.1  50.3%  0.15     149.7  32.0%  0.19     400.0 100.0%  0.07     380.6  91.0%  0.19
  distance by seed (lowest to highest), the trained condition and the two changed control steps
  a Universal, no leak         10 m/s, step 0.1 s: 400 to 400 m   10 m/s, step 0.05 s: 400 to 400 m   10 m/s, step 0.2 s: 400 to 400 m
  b Universal, capacitor       10 m/s, step 0.1 s: 400 to 400 m   10 m/s, step 0.05 s: 400 to 400 m   10 m/s, step 0.2 s: 41 to 47 m
  c Universal, learned arms    10 m/s, step 0.1 s: 400 to 400 m   10 m/s, step 0.05 s: 400 to 400 m   10 m/s, step 0.2 s: 91 to 400 m
  d LTC                        10 m/s, step 0.1 s: 400 to 400 m   10 m/s, step 0.05 s: 400 to 400 m   10 m/s, step 0.2 s: 400 to 400 m
  e LTCTrinary                 10 m/s, step 0.1 s: 400 to 400 m   10 m/s, step 0.05 s: 400 to 400 m   10 m/s, step 0.2 s: 400 to 400 m
  f Hybrid                     10 m/s, step 0.1 s: 41 to 400 m   10 m/s, step 0.05 s: 41 to 400 m   10 m/s, step 0.2 s: 40 to 400 m
  g capacitor + elapsed        10 m/s, step 0.1 s: 41 to 400 m   10 m/s, step 0.05 s: 41 to 400 m   10 m/s, step 0.2 s: 40 to 400 m
  h CfC                        10 m/s, step 0.1 s: 400 to 400 m   10 m/s, step 0.05 s: 400 to 400 m   10 m/s, step 0.2 s: 343 to 400 m

trainings stopped by a loss that was not a number: none
training + testing time, all contenders and seeds, seconds of one process: T1 42, T2 612, T3 719, T4 325, T6 713
  T1 seconds per training by neuron (mean of 3; shared machine): a 1, b 1, c 1, d 4, e 4, f 1, g 1, h 1
  T2 seconds per training by neuron (mean of 3; shared machine): a 11, b 12, c 16, d 63, e 67, f 14, g 13, h 8
  T3 seconds per training by neuron (mean of 3; shared machine): a 13, b 14, c 19, d 74, e 77, f 17, g 16, h 10
  T4 seconds per training by neuron (mean of 3; shared machine): a 6, b 7, c 9, d 34, e 35, f 7, g 7, h 5
  T6 seconds per training by neuron (mean of 3; shared machine): a 14, b 14, c 19, d 73, e 79, f 15, g 15, h 9
-> results.json, models/ (the seed-0 network of every contender, one file per task)
```

## Verdict per task

- **T1, control (time does not matter):** no real difference. Every contender is at 98 to 99.5% except the fixed-leak capacitor (b), at 93.3%: a leak that cannot be turned off smears earlier ticks into the answer.
- **T2, time-scale change:** this is the liquid neuron's claim, and the claim holds, but **being told the time step is what does it, not the input-following time constant**. The three Universal settings are 100% at the trained rate and at chance at every other rate. The capacitor told the time step (g) keeps 93.8 / 99.8 / 100 / 93.5 / 72.2%. The Hybrid (f) is no better than g. LTCTrinary keeps 77.7 to 97.0%. The decimal LTC did not learn the task reliably in 800 steps (54.8% at the trained rate, seeds from 17 to 100%), so its row says little about its handling of rate. CfC, told the gap, did not carry over to other rates (23 to 46%). With the gap withheld, d to g fall to chance away from the trained rate.
- **T3, irregular sampling:** everything that is told the gap is at 97.8 to 100%; g and f at 99.7 and 100%. The Universal settings, not told, reach 83.8 / 93.7 / 97.5% (a / b / c). Trained on irregular gaps, g and f then also work at even gaps of 0.5 and 2 (g 98.9 and 96.7%), better than LTC (97.8 and 71.2%); the Universal settings and CfC are at chance or below there.
- **T4, memory:** the liquid neurons **lose outright**. LTC and LTCTrinary remembered nothing at any delay (1.00). The no-leak Universal was the best (0.04 at N = 2, 0.08 at N = 8, holding to N = 8 by the 0.10 rule) but is unstable past the trained range (63.10 at N = 128, one seed 187.80). The Hybrid (0.35 to 0.47 up to N = 32) beat the plain learned capacitor g (0.80 to 0.99): here the input-following leak helped. CfC held about half the value at every delay (0.43 to 0.48) with no decay. Nothing met the 0.10 rule beyond N = 8.
- **T5, noise:** the no-leak Universal is the most robust (65.4% at noise 0.8), then CfC (61.2%). LTCTrinary 45.6%, capacitor 44.5%, Hybrid 35.6%. The liquid neuron did not show an advantage under input noise.
- **T6, driving (copying a rule with no memory in it):** LTC and LTCTrinary copy the hand rule most closely (copy error 0.0008 and 0.0013) and drive like it at every condition, including the doubled control step. The no-leak Universal also completes every road at the trained speed and at both changed control steps, and goes further than the hand rule it copied at 15 and 20 m/s (394.0 and 275.7 m against 262.3 and 184.8 m), with a larger offset from the centre (0.10 m against 0.03 m). The capacitor settings b and c fail when the control step doubles (44.0 and 204.2 m). The Hybrid and g failed to learn in one seed of three (41 m), so their means are 280 m.

## What it costs

- An LTC neuron-tick took about 6 times a Universal no-leak neuron-tick here (424.4 against 71.4 ns), and holds 1,817 decimal numbers against 437 trinary and 25 decimal. Counted from the equations it needs 118 sigmoids, 366 decimal multiplies and 6 divides per neuron per tick; the Universal capacitor needs 23 signed adds and 4 multiplies.
- Trinary synapses cost the LTC nothing measurable in accuracy on these tasks (LTCTrinary against LTC: 99.1 against 99.3% on T1, better on T2 and on T3's irregular gaps, copy error 0.0013 against 0.0008 on T6 with the same driving) and nothing in time here, because the code still multiplies; 437 of its 1,819 numbers become trinary.
- The Hybrid adds 19 numbers and, counted from the equations, 1 multiply and 2 sigmoid / power per neuron per tick to the capacitor. Its measured time (59.0 ns) is below the Universal's (71.4 ns) only because it skips the general-purpose code path of `Universal.forward`; it is not cheaper arithmetic.
- These times are dominated by PyTorch's fixed cost per operation. They are not a measurement of what trinary arithmetic would cost in the Rust engine.

## What this says about the Universal Perceptron

- **Its `liquid` knob is misnamed.** It learns a constant decay per arm. It did not help on any time test here (c is at chance off the trained rate, like a and b).
- **The one thing worth adding as a standard knob is `elapsed`:** leak for a tick of length dt = leak^dt, written `exp(dt · log leak)`. It is what carried T2 and T3, it costs one power per neuron per tick, and with dt = 1 the neuron is unchanged.
- **The input-following leak (the Hybrid's b) is not proven.** It helped on memory (T4), was equal or slightly worse than constant leak on T2, T3 and T5, and training did move b (mean |b| 0.04 to 0.93). It is a candidate, not a standard.
- **Keep no-leak as the default** where time does not need to be carried: it won or tied T1, T5 and T6 and was the best on short memory.

## What went wrong, and what is under-tested

- **A first run failed.** The Hybrid's leak^dt was written `sigmoid(u) ** dt`; when the leak rounded to exactly 0 with dt below 1 the gradient was infinite, and all 3 T3 trainings stopped on a not-a-number within 83 steps (`log_first_run.txt`). It is now `exp(dt · logsigmoid(u))`, the same number; f and g were retrained on every task and `log.txt` is the result. A check for it is in `liquid_neuron.py`.
- **A first trial read the answer from the graded output** of the Universal's answer neurons; they started below threshold, output 0, and learned nothing. The answer is now read from the answer neurons' charge for the Universal and Hybrid, as LTC's is read from its `v`.
- LTC and CfC are not checked against the authors' library.
- One learning rate (0.01), one size (19 neurons), 3 seeds, 300 to 800 steps. The decimal LTC's poor T2 row is a training-budget result (one trial learned it by step 500 to 800, another was at chance at 400); with longer training it may match LTCTrinary. T4's zeros for LTC may be the same kind of result.
- Seed spreads are wide in T2 (LTC, CfC), T4 (a, b, h) and T6 (f, g). Differences of a few points between contenders are not established.
- T2's design makes the untold neurons' failure certain: a rhythm sampled at another rate is a different rhythm per tick. No contender was given the gap as an ordinary input, which is the obvious alternative to an `elapsed` knob and was not tested.
- T6's teacher has no memory, so T6 does not test whether a liquid time constant helps driving; and at other speeds the elapsed time per step is unchanged, so only the two control-step columns test `elapsed`. The pushed training drives were harsh (12% of the pushed cars finished).
- CfC was built without its backbone layer, and stays fully connected in T6.
- Only the "graded" output rule was used. Spiking, steady-band and signed outputs were not tested with the Hybrid beyond the reduction check.
- No spiking version and no Rust-engine version was built; `labs/neuron/sync.py` does not track `liquid_neuron.py`.
