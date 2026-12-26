# Perceptron, episode 10: A program that learns, rebuilt as wired neurons

**Difficulty:** 4 of 5

## The question

Can the smallest program that learns be rebuilt, line by line, as a hand-wired network of our neurons that does exactly the same thing?

## The idea

Learning needs three things: a place that holds what is known, a way to use it, and a rule that changes it from feedback. A program short enough to read on one screen, with a table of numbers, has all three. Each line of that program can be replaced by a few standard neurons and -1 / +1 wires, except one: the rule that changes a synapse. With that one rule added, the wired network makes the same choices as the program, trial for trial, and holds the same numbers to rounding. The same learner, with one entry per tone, was then put in the worm world: it lived 1137.1 moves on average, against 354.9 for a worm that does not steer by sound and 174.9 for one that steers but cannot learn.

## Lesson plan

| Step | What happens |
|---|---|
| Concept | Knowledge is a number per thing. Prediction reads it. Surprise is what happened minus what was predicted. Learning moves the number by a rate times the surprise. The goal is not stored: it only changes how the number is used. |
| See | The program learning on its own, then each of its lines replaced by neurons while the same life plays and the choices stay the same. |
| Touch | Flip the goal, deal the worths again, take a thing away for 400 trials, switch learning off, change the fade of the mark. |
| Prove | Run program and network on the same lives and count the trials on which they choose differently. |

## Run it

```bash
python3 labs/perceptron/ep10_learning_loop/program.py         # Part 1, a few seconds, standard library only
python3 labs/perceptron/ep10_learning_loop/network.py         # Part 2 and Part 4, about 5 minutes
python3 labs/perceptron/ep10_learning_loop/equivalence.py     # Part 3, about 5 minutes
python3 labs/perceptron/ep10_learning_loop/worm_program.py    # Part 5a, under a minute
python3 labs/perceptron/ep10_learning_loop/worm_network.py    # Part 5b and 5c, about 2 minutes
```

Code in this folder: the five scripts above and `worm_world.py` (the worm world of Games: Worm episode 3, copied unchanged; the scripts print `True` when the copy still matches that episode's file). Everything the scripts print is in `log.txt`; the numbers are in `results.json`. Nothing is trained, so there is no `models/` folder: the network is built by the code each time.

## Part 1. The program

This is the whole learner (`program.py`). `thing` is what is in front of it now, or `None`.

```python
RATE, FADE = 0.5, 0.8

class Learner:
    def __init__(self, things, learning=True, fade=FADE):
        self.V = {t: 0.0 for t in things}          # WHAT IT KNOWS: one number per thing
        self.trace = {t: 0.0 for t in things}      # how recently it took each thing
        self.before = 0.0                          # what it was expecting a moment ago
        self.learning, self.fade = learning, fade

    def moment(self, thing, goal, noise, outcome):
        now = self.V[thing] if thing else 0.0                          # PREDICT   read the table
        surprise = outcome + now - self.before                         # SURPRISE  what happened minus what it predicted
        if self.learning:
            for k in self.V:                                           # LEARN     nudge what it took recently
                self.V[k] += RATE * surprise * self.trace[k]
        take = goal * now + noise > 0                                  # CHOOSE    the goal flips the sign
        for k in self.V:                                               # REMEMBER  mark what it just took; fade the rest
            self.trace[k] = 0.0 if thing is None else self.fade * self.trace[k] + (1.0 if k == thing and take else 0.0)
        self.before = now
        return take, now, surprise
```

For a single thing with the outcome arriving straight after, those lines come down to the plain rule: `prediction = V[thing]`, `surprise = outcome - prediction`, `V[thing] += RATE * surprise`. The `trace` and the `+ now` only matter in task T5, where the outcome comes several moments late.

**Design choices.** RATE 0.5. FADE 0.8. Six coloured things with worths -3, -2, -1, +1, +2, +3, dealt at random at the start of a life. A trial is two moments: the thing is shown and it takes or leaves it, then nothing is shown and the outcome arrives (the worth if it took it, 0 if it left it). `goal` is +1 (get as much as possible) or -1 (get as little as possible). `noise` is one number the world adds to every choice: almost always ±0.001, which only breaks ties when the table says nothing; on one trial in ten it is ±100 and overrides the table (curiosity). Without the curiosity trials the learner never again samples a thing it believes is bad. 20 lives per task, seeds 0 to 19. No setting was tuned: each was chosen once, before the first run.

**Controls.** The same program with learning switched off, and a random chooser (a coin of its own).

### T1. Learn

Life 0 was dealt red +2, green -1, blue -2, yellow -3, black +3, white +1. Its first trials are guesses: the entry is 0 and the tie-break noise decides.

| Trial | Thing | Entry | Choice | Outcome | Surprise | Entry after |
|---|---|---|---|---|---|---|
| 1 | black | +0.000 | take | +3.0 | +3.000 | +1.500 |
| 2 | red | +0.000 | take | +2.0 | +2.000 | +1.000 |
| 3 | black | +1.500 | take | +3.0 | +1.500 | +2.250 |
| 9 | yellow | +0.000 | take | -3.0 | -3.000 | -1.500 |
| 10 | blue | +0.000 | take | -2.0 | -2.000 | -1.000 |
| 12 | green | +0.000 | take (curious) | -1.0 | -1.000 | -0.500 |

The learning curve, mean of 20 lives. The best possible reward per trial is 1.000; with the curiosity trials the best share of right choices is 95%.

| Trials | Program: reward, right | Learning off: reward, right | Random chooser: reward, right |
|---|---|---|---|
| 1 to 10 | +0.260, 62.5% | -0.025, 48.5% | +0.070, 51.5% |
| 11 to 20 | +0.865, 84.5% | +0.240, 55.0% | +0.250, 52.5% |
| 21 to 40 | +0.863, 91.5% | +0.037, 51.0% | +0.075, 52.2% |
| 41 to 80 | +0.905, 94.5% | +0.015, 50.6% | +0.019, 50.4% |
| 81 to 160 | +0.870, 94.4% | -0.034, 49.0% | -0.014, 49.2% |
| 161 to 300 | +0.868, 94.5% | -0.012, 49.8% | +0.008, 51.2% |

The table at the end of life 0:

| Thing | True worth | Entry | Times taken |
|---|---|---|---|
| red | +2.0 | +2.000 | 50 |
| green | -1.0 | -0.875 | 3 |
| blue | -2.0 | -1.875 | 4 |
| yellow | -3.0 | -2.906 | 5 |
| black | +3.0 | +3.000 | 40 |
| white | +1.0 | +1.000 | 46 |

Over all 20 lives every entry had the right sign (100.0%). Good things were off by 0.0000 on average, bad things by 0.2532: it stops taking what it believes is bad, so those entries are only refined on curiosity trials.

### T2. Retain

200 trials with all six things, then 400 trials in which red never appears, then red returns.

- Red's entry after the 400 trials away was the same number as before them in 20 of 20 lives. The other entries changed meanwhile in 100% of lives.
- Right choices on red: last 5 meetings before the gap 93.0%; first 5 meetings after it 94.0%; the very first meeting after it 95.0%.
- Controls on the first 5 meetings after the gap: learning off 51.0%, random chooser 58.0%.

Nothing in the program touches an entry whose thing is not there, so this result follows from the code. The run confirms it.

### T3. Adapt to a changed world

The worths are dealt again before trial 201 of 600.

| Trials from the change | Program: reward, right, mean size of surprise | Table frozen at the change: reward, right, surprise | Random chooser: reward, right |
|---|---|---|---|
| -20 to -1 | +0.868, 94.0%, 0.032 | +0.868, 94.0%, 0.032 | +0.033, 51.7% |
| +1 to +5 | +0.270, 57.0%, 2.099 | +0.200, 54.0%, 2.198 | +0.240, 55.0% |
| +6 to +10 | +0.340, 64.0%, 1.456 | +0.200, 58.0%, 2.035 | +0.110, 52.0% |
| +11 to +20 | +0.240, 62.0%, 1.421 | -0.200, 43.0%, 2.933 | -0.015, 50.5% |
| +21 to +40 | +0.537, 76.5%, 0.463 | -0.055, 50.2%, 2.632 | +0.040, 53.8% |
| +41 to +80 | +0.656, 79.1%, 0.267 | -0.045, 47.9%, 2.528 | -0.044, 46.5% |
| +81 to +160 | +0.754, 88.5%, 0.132 | -0.055, 49.7%, 2.522 | -0.041, 50.2% |
| +161 to +400 | +0.845, 91.6%, 0.032 | -0.056, 47.7%, 2.501 | +0.025, 49.9% |

- The surprise jumps from 0.032 to 2.099 at the change and is back to 0.032 by the last stretch.
- **Recovery is lopsided.** Things that turned bad (31 over the 20 lives): the entry had the new sign in all 31, after a median of 11 trials (slowest 40). Things that turned good (31): the entry had the new sign in 28 of them by the end of the life, after a median of 69 trials (slowest 348). A thing that turned bad is still being taken, so it is corrected at once. A thing that turned good is being left, and is only found out on a curiosity trial.
- Every entry had the sign of its new worth again in 17 of 20 lives, after a median of 92 trials (fastest 26, slowest 348). In the other lives at least one entry had not by trial 600.
- With the table frozen at the change, right choices stay near half and the surprise stays near 2.5.

### T4. Same knowledge, different goal

Goal "as much as possible" for 200 trials, then "as little as possible" from trial 201, then back from trial 301. "Right" means right for the goal in force.

| | Program | Learning off | Random chooser |
|---|---|---|---|
| Last 20 trials before the first flip | 94.0% | 48.5% | 51.7% |
| The first trial after it | 100.0% | 75.0% | 60.0% |
| Trials 1 to 10 after it | 93.5% | 51.0% | 48.0% |
| Trials 11 to 100 after it | 95.1% | 49.9% | 49.6% |
| The first trial after the second flip | 85.0% | 15.0% | 40.0% |
| Trials 1 to 10 after it | 93.0% | 46.0% | 50.5% |
| Trials 11 to 100 after it | 95.2% | 50.7% | 51.3% |

- The choices are right for the new goal from the first trial after the flip, with no relearning. A "first trial" row rests on 20 trials (one per life), so the 100.0%, 85.0%, 75.0% and 15.0% are coarse.
- The flip changes no entry: after the first trial under the new goal, every entry except that trial's own thing was the same number as before, in 20 of 20 lives.
- Life 0 after 200 trials, asked on a copy what it would do with each thing: right in 12 of 12 (take red, black and white and leave the rest under "as much as possible"; the exact opposite under "as little as possible"), with entries +2.0000, -0.8750, -1.7500, -2.8125, +3.0000, +1.0000.

### T5. Prediction across time

A pass is cue → hall 1 → hall 2 → ending. The ending is +1 after the bell and -1 after the buzzer, and arrives three moments after the cue. The halls are the same whichever cue came first. The prediction is read at the cue.

| Passes | Program (FADE 0.8): at the bell, at the buzzer, right sign | No trace (FADE 0) | Full trace (FADE 1) |
|---|---|---|---|
| 1 | +0.000, +0.000, 0.0% | +0.000, +0.000, 0.0% | +0.000, +0.000, 0.0% |
| 2 | +0.280, -0.213, 75.0% | +0.000, +0.000, 0.0% | +0.438, -0.333, 75.0% |
| 3 to 4 | +0.275, -0.315, 70.0% | +0.000, +0.005, 7.5% | +0.404, -0.478, 70.0% |
| 5 to 8 | +0.502, -0.544, 97.5% | -0.031, +0.021, 35.0% | +0.769, -0.834, 97.5% |
| 9 to 16 | +0.606, -0.615, 99.4% | -0.022, +0.009, 43.8% | +0.949, -0.944, 99.4% |
| 17 to 32 | +0.671, -0.636, 100.0% | +0.069, +0.015, 55.0% | +0.998, -0.998, 100.0% |
| 33 to 60 | +0.622, -0.661, 100.0% | -0.040, -0.056, 48.2% | +1.000, -1.000, 100.0% |

With learning off every cell is +0.000 and 0.0%.

- **Credit reaches back.** After the first pass the cue already predicts the ending with the right sign in 75.0% of second passes, and in 100.0% from pass 17 on. It predicts three moments before the outcome arrives.
- **The size is short of the truth with FADE 0.8.** The cue's prediction settles near ±0.6, not ±1. The table after 60 passes, mean of 20 lives: bell +0.578, buzzer -0.656, hall 1 -0.152, hall 2 -0.151. The cue is also pulled toward what the halls predict, and the halls cannot know the ending. With FADE 1 it settles at +1.000 and -1.000.
- **Without the mark it fails.** With FADE 0 the cue has the right sign 48.2% of the time in passes 33 to 60: credit would have to pass through the halls one step at a time, and the halls are the same for both endings.
- **The surprise at the ending does not shrink:** 1.000, 0.750, 1.212, 0.634, 0.980, 1.018, 1.158 at passes 1, 2, 4, 8, 16, 32, 60. Hall 2 is in front of it when the ending arrives, and hall 2 cannot tell which ending it will be.

## Part 2. The network

`network.py` builds the same learner from standard Universal Perceptron neurons on `Board`s. Every wire is -1 or +1 and every scale is 1, so the numbers read in worth units. Yes / no neurons are the "steady band" setting with a threshold; level neurons are the "graded" setting. No neuron keeps charge (time constant 0.01 ticks).

### Program line → wiring

| Program line | Wiring |
|---|---|
| `V[thing]` (what it knows) | one **plastic synapse** from each `front <thing>` neuron to the value neurons |
| `now = V[thing]` (predict) | `val+` and `val-`: the sum of what the synapses deliver, as its positive part and its negative part (a level neuron cannot send below 0) |
| `self.before = now` | `bef+`, `bef-`: read `val+`, `val-` one moment late (a wire inside the board is one tick late) |
| `surprise = outcome + now - before` | `better` = positive part, `worse` = negative part of outcome + val+ − val- − bef+ + bef- |
| `take = goal * now + noise > 0` | `pos` fires if val+ − val- + noise > 0; `neg` if val- − val+ + noise > 0; `win` / `lose` say which goal is in force; `and win` = win AND pos; `and lose` = lose AND neg; `take` = either |
| `trace[k] = fade * trace[k] + took` | `took <thing>` = front AND take; `tr <thing>` adds it to FADE × its own last output (a wire to itself, scale 0.8) |
| `trace = 0` when nothing is in front | `none` (no front neuron on) switches every `tr` neuron off through a -1 wire |
| `V[k] += RATE * surprise * trace[k]` | **the synapse rule, the one added mechanism**: each plastic synapse changes by RATE × (better − worse) × its own `tr` neuron's last output |

### Wiring diagram

```
 thing lines ──> front <thing> ══plastic synapse══> val+ ──> bef+ (one moment late)
 (one per thing)      │                             val- ──> bef-
                      │                               │
 goal line ──> win    │        noise line ──> pos <───┤ (+val+ −val- +noise)
           └─> lose   │                   └─> neg <───┘ (−val+ +val- +noise)
                      │   win + pos ──> and win ──┐
                      │   lose + neg ─> and lose ─┴──> take ──> out: take or leave
                      │                                 │
                      └──────────> took <thing> <───────┘      (front AND take)
                                        │
                     none ──(−1)──> tr <thing> <──(+1, scale 0.8)── itself
                                        │
 outcome line ──> better  (+outcome +val+ −val- −bef+ +bef-)     the synapse rule reads
              └─> worse   (the same with every sign turned)      better, worse and tr
```

**How a moment runs (a design choice).** The network is a clocked circuit. The neurons sit on 8 small boards read in order within one moment, each fed by the ones before it, as episode 4 feeds its count board into its read board. What has to last from one moment to the next sits on wires inside a board, which are one tick late: `bef` reads `val`, `tr` reads itself, and the synapse rule reads `tr`'s output of the moment before. The order of the boards is set by the script, not by a neuron.

**How a synapse holds a graded strength within the -1 / 0 / +1 rule.** Two ways were built.

- **Decimal amount beside the wire** (`store="decimal"`): the wire is +1 and a decimal "learned amount" is kept beside it, as the worm's plastic synapses keep one. The synapse delivers amount × sender and the neuron reads that as a graded input. Chosen as the main form because it can hold the program's number exactly.
- **Bank of trinary synapses** (`store="bank"`): 16 synapses per thing, each -1, 0 or +1 and nothing else, read through one scale of 0.25. The strength is 0.25 × their sum. A nudge moves round(nudge / 0.25) of them one step. Purely trinary; the strength moves in steps of 0.25 and cannot pass ±4.

### What the network prints on the five tasks

`network.py` prints the same tables as `program.py` for the wired learner and its own learning-off control (both are in `log.txt`). Every figure in them is the same as the program's, except two cells of the T5 table, where the program's number is an exact tie for rounding and the network's is a rounding gap to one side: with full trace, pass 2, the bell's prediction prints +0.438 for the program and +0.437 for the network; and one no-trace cell (passes 3 to 4, at the bell) prints +0.000 for the program and -0.000 for the network.

## Part 3. Are they the same?

`equivalence.py` gives the program and the network the same lives (same seed: same things, noise, deals, flips and endings) and compares them trial by trial.

**Decimal synapses**, 20 lives per task:

| Task | Same choice | Lives the same all through | Largest gap in a stored value | Largest gap in a prediction | Largest gap in a surprise |
|---|---|---|---|---|---|
| T1 learn | 6000 of 6000 | 20 of 20 | 2.005e-13 | 3.189e-13 | 3.129e-13 |
| T2 retain | 14000 of 14000 | 20 of 20 | 2.005e-13 | 3.220e-13 | 3.193e-13 |
| T3 changed world | 12000 of 12000 | 20 of 20 | 6.106e-13 | 7.521e-13 | 7.376e-13 |
| T4 goal flips | 8000 of 8000 | 20 of 20 | 2.005e-13 | 3.189e-13 | 3.129e-13 |
| T5 across time | 1200 of 1200 | 20 of 20 | 5.875e-13 | 3.054e-13 | 6.946e-13 |

(T5 has no choice to make, so "same choice" there is "same sign of the prediction at the cue".)

- **Every choice is the same, in every life of every task** (the first two columns above).
- **Stored values are equal to rounding, not exactly.** The largest gap anywhere is 7.521e-13. Two causes: the neuron adds the same numbers in a different order from the program; and a neuron written with threshold 0 really has the threshold e^-30, the smallest `Board` gives the threshold knob, so a level neuron sends that much less than the program's number.
- The closest any choice came to its threshold was 1.00e-03 (the size of the tie-break noise), against a rounding gap of at most 7.521e-13, so rounding never decided a choice.
- **There is no one-tick lag between them**, because of the clocked design: the boards are read in order within a moment. A network on one board with every neuron one tick late would need each moment held for several ticks and its marks and delays gated by a clock; that was not built.

**Banks of 16 synapses, each -1 / 0 / +1:**

| Task | Same choice | Lives the same all through | Largest gap in a stored value | Mean gap in the table at the end | Right choices, program / network |
|---|---|---|---|---|---|
| T1 learn | 6000 of 6000 | 20 of 20 | 1.875e-01 | 3.076e-02 | 92.9% / 92.9% |
| T2 retain | 14000 of 14000 | 20 of 20 | 1.875e-01 | 1.642e-02 | 94.2% / 94.2% |
| T3 changed world | 11990 of 12000 | 16 of 20 | 2.637e+00 | 5.755e-02 | 89.0% / 89.0% |
| T4 goal flips | 8000 of 8000 | 20 of 20 | 1.875e-01 | 1.990e-05 | 93.6% / 93.6% |
| T5 across time | 1200 of 1200 | 20 of 20 | 5.683e-01 | 1.431e-01 | (see below) |

- On T1, T2 and T4 the bank network made every choice the program made, with stored values within 0.1875 (under one step of 0.25).
- On T3 it chose differently on 10 of 12,000 trials, in 4 of 20 lives (first at trials 227, 398, 424 and 553). Once a choice differs the two are living different lives, which is where the 2.637 gap comes from. Right choices were 89.0% for both.
- On T5 the values differ by up to 0.5683. The mean distance of the cue's prediction from the true ending in passes 33 to 60 was 0.357 for the program and 0.228 for the bank network: the coarse steps happened to leave it nearer. That is not evidence the bank is better.
- **The difference in accuracy:** decimal synapses reproduce the program's stored values to within 7.521e-13 and every choice; banks of 16 reproduce every choice except 10 of the 12,000 in T3, and its values to within a step of 0.25 where the lives stay the same.

## Part 4. What it costs and what it cannot do

Counted from the boards by `network.py`, for 6 things:

| How a strength is stored | Neurons | Fixed wires | Plastic synapses | Per extra thing: neurons / wires / plastic | Needed whatever the number of things: neurons / wires |
|---|---|---|---|---|---|
| Decimal amount beside a +1 wire | 32 | 80 | 6 | 3 / 9 / 1 | 14 / 26 |
| Bank of 16 synapses, -1 / 0 / +1 | 32 | 260 | 96 | 3 / 39 / 16 | 14 / 26 |

- **Per thing:** 3 neurons (`front`, `took`, `tr`) and one plastic synapse (or 16).
- **Per action:** take / leave uses 9 of the 14 fixed neurons (`val+`, `val-`, `bef+`, `bef-`, `pos`, `neg`, `and win`, `and lose`, `take`). A second action with its own worths would need those again, plus its own synapse and its own `took` / `tr` pair per thing. Not built.
- **Per step of delay:** no neuron. The `tr` neuron's wire to itself carries the mark. What a delay costs is strength: the mark left after 1, 2, 3, 5, 10 moments is 0.800, 0.640, 0.512, 0.328, 0.107.
- **What grows when the task grows:** one entry per thing. Every new thing costs 3 neurons and a synapse, and nothing learned about one thing carries over to another, however alike they are. To share knowledge between similar things, a thing would have to be a pattern across several sender neurons instead of one neuron of its own, so that one nudge moves every thing that shares those senders. That was not built or measured here.
- **What the design cannot do as built:** in a chain, leaving a thing still produces a surprise that reaches the marks of earlier things (the tasks here never leave anything in a chain). The curiosity noise is drawn by the world, not made by a neuron.

## Part 5. The learner inside the worm's life

The world is the snake world of Games: Worm episode 3, copied unchanged: only hunger kills; food, a timed bonus, poison and a slow predator are each dealt one of four tones at random per game; 17 analogue senses including two ears that report each tone's loudness on the left and on the right. The 200 games are that episode's 200 test games (seed 999,983, at most 6,000 moves).

### 5a. The program

`WormLearner` in `worm_program.py` keeps one entry per **tone** and uses the same three lines:

```python
near = [left[k] + right[k] > NEAR for k in range(4)]               # which tones are within 3 cells
now = sum(self.V[k] for k in range(4) if near[k])                  # PREDICT   read the table
surprise = gave - took - self.before                               # SURPRISE  what happened minus what it predicted
tag = [self.was[k] and gave + took > FEEL for k in range(4)]
if self.learning:
    for k in range(4):                                             # LEARN     nudge what was near when it was felt
        if tag[k]:
            self.V[k] += RATE * surprise
pull = sum(self.V[k] * right[k] for k in range(4)) - sum(self.V[k] * left[k] for k in range(4))
want = pull + noise                                                # USE       steer by the table
go_right, go_left = (want > DEAD, -want > DEAD) if goal > 0 else (-want > DEAD, want > DEAD)   # the goal flips it
if white > AHEAD or green - red > AHEAD:                           # REFLEX    wall or own body straight ahead
    go_left = wall_right - wall_left > EDGE
    go_right = not go_left
turn = int(go_right and wall_right <= SIDE) - int(go_left and wall_left <= SIDE)
self.was, self.before = near, now
```

**Design choices.** Every entry starts at +0.5, not 0 (CURIOUS): an unknown tone attracts, so the worm goes and meets what it does not know. RATE 0.5 and the one-move-in-ten noise are as in Part 1. A tone is "near" within 3 cells. `gave` and `took` are the worm's own senses 16 and 17, in units of 50 health. The two reflexes (turn away from something solid ahead; never turn into a wall or body touching that side) learn nothing. The chain part of Part 1 (the fading mark and the `+ now`) is not used: the mark is one move old and is used only when something is felt. The reason is reasoned, not measured: a predator that has just bitten is still near, so the chain rule would judge each bite against the worm's own expectation of the next one. Each setting was chosen once, before the first run.

**Controls on the same 200 games.** Learning off: the same program with the table frozen at birth (every tone +0.5, so it steers toward everything for ever). Random walker: the same reflexes and noise with an empty table (all 0, frozen), so it never steers by sound.

**Whole lives**, mean of 200 lives:

| | Moves lived | Median | Food | Bonus | Poison | Bites | Bumps |
|---|---|---|---|---|---|---|---|
| Worm program | 1137.1 | 1120 | 9.09 | 2.96 | 1.09 | 2.88 | 18.86 |
| Learning off | 174.9 | 159 | 0.38 | 0.28 | 0.44 | 3.38 | 0.12 |
| Random walker | 354.9 | 319 | 0.07 | 0.04 | 0.07 | 0.87 | 0.00 |

- The learner lives 1137.1 moves against 174.9 with learning off and 354.9 for the random walker. None of the 200 lives of any of them reached move 6,000.
- **Learning off is worse than not steering at all.** A worm that is drawn to every tone and never changes its mind walks to the predator and the poison (3.38 bites in 174.9 moves).
- **How the lives end.** 3705 of the learner's 3771 bumps happened with something solid straight ahead and touching both sides: the worm is boxed in by wall and its own body, cannot back out, and bumps until it starves. 112 of 200 lives had such a bump in their last 20 moves. This is a limit of the two reflexes, not of the table.
- For scale, episode 3's own log gives, on these same 200 games: its hand rule, which is told what each item is, 2116 moves lived; its two best evolved brains 1242 and 1387; its other evolved brains between 389 and 406.

**Does it improve within one life?** Meals (food + bonus) and hurts (poison + bites + bumps) per 100 moves:

| Stretch of the life | Meals per 100 | Hurts per 100 | Lives it rests on |
|---|---|---|---|
| Moves 1 to 100 | 1.005 | 1.535 | 200 |
| Moves 101 to 200 | 1.203 | 0.895 | 172 |
| Moves 201 to 400 | 1.277 | 0.427 | 150 |
| Moves 401 to 800 | 1.178 | 0.168 | 128 |
| Moves 801 to 1600 | 1.029 | 0.223 | 51 |
| Moves 1601 to 3200 | 0.906 | 0.125 | 2 |

| Quarter of each life | Learner: meals, hurts | Learning off: meals, hurts | Random walker: meals, hurts |
|---|---|---|---|
| First | 1.196, 0.831 | 0.996, 1.575 | 0.028, 0.159 |
| Second | 1.187, 0.225 | 0.387, 2.256 | 0.067, 0.236 |
| Third | 1.035, 0.155 | 0.114, 2.503 | 0.028, 0.253 |
| Fourth | 0.822, 6.610 | 0.000, 2.599 | 0.000, 0.410 |

(Each quarter rests on all 200 lives.)

- **Hurts fall within a life:** from 1.535 per 100 moves in the first 100 moves to 0.168 in moves 401 to 800. With learning off they rise.
- **Meals do not rise.** They start at about 1 per 100 moves because the curious start already sends the worm to every tone, and they drift down later in long lives.
- The fourth quarter's 6.610 hurts are the boxed-in bumps at the end of a life.
- Later rows rest on fewer lives, and those are the lives that lasted, so the rows are not the same worms throughout.

**The table at the end of the life**, for each thing's tone (lives = lives that met it at all):

| Thing | Lives | Entry at birth | Entry at the end | What its meetings gave | Entry has the right sign |
|---|---|---|---|---|---|
| Food | 169 | +0.500 | +0.316 | +0.467 | 94.7% |
| Bonus | 156 | +0.500 | +0.788 | +0.858 | 98.7% |
| Poison | 198 | +0.500 | -0.091 | -0.544 | 99.0% |
| Predator | 200 | +0.500 | -0.254 | -0.307 | 96.0% |

- The signs are right in 94.7 to 99.0% of lives. The sizes are rough. Poison is met 1.09 times a life on average: one nudge takes its entry from +0.500 to just below 0, and after that the worm stays away, so the entry is never refined. This is the same effect as the bad things in T1.
- "What its meetings gave" is the mean felt at that thing's meetings, in units of 50 health. There is no single true worth for food: it fills health up to 90, so it gives much to a hungry worm and nothing to a full one. One number per tone can only hold an average of what the worm happened to get.
- A bump felt while a tone is near is blamed on that tone. In life 1 below, food's entry ends at -0.014 after 38 bumps.

**Surprise at each meeting**, mean size (lives it rests on):

| Thing | 1st meeting | 2nd | 3rd | 4th to 10th | 11th and later |
|---|---|---|---|---|---|
| Food | 0.497 (169) | 0.473 (155) | 0.412 (143) | 0.329 (135) | 0.283 (62) |
| Bonus | 0.444 (156) | 0.430 (125) | 0.341 (96) | 0.317 (78) | 0.219 (2) |
| Poison | 1.097 (198) | 0.495 (30) | 0.714 (3) | 0.619 (1) | none (0) |
| Predator | 0.914 (200) | 0.462 (193) | 0.320 (116) | 0.260 (54) | 0.050 (4) |

The surprise is largest at the first meeting with the two things that hurt (it expected +0.5 and was hurt) and falls with each meeting. Only 30 of 198 lives met poison a second time.

**Individual lives.** The table through the first five lives, as entries for the tone of food / bonus / poison / predator:

| Life | Moves | Food | Bonus | Poison | Bites | Bumps | Table at 25% of the life | At 50% | At 75% | At the end |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 203 | 1 | 0 | 1 | 2 | 0 | +0.260 +0.500 +0.500 +0.500 | +0.260 +0.500 +0.500 +0.050 | +0.260 +0.500 +0.500 +0.050 | +0.260 +0.500 -0.050 +0.050 |
| 1 | 1446 | 9 | 5 | 1 | 4 | 38 | +0.545 +1.076 -0.050 -0.288 | +0.411 +0.931 -0.050 -0.288 | +0.411 +1.255 -0.050 -0.288 | -0.014 +1.168 -0.050 -0.765 |
| 2 | 1461 | 15 | 1 | 1 | 3 | 27 | +0.681 +0.133 -0.234 -0.175 | +0.403 +0.133 -0.234 -0.288 | +0.543 +0.133 -0.234 -0.288 | +0.257 +0.133 -0.234 -0.288 |
| 3 | 119 | 0 | 0 | 1 | 2 | 0 | +0.500 +0.500 +0.500 +0.050 | +0.500 +0.500 -0.050 +0.050 | +0.500 +0.500 -0.050 +0.050 | +0.500 +0.500 -0.050 -0.175 |
| 4 | 836 | 3 | 1 | 1 | 2 | 0 | +0.500 +1.330 -0.050 +0.050 | +0.290 +1.330 -0.050 -0.175 | +0.465 +1.330 -0.050 -0.175 | +0.465 +1.330 -0.050 -0.175 |

Life 0's three meetings: move 46 food, surprise -0.48 (it was full, so the meal gave almost nothing); move 78 predator, surprise -0.90; move 161 poison, surprise -1.10. Lives 0 and 3 are short: after one bite the predator's entry is still +0.050, so the worm does not yet avoid it.

**Same knowledge, opposite goal.** From move 1,501 the goal input says "get as little as possible". 51 of the 200 lives reached move 1,600 without the flip.

- Life 5's table just before the flip and one move after it is the same: food +0.37, bonus +0.73, poison -0.05, predator -0.29.
- Life 5, per 100 moves: in the 300 moves before the flip, food 1.00, bonus 0.33, no hurts. After the flip to its death (101 moves): food 0.00, bonus 0.00, bites 1.98, bumps 19.80. Without the flip, the same 101 moves: food 0.99, bonus 0.99, no hurts. It lived 1601 moves with the flip and 1819 without.
- All 51 such lives from the flip on, per 100 moves: flipped, food 0.00, bonus 0.00, poison 0.10, bites 1.53, bumps 6.32, 1628 moves lived; not flipped, food 0.74, bonus 0.36, poison 0.00, bites 0.05, bumps 2.48, 2129 moves lived.
- With the goal flipped it eats nothing at all and is bitten far more often (1.53 against 0.05 bites per 100 moves), with the table unchanged.

### 5b. The wired worm

`worm_network.py` wires `WormLearner` line for line from the same neurons, with the same one synapse rule:

| Program line | Wiring |
|---|---|
| `V[k]` | per tone, one learned amount, delivered by three plastic synapses that get the same nudges: `near k` → val, right ear k → `P` / `N`, left ear k → `P` / `N` |
| `near`, `was` | `near k`: both ear lines of the tone, threshold NEAR; `was k`: reads `near k` one move late |
| `now`, `before`, `surprise` | `val+`, `val-`, `bef+`, `bef-`, `better`, `worse`, as in Part 2, with gave − took as the outcome |
| `tag` | `felt`: gave + took above FEEL; `tag k` = was k AND felt |
| `V[k] += RATE * surprise` if tagged | the synapse rule: RATE × (better − worse) × `tag k` |
| `want > DEAD`, `-want > DEAD` | `P`, `N`: sum of amount × right ear, minus sum of amount × left ear, plus noise |
| the goal flips it | `win`, `lose`; `win P`, `lose N`, `win N`, `lose P` |
| the two reflexes | `wall`, `body`, `blocked`, `pick left`, `pick right`, `forced right`, `forced left`, `free right`, `free left`, `side right`, `side left` |
| `turn` | `right`, `left`, and `turn` (+1 wire from right, -1 from left; sends +1 / 0 / -1) |

One network plays all 200 games side by side, each game with its own synapse amounts. A move runs through 9 boards in order.

The network's own tables (in `log.txt`) are the same as the program's in every figure except last digits that sit on a rounding tie: the predator's first-meeting surprise prints 0.914 for the program and 0.913 for the network, and the predator's entry in lives 1 and 2 prints -0.288 for the program and -0.287 for the network.

**The equivalence check**, same 200 games and same noise, move by move:

| Run | Same turn | Every turn of the life the same | Same number of moves lived | Largest gap, table entry against synapse amount | Learning events, program / network |
|---|---|---|---|---|---|
| Learning | 227612 of 227612 moves | 200 of 200 lives | 200 of 200 | 4.388e-13 | 2946 / 2946 |
| Learning off | 35173 of 35173 | 200 of 200 | 200 of 200 | 0.000e+00 | 794 / 794 |
| Random walker | 71189 of 71189 | 200 of 200 | 200 of 200 | 0.000e+00 | 197 / 197 |
| Goal flipped at move 1,501 | 202289 of 202289 | 200 of 200 | 200 of 200 | 4.388e-13 | 2765 / 2765 |

The wired network made the same turn as the program on every move of every life, lived the same number of moves in all 200 games, and had the same meals, hurts and bumps on every move. The only difference is the rounding gap of at most 4.388e-13 in a stored amount (6.228e-13 in a surprise), for the reasons given in Part 3.

### 5c. What the wired worm learner uses

| Board, in the order a move reads them | Neurons | Kind | Fixed wires |
|---|---|---|---|
| sense | 16 | yes / no | 23 |
| value | 4 | level | 10 |
| logic | 6 | yes / no | 11 |
| surprise | 2 | level | 8 |
| pull | 2 | yes / no | 18 |
| gate | 6 | yes / no | 12 |
| free | 2 | yes / no | 6 |
| side | 2 | yes / no | 6 |
| motor | 1 | yes / no | 2 |
| **all** | **41** | | **96** |

- 41 neurons, 96 fixed wires, 12 plastic synapses holding 4 learned amounts.
- Per tone: 3 neurons (`near`, `was`, `tag`) and 3 plastic synapses. The other 29 neurons do not grow with the number of tones.
- It reads 15 of the worm's 17 senses (not blue light, not the health level), plus the goal line and the noise line.

## What had to be added beyond wiring

1. **The synapse rule**: a plastic synapse delivers its amount × its sender, and changes by RATE × (better − worse) × its tag neuron. It runs beside the neuron, as the worm's plastic synapses do; it is not a knob of the neuron.
2. **The clock**: the script reads the boards in order within a moment. No neuron does that.
3. **From outside**: the goal line and the noise line are inputs. Nothing in the network makes the curiosity noise.

In the worm, the three synapses of a tone are stored as one number, on the argument that they receive identical nudges. They were not run as three separate numbers.

## What this does not show

- 20 lives per task in Parts 1 to 3; no spread across lives is given.
- The learner has one entry per thing. Nothing here generalises.
- The steering rule and the two reflexes were written by hand. Only the four entries are learned.
- The worm's deaths are mostly the boxed-in trap, which no amount of learning in this table can fix.
- No spiking version and no single-board, one-tick-per-neuron version was built.
- The bank of trinary synapses was not tried in the worm.
- The app's tests (`npm test`) were not run for this episode; it changes nothing they cover.
