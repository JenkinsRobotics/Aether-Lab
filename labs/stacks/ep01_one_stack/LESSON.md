# Stacks, episode 1: One prewired stack against a flat brain

**Difficulty:** 2 of 5

## The question

Does one prewired stack, with a different kind of neuron in each section, match or beat a flat brain with the same number of neurons, on a game that already works?

## The idea

A stack is a column of five sections: sensor, pattern, memory, decision, output. Each section is a group of standard universal-perceptron neurons of one kind, the kind the catalogue (`../../NEURONS.md`) measured best for that job. The kinds and the section-to-section wiring are fixed in advance; evolution only finds the weights, thresholds, biases and time constants inside them. The owner's plan is to build regions and brains out of copies of this column, so the first test is one column against a flat worm brain of the same size.

```
 20 senses (eye 4, ears 8, whiskers 2, inside 3, recall 3)
      |
 1 SENSOR    8 neurons   kind under test: no-leak / capacitor / learned-decay arms   sends -1 / 0 / +1
      |
 2 PATTERN   8 neurons   level (out="relu", no memory)                              sends a decimal level
      |  \
      |   3 MEMORY   4 neurons   capacitor, a loop (reads pattern + itself)         sends -1 / 0 / +1
      |  /
 4 DECISION  6 neurons   no-leak, a loop (reads pattern + memory + itself)          sends -1 / 0 / +1
      |
 5 OUTPUT    1 motor neuron, no-leak    -1 left / 0 straight / +1 right (sign of its sum over the move's ticks)

 27 neurons. Every weight -1 / 0 / +1. Every neuron reads the tick before (single-cycle). 4 ticks per move.
```

## Lesson plan

| Step | What happens |
|---|---|
| Concept | Five sections, one kind of neuron each, wired section to section; a flat brain of the same size beside it. |
| See | Both brains playing the same game, every neuron's output drawn section by section, and the training curves of all brains. |
| Touch | Change the number of ticks per move and watch how many of the motor's votes answer what the snake sees now. |
| Prove | Count, before running anything, how many ticks a sense needs to reach the motor in each brain; then read the scores. |

## Run it

```bash
python3 labs/stacks/ep01_one_stack/stack.py                # evolve brains A to E (800 generations) and score
python3 labs/stacks/ep01_one_stack/stack.py evolve 800 FG  # add the two side-checks and score everything
python3 labs/stacks/ep01_one_stack/stack.py score          # score the saved brains again
python3 labs/stacks/ep01_one_stack/stack.py check          # real layers, batched copy and fast copy on random brains
```

Code in this folder: `stack.py` (the brains, the world, the real-neuron scoring, the scorecard) and `fast.c` (a copy of the world and the section equations for evolution only; `stack.py` compiles it with `cc`). Everything the script prints is in `log.txt`; the numbers are in `results.json`.

## Saved networks

In `models/`: `champions.pt` (21 brains: 7 kinds x 3 seeds, with their training curves).

## Measured results

Every number below was printed by `stack.py` (see `log.txt`).

**The world** is Games: Worm episode 4's memory world, copied unchanged: a snake on a 64 × 64 grid, only hunger kills, food / a timed bonus / poison / a slow predator, colours and tones dealt at random every game, 20 analogue senses, and a 4-slot one-shot memory in the snake's body (switched on for every brain here).

**The brains.** Flat brains are the worm layout, all no-leak neurons: inter neurons read the senses, command neurons read the inter neurons and each other, one motor neuron reads the command neurons.

| Brain | Neurons | Connections allowed | Ticks a move |
|---|---|---|---|
| A flat 19 (12 inter / 6 command / 1 motor), no leak | 19 | 354 | 4 |
| B flat 27 (16 / 10 / 1), no leak | 27 | 590 | 4 |
| C stack 27, no-leak sensors | 27 | 386 | 4 |
| D stack 27, capacitor sensors (leak chosen per neuron by evolution) | 27 | 386 | 4 |
| E stack 27, learned-decay arms in the sensors (`taus` arms + `liquid=True`) | 27 | 706 | 4 |
| F side-check: stack C at 8 ticks a move | 27 | 386 | 8 |
| G side-check: stack C with no-leak neurons in the pattern section | 27 | 386 | 4 |

**The budget.** 800 generations for every brain and seed, three seeds each; 128 snakes, 16 kept, 8 new games of at most 1,500 moves per generation (the worm episodes' evolution settings and mutation rates). Two processes, CPU. Evolution ran on `fast.c`; one run took 156 to 338 seconds for brains A to E. Episode 4's own result (1,382 / 2,178 / 1,979 moves) came from 1,000 generations on the Rust engine and is not the same budget, so brain A was run again here.

**How it is measured.** Scores are from the real `Universal` layers, one layer per section, on 200 games the evolution never saw, at most 6,000 moves. The copy that evolution ran on gave the same life as the real layers in 4,200 of 4,200 games (21 brains × 200 games).

### Scores

Per game, mean of 200 unseen games, one column per evolution seed. A snake that never eats lives at most 400 moves.

| Brain | Moves lived, seed 0 / 1 / 2 | Mean | Food, seed 0 / 1 / 2 | Mean | Poison | Bites | Connections used |
|---|---|---|---|---|---|---|---|
| Hand rule (told what each item is) | 2116 | | 29.7 | | 0.49 | 5.0 | |
| A flat 19 | 1901 / 2156 / 387 | 1481 | 17.1 / 20.0 / 0.0 | 12.4 | 0.78 | 2.3 | 231 to 238 of 354 |
| B flat 27 | 1846 / 1550 / 1648 | 1682 | 20.2 / 15.6 / 17.0 | 17.6 | 0.92 | 6.5 | 396 to 405 of 590 |
| C stack, no-leak sensors | 397 / 446 / 409 | 417 | 0.1 / 0.4 / 0.1 | 0.2 | 0.18 | 0.1 | 233 to 251 of 386 |
| D stack, capacitor sensors | 373 / 412 / 387 | 391 | 0.0 / 0.1 / 0.1 | 0.1 | 0.04 | 0.1 | 248 to 264 of 386 |
| E stack, learned-decay arms | 370 / 363 / 384 | 372 | 0.1 / 0.1 / 0.1 | 0.1 | 0.07 | 0.3 | 444 to 482 of 706 |
| F side-check: C at 8 ticks | 1470 / 1342 / 399 | 1070 | 15.3 / 9.7 / 0.1 | 8.4 | 0.61 | 3.3 | 254 to 270 of 386 |
| G side-check: C, no-leak pattern | 393 / 407 / 401 | 400 | 0.1 / 0.1 / 0.1 | 0.1 | 0.11 | 0.1 | 250 to 265 of 386 |

Remembered values at the end of a game (food / bonus / poison / predator), brains that eat: A seed 1 +0.49 / +0.59 / −0.81 / −0.59; B seed 0 +0.38 / +0.48 / −0.72 / −0.62; F seed 0 +0.35 / +0.49 / −0.77 / −0.62. Stack C seed 1, the best 4-tick stack: +0.22 / +0.09 / −0.17 / −0.06.

### Training curves

The best snake's mean moves lived in its 8 training games (of at most 1,500), averaged over 80 generations. "Change at the end" is the mean of the last fifth of the run minus the mean of the fifth before.

| Brain | Seed | Gen 1-80 | 161-240 | 361-440 | 561-640 | 721-800 | Change at the end |
|---|---|---|---|---|---|---|---|
| A flat 19 | 0 | 418 | 858 | 1182 | 1183 | 1252 | +30 |
| A flat 19 | 1 | 426 | 469 | 879 | 1178 | 1302 | +146 |
| A flat 19 | 2 | 394 | 425 | 426 | 431 | 423 | −4 |
| B flat 27 | 0 | 384 | 477 | 1031 | 1130 | 1069 | −95 |
| B flat 27 | 1 | 410 | 946 | 1045 | 1053 | 1105 | +40 |
| B flat 27 | 2 | 400 | 566 | 1104 | 1010 | 1113 | +50 |
| C stack, no-leak sensors | 0 | 381 | 470 | 478 | 479 | 470 | −3 |
| C stack, no-leak sensors | 1 | 389 | 482 | 479 | 495 | 541 | +32 |
| C stack, no-leak sensors | 2 | 391 | 470 | 482 | 469 | 472 | −2 |
| D stack, capacitor sensors | 0 | 391 | 426 | 434 | 440 | 437 | −6 |
| D stack, capacitor sensors | 1 | 365 | 471 | 470 | 479 | 474 | −8 |
| D stack, capacitor sensors | 2 | 374 | 422 | 427 | 437 | 445 | +8 |
| E stack, learned-decay arms | 0 | 384 | 432 | 440 | 446 | 442 | −3 |
| E stack, learned-decay arms | 1 | 393 | 431 | 438 | 441 | 442 | −2 |
| E stack, learned-decay arms | 2 | 396 | 431 | 431 | 434 | 437 | +1 |
| F side-check: C at 8 ticks | 0 | 601 | 1196 | 1222 | 1244 | 1212 | −30 |
| F side-check: C at 8 ticks | 1 | 410 | 868 | 1054 | 1124 | 1119 | +39 |
| F side-check: C at 8 ticks | 2 | 386 | 460 | 481 | 494 | 486 | +4 |
| G side-check: C, no-leak pattern | 0 | 380 | 467 | 460 | 470 | 465 | −3 |
| G side-check: C, no-leak pattern | 1 | 359 | 456 | 481 | 494 | 477 | −15 |
| G side-check: C, no-leak pattern | 2 | 367 | 450 | 465 | 477 | 461 | −12 |

### The scorecard

From Games: Worm episode 6 (`scorecard`, copied). It needs lives long enough to measure, so it has numbers only for brains that eat. "Learns food": the share of moves that step closer to the food in moves 45 to 195 after the first food, minus the same share in lives of the same brain that had not met food yet, in percentage points. "One-trial": more poisons eaten after the first poison before the next 5 good meals.

| Brain | Seed | Learns food: after / not yet met / difference (lives) | Learns poison: difference (lives) | Meals per 100 moves, moves 0-400 → 800-1,200 (lives) | One-trial, memory on (lives) | Memory off (lives) |
|---|---|---|---|---|---|---|
| A flat 19 | 0 | 70.0% / 49.6% / 20.4 (124) | −0.9 (95) | 1.01 → 1.12 (106) | 0.11 (79) | 1.38 (13) |
| A flat 19 | 1 | 71.4% / 49.8% / 21.6 (136) | −1.7 (119) | 1.01 → 1.20 (121) | 0.12 (99) | 1.36 (14) |
| B flat 27 | 0 | 74.4% / 47.7% / 26.7 (105) | −0.2 (74) | 1.31 → 1.37 (91) | 0.05 (66) | 0.50 (6) |
| B flat 27 | 1 | 73.8% / 49.7% / 24.0 (102) | 0.8 (76) | 1.15 → 1.24 (95) | 0.09 (68) | 0.45 (11) |
| B flat 27 | 2 | 71.2% / 48.6% / 22.6 (123) | −0.5 (100) | 1.28 → 1.31 (101) | 0.01 (86) | 0.62 (8) |
| F side-check: C at 8 ticks | 0 | 72.0% / 51.2% / 20.9 (119) | −0.5 (91) | 1.16 → 1.34 (97) | 0.05 (79) | 1.29 (7) |
| F side-check: C at 8 ticks | 1 | 65.8% / 49.9% / 15.8 (99) | 1.7 (47) | 0.84 → 1.05 (65) | 0.15 (40) | 0.50 (4) |
| C stack, no-leak sensors | 0 / 1 / 2 | differences 5.0 (21) / 0.9 (45) / 1.3 (23) | 2.4 (5) / −2.9 (5) / 2.2 (6) | no life of 1,200 moves in seeds 0 and 2; 4 lives in seed 1 | no life to measure | no life to measure |

With the snake's memory switched off, the brains that eat fall back to about the never-eats line: A 389 / 397 / 389 moves, B 215 / 482 / 232, F 264 / 345 / 407. The 4-tick stacks do not change (C 408 / 442 / 410): they are not using the memory.

Time constants evolution chose, in ticks (0.05 = no leak): the capacitor sensors of D ended as 0.05 0.05 0.05 1 4 4 256 256, then 0.05 0.05 1 1 4 16 16 64, then 0.05 0.05 0.05 4 4 4 16 256 (seeds 0, 1, 2); the two fading arms of E as 4 and 1, 4 and 4, 256 and 1. None of these brains learned to eat, so these choices were not under selection for foraging and say little.

### What the numbers say

- **The stack as specified lost.** At 4 ticks a move, none of the nine stack brains (C, D, E × 3 seeds) learned to eat: 363 to 446 moves lived and 0.0 to 0.4 food per game. The flat brain of the same size ate in all three seeds (1,550 to 1,846 moves, 15.6 to 20.2 food), and the flat 19-neuron brain in two of three.
- **It is "worse", not "still improving when stopped".** The stack curves were flat from about generation 160: the change over the last fifth of the run was between −8 and +8 moves for eight of the nine, and +32 for C seed 1 (its best snake averaged 541 in the last 80 generations). More generations of the same search are not what is missing, with that one seed as a possible exception.
- **The sensor section's kind of neuron could not be ranked.** No-leak (417 moves), capacitor (391) and learned-decay arms (372) all sit at the never-eats line. The differences are differences in how long a snake that does not eat avoids bumps, not in foraging. Episode 2's sensor comparison is not answered here.
- **The clock is what held this stack back (side-check F).** With single-cycle neurons a sense moves one section per tick. In a flat brain the motor answers this move's senses on ticks 3 and 4, 2 of its 4 votes. In the stack the shortest path is four sections, so only tick 4 answers this move's senses, 1 vote of 4, and the path through the memory section arrives a move late. The same stack C at 8 ticks a move learned to eat in two of three seeds: 1,470 and 1,342 moves, 15.3 and 9.7 food, and its scorecard looks like the flat brains' (learns food +20.9 and +15.8; one-trial 0.05 and 0.15 against 1.29 and 0.50 with the memory off).
- **The level neurons were not the problem (side-check G).** Replacing the pattern section's level neurons with no-leak −1 / 0 / +1 neurons, still at 4 ticks, changed nothing: 393 / 407 / 401 moves.
- **Even at 8 ticks the stack did not beat the flat brain.** F's two eating seeds (1,470 and 1,342 moves) are below all three seeds of flat 27 (1,550 to 1,846) and both eating seeds of flat 19 (1,901 and 2,156). This is not an equal comparison: the flat brains were run at 4 ticks only.
- **One seed in three can fail for any brain.** Flat 19 seed 2 and F seed 2 never left the never-eats line (387 and 399 moves; curves flat). Episode 4's own 19-neuron seed 0 took off late. Three seeds do not separate "two of three" from "three of three".
- **The flat brain of 27 did not clearly beat the flat brain of 19.** Its mean is higher (1,682 against 1,481 moves) only because all three of its seeds ate; flat 19's two eating seeds lived longer (1,901 and 2,156) than any flat 27 seed.

### Under-searched, not disproved

- **Ticks per move for the stack.** Only 4 and 8 were run, and 8 only for the no-leak-sensor stack. A stack needs at least as many ticks as it has sections plus a margin; what margin is best was not measured.
- **Flat brains at 8 ticks.** Not run, so "stack at 8 ticks against flat at 8 ticks" is open.
- **The sensor kinds at a clock where the stack works.** D and E were only run at 4 ticks, where nothing learned. The sensor comparison has to be repeated at 8 ticks or more before it means anything. The `Hybrid` neuron (a capacitor whose leak follows its input, `labs/neuron/liquid_neuron.py`) was not run at all.
- **Section sizes.** Only 8 / 8 / 4 / 6 / 1 was tried. Nothing was tuned.
- **Shortcuts.** A stack whose decision section may also read the sensor section, or whose motor reads more than one section, would shorten the path without changing the clock. Not tried.
- **Whether the memory and pattern sections earn their place.** G shows the level neurons were not the obstacle; nothing here shows either section helping.
- **The search.** One evolution setting, 800 generations, three seeds per brain, a world where a short reaction matters more than anything held over time.
- **Limits of the measurement.** The 20 senses and the one-shot memory are episode 4's; the snake's memory is a body part with a hand-made rule, not neurons. The "learns" scores for the 4-tick stacks rest on 1 to 45 lives each and are noise.
