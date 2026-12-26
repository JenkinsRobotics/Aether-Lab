# Games: Worm, episode 6: Does a bigger brain learn within one life?

**Difficulty:** 4 of 5

## The question

Does a bigger brain, or one wired differently, give an animal that learns, remembers and improves within one life?

## The idea

Episode 4's snake has a memory it writes after one experience. Here the brain around that memory gets a **shape**: how many inter and command neurons it has, and which neuron may read which. Then a **scorecard** asks four separate questions of every brain, each inside one life, each with a comparison beside it and the number of lives it rests on. Living longer is not on the scorecard: a snake can live long on reflexes alone.

## Lesson plan

| Step | What happens |
|---|---|
| Concept | A claim about learning is a comparison inside one life: after against before, late against early, memory on against memory off. |
| See | The scorecard of the 19-neuron brain, one row at a time, with the memory-off control beside each row. |
| Touch | Choose a size and a structure, evolve it, and read its scorecard next to the 19-neuron brain's. |
| Prove | Find which rows change with size or structure, which do not, and which rest on too few lives to say. |

## Run it

```bash
python3 labs/games-worm/ep06_brain_sizes/sizes.py score
```

Code in this folder: `sizes.py` (episode 4's memory world with the brain's shape as a setting, and the scorecard). The brains were evolved by the Rust engine, one run per line of `models/engine_runs.jsonl`:

```bash
cd engine && cargo run --release --example sizes -- 24 12 modular 0 3 1 0 0 <seed> 1000 <game moves>
python3 labs/games-worm/ep06_brain_sizes/sizes.py score labs/games-worm/ep06_brain_sizes/models/engine_runs.jsonl
```

`score` with no file reads what was measured before from `models/scored.json`; `--fresh` plays every game again. The printed tables are in `log.txt`, the numbers in `results.json`.

## Saved networks

In `models/`: `champions.pt` (39 evolved brains: 7 shapes, 3 evolution seeds, 2 passes), `histories.json` (every run's training curve), `engine_runs.jsonl` (the engine's output), `scored.json`.

## Measured results

Every number below was printed by the script in this folder (`log.txt`). All of it is the real `Universal` neuron on 200 games the evolution never saw, at most 6,000 moves each. The batched copy of the equation gave the same life in 200 of 200 games for all 39 brains.

**The world** is episode 4's, unchanged: only hunger kills; food, a bonus, poison and a predator are dealt colours and tones at random every game; a 4-slot memory in the snake's body is overwritten by any move that gives or takes 10 health or more. Memory on, no-leak neurons, fixed synapses, 4 neuron ticks per move.

**The shapes.** Neurons are numbered inter, middle (deep only), command, then 1 motor neuron.

| Structure | Who may read whom |
|---|---|
| worm | inter read the senses; command read inter and each other; the motor reads command (episode 4's brain) |
| deep | one more layer: middle neurons read inter; command read middle and each other |
| dense | every neuron may read every sense and every neuron |
| modular | the command layer is cut into 3 loops; a command neuron reads inter and its own loop only |

**What was run.** 7 shapes × 3 evolution seeds, evolved in the Rust engine (128 snakes, 16 kept, 8 games of at most 1,500 moves): 21 runs, 10.4 billion game moves, 10,236 seconds of engine time on a machine that was doing other work. Two passes:

- **Same generations:** every brain's champion after 1,000 generations.
- **Same game moves:** every brain's champion at the generation by which its run had simulated as many game moves as the 19-neuron brain's run of the same seed (395, 517 and 571 million). A brain that dies early plays fewer moves per generation, so it gets more generations: between 897 and 2,000.

The engine plays every one of these shapes turn for turn as the real neuron does: `engine/tests/real_sizes.json` holds 29 recorded lives of 18 brains (all four structures; 19, 37, 49, 73, 91 and 145 neurons; memory on and off; fixed and plastic synapses; leaky and no-leak neurons; and one champion of each shape of this sweep), replayed by `cargo test` and by the WebAssembly build.

### Moves lived

Mean of 200 games, one number per evolution seed. A snake that never eats lives 400 moves at most. The hand-written rule, which is told what each thing is, lives 2,116.

| Brain (inter / command) | Neurons | Wires evolution may set | Same generations (1,000) | Same game moves | Generations that took | Memory switched off (same-generations brains) |
|---|---|---|---|---|---|---|
| worm 12 / 6 (episode 4's) | 19 | 354 | 1,382 / 2,178 / 1,979 | the same runs | 1,000 | 501 / 273 / 238 |
| worm 24 / 12 | 37 | 924 | 394 / 1,465 / 1,421 | 367 / 1,664 / 1,267 | 1,262 / 1,071 / 1,210 | 395 / 478 / 513 |
| worm 48 / 24 | 73 | 2,712 | 741 / 1,669 / 367 | 1,165 / 1,590 / 1,324 | 1,059 / 1,289 / 1,637 | 322 / 393 / 368 |
| worm 96 / 48 | 145 | 8,880 | 381 / 383 / 393 | 367 / 363 / 390 | 1,269 / 1,675 / 1,823 | 380 / 381 / 390 |
| deep 24 / 12, 12 middle | 49 | 1,068 | 388 / 355 / 376 | 413 / 384 / 397 | 1,378 / 1,765 / 2,000 | 392 / 357 / 383 |
| dense 24 / 12 | 37 | 2,109 | 499 / 1,412 / 693 | 809 / 2,361 / 1,384 | 1,185 / 1,426 / 1,452 | 268 / 474 / 387 |
| modular 24 / 12, 3 loops | 37 | 828 | 1,262 / 1,660 / 1,698 | 1,117 / 1,958 / 1,301 | 897 / 1,020 / 1,206 | 426 / 232 / 170 |

The 19-neuron numbers are episode 4's exactly (1,382 / 2,178 / 1,979 moves; 9.6 / 25.0 / 16.6 food): the engine run is the same run.

- **No bigger or differently wired brain lived longer than the 19-neuron brain on average.** Mean of three seeds, same generations: 1,846 (19 neurons), 1,540 (modular), 1,093 (worm 24 / 12), 926 (worm 48 / 24), 868 (dense), 386 (worm 96 / 48), 373 (deep). Same game moves: 1,518 (dense), 1,459 (modular), 1,360 (worm 48 / 24), 1,100 (worm 24 / 12), 398 (deep), 373 (worm 96 / 48).
- **The best single brain is a dense one:** 2,361 moves and 24.1 food per game (dense, seed 1, same game moves), against 2,178 and 25.0 for the best 19-neuron brain. One seed.
- **A run either finds eating or it does not.** The training curve sits between about 350 and 470 moves (snakes that never eat) until, at some generation, it jumps to about 1,000. All three 19-neuron runs jumped. Two of three worm 24 / 12 and worm 48 / 24 runs had jumped by generation 1,000; the third worm 48 / 24 run jumped later (367 moves at 1,000 generations, 1,324 at 1,637). No worm 96 / 48 run and no deep run jumped at all.

### The scorecard

Same-generations brains, one number per evolution seed, lives in brackets. "Off" is the same brain in the same games with its memory switched off. Worm 96 / 48 and deep are not in these tables: their snakes almost never eat (0.0 to 0.1 food per game), so there are no lives to measure (0 lives in rows 2 to 4).

**1. Learns.** Share of moves that step closer to the thing in moves 45 to 195 after the snake first met it, minus the same share, over the same moves, of lives of the same brain that had not met it yet (and would not for 200 more moves). In percentage points.

| Brain | Poison, memory on (a learner is below 0) | Poison, off | Food, memory on (a learner is above 0) | Food, off |
|---|---|---|---|---|
| worm 12 / 6 | +2.4 (53) / −0.6 (119) / −0.1 (112) | +3.3 (20) / +7.5 (27) / +1.9 (18) | +20.6 (93) / +27.2 (135) / +23.5 (130) | +13.8 (60) / +9.7 (57) / +12.0 (38) |
| worm 24 / 12 | no lives / −2.7 (60) / −1.6 (70) | no lives / +7.7 (20) / +9.3 (25) | +1.3 (19) / +23.6 (94) / +25.0 (89) | +1.2 (19) / +21.8 (44) / +16.9 (50) |
| worm 48 / 24 | −4.2 (13) / 0.0 (64) / +0.8 (2) | +15.8 (1) / +8.3 (23) / +3.0 (2) | +20.2 (50) / +20.5 (100) / +0.7 (14) | +13.2 (25) / +17.2 (42) / +4.8 (13) |
| dense 24 / 12 | +0.4 (25) / +0.8 (67) / −3.1 (34) | +4.3 (14) / +10.7 (27) / +9.5 (16) | +17.3 (73) / +24.0 (98) / +22.7 (73) | +6.7 (48) / +20.1 (57) / +14.8 (47) |
| modular 24 / 12 | −0.3 (56) / −1.0 (81) / 0.0 (96) | +7.5 (27) / +8.2 (21) / +2.0 (6) | +24.8 (93) / +24.6 (111) / +24.4 (110) | +18.3 (55) / +14.8 (26) / +4.7 (4) |

**2. Remembers.** The same share in the 150 moves that start 1,000 moves after the first meeting, for lives that last that long; "early" is the same lives' share in row 1's window.

| Brain | Poison: late share | Food: late share, against the same lives early |
|---|---|---|
| worm 12 / 6 | 50.0% (33) / 50.2% (105) / 50.2% (92) | 67.4% against 69.6% (69) / 77.2% against 75.6% (115) / 71.7% against 72.9% (107) |
| worm 24 / 12 | no lives / 48.2% (33) / 49.9% (43) | no lives / 77.1% against 75.8% (76) / 74.9% against 75.5% (73) |
| worm 48 / 24 | 49.9% (7) / 50.0% (51) / no lives | 67.4% against 69.7% (36) / 70.0% against 72.7% (88) / no lives |
| dense 24 / 12 | 46.1% (6) / 52.3% (38) / 47.8% (17) | 66.3% against 68.8% (21) / 75.9% against 74.4% (62) / 73.0% against 72.0% (39) |
| modular 24 / 12 | 49.1% (33) / 48.6% (58) / 49.7% (80) | 72.8% against 77.0% (67) / 75.6% against 74.7% (87) / 74.7% against 74.1% (83) |

**3. Improves.** Lives of at least 1,200 moves: meals (food + bonus) and hurts (poison + bites) per 100 moves, moves 0 to 400 → moves 800 to 1,200 of the same life, and in how many lives the later window is better.

| Brain | Meals, early → late (lives with more late) | Hurts, early → late (lives with fewer late) | Hurts with the memory off |
|---|---|---|---|
| worm 12 / 6 | 0.80 → 0.94 (37 of 79) / 1.26 → 1.48 (65 of 122) / 1.07 → 1.13 (52 of 114) | 0.26 → 0.14 (40 of 79) / 0.57 → 0.32 (84 of 122) / 0.54 → 0.26 (84 of 114) | 0.15 → 0.06 (5 of 17) / 0.33 → 0.42 (1 of 3) / no lives |
| worm 24 / 12 | no lives / 1.25 → 1.26 (34 of 84) / 1.24 → 1.22 (28 of 75) | no lives / 0.54 → 0.31 (59 of 84) / 0.41 → 0.21 (48 of 75) | no lives / 0.59 → 0.50 (13 of 28) / 0.24 → 0.24 (7 of 21) |
| worm 48 / 24 | 0.67 → 0.85 (22 of 38) / 1.06 → 1.07 (35 of 91) / no lives | 0.35 → 0.10 (26 of 38) / 0.48 → 0.26 (58 of 91) / no lives | 0.59 → 0.47 (5 of 8) / 0.62 → 0.59 (5 of 14) / no lives |
| dense 24 / 12 | 0.83 → 0.97 (12 of 23) / 1.26 → 1.15 (22 of 80) / 0.89 → 1.08 (24 of 42) | 0.58 → 0.42 (14 of 23) / 0.37 → 0.17 (51 of 80) / 0.39 → 0.29 (22 of 42) | 0.75 → 0.75 (0 of 1) / 0.11 → 0.04 (7 of 20) / 0.34 → 0.32 (7 of 14) |
| modular 24 / 12 | 1.13 → 1.22 (33 of 74) / 1.19 → 1.40 (52 of 88) / 1.29 → 1.32 (39 of 89) | 0.46 → 0.26 (45 of 74) / 0.63 → 0.30 (67 of 88) / 0.99 → 0.62 (68 of 89) | 0.39 → 0.21 (7 of 14) / 0.75 → 0.75 (0 of 1) / no lives |

**4. One-trial.** After its first poison, how many more poisons the snake eats before its next 5 good meals (lives that get that far). Lower is better.

| Brain | Memory on | Memory off |
|---|---|---|
| worm 12 / 6 | 0.05 (37) / 0.05 (111) / 0.04 (104) | 0.00 (4) / 0.62 (8) / 2.00 (1) |
| worm 24 / 12 | no lives / 0.07 (44) / 0.06 (47) | no lives / 0.18 (11) / 0.73 (11) |
| worm 48 / 24 | 0.00 (8) / 0.02 (56) / no lives | 0.00 (1) / 0.23 (13) / no lives |
| dense 24 / 12 | 0.17 (12) / 0.13 (46) / 0.00 (25) | 0.00 (1) / 1.00 (5) / 0.33 (3) |
| modular 24 / 12 | 0.11 (38) / 0.03 (68) / 0.03 (88) | 0.25 (8) / 1.50 (8) / no lives |

### Reading it

- **Learns, poison: flat, and not what the name promises.** No brain steps closer to the poison less often after meeting it than its not-yet-met self: with 13 lives or more behind the number, every difference is between −4.2 and +2.4 points, and the late share is 46% to 52% in every brain. What the memory does shows only against the control: with the memory off, a snake that has eaten poison steps toward it +1.9 to +10.7 points more often than its not-yet-met self (rows of 14 lives or more); with the memory on that pull is gone (on minus off: −1.0 to −12.6 points in those rows). No size or structure changes this.
- **Learns, food: present in every brain that eats, not stronger in a bigger one.** +17 to +27 points with the memory on. But the control scores +5 to +22 with no memory at all, so most of this row is not memory. The part the memory adds (on minus off) is +6.8 / +17.5 / +11.5 points in the 19-neuron brain, +1.8 / +8.1 in worm 24 / 12, +7.0 / +3.3 in worm 48 / 24, +10.6 / +3.9 / +7.9 in dense and +6.5 / +9.8 / +19.7 in modular (the last against a control of 4 lives). The comparison is also tilted: lives that have not found food and will not for 200 more moves are, by that choice, lives that are not closing in on it.
- **Remembers: flat.** For food, the late share equals the early share within 4.3 points in every brain that eats (66% to 77% late). For poison there is no change to persist (46% to 52%).
- **Improves: hurts fall, meals barely move, in every brain that eats.** Hurts per 100 moves fall by 25% to 72% from the first 400 moves to moves 800 to 1,200, in 51% to 76% of lives. Meals rise in 28% to 59% of lives. The control is mixed, so this row cannot be credited to the memory: of the seven memory-off rows with 14 lives or more, four barely move (0.59 → 0.50, 0.24 → 0.24, 0.62 → 0.59, 0.34 → 0.32) and three fall as far as the memory-on rows (0.15 → 0.06, 0.11 → 0.04, 0.39 → 0.21). No size or structure does better than 19 neurons here. This row is also not independent of row 4 (the first 400 moves contain the first poison), and it counts only lives that lasted 1,200 moves.
- **One-trial: present in every brain that eats, already at the floor at 19 neurons.** 0.00 to 0.17 more poisons with the memory on; between 83% and 100% of lives eat none. With the memory off, 0.00 to 2.00, on 1 to 13 lives a row. Dense is the weakest here (0.17 and 0.13 in two seeds). This row comes from the memory in the body, which is a hand-made rule; the brain's size does not move it.
- **So: none of the four strengthened with size or structure.** Everything the scorecard shows of learning within a life is there at 19 neurons, in every other brain that learned to eat, and absent from the two that did not.

### Worse, or under-searched?

Change in the training curve is the mean of the last 100 generations minus the mean of the 100 before (best snake's moves lived in training).

| Brain | Training curve at generation 1,000, per seed | Change over the last 100 | With the same game moves |
|---|---|---|---|
| worm 12 / 6 | 1,122 / 1,296 / 1,302 | −20 / +42 / −73 | the same runs |
| worm 24 / 12 | 457 / 1,049 / 977 | −9 / −29 / −29 | 448 / 1,027 / 973 |
| worm 48 / 24 | 916 / 901 / 451 | +36 / −32 / +6 | 865 / 962 / 997 |
| worm 96 / 48 | 431 / 412 / 415 | +3 / −15 / −6 | 419 / 422 / 435 |
| deep 24 / 12 | 450 / 433 / 449 | +4 / +19 / +18 | 461 / 437 / 470 |
| dense 24 / 12 | 741 / 1,089 / 815 | +45 / 0 / +28 | 894 / 1,177 / 1,116 |
| modular 24 / 12 | 993 / 1,152 / 1,165 | +49 / +1 / +3 | 952 / 1,145 / 1,131 |

- **Dense was under-searched at 1,000 generations.** Two of its three curves were still climbing, and with the same game moves as the 19-neuron brain (185 to 452 more generations) its champions went from 499 / 1,412 / 693 to 809 / 2,361 / 1,384 moves lived. "Dense is worse" at 1,000 generations was a statement about the search.
- **Worm 48 / 24 was under-searched in one seed.** Seed 2 had not found eating at generation 1,000 and had by 1,637.
- **Worm 96 / 48 and deep are not disproved; they never started.** Their curves are flat at the never-eats level in all six runs, to 1,269 to 2,000 generations. A flat curve is not a climbing one, so the slope does not say "nearly there"; but every run that did find eating also sat flat first. Their rows of the scorecard are empty, which is no evidence about the four abilities either way. Worm 96 / 48 has 25 times the 19-neuron brain's wires to set and got at most 1.8 times its generations.
- **Deep may be handicapped by the clock, not by its wiring.** A sense reaches the motor in 3 ticks in the worm structure and in 4 in the deep one, and a move is 4 ticks. This was not tested.
- **Modular and worm 24 / 12 (two seeds) are not under-searched** by these curves: flat or falling at the end, and the second pass did not raise them.

### Limits

- Three evolution seeds per brain. The spread between seeds of one brain (394 to 1,465 moves) is larger than the gaps between brains.
- One world, one kind of memory (a hand-made rule in the body), memory always on in evolution, synapses fixed. A brain that had to build its own memory from loops or leaky neurons was not run; that is where size would be expected to matter.
- Selection was for moves lived only. None of the four measures was selected for.
- Population, mutation rates and ticks per move were the 19-neuron brain's, unchanged, for every size.
- The memory-off control is the same brain with its memory senses silent, not a brain evolved without memory. Few of its lives last long enough for rows 3 and 4 (0 to 28 lives).
- Deep was run with 12 middle neurons and modular with 3 loops only. The equal-moves pass matches game moves, not processor time: a move of the 145-neuron brain cost about 4.2 times a move of the 19-neuron brain in the engine (on a machine that was doing other work).
- There is no spiking version; this demo was built for the universal perceptron only.
