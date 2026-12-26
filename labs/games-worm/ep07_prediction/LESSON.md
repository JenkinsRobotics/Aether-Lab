# Games: Worm, episode 7: A worm that predicts, is surprised, and learns from the surprise

**Difficulty:** 5 of 5

## The question

If an animal predicts how things will go and learns from its surprise while it is alive, does it live longer than one in which nothing changes?

## The idea

Until now nothing inside these animals changed during a life except a few synapses pushed by raw gain and loss, and a hand-made memory. Neither predicted anything. Here the animal gets a learning mechanism with three parts. A **prediction**: one extra unit, the critic, guesses how things will go from here. A **surprise**: what happened, compared with what was predicted, positive when it went better and negative when it went worse. And **learning**: the surprise moves the critic's weights, and it moves the brain's own synapses. Evolution sets how fast all of this happens. It never sets what a colour or a tone means.

Then the episode asks the question that decides whether a mechanism is doing anything: take the same brain, play the same games, switch the learning off, and see what is lost.

## Lesson plan

| Step | What happens |
|---|---|
| Concept | A prediction, a surprise (what happened minus what was predicted), and weights that move by the surprise. |
| See | One life with a prediction gauge and a surprise meter beside the game: the gauge is at zero before the first meal and above zero before a later one; the meter flashes less at a later meal. |
| Touch | Play the same game with learning on, with learning switched off from move 0, and with learning frozen at move 500. |
| Prove | Read whether the prediction becomes right, whether surprise shrinks, and whether the same brain lives longer with learning than without. |

## Run it

```bash
python3 labs/games-worm/ep07_prediction/prediction.py score          # the 1,500-generation brains: every table (log.txt)
python3 labs/games-worm/ep07_prediction/prediction.py score _4000    # the same runs continued to 4,000 generations (log_4000.txt)
python3 labs/games-worm/ep07_prediction/prediction.py markdown       # the tables below, from results.json
```

Code in this folder: `prediction.py` (the world, the mechanism, the real-neuron scoring and every measure) and `score_engine.py`. The brains were evolved by the Rust engine, one run per line of `models/engine_runs_1500.jsonl` and `models/engine_runs_4000.jsonl`:

```bash
cd engine && cargo run --release --example search -- prediction <arm 0|1|2|3> <seed> 1500
python3 labs/games-worm/ep07_prediction/score_engine.py labs/games-worm/ep07_prediction/models/engine_runs_1500.jsonl
```

The printed tables are in `log.txt` and `log_4000.txt`, the numbers in `results.json` and `results_4000.json`.

## Saved networks

In `models/`: `champions.pt` (12 brains: 4 arms, 3 evolution seeds, 1,500 generations, with every run's training curve), `champions_4000.pt` (the same 12 runs at 4,000 generations), and the engine's own output for both.

## The mechanism, in plain words

The world is episode 3's predator world, unchanged: only hunger kills; food, a timed bonus, poison and a slow predator are dealt four colours and four tones at random every game. The brain is the same 19 neurons (12 inter, 6 command with a loop, 1 motor), every weight −1, 0 or +1, no-leak neurons, 4 ticks a move. There is no hand-made memory.

Every move, in this order:

1. **Prediction.** The critic has one decimal weight for each of the 17 world senses (eye 4, ears 8, whiskers 2, health, "that gave", "that took"). All 17 start at 0. Its prediction is the sum of weight × sense: `p = w[0]·x[0] + … + w[16]·x[16]`. It stands for the gains minus the losses the animal expects from here on, later ones counting less.
2. **Surprise.** `delta = r + gamma·p(now) − p(the move before)`, where `r` is what the last move gave or took (health gained minus health lost, divided by 50). Above 0: better than expected. Below 0: worse. This is the positive and negative feedback signal.
3. **The brain reads its own prediction and surprise.** `p`, the positive part of `delta` and the negative part of `delta` are senses 17, 18 and 19, beside the 17 world senses. Then the brain ticks and turns the snake.
4. **Learning what to do.** Each sense-to-inter synapse that evolution marked as plastic keeps a decimal "learned amount" beside its inherited weight, and a trace of how busy it has just been. `learned = learned + rate·delta·trace` (kept between −2 and +2). The weight the neuron uses is `round(inherited + learned)`, kept to −1, 0 or +1. Surprise is the teacher, not the raw gain or loss.
5. **Learning the prediction.** `w = w + critic_rate·delta·ctrace` (kept between −4 and +4), where `ctrace` is a fading average of the senses the critic has just seen.
6. **The traces take in this move:** `trace = fade·trace + (the inter neuron's output)·(the sense)` and `ctrace = fade·ctrace + (1 − fade)·(the senses)`. Because the traces fade slowly, credit reaches back along the approach to a thing and not only to the last step.

Evolution sets the inherited weights, thresholds and biases, which synapses are plastic, `rate` (0.25, 0.5, 1 or 2), `critic_rate` (0.05, 0.1, 0.2 or 0.4), `gamma` (0.5, 0.8, 0.9 or 0.95) and `fade` (0, 0.5, 0.8 or 0.9). What is selected is moves lived (ties: mean health), nothing else.

**Four arms**, 3 evolution seeds each, the same budget (128 snakes, 16 kept, 8 games of at most 1,500 moves a generation):

| Arm | What learns |
|---|---|
| fixed | nothing; senses 17 to 19 read 0 (the control) |
| critic | steps 1, 2 and 5: the prediction is learned and sensed, but no synapse of the brain changes |
| critic + actor | all six steps (the full mechanism) |
| raw reward | episode 3's plasticity: step 4 with `r` in place of `delta`; no critic, senses 17 to 19 read 0 |

**The ablation.** Each learning brain replays the same 200 games with learning switched **off from move 0** (the critic's weights stay 0, so `p` = 0 and `delta` = `r`; synapses stay as inherited), and with learning **frozen at move 500** (what was learned by then stays and is still used).

## What to watch for

- **The prediction gauge** (`life.prediction`, a needle from −1 to +1). It sits at zero at birth. Watch it as the snake comes up to a thing it has eaten before: it rises before food and the bonus. Before poison it dips a little; before the predator it does almost nothing.
- **The surprise meter** (`life.surprise`). It flashes positive at a meal and negative at a hurt. Watch the size of the flash at the first meal against a later one, next to `life.reward`, which is what the meal really gave: the flash becomes smaller than the meal.
- **The critic's 17 weights** (`life.critic_weights()`), all zero at birth; the ear weights of the food's tone grow first.
- **The ablation switch** (`life.stop_learning_at(0)`): the gauge stays at zero and the meter only repeats what happened. Watch whether the snake does any worse. In the measurements below it does not.

## Measured results

Every number below was printed by `prediction.py`. Scores are from the real `Universal` neuron on 200 games the evolution never saw, at most 6,000 moves a game. The batched copy of the equation gave the same life in 200 of 200 games for every brain, with learning on, off and frozen. The engine that evolved the brains replays 36 lives recorded from the real neuron turn for turn, with the critic's weights, `p` and `delta` compared at every checkpoint.

### First pass: 1,500 generations

Training: the best snake's mean moves lived in its 8 training games (of at most 1,500), mean over 100 generations.

| Arm | Seed | Generations 1-100 | Generations 301-400 | Generations 601-700 | Generations 901-1000 | Generations 1201-1300 | Generations 1401-1500 | Last 100 minus the 100 before | Generations |
|---|---|---|---|---|---|---|---|---|---|
| fixed | 0 | 414 | 482 | 480 | 759 | 863 | 898 | +14 | 1500 |
| fixed | 1 | 424 | 729 | 851 | 773 | 803 | 815 | +12 | 1500 |
| fixed | 2 | 441 | 727 | 824 | 783 | 828 | 812 | -12 | 1500 |
| critic | 0 | 407 | 487 | 497 | 825 | 905 | 870 | -6 | 1500 |
| critic | 1 | 411 | 432 | 438 | 461 | 480 | 484 | -3 | 1500 |
| critic | 2 | 429 | 483 | 497 | 510 | 500 | 508 | +3 | 1500 |
| critic + actor | 0 | 438 | 484 | 505 | 554 | 696 | 727 | +8 | 1500 |
| critic + actor | 1 | 430 | 478 | 485 | 480 | 488 | 499 | -1 | 1500 |
| critic + actor | 2 | 405 | 650 | 764 | 760 | 791 | 808 | +40 | 1500 |
| raw reward | 0 | 409 | 491 | 495 | 506 | 520 | 542 | +14 | 1500 |
| raw reward | 1 | 441 | 483 | 501 | 721 | 759 | 769 | -5 | 1500 |
| raw reward | 2 | 416 | 768 | 792 | 804 | 836 | 864 | +49 | 1500 |

Per game, mean of 200 unseen games:

| Arm | Seed | Moves lived | Food | Bonus | Poison | Bites | Bumps | Synapses changed per life | Batched copy agrees |
|---|---|---|---|---|---|---|---|---|---|
| hand rule (is told what each thing is) |  | 2116 | 29.7 | 12.7 | 0.49 | 5.0 | 33.7 |  |  |
| fixed | 0 | 751 | 1.1 | 0.9 | 0.74 | 0.4 | 0.8 | none can | 200 of 200 |
| fixed | 1 | 1196 | 8.0 | 0.9 | 0.79 | 1.7 | 10.6 | none can | 200 of 200 |
| fixed | 2 | 1127 | 5.4 | 0.4 | 0.52 | 1.1 | 3.2 | none can | 200 of 200 |
| critic | 0 | 800 | 2.1 | 0.6 | 0.89 | 0.7 | 0.6 | none can | 200 of 200 |
| critic | 1 | 394 | 0.1 | 0.1 | 0.10 | 0.3 | 0.2 | none can | 200 of 200 |
| critic | 2 | 394 | 0.1 | 0.0 | 0.10 | 0.1 | 0.6 | none can | 200 of 200 |
| critic + actor | 0 | 552 | 0.6 | 0.3 | 0.55 | 0.1 | 0.9 | 0.1 of 117 | 200 of 200 |
| critic + actor | 1 | 391 | 0.1 | 0.1 | 0.14 | 0.2 | 0.3 | 0.4 of 124 | 200 of 200 |
| critic + actor | 2 | 1125 | 7.6 | 0.7 | 0.69 | 2.1 | 13.6 | 0.2 of 104 | 200 of 200 |
| raw reward | 0 | 431 | 0.2 | 0.1 | 0.18 | 0.3 | 0.4 | 0.0 of 117 | 200 of 200 |
| raw reward | 1 | 604 | 1.3 | 0.5 | 1.04 | 0.4 | 0.3 | 0.6 of 127 | 200 of 200 |
| raw reward | 2 | 1142 | 5.8 | 0.8 | 0.71 | 2.5 | 8.5 | 3.3 of 117 | 200 of 200 |

What evolution chose for the learning brains:

| Arm | Seed | Synapse rate | Critic rate | Gamma | Trace fade |
|---|---|---|---|---|---|
| critic | 0 |  | 0.05 | 0.9 | 0.8 |
| critic | 1 |  | 0.1 | 0.95 | 0 |
| critic | 2 |  | 0.05 | 0.95 | 0.9 |
| critic + actor | 0 | 0.25 | 0.1 | 0.9 | 0 |
| critic + actor | 1 | 1 | 0.1 | 0.5 | 0 |
| critic + actor | 2 | 0.25 | 0.2 | 0.8 | 0 |
| raw reward | 0 | 0.25 |  |  | 0 |
| raw reward | 1 | 0.25 |  |  | 0 |
| raw reward | 2 | 0.25 |  |  | 0 |

The ablation, the same 200 games:

| Arm | Seed | Moves lived: learning on | off from move 0 | frozen at move 500 | On minus off (± 1 standard error) | Games longer / same / shorter with learning | On minus frozen | Food: on | off | frozen | Food, on minus off | Batched copy agrees: off, frozen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| critic | 0 | 800 | 754 | 809 | +45 ± 35 | 42 / 98 / 60 | -9 ± 26 | 2.1 | 1.9 | 2.1 | +0.27 ± 0.18 | 200, 200 of 200 |
| critic | 1 | 394 | 397 | 394 | -3 ± 4 | 8 / 182 / 10 | +0 ± 0 | 0.1 | 0.1 | 0.1 | -0.01 ± 0.01 | 200, 200 of 200 |
| critic | 2 | 394 | 393 | 394 | +1 ± 2 | 4 / 194 / 2 | +0 ± 0 | 0.1 | 0.1 | 0.1 | +0.00 ± 0.00 | 200, 200 of 200 |
| critic + actor | 0 | 552 | 567 | 532 | -16 ± 16 | 40 / 132 / 28 | +19 ± 8 | 0.6 | 0.6 | 0.6 | +0.01 ± 0.05 | 200, 200 of 200 |
| critic + actor | 1 | 391 | 391 | 391 | -1 ± 3 | 5 / 183 / 12 | -0 ± 0 | 0.1 | 0.1 | 0.1 | +0.01 ± 0.02 | 200, 200 of 200 |
| critic + actor | 2 | 1125 | 1051 | 1075 | +74 ± 75 | 83 / 41 / 76 | +50 ± 88 | 7.6 | 7.0 | 7.1 | +0.56 ± 0.66 | 200, 200 of 200 |
| raw reward | 0 | 431 | 431 | 431 | +0 ± 0 | 0 / 200 / 0 | +0 ± 0 | 0.2 | 0.2 | 0.2 | +0.00 ± 0.00 | 200, 200 of 200 |
| raw reward | 1 | 604 | 634 | 634 | -29 ± 15 | 5 / 185 / 10 | -30 ± 15 | 1.3 | 1.4 | 1.4 | -0.09 ± 0.06 | 200, 200 of 200 |
| raw reward | 2 | 1142 | 1585 | 1580 | -442 ± 95 | 19 / 132 / 49 | -438 ± 95 | 5.8 | 9.3 | 9.2 | -3.53 ± 0.77 | 200, 200 of 200 |

The same lives counted only up to move 1,500, the length of a training game:

| Arm | Seed | First 1500 moves only: moves lived, learning on | off | On minus off (± 1 standard error) | Games longer / same / shorter | Food: on | off | On minus off |
|---|---|---|---|---|---|---|---|---|
| critic | 0 | 670 | 662 | +7 ± 12 | 36 / 116 / 48 | 1.75 | 1.65 | +0.10 ± 0.06 |
| critic | 1 | 394 | 397 | -3 ± 4 | 8 / 182 / 10 | 0.11 | 0.12 | -0.01 ± 0.01 |
| critic | 2 | 394 | 393 | +1 ± 2 | 4 / 194 / 2 | 0.07 | 0.07 | +0.00 ± 0.00 |
| critic + actor | 0 | 544 | 555 | -11 ± 13 | 36 / 138 / 26 | 0.62 | 0.62 | +0.01 ± 0.05 |
| critic + actor | 1 | 391 | 391 | -1 ± 3 | 5 / 183 / 12 | 0.12 | 0.10 | +0.01 ± 0.02 |
| critic + actor | 2 | 652 | 682 | -30 ± 20 | 57 / 82 / 61 | 3.54 | 3.74 | -0.20 ± 0.15 |
| raw reward | 0 | 431 | 431 | +0 ± 0 | 0 / 200 / 0 | 0.18 | 0.18 | +0.00 ± 0.00 |
| raw reward | 1 | 578 | 580 | -3 ± 3 | 3 / 191 / 6 | 1.26 | 1.28 | -0.02 ± 0.02 |
| raw reward | 2 | 736 | 751 | -16 ± 7 | 4 / 183 / 13 | 3.04 | 3.12 | -0.07 ± 0.07 |

What the critic believes at the end of a life (its prediction when one thing alone is one cell ahead; right sign is above 0 for food and the bonus, below 0 for poison and the predator):

| Arm | Seed | food: belief, right sign (lives that met it) | bonus: belief, right sign (lives that met it) | poison: belief, right sign (lives that met it) | predator: belief, right sign (lives that met it) |
|---|---|---|---|---|---|
| critic | 0 | +0.146, 102 of 105 | +0.121, 62 of 62 | +0.002, 95 of 134 | +0.024, 57 of 105 |
| critic | 1 | +0.108, 18 of 21 | +0.167, 10 of 10 | -0.075, 20 of 20 | -0.023, 38 of 45 |
| critic | 2 | +0.035, 10 of 13 | +0.047, 7 of 7 | -0.018, 17 of 18 | -0.007, 22 of 22 |
| critic + actor | 0 | +0.300, 57 of 60 | +0.255, 44 of 45 | -0.015, 62 of 96 | +0.002, 15 of 21 |
| critic + actor | 1 | +0.129, 20 of 22 | +0.099, 11 of 11 | -0.085, 27 of 29 | -0.016, 28 of 33 |
| critic + actor | 2 | +0.458, 65 of 66 | +0.318, 56 of 58 | -0.126, 71 of 77 | -0.015, 120 of 158 |

| Arm (mean of 3 seeds) | Moves lived | Food | Learning off: moves lived | On minus off: moves | food | Frozen at 500: moves lived | Best seed | Seeds that forage (5 food a game or more) |
|---|---|---|---|---|---|---|---|---|
| fixed | 1025 | 4.8 |  |  |  |  | seed 1: 1196 moves, 8.0 food | 2 of 3 |
| critic | 529 | 0.8 | 515 | +15 | +0.1 | 532 | seed 0: 800 moves, 2.1 food | 0 of 3 |
| critic + actor | 689 | 2.8 | 670 | +19 | +0.2 | 666 | seed 2: 1125 moves, 7.6 food | 1 of 3 |
| raw reward | 726 | 2.4 | 883 | -157 | -1.2 | 881 | seed 2: 1142 moves, 5.8 food | 1 of 3 |

Four of the twelve runs were still below 600 training moves at generation 1,500, and two were still climbing (+40 and +49 moves over the last 100 generations). So the same twelve runs were continued.

### Second pass: the same runs at 4,000 generations

| Arm | Seed | Generations 1-100 | Generations 801-900 | Generations 1601-1700 | Generations 2401-2500 | Generations 3201-3300 | Generations 3901-4000 | Last 100 minus the 100 before | Generations |
|---|---|---|---|---|---|---|---|---|---|
| fixed | 0 | 414 | 749 | 877 | 899 | 822 | 875 | +15 | 4000 |
| fixed | 1 | 424 | 793 | 848 | 839 | 818 | 832 | +39 | 4000 |
| fixed | 2 | 441 | 808 | 811 | 840 | 825 | 832 | +3 | 4000 |
| critic | 0 | 407 | 752 | 904 | 944 | 872 | 917 | -21 | 4000 |
| critic | 1 | 411 | 438 | 494 | 499 | 498 | 489 | -1 | 4000 |
| critic | 2 | 429 | 506 | 501 | 550 | 534 | 615 | +67 | 4000 |
| critic + actor | 0 | 438 | 499 | 740 | 771 | 719 | 695 | +4 | 4000 |
| critic + actor | 1 | 430 | 492 | 498 | 865 | 891 | 902 | +1 | 4000 |
| critic + actor | 2 | 405 | 829 | 816 | 841 | 873 | 841 | -5 | 4000 |
| raw reward | 0 | 409 | 501 | 524 | 539 | 528 | 545 | +6 | 4000 |
| raw reward | 1 | 441 | 518 | 715 | 792 | 786 | 804 | +27 | 4000 |
| raw reward | 2 | 416 | 865 | 862 | 879 | 876 | 851 | -2 | 4000 |

| Arm | Seed | Moves lived | Food | Bonus | Poison | Bites | Bumps | Synapses changed per life | Batched copy agrees |
|---|---|---|---|---|---|---|---|---|---|
| hand rule (is told what each thing is) |  | 2116 | 29.7 | 12.7 | 0.49 | 5.0 | 33.7 |  |  |
| fixed | 0 | 696 | 1.1 | 0.9 | 0.75 | 0.6 | 0.2 | none can | 200 of 200 |
| fixed | 1 | 1163 | 7.6 | 0.9 | 0.68 | 1.2 | 3.2 | none can | 200 of 200 |
| fixed | 2 | 1010 | 5.2 | 1.3 | 0.87 | 2.7 | 4.8 | none can | 200 of 200 |
| critic | 0 | 833 | 1.8 | 0.5 | 0.74 | 0.5 | 0.7 | none can | 200 of 200 |
| critic | 1 | 389 | 0.1 | 0.1 | 0.15 | 0.2 | 0.5 | none can | 200 of 200 |
| critic | 2 | 477 | 0.4 | 0.1 | 0.45 | 0.3 | 1.1 | none can | 200 of 200 |
| critic + actor | 0 | 508 | 0.7 | 0.3 | 0.60 | 0.3 | 0.5 | 0.0 of 105 | 200 of 200 |
| critic + actor | 1 | 1412 | 4.7 | 0.9 | 0.36 | 1.6 | 6.8 | 0.2 of 118 | 200 of 200 |
| critic + actor | 2 | 1335 | 11.2 | 1.2 | 0.72 | 2.7 | 9.5 | 0.7 of 113 | 200 of 200 |
| raw reward | 0 | 428 | 0.2 | 0.1 | 0.23 | 0.3 | 0.2 | 0.2 of 134 | 200 of 200 |
| raw reward | 1 | 579 | 1.2 | 0.5 | 1.00 | 0.2 | 0.3 | 0.9 of 112 | 200 of 200 |
| raw reward | 2 | 1515 | 12.3 | 1.4 | 0.90 | 1.7 | 10.1 | 3.2 of 123 | 200 of 200 |

| Arm | Seed | Synapse rate | Critic rate | Gamma | Trace fade |
|---|---|---|---|---|---|
| critic | 0 |  | 0.4 | 0.5 | 0.8 |
| critic | 1 |  | 0.4 | 0.9 | 0.5 |
| critic | 2 |  | 0.2 | 0.9 | 0.9 |
| critic + actor | 0 | 0.25 | 0.2 | 0.8 | 0 |
| critic + actor | 1 | 0.25 | 0.2 | 0.5 | 0 |
| critic + actor | 2 | 0.25 | 0.1 | 0.95 | 0.5 |
| raw reward | 0 | 0.25 |  |  | 0.5 |
| raw reward | 1 | 0.25 |  |  | 0 |
| raw reward | 2 | 0.25 |  |  | 0 |

**The ablation**, the same 200 games. A difference smaller than about two standard errors cannot be told from chance.

| Arm | Seed | Moves lived: learning on | off from move 0 | frozen at move 500 | On minus off (± 1 standard error) | Games longer / same / shorter with learning | On minus frozen | Food: on | off | frozen | Food, on minus off | Batched copy agrees: off, frozen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| critic | 0 | 833 | 843 | 956 | -10 ± 48 | 25 / 131 / 44 | -123 ± 55 | 1.8 | 1.9 | 2.3 | -0.12 ± 0.20 | 200, 200 of 200 |
| critic | 1 | 389 | 391 | 392 | -2 ± 5 | 8 / 173 / 19 | -3 ± 2 | 0.1 | 0.1 | 0.1 | +0.01 ± 0.01 | 200, 200 of 200 |
| critic | 2 | 477 | 471 | 469 | +6 ± 12 | 48 / 113 / 39 | +8 ± 10 | 0.4 | 0.4 | 0.4 | -0.01 ± 0.03 | 200, 200 of 200 |
| critic + actor | 0 | 508 | 521 | 515 | -12 ± 18 | 30 / 123 / 47 | -6 ± 11 | 0.7 | 0.7 | 0.7 | -0.05 ± 0.07 | 200, 200 of 200 |
| critic + actor | 1 | 1412 | 1539 | 1742 | -127 ± 88 | 65 / 66 / 69 | -330 ± 92 | 4.7 | 5.0 | 6.7 | -0.36 ± 0.41 | 200, 200 of 200 |
| critic + actor | 2 | 1335 | 1528 | 1566 | -193 ± 77 | 77 / 42 / 81 | -231 ± 88 | 11.2 | 11.9 | 13.2 | -0.61 ± 0.78 | 200, 200 of 200 |
| raw reward | 0 | 428 | 428 | 428 | +0 ± 0 | 0 / 200 / 0 | +0 ± 0 | 0.2 | 0.2 | 0.2 | +0.00 ± 0.00 | 200, 200 of 200 |
| raw reward | 1 | 579 | 620 | 620 | -41 ± 16 | 2 / 186 / 12 | -41 ± 16 | 1.2 | 1.3 | 1.3 | -0.14 ± 0.07 | 200, 200 of 200 |
| raw reward | 2 | 1515 | 1664 | 1664 | -149 ± 48 | 13 / 157 / 30 | -149 ± 48 | 12.3 | 14.8 | 14.8 | -2.53 ± 0.59 | 200, 200 of 200 |

The same lives counted only up to move 1,500:

| Arm | Seed | First 1500 moves only: moves lived, learning on | off | On minus off (± 1 standard error) | Games longer / same / shorter | Food: on | off | On minus off |
|---|---|---|---|---|---|---|---|---|
| critic | 0 | 625 | 643 | -18 ± 8 | 11 / 157 / 32 | 1.21 | 1.24 | -0.03 ± 0.04 |
| critic | 1 | 389 | 391 | -2 ± 5 | 8 / 173 / 19 | 0.09 | 0.09 | +0.01 ± 0.01 |
| critic | 2 | 477 | 471 | +6 ± 12 | 48 / 113 / 39 | 0.42 | 0.44 | -0.01 ± 0.03 |
| critic + actor | 0 | 498 | 514 | -16 ± 13 | 30 / 123 / 47 | 0.67 | 0.71 | -0.04 ± 0.06 |
| critic + actor | 1 | 777 | 777 | -0 ± 15 | 40 / 120 / 40 | 1.96 | 1.80 | +0.15 ± 0.06 |
| critic + actor | 2 | 760 | 769 | -9 ± 18 | 47 / 104 / 49 | 5.12 | 4.67 | +0.45 ± 0.14 |
| raw reward | 0 | 428 | 428 | +0 ± 0 | 0 / 200 / 0 | 0.22 | 0.22 | +0.00 ± 0.00 |
| raw reward | 1 | 573 | 575 | -2 ± 3 | 2 / 192 / 6 | 1.17 | 1.17 | +0.00 ± 0.03 |
| raw reward | 2 | 742 | 742 | +0 ± 0 | 0 / 200 / 0 | 5.10 | 5.10 | +0.00 ± 0.00 |

**The prediction before each meeting.** `p` on the move that led to the meeting, by how many times the snake had met that thing before in this life. In brackets: the number of meetings.

| Arm | Seed | Before | 1st meeting | 2nd | 3rd | 4th or later |
|---|---|---|---|---|---|---|
| critic | 0 | food | +0.004 (87) | +0.172 (55) | +0.228 (40) | +0.381 (182) |
| critic | 0 | bonus | +0.028 (43) | +0.199 (25) | +0.385 (17) | +0.345 (21) |
| critic | 0 | poison | +0.013 (112) | -0.031 (30) | +0.043 (5) | - |
| critic | 0 | bite | -0.000 (86) | +0.002 (20) | -0.063 (1) | - |
| critic | 1 | food | -0.069 (16) | +0.763 (2) | - | - |
| critic | 1 | bonus | -0.000 (13) | +0.865 (3) | - | - |
| critic | 1 | poison | +0.000 (27) | -0.558 (4) | - | - |
| critic | 1 | bite | -0.003 (30) | -0.042 (6) | -0.099 (3) | - |
| critic | 2 | food | +0.007 (66) | +0.203 (16) | +0.386 (3) | - |
| critic | 2 | bonus | +0.032 (22) | +0.301 (3) | - | - |
| critic | 2 | poison | +0.043 (84) | -0.058 (5) | -0.068 (1) | - |
| critic | 2 | bite | +0.009 (60) | +0.024 (6) | - | - |
| critic + actor | 0 | food | +0.003 (75) | +0.199 (29) | +0.465 (13) | +0.512 (18) |
| critic + actor | 0 | bonus | +0.028 (47) | +0.372 (10) | +0.769 (1) | +0.797 (2) |
| critic + actor | 0 | poison | +0.030 (104) | -0.102 (15) | -0.073 (1) | - |
| critic + actor | 0 | bite | +0.013 (47) | -0.007 (12) | -0.012 (1) | - |
| critic + actor | 1 | food | +0.011 (60) | +0.086 (56) | +0.198 (55) | +0.347 (759) |
| critic + actor | 1 | bonus | +0.000 (44) | +0.166 (32) | +0.299 (25) | +0.369 (79) |
| critic + actor | 1 | poison | +0.007 (58) | -0.040 (12) | - | - |
| critic + actor | 1 | bite | +0.002 (149) | -0.010 (95) | -0.031 (45) | -0.008 (18) |
| critic + actor | 2 | food | +0.001 (67) | +0.016 (58) | +0.056 (57) | +0.332 (2063) |
| critic + actor | 2 | bonus | +0.025 (58) | +0.077 (38) | +0.165 (30) | +0.376 (121) |
| critic + actor | 2 | poison | +0.056 (77) | -0.036 (53) | -0.073 (10) | -0.099 (2) |
| critic + actor | 2 | bite | +0.036 (156) | +0.025 (128) | +0.016 (102) | +0.038 (155) |

**The surprise at each meeting.** `r` is what the meeting gave or took, `delta` the surprise it caused, and "not predicted" is `delta` as a share of `r`. With no prediction it is 100%.

| Arm | Seed | At | 1st meeting: r / delta / not predicted | 2nd | 3rd | 4th or later |
|---|---|---|---|---|---|---|
| critic | 0 | food | +1.06 / +1.04 / 98% | +1.06 / +0.79 / 75% | +1.00 / +0.66 / 66% | +1.03 / +0.54 / 53% |
| critic | 0 | bonus | +1.41 / +1.36 / 96% | +1.50 / +1.12 / 75% | +1.24 / +0.70 / 56% | +1.45 / +1.00 / 69% |
| critic | 0 | poison | -0.45 / -0.45 / 102% | -0.36 / -0.32 / 87% | -0.41 / -0.41 / 100% | - |
| critic | 0 | bite | -0.26 / -0.25 / 96% | -0.16 / -0.14 / 91% | -0.40 / -0.37 / 93% | - |
| critic | 1 | food | +0.60 / +0.62 / 103% | +0.98 / +0.18 / 18% | - | - |
| critic | 1 | bonus | +0.83 / +0.83 / 100% | +1.15 / +0.33 / 29% | - | - |
| critic | 1 | poison | -0.57 / -0.57 / 101% | -0.33 / +0.12 / -37% | - | - |
| critic | 1 | bite | -0.40 / -0.40 / 99% | -0.40 / -0.40 / 99% | -0.23 / -0.22 / 97% | - |
| critic | 2 | food | +1.13 / +1.12 / 99% | +1.28 / +1.05 / 82% | +1.58 / +1.12 / 71% | - |
| critic | 2 | bonus | +1.49 / +1.45 / 97% | +1.73 / +1.35 / 78% | - | - |
| critic | 2 | poison | -0.41 / -0.44 / 110% | -0.29 / -0.24 / 83% | -0.53 / -0.43 / 81% | - |
| critic | 2 | bite | -0.22 / -0.23 / 100% | -0.19 / -0.18 / 94% | - | - |
| critic + actor | 0 | food | +0.85 / +0.84 / 99% | +0.96 / +0.75 / 79% | +1.00 / +0.53 / 53% | +0.99 / +0.45 / 46% |
| critic + actor | 0 | bonus | +1.15 / +1.12 / 97% | +1.16 / +0.77 / 67% | +2.12 / +1.35 / 64% | +1.59 / +0.66 / 42% |
| critic + actor | 0 | poison | -0.50 / -0.53 / 105% | -0.33 / -0.20 / 61% | -0.60 / -0.54 / 89% | - |
| critic + actor | 0 | bite | -0.36 / -0.35 / 98% | -0.35 / -0.34 / 97% | -0.08 / -0.11 / 138% | - |
| critic + actor | 1 | food | +0.96 / +0.95 / 99% | +0.99 / +0.88 / 89% | +1.00 / +0.77 / 77% | +1.01 / +0.64 / 63% |
| critic + actor | 1 | bonus | +1.52 / +1.53 / 100% | +1.53 / +1.30 / 85% | +1.46 / +1.08 / 74% | +1.57 / +1.17 / 74% |
| critic + actor | 1 | poison | -0.44 / -0.44 / 101% | -0.07 / -0.02 / 28% | - | - |
| critic + actor | 1 | bite | -0.36 / -0.35 / 97% | -0.31 / -0.30 / 96% | -0.23 / -0.21 / 90% | -0.32 / -0.31 / 99% |
| critic + actor | 2 | food | +0.30 / +0.30 / 99% | +0.46 / +0.45 / 98% | +0.48 / +0.45 / 94% | +0.47 / +0.20 / 43% |
| critic + actor | 2 | bonus | +0.82 / +0.80 / 98% | +1.22 / +1.15 / 95% | +1.26 / +1.13 / 89% | +1.15 / +0.80 / 70% |
| critic + actor | 2 | poison | -0.60 / -0.62 / 103% | -0.48 / -0.44 / 92% | -0.30 / -0.23 / 77% | -0.32 / -0.20 / 62% |
| critic + actor | 2 | bite | -0.39 / -0.39 / 100% | -0.38 / -0.38 / 98% | -0.32 / -0.31 / 98% | -0.38 / -0.36 / 96% |

**What the critic believes at the end of a life.**

| Arm | Seed | food: belief, right sign (lives that met it) | bonus: belief, right sign (lives that met it) | poison: belief, right sign (lives that met it) | predator: belief, right sign (lives that met it) |
|---|---|---|---|---|---|
| critic | 0 | +0.566, 84 of 88 | +0.734, 43 of 43 | -0.085, 93 of 112 | +0.063, 38 of 87 |
| critic | 1 | +0.358, 13 of 16 | +0.559, 12 of 13 | -0.301, 25 of 27 | -0.088, 27 of 30 |
| critic | 2 | +0.236, 65 of 66 | +0.302, 22 of 22 | -0.052, 68 of 84 | +0.009, 35 of 62 |
| critic + actor | 0 | +0.341, 72 of 75 | +0.387, 46 of 47 | -0.122, 94 of 104 | -0.012, 36 of 48 |
| critic + actor | 1 | +0.611, 60 of 60 | +0.534, 44 of 44 | -0.070, 54 of 59 | +0.045, 93 of 151 |
| critic + actor | 2 | +0.442, 66 of 67 | +0.293, 56 of 58 | -0.057, 68 of 79 | -0.024, 118 of 156 |

**The size of the surprise per move**, early against late in the same life:

| Arm | Seed | Lives of 1,200 moves or more | Surprise per move: moves 0-400 | moves 800-1,200 |
|---|---|---|---|---|
| critic | 0 | 35 | 0.0085 | 0.0211 |
| critic | 1 | 0 | - | - |
| critic | 2 | 5 | 0.0061 | 0.0085 |
| critic + actor | 0 | 8 | 0.0077 | 0.0148 |
| critic + actor | 1 | 74 | 0.0075 | 0.0157 |
| critic + actor | 2 | 79 | 0.0085 | 0.0115 |

**The scorecard** (episode 6's measures). "Learns" is how much more often the snake steps closer to the thing in the 150 moves after first meeting it than lives of the same brain that had not met it yet, in percentage points.

| Arm | Seed | Learns food: points closer, against not-yet-met lives (lives) | learning off | Learns poison (lower is learning) | learning off | Improves: meals, hurts per 100 moves, early → late (lives) | learning off | One-trial: more poisons (lives) | learning off |
|---|---|---|---|---|---|---|---|---|---|
| fixed | 0 | +3.1 (92) | - | +0.1 (24) | - | 0.43 → 0.36, 0.18 → 0.01 (24) | - | 0.00 (5) | - |
| fixed | 1 | +16.6 (53) | - | +0.7 (29) | - | 0.85 → 0.74, 0.12 → 0.03 (55) | - | 0.12 (16) | - |
| fixed | 2 | +13.2 (71) | - | +0.4 (36) | - | 0.68 → 0.77, 0.22 → 0.21 (56) | - | 0.17 (23) | - |
| critic | 0 | +5.3 (86) | +5.5 (90) | +2.8 (17) | +4.1 (16) | 0.33 → 0.39, 0.02 → 0.01 (35) | 0.31 → 0.40, 0.03 → 0.02 (41) | 0.00 (1) | 0.33 (3) |
| critic | 1 | +3.2 (16) | +2.3 (15) | +5.1 (7) | +0.9 (8) | - | - | - | - |
| critic | 2 | +3.0 (65) | +3.1 (64) | +9.0 (4) | -3.0 (4) | 0.25 → 0.25, 0.00 → 0.05 (5) | 0.25 → 0.31, 0.06 → 0.06 (4) | - | - |
| critic + actor | 0 | +4.9 (72) | +4.1 (81) | -3.6 (14) | -0.8 (20) | 0.34 → 0.38, 0.09 → 0.16 (8) | 0.46 → 0.29, 0.04 → 0.00 (6) | 0.00 (2) | 0.00 (1) |
| critic + actor | 1 | +6.9 (59) | +7.4 (60) | +1.6 (8) | -3.9 (7) | 0.34 → 0.45, 0.04 → 0.08 (74) | 0.33 → 0.42, 0.03 → 0.03 (73) | 0.00 (5) | 0.00 (2) |
| critic + actor | 2 | +21.4 (63) | +22.7 (59) | -1.5 (29) | +1.0 (30) | 0.99 → 0.96, 0.18 → 0.20 (79) | 0.86 → 0.86, 0.16 → 0.12 (80) | 0.14 (22) | 0.12 (25) |
| raw reward | 0 | +3.0 (36) | +2.7 (36) | +3.4 (4) | +3.3 (4) | - | - | - | - |
| raw reward | 1 | +5.2 (102) | +5.1 (102) | +0.9 (40) | +0.8 (40) | 0.48 → 0.38, 0.17 → 0.05 (15) | 0.48 → 0.38, 0.13 → 0.05 (15) | 0.29 (7) | 0.00 (6) |
| raw reward | 2 | +22.2 (70) | +22.5 (70) | +1.3 (33) | +1.5 (39) | 0.99 → 1.03, 0.07 → 0.07 (76) | 0.99 → 1.03, 0.07 → 0.07 (76) | 0.16 (31) | 0.11 (37) |

| Arm (mean of 3 seeds) | Moves lived | Food | Learning off: moves lived | On minus off: moves | food | Frozen at 500: moves lived | Best seed | Seeds that forage (5 food a game or more) |
|---|---|---|---|---|---|---|---|---|
| fixed | 956 | 4.6 |  |  |  |  | seed 1: 1163 moves, 7.6 food | 2 of 3 |
| critic | 567 | 0.8 | 569 | -2 | -0.0 | 606 | seed 0: 833 moves, 1.8 food | 0 of 3 |
| critic + actor | 1085 | 5.5 | 1196 | -111 | -0.3 | 1274 | seed 1: 1412 moves, 4.7 food | 1 of 3 |
| raw reward | 841 | 4.6 | 904 | -64 | -0.9 | 904 | seed 2: 1515 moves, 12.3 food | 1 of 3 |

## What the numbers say

- **Does the prediction become right within a life? For food and the bonus, yes. For poison, weakly. For the predator, no.** Before its first food the critic expects nothing (`p` from +0.001 to +0.011 in the four brains with enough meals at 4,000 generations). Before the fourth or later food it expects good: +0.332 to +0.512. At the end of a life its belief about food has the right sign in at least 13 of 16 and up to 60 of 60 of the lives that ate food, and about the bonus in at least 12 of 13. About poison the sign is right in most lives that ate poison (68 of 84 at the lowest, 25 of 27 at the highest), but the belief is small (−0.052 to −0.301, against +0.236 to +0.611 for food) and rests on one or two meetings. About the predator, three of the six brains are right in only 35 of 62, 38 of 87 and 93 of 151 lives that were bitten, which is near half, and `p` before a bite stays within 0.1 of zero.
- **Does surprise shrink with experience? At food, yes. At a bite, no.** At a first food the surprise is 98% to 99% of what the food gave. By the fourth or later food it is 43% to 63%. At a bite it stays at 90% or more in every brain. At poison there are few repeat meetings; in the one brain with some (critic + actor, seed 2) it goes 103%, 92%, 77%, 62%, the last two on 10 and 2 meetings. The size of the surprise **per move** does not shrink: it grows (0.0085 to 0.0211, 0.0075 to 0.0157, 0.0085 to 0.0115), because a critic that has learned something has a prediction that moves on every step.
- **Does in-life learning itself make the animal live longer or eat more? No.** With learning switched off from move 0, no brain in either pass lived shorter by more than two standard errors. At 4,000 generations the two foraging critic + actor brains lived **longer** without their learning: 1,539 against 1,412 moves (−127 ± 88) and 1,528 against 1,335 (−193 ± 77). Frozen at move 500 they lived longer still: 1,742 and 1,566. The critic-only brains: −10 ± 48, −2 ± 5, +6 ± 12. At 1,500 generations the largest gains were +45 ± 35 and +74 ± 75 moves, neither clear of chance.
- **One small effect in favour of learning.** Counted only over the first 1,500 moves, the length of the games the brains were evolved in, the two foraging critic + actor brains at 4,000 generations ate slightly more with learning on: 1.96 against 1.80 food (+0.15 ± 0.06) and 5.12 against 4.67 (+0.45 ± 0.14). Their moves lived did not differ (−0 ± 15 and −9 ± 18). It is two brains, it is food and not survival, and it did not appear at 1,500 generations (−0.20 ± 0.15 for the one foraging brain).
- **Raw-reward plasticity (the earlier mechanism) hurt.** The best raw-reward brain lived 1,142 moves with its plasticity and 1,585 without at 1,500 generations (−442 ± 95), and 1,515 against 1,664 at 4,000 (−149 ± 48). At 4,000 generations its plasticity changed nothing at all in the first 1,500 moves (the same life in 200 of 200 games), and cost it afterwards.
- **Evolution barely used the synapses' learning, again.** With surprise as the teacher, 0.0 to 0.7 of 105 to 118 plastic synapses held a changed weight at the end of a life (4,000 generations). With raw reward, 0.2 to 3.2 of 112 to 134. All six synapse-learning brains at 4,000 generations ended on rate 0.25, the lowest offered.
- **Which arm is best? None is clearly best.** Mean moves lived at 1,500 generations: fixed 1,025, raw reward 726, critic + actor 689, critic 529. At 4,000: critic + actor 1,085, fixed 956, raw reward 841, critic 567. The order changes between passes, and the spread between seeds inside one arm (508 to 1,412 for critic + actor) is larger than any gap between arms. The critic + actor brains also live 1,196 moves on average with their learning off, so what makes two of them good is their inherited wiring, not what they learn. The best single brain is a raw-reward brain (1,515 moves, 12.3 food a game), and it is better still with its plasticity off (1,664 moves, 14.8 food). The hand rule that is told what each thing is lives 2,116 moves on 29.7 food.
- **The critic-only arm did worst** in both passes (0 of 3 seeds forage). A prediction the brain can sense, with no other change, did not help evolution find a forager in three tries.
- **The scorecard's "learns food" is not learning here.** It is +21.4 points for the best critic + actor brain and +22.7 for the same brain with learning off, and +16.6 for a fixed brain that cannot learn. In this world a snake that has just eaten keeps closing in on food by reflex.

## Limits and what is under-tested

- **Three seeds an arm.** No difference between arms can be claimed.
- **The ablation is a test of each evolved brain, not of the idea.** It shows that these brains do not profit from this mechanism. A mechanism that hands the brain more than one number (for example a prediction for the left and for the right) was not tried.
- **Lives are short for learning.** A training game is at most 1,500 moves, and most lives meet poison once or twice. The critic had too few repeat meetings to learn them.
- **The test games run to 6,000 moves, four times the training games.** The cost of learning in the long games may come from predictions growing past anything the brain met in training. That was not measured.
- **Learning switched off still leaves `delta` = `r` on senses 18 and 19.** A third ablation with the three senses cut to 0 was not run.
- **One rule, one set of offered rates.** Evolution chose the lowest synapse rate offered (0.25) in all six brains at 4,000 generations; a lower rate was not offered. One trace fade is shared by the critic and the synapses.
- **Surprise at a hurt is confounded:** a snake near the floor of 5 health loses less to a later bite or poison, so compare `delta` with `r`, never a late `delta` with an early one.
- **More generations did not lift the ceiling.** The seven runs above 750 training moves at generation 1,500 (769 to 898 of 1,500) ended at 804 to 917 at generation 4,000. Of the runs that had not found foraging by 1,500, one had by 4,000 (critic + actor, seed 1: 499 to 902).
- The engine's prediction world is proven against the real neuron on 36 recorded lives, of at most 1,500 moves each.
