# Games: Worm, episode 1: A 19-neuron worm plays Snake

**Difficulty:** 2 of 5

## The question

Can 19 neurons, wired like a worm's brain, learn to play Snake?

## The idea

Twelve inter neurons read seven senses, six command neurons talk to each other in a loop, and one motor neuron says left, straight or right. Nobody wires it: evolution keeps the snakes that eat most.

## Lesson plan

| Step | What happens |
|---|---|
| Concept | Twelve inter neurons read seven senses, six command neurons talk to each other in a loop, and one motor neuron says left, straight or right. |
| See | The snake playing, with every neuron's output and the motor's decision live beside it. |
| Touch | Play, pause and step the game, add noise to the senses, and switch single neurons off. |
| Prove | Find the neuron the worm cannot play without. |

## Run it

```bash
python3 labs/games-worm/ep01_snake/snake.py
```

Code in this folder: `snake.py`. Numbers the script prints are saved in `results.json`.

## Saved networks

In `models/`: `champions.pt`.

## Measured results

Every number below was printed by the script in this folder.

The idea is from "Neural circuit policies" (Lechner, Hasani and others, 2020): 19 neurons wired in the layout of the worm C. elegans steered a car. Here the same layout steers a snake on a 64 × 64 grid, built from 19 standard universal-perceptron neurons (`steady band`: output −1 / 0 / +1), every weight −1 / 0 / +1.

- **Wiring:** 7 senses → 12 inter neurons → 6 command neurons (wired to each other) → 1 motor neuron. Motor −1 = turn left, 0 = straight, +1 = turn right.
- **Senses** (0 or 1, relative to the heading): wall or body next to the head on the left / ahead / right; food ahead / behind / left / right.
- **Rules:** 4 neuron ticks per move. The snake dies on a wall, on its body, or after 400 moves without food.
- **Learned, not wired:** weights, thresholds, biases and leaks are found by evolution (128 snakes, the best 16 kept and mutated, 200 generations, new games every generation). Three evolution seeds per brain.
- **Scores** are from the real `Universal` neuron on 200 games the evolution never saw. Evolution itself runs a batched copy of the equation; the two reached the same score in 200 of 200 games for all nine brains.

Food eaten per game (mean of 200 games), one column per evolution seed:

| Brain | Seed 0 | Seed 1 | Seed 2 | Connections used |
|---|---|---|---|---|
| Hand-written rule (go to the food unless the next cell kills) | 65.7 | | | |
| Worm wiring, no leak (output still −1 / 0 / +1) | 79.2 | 90.3 | 81.1 | 128 to 135 |
| Worm wiring, capacitor (leak chosen per neuron) | 46.5 | 63.8 | 75.7 | 132 to 136 |
| Dense: every neuron may read everything, capacitor | 38.4 | 54.6 | 62.7 | 333 to 343 |

Best single game: 180 food (worm wiring, no leak, seed 1); the hand rule's best is 179.

Noise added to every sense, best seed of each brain:

| Brain | Noise 0 | 0.1 | 0.2 | 0.4 |
|---|---|---|---|---|
| Hand-written rule | 65.7 | 65.7 | 53.2 | 7.5 |
| Worm wiring, no leak | 90.3 | 39.6 | 19.4 | 4.2 |
| Worm wiring, capacitor | 75.7 | 35.6 | 12.3 | 3.1 |
| Dense, capacitor | 62.7 | 11.1 | 5.5 | 2.4 |

- **Not BitNet-style.** BitNet-style in this project means −1 / 0 / +1 weights with a decimal ReLU output. Every snake neuron here sends −1 / 0 / +1 (`steady band`), chosen so one motor neuron can say left, straight or right. A ReLU-output brain has not been run.
- **19 trinary neurons learn Snake.** With no leak, all three seeds beat the hand-written rule.
- **The leak did not help here.** All three no-leak brains beat all three capacitor brains, and evolution itself set 16 of the 19 capacitor neurons to a leak of 1 tick or less. Snake with these senses needs a reaction, not a memory. The command neurons' loop is still there in the no-leak brain.
- **The worm wiring beat dense wiring** on every seed with about 40% of the connections. Fewer connections is a smaller search for evolution.
- **Evolved brains are fragile to sense noise.** They were evolved without noise; the hand rule holds to noise 0.1 and they lose more than half. Evolving with noise was not tried.
- **Limits:** three seeds per brain, and the spread between seeds (46.5 to 75.7) is as large as the gaps between brains. Training games stopped at 2,000 moves. The snake still dies by trapping itself: it only senses the cells next to its head.
- There is no spiking version; this demo was built for the universal perceptron only.
