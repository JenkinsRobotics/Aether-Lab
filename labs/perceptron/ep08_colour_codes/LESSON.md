# Perceptron, episode 8: One neuron per colour, or a shared code?

**Difficulty:** 3 of 5

## The question

Is it better to give every value its own neuron, or to spread values across a few neurons?

## The idea

A shared code names many things with few neurons and reads single items well. Two things at once collide unless the code is wide and sparse. A value never seen in training is not coded for free.

## Lesson plan

| Step | What happens |
|---|---|
| Concept | A shared code names many things with few neurons and reads single items well. |
| See | The same colour as three different patterns of active neurons, and what happens when two colours share the wires. |
| Touch | Pick one or two colours, choose the code, add sensor noise. |
| Prove | Find a pair of colours the 3-neuron code cannot tell apart, then read it with the 12-neuron code. |

## Run it

```bash
python3 labs/perceptron/ep08_colour_codes/colour_codes.py
```

Code in this folder: `colour_codes.py`. Numbers the script prints are saved in `results.json`.

## Saved networks

The script trains every network 5 times and saves the first training (seed 0) of each code in `models/`:

| File | Trained on | Code neurons |
|---|---|---|
| `5_colours_one_per_colour.pt` | red, green, blue, black, white | 5, output 0 / 1 |
| `5_colours_shared_3.pt` | red, green, blue, black, white | 3, output −1 / 0 / +1 |
| `8_colours_one_per_colour.pt` | all 8 colours | 8, output 0 / 1 |
| `8_colours_shared_3.pt` | all 8 colours | 3, output −1 / 0 / +1 |
| `8_colours_shared_12.pt` | all 8 colours | 12, output −1 / 0 / +1 |

Each file is a PyTorch file holding the network's weights (`state_dict`), the output rule of its code neurons, the colours it was trained on and the pattern it was trained to give each. `colour_codes.load(path)` opens one. `export_lesson.py` writes the five networks out for the Aether Lab lesson (`src/perceptron/colourCodes.json`).

The saved `8_colours_one_per_colour.pt` is the training that reached only 38% on single colours (see below); the other four trainings of that code are not saved.

## Measured results

Every number below was printed by the script in this folder.

A colour reaches the network through 12 light sensors (fixed random mixes of red, green and blue light, plus noise). Two layers of standard universal-perceptron neurons, weights −1 / 0 / +1: 12 sensors → 16 hidden (relu) → the code neurons. Three codes, trained the same way, 5 trainings each:

- **One per colour:** one neuron per colour, output 0 / 1.
- **Shared, 3:** 3 neurons, output −1 / 0 / +1, for much-or-little red, green, blue (red = + − −, white = + + +).
- **Shared, 12:** 12 neurons, each colour a random pattern with 4 neurons not zero (the kind the memory standard uses).

**Part A. Trained on 5 colours, named right as sensor noise rises** (mean of 5 trainings):

| Code | Neurons | Noise 0 | 0.1 | 0.2 | 0.4 |
|---|---|---|---|---|---|
| One per colour | 5 | 100% | 96.9% | 78.2% | 52.6% |
| Shared, 3 | 3 | 100% | 99.8% | 93.3% | 70.1% |

**Part B. Yellow, cyan and magenta, never seen in training.**

- Shared, 3 gave the natural pattern (yellow = + + −) in 42.8% / 64.4% / 40.1% of looks. It depended on the training run: for yellow the 5 trainings gave 0%, 100%, 3%, 13% and 98%.
- One per colour has no neuron for them. Most often the white neuron came on (yellow 56%, cyan 54%), or none (magenta 55%).

**Part C. Trained on all 8 colours, then two colours at once.** Each colour is seen on its own, the two patterns are added on one set of wires (kept to −1 / 0 / +1), and a reader must name both.

| Code | Neurons | Pairs with a pattern of their own | 1 colour, noise 0 / 0.1 / 0.2 / 0.4 | 2 at once, noise 0 / 0.1 / 0.2 / 0.4 |
|---|---|---|---|---|
| One per colour | 8 | 28 of 28 | 87.5 / 85.1 / 68.5 / 42.0% | 82.1 / 74.1 / 39.8 / 11.7% |
| Shared, 3 | 3 | 12 of 28 | 100 / 98.0 / 82.9 / 53.7% | 42.9 / 41.5 / 30.7 / 13.9% |
| Shared, 12 | 12 | 28 of 28 | 97.5 / 93.3 / 79.0 / 51.7% | 87.9 / 71.4 / 43.8 / 17.4% |

- **The shared 3-neuron code is the best single-colour code:** fewest neurons, highest score at every noise level, and every training reached 100% without noise.
- **It cannot carry two colours at once:** only 12 of 28 pairs have a pattern of their own, and it scored exactly that (42.9%).
- **A wider shared code fixes that:** with 12 neurons all 28 pairs are distinct, and it named both colours 87.9% of the time.
- **A shared code does not hand you unseen colours for free.** Whether yellow came out as + + − depended on the training run. Nothing in 5 colours forces each neuron to watch only its own light.
- **One per colour trained unreliably at 8 colours:** one of the 5 trainings reached only 38% on single colours (the others 100%), which pulls its means down. Training was not tuned (3,000 steps, one setting for every code).
- No spiking version was built.
