# Aether Lab: the series

Each folder here is a **series**. Each series is a run of **episodes**, and each episode is one experiment you can run, with a lesson plan and a video script plan beside it.

| Series | What it is for | Episodes |
|---|---|---|
| [Perceptron](perceptron/SERIES.md) | This series tests the neuron itself and the ways it can be wired: what a standard universal-perceptron neuron can and cannot do, one idea per episode. Every episode uses the neuron unchanged. | 8 |
| [Bio-Perceptron](bio-perceptron/SERIES.md) | This series tests the active membrane: the same neuron body with real spikes. Each episode asks whether spikes, rhythm or timing buy anything the plain neuron does not have. | 12 |
| [Stacks](stacks/SERIES.md) | This series builds a brain out of standard parts: a prewired stack with the best-measured neuron in each section, stacks into regions, regions into a brain. | 1 built, 6 planned |
| [Games: Worm](games-worm/SERIES.md) | This series puts the neurons to work. A small brain plays a game, and each episode makes the game harder or the brain's job less spelled out. | 2 |
| [Games: Drive](games-drive/SERIES.md) | The 19-neuron worm layout steers a car, level by level, comparing liquid, capacitor and no-leak neuron bodies on the same road. | 2 |
| [Games: Tic-tac-toe](games-tictactoe/SERIES.md) | This series asks what a small brain needs in order to use what it is told: the rules of each game arrive as inputs, with an intention to win or to lose. | 1 |
| [Building the Omni Brain](omni-build/SERIES.md) | Adds the Omni Brain one segment at a time and proves each with a classic animal-cognition test (conditioning, reversal learning, delayed match-to-sample, transitive inference, mazes, trap-tube, songbird song learning, mirror test), before its long training. | 15 planned |
| [Growing Up](growing-up/SERIES.md) | After it is built, the Omni Brain learns its skills in the order a baby does (hear, see, cry, babble, reach, copy sounds, crawl, first words, walk, talk, beatbox), carried from episode to episode. Organs such as the voice box may be hand-written; every skill is learned. | 16 planned |

## The order of the series

1. **Neurons and networks:** Perceptron, Bio-Perceptron and Stacks test the neuron and how it is wired; the Games series put small brains to work.
2. **Building the Omni Brain:** segment by segment, each proved with a classic test given to animals, to show cognitive ability before the long training.
3. **Growing Up:** the finished Omni Brain is trained like a human child, skill by skill, and carried from episode to episode.

## What is in an episode folder

| File | What it is |
|---|---|
| `LESSON.md` | the question, the idea, the lesson plan (concept, see, touch, prove) and the measured results |
| `SCRIPT.md` | the video script plan, beat by beat |
| `*.py` | the experiment; it prints every number quoted in the lesson |
| `results.json` | the numbers from the last run |
| `models/` | saved networks, where the episode has any |

## Rules

- **No number is written by hand.** Every figure in a lesson was printed by the script beside it, including failures.
- **The neuron is never re-implemented.** Episodes use the Universal Perceptron and Universal Bio-Perceptron in `neuron/`, which are copies of the files the neuron is developed in. `python3 labs/neuron/sync.py --check` fails if a copy has drifted.
- **Perceptron and Bio-Perceptron test the neuron and its wiring. Games use them.**
