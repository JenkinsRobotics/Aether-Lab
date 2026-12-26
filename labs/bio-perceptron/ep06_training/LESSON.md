# Bio-Perceptron, episode 6: Training a spiking network

**Difficulty:** 4 of 5

## The question

Can a spiking network be trained, not just wired by hand?

## The idea

Measure how fast the membrane fires for each input current, train an ordinary network on that curve, then run the trained weights on real spike trains.

## Lesson plan

| Step | What happens |
|---|---|
| Concept | Measure how fast the membrane fires for each input current, train an ordinary network on that curve, then run the trained weights on real spike trains.. |
| See | A digit turning into spike trains and the output neurons racing to answer. |
| Touch | How long the network listens before answering, and first-spike against counted spikes. |
| Prove | Read handwritten digits from spikes and compare with the static network. |

## Run it

```bash
python3 labs/bio-perceptron/ep06_training/train_spiking.py
```

Code in this folder: `train_spiking.py`. Numbers the script prints are saved in `results.json`.

## Saved networks

`models/spiking_digits.pt`: the spiking digits network (seed 0), written by `save()` in `train_spiking.py` and read back with `load()`. The Aether Lab lesson runs this network (`export_lesson.py`). The BitNet-style twin is trained each time and not saved.

## Measured results

Every number below was printed by the script in this folder.

- **Perceptron rule on one spiking neuron** (the neuron in the loop, no gradients): learned 14 of 16 gates in 0 to 10 corrections. XOR and XNOR were not learned in 40 tries. The rule does not find demo 2's over-drive XOR.
- **Digits:** trained as frequencies through the membrane's measured frequency-against-current curve, then run on real spike trains. Table above.
- Still open: learning directly through the membrane's own equations on spikes, and training the timing abilities (bands, sequences) instead of setting them by hand.
