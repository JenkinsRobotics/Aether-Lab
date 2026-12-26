# Bio-Perceptron, episode 1: The spiking perceptron

**Difficulty:** 1 of 5 (start here)

## The question

Does one neuron still work when its inputs and its output are spike frequencies?

## The idea

The active membrane fires real spikes. Faster input spikes push it to fire faster, weights add and subtract those pushes, and the output frequency follows the weighted sum once it passes an onset.

## Lesson plan

| Step | What happens |
|---|---|
| Concept | The active membrane fires real spikes. |
| See | Input spike trains, the membrane voltage, and the output frequency. |
| Touch | Input frequencies, the three weights, and the synapse strength. |
| Prove | Set the weights so the output frequency follows the weighted sum of the inputs. |

## Run it

```bash
python3 labs/bio-perceptron/ep01_spiking_perceptron/spiking_perceptron.py
```

Code in this folder: `spiking_perceptron.py`. Numbers the script prints are saved in `results.json`.

## Saved networks

None yet. This episode is wired by hand, so there is no trained network to save.

## Measured results

Every number below was printed by the script in this folder.

Every input spike adds a pulse of current (5 units, fading over 10 ms) through a −1 / 0 / +1 weight.

| Part | Result |
|---|---|
| A. Frequency in → frequency out | silent up to 60 Hz in, then 70 Hz out at 80 Hz in, rising to 190 Hz out at 400 Hz in |
| B. Weights +1 +1 −1, 200 random mixes | output frequency against relu(weighted sum): correlation 0.964 |
| C. Logic (1 = 200 Hz) | OR, AND, A-and-not-B exact; only weights and bias change |
| D. Time | input 150 → 300 → 150 Hz gives output 120 → 167 → 122 Hz. First output spike: 20.9 ms at 120 Hz in, 7.1 ms at 400 Hz in |

![results](demo_1_spiking_perceptron/spiking_perceptron.png)

- The threshold is soft: between a weighted sum of 13 and 57 Hz, firing depends on how the input spikes line up.
- Around 100 Hz in, the output locks 1 : 1 to the input.
