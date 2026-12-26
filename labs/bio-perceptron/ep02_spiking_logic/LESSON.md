# Bio-Perceptron, episode 2: Logic from spikes

**Difficulty:** 2 of 5

## The question

Can one spiking neuron make gates a static neuron cannot?

## The idea

Too much input holds the membrane high and stops it firing. That gives one neuron an on-off-on response, which is XOR. One output frequency can also choose between destinations.

## Lesson plan

| Step | What happens |
|---|---|
| Concept | Too much input holds the membrane high and stops it firing. |
| See | A single neuron firing for one input and falling silent for two. |
| Touch | Two or three inputs, the synapse strength, and the timing of the inputs. |
| Prove | Make XOR with one neuron and check it over random input timings. |

## Run it

```bash
python3 labs/bio-perceptron/ep02_spiking_logic/spiking_logic.py
```

Code in this folder: `spiking_logic.py`. Numbers the script prints are saved in `results.json`.

## Saved networks

None yet. This episode is wired by hand, so there is no trained network to save.

## Measured results

Every number below was printed by the script in this folder.

| Neuron (one, weights −1 / 0 / +1, any bias) | Gates of 16 |
|---|---|
| Static step | 14 |
| Spiking | 14 |
| Spiking, strong synapse | 11, including XOR |
| Spiking, either synapse | 15 (XNOR is missing) |

- **XOR by over-drive:** with a strong synapse one input makes the neuron fire (~500 Hz) and two inputs hold its voltage high so it stops. Right on all 4 rows in 50 of 50 random timings.
- **XOR by frequency band** (resonator, 1 = 300 Hz): only 48% of timings. Row 11 depends on how the two trains interleave. Not usable as it is.
- **f(x) varies with one knob:** the potassium speed tau_n moves the band a neuron answers. tau_n 1.0 ms: 250 to 320 Hz, clean. tau_n 0.7 ms: 340 to 410 Hz plus a second band at 190 to 200 Hz. tau_n 1.4 ms: 200 to 260 Hz plus bands near 115 and 430 Hz. Only the tau_n 1.0 band is single.
- **Selector:** 3 inputs → one counting neuron → 3 band neurons. Over all 8 input patterns × 50 timings, exactly the right destination fired 96.5% of the time (count 1: 100%, count 2: 92%, count 3: 96%).
