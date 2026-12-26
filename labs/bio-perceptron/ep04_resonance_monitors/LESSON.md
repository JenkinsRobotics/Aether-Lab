# Bio-Perceptron, episode 4: Resonance and monitors

**Difficulty:** 3 of 5

## The question

What can a spiking neuron see that a static neuron cannot?

## The idea

Timing. A resonating membrane answers to one input rhythm. A monitor neuron can tell neurons firing together from neurons firing at the same rate at different moments.

## Lesson plan

| Step | What happens |
|---|---|
| Concept | Timing. |
| See | A neuron answering to one pulse gap, and a monitor separating in-step from out-of-step. |
| Touch | The gap between pulses and the offset between two spike trains. |
| Prove | Find two states with the same firing rates that only the timing monitor separates. |

## Run it

```bash
python3 labs/bio-perceptron/ep04_resonance_monitors/resonance_monitor.py
```

Code in this folder: `resonance_monitor.py`. Numbers the script prints are saved in `results.json`.

## Saved networks

None yet. This episode is wired by hand, so there is no trained network to save.

## Measured results

Every number below was printed by the script in this folder.

- **Resonance:** 3 pulses of the same size. The resonator fires only for gaps of 3.50 to 4.25 ms. The demo 1 neuron fires only for gaps up to 1.25 ms. A static neuron gets the same sum at every gap.
- **Monitors:** 8 watched neurons go through 5 states; three single neurons listen to all 8.

| Mean Hz | quiet | 3 fire, out of step | 8 fire, out of step | 8 fire in step | 8 in step, faster |
|---|---|---|---|---|---|
| each watched neuron | 0 | 64 | 170 | 170 | 280 |
| amount | 0 | 70 | 155 | 165 | 200 |
| together | 0 | 0 | 0 | 85 | 110 |
| rhythm | 0 | 0 | 0 | 0 | 120 |

States 3 and 4 have the same firing rates; only `together` separates them.
