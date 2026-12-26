# Bio-Perceptron, episode 7: A neuron with two resting states

**Difficulty:** 3 of 5

## The question

Can a single neuron hold a bit on its own?

## The idea

With a slow potassium current the membrane has two stable states: silent, and firing. A pulse flips it and it stays.

## Lesson plan

| Step | What happens |
|---|---|
| Concept | With a slow potassium current the membrane has two stable states: silent, and firing. |
| See | One neuron switching between silent and firing and staying there. |
| Touch | The set and reset pulses and the potassium time constant. |
| Prove | Flip the neuron on and off and find where the two states stop being stable. |

## Run it

```bash
python3 labs/bio-perceptron/ep07_two_state_neuron/two_state.py
```

Code in this folder: `two_state.py`. Numbers the script prints are saved in `results.json`.

## Saved networks

None yet. This episode is wired by hand, so there is no trained network to save.

## Measured results

Every number below was printed by the script in this folder.

Fast potassium, tau_n 0.152 ms.

- Both states are stable for holding currents from 1.00 to 4.50. Below: always silent. Above: always firing.
- Held at 2.75: silent, then 770 Hz after a 2 ms + pulse, then silent again after a 2 ms − pulse.
- A + pulse of 40 starts the resting neuron. The same pulse stops the firing neuron at 57% of arrival times.
- **Step-size warning:** the band's lower edge moved with the simulation step (none at 0.05 ms, 4.0 at 0.01 ms, 1.0 at 0.005 ms and at 0.0025 ms). The demo runs at 0.005 ms. `bio_neuron.py`'s own `style()` reports 4.4 to 4.6 at its coarser step.
- Not yet used inside a network.
