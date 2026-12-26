# Perceptron, episode 5: Pulling two networks into step

**Difficulty:** 3 of 5

## The question

Two networks fire at different rates. Can a third network pull them into step?

## The idea

A pacemaker can only pull a neuron into step if a spike makes the neuron start again from empty. With the default rule the neuron keeps its own timing through the spike. The reset knob decides which happens.

## Lesson plan

| Step | What happens |
|---|---|
| Concept | A pacemaker can only pull a neuron into step if a spike makes the neuron start again from empty. |
| See | Two spike trains drifting apart, then locking together when the pacemaker is connected. |
| Touch | The pacemaker's rate and strength, and the reset knob (subtract or empty). |
| Prove | Lock both networks to the pacemaker and keep them together as noise rises. |

## Run it

```bash
python3 labs/perceptron/ep05_sync/sync.py
```

Code in this folder: `sync.py`. Numbers the script prints are saved in `results.json`.

## Saved networks

None yet. This episode is wired by hand, so there is no trained network to save.

## Measured results

Every number below was printed by the script in this folder.

Network A near 148 Hz, B near 175 Hz, all neurons in the standard `spike` setting.

| Third network | Result |
|---|---|
| pacemaker +1, between (160 Hz) | A locks at strength 2 only (160 Hz); B never. Stronger pulses speed both up past it. |
| pacemaker +1, faster than both (205 Hz) | no lock at any strength; at strength 32, A 308 to 315 Hz and B 336 to 342 Hz |
| pacemaker −1, slower than both (138 Hz) | A locks at strength 4 (138 to 139 Hz); B never; stronger slows both below it |
| hub | no lock; from strength 16 it runs away (every neuron fires nearly every tick) |

With the default reset nothing locks, as the table shows. **With `reset="empty"`:**

| Third network | Result |
|---|---|
| pacemaker +1, between (160 Hz) | A locks from strength 2 (160 Hz); B is pushed faster (240 to 266 Hz at strength 32) |
| pacemaker +1, faster than both (200 Hz) | from strength 8: A and B both at 200 Hz, together 100% |
| pacemaker −1, slower than both (138 Hz) | A locks at strength 4; B never; stronger slows both below it |
| hub | no lock; from strength 16 it runs away |

This is the same pattern the spiking version showed: only a pacemaker faster than both locks both. With noise at strength 16: together 100, 100, 98.8, 85.5, 54.9% at noise 0, 0.11, 0.22, 0.44, 0.89. The spiking version held 100, 100, 100, 99.1, 83.5%.
