# Perceptron, episode 6: Neurons that watch other neurons

**Difficulty:** 3 of 5

## The question

Can a neuron report on the state of a group of other neurons?

## The idea

One monitor adds up how many watched neurons are active. Another fires only when they are active at the same moment. Same firing rates can give different answers.

## Lesson plan

| Step | What happens |
|---|---|
| Concept | One monitor adds up how many watched neurons are active. |
| See | Eight watched neurons and the monitors reporting amount and in-step. |
| Touch | Switch watched neurons on and off, shift their timing, add noise. |
| Prove | Make a case where the amount monitor cannot tell two states apart and the in-step monitor can. |

## Run it

```bash
python3 labs/perceptron/ep06_monitors/monitors.py
```

Code in this folder: `monitors.py`. Numbers the script prints are saved in `results.json`.

## Saved networks

None yet. This episode is wired by hand, so there is no trained network to save.

## Measured results

Every number below was printed by the script in this folder.

| Per state | quiet | 3 fire, out of step | 8 fire, out of step | 8 fire in step | 8 in step, faster |
|---|---|---|---|---|---|
| amount (level) | 0.0 | 0.1 | 0.3 | 0.3 | 0.5 |
| together (times on per s) | 0 | 0 | 3 | 133 | 217 |
| beat (times on per s) | 0 | 0 | 0 | 0 | 180 |

- Without noise all three are clean. The beat monitor first fired on every volley at any beat, because one volley of 8 alone tripped it; lowering its input gain from 0.2 to 0.075 fixed that.
- **With noise the test cannot be scored.** At noise 0.11 the watched neurons are truly in step on 0 to 1% of their firing ticks (100% without noise), so `together` and `beat` correctly read nothing. Unconnected capacitor neurons do not keep a shared timing under noise.
- At noise 0.89 both monitors give false alarms (`together` 33 per s out of step; `beat` 97 per s on the wrong beat).
