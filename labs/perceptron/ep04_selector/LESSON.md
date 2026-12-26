# Perceptron, episode 4: One wire, three destinations

**Difficulty:** 2 of 5

## The question

Can one wire carry a choice between several destinations?

## The idea

A counting neuron puts how many inputs are on onto one wire as a level. Reader neurons with different thresholds each claim one level, so exactly one destination switches on.

## Lesson plan

| Step | What happens |
|---|---|
| Concept | A counting neuron puts how many inputs are on onto one wire as a level. |
| See | The level on the wire and the one destination that lights for it. |
| Touch | Three input switches and a noise slider. |
| Prove | Get the right destination for all eight input patterns with noise on every neuron. |

## Run it

```bash
python3 labs/perceptron/ep04_selector/selector.py
```

Code in this folder: `selector.py`. Numbers the script prints are saved in `results.json`.

## Saved networks

None yet. This episode is wired by hand, so there is no trained network to save.

## Measured results

Every number below was printed by the script in this folder.

One graded neuron puts the count of active inputs on one wire as a level; three threshold neurons read "at least k"; three more give "exactly k".

- 8 patterns × 50 trials: 100% right at every noise level, for every count.
- The spiking version carried the count as a frequency and read it with resonators: 95% without noise, 0% at the highest.
