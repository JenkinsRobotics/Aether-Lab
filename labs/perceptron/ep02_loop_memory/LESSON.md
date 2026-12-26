# Perceptron, episode 2: A loop that remembers

**Difficulty:** 2 of 5

## The question

Can a loop of neurons hold one bit, and can that bit be rewritten?

## The idea

Two neurons that excite each other keep each other on after the input is gone. A third neuron switches them off. The memory is activity going round a loop, not a stored number.

## Lesson plan

| Step | What happens |
|---|---|
| Concept | Two neurons that excite each other keep each other on after the input is gone. |
| See | The loop staying on after the write pulse ends, and dropping when it is erased. |
| Touch | Write and erase buttons, the length of the write pulse, and a noise slider. |
| Prove | Write, erase and rewrite the bit twenty times in a row with noise switched on. |

## Run it

```bash
python3 labs/perceptron/ep02_loop_memory/loop_memory.py
```

Code in this folder: `loop_memory.py`. Numbers the script prints are saved in `results.json`.

## Saved networks

None yet. This episode is wired by hand, so there is no trained network to save.

## Measured results

Every number below was printed by the script in this folder.

M (+1 from itself, +1 SET, −1 CLEAR) holds the bit. Y = A + B − M is OR when M = 0 and AND when M = 1. Z passes A only when M = 1.

- 20 random writes in a row: 20 of 20 right. Holds a 1 and a 0 for 5 s.
- Shortest write that works: 12 ms (8 ms fails).

| Noise | Writes right, of 20 | A stored 1 still 1 after 5 s (200 trials) | A stored 0 still 0 |
|---|---|---|---|
| 0 to 0.44 | 20 | 100% | 100% |
| 0.89 | 20 | 100% | 84% |

- **The first build was worse than the spiking one:** with bias 0.6 and a 4 ms leak, a stored 0 flipped to 1 within 5 s in every trial at noise 0.44, and only 15 of 20 writes were right. The 0 state sat 0.4 under the threshold and the 1 state 1.1 over it. Evening the margins (0.6 and 0.75) and slowing the leak to 16 ms fixed it, at the cost of the slower write.
