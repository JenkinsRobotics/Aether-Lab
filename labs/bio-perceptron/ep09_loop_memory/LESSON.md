# Bio-Perceptron, episode 9: A spiking loop memory

**Difficulty:** 3 of 5

## The question

Can a loop of spiking neurons be a memory another layer reads, and can it be rewritten?

## The idea

Spikes circulating in a loop hold a bit. One spike writes it, an inhibiting spike erases it, and a reader layer sees the loop as on or off.

## Lesson plan

| Step | What happens |
|---|---|
| Concept | Spikes circulating in a loop hold a bit. |
| See | The loop's spikes carrying on after the write, and the reader following it. |
| Touch | Write and erase pulses and noise. |
| Prove | Write, erase and rewrite the loop with a single spike each. |

## Run it

```bash
python3 labs/bio-perceptron/ep09_loop_memory/loop_memory.py
```

Code in this folder: `loop_memory.py`. Numbers the script prints are saved in `results.json`.

## Saved networks

None yet. This episode is wired by hand, so there is no trained network to save.

## Measured results

Every number below was printed by the script in this folder.

One neuron wired to itself (+1) holds the bit; two neurons of another layer read it.

- 20 random writes in a row (rewrites included): 20 of 20 right. M stored the bit, held it for its 500 ms, and both readers were right on all 4 inputs every time.
- Reader Y is A OR B when M = 0 and A AND B when M = 1. Reader Z passes A only when M = 1.
- Holds a 1 for 5 s at 136 Hz (longest gap 7.4 ms); after clearing, 0 spikes in 5 s.
- One spike is enough to write. That also means one stray spike on the SET line flips it.
