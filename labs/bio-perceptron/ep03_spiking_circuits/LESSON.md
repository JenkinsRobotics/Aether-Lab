# Bio-Perceptron, episode 3: Circuits on spikes

**Difficulty:** 3 of 5

## The question

Do the logic circuits built for the static neuron still run on spiking neurons?

## The idea

Spikes arrive at different moments, so an unclocked circuit can glitch. A clock and a settle phase make every gate read its inputs after they have arrived.

## Lesson plan

| Step | What happens |
|---|---|
| Concept | Spikes arrive at different moments, so an unclocked circuit can glitch. |
| See | A circuit board of spiking gates, with and without the settle phase. |
| Touch | Choose a circuit, set its inputs, switch the settle phase on and off. |
| Prove | Run the circuit library's own checks on spiking gates. |

## Run it

```bash
python3 labs/bio-perceptron/ep03_spiking_circuits/spiking_circuits.py
```

Code in this folder: `spiking_circuits.py`. Numbers the script prints are saved in `results.json`.

## Saved networks

None yet. This episode is wired by hand, so there is no trained network to save.

## Measured results

Every number below was printed by the script in this folder.

The circuit library `labs/neuron/circuits.py` and its own `check()` run unchanged; only the board is replaced. 4,342 ticks simulated.

- Passed: NOT, AND, OR, NAND, NOR, XOR, full adder, 4-bit adder (all 256 sums), multiplexer, 2-bit comparator, latch, clock, count-to-3.
- **It needs a clock.** A tick is 2 × 40 ms: synapses settle while the neurons are held, then the neurons fire. Without the settle half, XOR's output neuron fires a wrong spike in the few ms before its inhibition arrives, and the full adder got 2 of 8 sums wrong.
- **New synapse:** each spike fills a fraction (0.8) of what is left, so a "1" has one size at any sender frequency (150 to 250 Hz). This is not in `modules.py`.
- Cost: 80 ms per gate delay, against one step for the static neuron.
