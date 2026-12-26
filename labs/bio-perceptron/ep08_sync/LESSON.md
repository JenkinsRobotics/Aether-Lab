# Bio-Perceptron, episode 8: Spiking sync

**Difficulty:** 3 of 5

## The question

Can a pacemaker pull two spiking networks into step?

## The idea

A spiking membrane restarts after every spike, so a pacemaker pulse arriving just before it would fire pulls its timing along.

## Lesson plan

| Step | What happens |
|---|---|
| Concept | A spiking membrane restarts after every spike, so a pacemaker pulse arriving just before it would fire pulls its timing along.. |
| See | Two networks locking to a third and firing at the same moments. |
| Touch | The pacemaker's sign, rate and strength. |
| Prove | Lock both networks and measure how often they fire together. |

## Run it

```bash
python3 labs/bio-perceptron/ep08_sync/sync.py
```

Code in this folder: `sync.py`. Numbers the script prints are saved in `results.json`.

## Saved networks

None yet. This episode is wired by hand, so there is no trained network to save.

## Measured results

Every number below was printed by the script in this folder.

Network A fires at 148 to 154 Hz, network B at 175 to 182 Hz. "Together" = share of A's spikes with a B spike within 0.5 ms (chance about 20%).

| Third network | Result at its best strength |
|---|---|
| pacemaker +1, 162 Hz (between them) | A locks to 162 Hz; B does not (192 to 202 Hz); together 34% |
| pacemaker +1, 208 Hz (faster than both) | from strength 32: both at 208 Hz, together 100% |
| pacemaker −1, 138 Hz (slower than both) | both at 138 to 139 Hz, but together 0%: same frequency, different moments |
| hub (listens to both, sends to both) | no lock: A 160 Hz, B 198 to 201 Hz, together 37% |

A +1 synapse can only make a neuron fire sooner, so it can only pull a network up to a faster beat.
