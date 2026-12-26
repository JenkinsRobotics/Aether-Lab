# Perceptron, episode 3: A sequence with a speed dial

**Difficulty:** 3 of 5

## The question

Can a ring of neurons play A B C D, then D C B A, faster or slower on command?

## The idea

A bump of activity is handed from neuron to neuron round a ring. A controller neuron sets how long each step takes, and a direction line decides which neighbour gets the bump next.

## Lesson plan

| Step | What happens |
|---|---|
| Concept | A bump of activity is handed from neuron to neuron round a ring. |
| See | The bump moving round the ring, reversing, and speeding up or slowing down. |
| Touch | A speed dial, a forwards / backwards switch, and a noise slider. |
| Prove | Play the sequence forwards and backwards at ten speeds with every step in the right order. |

## Run it

```bash
python3 labs/perceptron/ep03_sequence_ring/sequence_ring.py
```

Code in this folder: `sequence_ring.py`. Numbers the script prints are saved in `results.json`.

## Saved networks

None yet. This episode is wired by hand, so there is no trained network to save.

## Measured results

Every number below was printed by the script in this folder.

Each stage is a latch; each stage has a forward and a reverse **timer** (a slow-leak neuron, the PLC on-delay timer). A timer charges while its stage is on and its command line pulses, and hands the turn on when it crosses its threshold. The pulse rate of the command line is the speed.

| Command | Pulses on | Order | ms per step |
|---|---|---|---|
| forward | 60% of ticks | A B C D A … | 34 |
| forward, slow | 35% | A B C D A … | 72 |
| hold | 0% | stays on A | — |
| reverse | 60% | D C B A D … | 34 |
| reverse, slow | 35% | D C B A D … | 69 |
| forward, fast | 70% | A B C D A … | 25 |

- Speed dial: 101 ms per step at 30% down to 24 ms at 70%. At 80% it breaks: two stages are on 96% of the time.
- Noise: 9, 8, 8, 8, 0 of 10 dial speeds in order at noise 0, 0.11, 0.22, 0.44, 0.89.
