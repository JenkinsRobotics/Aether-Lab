# Bio-Perceptron, episode 5: A spiking sequence ring

**Difficulty:** 3 of 5

## The question

Can spiking neurons step through a sequence, in both directions, at a chosen speed?

## The idea

A bump of spiking activity moves round a ring. Global inhibition keeps it to one bump, and the controller's firing frequency sets the step time.

## Lesson plan

| Step | What happens |
|---|---|
| Concept | A bump of spiking activity moves round a ring. |
| See | The bump of spikes moving round the ring and reversing. |
| Touch | The controller's frequency and the direction. |
| Prove | Play the sequence forwards and backwards at several speeds in the right order. |

## Run it

```bash
python3 labs/bio-perceptron/ep05_sequence_ring/sequence_ring.py
```

Code in this folder: `sequence_ring.py`. Numbers the script prints are saved in `results.json`.

## Saved networks

None yet. This episode is wired by hand, so there is no trained network to save.

## Measured results

Every number below was printed by the script in this folder.

Four stage neurons, eight gate neurons, two controller neurons, no clock.

| Command | Controller | Order | ms per step |
|---|---|---|---|
| forward | FWD 192 Hz | A B C D A … | 46 |
| forward, slow | FWD 60 Hz | A B C D A … | 65 |
| hold | silent | stays on B | — |
| reverse | REV 192 Hz | D C B A D … | 47 |
| reverse, slow | REV 60 Hz | D C B A D … | 62 |
| forward, fast | FWD 224 Hz | A B C D A … | 38 |

- Speed dial: 149 ms per step at 31 Hz down to 42 ms at 225 Hz.
- At 281 Hz and above it breaks: two stages fire at once 47% of the time.
- After a change of direction the step in progress finishes first.
- First attempts failed: with inhibition only between neighbours, a stage two steps back switched on again. Fixed by each stage inhibiting all three others.
