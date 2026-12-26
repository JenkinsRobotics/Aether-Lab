# Perceptron, episode 7: Resonance as a memory tag

**Difficulty:** 4 of 5

## The question

Can a rhythm act as the key that recalls one memory out of many?

## The idea

Each memory gets a resonator that answers only to its own pattern arriving at its own beat. The right cue at the right rhythm fires one tag and no other.

## Lesson plan

| Step | What happens |
|---|---|
| Concept | Each memory gets a resonator that answers only to its own pattern arriving at its own beat. |
| See | Fifty resonators and the single one that fires for a cue. |
| Touch | Pick a memory, flip bits of its cue, change the beat, add noise. |
| Prove | Recall the right memory from a cue with one bit wrong, without any other memory answering. |

## Run it

```bash
python3 labs/perceptron/ep07_resonator_tag/resonator_tag.py
```

Code in this folder: `resonator_tag.py`. Numbers the script prints are saved in `results.json`.

## Saved networks

None yet. This episode is wired by hand, so there is no trained network to save.

## Measured results

Every number below was printed by the script in this folder.

`bio_pattern_hebbian.py`'s Part B, unchanged, run on both resonators: 64 inputs, 50 stored patterns, one resonator per pattern, one-shot synapses (+1 fired, −1 quiet). The bio constant came out at 13.10, the value already recorded in the project.

Own resonator fires, tolerance 0 (any other resonator fired: 0% in every cell, for both):

| Noise | Bio: exact | Bio: 1 bit off | Bio: wrong beat | Capacitor: exact | Capacitor: 1 bit off | Capacitor: wrong beat |
|---|---|---|---|---|---|---|
| 0 | 100% | 0% | 0% | 100% | 0% | 0% |
| 0.01 | 94% | 4% | 0% | 96% | 4% | 0% |
| 0.02 | 72% | 14% | 0% | 88% | 8% | 0% |
| 0.05 | 50% | 26% | 0% | 72% | 36% | 0% |
| 0.10 | 40% | 26% | 0% | 62% | 40% | 0% |

With tolerance 2 (meant to accept up to 2 bits off): exact cue 100 / 100 / 100 / 92 / 66% for bio and 100 / 100 / 100 / 96 / 90% for the capacitor module; 4 bits off wrongly accepted 0 / 0 / 0 / 6 / 20% and 0 / 0 / 0 / 2 / 8%.

- Without noise the two are identical. With noise the capacitor module keeps more hits. At noise 0.05 and above it also lets more 1-bit-off cues through at tolerance 0.
- Neither ever fired for another memory's pattern or at the wrong beat.
- A tag with tolerance 0 is fragile for both: the right cue pushes only 1.3% over the firing point.
