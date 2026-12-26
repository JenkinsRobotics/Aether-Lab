# Perceptron, episode 1: The capacitor resonator

**Difficulty:** 2 of 5

## The question

Can plain capacitor neurons ring at one rhythm, the way a spiking resonator does?

## The idea

One leaky neuron cannot resonate: it only smooths. Four graded neurons wired in a loop push and hold each other back, so the loop swings at one beat. A fifth neuron reads the swing and fires only for pulses that arrive on that beat.

## Lesson plan

| Step | What happens |
|---|---|
| Concept | One leaky neuron cannot resonate: it only smooths. |
| See | The charge of the loop neurons swinging, and the reader neuron firing or staying silent as the gap between pulses changes. |
| Touch | A slider for the gap between pulses, a slider for input noise, and the beat and sharpness of the loop. |
| Prove | Find the pulse gap that makes the reader fire, then retune the loop to a new beat from the formula. |

## Run it

```bash
python3 labs/perceptron/ep01_capacitor_resonator/capacitor_resonator.py
```

Code in this folder: `capacitor_resonator.py`. Numbers the script prints are saved in `results.json`.

## Saved networks

None yet. This episode is wired by hand, so there is no trained network to save.

## Measured results

Every number below was printed by the script in this folder.

A resonator made of 5 standard universal-perceptron neurons (`universal_neuron.py`, unchanged), all weights −1 / 0 / +1: four `graded` neurons wired in a loop (A is pushed by the input and held back by B; B is pushed by A), read by one `spike` neuron. One neuron's capacitor arms cannot do it: their response only adds up, so pulses close together always score highest. Ringing needs the loop.

Both resonators get the same test: 3 pulses of 0.5 ms, pulse size 1.1 × the smallest that fires for separate pulses.

| | Bio resonator (1 neuron) | Capacitor module (5 neurons) |
|---|---|---|
| Gaps that fire | 3.00 to 3.50 ms | 2.75 to 3.00 ms |
| Pulses run together (0.25 ms gap) | fires | fires |
| Updates per ms | 200 membrane steps, 2 sigmoids each | 20 neuron updates, adds and one multiply each |
| Time per ms here | 9.10 microseconds | 1.05 microseconds |

Noise on the input the whole time, sized as a fraction of the pulse, 200 trials each:

| Noise | Bio: right gap | Bio: half / 1.5 × / 2 × gap | Bio: no pulses | Capacitor: right gap | Capacitor: half / 1.5 × / 2 × gap | Capacitor: no pulses |
|---|---|---|---|---|---|---|
| 0 | 100% | 0 / 0 / 0% | 0% | 100% | 0 / 0 / 0% | 0% |
| 0.05 | 68% | 0 / 0 / 0% | 0% | 100% | 0 / 0 / 0% | 0% |
| 0.10 | 60% | 2.5 / 0 / 1.5% | 0% | 91.5% | 0 / 0 / 2% | 0% |
| 0.20 | 56% | 16 / 5.5 / 16% | 0% | 80% | 0 / 0.5 / 16.5% | 0% |
| 0.40 | 60.5% | 41.5 / 30 / 47% | 4.5% | 78% | 22.5 / 23 / 56% | 9% |

- **More robust up to noise 0.2:** more hits at every level and fewer false alarms at half and 1.5 × the gap. At noise 0.4 neither is usable, and the capacitor module has more false alarms at 2 × the gap and with no pulses.
- **Tunable by formula, no search.** Asked for a beat of 2, 3, 6, 12 and 30 ms, it fired at 1.75–2.00, 2.75–3.00, 5.50–6.25, 11.00–12.75 and 27.00 ms upward (the scan stopped at 29.75). A 30 ms beat is 33 Hz: brain range, with no stretching of time. The bio resonator's band was found by hand and had extra bands (bio demo 2).
- **Both fire when the 3 pulses run together.** A burst is a bigger pulse, and any ringer answers it. A resonator does not reject bursts by itself.
- **First attempts were wrong and are fixed in the script:** the pulse-size rule first picked overlapping pulses, and sharpness was first set per tick, which made a 12 ms beat fire at every gap. Sharpness is now set per beat.
- Its two knobs are set by formula, not learned. It is used as a tag in demo 7; the phrase-replay chain (`demos/demo_15_hello_world`) has not been rebuilt.
