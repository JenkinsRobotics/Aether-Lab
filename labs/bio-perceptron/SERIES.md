# Series: Bio-Perceptron

This series tests the active membrane: the same neuron body with real spikes. Each episode asks whether spikes, rhythm or timing buy anything the plain neuron does not have.

Episodes get harder as they go. Each has a `LESSON.md` (lesson plan and measured results) and a `SCRIPT.md` (video script plan).

| # | Episode | Question | Difficulty |
|---|---|---|---|
| 1 | [The spiking perceptron](ep01_spiking_perceptron/LESSON.md) | Does one neuron still work when its inputs and its output are spike frequencies? | 1 of 5 |
| 2 | [Logic from spikes](ep02_spiking_logic/LESSON.md) | Can one spiking neuron make gates a static neuron cannot? | 2 of 5 |
| 3 | [Circuits on spikes](ep03_spiking_circuits/LESSON.md) | Do the logic circuits built for the static neuron still run on spiking neurons? | 3 of 5 |
| 4 | [Resonance and monitors](ep04_resonance_monitors/LESSON.md) | What can a spiking neuron see that a static neuron cannot? | 3 of 5 |
| 5 | [A spiking sequence ring](ep05_sequence_ring/LESSON.md) | Can spiking neurons step through a sequence, in both directions, at a chosen speed? | 3 of 5 |
| 6 | [Training a spiking network](ep06_training/LESSON.md) | Can a spiking network be trained, not just wired by hand? | 4 of 5 |
| 7 | [A neuron with two resting states](ep07_two_state_neuron/LESSON.md) | Can a single neuron hold a bit on its own? | 3 of 5 |
| 8 | [Spiking sync](ep08_sync/LESSON.md) | Can a pacemaker pull two spiking networks into step? | 3 of 5 |
| 9 | [A spiking loop memory](ep09_loop_memory/LESSON.md) | Can a loop of spiking neurons be a memory another layer reads, and can it be rewritten? | 3 of 5 |
| 10 | [Everything again, with noise](ep10_noise/LESSON.md) | Which of the spiking results survive noise? | 4 of 5 |
| 11 | [Slowing the neuron to brain speed](ep11_knobs/LESSON.md) | Does a slower, brain-rate neuron do better? | 4 of 5 |
| 12 | [Other neuron equations](ep12_equations/LESSON.md) | Is a different governing equation better than the one we use? | 5 of 5 |

## Does spiking beat the BitNet-style neuron?

**For getting one answer from one input: no, at best a tie.** Digits, 784 → 64 → 10, weights −1 / 0 / +1, the same training for both (demo 6):

| | Test accuracy | Cost per digit |
|---|---|---|
| BitNet-style (static relu), 10,000 digits | 94.45% | 30,094 additions |
| Spiking, as trained (frequencies only), 10,000 digits | 93.30% | |
| Spiking on the real membrane, listen 20 ms, 1,000 digits | 84.0% | 16,859 synapse events |
| Spiking on the real membrane, listen 100 ms, 1,000 digits | 91.3% | 84,694 synapse events |
| Spiking, first output spike is the answer, 1,000 digits | 88.2% | median 7.5 ms |

- BitNet-style on the same 1,000 digits: 94.1%. Demo 6's spiking network never reaches it at any listening time (best 91.8% at 150 ms).
- **Tuned (demo 11), it draws level.** With a 40 ms synapse and potassium at 0.5 ms, three trainings each, all 10,000 test digits: BitNet-style 94.50%, spiking 94.23% after 100 ms and 94.53% after 200 ms, first spike 93.37% at about 13 ms. It still costs about 84,000 synapse events against 30,094 additions.
- At equal accuracy spiking costs more events: 84,694 against 30,094.
- Simulating the membrane is far slower here: 11.9 ms per digit against 0.25 microseconds (148,000 membrane steps per digit). Spiking only makes sense on hardware where a spike is the native event.
- The one speed result in spiking's favour: the first output spike arrives after a median 7.5 ms and is already right 88.2% of the time. The strongest answer arrives first, so an early answer needs no comparison step.

**For things with time in them: yes, and the static neuron cannot do these at all.**

| Ability | Measured | Demo |
|---|---|---|
| XOR in one neuron | too much input stops the neuron firing: right on 50 of 50 random timings | 2 |
| One wire, several destinations | a counting neuron's frequency (230 / 315 / 385 Hz) makes exactly one of three band neurons fire: 96.5% right | 2 |
| Telling "in step" from "out of step" | same firing rates, different answer (0 Hz against 85 Hz) | 4 |
| Hearing a beat | fires only when 3 equal pulses are 3.5 to 4.25 ms apart | 4 |
| Memory with no extra wiring | one neuron, both states stable, one 2 ms pulse to switch | 7 |
| A sequence with a speed dial | step time follows the controller's frequency | 5 |
| Locking two networks together | both pulled to 208 Hz, 100% of spikes within 0.5 ms | 8 |

**So the recommendation from these numbers:** keep BitNet-style for the layers that turn an input into an answer. Use spiking for the parts whose job is time: sequencing, routing, short-term memory, monitoring and syncing other networks.

## Not done

- The PLC and the logic compiler (demos 11 and 12) were not ported; only `circuits.py` was.
- Two synapse types are in use: linear (demos 1, 2, 4, 6) and filling (demos 3, 5, 9). They should become one standard in `modules.py`.
- All band, ring and sync settings were tuned by hand.
- The time demos (loop memory, ring, sync, monitors) have not been rerun on the non-spiking leaky-capacitor neuron, so it is not yet known which of them need spikes and which only need state over time.
- The earlier resonator tag and phrase replay (`demos/demo_0_logic_neuron`, `demos/demo_15_hello_world/hello_resonators.py`) have not been tested with noise.


