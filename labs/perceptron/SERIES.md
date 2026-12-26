# Series: Perceptron

This series tests the neuron itself and the ways it can be wired: what a standard universal-perceptron neuron can and cannot do, one idea per episode. Every episode uses the neuron unchanged.

Episodes get harder as they go. Each has a `LESSON.md` (lesson plan and measured results) and a `SCRIPT.md` (video script plan).

| # | Episode | Question | Difficulty |
|---|---|---|---|
| 1 | [The capacitor resonator](ep01_capacitor_resonator/LESSON.md) | Can plain capacitor neurons ring at one rhythm, the way a spiking resonator does? | 2 of 5 |
| 2 | [A loop that remembers](ep02_loop_memory/LESSON.md) | Can a loop of neurons hold one bit, and can that bit be rewritten? | 2 of 5 |
| 3 | [A sequence with a speed dial](ep03_sequence_ring/LESSON.md) | Can a ring of neurons play A B C D, then D C B A, faster or slower on command? | 3 of 5 |
| 4 | [One wire, three destinations](ep04_selector/LESSON.md) | Can one wire carry a choice between several destinations? | 2 of 5 |
| 5 | [Pulling two networks into step](ep05_sync/LESSON.md) | Two networks fire at different rates. Can a third network pull them into step? | 3 of 5 |
| 6 | [Neurons that watch other neurons](ep06_monitors/LESSON.md) | Can a neuron report on the state of a group of other neurons? | 3 of 5 |
| 7 | [Resonance as a memory tag](ep07_resonator_tag/LESSON.md) | Can a rhythm act as the key that recalls one memory out of many? | 4 of 5 |
| 8 | [One neuron per colour, or a shared code?](ep08_colour_codes/LESSON.md) | Is it better to give every value its own neuron, or to spread values across a few neurons? | 3 of 5 |
| 9 | [Liquid neuron against the Universal Perceptron](ep09_liquid_vs_universal/LESSON.md) | Is a liquid neuron, our neuron, or a hybrid of the two better at handling time? | 4 of 5 |
| 10 | [A program that learns, rebuilt as wired neurons](ep10_learning_loop/LESSON.md) | Can the smallest program that learns be rebuilt, line by line, as a hand-wired network of our neurons that does exactly the same thing? | 4 of 5 |

## Planned episodes

Not built yet. Each will get its own experiment, lesson plan and script plan, in this order of difficulty.

| # | Episode | Question | Where it starts from |
|---|---|---|---|
| 8a | The capacitor itself | What do charge, leak and a time constant do to one neuron's answer, and when is that worth having over no leak? | the capacitor body used in episodes 1 to 7, never yet given a lesson of its own; the worm games, where no-leak won, and Games: Drive and Games: Balance, where timing should matter |
| 9 | Plastic synapses | Can a weight change while the network is running, from what just happened? | the rule tried in Games: Worm episodes 2 and 3, which today runs beside the neuron and is not yet a knob of it |
| 10 | Liquid neurons | What does a neuron gain when its own time constant follows its input? | the `liquid` knob already in `neuron/universal_neuron.py` |
| 10a | Capacitor arms and liquid arms | What does a neuron gain from several input capacitors with different time constants, and from letting each one set its own decay? | the `taus` arms and the `liquid` knob already in the neuron; first tested as a body in Games: Drive |
| 11 | Thresholds that adapt | What does a neuron gain when firing makes it harder to fire again? | the `adapt` knob already in the neuron |
| 12 | One-shot memory and graph slots | Can something be stored after one exposure, in its own slot, without disturbing what is already stored, and can slots be linked so one recalls the next? | the trinary memory module of the Bio-Perceptron standard, the memory graph of the playground, and the one-shot memory that got the worm foraging |
| 12a | Predictive coding: learning from its own surprise | Can a layer learn while it runs, with no teacher, by predicting its own input and correcting from the error it feels? | the playground's predictive-coding work (local updates, no backpropagation), which learned real spoken digits; the candidate for learning within one life |
| 12b | Logical neural networks | Can what a network learned be read back as rules, and can rules it is told be put in the same form? | the playground's logic compiler and the tic-tac-toe world model whose win rules could be read from its weights; Games: Tic-tac-toe |
| 13 | Layers | What changes when neurons are stacked, and what does each layer add? | the dense and shared-detector layers of the standard |
| 14 | Modules | How are layers wired into a part with one job (a sensor, a memory, a sequence)? | the standard's modules, and episodes 1 to 7 here |
| 15 | Columns | What does a column of neurons that stands for one concept do that a single neuron cannot? | the playground's concept-column experiments |

## Scoreboard: capacitor neurons against active spiking

| Job | Universal perceptron (capacitor neurons) | Active spiking | Better |
|---|---|---|---|
| Digits, 784 → 64 → 10 (10,000 digits, 3 trainings) | BitNet-style 94.50%, 30,094 additions | 94.53% after 200 ms, about 84,000 synapse events | Universal: same accuracy, a third of the work |
| Resonator | 80% hits at noise 0.2; 1.05 microseconds per ms | 56% hits; 9.10 microseconds per ms | Universal |
| Resonator tag, 50 memories | exact cue with noise 0.01 / 0.02 / 0.05 / 0.1: 96 / 88 / 72 / 62% | 94 / 72 / 50 / 40% | Universal. Equal (both perfect) without noise |
| Selector | 100% right at every noise level | 95 → 80 → 44 → 12 → 0% | Universal |
| Sequence ring | 101 to 24 ms per step; 9, 8, 8, 8, 0 of 10 speeds in order as noise rises | 149 to 42 ms; 10, 7, 8, 8, 4 of 10 | Universal on range; spiking at the highest noise |
| Loop memory | 20 of 20 writes at every noise level; needs a 12 ms write | 20 of 20 at every noise level; one spike writes it | Even; spiking writes faster |
| Sync | default reset: does not lock. With `reset="empty"`: both networks locked, 100% together; with noise 100 / 100 / 98.8 / 85.5 / 54.9% | both networks locked, 100% together; with noise 100 / 100 / 100 / 99.1 / 83.5% | Spiking under noise; even without |
| Monitors | clean without noise; with any noise the watched neurons drift out of step | in-step monitor works to moderate noise | Spiking, for anything that needs neurons to stay in step |

**The pattern:** capacitor neurons win or tie on logic, memory, routing, sequencing and resonance. Active spiking wins where neurons must **hold a shared timing** under noise: sync, and staying in step. Active spiking alone also has the first-spike answer (93.4% of digits right about 13 ms in) and two stable states in one neuron (fragile with noise).

**Sync needed a new knob.** When a universal neuron spikes, its charge drops by the threshold, so it keeps its own timing through the spike and a pacemaker cannot pull it into step. With `reset="empty"` a spike empties the charge and the neuron restarts from the spike; then a faster pacemaker locks both networks (demo 5).

**Noise levels are not on one scale across demos.** Demos 2 to 6 use a random input on every neuron, as a fraction of the threshold (0.11, 0.22, 0.44, 0.89 = the spiking noise test's 0.5, 1, 2, 4 as fractions of its firing onset). The capacitor neurons leak over several ms and so average that noise; the active membrane's own time constant is 0.125 ms. Demos 1 and 7 size noise as a fraction of the pulse.

## Not done

- The phrase-replay chain (`demos/demo_15_hello_world/hello_resonators.py`) has not been rebuilt on the capacitor resonator.
- `reset="empty"` has only been used in demo 5. The monitors (demo 6) were not rerun with it; it would not stop unconnected neurons drifting apart.
- Demos 1 to 7 are wired and tuned by hand. Demo 8 is learned by evolution and demo 9 by gradients.


