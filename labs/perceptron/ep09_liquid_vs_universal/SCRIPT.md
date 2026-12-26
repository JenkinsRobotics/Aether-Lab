# Video script plan: Perceptron, episode 9: A liquid neuron against the Universal Perceptron

A plan for the episode, not a word-for-word script. Every number spoken on screen comes from `LESSON.md`.

| Beat | On screen | What is said |
|---|---|---|
| 1. Hook | Two neurons given the same push, one weak and one strong. One always takes the same time to respond; the other speeds up when pushed hard | Our neuron has a knob called `liquid`. Is it what the published liquid neuron does? And which is better? |
| 2. Where we are | The series map with this episode lit | Episodes 1 to 8 used capacitor neurons with a fixed leak. The liquid neuron's claim is about time, so this episode tests time. |
| 3. The idea | The three equations side by side: Universal capacitor, LTC, Hybrid | In our neuron the leak is a constant. In a liquid neuron every synapse is a gate, and open gates make the neuron faster. The hybrid keeps our arithmetic and lets the leak follow the drive. |
| 4. Build it | One LTC neuron and one capacitor neuron, each with one input; then the 19-neuron layer | Name the parts of the LTC equation: leak, gate, reversal potential, the sub-steps. Say what "told the elapsed time" means. |
| 5. Watch it | The step-response check from `liquid_neuron.py`: time to settle against input strength, for the three neurons | Say what to look at before pressing play: the LTC and Hybrid curves bend with the input, the capacitor's does not. |
| 6. Try to break it | The rhythm task: change the sampling rate with a slider; switch "tell the neuron the time step" on and off | Change one thing at a time and say what should happen before it does. |
| 7. The measurement | The tables from `LESSON.md`, one task at a time: control, time-scale change, irregular sampling, memory, noise, driving, and the cost table | Read the numbers, including every loss: ours, the liquid neuron's and the hybrid's. |
| 8. What it does not show | The limits listed in `LESSON.md` | Small networks, short trainings, 3 seeds, one learning rate for all, no check against the authors' library. |
| 9. Next | The next episode's question | What the result suggests adding to the Universal Perceptron, and the test that would settle it. |

## Panels to have open

- **Workspace:** the demo itself.
- **Firing:** every neuron's charge and its present time constant, live.
- **Telemetry:** the measured numbers for this run.
