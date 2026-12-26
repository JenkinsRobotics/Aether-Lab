# Video script plan: Perceptron, episode 1: The capacitor resonator

A plan for the episode, not a word-for-word script. Every number spoken on screen comes from `LESSON.md`.

| Beat | On screen | What is said |
|---|---|---|
| 1. Hook | The finished demo running, no explanation | Can plain capacitor neurons ring at one rhythm, the way a spiking resonator does? |
| 2. Where we are | The series map with this episode lit | One line on what the last episode showed and what is still open. |
| 3. The idea | A drawing of the neurons and their wiring | One leaky neuron cannot resonate: it only smooths. Four graded neurons wired in a loop push and hold each other back, so the loop swings at one beat. A fifth neuron reads the swing and fires only for pulses that arrive on that beat. |
| 4. Build it | The network appearing neuron by neuron in the workspace | Name each neuron and what it is wired to. |
| 5. Watch it | The charge of the loop neurons swinging, and the reader neuron firing or staying silent as the gap between pulses changes. | Say what to look at before pressing play. |
| 6. Try to break it | A slider for the gap between pulses, a slider for input noise, and the beat and sharpness of the loop. | Change one thing at a time and say what should happen before it does. |
| 7. The measurement | The results table from `LESSON.md` | Find the pulse gap that makes the reader fire, then retune the loop to a new beat from the formula. Read the numbers, including the ones that went badly. |
| 8. What it does not show | The limits listed in `LESSON.md` | Say plainly what was not tested. |
| 9. Next | The next episode's question | Hand over to the next episode. |

## Panels to have open

- **Workspace:** the demo itself.
- **Firing:** every neuron's output, live.
- **Telemetry:** the measured numbers for this run.
