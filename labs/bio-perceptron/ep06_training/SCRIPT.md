# Video script plan: Bio-Perceptron, episode 6: Training a spiking network

A plan for the episode, not a word-for-word script. Every number spoken on screen comes from `LESSON.md`.

| Beat | On screen | What is said |
|---|---|---|
| 1. Hook | The finished demo running, no explanation | Can a spiking network be trained, not just wired by hand? |
| 2. Where we are | The series map with this episode lit | One line on what the last episode showed and what is still open. |
| 3. The idea | A drawing of the neurons and their wiring | Measure how fast the membrane fires for each input current, train an ordinary network on that curve, then run the trained weights on real spike trains. |
| 4. Build it | The network appearing neuron by neuron in the workspace | Name each neuron and what it is wired to. |
| 5. Watch it | A digit turning into spike trains and the output neurons racing to answer. | Say what to look at before pressing play. |
| 6. Try to break it | How long the network listens before answering, and first-spike against counted spikes. | Change one thing at a time and say what should happen before it does. |
| 7. The measurement | The results table from `LESSON.md` | Read handwritten digits from spikes and compare with the static network. Read the numbers, including the ones that went badly. |
| 8. What it does not show | The limits listed in `LESSON.md` | Say plainly what was not tested. |
| 9. Next | The next episode's question | Hand over to the next episode. |

## Panels to have open

- **Workspace:** the demo itself.
- **Firing:** every neuron's output, live.
- **Telemetry:** the measured numbers for this run.
