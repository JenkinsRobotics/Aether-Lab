# Video script plan: Bio-Perceptron, episode 1: The spiking perceptron

A plan for the episode, not a word-for-word script. Every number spoken on screen comes from `LESSON.md`.

| Beat | On screen | What is said |
|---|---|---|
| 1. Hook | The finished demo running, no explanation | Does one neuron still work when its inputs and its output are spike frequencies? |
| 2. Where we are | The series map with this episode lit | One line on what the last episode showed and what is still open. |
| 3. The idea | A drawing of the neurons and their wiring | The active membrane fires real spikes. Faster input spikes push it to fire faster, weights add and subtract those pushes, and the output frequency follows the weighted sum once it passes an onset. |
| 4. Build it | The network appearing neuron by neuron in the workspace | Name each neuron and what it is wired to. |
| 5. Watch it | Input spike trains, the membrane voltage, and the output frequency. | Say what to look at before pressing play. |
| 6. Try to break it | Input frequencies, the three weights, and the synapse strength. | Change one thing at a time and say what should happen before it does. |
| 7. The measurement | The results table from `LESSON.md` | Set the weights so the output frequency follows the weighted sum of the inputs. Read the numbers, including the ones that went badly. |
| 8. What it does not show | The limits listed in `LESSON.md` | Say plainly what was not tested. |
| 9. Next | The next episode's question | Hand over to the next episode. |

## Panels to have open

- **Workspace:** the demo itself.
- **Firing:** every neuron's output, live.
- **Telemetry:** the measured numbers for this run.
