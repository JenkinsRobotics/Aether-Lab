# Video script plan: Perceptron, episode 5: Pulling two networks into step

A plan for the episode, not a word-for-word script. Every number spoken on screen comes from `LESSON.md`.

| Beat | On screen | What is said |
|---|---|---|
| 1. Hook | The finished demo running, no explanation | Two networks fire at different rates. Can a third network pull them into step? |
| 2. Where we are | The series map with this episode lit | One line on what the last episode showed and what is still open. |
| 3. The idea | A drawing of the neurons and their wiring | A pacemaker can only pull a neuron into step if a spike makes the neuron start again from empty. With the default rule the neuron keeps its own timing through the spike. The reset knob decides which happens. |
| 4. Build it | The network appearing neuron by neuron in the workspace | Name each neuron and what it is wired to. |
| 5. Watch it | Two spike trains drifting apart, then locking together when the pacemaker is connected. | Say what to look at before pressing play. |
| 6. Try to break it | The pacemaker's rate and strength, and the reset knob (subtract or empty). | Change one thing at a time and say what should happen before it does. |
| 7. The measurement | The results table from `LESSON.md` | Lock both networks to the pacemaker and keep them together as noise rises. Read the numbers, including the ones that went badly. |
| 8. What it does not show | The limits listed in `LESSON.md` | Say plainly what was not tested. |
| 9. Next | The next episode's question | Hand over to the next episode. |

## Panels to have open

- **Workspace:** the demo itself.
- **Firing:** every neuron's output, live.
- **Telemetry:** the measured numbers for this run.
