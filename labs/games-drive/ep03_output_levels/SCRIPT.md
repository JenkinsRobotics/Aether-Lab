# Video script plan: Games: Drive, episode 3: Output levels

A plan for the episode, not a word-for-word script. Every number spoken on screen comes from `LESSON.md`.

| Beat | On screen | What is said |
|---|---|---|
| 1. Hook | Two steering traces side by side: the hand rule (a smooth line) and the episode 2 brain (a staircase) | Every neuron in our brains sends −1, 0 or +1. Is that what makes the car twitch? Does a neuron need to send a number? |
| 2. Where we are | The series map with level 2 lit | Same road as episode 2, same 19-neuron layout, same evolution. Only one thing changes: what a neuron is allowed to send. The weights stay −1 / 0 / +1 throughout. |
| 3. The idea | One neuron drawn five times with its output curve: three steps (band), a ramp from the threshold up (graded), a ramp from 0 to 1 with 0.5 at the threshold (bounded), the same on both sides (signed bounded), an S-curve (tanh) | What each rule sends. The owner's reasoning for the bounded ones: a neuron that normally sits at a middle level has headroom to jump to 1 for something intense, and a neuron that only ever sends its maximum leaves the next neuron's capacitor with nothing to do. |
| 4. How the bounded outputs are built | A unit opening up into 2 or 4 real "graded" neurons whose outputs are added and subtracted | The neuron file is not edited. A bounded output is built from real graded neurons; tanh cannot be, so it runs on a stand-in and is marked as such on every table. |
| 5. Watch it | The car from above, the steering command live, and a bar for every neuron's output level | Say what to look at before pressing play: how many different steering values appear, and where the neuron levels sit. |
| 6. Try to break it | Add sensor noise; change the speed to one never driven; switch between the output rules and between no leak and capacitor | Change one thing at a time and say what should happen before it does. |
| 7. The measurement | The results tables from `LESSON.md` | Read the numbers for centring, smoothness, noise and speed, including the ones that went badly, and the count of test roads where the batched copy and the real neuron agree. |
| 8. What the neurons actually send | The output-level table and the table of leaks evolution chose | Do the evolved brains sit at a middle level and use the top rarely? Did a graded output lead evolution to longer time constants? Read the answer off the table. |
| 9. What it does not show | The limits listed in `LESSON.md` | Three seeds, one road type, one evolution budget, smoothness not part of the score, tanh not measured on the real neuron. |
| 10. Next | Sharp curves and a road that changes width | Hand over to level 3, with the output rule that earned its place here. |

## Panels to have open

- **Workspace:** the road from above, the car and its rays.
- **Firing:** every neuron's output level, live, and the steering command.
- **Telemetry:** distance, offset from the centre, steering change per step, number of different steering values used.
