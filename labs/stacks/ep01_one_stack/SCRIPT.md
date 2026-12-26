# Video script plan: Stacks, episode 1: One prewired stack against a flat brain

A plan for the episode, not a word-for-word script. Every number spoken on screen comes from `LESSON.md`.

The thing the viewer takes away is a negative result read properly: the stack as first specified did not learn to eat, the flat brains did, and the training curves and two side-checks say why that is "this stack, at this clock speed" and not "stacks do not work".

| Beat | On screen | What is said |
|---|---|---|
| 1. Hook | Two snakes in the same game: a flat 27-neuron brain foraging, the 27-neuron stack wandering until it starves | Same number of neurons, same search, same world. One of these was designed section by section from the best-measured neuron for each job. It is the one that starves. |
| 2. Where we are | The series map with this episode lit; the catalogue page `NEURONS.md` beside it | The catalogue says which neuron measured best at which job. The idea of this series: prewire one column with the right neuron in each section, then build brains out of columns. First test: one column. |
| 3. The idea | The stack drawn as five boxes, top to bottom: sensor, pattern, memory, decision, output, each labelled with its kind of neuron | Name each section, its neuron, and why the catalogue picked it. Say which choices are measured and which one (the sensor) is the thing under test. |
| 4. Build it | The stack appearing section by section; beside it the flat brain (inter, command, motor) with the same neuron count | What is prewired (the kinds, and which section reads which) and what evolution still has to find (every weight, threshold, bias and time constant). Count the connections each brain is allowed. |
| 5. The clock | One move stretched into its 4 ticks; a sense lighting one section per tick on its way down each brain | Every neuron reads the tick before. Count the ticks a sense needs to reach the motor in the flat brain and in the stack, and how many of the motor's 4 votes answer what the snake sees now. Say this before any result. |
| 6. Watch it | The training curves of all five brains, three seeds each, drawn generation by generation | Say what a snake that never eats looks like on this chart (the line it cannot cross) before the curves start. Then watch which brains cross it. |
| 7. The measurement | The scores table from `LESSON.md`, seeds as separate numbers | Read moves lived, food and poison per brain. Read the flat 19-neuron seed that also failed. Read the count of games where the copy used for evolution and the real neuron agree. |
| 8. Worse, or under-searched? | The last fifth of every curve marked, with its change printed | A curve still climbing means the search was not finished. Read which curves were climbing when stopped and which were flat. |
| 9. The sensor question | The three stacks side by side: no-leak, capacitor, learned-decay arms; the time constants evolution chose | None of the three learned to eat, so this episode cannot rank them. Say that plainly, and show the leaks evolution picked anyway. |
| 10. Two side-checks | Stack C with 8 ticks a move; stack C with its level neurons swapped for no-leak ones | One change at a time, added after the main result. Read what each did, from `LESSON.md`, and what it rules in or out. |
| 11. The scorecard | Learns, remembers, improves, one-trial for the flat brains; dashes for the stacks | The scorecard needs lives long enough to measure. Show where there are numbers and where there are none, and why. |
| 12. What it does not show | The limits listed in `LESSON.md` | One stack size, one tick count, one world, three seeds, one evolution setting. Say what was not tried. |
| 13. Next | Episode 2's question | Which section, and which clock, does a stack need before swapping neurons inside it can be measured at all? |

## Panels to have open

- **Workspace:** the game, two brains side by side in the same deal.
- **Firing:** every neuron's output, live, drawn section by section; the per-tick view for beat 5.
- **Telemetry:** the training curves, with the "never eats" line and the last fifth marked.

## The order matters

Beat 5 (the clock) comes before the results on purpose: the delay through the sections is a property of the design that can be counted in advance, and the viewer should hear it as a prediction, not as an excuse.
