# Video script plan: Games: Worm, episode 6: Does a bigger brain learn within one life?

A plan for the episode, not a word-for-word script. Every number spoken on screen comes from `LESSON.md`.

The thing the viewer takes away is not a winner. It is **how to read the scorecard**: four measures of "learns, remembers and improves within one life", each with a comparison beside it and the number of lives it rests on. The episode teaches one row at a time, on the 19-neuron brain the viewer already knows, and only then shows the other brains.

| Beat | On screen | What is said |
|---|---|---|
| 1. Hook | Two snakes side by side in the same game: the 19-neuron brain and a 73-neuron one. No numbers yet | Which of these two learned something in this life? Living longer is not the answer. We need a way to tell. |
| 2. Where we are | The series map with this episode lit | Episode 4 gave the snake a memory it writes after one experience. Still open: does the animal behave differently because of it, and does a bigger brain use it better? |
| 3. The idea | The scorecard, empty: four rows (learns, remembers, improves, one-trial), and beside every row two blank columns, "compared with" and "lives" | A claim about learning is a comparison inside one life: after against before, late against early, memory on against memory off. Every row gets its comparison and the count of lives behind it. |
| 4. Row 1, learns | One life's track with its first poison marked, then the 150-move window after it shaded; next to it lives that have not met poison yet, the same moves shaded | Count the moves that step closer to the poison. A learner steps closer less often after its first poison than snakes that have not met it. Fill the row for the 19-neuron brain, memory on and memory off. Say what the number is before saying what it means. |
| 5. Row 2, remembers | The same track, the window moved 1,000 moves later | The same count, much later. A change that is still there is remembered. Fill the row; point at how few lives last that long. |
| 6. Row 3, improves | One long life cut into its first 400 moves and moves 800 to 1,200, meals and hurts counted in each | Later against earlier in the same life. Then the catch: switch the memory off and count again. If the control improves too, the row is not showing memory. |
| 7. Row 4, one-trial | A life's meals as a strip of dots from its first poison to its fifth good meal after it, poison dots in red; the same game with the memory off below | How many more poisons before five good meals? This is the row where the memory shows. Read both numbers. |
| 8. Build the brains | The four structures drawn from the same neurons: worm, deep, dense, modular; then the sizes | What a shape is: how many inter and command neurons, and who may read whom. Name the wires each structure allows; that count is the size of evolution's search. |
| 9. The measurement | The full scorecard from `LESSON.md`, one brain per row, seeds as separate numbers | Read it row by row: what strengthened with size or structure, what stayed flat, and which numbers rest on too few lives to say. Read the ones that went badly. |
| 10. Worse, or under-searched? | The training curves, each with its last 100 generations marked; then the second pass with equal game moves | A bigger brain has more wires to set. A curve still rising at the end means the search was not finished, not that the brain is worse. Show which brains that is true for. |
| 11. What it does not show | The limits listed in `LESSON.md` | Say plainly what was not tested. |
| 12. Next | The next episode's question | Hand over to the next episode. |

## Panels to have open

- **Workspace:** two lives side by side in the same game (the engine plays any shape: `Evolution.shaped`, `Brain.shaped`).
- **Scorecard:** the four rows, filling in as each beat explains one.
- **Firing:** every neuron's output, live, drawn in the brain's structure (`brain.may_read` gives the wires a structure allows).
- **Telemetry:** the training curve of each brain, with the last 100 generations marked.

## The order matters

Beats 4 to 7 use only the 19-neuron brain. The viewer has to be able to read a row, and to distrust one with a weak control or few lives, before the table with every brain appears in beat 9.
