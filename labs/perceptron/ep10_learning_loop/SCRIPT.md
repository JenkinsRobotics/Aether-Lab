# Video script plan: Perceptron, episode 10: A program that learns, rebuilt as wired neurons

A plan for the episode, not a word-for-word script. Every number spoken on screen comes from `LESSON.md`.

The order matters: the program learns first, on its own, with nothing neural on screen. Then it is replaced by neurons one line at a time while the same life keeps playing, and the choices never change.

| Beat | On screen | What is said |
|---|---|---|
| 1. Hook | The program on one screen, and beside it a table of six numbers changing as it plays | Can the smallest program that learns be rebuilt, line by line, as a hand-wired network of our neurons that does exactly the same thing? |
| 2. Where we are | The series map with this episode lit | Episodes 2 to 4 wired memory, sequences and selectors by hand. None of them changed with experience. The worm's plastic synapses could change and evolution did not use them. |
| 3. The program | The six lines of `moment`, one at a time: PREDICT, SURPRISE, LEARN, CHOOSE, REMEMBER | Name what each line keeps and what it changes. The table is the only thing it knows. |
| 4. Watch it learn (T1) | Life 0, trial by trial: thing, entry, choice, outcome, surprise, entry after. Then the learning curve against "learning off" and the random chooser | Its first choices are guesses. Read the first rows aloud. Then the curve. |
| 5. It keeps what it learned (T2) | Red disappears for 400 trials; red's entry stays lit and unchanged; red returns | Nothing touches an entry whose thing is not there. |
| 6. The world changes (T3) | The worths are dealt again; surprise jumps and falls; the two recovery numbers side by side | Things that turned bad are fixed fast. Things that turned good wait for curiosity. Say why. |
| 7. Same knowledge, other goal (T4) | One switch flips; every choice flips on the next trial; the table does not move | The goal is not in the table. It only changes how the table is used. |
| 8. Credit across time (T5) | The corridor; the mark on the cue fading by 0.8 per step; the cue's prediction rising before the ending arrives; the no-trace control failing | The halls are the same whichever cue came first, so only the mark can carry the credit back. Say what FADE 0.8 costs: the cue's prediction settles short of the true ending. |
| 9. Replace line 1 | The table becomes six synapses into a value neuron; the program's other lines keep running | "What it knows" is now synapse strength. The life on screen does not change. |
| 10. Replace the rest | Each program line greys out as its neurons light: val, bef, better / worse, pos / neg, win / lose, take, took, tr, none | One line, one piece of wiring. Keep the two lives side by side with the "same choice" counter running. |
| 11. The one thing that is not wiring | The synapse rule, alone on screen | Everything else is neurons and -1 / +1 wires. This is the only added mechanism. |
| 12. The measurement | The Part 3 table | Read it: choices the same, stored values equal to rounding, and what the rounding is. Then the bank of -1 / 0 / +1 synapses and where it differs. |
| 13. Into the worm | A worm life: four tones, four entries starting curious; meetings marked; the table settling; the controls dying | The same three lines, one entry per tone, in the worm world of Games: Worm episode 3. Read moves lived against learning off and the random walker. |
| 14. The wired worm | The 41-neuron diagram playing the same life as the program | Same turns, same lives. Read the count of neurons and synapses. |
| 15. What it does not show | The limits listed in `LESSON.md` | One entry per thing: nothing carries over to a thing it has not met. The worm dies boxed in by its own body. Food's worth depends on hunger and one number cannot hold that. |
| 16. Next | The next episode's question | Hand over: the rule runs beside the neuron; making it a knob of the neuron is the planned plastic-synapse episode. |

## Panels to have open

- **Workspace:** the program text on the left, the wiring on the right, the same life driving both.
- **Firing:** every neuron's output, live; better and worse in two colours.
- **Telemetry:** the table (or synapse amounts), the surprise, and the "same choice" counter.
