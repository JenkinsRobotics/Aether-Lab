# Video script plan: Games: Worm, episode 7: A worm that predicts, is surprised, and learns from the surprise

A plan for the episode, not a word-for-word script. Every number spoken on screen comes from `LESSON.md`.

| Beat | On screen | What is said |
|---|---|---|
| 1. Hook | The snake approaching a coloured thing it has never met; a gauge beside it sits at zero; it eats; a meter flashes | When this animal is surprised, something inside it changes. Does that make it live longer? |
| 2. Where we are | The series map with this episode lit | Until now nothing inside these animals changed during a life except a few synapses pushed by raw gain and loss, which evolution barely used, and a hand-made memory. Neither predicted anything. |
| 3. The idea | Three boxes: PREDICTION → SURPRISE → LEARNING, with an arrow from surprise back into both the critic and the brain | One extra unit, the critic, guesses how things will go from here. Surprise is what happened minus what it guessed. Surprise moves the critic's weights, and it moves the brain's own synapses. |
| 4. Build it | The critic drawn as one unit with 17 lines from the senses, all weights at zero; then the three new sense lines (prediction, good surprise, bad surprise) running into the 12 inter neurons | Read the equations from `LESSON.md` in plain words, one line at a time. Say what evolution sets (rates, gamma, fade, which synapses may learn) and what it never sets (what a colour means). |
| 5. Watch it | One life, with the **prediction gauge** (a needle from −1 to +1) and the **surprise meter** (flashes green for better than expected, red for worse) beside the game; under them the critic's 17 weights as bars | Before pressing play: watch the gauge as the snake nears each thing, and the size of the flash at the first meeting against a later one. Then read what `LESSON.md` measured for the same thing. |
| 6. Try to break it | The same game twice, side by side: learning on, and learning switched off from move 0 (the gauge stays at zero, the meter only repeats what happened). Then learning frozen at move 500 | Say what should happen before it does. This is the test of whether the mechanism does anything. |
| 7. The measurement | The tables from `LESSON.md`: the four arms, the ablation, the prediction before each meeting, the surprise at each meeting, what the critic believes at the end | Read the numbers, including the ones that went badly: the prediction becomes right for food and the surprise at food shrinks, and the same brain lives no longer with its learning than without. Say that no arm is clearly best. |
| 8. What it does not show | The limits listed in `LESSON.md` | Three seeds an arm. The critic hands the brain one number, and a mechanism that hands it more was not tried. Lives are short: most meet poison once or twice. A later hurt takes less from a snake that is already weak, so the surprise is compared with what happened, never with an earlier surprise. |
| 9. Next | The next episode's question | Hand over to the next episode. |

## Panels to have open

- **Workspace:** the game, with the colours and tones dealt for this life listed beside it.
- **Prediction gauge:** `life.prediction`, a needle from −1 to +1; zero at birth.
- **Surprise meter:** `life.surprise`; flashes green above zero and red below, with the size of the flash; next to it `life.reward`, what the move really gave or took.
- **Critic:** `life.critic_weights()`, 17 bars, one per sense, all zero at birth.
- **Firing:** every neuron's output, live; the three new senses (17, 18, 19) are lit when the brain is reading its own prediction and surprise.
- **Synapses:** `life.weights()` with the ones that have changed in this life marked (`life.changed` of them).
- **Telemetry:** the measured numbers for this run.
