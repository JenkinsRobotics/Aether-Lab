# Series: Stacks

Episode 1 is built and measured (it also ran the first part of episode 2). Episodes 2 to 7 are planned. Episode 8 (the learning module) is built, wired and proven.

This series builds a brain out of standard parts. A **stack** is a prewired column in which every section uses the
kind of neuron that has measured best for that section's job (the catalogue is `../NEURONS.md`). Stacks are placed
side by side to make a **region**; regions are joined to make a **brain**. Perceptron and Bio-Perceptron test single
neurons and small modules, and the Games series use them; this series tests whether standard parts can be stacked
into something larger without redesigning it each time.

## One stack

| Section | Job | Neuron | Is that choice measured? |
|---|---|---|---|
| 1. Sensor | take in signals over time | liquid, hybrid or capacitor arms | no - Perceptron ep. 9 and Games: Drive are testing it |
| 2. Pattern | recognise what is there | BitNet-style, no leak | yes |
| 3. Memory | hold what matters | one-shot slots for a life; a capacitor loop for moments | yes |
| 4. Decision | choose | no-leak neurons with a loop | yes |
| 5. Output | say it | three-level or step, one neuron per value | yes |

Every stack has the same plugs: senses in, an answer out, and a side connection to its neighbours.

## Episodes

Each episode gets its own experiment, lesson plan and script plan, and is scored with the same scorecard as the
games: learns, remembers, improves within a life, goal follows need, individuality.

| # | Episode | Question | Difficulty | Status and headline measured result |
|---|---|---|---|---|
| 1 | [One stack](ep01_one_stack/LESSON.md) | Does one prewired stack match or beat a flat brain with the same number of neurons, on a game that already works? | 2 of 5 | **Built.** No: at 4 ticks a move the 27-neuron stack never learned to eat (363 to 446 moves lived over nine brains; the flat 27-neuron brain 1,550 to 1,846, all three seeds), and its training curves were flat, not climbing. A side-check at 8 ticks a move got the same stack eating in two of three seeds (1,470 and 1,342 moves): a sense needs one tick per section, so the stack was starved of time, and it still did not beat the flat brain. |
| 2 | The right neuron in each section | Swap one section's neuron at a time: does the stack's score move the way the catalogue says it should? | 3 of 5 | Planned. Episode 1 ran the sensor swap (no-leak / capacitor / learned-decay arms) at 4 ticks: none learned to eat, so the kinds could not be ranked. It has to be run again at a clock where the stack works (8 ticks or more). |
| 3 | Stacking | Two stacks, then four, then eight: does more of the same part add ability, or only more wiring to search? | 3 of 5 | Planned. |
| 4 | A region | Many copies of one stack, each watching its own patch of one sense | 4 of 5 | Planned. |
| 5 | Two regions | Seeing and hearing as separate regions, joined, on a game that needs both | 4 of 5 | Planned. |
| 6 | Keeping regions in step | Does a timing signal between regions (the spiking membrane, or a capacitor with the "empty" reset) help them work together? | 5 of 5 | Planned. |
| 7 | A brain | Sensor regions, a memory region, a decision region and a motor region, in a game no single stack can play | 5 of 5 | Planned. |

## Rules for this series

- A neuron type goes into a section only once an episode has measured it best there. A choice that is still a guess
  is marked as a guess in the lesson.
- Every stacked brain is compared with a flat brain of the same neuron count, and with the same search budget.
- A larger brain that scores worse is reported as "worse" or "not searched long enough", whichever the training
  curve shows.
| 8 | [One learning module for every game](ep08_learning_module/LESSON.md) | Can Perceptron episode 10's learner become one standard part that learns to drive and to play tic-tac-toe, stacked into levels? | 4 of 5 | **Built and wired.** The wired module (real neurons, −1 / +1 wires, one synapse rule) makes the program's choices in 100 of 100 episode-10 lives, all 6 Drive lives and 39 of 42 tic-tac-toe lives; the other 3 part ways at true ties decided by rounding dust (1e-16). Its comparator is a knockout tournament (101 neurons for 9 options, was 441; grows with the number of options, not its square). The module equals episode 10's learner on 41,200 of 41,200 choices. Drive: from an empty table it completes 98.5 to 100% of the 200 test roads after a life of 200 roads, 0.05 to 0.11 m off centre (hand rule 0.018 m) and far rougher on the wheel. Tic-tac-toe: taught by the perfect player, a line-level table of 200 entries loses 1.1% of games to it (whole board, 2,685 entries: 0.3%); given only cells it can grow its own triples and lose 5.4% to the random player. Told to lose, the same table loses about three games in four. |
