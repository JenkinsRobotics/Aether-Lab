# Stacks, episode 8: One learning module for every game

**Difficulty:** 4 of 5

## The question

Perceptron episode 10 built a learner that works: a table, a prediction, a surprise, one update rule. Can that same
learner, unchanged in its logic, become one standard part that learns to drive a car and to play tic-tac-toe, and can
it be stacked into levels so that higher levels hold higher-level ideas?

## The idea

Everything the learner meets is described the same way.

- A **cue** is a named line that is on: "red is in front", "the left ray reads short", "the top row is mine, mine, empty".
- An **option** is one thing it could do now, described by the cues that would be on if it did it.
- The **table** holds one number per cue. An option's worth is the sum of its cues' numbers.

Each moment it predicts the worth of every option, picks one, measures the surprise (what happened, plus what it now
expects, minus what it expected a moment ago), and moves the numbers of the cues it recently picked by a rate times the
surprise. That is `module.py`, about 60 lines, standard library only.

**Levels.** A level-2 cue is two level-1 cues on together. A level-3 cue is three. All levels write into the one
table and learn from the one surprise, so a higher level only has to hold what the lower levels get wrong. The cost
of a stack is how many higher cues it has. They can be named by the world (tic-tac-toe names a line of three), or the
module can **grow** them: a cue whose surprise stays high after many uses is joined with the cues picked beside it.

## Run it

```bash
python3 labs/stacks/ep08_learning_module/module.py           # the check against episode 10, a few seconds
python3 labs/stacks/ep08_learning_module/tictactoe.py        # CPU, 4 processes
python3 labs/stacks/ep08_learning_module/drive_learner.py    # CPU, 3 processes, about 25 minutes
python3 labs/stacks/ep08_learning_module/wired.py            # the wired module against the program, seconds
python3 labs/stacks/ep08_learning_module/equivalence.py      # the full proof, CPU, 4 processes, about 15 minutes
python3 labs/stacks/ep08_learning_module/dust.py board random 2    # why one life parts ways (see Part 4)
```

Everything printed is in `ttt_log.txt`, `drive_log.txt` and `wired_log.txt`; the numbers are in `results.json` and
`wired_results.json`.

## Part 1. It is still episode 10's learner

With two options per moment ("leave" with no cues, "take" with the one cue of the thing in front), the standard module
was run on episode 10's own lives beside episode 10's learner.

| Task | Choices the same | Largest difference between the two tables |
|---|---|---|
| T1 learn | 6000 of 6000 | 0 |
| T2 away and back | 14000 of 14000 | 0 |
| T3 worths dealt again | 12000 of 12000 | 0 |
| T4 goal flips | 8000 of 8000 | 0 |
| T5 corridor | 1200 of 1200 | 0 |
| All | 41200 of 41200 | 0 |

## Part 2. Driving (the car and roads of Games: Drive, level 2)

Five steering commands. Level-1 cues: each of the 6 senses read through 7 overlapping bins. Outcome each step: minus
the distance from the centre; leaving the road costs 10 once. The table starts empty. A life is 200 roads. Then
learning and curiosity are switched off and it drives the 200 test roads every brain of Games: Drive was scored on.

| Driver | Roads completed | Off centre (m) | Steering change | Table entries |
|---|---|---|---|---|
| Level 1 only (3 lives) | 100.0%, 100.0%, 98.5% | 0.050, 0.086, 0.107 | 0.706, 0.937, 0.433 | 208 to 210 |
| Grows pairs (3 lives) | 100.0%, 100.0%, 99.5% | 0.060, 0.062, 0.061 | 0.232, 0.681, 0.672 | 1506 to 1781 |
| All pairs named (3 lives) | 100.0%, 100.0%, 100.0% | 0.058, 0.098, 0.062 | 0.540, 0.894, 0.465 | 2334 to 2619 |
| Empty table (control) | 0.0% (39.8 m) | 1.201 | 0.000 | 0 |
| Hand-written rule (KP 4.0), run here | 100.0% | 0.018 | 0.011 | - |

How fast it learned, during the life with curiosity on (mean of 3 lives): share of roads driven to the 400 m cap.

| Arm | Roads 1-10 | 11-25 | 26-50 | 51-100 | 101-200 |
|---|---|---|---|---|---|
| Level 1 only | 20.0% | 75.6% | 90.7% | 98.7% | 98.0% |
| Grows pairs | 10.0% | 84.4% | 98.7% | 100.0% | 100.0% |
| All pairs named | 30.0% | 95.6% | 98.7% | 99.3% | 98.0% |

With sensor noise 0.05 on every sense: all pairs completes 99.0%, 96.5%, 97.5%; level 1 only 97.5%, 100.0%, 2.0%;
grows pairs 87.5%, 85.5%, 9.0%; the hand rule 99.5%.

**What it shows**

- **It learns to drive within one life.** From an empty table it finishes nearly every unseen road after about 50
  practice roads. In Games: Drive each evolved brain came from 100 generations of 128 brains on 8 roads each, which
  is 102,400 drives.
- **It is not a good driver yet.** It sits 0.05 to 0.11 m off centre against the hand rule's 0.018 m, and it steers
  far more roughly (0.2 to 0.9 against 0.011). Nothing in its outcome asks for smooth steering.
- **The second level made learning steadier, not more accurate.** Growing pairs gave three lives within 0.060 to
  0.062 m where level 1 alone ranged from 0.050 to 0.107. Naming every pair held up best under sensor noise.
  The cost is 7 to 12 times the table and 6 to 8 times the entries changed per step (79 against 508 to 658).
- One life of "level 1 only" and one of "grows pairs" fell apart under sensor noise (2.0% and 9.0%).

## Part 3. Tic-tac-toe

The module is told only which squares it may take. Each option is the board after taking a square, seen from its own
side (mine / theirs), so it plays first or second with one table. Outcome: +1 win, −1 loss, 0 draw, at the end.
A life is 20,000 games against one opponent; then learning and curiosity are off for 2,000 test games against the
random player and 2,000 against the perfect player. Mean of 3 lives.

Levels: **cells** (27 cues), **lines** (a row, column or diagonal with its three contents, 216 cues), **board** (the
whole board, up to 5,478). Two arms are given cells only and grow their own higher cues.

Losses in the test games, random player / perfect player (against the perfect player the best possible is 0% lost):

| Levels | Entries | Learned v random | Learned v perfect | Learned v both | Learned v itself |
|---|---|---|---|---|---|
| Cells | 27 | 31.1 / 84.9 | 39.1 / 71.9 | 45.0 / 77.4 | 41.0 / 83.1 |
| Lines | 200 to 208 | 9.3 / 63.4 | 1.3 / 1.1 | 4.8 / 43.3 | 1.3 / 18.4 |
| Board | 2685 to 4755 | 4.3 / 64.3 | 9.6 / 0.3 | 3.3 / 11.0 | 0.7 / 5.9 |
| Cells + lines | 227 to 235 | 7.5 / 59.5 | 0.5 / 4.3 | 2.2 / 24.0 | 1.2 / 15.1 |
| Cells + lines + board | 2395 to 4716 | 5.5 / 70.6 | 0.5 / 2.6 | 1.6 / 14.7 | 0.5 / 5.7 |
| Cells, grows its own pairs | 43 to 351 | 28.4 / 95.3 | 35.7 / 69.9 | 11.8 / 37.4 | 28.2 / 95.6 |
| Cells, grows to triples | 102 to 2611 | 5.4 / 60.2 | 30.0 / 52.8 | 2.6 / 17.1 | 3.0 / 31.1 |
| Empty table (plays at random) | 0 | 40.6 / 94.2 | | | |

**Goal flip.** The table learned against the random player, untouched, told to get the least (goal −1), then lost to
the random player 65.2% (lines), 74.4% (board), 74.6% (cells + lines) and 77.3% (grows to triples) of games. Trying
to win, the same tables lost 9.3%, 4.3%, 7.5% and 5.4%. The intention is one number; nothing was relearned.

**What it shows**

- **It learns the game.** Taught by the perfect player, the line-level table loses 1.1% of games to it with 200
  entries; the whole-board table loses 0.3% with 2,685. The middle level gets nearly the same play from about a
  thirteenth of the memory.
- **The cell level alone cannot play.** 27 numbers do not hold "two in a row". This is the context problem: a
  square's worth depends on the squares beside it.
- **Given only cells, the module can build the missing level itself.** Growing to triples, with no lines named,
  it loses 5.4% to the random player after learning against it (lines told: 9.3%, whole board: 4.3%). It pays for it:
  about 2,600 grown cues and 739 entries changed per game against 49 for the named lines.
- **Growing only pairs fails here**, and growing to triples fails when the only teacher is the perfect player (it made
  75 cues and lost 52.8%): the growth rule was hardly triggered. A likely reason, not checked: losing to a perfect
  player is predictable, so surprise stays low. That is a flaw in the rule, not in the game.
- **Who it learns from matters more than the levels.** Every table that learned only from the random player loses
  about 60% or more to the perfect one. Playing itself, the whole-board tables lose 5.9% and 5.7%.
- **The goal flip is real but partial.** Told to lose, it loses about three games in four, not all of them.

## Part 4. The module, wired from neurons

`wired.py` rebuilds the module from the real Universal neuron on `Board`s, every wire −1 or +1, the way Perceptron
episode 10 wired its learner. The parts:

| Program line | Wiring |
|---|---|
| one number per cue | one learned amount per cue beside a +1 wire; every option that shows the cue uses the same amount |
| worth of each option | a pair of level neurons (positive part, negative part); all options run side by side through it |
| pick the best, first wins a tie | **the comparator**, a knockout tournament: neighbouring options meet, winners meet again. Each match has a neuron for "left won" (a tie goes to the earlier option) and passes the winner's value up on a pair of level neurons; "pick k" is an AND of the matches on k's way up, under the goal in force. Exactly one option wins, so exactly one pick fires |
| worth of what it picked | "took" neurons pass the picked option's cue strengths; the same synapses read them |
| surprise | as episode 10: "better" and "worse" from outcome, GAMMA × now, and the last moment's value on a one-tick wire |
| the trace | one trace neuron per cue, its own output on a one-tick wire (scale FADE × GAMMA); 8 "end" lines clear it |
| a grown cue | an AND neuron on its members' lines |
| change the table | **the synapse rule**, episode 10's one added mechanism, here divided by the summed squared strength of the last pick |
| which cues to grow | **the growth rule**, the same code as the program: it adds AND neurons, it never makes a choice |

One change to the program made this possible: it used to drop a trace once it fell below one millionth, which a
neuron cannot do. It now keeps every trace. That changed nothing in tic-tac-toe (games end before a trace gets that
small) and nothing in Drive's results; only the count of entries changed per step went up. Every number in Parts 1
to 3 is from the program after this change.

**The proof.** The program and the wiring were each run through the same lives from the same seeds, and every choice
compared.

| Lives | Choices the same | Lives that part ways | Largest table difference |
|---|---|---|---|
| Perceptron episode 10, 5 tasks, 100 lives | 41,200 of 41,200 | 0 | 8.8e-13 |
| Tic-tac-toe, 7 level arms × 2 teachers × 3 lives = 42 lives, 1,000 games + 400 test games each | every choice, in 39 of 42 lives | 3 | 9.7e-13 where they agree |
| Drive, "level 1 only" and "all pairs", 3 lives each, 20 roads | 29,526 of 29,526 | 0 | 3.0e-12 |

The three lives that part ways all learn the whole board as one cue. Each time, two options were truly tied: an
entry that should be exactly 0 held a leftover of about 1e-16 in the program and about 1e-13 in the neurons, and the
choice went to whichever leftover was larger. `dust.py` measures it: at each of the three moments, in the program
itself, the two options differed by 5.6e-17. After that the two play different games, both still valid players.
(With the first, pairwise comparator the same three lives parted, two of them at other moments, also at gaps of
1.1e-16 or less.)

So: **the wired module is the program**, to the rounding of floating-point numbers. A choice that rests on a
difference of about a millionth of a millionth can go either way.

**What it costs**, counted from the boards (`wired_log.txt`, part D). Per option row (value, took and now, 18 cue
slots): 22 neurons / 108 wires. Per cue: one trace neuron, 10 wires. The comparator:

| Options | Tournament (used): neurons / wires / boards in a row | Pairwise (first version): neurons / wires / boards |
|---|---|---|
| 2 | 10 / 26 / 4 | 14 / 30 / 5 |
| 5 (Drive) | 49 / 172 / 8 | 125 / 300 / 5 |
| 9 (tic-tac-toe, first move) | 101 / 372 / 10 | 441 / 1,080 / 5 |
| 16 | 192 / 718 / 10 | 1,456 / 3,600 / 5 |
| 64 | 816 / 3,278 / 14 | 24,256 / 60,480 / 5 |

The pairwise comparator compared every pair (grows with K × K). The tournament grows with K (about 12 neurons per
option); its wires grow a little faster (each "pick" reads one line per round, so K × log K), and it takes more
boards one after another (two per round). The proof above was rerun with it: every life that matched before still
matches in every choice, and the same 3 part ways at dust ties.

Two things the tournament taught, both measured (`wired.py`'s `comparator_check`, 3,000 random choices, K = 1 to 9):

- **The neuron is not perfectly instant.** The Universal neuron adapts: its threshold rises by beta × a running sum of
  its output that fades about 1.6% a tick, and beta's smallest setting is 9.4e-14, not 0. Curiosity forces a pick
  with a noise of 1,000,000, which leaves about 1.4e-9 on the threshold for hundreds of ticks, enough to break the
  next moments' exact ties. A quiet tick does not clear it. Both comparators are now set back to rest before each
  choice. With that, both miss the same 4 of 3,000: ties at 1.1e-16.
- **Carried values round with their size.** The winner's value goes up the tournament through level neurons; at a
  million that rounds by about 1e-10. Two options tied at about a million can be split the wrong way (the first
  version never carried a value). The worlds never do this: curiosity gives the big noise to one option only.

## What is not done

- **Drive's "grows pairs" arm is not wired.** Its cues are graded (a sense between two bins), and an AND neuron
  equals the program's product only for 0 / 1 cues. `wired.py` refuses it rather than approximate.
- The table, the comparator's size, and the growth rule are outside what evolution or the neurons choose: they are
  designed, as episode 10's synapse rule was. So is the comparator's rest before each choice.
- Three lives per row. Differences between rows smaller than the spread between lives are not findings.
- The module is not connected to the worm, and nothing here is in the app yet.
