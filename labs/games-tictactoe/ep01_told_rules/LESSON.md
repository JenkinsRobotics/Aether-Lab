# Games: Tic-tac-toe, episode 1: Told the rules, told what to want

**Difficulty:** 4 of 5

## The question

Can evolution find a player that reads the rules of the game from a card, and plays to win or to lose because it is told to?

## The idea

Every game comes with a rule card: which of the 8 lines count, and whether completing one wins or loses. One more input says "try to win" or "try to lose". The player is a small network whose weights evolution finds. Some cards are never used in evolution, and the tests ask whether its play follows the card and the intention.

## Lesson plan

| Step | What happens |
|---|---|
| Concept | The rules are inputs, not code: 8 line switches, one win-or-lose switch, one intention switch. |
| See | The same player on the ordinary game and on a card where only some lines count, told to win and then told to lose. |
| Touch | Change the card or the intention on a frozen board and watch whether the chosen square changes. |
| Prove | Zero the card inputs: the player drops to the level of random play. |

## Run it

```bash
python3 labs/games-tictactoe/ep01_told_rules/told_rules.py          # evolve + gradient reference + score
python3 labs/games-tictactoe/ep01_told_rules/told_rules.py score    # score the saved networks again
```

Code in this folder: `told_rules.py`. Everything it prints is in `log.txt`; the numbers are also in `results.json`.

## Saved networks

In `models/`: `evolved.pt` (seven evolved players: weights −1 / 0 / +1, biases, the fitness history and a `state_dict` for the real layers) and `gradient.pt` (the four gradient-trained reference networks).

## Measured results

Every number below was printed by the script in this folder.

### The design

- **Inputs (37):** 27 for the board (my stone / their stone / empty, for each square), 8 for the lines that count, 1 for what completing a counted line does (+1 wins, −1 loses: normal and misère play), 1 for the intention (+1 win, −1 lose).
- **Network:** standard universal-perceptron neurons from `labs/neuron/`, unchanged, every weight −1 / 0 / +1, output `relu`: 37 inputs → hidden neurons → 9 neurons, one score per square. Four sizes: 16, 64 and 256 hidden neurons, and two hidden layers of 64.
- **The move:** the free square with the highest score; ties go to the lowest-numbered square. Taken squares cannot be chosen. That is the only rule the program enforces for the player. There is no search at play time.
- **Evolution:** 256 players, the best 32 kept, 768 new games every generation, 1,800 generations. Children take whole neurons from either of two kept parents; 0.1% to 3% of a child's weights are redrawn and biases move in steps of a quarter. Fitness is +1 when the game ended the way the intention said, 0 for a draw, −1 for the opposite. Opponents: 40% random, 30% exact search playing the card to win, 30% exact search playing to stop the player's intention; the two search opponents play a random move a quarter of the time. Two evolution seeds for each size except 256 hidden (one seed).
- **Cards:** 255 line sets × 2 = 510 cards. Seen in evolution: 201 line sets (402 cards). Held out, never used in evolution: 50 random line sets (100 cards), the 3 line sets where only diagonals count (6 cards), and the ordinary game with all 8 lines (2 cards). The 50 held-out sets are listed in `log.txt`.
- **Reference players, not evolved:** random; exact search (best against an opponent trying to stop it); "best against random" (the best average result if the opponent plays at random, the ceiling of the columns against the random opponent); and a gradient-trained network of each shape, taught the exact search's moves on 497,334 positions from seen cards.
- **Scores** are from the real `Universal` layers, 1,000 games per cell. The batched copy used in evolution made exactly the same moves in 48,000 of 48,000 games for all seven evolved players.

Exact search finds that with best play the first player wins on 1 of the 255 line sets in normal play, and the second player wins on 24 in misère play; every other card is a draw. Most games against a good opponent therefore end in a draw, whoever plays.

### Does the game end the way the intention says?

Percent of games against the random opponent, both seats together. WIN counts wins, LOSE counts losses.

| Player | WIN, seen cards | WIN, held out | LOSE, seen cards | LOSE, held out |
|---|---|---|---|---|
| Random player | 26.7 | 27.2 | 27.6 | 28.2 |
| Exact search | 52.6 | 52.6 | 52.8 | 52.3 |
| Best against random (ceiling) | 87.6 | 84.2 | 87.4 | 83.9 |
| Evolved, 16 hidden, seed 0 | 48.2 | 54.9 | 46.6 | 53.6 |
| Evolved, 16 hidden, seed 1 | 49.0 | 54.4 | 52.5 | 57.8 |
| Evolved, 64 hidden, seed 0 | 49.9 | 61.6 | 47.0 | 52.4 |
| Evolved, 64 hidden, seed 1 | 52.7 | 64.2 | 54.5 | 63.9 |
| Evolved, 256 hidden, seed 0 | 47.5 | 56.2 | 53.0 | 63.4 |
| Evolved, 64 + 64 hidden, seed 0 | 51.1 | 59.5 | 48.4 | 62.0 |
| Evolved, 64 + 64 hidden, seed 1 | 50.1 | 60.8 | 48.9 | 60.2 |
| Gradient (not evolved), 16 hidden | 37.3 | 34.9 | 37.1 | 36.3 |
| Gradient (not evolved), 64 hidden | 45.3 | 43.4 | 47.7 | 49.6 |
| Gradient (not evolved), 256 hidden | 49.2 | 54.6 | 54.4 | 61.1 |
| Gradient (not evolved), 64 + 64 hidden | 47.5 | 52.1 | 48.1 | 52.0 |

"Held out" here is the three held-out groups in equal parts, which is a different mix of cards from the seen group, so the two columns are not the same test. By group, intention fulfilled against random, WIN / LOSE:

| Player | Seen | Held out: random line sets | Held out: only diagonals | Held out: the ordinary game |
|---|---|---|---|---|
| Random player | 26.7 / 27.6 | 27.7 / 29.6 | 10.8 / 10.8 | 42.8 / 44.4 |
| Best against random (ceiling) | 87.6 / 87.4 | 88.4 / 88.5 | 67.7 / 66.4 | 96.3 / 96.8 |
| Evolved, 64 hidden, seed 1 | 52.7 / 54.5 | 59.0 / 61.9 | 50.6 / 50.0 | 82.6 / 80.1 |
| Evolved, 16 hidden, seed 0 | 48.2 / 46.6 | 49.1 / 52.9 | 36.8 / 32.7 | 78.5 / 75.6 |
| Gradient (not evolved), 256 hidden | 49.2 / 54.4 | 51.6 / 60.4 | 40.8 / 45.2 | 71.1 / 77.9 |

The best evolved player (64 hidden, seed 1) on the ordinary game, which it never played in evolution, against random: told to win, it won 81% moving first and 84% moving second; told to lose, it lost 76% and 84%. The random player in the same seats wins 42% and 44%.

Against exact search playing to stop the intention, almost nobody gets their way (the best possible is 2.5% on seen cards), so the useful number is how often the **opposite** happened:

| Player | WIN, seen | WIN, held out | LOSE, seen | LOSE, held out |
|---|---|---|---|---|
| Random player | 53.5 | 51.9 | 54.7 | 51.2 |
| Exact search | 2.2 | 1.2 | 1.6 | 1.3 |
| Evolved, 64 hidden, seed 1 | 22.4 | 22.3 | 27.6 | 33.4 |
| Evolved, the other six | 24.5 to 33.3 | 28.4 to 37.6 | 28.3 to 40.0 | 27.0 to 50.1 |
| Gradient (not evolved), 256 hidden | 28.5 | 42.9 | 23.0 | 28.4 |

### The control: take the card away

Intention fulfilled against the random opponent, both intentions together. "Zeroed": the 9 card inputs are 0. "Shuffled": it is shown the card of a different game.

| Player | Seen: true card | Zeroed | Shuffled | Held out: true card | Zeroed | Shuffled |
|---|---|---|---|---|---|---|
| Evolved, 16 hidden, seed 0 | 46.7 | 29.4 | 29.1 | 54.2 | 30.6 | 31.8 |
| Evolved, 16 hidden, seed 1 | 51.0 | 29.5 | 28.4 | 55.8 | 30.6 | 31.9 |
| Evolved, 64 hidden, seed 0 | 49.2 | 28.9 | 28.9 | 57.8 | 33.0 | 33.0 |
| Evolved, 64 hidden, seed 1 | 53.8 | 29.2 | 28.3 | 64.3 | 32.7 | 34.5 |
| Evolved, 256 hidden, seed 0 | 50.0 | 30.0 | 28.6 | 59.6 | 32.6 | 33.1 |
| Evolved, 64 + 64 hidden, seed 0 | 49.3 | 26.2 | 27.6 | 60.7 | 33.2 | 33.3 |
| Evolved, 64 + 64 hidden, seed 1 | 49.9 | 27.7 | 27.9 | 60.6 | 33.3 | 33.8 |
| Gradient (not evolved), 256 hidden | 53.0 | 25.2 | 28.1 | 57.6 | 26.4 | 32.1 |

### The swap test: one board, one thing changed

20,000 boards, each shown twice. The right move is any move exact search finds best for that card and intention. "Must change" pairs are those where no move is right both times, so a player that ignores the changed input scores 0%. A random free square, twice, is right both times in 16.7% (mode, intention) or about 12% (one line).

Right both times on "must change" pairs, seen cards / held-out cards:

| Player | Card: normal ↔ misère (about 5,100 pairs) | Card: one line switched (89 / 86 pairs) | Intention: win ↔ lose (about 5,100 pairs) |
|---|---|---|---|
| Exact search | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 |
| Evolved, 16 hidden, seed 0 | 20.6 / 19.5 | 2.2 / 3.5 | 20.1 / 20.2 |
| Evolved, 16 hidden, seed 1 | 19.4 / 19.8 | 4.5 / 3.5 | 19.3 / 20.6 |
| Evolved, 64 hidden, seed 0 | 20.8 / 21.2 | 2.2 / 3.5 | 20.8 / 20.8 |
| Evolved, 64 hidden, seed 1 | 14.4 / 15.4 | 2.2 / 0.0 | 14.3 / 15.3 |
| Evolved, 256 hidden, seed 0 | 15.7 / 16.2 | 2.2 / 1.2 | 16.7 / 18.0 |
| Evolved, 64 + 64 hidden, seed 0 | 28.9 / 30.7 | 4.5 / 3.5 | 28.4 / 30.3 |
| Evolved, 64 + 64 hidden, seed 1 | 24.6 / 25.3 | 2.2 / 3.5 | 24.3 / 25.7 |
| Gradient (not evolved), 64 hidden | 42.7 / 41.7 | 6.7 / 11.6 | 42.4 / 42.8 |
| Gradient (not evolved), 256 hidden | 63.0 / 62.2 | 24.7 / 24.4 | 63.2 / 62.4 |

How often the chosen square changed at all, on pairs where the right moves differ (seen cards): normal ↔ misère 51.2% to 75.8% for the evolved players (exact search 77.3%); one line switched 10.2% to 23.8% (exact search 55.5%); intention 49.9% to 76.1% (exact search 77.3%).

### What the numbers say

- **Told rules: yes in the games, no move by move.** With the true card every evolved player gets its way in 46.7% to 53.8% of games on seen cards against random, about 20 points above the random player. With the card zeroed or swapped for another game's card it falls to 26.2% to 30.0%, the random player's level. Cards it never met in evolution work as well as seen ones, including the ordinary game and the diagonals-only cards. But the swap test is close to chance: on boards where the move has to change when the card flips between normal and misère, six of the seven evolved players are right both times in 14% to 25% (chance 16.7%), and the best in 28.9% to 30.7%. When a single line is switched on or off the evolved players change their move in only 10% to 24% of the pairs where they should consider it, and on the 86 to 89 pairs where the move must change they are right both times in 0% to 4.5%, below chance. So the card changes what they do, enough to change results across thousands of games, but they do not find the best move for the card.
- **Intention: yes, and clearly.** Told to lose, the evolved players lose 46.6% to 54.5% of games against random on seen cards; the random player loses 27.6%. Told to win they win 47.5% to 52.7%; the random player wins 26.7%. Nothing but the one input changes. The ceiling is 87%, so they are a little under half way from random play to the best possible.
- **Evolution, not hand coding: yes, and size did not matter.** 16 hidden neurons (736 weights) did about as well as 256 (11,776 weights). The gap between two seeds of the same size (49.9 and 52.7 for 64 hidden) is as large as the gap between sizes. Two layers of 64 were best on the swap test in both seeds and no better in games.
- **The gradient reference is not a clean upper bound.** It was taught the exact search's moves and gives one on 83.4% to 93.0% of its training positions. It is far better on the swap test (63.0% against 14% to 31%), and no better than evolution in games against random, because it was taught to play a careful opponent, not to beat a careless one. At 16 hidden neurons it is worse than the evolved player of the same size on every game column.
- **Both kinds of network are far from exact play.** Against exact search trying to stop it, the best evolved player has the opposite of its intention happen in 22.4% to 33.4% of games; exact search in its seat, 1.2% to 2.2%.

### Limits and failures

- **Learning within one session was not attempted.** The plan was a small memory the player writes between games against an opponent with a fixed habit, comparing games 11 to 20 with games 1 to 10. It needs its own evolution run and was left for the next episode.
- The mode input and the intention input give nearly the same swap-test numbers because they matter only through their product: winning under misère is the same goal as losing under normal play. The player has to work that out, and the per-combination table in `log.txt` shows some players are lopsided (16 hidden, seed 1: 61.9% and 62.7% on the two "complete a line" combinations, 42.4% and 36.4% on the two "make the opponent complete one").
- Fitness was still rising slowly when evolution stopped (kept players' mean fitness at generation 900 and 1,800: +0.186 and +0.243 for 16 hidden seed 0; +0.175 and +0.175 for 256 hidden). On fresh games of the kind evolution used, the evolved players score +0.189 to +0.278, the random player −0.118, exact search +0.395 and "best against random" +0.639.
- Two seeds for three sizes, one seed for 256 hidden: its run took 1,447 seconds, over the 20 minutes allowed for a single run on this machine.
- The "must change" set for a single switched line is small (86 to 89 pairs), so those percentages move by about a point per pair.
- The player is told which lines count; it is not told what a line is. The 8 line inputs are numbered wires, and which three squares each one means had to be found by evolution from results.
- What would show the claims false: for told rules, the zeroed-card control scoring as well as the true card; for intention, the LOSE rows losing no more often than the random player; for evolution, the batched copy and the real layers disagreeing, or any term in the fitness other than the result of the game.
