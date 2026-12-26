# Video script plan: Games: Tic-tac-toe, episode 1: Told the rules, told what to want

A plan for the episode, not a word-for-word script. Every number spoken on screen comes from `LESSON.md`.

| Beat | On screen | What is said |
|---|---|---|
| 1. Hook | The same player, same opening, first told "win", then told "lose": it throws the second game | Nobody wrote how to do either. One input changed. |
| 2. Where we are | The series map with this episode lit | The worm brains were given senses made for their game. This player is given the rules themselves, as inputs. |
| 3. The idea | The rule card: 8 line switches, a win-or-lose switch, and the intention switch | The rules are told, not coded. Some cards are locked away and never used in evolution, including the ordinary game. |
| 4. Build it | 37 inputs, the hidden neurons, 9 scores, the weights shown as −1 / 0 / +1 | The move is the free square with the highest score. No search. Evolution is told only who won. |
| 5. Watch it | Games on a held-out card, with the card and intention beside the board | Say what to look for: does it go for lines that count and ignore lines that do not? |
| 6. Try to break it | Zero the card inputs; then flip one line switch on a frozen board | Zeroing the card drops it to random play. Flipping one line usually does not change its move, and that is the failure. |
| 7. The measurement | The intention table, the control table and the swap-test table from `LESSON.md` | Told to lose, it loses about twice as often as a random player. Without the card it is a random player. On the swap test it is near chance. Read all three. |
| 8. What it does not show | The limits listed in `LESSON.md` | It is under half way to the best possible, 16 neurons did as well as 256, and it does not learn during a session. |
| 9. Next | The next episode's question | Can it remember an opponent's habit from one game to the next? |

## Panels to have open

- **Workspace:** the board, the rule card and the intention switch.
- **Firing:** the hidden neurons and the 9 move scores, live.
- **Telemetry:** wins, draws and losses for this card and intention.
