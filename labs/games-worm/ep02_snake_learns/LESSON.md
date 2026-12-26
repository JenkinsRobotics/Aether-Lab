# Games: Worm, episode 2: A snake that has to learn while it is alive

**Difficulty:** 4 of 5

## The question

If nothing tells a brain what is good to eat, can it find out for itself during one life, and remember?

## The idea

The snake has a health bar and one goal: live long. Three coloured things can be eaten: one feeds it, one feeds it more, one poisons and paralyses it. The colours are dealt at random every game, so the only way to know is to eat one, feel what it did, and remember that colour for the rest of that life.

## Lesson plan

| Step | What happens |
|---|---|
| Concept | A meaning nobody gave: the snake has to tie a colour to how eating it felt, and keep that. |
| See | The snake's first bites, its health bar, and what it goes for afterwards. |
| Touch | Choose a brain (fixed or plastic, with or without leak), start a game, and swap the colours of food and poison mid-game. |
| Prove | Show that its first meal is a guess and its later meals are not, then show what happens after the swap. |

## Run it

```bash
python3 labs/games-worm/ep02_snake_learns/learns.py score
```

Code in this folder: `learns.py`. `learns.py` with no argument evolves the brains again (about 70 minutes on 5 cores); `score` re-scores the saved ones. Numbers the script prints are saved in `results.json`.

## Saved networks

In `models/`: `champions.pt` (12 evolved brains: fixed or plastic, capacitor or no leak, 3 evolution seeds each).

## Measured results

Every number below was printed by the script in this folder, except the meal counts and the swap-test counts, which were printed by a one-off count on the same saved brains and games.

Episode 1's 19-neuron worm brain on the same 64 × 64 grid, with one goal: live long. Nothing tells it what is good to eat.

- **Body:** health starts at 100 and drops 0.25 a move; at 0 the snake dies. Food fills health to 90, a bonus (there for 70 of every 150 moves) fills it to 110, poison takes 30 and paralyses the snake for 10 moves.
- **Colours are dealt at random each game:** one item is red, one blue, one purple, each humming its own tone. No colour means anything until it has been eaten.
- **Senses, 15 analogue numbers:** one eye looking straight ahead (red / green / blue / white light, dimmer with distance); two ears (loudness of each tone, stronger on the item's side); two whiskers; health, and what the last meal gave or took.
- **Plastic brains** may change sense-to-neuron synapses during life (a decimal amount beside each −1 / 0 / +1 weight, pushed up after a good meal and down after poison). **Fixed brains** cannot.
- **Selected on moves lived only.** Scores are from the real `Universal` neuron on 200 unseen games; the batched copy gave the same life in 200 of 200 games for all twelve brains.

Per game, mean of 200 games (at most 6,000 moves), three evolution seeds:

| Brain | Moves lived | Food per game | Poison share of meals: 1st / 2nd–3rd / later |
|---|---|---|---|
| Hand-written rule, told what each item is | 2,087 | 29.8 | 0% / 1% / 1% |
| Fixed, no leak | 953 / 890 / 838 | 2.5 / 2.3 / 1.7 | 35 / 12 / 2% (seed 0) |
| Plastic, no leak | 772 / 740 / 645 | 1.7 / 1.9 / 0.8 | 32 / 18 / 3% (seed 0) |
| Fixed, capacitor | 406 / 517 / 446 | 0.1 / 0.9 / 0.3 | too few meals |
| Plastic, capacitor | 456 / 464 / 398 | 0.4 / 0.4 / 0.1 | too few meals |

A snake that never eats lives 400 moves.

**The meals behind the percentages** (fixed, no leak, seed 0): first meal 63 poison of 182; second and third 22 of 190; later 8 of 379.

**The swap test.** At move 2,000 food and poison trade colours. Fixed, no leak, seed 0: 29 of 200 snakes were still alive, and of their next 19 meals 18 were the colour that used to be food and is now poison. Plastic, no leak, seed 0: 12 alive, 8 of 8.

- **It learns within one life.** Its first meal is poison about as often as chance (one item in three). After that it goes back to the colour that fed it and almost stops eating poison. Colours are dealt at random each game, so that preference can only have been formed in that life.
- **The memory is in the neurons' activity, not in the synapses.** Fixed brains, which cannot change a weight, learn as well as plastic ones. Plastic brains changed about 1 of their 88 plastic synapses per life. The plastic rule was available and evolution did not use it.
- **It cannot change its mind.** After the swap it keeps eating the old colour: 18 of 19 and 8 of 8 meals were poison.
- **The capacitor (leak) hurt again.** Capacitor brains barely outlive a snake that never eats. This is the second game where no-leak neurons won.
- **It is a poor forager.** With an eye and two ears it finds about 2 meals a game; the hand rule, which is given positions, finds 30. Most of the gap is finding food, not choosing it.
- **What the command neurons follow:** mostly health (correlations up to 0.44) and time since a meal. No single command neuron tracks "which colour is food" (largest 0.14), so that memory is spread across neurons or held in the inter layer, which was not recorded.
- **Limits:** three seeds; 200 generations; the swap test rests on 29 and 12 surviving snakes; "poison share falls" is partly helped by weak snakes dying early, though the swap result cannot be explained that way. Round 2 (spikes against levels, 16 ticks a move) has not been run.
