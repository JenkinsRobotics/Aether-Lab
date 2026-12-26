# Series: Building the Omni Brain

Planned. Nothing here is built yet.

This series sits between the neuron series (Perceptron, Bio-Perceptron, Stacks, Games) and *Growing Up*. Each episode
adds one segment of `UniversalOmniBrain` (developed in `../Neural Networks Playground/Universal Networks`) and proves
it with a **classic test that scientists give to monkeys, rats, pigeons, crows and other animals**. The point is to
show real cognitive ability, part by part, *before* the brain gets its long human-style training in *Growing Up*.

## Rules for this series

- **The test apparatus may be hand-written; the brain's answers may not.** The maze, the levers, the cups and the
  reward are the world. The brain gets only senses (and organs such as an inner ear) and learns what to do. No
  if-rules, searches or lookup tables in its decisions.
- **Run like the animal study.** Same trial structure, same chance level, same pass rule as the published task, with
  the animal's result quoted next to ours where the study gives one.
- **Two baselines every time.** Chance, and a plain network of the same size without the new segment, so each segment
  has to earn its place.
- **One brain, growing.** Each episode starts from the last episode's saved brain and re-runs the earlier tests, so
  forgetting shows up as a number.
- **No number is written by hand**, as in every Lab series.

## Episodes

| # | Segment added | Classic test (who it is given to) | What it shows | Difficulty | Status |
|---|---|---|---|---|---|
| 1 | One learning region | Pavlovian conditioning and extinction (dogs); Skinner box lever pressing (rats, pigeons) | learning what predicts reward, and unlearning it | 1 of 5 | Planned |
| 2 | Executive (decides, can switch) | Reversal learning: the rewarded choice swaps without warning (monkeys, rats) | flexibility, not just habit | 2 of 5 | Planned |
| 3 | Working memory | Delayed match-to-sample: see a picture, wait, pick the same one (monkeys) | holding something in mind over a delay | 2 of 5 | Planned |
| 4 | Vision region + concept memory | Same / different and the oddity task (pigeons, monkeys) | abstract concepts, not just pictures | 3 of 5 | Planned |
| 5 | Number sense | Pick the bigger set of dots; numeral order memory, the chimpanzee "Ayumu" task | quantity and order | 3 of 5 | Planned |
| 6 | Relational memory | Transitive inference: learn A > B, B > C, ... then answer B or D never seen together (monkeys, pigeons) | reasoning beyond what was taught | 3 of 5 | Planned |
| 7 | Memory across problems | Learning sets, Harlow's "learning to learn" (monkeys) | getting faster at each new problem | 3 of 5 | Planned |
| 8 | Space-time region | Radial arm maze and Morris water maze (rats) | where am I, where have I been | 4 of 5 | Planned |
| 9 | Mental map + learned planner | Tolman's latent learning and detour mazes (rats) | a map built while exploring, used to take shortcuts | 4 of 5 | Planned |
| 10 | Impulse control with needs | Go / no-go; waiting for a bigger reward, the delayed-gratification token test (chimpanzees) | self-control | 3 of 5 | Planned |
| 11 | Object memory | Object permanence and invisible displacement, the A-not-B task (apes, dogs, crows) | things exist when hidden, and moved while hidden | 4 of 5 | Planned |
| 12 | Physical reasoning | Trap-tube and Aesop's fable (drop stones to raise the water), (crows, apes) | cause and effect | 5 of 5 | Planned |
| 13 | Motor region + planner | String pulling and simple tool use (birds, apes) | using one thing to get another | 5 of 5 | Planned |
| 14 | Voice box + ear | Songbird song learning: hear a tutor's song, babble, then match it from memory (zebra finches) | vocal learning, the bridge to speech in *Growing Up* | 5 of 5 | Planned |
| 15 | Self model | Mirror mark test (apes, elephants, magpies) | knowing the body in the mirror is its own | 5 of 5 | Planned |

Already tried in the Playground and to be redone here under these rules: Tolman detour maze and go / no-go forager
(course 7), mental map and learned planner (Emergence demos 20 and 27), space-time region (Emergence demo 28).

When the brain has every segment and passes these tests, it moves to *Growing Up* (`../growing-up/SERIES.md`),
where it is trained like a human child.

Episodes load the Omni Brain framework from `../framework/` (a checked copy of the Playground's
`universal_networks`; `python3 labs/framework/sync.py --check`) with `import framework_path`.
