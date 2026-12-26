# Games: Drive, episode 2: Curves

**Difficulty:** 3 of 5

## The question

The road bends. Which neuron body follows it best, and which still drives when the sensors are noisy or the car goes at a speed the brain never practised?

## The idea

The same 19-neuron worm layout and the same five neuron bodies as episode 1, evolved again on gently curving roads at 10 m/s with clean sensors. Then each brain is tested on things it never met: noise on every sense, and the same roads at 5, 7.5, 15 and 20 m/s. A change of speed is a change of time scale: the brain still ticks 4 times per 0.1 s, but the road goes by slower or faster. That is the test liquid neurons are known for.

## Lesson plan

| Step | What happens |
|---|---|
| Concept | A brain tuned at one speed has its timing built in. A different speed asks whether that timing was needed or was in the way. |
| See | The car from above on a curving road with its five rays, every neuron's output and the steering command live beside it. |
| Touch | Add sensor noise; change the car's speed to one the brain never drove at; switch between the bodies. |
| Prove | Read the share of roads completed at 15 and 20 m/s for each body. |

## Run it

```bash
python3 labs/games-drive/ep02_curves/run.py
```

Code: `run.py` in this folder runs level 2 of `../drive.py`, which holds the game, the brains and the scoring for every level. Numbers the script prints are saved in `results.json`; the printed output of the run is in `log.txt`.

## Saved networks

In `models/`: `champions.pt` (the champion of every body and evolution seed).

## The game

Everything as in episode 1 (6 m road, 10 m/s, 0.1 s steps, 5 analogue distance rays and the steering angle, 4 neuron ticks per step, steering command = the motor neuron's −1 / 0 / +1 output averaged over the 4 ticks, 400 m cap, start up to 1.5 m off centre and up to 0.15 rad off heading), except the road:

- **Road:** the centre line is the sum of 2 sine waves, each with a random largest slope between 0.08 and 0.20, a random wavelength between 80 and 200 m and a random phase. The tightest bend possible is a 32 m radius; the car can turn on 12.5 m. The 6 m width is measured across the y axis, not square to the road.
- **Speed test:** the steering angle still changes by at most 2.5 per second and the brain still ticks 4 times per 0.1 s, so at 20 m/s the car covers twice the road per tick and per unit of steering movement. The cap is 400 m at every speed (399.8 m at 7.5 m/s and 400.5 m at 15 m/s, because a run is a whole number of steps).

## The five bodies

An **arm** is a capacitor on a neuron's input: a fading copy of the weighted input. Each tick the arm keeps a share `d` of what it held and takes in a share `1 − d` of the new input. An arm with `d = 0` is the input itself; an arm with a time constant of 8 ticks is the input smoothed over about 8 ticks (2 steps of the car). A neuron with 3 arms has 3 weights on every connection, one per arm, each −1 / 0 / +1, and adds the arms up. So it can listen to a sense now, to its recent average, or to the difference between the two (+1 on the instant arm and −1 on a slow arm is "how fast is this changing").

| Body | What a neuron has |
|---|---|
| no leak | charge = this tick's sum |
| capacitor | a leak on its charge, chosen by evolution per neuron from 0.05, 1, 2, 4, 8 ticks |
| capacitor arms (a control) | capacitor + 3 arms with fixed time constants 0, 8, 64 ticks |
| liquid | capacitor + the same 3 arms + the neuron's `liquid` knob |
| liquid arms | capacitor + 4 arms (0, 2, 8, 32 ticks at birth) + the `liquid` knob |

**What `liquid=True` computes in `universal_neuron.py`.** It adds one number per arm (`dlogit`). The decay used for the arms on the neuron's inputs (`d_in`) becomes `sigmoid(dlogit)` for every arm whose built-in time constant is not 0; the instant arm stays instant. Nothing else changes. In plain words: how fast each input capacitor fades stops being a fixed constant and becomes a number that is found (here by evolution) along with the weights. Three things follow from the code and are easy to miss:

- With no arms (`taus=(0,)`) the knob does nothing, which is why the liquid bodies here have arms.
- There is one decay per arm for the whole layer, shared by all 19 neurons, not one per neuron or per connection. The 3-arm liquid body has 2 such numbers, the 4-arm one has 3.
- Only the arms on the layer's inputs (the senses) get it. The arms on the neurons' own outputs keep their fixed time constants. In the worm layout only the 12 inter neurons read senses, so the learned decays act there only.

**How this is and is not the paper's liquid neuron.** In the liquid time-constant neuron of "Neural circuit policies" the time constant of a neuron moves from moment to moment with its input: a strong input makes the neuron faster. Here the time constant is found once and then stays fixed while the car drives; it never follows the input. What the two share is only that the time constant is fitted rather than set by hand. This episode therefore tests "learned fixed time constants on the sense arms", not an input-dependent time constant.

## Measured results

Every number below was printed by the script in this folder.

- **Learned, not wired:** as in episode 1: 128 brains per generation, the best 16 kept and mutated, 8 new roads every generation, 100 generations, no sensor noise, 10 m/s only, 3 evolution seeds per body. Score on a road = the sum over the steps on the road of (1 − offset / 3 m), divided by 400. Steering smoothness is not part of the score.
- **Scores are from the real `Universal` neuron** on 200 roads the evolution never saw. The batched copy used by evolution drove the same distance as the real neuron on 200 of 200 roads for all 15 brains, with the same mean offset to 1 mm on 200 of 200. Tick by tick on random senses, the largest difference in any neuron's charge was 2.1e-14 and 0 of 182400 outputs differed, for each body.
- **Hand rule:** steer = −KP × ((left 30° + left 60° rays) − (right 30° + right 60° rays)), clipped to −1 … +1. KP = 4.0 was the best of a printed sweep of six values on 200 roads used for nothing else.

### The level as evolved: 10 m/s, no noise

"Steer change" is the mean absolute change of the steering command per step.

| Brain | Evo seed | Distance (m) | Completed | Offset from centre (m) | Steer change | Links |
|---|---|---|---|---|---|---|
| Hand rule (KP 4.0) | - | 400.0 | 100.0% | 0.018 | 0.011 | - |
| no leak | 0 | 400.0 | 100.0% | 0.063 | 0.301 | 120 |
| no leak | 1 | 400.0 | 100.0% | 0.040 | 0.194 | 117 |
| no leak | 2 | 400.0 | 100.0% | 0.047 | 0.216 | 117 |
| capacitor | 0 | 400.0 | 100.0% | 0.059 | 0.341 | 120 |
| capacitor | 1 | 400.0 | 100.0% | 0.059 | 0.348 | 117 |
| capacitor | 2 | 400.0 | 100.0% | 0.050 | 0.142 | 122 |
| capacitor arms | 0 | 400.0 | 100.0% | 0.162 | 0.386 | 369 |
| capacitor arms | 1 | 400.0 | 100.0% | 0.134 | 0.356 | 372 |
| capacitor arms | 2 | 400.0 | 100.0% | 0.138 | 0.485 | 371 |
| liquid | 0 | 400.0 | 100.0% | 0.140 | 0.502 | 378 |
| liquid | 1 | 400.0 | 100.0% | 0.076 | 0.533 | 376 |
| liquid | 2 | 400.0 | 100.0% | 0.171 | 0.608 | 376 |
| liquid arms | 0 | 400.0 | 100.0% | 0.103 | 0.687 | 482 |
| liquid arms | 1 | 400.0 | 100.0% | 0.150 | 0.591 | 495 |
| liquid arms | 2 | 398.1 | 99.5% | 0.165 | 0.442 | 490 |


Mean of the 3 evolution seeds:

| Brain | Distance (m) | Completed | Offset (m) | Steer change |
|---|---|---|---|---|
| no leak | 400.0 | 100.0% | 0.050 | 0.237 |
| capacitor | 400.0 | 100.0% | 0.056 | 0.277 |
| capacitor arms | 400.0 | 100.0% | 0.145 | 0.409 |
| liquid | 400.0 | 100.0% | 0.129 | 0.547 |
| liquid arms | 399.4 | 99.8% | 0.139 | 0.573 |


### Sensor noise the brains never met

Noise is added to every sense, a new draw every step (the rays report between 0.2 and 1). Each cell: distance, roads completed, offset from the centre.

| Brain | Noise 0.0 | Noise 0.05 | Noise 0.1 |
|---|---|---|---|
| Hand rule (KP 4.0) | 400.0 m, 100.0%, 0.02 m | 399.5 m, 99.5%, 0.28 m | 234.9 m, 26.0%, 0.91 m |
| no leak (mean of 3 seeds) | 400.0 m, 100.0%, 0.05 m | 399.4 m, 99.8%, 0.24 m | 389.5 m, 95.0%, 0.50 m |
| capacitor (mean of 3 seeds) | 400.0 m, 100.0%, 0.06 m | 400.0 m, 100.0%, 0.24 m | 395.6 m, 97.7%, 0.43 m |
| capacitor arms (mean of 3 seeds) | 400.0 m, 100.0%, 0.14 m | 399.4 m, 99.8%, 0.24 m | 394.7 m, 97.0%, 0.41 m |
| liquid (mean of 3 seeds) | 400.0 m, 100.0%, 0.13 m | 400.0 m, 100.0%, 0.24 m | 400.0 m, 100.0%, 0.39 m |
| liquid arms (mean of 3 seeds) | 399.4 m, 99.8%, 0.14 m | 399.4 m, 99.8%, 0.26 m | 390.7 m, 95.8%, 0.46 m |


Roads completed, per evolution seed:

| Brain | Seed | 0.0 | 0.05 | 0.1 |
|---|---|---|---|---|
| no leak | 0 | 100.0% | 99.5% | 85.0% |
| no leak | 1 | 100.0% | 100.0% | 100.0% |
| no leak | 2 | 100.0% | 100.0% | 100.0% |
| capacitor | 0 | 100.0% | 100.0% | 94.5% |
| capacitor | 1 | 100.0% | 100.0% | 99.5% |
| capacitor | 2 | 100.0% | 100.0% | 99.0% |
| capacitor arms | 0 | 100.0% | 100.0% | 94.5% |
| capacitor arms | 1 | 100.0% | 99.5% | 100.0% |
| capacitor arms | 2 | 100.0% | 100.0% | 96.5% |
| liquid | 0 | 100.0% | 100.0% | 100.0% |
| liquid | 1 | 100.0% | 100.0% | 100.0% |
| liquid | 2 | 100.0% | 100.0% | 100.0% |
| liquid arms | 0 | 100.0% | 100.0% | 95.5% |
| liquid arms | 1 | 100.0% | 100.0% | 97.0% |
| liquid arms | 2 | 99.5% | 99.5% | 95.0% |


### Speeds the brains never drove at

Evolved at 10 m/s only. Each cell: distance, roads completed, offset from the centre.

| Brain | 5.0 m/s | 7.5 m/s | 10.0 m/s | 15.0 m/s | 20.0 m/s |
|---|---|---|---|---|---|
| Hand rule (KP 4.0) | 400.0 m, 100.0%, 0.02 m | 399.8 m, 100.0%, 0.02 m | 400.0 m, 100.0%, 0.02 m | 262.3 m, 61.0%, 0.09 m | 184.8 m, 41.0%, 0.12 m |
| no leak (mean of 3 seeds) | 400.0 m, 100.0%, 0.05 m | 399.8 m, 100.0%, 0.05 m | 400.0 m, 100.0%, 0.05 m | 400.5 m, 100.0%, 0.12 m | 365.1 m, 85.0%, 0.41 m |
| capacitor (mean of 3 seeds) | 400.0 m, 100.0%, 0.06 m | 399.8 m, 100.0%, 0.05 m | 400.0 m, 100.0%, 0.06 m | 396.0 m, 98.5%, 0.17 m | 199.1 m, 23.7%, 0.62 m |
| capacitor arms (mean of 3 seeds) | 400.0 m, 100.0%, 0.11 m | 399.8 m, 100.0%, 0.12 m | 400.0 m, 100.0%, 0.14 m | 232.7 m, 45.2%, 0.43 m | 50.1 m, 0.0%, 0.83 m |
| liquid (mean of 3 seeds) | 400.0 m, 100.0%, 0.09 m | 399.8 m, 100.0%, 0.10 m | 400.0 m, 100.0%, 0.13 m | 364.1 m, 84.8%, 0.34 m | 142.9 m, 11.5%, 0.79 m |
| liquid arms (mean of 3 seeds) | 400.0 m, 100.0%, 0.11 m | 399.8 m, 100.0%, 0.11 m | 399.4 m, 99.8%, 0.14 m | 178.4 m, 26.8%, 0.62 m | 33.7 m, 0.0%, 1.02 m |


Roads completed, per evolution seed:

| Brain | Seed | 5.0 | 7.5 | 10.0 | 15.0 | 20.0 |
|---|---|---|---|---|---|---|
| no leak | 0 | 100.0% | 100.0% | 100.0% | 100.0% | 57.5% |
| no leak | 1 | 100.0% | 100.0% | 100.0% | 100.0% | 99.0% |
| no leak | 2 | 100.0% | 100.0% | 100.0% | 100.0% | 98.5% |
| capacitor | 0 | 100.0% | 100.0% | 100.0% | 96.0% | 1.5% |
| capacitor | 1 | 100.0% | 100.0% | 100.0% | 100.0% | 19.0% |
| capacitor | 2 | 100.0% | 100.0% | 100.0% | 99.5% | 50.5% |
| capacitor arms | 0 | 100.0% | 100.0% | 100.0% | 1.5% | 0.0% |
| capacitor arms | 1 | 100.0% | 100.0% | 100.0% | 79.5% | 0.0% |
| capacitor arms | 2 | 100.0% | 100.0% | 100.0% | 54.5% | 0.0% |
| liquid | 0 | 100.0% | 100.0% | 100.0% | 98.0% | 33.5% |
| liquid | 1 | 100.0% | 100.0% | 100.0% | 98.0% | 1.0% |
| liquid | 2 | 100.0% | 100.0% | 100.0% | 58.5% | 0.0% |
| liquid arms | 0 | 100.0% | 100.0% | 100.0% | 0.5% | 0.0% |
| liquid arms | 1 | 100.0% | 100.0% | 100.0% | 76.0% | 0.0% |
| liquid arms | 2 | 100.0% | 100.0% | 99.5% | 4.0% | 0.0% |


### What the liquid setting learned

The sense-arm time constants evolution chose (in ticks), and the same brain with those decays put back to their birth values:

| Brain | Seed | At birth | Evolved | Offset (m) | With birth decays: distance, completed, offset |
|---|---|---|---|---|---|
| liquid | 0 | 8 / 64 | 14.28 / 18.60 | 0.140 | 400.0 m, 100.0%, 0.172 m |
| liquid | 1 | 8 / 64 | 3.17 / 61.38 | 0.076 | 400.0 m, 100.0%, 0.161 m |
| liquid | 2 | 8 / 64 | 16.30 / 9.15 | 0.171 | 207.8 m, 50.0%, 0.418 m |
| liquid arms | 0 | 2 / 8 / 32 | 9.24 / 15.25 / 6.79 | 0.103 | 400.0 m, 100.0%, 0.230 m |
| liquid arms | 1 | 2 / 8 / 32 | 1.42 / 21.54 / 49.11 | 0.150 | 400.0 m, 100.0%, 0.178 m |
| liquid arms | 2 | 2 / 8 / 32 | 23.56 / 1.93 / 49.65 | 0.165 | 394.2 m, 96.0%, 0.832 m |
## What the numbers say

- **At the speed and on the roads they were evolved for, 14 of 15 brains finish every road**; one liquid-arms brain leaves the road on 1 of 200. The bodies differ in how close to the centre they stay: no leak 0.050 m, capacitor 0.056, liquid 0.129, liquid arms 0.139, capacitor arms 0.145 (means of 3 seeds).
- **The hand rule is still the best driver at 10 m/s**: 0.018 m from the centre, steer change 0.011. No evolved brain is as centred or as smooth; the smoothest evolved brain has a steer change of 0.142.
- **Under noise the evolved brains beat the hand rule.** At noise 0.1 the hand rule completes 26.0% of roads; every evolved body completes 95.0% or more on the mean. The 3-arm liquid body is the only one whose three seeds all complete 100.0% at noise 0.1, and it has the smallest offset there (0.39 m), with capacitor arms (0.41), capacitor (0.43), liquid arms (0.46) and no leak (0.50) behind. The gaps are small and the seeds of the other bodies range from 85.0% to 100.0%.
- **At speeds they never drove, no leak is best and every body with arms is worst.** Slower (5 and 7.5 m/s) changes nothing: every body completes 100.0%. Faster separates them. At 15 m/s: no leak 100.0%, capacitor 98.5%, liquid 84.8%, capacitor arms 45.2%, liquid arms 26.8%. At 20 m/s: no leak 85.0%, capacitor 23.7%, liquid 11.5%, capacitor arms and liquid arms 0.0%. The hand rule completes 61.0% and 41.0%, so no leak also beats the hand rule there.
- **Does the liquid setting earn its place here? Partly, and not against the simpler bodies.** Against its own control it helps: with the same 3 arms, learned decays (liquid) beat fixed 8 / 64 ticks (capacitor arms) at 15 m/s (84.8% against 45.2%), at 20 m/s (11.5% against 0.0%) and slightly on offset at 10 m/s (0.129 against 0.145 m), and the brains depend on the learned values: with the decays put back to their birth values every liquid brain is further from the centre, and one drops to 50.0% of roads. But the bodies with no arms at all are closer to the centre at 10 m/s and far better at higher speed. A neuron that keeps a fading copy of its senses has its timing tied to the speed it was evolved at; the no-leak brain reacts to what the rays say now, and that carries over to a faster car.
- **More arms did not help.** The 4-arm liquid body is no more centred than the 3-arm one at 10 m/s (0.139 against 0.129 m) and is worse at 15 m/s (26.8% against 84.8%) and under noise 0.1 (95.8% against 100.0%).
- **The claim liquid neurons are known for is not confirmed, and was not really tested.** That claim is about a time constant that follows the input. This neuron's `liquid` knob learns a fixed time constant. What was measured is that learned fixed time constants on the sense arms did not make a brain keep driving at an unseen speed better than having no time constant.
- **Limits:** three seeds per body, and the spread between seeds is large at 15 and 20 m/s (for example liquid: 98.0%, 98.0%, 58.5% at 15 m/s). 100 generations for every body: the bodies with arms have more connections to search (369 to 495 links against 117 to 122) and `log.txt` shows their training score still rising between generation 50 and 100; a longer or a fairer-per-connection evolution was not run. The road is gentle: no brain needs to look ahead far, so this level does not yet need memory. Only the faster speeds were hard; the slower ones were not. Brains were not evolved with noise or with several speeds. No larger or differently wired brain was run.
