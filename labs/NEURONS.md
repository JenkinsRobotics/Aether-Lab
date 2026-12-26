# The neurons we have, and what each is for

One body, set by knobs (`neuron/universal_neuron.py`). This page lists every kind of neuron the knobs make, what it
is good for **as measured so far**, and where it has not been tested. "Measured" means a number printed by an
episode in this folder or by the playground's audit; anything else is marked as an expectation.

Every weight in every row is −1, 0 or +1.

## Neurons with no memory (the answer depends only on this tick)

| Neuron (preset) | Knobs | Sends | Measured good for | Where |
|---|---|---|---|---|
| BitNet-style (`JR-BitNet`) | no charge, `out="relu"` | a decimal level, 0 or above | reading patterns: digits 94.50% with a third of the work of spikes; the default hidden layer | Perceptron scoreboard |
| Step perceptron | no charge, `out="step"` | 0 or 1 | logic gates and compiled logic; one neuron per answer | Perceptron ep. 4, 8; the logic compiler |
| Three-level (`TrinaryIO`) | no charge, `out="band"` | −1, 0 or +1 | a compact shared code; one motor neuron that can say left, straight or right | Perceptron ep. 8; Worm ep. 1 |
| No-leak with a loop (Worm "instant") | charge that does not carry over, `rec` on | −1, 0 or +1 | reacting and steering; **won every worm world** against the capacitor: plain Snake, predator, one-shot memory | Worm ep. 1 to 4 |

## Neurons with a capacitor (charge that builds and leaks)

| Neuron (preset) | Knobs | Sends | Measured good for | Where |
|---|---|---|---|---|
| Capacitor, steady (`JR-Tri-Cap`) | leak on, `out="steady band"` | −1, 0 or +1 | loops that remember a bit; sequence rings with a speed dial; selectors; monitors without noise | Perceptron ep. 2, 3, 4, 6 |
| Capacitor, level (`JR-ReLU`, `JR-ReLU-Cap`) | leak on, `out="graded"` | a decimal level | a resonator made of four neurons in a loop: more hits under noise than the spiking one, at about a ninth of the cost | Perceptron ep. 1, 7 |
| Capacitor, spiking (`JR-LIF`, `JR-Spike-Cap`) | leak on, `out="spike"` | a spike, then the charge drops by the threshold | reading a level as a rate; the reader in the resonator | Perceptron ep. 1 |
| Capacitor, spiking, emptied | as above with `reset="empty"` | a spike, then the charge is emptied | being pulled into step by a pacemaker (sync); the default reset cannot do it | Perceptron ep. 5 |
| Signed spikes (`JR-Tri-Cap-Spike`) | leak on, `out="signed"` | +1 or −1 spikes | not yet measured in an episode here | — |

**Measured bad for:** steering an animal. In four worm worlds no capacitor brain beat the no-leak brain, and in
three of them none learned to eat.

## Neurons with more inside

| Neuron | Knobs | What it adds | Measured | Where |
|---|---|---|---|---|
| Capacitor arms | `taus=(0, 8, 64)` | several fading copies of each input at different speeds | not yet isolated in an episode here | planned: Perceptron ep. 10a |
| Learned-decay arms (the `liquid` knob today) | `liquid=True` | each arm's decay is learned in training, then fixed. **It does not follow the input.** | being tested as a body in Games: Drive | Drive ep. 1, 2 (running) |
| Adapting threshold | `adapt=True` | firing makes it harder to fire again | not yet measured here | planned: Perceptron ep. 11 |
| Branches | `branches=n` | small sub-units inside the neuron, each with its own weights | not yet measured here | — |
| Plastic synapses | beside the neuron, not a knob yet | a weight that changes during life after a gain or a hurt | available to evolution in three worm worlds and **not used**: about 1 to 2 synapses in 100 changed per life | Worm ep. 2, 3 |
| One-shot memory slots | beside the neuron, a body part | one experience writes a slot; a later one overwrites it | **the first thing that reliably got the worm foraging**: all three seeds, up to 25 meals a game against about 7 without | Worm ep. 4 |

## The active (spiking) membrane

| Neuron (preset) | Knobs | Measured good for | Measured bad for | Where |
|---|---|---|---|---|
| Spiking membrane (`JR-Bio`) | `body="bio"`, sodium and potassium on | staying in step under heavy noise (sync, in-step monitor); writing a loop memory with one spike; XOR in one neuron by over-drive | cost: about 84,000 synapse events for the digits the static neuron reads in 30,094 additions, for the same accuracy | Bio-Perceptron ep. 1 to 12 |
| Resonator setting (`JR-Bio-Res`) | low-threshold potassium | answering one input rhythm with a single neuron | fragile to noise: fewer hits than the five-neuron capacitor resonator | Bio-Perceptron ep. 4 |
| Two-state setting | slow potassium | one neuron that holds a bit by itself | breaks under noise; depends on the simulation step | Bio-Perceptron ep. 7, 10 |
| Passive membrane (`JR-Bio-BitNet` and others) | sodium and potassium off | exactly equal to the static neurons above | — | the neuron's own check |

## Liquid neurons (measured in Perceptron ep. 9; 19 neurons, gradient-trained, 3 seeds)

| Neuron | What it is | Measured |
|---|---|---|
| Liquid (published form) | every synapse is a gate that also changes how fast the neuron responds; decimal weights | handles a changed or uneven time step where every Universal setting falls to chance; remembered nothing on the delay task; about 6 times the compute per neuron-tick; did not train reliably in the budget given |
| Liquid, trinary | the same with −1 / 0 / +1 synapse strengths | trinary cost it nothing measurable: 77.7 to 97.0% across the unseen rates |
| Hybrid | our capacitor neuron whose leak follows its present input, told the elapsed time | 81.5 to 100.0% across the unseen rates; the only time-aware neuron that kept some memory |
| Capacitor told the elapsed time | our capacitor neuron with a constant leak, told how long each tick lasted | **93.8 to 100.0% across four of five rates**: as good as the hybrid or better, with no input-following leak |

**What this says:** on these tasks the liquid neuron's advantage came from being told the elapsed time, not from its
time constant following the input. Our capacitor gets the same robustness from one cheap change. The existing
`liquid` knob (learned decays) gained nothing on any time test. Not cross-checked against the authors' library.

## Where each is expected to belong (expectations, not yet measured)

| Part of a network | Candidate | Why, and what will test it |
|---|---|---|
| Sensor columns: signals arriving in time (sound, touch, a camera strip) | capacitor told the elapsed time (first choice); hybrid if memory matters | measured in Perceptron ep. 9: this is what coped with changed and uneven sampling; true liquid did too, at about 6 times the cost. Still to test in an animal. |
| Hidden layers that read a pattern | BitNet-style, no leak | measured: cheapest for the same accuracy |
| Decision and steering | no-leak with a loop | measured: won every worm world |
| Short memory inside a module | capacitor loop | measured: holds a bit under noise |
| Memory across a life | one-shot slots | measured: got the worm foraging; plastic synapses did not |
| Timing, rhythm, staying in step | active spiking membrane, or capacitor with `reset="empty"` | measured: spiking wins under heavy noise |
| Answers, selectors, sequence steps | step or three-level, one neuron per value | measured |

## What a neuron sends (measured in Games: Drive ep. 3)

Every animal up to Drive ep. 2 had every neuron send −1, 0 or +1. Giving every neuron a decimal output, with the
weights still −1 / 0 / +1, cut the distance off centre from 0.050 m to about 0.022 m and made steering about twenty
times smoother, level with the hand-written rule. A decimal motor alone changed nothing. An unbounded decimal output
is fragile under sensor noise; a bounded one (0 to 1, or −1 to +1) keeps the precision and holds up. A bounded decimal
output is not yet a rule of the neuron: in that test each unit was built from 2 or 4 real neurons.

## Learning during a life (measured in Perceptron ep. 10 and Games: Worm ep. 7)

A wired learner - a table of synapse strengths, a prediction, "better" and "worse than expected" neurons, and one
rule that changes a synapse when its sender was just active and a surprise neuron fires - reproduces a twenty-line
learning program choice for choice, and turn for turn across 200 worm lives. In the worm it lives 1,137 moves against
175 with learning switched off. The same mechanism offered to evolution as an option (Worm ep. 7) was not used: no
evolved brain lived shorter with its learning switched off.

## Not answered yet

- Whether any neuron with time behaviour beats the no-leak neuron on a task where timing matters (Drive, Balance,
  Perceptron ep. 9).
- Whether a bigger or differently wired brain shows learning within a life that 19 neurons do not (Worm ep. 6).
- Whether learning from its own prediction error works inside a living animal (planned).
