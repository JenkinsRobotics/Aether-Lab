# Series: Games: Balance

Planned. Nothing here is built yet.

Continuous-time control: bodies that fall over unless the brain keeps acting, where WHEN a neuron responds matters as
much as what it responds with. Walking robots such as Cassie are the well-known showcase for continuous-time liquid
neurons; this series tests the same idea on simpler bodies first, so the neuron's time behaviour is the thing on
show, not the mechanics of a legged robot.

## What is being tested

| Tool of the neuron | The question |
|---|---|
| Capacitance (charge that builds and leaks) | does holding charge let a neuron smooth, delay and anticipate? |
| Adaptive time constants (liquid) | does a time constant that follows the input cope with a body whose speed or weight changes? |
| Memory slots on a graph | can a brain store what worked for one body or situation and call it back when it meets it again? |

Each level is run with no-leak, capacitor and liquid neurons, and with the memory on and off, so every tool has to
earn its place.

## Levels

| Level | The body | What it adds |
|---|---|---|
| 1 | a pendulum held upright by pushing left or right | reacting in time |
| 2 | a pole on a cart | two things to keep still at once |
| 3 | the pole's length or weight changes between and during lives | a time constant that has to adapt |
| 4 | the brain's own clock changes: fewer or more ticks per second of the body | working at a time scale it never trained at |
| 5 | swinging the pendulum up from hanging, then holding it | two phases, and switching between them |
| 6 | a hopping leg that has to stay upright and move | the first step toward legged bodies |

## What each episode will report

Time kept upright, how far the body strays, how smooth the pushes are, and the same after the body or the clock is
changed to one the brain never met - measured by the real neuron on starts it never saw.
