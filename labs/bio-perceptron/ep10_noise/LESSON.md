# Bio-Perceptron, episode 10: Everything again, with noise

**Difficulty:** 4 of 5

## The question

Which of the spiking results survive noise?

## The idea

Noise on the membrane and inputs arriving at random moments break anything that depends on one exact spike. Results that average over time hold up.

## Lesson plan

| Step | What happens |
|---|---|
| Concept | Noise on the membrane and inputs arriving at random moments break anything that depends on one exact spike. |
| See | Every earlier episode's result as the noise is turned up. |
| Touch | A noise level for the membrane and a switch for irregular input spikes. |
| Prove | Sort the earlier results into the ones that hold and the ones that break. |

## Run it

```bash
python3 labs/bio-perceptron/ep10_noise/noise.py
```

Code in this folder: `noise.py`. Numbers the script prints are saved in `results.json`.

## Saved networks

None yet. This episode is wired by hand, so there is no trained network to save.

## Measured results

Every number below was printed by the script in this folder.

[noise.py](demo_10_noise/noise.py) reruns demos 1 to 9 unchanged with noise and measures each headline number again.

- **Membrane noise s:** a random extra current on every neuron at every step; s is its size averaged over 1 ms, in input-current units (a neuron starts firing at 4.5).
- **Irregular input:** input spikes at random moments (Poisson) with the same mean frequency. Only demos 1, 2 and 6 have frequency-coded inputs to make irregular.

| Demo, measurement | s = 0 | 0.5 | 1 | 2 | 4 | irregular input |
|---|---|---|---|---|---|---|
| 1. Frequency follows relu (correlation) | 0.964 | 0.964 | 0.966 | 0.969 | 0.965 | 0.961 |
| 1. Gate rows right, of 12 | 12 | 12 | 12 | 12 | 7 | 9 |
| 2. Gates one neuron makes, of 16 | 15 | 15 | 15 | 15 | 15 | 13 |
| 2. XOR by over-drive, % of timings | 100 | 100 | 100 | 100 | 8 | 0 |
| 2. Selector picks the right destination, % | 95.2 | 80.0 | 44.2 | 12.5 | 0 | 16.5 |
| 3. Circuit cases right (gates, full adder, latch), of 37 | 37 | 37 | 37 | 37 | 37 | |
| 4. `together` Hz, out of step (should be 0) | 0 | 0 | 5 | 35 | 65 | |
| 4. `together` Hz, in step | 85 | 85 | 65 | 45 | 65 | |
| 4. `rhythm` Hz, wrong beat (should be 0) | 0 | 0 | 0 | 0 | 0 | |
| 4. `rhythm` Hz, right beat | 120 | 65 | 30 | 25 | 45 | |
| 5. Ring speeds that stay in order, of 10 | 10 | 7 | 8 | 8 | 4 | |
| 6. Digits right, listen 100 ms, % (500 digits) | 92.8 | 92.8 | 92.8 | 91.0 | 83.4 | 92.4 |
| 6. Digits right, listen 20 ms, % | 86.4 | 84.8 | 80.4 | 60.0 | 13.4 | 80.0 |
| 6. Digits right, first spike, % | 90.4 | 87.6 | 70.8 | 24.6 | 12.6 | 87.4 |
| 7. Holding currents that still remember, of 15 | 15 | 11 | 4 | 1 | 0 | |
| 8. A and B fire together, % | 100 | 100 | 100 | 99.1 | 83.5 | |
| 9. Memory writes fully right, of 20 | 20 | 20 | 20 | 20 | 20 | |
| 9. Longest gap while holding a 1 for 5 s, ms | 7.4 | 7.8 | 8.2 | 10.0 | 15.7 | |

**Holds up:** the clocked circuits (37 of 37 at every level), the looping memory (20 of 20), sync, the frequency-follows-relu result, and digits read over 100 ms.

**Does not hold up:**
- **Selector:** 95% → 80% → 44% → 12% → 0%. It depends on exact spike spacing, so it is the first thing noise breaks.
- **XOR by over-drive:** fine with membrane noise up to s = 2, but 0% with irregular input. It only worked because the input trains were evenly spaced.
- **Two-state neuron:** 15 → 11 → 4 → 1 → 0 holding currents. Noise flips the bit.
- **Fast answers:** the first-spike answer falls from 90% to 71% at s = 1 and 25% at s = 2. Listening 100 ms stays at 91 to 93%. Speed and noise resistance trade against each other.
- **`together` monitor:** false alarms from s = 1 (5 Hz), and at s = 4 it cannot tell in step from out of step (65 Hz both).
- **Ring:** loses 2 to 3 of its 10 working speeds at any noise, 6 at s = 4.

The irregular-input column is untested for demos 3, 4, 5, 7, 8 and 9; their inputs are pulses, currents or held lines.
