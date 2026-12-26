# Bio-Perceptron, episode 11: Slowing the neuron to brain speed

**Difficulty:** 4 of 5

## The question

Does a slower, brain-rate neuron do better?

## The idea

The synapse time and the potassium time are knobs. Longer synapses smooth the input; the answer costs more time.

## Lesson plan

| Step | What happens |
|---|---|
| Concept | The synapse time and the potassium time are knobs. |
| See | The digits score and the time to answer as the knobs move. |
| Touch | Synapse time, potassium time and input frequency range. |
| Prove | Find a setting that matches the static network and confirm it on the full test set. |

## Run it

```bash
python3 labs/bio-perceptron/ep11_knobs/knobs.py
```

Code in this folder: `confirm.py`, `knobs.py`. Numbers the script prints are saved in `results.json`.

## Saved networks

None yet. The script trains its networks each time it runs and does not save them yet.

## Measured results

Every number below was printed by the script in this folder.

| Setting | As trained | Listen 20 ms | 100 ms | 200 ms | First spike | Events at 100 ms |
|---|---|---|---|---|---|---|
| Demo 6 as it is | 93.30% | 86.4% | 92.8% | 93.2% | 90.4% at 7.5 ms | 83,646 |
| Slower x 10 (reads at 200 / 1,000 / 2,000 ms) | 93.25% | 85.0% | 91.8% | 93.4% | 90.2% at 75 ms | 83,593 |
| Synapse 5 ms | 91.73% | 71.4% | 89.8% | 89.8% | 84.0% at 5.8 ms | 88,430 |
| Synapse 20 ms | 93.89% | 76.2% | 93.4% | 94.0% | 93.0% at 9.8 ms | 78,293 |
| Synapse 40 ms | 94.22% | 81.8% | 94.6% | 94.8% | 93.6% at 12.5 ms | 76,499 |
| Synapse 80 ms | 94.34% | 80.8% | 93.8% | 94.0% | 93.0% at 16.6 ms | 75,652 |
| Input range 100 Hz | 92.23% | 78.4% | 90.2% | 91.4% | 77.4% at 7.9 ms | 44,124 |
| Input range 400 Hz | 93.54% | 87.8% | 92.8% | 93.8% | 94.0% at 7.2 ms | 159,936 |
| Potassium tau_n 4 ms | 91.41% | 36.4% | 82.6% | 86.8% | 83.6% at 5.6 ms | 85,283 |
| Potassium tau_n 2 ms | 92.05% | 61.6% | 88.8% | 90.0% | 86.6% at 6.5 ms | 84,404 |
| Potassium tau_n 0.5 ms | 93.67% | 83.4% | 93.4% | 93.4% | 91.2% at 8.0 ms | 83,389 |
| Synapse 40 ms + tau_n 0.5 ms | 94.62% | 81.4% | 96.0% | 96.2% | 95.0% at 13.2 ms | 76,507 |
| Synapse 40 ms + input 400 Hz | 94.20% | 85.2% | 94.0% | 94.8% | 94.4% at 12.4 ms | 150,761 |
| All three | 94.56% | 82.4% | 95.8% | 96.0% | 95.2% at 12.7 ms | 150,752 |

- **Slower changes nothing:** stretching every time constant by 10 gives the same accuracy and the same events, 10 times later.
- **A longer synapse helps most** (10 → 40 ms): the current is smoother, so real spikes behave like the frequencies the network was trained on. It costs the very short read (81.8% against 86.4% at 20 ms). 80 ms is past the best.
- **Slower potassium hurts; slightly faster helps.**
- **The 500-digit lead did not hold.** Synapse 40 ms + tau_n 0.5 ms scored 96.0% against 95.0% on 500 digits. On all 10,000 digits, 3 trainings each ([confirm.py](demo_11_knobs/confirm.py)): BitNet-style 94.45 / 94.63 / 94.41%, spiking after 200 ms 94.5 / 94.7 / 94.4%. Level, not ahead.
