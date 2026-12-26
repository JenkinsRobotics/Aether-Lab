# Bio-Perceptron, episode 12: Other neuron equations

**Difficulty:** 5 of 5 (hardest)

## The question

Is a different governing equation better than the one we use?

## The idea

The same network is rebuilt on cortical regular-spiking, fast-spiking and leaky integrate-and-fire equations and scored the same way.

## Lesson plan

| Step | What happens |
|---|---|
| Concept | The same network is rebuilt on cortical regular-spiking, fast-spiking and leaky integrate-and-fire equations and scored the same way.. |
| See | Four neuron equations spiking side by side on the same input. |
| Touch | Choose the equation and the noise level. |
| Prove | Rank the equations on accuracy, speed of answer and noise. |

## Run it

```bash
python3 labs/bio-perceptron/ep12_equations/equations.py
```

Code in this folder: `equations.py`. Numbers the script prints are saved in `results.json`.

## Saved networks

None yet. The script trains its networks each time it runs and does not save them yet.

## Measured results

Every number below was printed by the script in this folder.

Brain-speed rows use a 100 ms synapse, a 20 Hz white pixel and listening times 10 times longer. Noise is a random current sized as a fraction of each neuron's own onset current, read at the 100 ms point (1 s for brain-speed rows).

| Equation | As trained | Short listen | Long listen | First spike | Output Hz | Noise 0.25 | Noise 0.5 |
|---|---|---|---|---|---|---|---|
| Bio membrane, as it is | 93.30% | 86.4% | 93.2% | 90.4% at 7.5 ms | 18.5 | 91.4% | 89.6% |
| Bio membrane, x 10 slower | 93.25% | 85.0% | 93.4% | 90.2% at 75 ms | 1.8 | 92.2% | 90.6% |
| Cortical (Izhikevich), regular spiking | 91.88% | 86.6% | 91.4% | 17.0% at 8.5 ms | 9.1 | 89.4% | 88.4% |
| Cortical, fast spiking | 92.78% | 87.2% | 93.6% | 10.8% at 10 ms | 50.0 | 89.4% | 77.2% |
| Leaky integrate-and-fire, 20 ms | 93.48% | 90.4% | 94.0% | 92.0% at 59 ms | 6.5 | 88.6% | 73.8% |

- No equation is clearly better at brain speed; the long-listen scores span 91.4% to 94.0%.
- The bio membrane resists noise best. The leaky integrate-and-fire neuron scores highest without noise and worst with it.
- **The cortical models' first-spike answers are at chance** because their neurons fire with a blank image: training left biases at or above the onset current. Keeping every output bias under the onset ("quiet outputs") raised it only to 32%, because most hidden neurons also fire with no input. With quiet outputs the cortical fast-spiking model reaches 95.2% after 2 s.
- First-spike answers are fragile with noise on every equation: at best 80% at noise 0.25 (bio membrane, quiet outputs) and 11 to 30% at noise 0.5.
