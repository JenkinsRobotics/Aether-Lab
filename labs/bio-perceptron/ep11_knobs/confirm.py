"""
DEMO 11, CONFIRMATION - on 500 test digits the best knob setting (synapse 40 ms + tau_n 0.5 ms) scored 96.0% against
BitNet-style's 95.0%. That is 5 digits: too few to call. Here both are trained 3 times (seeds 0, 1, 2) and scored on
all 10,000 test digits.

    python3 "labs/bio-perceptron/ep11_knobs/confirm.py"      # CPU, ~15 min
"""
import json
from pathlib import Path

import torch

import knobs as K

BEST = "synapse 40 ms + tau_n 0.5 ms"

if __name__ == "__main__":
    torch.set_num_threads(4)
    import digits_data as A
    (X, y), _, (Xt, yt) = A.mnist_splits()
    K.NOISE = ()
    R = {"BitNet-style": [], BEST: []}
    base = K.score("demo 6 as it is", {}, ((X[:2000], y[:2000]), (Xt, yt)), None, n_test=10)["hz_at_current_50"]      # only for the curve scale
    for seed in (0, 1, 2):
        torch.manual_seed(seed)
        static = K.TS.train(K.TS.Net(False, K.TS.measure_curve()), X, y)
        with torch.no_grad():
            R["BitNet-style"].append(float((static(Xt).argmax(1) == yt).float().mean()))
        print(f"  seed {seed}  BitNet-style {100 * R['BitNet-style'][-1]:.2f}% of 10,000", flush=True)
        R[BEST].append(K.score(f"seed {seed}  {BEST}", K.SETTINGS[BEST], ((X, y), (Xt, yt)), base, n_test=10000, seed=seed))
    mean = lambda v: sum(v) / len(v)
    print(f"  mean of 3:  BitNet-style {100 * mean(R['BitNet-style']):.2f}%   spiking, listen 100 ms {100 * mean([r['listen_100'] for r in R[BEST]]):.2f}%"
          f"   listen 200 ms {100 * mean([r['listen_200'] for r in R[BEST]]):.2f}%   first spike {100 * mean([r['first_spike'] for r in R[BEST]]):.2f}%")
    (Path(__file__).resolve().parent / "confirm.json").write_text(json.dumps(R, indent=1))
