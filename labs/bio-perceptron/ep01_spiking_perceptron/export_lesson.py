"""Write what the Aether Lab lesson shows (src/bio/spikingPerceptron.json: the episode's settings and the numbers
measured in results.json) and recordings of the REAL spiking perceptron that the app's copy must reproduce
(src/bio/spikingPerceptron.rec.json, replayed by src/bio/spikingPerceptron.test.ts).

    python3 labs/bio-perceptron/ep01_spiking_perceptron/export_lesson.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from export_bio import SRC, S, record_perceptron  # noqa: E402

if __name__ == "__main__":
    R = json.loads((HERE / "results.json").read_text())
    B, on = R["B"], [o > 0 for o in R["B"]["out_hz"]]
    lesson = dict(
        dt=S.DT, tau_s=S.TAU_S, q=S.Q, settle_ms=S.SETTLE, rest=list(S.CELL.rest()),
        A=R["A"],
        B=dict(mixes=len(B["out_hz"]), correlation=B["correlation"], relu_threshold_hz=B["relu_threshold_hz"],
               highest_silent_sum=max(n for n, f in zip(B["net_hz"], on) if not f),
               lowest_firing_sum=min(n for n, f in zip(B["net_hz"], on) if f)),
        C=dict(gates={k: dict(w=w, bias=b, hz=R["C"][k]) for k, (w, b) in S.GATES.items()}),
        D=R["D"])
    runs = {f"one input, {f} Hz": record_perceptron([float(f)], 200, [1]) for f in (60, 80, 200, 400)}
    for i in range(3):                                           # the episode's own first three random mixes
        runs[f"episode mix {i}, weights +1 +1 -1"] = record_perceptron(B["in_hz"][i], 200, [1, 1, -1])
    runs["weights +1 0 -1"] = record_perceptron([180.0, 90.0, 40.0], 200, [1, 0, -1])
    runs["weak synapse (2)"] = record_perceptron([200.0, 150.0, 50.0], 200, [1, 1, -1], q=2.0)
    runs["strong synapse (12)"] = record_perceptron([200.0, 150.0, 50.0], 200, [1, 1, -1], q=12.0)
    runs["AND gate, both on"] = record_perceptron([200.0, 200.0], 200, *S.GATES["AND"])
    runs["step 150 -> 300 -> 150 Hz"] = record_perceptron([(100, [150.0]), (100, [300.0]), (100, [150.0])], 0, [1])
    (SRC / "bio" / "spikingPerceptron.json").write_text(json.dumps(lesson))
    (SRC / "bio" / "spikingPerceptron.rec.json").write_text(json.dumps(runs))
    print(f"-> {SRC / 'bio' / 'spikingPerceptron.json'}, spikingPerceptron.rec.json ({len(runs)} recordings)")
