"""Score prediction-world brains that the Rust engine evolved (engine/examples/search.rs) with the REAL Universal neuron.

The engine is proven turn for turn against the real neuron's recorded lives in this world, the critic's weights, its
prediction p and its surprise delta included (engine/tests/replay_prediction.rs and src/engine/engine.test.ts;
recordings made by engine/tests/record_prediction.py), and evolves many times faster than the batched Python copy.
So the experiment evolves there; every reported number still comes from prediction.score(): the real neuron, 200
games the evolution never saw, and the count of games where the batched copy gives the same life.

    cd engine && cargo run --release --example search -- prediction <arm 0|1|2|3> <seed> <generations> >> runs.jsonl
    python3 labs/games-worm/ep07_prediction/score_engine.py [--tag _4000] [--workers 3] <files of JSON lines from search.rs> ...

This writes models/champions.pt (replacing the one there) and results.json beside prediction.py; with --tag T,
models/championsT.pt and resultsT.json.
"""
import json
import sys
from pathlib import Path

import torch

sys.dont_write_bytecode = True
import prediction as K  # noqa: E402

if __name__ == "__main__":
    torch.set_num_threads(1)
    args = sys.argv[1:]
    tag = args.pop(args.index("--tag") + 1) if "--tag" in args else ""
    workers = int(args.pop(args.index("--workers") + 1)) if "--workers" in args else 3
    args = [a for a in args if a not in ("--tag", "--workers")]
    saved = {"history": {}, "average": {}, "runs": {}, "evolved_by": "the Rust engine (engine/examples/search.rs, game prediction)"}
    for path in args:
        for line in Path(path).read_text().splitlines():
            if not line.strip():
                continue
            b = json.loads(line)
            if b.get("world") != "prediction":
                raise SystemExit("not a prediction-world brain (search.rs: the first argument must be the word prediction)")
            arm, name = b["arm"], f"{b['arm']}, seed {b['seed']}"
            saved.setdefault(arm, {})[b["seed"]] = dict(
                win=torch.tensor(b["win"]).view(K.H, K.E), wrec=torch.tensor(b["wrec"]).view(K.H, K.H),
                thr=torch.tensor(b["thr"], dtype=torch.float64), bias=torch.tensor(b["bias"], dtype=torch.float64),
                plastic=torch.tensor(b["plastic"]).view(K.INTER, K.E), rate=torch.tensor(b["rate"]), fade=torch.tensor(b["fade"]),
                crate=torch.tensor(b["crate"]), gamma=torch.tensor(b["gamma"]))
            saved["history"][name], saved["average"][name] = b["history"], b["average"]
            saved["runs"][name] = dict(moves_total=b["moves_total"], seconds=b["seconds"])
            saved["settings"] = (f"Evolved by the Rust engine: {b['generations']} generations, {b['population']} snakes, {b['kept']} kept, "
                                 f"{b['games']} games of at most {b['move_cap']} moves.")
    (K.HERE / "models").mkdir(exist_ok=True)
    torch.save(saved, K.HERE / "models" / f"champions{tag}.pt")
    print(saved["settings"])
    print("ENGINE RUNS - game moves simulated and engine seconds (on a machine that was doing other work)")
    for name, r in sorted(saved["runs"].items()):
        print(f"  {name:26s} {r['moves_total'] / 1e6:8.0f} million moves {r['seconds']:8.0f} s")
    K.score(tag, workers)
