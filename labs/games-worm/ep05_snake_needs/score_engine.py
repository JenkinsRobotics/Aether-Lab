"""Score needs-world brains that the Rust engine evolved (engine/examples/search.rs) with the REAL Universal neuron.

The engine (game kind 3) is proven turn for turn against the real neuron's recorded lives in this world, remembered
values included (engine/tests/replay_needs.rs, recordings made by engine/tests/record_needs.py), and evolves many
times faster than the batched Python copy. So the experiment evolves there; every reported number still comes from
needs.score(): the real neuron, 200 games the evolution never saw, and the check that the batched copy gives the
same lives.

    cd engine && cargo run --release --example search -- needs <memory 0|1> <capacitor 0|1> <seed> <generations> >> runs.jsonl
    python3 labs/games-worm/ep05_snake_needs/score_engine.py <file of JSON lines from search.rs> [results name]

This writes models/champions.pt (replacing the one there) and the results file beside needs.py.
"""
import json
import sys
from pathlib import Path

import torch

sys.dont_write_bytecode = True
import needs as K  # noqa: E402

if __name__ == "__main__":
    torch.set_num_threads(1)
    saved = {"history": {}, "evolved_by": "the Rust engine (engine/examples/search.rs)"}
    for line in Path(sys.argv[1]).read_text().splitlines():
        if not line.strip():
            continue
        b = json.loads(line)
        if b.get("world") != "needs":
            raise SystemExit("not a needs-world brain (search.rs: the first argument must be the word needs)")
        cfg = (b["body"], b["learning"])
        saved.setdefault(K.key(cfg), {})[b["seed"]] = dict(
            win=torch.tensor(b["win"]).view(K.H, K.E), wrec=torch.tensor(b["wrec"]).view(K.H, K.H),
            thr=torch.tensor(b["thr"], dtype=torch.float64), bias=torch.tensor(b["bias"], dtype=torch.float64), tau=torch.tensor(b["tau"]))
        saved["history"][f"{K.key(cfg)}, seed {b['seed']}"] = b["history"]
        saved["settings"] = {k: b[k] for k in ("generations", "population", "kept", "games", "move_cap")}
    (K.HERE / "models").mkdir(exist_ok=True)
    torch.save(saved, K.HERE / "models" / "champions.pt")
    print("evolved by the Rust engine:", saved["settings"], flush=True)
    print("TRAINING - the best snake's mean moves lived in its 8 training games (of at most 1,500), by generation")
    for name, h in saved["history"].items():
        h = [float(v) for v in h]
        at = [1, 10, 50, 100, 250, 500, 750, 1000, 1250, 1500]
        print(f"  {name:28s} " + "  ".join(f"gen {g}: {h[g - 1]:.0f}" for g in at if g <= len(h)) + f"   best of any generation: {max(h):.0f}"
              f"   mean of the last 100: {sum(h[-100:]) / len(h[-100:]):.0f}")
    print("SELF-CHECK - the batched copy against the real neuron, 24 games of 1,500 moves each")
    K.check(saved)
    K.score(saved, sys.argv[2] if len(sys.argv) > 2 else "results.json")
