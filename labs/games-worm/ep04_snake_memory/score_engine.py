"""Score memory-world brains that the Rust engine evolved (engine/examples/search.rs) with the REAL Universal neuron.

The engine is proven turn for turn against the real neuron's recorded lives in this world, remembered values
included (engine/tests/replay.rs, recordings made by engine/tests/record_memory.py), and evolves many times faster
than the batched Python copy. So experiments evolve there; every reported number still comes from memory.score():
the real neuron, 200 games the evolution never saw, and the check that the batched copy gives the same lives.

    cd engine && cargo run --release --example search -- memory <memory 0|1> <capacitor 0|1> <seed> <generations> >> runs.jsonl
    python3 labs/games-worm/ep04_snake_memory/score_engine.py <file of JSON lines from search.rs> [results name]

This writes models/champions.pt (replacing the one there) and the results file beside memory.py.
"""
import json
import sys
from pathlib import Path

import torch

import memory as K

if __name__ == "__main__":
    torch.set_num_threads(1)
    saved = {"history": {}, "evolved_by": "the Rust engine (engine/examples/search.rs)"}
    for line in Path(sys.argv[1]).read_text().splitlines():
        if not line.strip():
            continue
        b = json.loads(line)
        if b.get("world") != "memory":
            raise SystemExit("not a memory-world brain (search.rs: the first argument must be the word memory)")
        cfg = (b["body"], b["learning"], "level", 4, "steady")
        saved.setdefault(K.key(cfg), {})[b["seed"]] = dict(
            win=torch.tensor(b["win"]).view(K.H, K.E), wrec=torch.tensor(b["wrec"]).view(K.H, K.H),
            thr=torch.tensor(b["thr"], dtype=torch.float64), bias=torch.tensor(b["bias"], dtype=torch.float64),
            tau=torch.tensor(b["tau"]), plastic=torch.tensor(b["plastic"]).view(K.INTER, K.E),
            rate=torch.tensor(b["rate"]), fade=torch.tensor(b["fade"]))
        saved["history"][f"{K.key(cfg)}, seed {b['seed']}"] = b["history"]
        saved["settings"] = {k: b[k] for k in ("generations", "population", "kept", "games", "move_cap")}
    (K.HERE / "models").mkdir(exist_ok=True)
    torch.save(saved, K.HERE / "models" / "champions.pt")
    print("evolved by the Rust engine:", saved["settings"], flush=True)
    K.score(K.ROUND1, sys.argv[2] if len(sys.argv) > 2 else "results.json")
