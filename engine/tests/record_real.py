"""Make engine/tests/real_neuron.json: lives of brains that THIS ENGINE evolved, played by the REAL Universal neuron.

src/worm/life.json holds the recordings the app ships (brains evolved in Python). This file adds brains of all four
kinds (plastic / fixed x capacitor / instant) evolved by the Rust engine, each played in 12 games by the real
neuron (the 3 games where the most happened are kept) exactly as predator.play_real plays it (export_lesson.record). tests/replay.rs replays them turn for turn.

    cd engine && cargo run --release --example brains > /tmp/brains.json
    python3 tests/record_real.py /tmp/brains.json          (needs torch; CPU, a few seconds)
"""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "labs" / "games-worm" / "ep03_snake_predator"))

import torch  # noqa: E402

import export_lesson as X  # noqa: E402
import predator as K  # noqa: E402

GAME_SEEDS, KEEP = range(7, 19), 3

torch.set_num_threads(1)
out = []
for b in json.loads(Path(sys.argv[1]).read_text()):
    cfg = (b["body"], b["learning"], "level", 4, "steady")
    br = dict(win=torch.tensor(b["win"]).view(K.H, K.E), wrec=torch.tensor(b["wrec"]).view(K.H, K.H),
              thr=torch.tensor(b["thr"], dtype=torch.float64), bias=torch.tensor(b["bias"], dtype=torch.float64),
              tau=torch.tensor(b["tau"]), plastic=torch.tensor(b["plastic"]).view(K.INTER, K.E),
              rate=torch.tensor(b["rate"]), fade=torch.tensor(b["fade"]))
    lives = []
    for seed in GAME_SEEDS:
        X.GAME_SEED = seed
        ref, bd = X.record(br, cfg)
        lives.append(dict(name=f"engine-evolved, {K.key(cfg)}, game seed {seed}", body=cfg[0], learning=cfg[1], ticks=cfg[3],
                          win=br["win"].tolist(), wrec=br["wrec"].tolist(), thr=br["thr"].tolist(), bias=br["bias"].tolist(),
                          leak=bd.leak.tolist(), tau=[K.TAUS[int(i)] for i in br["tau"]], plastic=br["plastic"].tolist(),
                          rate=K.RATES[int(br["rate"])] if br["rate"] >= 0 else 0, fade=K.FADES[int(br["fade"])], reference=ref))
    # of these games, keep the ones where the most happened: meals, poison, bites, bumps, synapses changed
    busy = lambda l: sum(l["reference"]["count"]) * 10 + sum(map(sum, l["reference"]["hurt"])) + max(c["changed"] for c in l["reference"]["checks"])
    for l in sorted(lives, key=busy, reverse=True)[:KEEP]:
        ref = l["reference"]
        out.append(l)
        print(f"  {l['name']}: {len(ref['turns'])} turns, lived {ref['life']}, food / bonus / poison {ref['count']}, "
              f"bites + bumps {sum(map(sum, ref['hurt']))}, most synapses changed at a checkpoint {max(c['changed'] for c in ref['checks'])}")
(HERE / "real_neuron.json").write_text(json.dumps(dict(brains=out)))
print(f"-> {HERE / 'real_neuron.json'}: {len(out)} lives")
