"""Write the evolved brain the Aether Lab app plays live (src/worm/brain.json), with one whole game played by the
REAL Universal neuron as a reference: the app's copy of the neuron must reproduce that game turn for turn
(src/worm/worm.test.ts).

    python3 labs/games-worm/ep01_snake/export_brain.py
"""
import json
from pathlib import Path

import torch

import snake as K

NAME, SEED, GAME_SEED = "worm wiring, instant", 1, 7
OUT = Path(__file__).resolve().parents[3] / "src" / "worm" / "brain.json"

if __name__ == "__main__":
    torch.set_num_threads(1)
    br = torch.load(K.HERE / "models" / "champions.pt")[NAME][SEED]
    results = json.loads((K.HERE / "results.json").read_text())
    measured, hand = results[NAME][f"seed {SEED}"], results["hand rule"]["0.0"]
    gm, bd = K.Games(1, GAME_SEED), K.board_of(br).start(1)
    start, turns = int(gm.dir[0]), []
    while gm.alive.any():
        x = gm.senses()
        for _ in range(K.TICKS):
            z = bd.tick({f"s{e}": x[:, e] for e in range(K.E)})
        turns.append(int(z[f"n{K.MOTOR}"][0]))
        gm.step(z[f"n{K.MOTOR}"].long())
    OUT.write_text(json.dumps(dict(
        name=f"{NAME}, evolution seed {SEED}", grid=K.S, hunger=K.HUNGER, ticks=K.TICKS, sIn=K.S_IN, sRec=K.S_REC,
        senses=["wall or body left", "wall or body ahead", "wall or body right", "food ahead", "food behind", "food left", "food right"],
        layers=dict(inter=K.INTER, command=K.COMMAND, motor=1),
        win=br["win"].tolist(), wrec=br["wrec"].tolist(), thr=br["thr"].tolist(), bias=br["bias"].tolist(), leak=bd.leak.tolist(),
        measured=dict(meanFood=measured["mean"], games=K.TEST_GAMES, best=measured["best"], handRule=hand["mean"],
                      population=K.P, kept=K.ELITE, generations=K.GENS),
        reference=dict(startDir=start, foods=gm.seq[0].tolist(), turns=turns, food=int(gm.score[0]), moves=int(gm.moves[0])))))
    print(f"-> {OUT}   reference game: {int(gm.score[0])} food in {int(gm.moves[0])} moves, {len(turns)} turns recorded")
