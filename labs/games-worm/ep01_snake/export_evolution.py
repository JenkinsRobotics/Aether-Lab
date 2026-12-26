"""Write what the Aether Lab lesson "Watch evolution build a brain" needs from this episode (src/worm/evolution.json):
the settings of evolve(), the wiring mask of the worm layout, and the recorded history of every Python run (the best
snake's mean food in training, per generation), so the learner can compare a run in the browser against them.
Nothing is evolved or scored here; the histories are read from results.json.

    python3 labs/games-worm/ep01_snake/export_evolution.py
"""
import json
import math
from pathlib import Path

import snake as K

LIVE = "worm wiring, instant"                       # the variant the browser evolves
OUT = Path(__file__).resolve().parents[3] / "src" / "worm" / "evolution.json"

if __name__ == "__main__":
    results = json.loads((K.HERE / "results.json").read_text())
    wiring, capacitor = K.VARIANTS[LIVE]
    assert not capacitor
    mi, mr = K.masks(wiring)
    runs = []
    for key, hist in sorted(results["history"].items()):
        name, seed = key.rsplit(", seed ", 1)
        scored = results[name][f"seed {seed}"]
        runs.append(dict(name=name, seed=int(seed), history=hist, testMean=scored["mean"]))
    OUT.write_text(json.dumps(dict(
        variant=LIVE, population=K.P, kept=K.ELITE, games=K.G, generations=K.GENS, moveCap=K.TRAIN_MOVES,
        testGames=K.TEST_GAMES, testMoves=K.TEST_MOVES, foodList=700,
        leak=math.exp(-1 / K.TAUS[0]),              # "instant": the neuron's leak for the shortest time constant
        maskIn=mi.long().tolist(), maskRec=mr.long().tolist(), runs=runs)))
    print(f"-> {OUT}  ({len(runs)} recorded runs, {K.GENS} generations each)")
