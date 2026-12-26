"""Write the brains the Aether Lab lesson "One worm's life" plays live (src/worm/life.json).

When models/champions.pt exists: the best seed of each of the four brain kinds (plastic / fixed x instant /
capacitor), each with its measured numbers from results.json, and every run's training history.
When it does not exist yet: ONE short trial brain, evolved here for 3 generations, marked "trial": true and with NO
measured numbers. The lesson says so on screen.

For every exported brain, one whole game (at most 1,500 moves) played by the REAL Universal neuron, exactly as
predator.play_real plays it. The app's copy of the game and the neuron must replay it turn for turn
(src/worm/life.test.ts).

    python3 labs/games-worm/ep03_snake_predator/export_lesson.py
"""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import torch  # noqa: E402

import predator as K  # noqa: E402

GAME_SEED, MAX_MOVES, CHECK_EVERY, TRIAL_GENS = 7, 1500, 100, 3
OUT = Path(__file__).resolve().parents[3] / "src" / "worm" / "life.json"
KINDS = [(body, learning, "level", 4, "steady") for learning in ("plastic", "fixed") for body in ("instant", "capacitor")]


def record(br, cfg):
    """one game by the real neuron, as play_real plays it -> the game's fixed lists, every turn, and checkpoints."""
    gm = K.Games(1, GAME_SEED)
    bd = K.board_of(br, cfg).start(1)
    pl = K.Plastic({k: t[None] for k, t in br.items()}, 1)
    start = dict(startDir=int(gm.dir[0]), seq=gm.seq[0].tolist(), bseq=gm.bseq[0].tolist(), colour=gm.colour[0].tolist(),
                 hunter=int(gm.hunter[0]))
    turns, checks = [], []

    def check(move):
        changed = int(((pl.weights() != pl.base) & (pl.mask > 0)).sum()) if pl.on else 0
        checks.append(dict(move=move, health=float(gm.health[0]), learned=float(pl.acc.sum()), learnedAbs=float(pl.acc.abs().sum()),
                           changed=changed, senses=gm.senses()[0].tolist()))

    for move in range(MAX_MOVES):
        if move % CHECK_EVERY == 0:
            check(move)
        x = gm.senses()
        w = pl.weights()
        extra = torch.einsum("ghe,ge->gh", (w - pl.base)[0].expand(1, K.INTER, K.E), x)
        feed = {f"s{e}": x[:, e] for e in range(K.E)} | {f"p{i}": extra[:, i] for i in range(K.INTER)}
        motor = 0
        for _ in range(cfg[3]):
            z = bd.tick(feed)
            motor = motor + z[f"n{K.MOTOR}"]
        zi = torch.stack([z[f"n{i}"] for i in range(K.INTER)], 1)
        pl.learn(x[None], zi[None], gm.felt[None])
        turns.append(int(motor.sign()[0]))
        gm.step(motor.sign().long())
        if not gm.alive.any():
            break
    check(len(turns))
    return dict(**start, turns=turns, checks=checks, life=int(gm.life[0]), alive=bool(gm.alive[0]), health=float(gm.health[0]),
                count=gm.count[0].tolist(), hurt=gm.hurt[0].tolist(), lived=gm.lived[0].tolist(), length=int(gm.length[0])), bd


def rules_game():
    """a game steered by predator.hand_rule (no neuron): it eats, is poisoned, bitten and bumps, and lives past move
    500, so the app's copy of the game rules is checked on all of them. The first seed whose game has every event."""
    for seed in range(GAME_SEED, GAME_SEED + 50):
        gm = K.Games(1, seed)
        out = dict(startDir=int(gm.dir[0]), seq=gm.seq[0].tolist(), bseq=gm.bseq[0].tolist(), colour=gm.colour[0].tolist(),
                   hunter=int(gm.hunter[0]), turns=[], checks=[])
        for move in range(MAX_MOVES):
            if move % CHECK_EVERY == 0:
                out["checks"].append(dict(move=move, health=float(gm.health[0]), senses=gm.senses()[0].tolist()))
            turn = K.hand_rule(gm)
            out["turns"].append(int(turn[0]))
            gm.step(turn)
            if not gm.alive.any():
                break
        hurt = gm.hurt[0].sum(0).tolist()
        if min(gm.count[0].tolist()) > 0 and min(hurt) > 0 and len(out["turns"]) > 500:
            print(f"  rules game (hand rule, game seed {seed}): {len(out['turns'])} moves, food / bonus / poison {gm.count[0].tolist()}, bites / bumps {hurt}")
            return dict(**out, life=int(gm.life[0]), alive=bool(gm.alive[0]), health=float(gm.health[0]), count=gm.count[0].tolist(),
                        hurt=gm.hurt[0].tolist(), lived=gm.lived[0].tolist(), length=int(gm.length[0]))
    raise SystemExit("no game with every kind of event in 50 seeds")


def brain(br, cfg, seed, measured):
    ref, bd = record(br, cfg)
    out = dict(name=K.key(cfg), body=cfg[0], learning=cfg[1], seed=seed, ticks=cfg[3],
               win=br["win"].tolist(), wrec=br["wrec"].tolist(), thr=br["thr"].tolist(), bias=br["bias"].tolist(),
               leak=bd.leak.tolist(), tau=[K.TAUS[int(i)] for i in br["tau"]], plastic=br["plastic"].tolist(),
               rate=K.RATES[int(br["rate"])] if br["rate"] >= 0 else 0, fade=K.FADES[int(br["fade"])], reference=ref)
    if measured:
        out["measured"] = {k: measured[k] for k in ("life", "health", "food", "bonus", "poison", "still_alive", "bites", "bumps",
                                                    "same", "changed", "plastic_synapses")}
    print(f"  {K.key(cfg)}, seed {seed}: reference game lived {ref['life']} moves, {len(ref['turns'])} turns recorded, "
          f"food / bonus / poison {ref['count']}" + ("" if measured else "   (no measured numbers)"))
    return out


if __name__ == "__main__":
    torch.set_num_threads(1)
    champions, results = K.HERE / "models" / "champions.pt", K.HERE / "results.json"
    doc = dict(trial=not champions.exists(), grid=K.S, sIn=K.S_IN, sRec=K.S_REC, inter=K.INTER, command=K.COMMAND, colours=K.COLOURS,
               rules=dict(every=K.EVERY, lasts=K.LASTS, fade=K.FADE, health=K.HEALTH, decay=K.DECAY, foodTo=K.FOOD_TO, bonusTo=K.BONUS_TO,
                          poison=K.POISON, stuck=K.STUCK, huntEvery=K.HUNT_EVERY, bite=K.BITE, rest=K.REST, bump=K.BUMP, floor=K.FLOOR),
               train=dict(population=K.P, kept=K.ELITE, games=K.G, moves=K.TRAIN_MOVES, generations=K.GENS),
               test=dict(games=K.TEST_GAMES, moves=K.TEST_MOVES), brains=[], history=[])
    if champions.exists():
        saved = torch.load(champions)
        R = json.loads(results.read_text()) if results.exists() else {}
        for cfg in KINDS:
            seeds = saved.get(K.key(cfg), {})
            if not seeds:
                continue
            scored = [s for s in seeds if f"{K.key(cfg)}, seed {s}" in R]
            seed = max(scored, key=lambda s: R[f"{K.key(cfg)}, seed {s}"]["life"]) if scored else min(seeds)
            doc["brains"].append(brain(seeds[seed], cfg, seed, R.get(f"{K.key(cfg)}, seed {seed}")))
        doc["history"] = [dict(name=name, best=hist) for name, hist in sorted(saved["history"].items())]
        if "hand rule" in R:
            doc["handRule"] = {k: R["hand rule"][k] for k in ("life", "health", "food", "bonus", "poison", "bites", "bumps")}
    else:
        cfg = ("capacitor", "plastic", "level", 4, "steady")
        print(f"no models/champions.pt yet: evolving one trial brain for {TRIAL_GENS} generations")
        made = (K.HERE / "progress").exists()
        _, seed, br, hist = K.evolve((cfg, 0, TRIAL_GENS))
        (K.HERE / "progress" / f"{K.key(cfg)}, seed 0.jsonl").unlink()         # the trial's own progress file
        if not made:
            (K.HERE / "progress").rmdir()
        doc["train"]["generations"] = TRIAL_GENS
        doc["brains"].append(brain(br, cfg, seed, None))
        doc["history"] = [dict(name=f"{K.key(cfg)}, seed {seed}", best=hist)]
    doc["rulesGame"] = rules_game()
    OUT.write_text(json.dumps(doc))
    print(f"-> {OUT}   trial: {doc['trial']}, {len(doc['brains'])} brain(s), {len(doc['history'])} training run(s)")
