"""Make engine/tests/real_needs.json: lives in the NEEDS WORLD played by the REAL Universal neuron.

The needs world is labs/games-worm/ep05_snake_needs/needs.py: two reserves (energy and water), a pond, five things,
23 senses and a 5-slot memory. The brains here were evolved by the Rust engine (memory on and memory off), and each
is played in 12 games by the real neuron exactly as needs.play_real plays it (needs.real_brain; the 3 games where
the most happened are kept). One more game is steered by needs.hand_rule with the memory on, chosen so that eating,
the bonus, drinking, poison, a bite and a bump all happen. Recorded: every turn; at checkpoints the 23 senses, energy,
water, the 5 remembered values and the loudest tone; and EVERY write to the memory (move, tone, value).
tests/replay_needs.rs and src/engine/engine.test.ts replay them turn for turn.

    cd engine && cargo run --release --example search -- needs 1 0 0 400 > /tmp/a.json     (and other kinds)
    python3 tests/record_needs.py /tmp/a.json [more files: JSON lines from examples/search.rs]
"""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "labs" / "games-worm" / "ep05_snake_needs"))

import torch  # noqa: E402

import needs as K  # noqa: E402

GAME_SEEDS, KEEP, MAX_MOVES, CHECK_EVERY = range(7, 19), 3, 1500, 50


def record(br, cfg, seed):
    """one game by the real neuron, as needs.play_real plays it (br None: steered by needs.hand_rule, memory on)."""
    on = br is None or cfg[1] == "memory"
    gm = K.Games(1, seed, memory=on)
    turn_of = K.real_brain(br, 1) if br is not None else None
    out = dict(startDir=int(gm.dir[0]), seq=gm.seq[0].tolist(), bseq=gm.bseq[0].tolist(), colour=gm.colour[0].tolist(),
               hunter=int(gm.hunter[0]), pond=int(gm.pond[0]), turns=[], checks=[], writes=[])

    def check(move, x):
        out["checks"].append(dict(move=move, energy=float(gm.energy[0]), water=float(gm.water[0]), senses=x[0].tolist(),
                                  memory=gm.memory[0].tolist(), loudest=int(gm.loudest[0])))

    for move in range(MAX_MOVES):
        x = gm.senses()                                               # also hears which tone is loudest on this move
        if move % CHECK_EVERY == 0:
            check(move, x)
        turn = turn_of(x) if br is not None else K.hand_rule(gm, move)
        loud = int(gm.loudest[0])
        out["turns"].append(int(turn[0]))
        gm.step(turn)
        if on and abs(float(gm.felt[0])) >= K.STRONG:                 # this move wrote to the memory
            out["writes"].append([move, loud, float(gm.memory[0, loud])])
        if not gm.alive.any():
            break
    check(len(out["turns"]), gm.senses())
    return dict(**out, life=int(gm.life[0]), alive=bool(gm.alive[0]), energy=float(gm.energy[0]), water=float(gm.water[0]),
                count=gm.count[0].tolist(), bites=int(gm.bites[0]), bumps=int(gm.bumps[0]), length=int(gm.length[0]),
                memory=gm.memory[0].tolist())


def told(ref):
    return (f"{len(ref['turns'])} turns, lived {ref['life']}, food / bonus / poison / drinks {ref['count']}, bites {ref['bites']}, bumps {ref['bumps']}, "
            f"memory written {len(ref['writes'])} times ({sum(w[2] > 0 for w in ref['writes'])} good, {sum(w[2] < 0 for w in ref['writes'])} bad)")


def rules_game():
    """the first game steered by the hand rule in which everything happens and the memory holds good and bad"""
    for seed in range(7, 207):
        ref = record(None, None, seed)
        if min(ref["count"]) > 0 and ref["bites"] > 0 and ref["bumps"] > 0 and len(ref["turns"]) > 500 \
                and any(w[2] > 0 for w in ref["writes"]) and any(w[2] < 0 for w in ref["writes"]):
            print(f"  rules game (hand rule, memory on, game seed {seed}): {told(ref)}")
            return ref
    raise SystemExit("no game with every kind of event in 200 seeds")


if __name__ == "__main__":
    torch.set_num_threads(1)
    brains = [json.loads(l) for path in sys.argv[1:] for l in Path(path).read_text().splitlines() if l.strip()]
    out = []
    for b in brains:
        assert b.get("world") == "needs" and b["learning"] in ("memory", "fixed"), "needs.py plays needs-world memory and fixed brains"
        cfg = (b["body"], b["learning"])
        br = dict(win=torch.tensor(b["win"]).view(K.H, K.E), wrec=torch.tensor(b["wrec"]).view(K.H, K.H),
                  thr=torch.tensor(b["thr"], dtype=torch.float64), bias=torch.tensor(b["bias"], dtype=torch.float64), tau=torch.tensor(b["tau"]))
        leak = K.board_of(br).start(1).leak.tolist()
        about = f"engine-evolved, {b['generations']} generations, seed {b['seed']}, {K.key(cfg)}"
        lives = [dict(name=f"{about}, game seed {seed}", body=cfg[0], learning=cfg[1], memory=cfg[1] == "memory", ticks=K.TICKS,
                      win=br["win"].tolist(), wrec=br["wrec"].tolist(), thr=br["thr"].tolist(), bias=br["bias"].tolist(), leak=leak,
                      tau=[K.TAUS[int(i)] for i in br["tau"]], reference=record(br, cfg, seed))
                 for seed in GAME_SEEDS]
        # of these games, keep the ones where the most happened: meals, drinks, poison, bites, bumps, memory writes
        busy = lambda l: sum(l["reference"]["count"]) * 10 + l["reference"]["bites"] + l["reference"]["bumps"] + 5 * len(l["reference"]["writes"])
        for l in sorted(lives, key=busy, reverse=True)[:KEEP]:
            out.append(l)
            print(f"  {l['name']}: {told(l['reference'])}")
    (HERE / "real_needs.json").write_text(json.dumps(dict(brains=out, rulesGame=rules_game())))
    print(f"-> {HERE / 'real_needs.json'}: {len(out)} lives and the rules game")
