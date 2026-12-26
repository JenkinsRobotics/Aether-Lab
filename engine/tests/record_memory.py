"""Make engine/tests/real_memory.json: lives in the MEMORY WORLD played by the REAL Universal neuron.

The memory world is labs/games-worm/ep04_snake_memory/memory.py: the predator world plus a 4-slot memory in the
snake's body and 3 senses that read it. The brains here were evolved by the Rust engine (memory on and memory off),
and each is played in 12 games by the real neuron exactly as memory.play_real plays it (the 3 games where the most
happened are kept). One more game is steered by memory.hand_rule with the memory on, so that meals, the bonus,
poison, bites and bumps all happen. Recorded: every turn; at checkpoints the 20 senses, health, the 4 remembered
values and the loudest tone; and EVERY write to the memory (move, tone, value).
tests/replay.rs and src/engine/engine.test.ts replay them turn for turn.

    cd engine && cargo run --release --example brains memory > /tmp/brains.json
    python3 tests/record_memory.py /tmp/brains.json [more files: a JSON list, or JSON lines from examples/search.rs]
"""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "labs" / "games-worm" / "ep04_snake_memory"))

import torch  # noqa: E402

import memory as K  # noqa: E402

GAME_SEEDS, KEEP, MAX_MOVES, CHECK_EVERY = range(7, 19), 3, 1500, 50


def record(br, cfg, seed):
    """one game by the real neuron, as memory.play_real plays it (br None: steered by memory.hand_rule, memory on)."""
    on = br is None or cfg[1] == "memory"
    gm = K.Games(1, seed, memory=on)
    if br is not None:
        bd = K.board_of(br, cfg).start(1)
        pl = K.Plastic({k: t[None] for k, t in br.items()}, 1)
    out = dict(startDir=int(gm.dir[0]), seq=gm.seq[0].tolist(), bseq=gm.bseq[0].tolist(), colour=gm.colour[0].tolist(),
               hunter=int(gm.hunter[0]), turns=[], checks=[], writes=[])

    def check(move, x):
        out["checks"].append(dict(move=move, health=float(gm.health[0]), senses=x[0].tolist(), memory=gm.memory[0].tolist(),
                                  loudest=int(gm.loudest[0])))

    for move in range(MAX_MOVES):
        x = gm.senses()                                               # also hears which tone is loudest on this move
        if move % CHECK_EVERY == 0:
            check(move, x)
        if br is None:
            turn = K.hand_rule(gm)
        else:
            extra = torch.einsum("ghe,ge->gh", (pl.weights() - pl.base)[0].expand(1, K.INTER, K.E), x)
            feed = {f"s{e}": x[:, e] for e in range(K.E)} | {f"p{i}": extra[:, i] for i in range(K.INTER)}
            motor = 0
            for _ in range(cfg[3]):
                z = bd.tick(feed)
                motor = motor + z[f"n{K.MOTOR}"]
            zi = torch.stack([z[f"n{i}"] for i in range(K.INTER)], 1)
            pl.learn(x[None], zi[None], gm.felt[None])
            turn = motor.sign().long()
        loud = int(gm.loudest[0])
        out["turns"].append(int(turn[0]))
        gm.step(turn)
        if on and abs(float(gm.felt[0])) >= K.STRONG:                 # this move wrote to the memory
            out["writes"].append([move, loud, float(gm.memory[0, loud])])
        if not gm.alive.any():
            break
    check(len(out["turns"]), gm.senses())
    return dict(**out, life=int(gm.life[0]), alive=bool(gm.alive[0]), health=float(gm.health[0]), count=gm.count[0].tolist(),
                hurt=gm.hurt[0].tolist(), lived=gm.lived[0].tolist(), length=int(gm.length[0]), memory=gm.memory[0].tolist())


def told(ref):
    return (f"{len(ref['turns'])} turns, lived {ref['life']}, food / bonus / poison {ref['count']}, bites / bumps {torch.tensor(ref['hurt']).sum(0).tolist()}, "
            f"memory written {len(ref['writes'])} times ({sum(w[2] > 0 for w in ref['writes'])} good, {sum(w[2] < 0 for w in ref['writes'])} bad)")


def rules_game():
    """the first game steered by the hand rule in which everything happens and the memory holds good and bad"""
    for seed in range(7, 57):
        ref = record(None, None, seed)
        if min(ref["count"]) > 0 and min(torch.tensor(ref["hurt"]).sum(0).tolist()) > 0 and len(ref["turns"]) > 500 \
                and any(w[2] > 0 for w in ref["writes"]) and any(w[2] < 0 for w in ref["writes"]):
            print(f"  rules game (hand rule, memory on, game seed {seed}): {told(ref)}")
            return ref
    raise SystemExit("no game with every kind of event in 50 seeds")


if __name__ == "__main__":
    torch.set_num_threads(1)
    brains = []
    for path in sys.argv[1:]:
        text = Path(path).read_text()
        brains += json.loads(text) if text.lstrip().startswith("[") else [json.loads(l) for l in text.splitlines() if l.strip()]
    out = []
    for b in brains:
        cfg = (b["body"], b["learning"], "level", 4, "steady")
        assert b["learning"] in ("memory", "fixed"), "memory.py plays memory and fixed brains"
        br = dict(win=torch.tensor(b["win"]).view(K.H, K.E), wrec=torch.tensor(b["wrec"]).view(K.H, K.H),
                  thr=torch.tensor(b["thr"], dtype=torch.float64), bias=torch.tensor(b["bias"], dtype=torch.float64),
                  tau=torch.tensor(b["tau"]), plastic=torch.tensor(b["plastic"]).view(K.INTER, K.E),
                  rate=torch.tensor(b["rate"]), fade=torch.tensor(b["fade"]))
        leak = K.board_of(br, cfg).start(1).leak.tolist()
        about = f"engine-evolved{', %d generations, seed %d' % (b['generations'], b['seed']) if 'generations' in b else ''}, {K.key(cfg)}"
        lives = [dict(name=f"{about}, game seed {seed}", body=cfg[0], learning=cfg[1], memory=cfg[1] == "memory", ticks=cfg[3],
                      win=br["win"].tolist(), wrec=br["wrec"].tolist(), thr=br["thr"].tolist(), bias=br["bias"].tolist(), leak=leak,
                      tau=[K.TAUS[int(i)] for i in br["tau"]], plastic=br["plastic"].tolist(),
                      rate=K.RATES[int(br["rate"])] if br["rate"] >= 0 else 0, fade=K.FADES[int(br["fade"])], reference=record(br, cfg, seed))
                 for seed in GAME_SEEDS]
        # of these games, keep the ones where the most happened: meals, poison, bites, bumps, memory writes
        busy = lambda l: sum(l["reference"]["count"]) * 10 + sum(map(sum, l["reference"]["hurt"])) + 5 * len(l["reference"]["writes"])
        for l in sorted(lives, key=busy, reverse=True)[:KEEP]:
            out.append(l)
            print(f"  {l['name']}: {told(l['reference'])}")
    (HERE / "real_memory.json").write_text(json.dumps(dict(brains=out, rulesGame=rules_game())))
    print(f"-> {HERE / 'real_memory.json'}: {len(out)} lives and the rules game")
