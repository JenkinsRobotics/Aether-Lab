"""Make engine/tests/real_sizes.json: lives of brains of OTHER SIZES AND STRUCTURES, played by the REAL Universal neuron.

The brain's size and structure are a setting of the engine (net.rs `Shape`: worm, deep, dense, modular; any number
of inter and command neurons). Its Python specification is labs/games-worm/ep06_brain_sizes/sizes.py - episode 4's
memory world with `board_of` / `play_real` / `masks` taking the same shape. The brains here were evolved by the Rust
engine (engine/examples/sizes.rs), and each is played in 12 memory-world games by the real neuron exactly as
sizes.play_real plays it (the 2 games where the most happened are kept). Recorded: every turn; at checkpoints the 20
senses, health, the 4 remembered values, the loudest tone and what the plastic synapses have learned; and EVERY write
to the memory (move, tone, value). tests/replay_sizes.rs and src/engine/engine.test.ts replay them turn for turn.

    cd engine && cargo run --release --example sizes -- 24 12 deep 0 0 1 0 0 7 60 >> /tmp/shapes.jsonl     (and so on)
    python3 tests/record_sizes.py /tmp/shapes.jsonl [more files of JSON lines from examples/sizes.rs]

A line with "keep": n keeps n games instead of 2; a line with "about" says where the brain is from.
"""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "labs" / "games-worm" / "ep06_brain_sizes"))

import torch  # noqa: E402

import sizes as K  # noqa: E402

GAME_SEEDS, KEEP, MAX_MOVES, CHECK_EVERY = range(7, 19), 2, 1500, 50


def record(br, cfg, shape, seed):
    """one game by the real neuron, as sizes.play_real plays it."""
    on = cfg[1] == "memory"
    gm = K.Games(1, seed, memory=on)
    bd = K.board_of(br, cfg, shape).start(1)
    pl = K.Plastic({k: t[None] for k, t in br.items()}, 1, shape)
    out = dict(startDir=int(gm.dir[0]), seq=gm.seq[0].tolist(), bseq=gm.bseq[0].tolist(), colour=gm.colour[0].tolist(),
               hunter=int(gm.hunter[0]), turns=[], checks=[], writes=[])

    def check(move, x):
        changed = int(((pl.weights() != pl.base) & (pl.mask > 0)).sum()) if pl.on else 0
        out["checks"].append(dict(move=move, health=float(gm.health[0]), senses=x[0].tolist(), memory=gm.memory[0].tolist(),
                                  loudest=int(gm.loudest[0]), learned=float(pl.acc.sum()), learnedAbs=float(pl.acc.abs().sum()), changed=changed))

    for move in range(MAX_MOVES):
        x = gm.senses()                                               # also hears which tone is loudest on this move
        if move % CHECK_EVERY == 0:
            check(move, x)
        turn, zi = K.real_turn(bd, pl, x, cfg, shape)
        pl.learn(x[None], zi[None], gm.felt[None])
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
            f"memory written {len(ref['writes'])} times, most synapses changed {max(c['changed'] for c in ref['checks'])}")


if __name__ == "__main__":
    torch.set_num_threads(1)
    lines = [json.loads(l) for path in sys.argv[1:] for l in Path(path).read_text().splitlines() if l.strip()]
    out = []
    for b in lines:
        shape = K.shape_of(b)
        cfg = (b["body"], b["learning"], "level", 4, "steady")
        br = K.tensors(b, shape)
        assert K.outside(br, shape) == 0, "a wire outside the structure"
        leak = K.board_of(br, cfg, shape).start(1).leak.tolist()
        name = f"{shape.name} ({shape.h} neurons), {b['learning']}, {b['body']}, " + b.get("about", f"engine-evolved, {b['generations']} generations, seed {b['seed']}")
        lives = [(seed, record(br, cfg, shape, seed)) for seed in GAME_SEEDS]
        # of these games, keep the ones where the most happened: meals, poison, bites, bumps, memory writes, synapses changed
        busy = lambda l: sum(l[1]["count"]) * 10 + sum(map(sum, l[1]["hurt"])) + 5 * len(l[1]["writes"]) + max(c["changed"] for c in l[1]["checks"])
        kept = sorted(lives, key=busy, reverse=True)[:b.get("keep", KEEP)]
        out.append(dict(name=name, inter=shape.inter, command=shape.command, motor=shape.motor, structure=shape.structure,
                        structureNumber=K.STRUCTURES.index(shape.structure), middle=shape.middle, loops=shape.loops, neurons=shape.h,
                        body=cfg[0], learning=cfg[1], memory=cfg[1] == "memory", ticks=cfg[3],
                        win=br["win"].tolist(), wrec=br["wrec"].tolist(), thr=br["thr"].tolist(), bias=br["bias"].tolist(), leak=leak,
                        tau=[K.TAUS[int(i)] for i in br["tau"]], plastic=br["plastic"].tolist(),
                        rate=K.RATES[int(br["rate"])] if br["rate"] >= 0 else 0, fade=K.FADES[int(br["fade"])],
                        mayRead=K.masks(shape)[1].long().tolist(), maySense=K.masks(shape)[0][:, 0].long().tolist(),
                        lives=[dict(gameSeed=seed, reference=ref) for seed, ref in kept]))
        for seed, ref in kept:
            print(f"  {name}, game seed {seed}: {told(ref)}", flush=True)
    (HERE / "real_sizes.json").write_text(json.dumps(dict(brains=out), separators=(",", ":")))
    print(f"-> {HERE / 'real_sizes.json'}: {sum(len(b['lives']) for b in out)} lives of {len(out)} brains")
