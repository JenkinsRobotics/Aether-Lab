"""Make engine/tests/real_prediction.json: lives in the PREDICTION WORLD played by the REAL Universal neuron.

The prediction world is labs/games-worm/ep07_prediction/prediction.py: the predator world, 20 senses, a critic that
predicts and is surprised, and plastic synapses taught by the surprise. The brains here were evolved by the Rust
engine, one or more of each arm (fixed, critic, critic + actor, raw reward), and each is played in 12 games by the
real neuron exactly as prediction.play_real plays it (the 3 games where the most happened are kept). The busiest
game of each learning brain is recorded twice more, with learning switched off from move 0 and frozen at move 100
(the ablations). Recorded: every turn; and at checkpoints (every 50 moves and at the end) the health, the critic's
17 weights, the plastic synapses' learned amounts added up, their sizes added up and how many hold a changed weight,
all as they are BEFORE that move; and the 20 senses the brain reads on that move, with p, delta and r of that move.
tests/replay_prediction.rs and src/engine/engine.test.ts replay them turn for turn.

    cd engine && for arm in 0 1 2 3; do cargo run --release --example search -- prediction $arm 7 80; done > /tmp/brains.jsonl
    python3 tests/record_prediction.py /tmp/brains.jsonl [more files of JSON lines from examples/search.rs]
"""
import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "labs" / "games-worm" / "ep07_prediction"))

import torch  # noqa: E402

import prediction as K  # noqa: E402

GAME_SEEDS, KEEP, MAX_MOVES, CHECK_EVERY, FROZEN_AT = range(7, 19), 3, 1500, 50, 100


def record(br, arm, seed, learn_until=None):
    """one game by the real neuron, as prediction.play_real plays it."""
    gm = K.Games(1, seed)
    bd = K.board_of(br).start(1)
    ln = K.Learner({k: t[None] for k, t in br.items()}, 1, arm, learn_until)
    out = dict(startDir=int(gm.dir[0]), seq=gm.seq[0].tolist(), bseq=gm.bseq[0].tolist(), colour=gm.colour[0].tolist(),
               hunter=int(gm.hunter[0]), learnUntil=learn_until, turns=[], checks=[])

    def before(move):
        return dict(move=move, health=float(gm.health[0]), w=ln.w[0, 0].tolist(), learned=float(ln.acc.sum()), learnedAbs=float(ln.acc.abs().sum()),
                    changed=int(((ln.weights() != ln.base) & (ln.mask > 0)).sum()) if ln.actor else 0)

    for move in range(MAX_MOVES):
        c = before(move) if move % CHECK_EVERY == 0 else None
        x, turn, zi = K.real_move(bd, ln, gm)
        if c:
            out["checks"].append(dict(c, senses=x[0].tolist(), p=float(ln.p[0, 0]), delta=float(ln.delta[0, 0]), r=float(ln.r[0, 0])))
        ln.learn(x[None], zi[None], gm.alive[None])
        out["turns"].append(int(turn[0]))
        gm.step(turn)
        if not gm.alive.any():
            break
    out["checks"].append(before(len(out["turns"])))
    return dict(**out, life=int(gm.life[0]), alive=bool(gm.alive[0]), health=float(gm.health[0]), count=gm.count[0].tolist(),
                hurt=gm.hurt[0].tolist(), lived=gm.lived[0].tolist(), length=int(gm.length[0]))


def told(ref):
    last = ref["checks"][-1]
    return (f"{len(ref['turns'])} turns, lived {ref['life']}, food / bonus / poison {ref['count']}, bites / bumps {torch.tensor(ref['hurt']).sum(0).tolist()}, "
            f"largest critic weight {max(abs(v) for v in last['w']):.3f}, synapses changed at the end {last['changed']}")


if __name__ == "__main__":
    torch.set_num_threads(1)
    brains = [json.loads(l) for path in sys.argv[1:] for l in Path(path).read_text().splitlines() if l.strip()]
    out = []
    for b in brains:
        assert b["world"] == "prediction"
        arm = b["arm"]
        br = dict(win=torch.tensor(b["win"]).view(K.H, K.E), wrec=torch.tensor(b["wrec"]).view(K.H, K.H),
                  thr=torch.tensor(b["thr"], dtype=torch.float64), bias=torch.tensor(b["bias"], dtype=torch.float64),
                  plastic=torch.tensor(b["plastic"]).view(K.INTER, K.E), rate=torch.tensor(b["rate"]), fade=torch.tensor(b["fade"]),
                  crate=torch.tensor(b["crate"]), gamma=torch.tensor(b["gamma"]))
        pick = lambda values, k: values[int(br[k])] if br[k] >= 0 else 0
        about = f"engine-evolved, {b['generations']} generations, seed {b['seed']}, {arm}"
        brain = dict(arm=arm, armNumber=K.ARMS.index(arm), ticks=K.TICKS, win=br["win"].tolist(), wrec=br["wrec"].tolist(), thr=br["thr"].tolist(),
                     bias=br["bias"].tolist(), leak=[math.exp(-1 / K.TAU)] * K.H, plastic=br["plastic"].tolist(),
                     rate=pick(K.RATES, "rate"), fade=pick(K.FADES, "fade"), criticRate=pick(K.CRATES, "crate"), gamma=pick(K.GAMMAS, "gamma"))
        lives = [dict(brain, name=f"{about}, game seed {seed}", gameSeed=seed, reference=record(br, arm, seed)) for seed in GAME_SEEDS]
        # of these games, keep the ones where the most happened: meals, poison, bites, bumps
        busy = lambda l: sum(l["reference"]["count"]) * 10 + sum(map(sum, l["reference"]["hurt"]))
        kept = sorted(lives, key=busy, reverse=True)[:KEEP]
        if arm != "fixed":                                            # the ablations, on the busiest game
            seed = kept[0]["gameSeed"]
            kept += [dict(brain, name=f"{about}, game seed {seed}, learning {'off' if until == 0 else f'frozen at move {until}'}", gameSeed=seed,
                          reference=record(br, arm, seed, until)) for until in (0, FROZEN_AT)]
        for l in kept:
            out.append(l)
            print(f"  {l['name']}: {told(l['reference'])}")
    (HERE / "real_prediction.json").write_text(json.dumps(dict(brains=out)))
    print(f"-> {HERE / 'real_prediction.json'}: {len(out)} lives")
