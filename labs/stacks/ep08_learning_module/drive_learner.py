"""
STACKS EPISODE 8, PART 3 - THE LEARNING STACK DRIVES THE CAR OF GAMES: DRIVE (level 2, curved roads).

The game, the car, the six analogue senses and the test roads are those of labs/games-drive/drive.py, imported and
not changed. Nothing is evolved and nothing about steering is written in: the standard module (module.py) starts
with an empty table and learns while it drives, from one number per step.

  options    5 steering commands: -1, -0.5, 0, +0.5, +1 (+ = left)
  cues       level 1: for each option, each of the 6 senses read through BINS overlapping bins (a sense between two
             bin centres switches both on, in proportion), plus one cue that is always on. 5 x (6 x BINS + 1) entries.
             level 2 (two arms): pairs of level-1 cues. "grows pairs" lets the module make them where its surprise
             stays high; "all pairs" names every pair of bins of two different senses from the start.
  outcome    every step: -(distance from the centre) / HALF, so 0 on the centre line and -1 at the edge;
             leaving the road: -CRASH once, and the road ends. Reaching the 400 m cap ends the road with nothing.
  constants  RATE 0.2, FADE 0.8, GAMMA 0.9 (it cares about roughly the next 10 steps = 10 m), curiosity: on 1 step
             in 50 a random command is taken instead of the best one.
  a life     ROADS roads one after another (each its own curves and start), the table kept. Then learning and
             curiosity are switched off and it drives drive.py's 200 test roads, the ones every brain of Games: Drive
             was scored on, next to the hand-written rule on the same roads (run here, not copied).

    python3 labs/stacks/ep08_learning_module/drive_learner.py          # CPU, 3 processes, some minutes
    python3 labs/stacks/ep08_learning_module/drive_learner.py 20       # a short trial: 20 roads per life
"""
import json
import random
import sys
from multiprocessing import Pool
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "games-drive")]
import drive as DR  # noqa: E402
from module import Module  # noqa: E402

COMMANDS = (-1.0, -0.5, 0.0, 0.5, 1.0)
BINS, RATE, FADE, GAMMA, CRASH, EXPLORE, TINY, BIG = 7, 0.2, 0.8, 0.9, 10.0, 0.02, 1e-6, 1e6
ROADS, SEEDS, LEVEL = 200, (0, 1, 2), 2
STRETCHES = (10, 25, 50, 100, 200)
LOW, HIGH = (0.2,) * 5 + (-1.0,), (1.0,) * 5 + (1.0,)                 # the range of each sense: 5 rays, the steering angle
ARMS = {"level 1 only": dict(), "grows pairs": dict(grow=True, grow_after=200, grow_above=0.05, max_pairs=4000),
        "all pairs": dict(named=True)}


def singles(x):
    """6 senses -> the level-1 cues that are on, without the option: {(sense, bin): strength}."""
    on = {}
    for i, v in enumerate(x):
        p = (min(max(v, LOW[i]), HIGH[i]) - LOW[i]) / (HIGH[i] - LOW[i]) * (BINS - 1)
        b = min(int(p), BINS - 2)
        on[(i, b)], on[(i, b + 1)] = 1.0 - (p - b), p - b
    return {k: s for k, s in on.items() if s > 0.0}


def options(x, named):
    on = singles(x)
    if named:                                                         # level 2, named: every pair of two different senses
        keys = sorted(on)
        on.update({(a, b): on[a] * on[b] for n, a in enumerate(keys) for b in keys[n + 1:] if a[0] != b[0]})
    on["always"] = 1.0
    return [{f"{c}|{k}": s for k, s in on.items()} for c in range(len(COMMANDS))]


def drive_road(M, rd, rng, named, explore):
    """one road, learning (if M.learning). -> metres driven, mean distance from the centre, mean steering change."""
    outcome, seen = 0.0, 0.0
    while True:
        x = [float(v) for v in rd.senses()[0]]
        noise = [rng.uniform(-TINY, TINY) for _ in COMMANDS]
        if rng.random() < explore:
            noise[rng.randrange(len(COMMANDS))] = BIG
        pick, _, _ = M.moment(options(x, named), 1, noise, outcome)
        rd.step(torch.tensor([COMMANDS[pick]], dtype=DR.D))
        if not bool(rd.alive[0]):
            M.moment([], 1, None, -CRASH)
            break
        outcome = -(float(rd.off_sum[0]) - seen) / DR.HALF            # this step's distance from the centre
        seen = float(rd.off_sum[0])
        if int(rd.steps[0]) >= DR.steps_to_cap(rd.speed):
            M.moment([], 1, None, outcome)
            break
    n = max(int(rd.steps[0]), 1)
    return n * rd.speed * DR.DT, float(rd.off_sum[0]) / n, float(rd.du_sum[0]) / n


def test(M, named, noise=0.0):
    """the 200 test roads of Games: Drive, all cars at once, table frozen, no curiosity."""
    was, M.learning = M.learning, False

    def control(x):
        u = []
        for row in x.tolist():
            opts = [M.expand(o) for o in options(row, named)]
            w = [M.worth(o) for o in opts]
            u.append(COMMANDS[max(range(len(w)), key=lambda i: (w[i], -abs(i - 2)))])   # a tie goes to the gentler command
        return torch.tensor(u, dtype=DR.D)

    rd = DR.play(DR.Roads(DR.TEST_ROADS, LEVEL, DR.TEST_SEED + LEVEL), control, noise)
    M.learning = was
    return DR.stats(rd)


def life(job):
    arm, seed, roads = job
    kw = dict(ARMS[arm])
    named = kw.pop("named", False)
    M, rng = Module(rate=RATE, fade=FADE, gamma=GAMMA, **kw), random.Random(seed)
    rows, curve, a = [], {}, 0
    for r in range(roads):
        rd = DR.Roads(1, LEVEL, 10_000 * (seed + 1) + r)
        rows.append(drive_road(M, rd, rng, named, EXPLORE))
        if r + 1 in STRETCHES:
            part = rows[a:r + 1]
            curve[r + 1] = dict(distance=sum(p[0] for p in part) / len(part), completed=100 * sum(p[0] >= DR.CAP - 1e-6 for p in part) / len(part),
                                offset=sum(p[1] for p in part) / len(part))
            a = r + 1
    steps = sum(p[0] for p in rows) / (DR.V * DR.DT)
    return dict(arm=arm, seed=seed, curve=curve, after=test(M, named), noisy=test(M, named, 0.05), entries=M.entries(), pairs=len(M.pairs),
                updates_per_step=M.updates / max(steps, 1), steps=steps)


def mean(xs):
    return sum(xs) / len(xs)


def main():
    roads = int(sys.argv[1]) if len(sys.argv) > 1 else ROADS
    torch.set_num_threads(1)
    jobs = [(arm, s, roads) for arm in ARMS for s in SEEDS]
    with Pool(3) as pool:
        lives = pool.map(life, jobs)
    empty = test(Module(), False)
    kp = 4.0                                                           # the KP Games: Drive's own sweep chose (its LESSON.md)
    hand = DR.stats(DR.real_run(kp, None, LEVEL))
    hand_noisy = DR.stats(DR.real_run(kp, None, LEVEL, noise=0.05))
    line = lambda name, s, extra="": print(f"  {name:34s} {s['distance']:8.1f} {s['completed']:9.1f}% {s['offset']:10.3f} {s['steering_change']:10.3f}  {extra}")
    print(f"DRIVE, level 2 - the standard learning module, {roads} roads per life, {len(SEEDS)} lives per arm (seeds {SEEDS}).")
    print(f"\nAFTER THE LIFE, on the {DR.TEST_ROADS} test roads of Games: Drive (learning and curiosity off)")
    print("  driver                               metres  completed   off centre  steer change  table entries, pairs made")
    for arm in ARMS:
        for x in (v for v in lives if v["arm"] == arm):
            line(f"{arm}, life {x['seed']}", x["after"], f"{x['entries']}, {x['pairs']}")
    line("empty table (control)", empty)
    line(f"hand-written rule (KP {kp})", hand)
    print("\nTHE SAME, with sensor noise 0.05 added to every sense")
    for arm in ARMS:
        for x in (v for v in lives if v["arm"] == arm):
            line(f"{arm}, life {x['seed']}", x["noisy"])
    line(f"hand-written rule (KP {kp})", hand_noisy)
    print("\nTHE LEARNING CURVE during the life (curiosity on): metres driven per road, and % of roads driven to the 400 m cap; mean of the lives")
    print("  arm               " + "".join(f"   roads to {b:<4d}  " for b in STRETCHES if b <= roads))
    for arm in ARMS:
        L = [x for x in lives if x["arm"] == arm]
        print(f"  {arm:16s}  " + "".join(f"  {mean([x['curve'][b]['distance'] for x in L]):6.1f} m {mean([x['curve'][b]['completed'] for x in L]):5.1f}%"
                                         for b in STRETCHES if b <= roads))
    print("\nWORK - table entries changed per step, mean of the lives")
    for arm in ARMS:
        print(f"  {arm:16s} {mean([x['updates_per_step'] for x in lives if x['arm'] == arm]):8.1f}")
    out = HERE / "results.json"
    data = json.loads(out.read_text()) if out.exists() else {}
    data["drive" if roads == ROADS else f"drive trial {roads}"] = dict(roads=roads, lives=lives, empty_table=empty, hand_rule=hand, hand_rule_noise=hand_noisy)
    out.write_text(json.dumps(data, indent=1))


if __name__ == "__main__":
    main()
