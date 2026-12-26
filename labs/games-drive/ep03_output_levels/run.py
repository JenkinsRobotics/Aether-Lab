"""Games: Drive, episode 3: output levels. Level 2's road and brains, with other OUTPUT rules.
The game, the arms and the scoring are in ../drive.py (section "EPISODE 3"); this file runs them and writes
results.json and models/ in this folder.

    python3 labs/games-drive/ep03_output_levels/run.py            # evolve + score   (CPU, 2 processes)
    python3 labs/games-drive/ep03_output_levels/run.py score      # score the saved brains again
    python3 labs/games-drive/ep03_output_levels/run.py all 5      # a short trial run: 5 generations
    python3 labs/games-drive/ep03_output_levels/run.py tables     # results.json as the tables of LESSON.md
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import drive  # noqa: E402


def tables(path):
    R = json.loads(path.read_text())
    D, seeds = R["drivers"], ("seed 0", "seed 1", "seed 2")
    hand = next(k for k in D if k.startswith("hand"))
    arms = [k for k in D if k != hand]
    name = lambda a: a + (" (stand-in, not the real neuron)" if a not in drive.REAL_ARMS and a != hand else "")
    md = lambda head, rows: print("\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                                            + ["| " + " | ".join(map(str, r)) + " |" for r in rows]) + "\n")
    span = lambda v, f="{}": f.format(min(v)) if min(v) == max(v) else f.format(min(v)) + " to " + f.format(max(v))

    print("### The level as evolved: 10 m/s, no noise (mean of the 3 evolution seeds)\n")
    rows = [[name(hand), "-", f"{D[hand]['seed -']['distance']:.1f}", f"{D[hand]['seed -']['completed']:.1f}%", f"{D[hand]['seed -']['offset']:.3f}",
             f"{D[hand]['seed -']['steering_change']:.3f}", D[hand]["seed -"]["steering_values"], "-"]]
    for a in arms:
        m, s = D[a]["mean of seeds"], [D[a][k] for k in seeds]
        rows.append([name(a), span([x["neurons"] for x in s]) if a in drive.REAL_ARMS else "none", f"{m['distance']:.1f}", f"{m['completed']:.1f}%",
                     f"{m['offset']:.3f}", f"{m['steering_change']:.3f}", span([x["steering_values"] for x in s]),
                     (span([x["same"] for x in s]) + " of 200; " + span([x["same_and_offset_within_1mm"] for x in s]) + " of 200") if a in drive.REAL_ARMS else "-"])
    md(["Brain", "Real neurons", "Distance (m)", "Completed", "Offset from centre (m)", "Steer change", "Different steering values (range over seeds)",
        "Batched copy agrees: same distance; also same offset to 1 mm (range over seeds)"], rows)

    print("### Every evolution seed\n")
    md(["Brain", "Evo seed", "Distance (m)", "Worst road (m)", "Completed", "Offset (m)", "Steer change", "Links", "Different steering values",
        "to 2 decimals", "At full lock", "Exactly 0"],
       [[name(a), k[5:], f"{x['distance']:.1f}", f"{x['worst']:.1f}", f"{x['completed']:.1f}%", f"{x['offset']:.3f}", f"{x['steering_change']:.3f}",
         x.get("links", "-"), x["steering_values"], x["steering_values_to_0_01"], f"{x['full_lock_share']:.1f}%", f"{x['zero_share']:.1f}%"]
        for a in [hand] + arms for k, x in D[a].items() if k != "mean of seeds"])

    for key, title, cols in (("noise", "### Sensor noise the brains never met\n\nEach cell: roads completed, offset from the centre (m), steer change.\n", None),
                             ("speed", "### Speeds the brains never drove at\n\nEvolved at 10 m/s only. Each cell: roads completed, offset from the centre (m), steer change.\n", None)):
        print(title)
        T = R[key]
        cols = list(T[hand]["seed -"])
        cell = lambda c: f"{c['completed']:.1f}%, {c['offset']:.2f}, {c['steering_change']:.2f}"
        md(["Brain"] + [("Noise " if key == "noise" else "") + c + (" m/s" if key == "speed" else "") for c in cols],
           [[name(hand)] + [cell(T[hand]["seed -"][c]) for c in cols]]
           + [[name(a) + " (mean of 3 seeds)"] + [cell(T[a]["mean of seeds"][c]) for c in cols] for a in arms])
        print("Roads completed, per evolution seed:\n")
        md(["Brain", "Seed"] + cols, [[name(a), k[5:]] + [f"{T[a][k][c]['completed']:.1f}%" for c in cols] for a in arms for k in seeds])

    print("### What the neurons send\n\nShare of all outputs of the 18 inter and command neurons, every tick, on the test roads (mean of 3 seeds).\n")
    md(["Brain", "-0.95 or less", "-0.95 to -0.05", "-0.05 to 0.05", "0.05 to 0.95", "0.95 to 1.05", "above 1.05", "Exactly 0", "Exactly -1 or +1",
        "Size 0.4 to 0.8", "Mean level", "Mean size"],
       [[name(a)] + [f"{v:.1f}%" for v in L["ranges"]] + [f"{L['exactly_0']:.1f}%", f"{L['exactly_1']:.1f}%", f"{L['middle']:.1f}%", f"{L['mean']:.3f}", f"{L['mean_abs']:.3f}"]
        for a in arms for L in [D[a]["mean of seeds"]["levels"]]])
    print("Per evolution seed:\n")
    md(["Brain", "Seed", "-0.05 to 0.05", "0.05 to 0.95", "0.95 to 1.05", "Exactly 0", "Exactly -1 or +1", "Size 0.4 to 0.8", "Mean size"],
       [[name(a), k[5:], f"{L['ranges'][2]:.1f}%", f"{L['ranges'][3]:.1f}%", f"{L['ranges'][4]:.1f}%", f"{L['exactly_0']:.1f}%", f"{L['exactly_1']:.1f}%",
         f"{L['middle']:.1f}%", f"{L['mean_abs']:.3f}"] for a in arms for k in seeds for L in [D[a][k]["levels"]]])

    print("### The leaks evolution chose (capacitor bodies)\n\nNumber of the 18 inter and command neurons with each time constant, in ticks (0.05 = no leak).\n")
    taus = [str(t) for t in drive.TAUS]
    md(["Brain", "Seed"] + taus + ["Mean time constant (ticks)"],
       [[a, k[5:] if k != "mean of seeds" else "all 3"] + [x["leak_time_constants"][t] for t in taus] + [f"{x['mean_time_constant']:.2f}"]
        for a in arms if "leak_time_constants" in D[a]["seed 0"] for k in seeds + ("mean of seeds",) for x in [D[a][k]]])

    print("### Training curves\n\nScore of the best brain of a generation on that generation's 8 new roads (mean of 3 seeds).\n")
    gens = [k for k in R["training"][arms[0]]["seed mean"] if k.startswith("generation")]
    md(["Brain"] + ["Gen " + g.split()[1] for g in gens] + ["Mean of last 20", "Mean of the 20 before", "Slope per generation, last 20"],
       [[name(a)] + [f"{c[g]:.3f}" for g in gens] + [f"{c['mean_of_last_20']:.4f}", f"{c['mean_of_20_before']:.4f}", f"{c['slope_per_generation_last_20']:+.5f}"]
        for a in arms for c in [R["training"][a]["seed mean"]]])


if __name__ == "__main__":
    if sys.argv[1:2] == ["tables"]:
        tables(HERE / "results.json")
    else:
        drive.main_arms(HERE, sys.argv[1:])
