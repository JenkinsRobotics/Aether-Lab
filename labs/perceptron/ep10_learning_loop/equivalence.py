"""
PERCEPTRON EPISODE 10, PART 3 - ARE THE PROGRAM AND THE WIRED NETWORK THE SAME LEARNER?

Both are given the same lives (the same seed: the same things, noise, deals, flips and endings) for all five tasks,
and compared trial by trial: did they make the same choice, and how far apart are the numbers they hold?
The decimal-synapse network is compared first (expected: every choice the same, stored values equal to rounding),
then the bank network, whose values move in steps of QUANTUM (expected: close, not equal).

What "to rounding" means here: the program adds Python decimals; the network adds the same numbers inside the neuron,
in a different order, and a neuron written with threshold 0 really has the threshold e^-30, the smallest
the neuron's threshold knob is given by Board. So a level neuron sends that much less than the program's number.

    python3 labs/perceptron/ep10_learning_loop/equivalence.py        # CPU, about 5 minutes
"""
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import network as N  # noqa: E402
import program as P  # noqa: E402

TASKS = {
    "T1 learn": (P.COLOURS, lambda L, s: P.life(L, s, P.T1_N)),
    "T2 retain": (P.COLOURS, lambda L, s: P.life(L, s, P.T2["n"], away=("red", P.T2["learn"], P.T2["back"]))),
    "T3 changed world": (P.COLOURS, lambda L, s: P.life(L, s, P.T3["n"], redeal_at=P.T3["change"])),
    "T4 goal flips": (P.COLOURS, lambda L, s: P.life(L, s, P.T4["n"], flips=P.T4["flips"])),
    "T5 across time": (P.HALL, lambda L, s: P.corridor(L, s, P.T5_N)),
}


def compare(store):
    out = {}
    for name, (things, run) in TASKS.items():
        t5 = things is P.HALL
        steps = same = whole = 0
        gap = pred = sur = 0.0
        margin, end_gap, first = float("inf"), [], []
        score = [[], []]
        for s in range(P.LIVES):
            a, b = run(P.Learner(things), s), run(N.Network(things, store=store), s)
            pick = (lambda r: r["pred"] > 0) if t5 else (lambda r: r["take"])       # T5 has no choice: compare the sign at the cue
            eq = [pick(x) == pick(y) for x, y in zip(a, b)]
            steps, same, whole = steps + len(eq), same + sum(eq), whole + all(eq)
            first.append(eq.index(False) + 1 if not all(eq) else None)
            gap = max(gap, max(abs(x["V"][k] - y["V"][k]) for x, y in zip(a, b) for k in things))
            pred = max(pred, max(abs(x["pred"] - y["pred"]) for x, y in zip(a, b)))
            sur = max(sur, max((abs(x["surprise"] - y["surprise"]) for x, y in zip(a, b)
                                if x["surprise"] is not None and y["surprise"] is not None), default=0.0))
            if not t5:
                margin = min(margin, min(abs(x["goal"] * x["pred"] + x["noise"]) for x in a))
                score[0] += [r["right"] for r in a]
                score[1] += [r["right"] for r in b]
            else:
                score[0] += [abs(r["pred"] - r["end"]) for r in a[32:]]
                score[1] += [abs(r["pred"] - r["end"]) for r in b[32:]]
            end_gap += [abs(a[-1]["V"][k] - b[-1]["V"][k]) for k in things]
        out[name] = dict(steps=steps, same=same, lives_identical=whole, max_value_gap=gap, max_prediction_gap=pred,
                         max_surprise_gap=sur, smallest_margin=None if t5 else margin, mean_end_gap=P.mean(end_gap),
                         program=P.mean(score[0]), network=P.mean(score[1]),
                         first_difference=[f for f in first if f is not None])
        o = out[name]
        print(f"  {name:17s} {o['same']:6d} of {o['steps']:6d}   {o['lives_identical']:2d} of {P.LIVES}   {o['max_value_gap']:11.3e}   "
              f"{o['max_prediction_gap']:11.3e}   {o['max_surprise_gap']:11.3e}   {o['mean_end_gap']:11.3e}   "
              + (f"{o['smallest_margin']:10.2e}" if not t5 else f"{'-':>10s}")
              + (f"   {100 * o['program']:6.1f}% / {100 * o['network']:6.1f}%" if not t5 else f"   {o['program']:7.3f} / {o['network']:7.3f}"), flush=True)
    return out


if __name__ == "__main__":
    torch.set_num_threads(1)
    R = {}
    head = ("  task              same choice         lives the    largest gap   largest gap   largest gap   mean gap in   smallest     right choices,\n"
            "                    (trial by trial)    same all     in a stored   in a          in a          the table     margin of    program / network\n"
            "                                        through      value         prediction    surprise      at the end    a choice     (T5: mean distance of the cue's\n"
            "                                                                                                                        prediction from the ending, passes 33-60)")
    for store, title in (("decimal", "THE PROGRAM against THE NETWORK WITH DECIMAL SYNAPSES"),
                         ("bank", f"THE PROGRAM against THE NETWORK WITH BANKS OF {N.BANK} SYNAPSES, each -1 / 0 / +1, steps of {N.QUANTUM}")):
        print(f"\nPART 3 - {title}   ({P.LIVES} lives per task, the same seeds for both)")
        print(head)
        R[store] = compare(store)
    print("\n  a choice is 'goal x prediction + noise > 0'; the smallest margin is the closest that sum came to 0 in any trial of the program.")
    print("  once a choice differs the two learners are no longer living the same life (a different outcome follows), so later trials differ for that reason too.")
    for name, o in R["bank"].items():
        if o["first_difference"]:
            print(f"  bank, {name}: lives with a differing choice {len(o['first_difference'])}; the first one at trial "
                  + ", ".join(str(f) for f in sorted(o["first_difference"])))
    P.save({"equivalence": R})
    print("\n-> results.json")
