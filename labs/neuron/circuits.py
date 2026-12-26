"""
FIXED-WEIGHT CIRCUITS FROM NEURONS (user idea 2026-11-18: networks are nested like PLCs / circuit boards; electrical
circuits can be rebuilt as neurons with fixed weights).

Every part is ONE neuron of our universal neuron in its static step setting ("Trinary In, Perceptron (step)"):
    out = 1 if  sum(w_i x_i) - threshold > 0  else 0,     every weight w_i in {-1, 0, +1}  (nothing learned)
A Circuit is a board of such neurons wired by name. It runs SINGLE-CYCLE (the project standard): on every tick every
neuron updates at once from the previous tick's signals - so a signal needs one tick per gate it passes (gate delay),
and wiring a neuron to itself gives memory.
Library (each a function that adds its neurons to a board):
  gates       NOT, AND, OR, NAND, NOR (1 neuron each), XOR (3 neurons, 2 layers)
  arithmetic  half adder, full adder, 4-bit ripple-carry adder
  routing     2-to-1 multiplexer; 2-bit comparator (A > B)
  memory      latch: 1 neuron wired to itself (set / reset / hold)
  timing      clock: 1 neuron inhibiting itself (toggles every tick)
  counting    count-to-N: a chain of latches, stage k sets on an event when stage k-1 is already set

    python3 circuits.py        # every circuit checked against its full truth table (exhaustive)
"""
import itertools


class Circuit:
    def __init__(self):
        self.neurons, self.state = {}, {}

    def neuron(self, name, weights, threshold):
        assert all(w in (-1, 0, 1) for w in weights.values()), f"{name}: weights must be -1 / 0 / +1"
        self.neurons[name] = (weights, threshold)
        self.state[name] = 0
        return name

    def tick(self, inputs):
        """one cycle: every neuron reads the PREVIOUS signals (inputs are held this tick)."""
        sig = {**self.state, **inputs}
        if not getattr(self, "_checked", False):                              # every wire must exist (no silent 0s)
            missing = {src for ws, _ in self.neurons.values() for src in ws} - set(sig)
            assert not missing, f"unknown wires: {sorted(missing)}"
            self._checked = True
        self.state = {n: int(sum(w * sig.get(s, 0) for s, w in ws.items()) - th > 0) for n, (ws, th) in self.neurons.items()}
        return self.state

    def settle(self, inputs, ticks):
        for _ in range(ticks):
            self.tick(inputs)
        return self.state


# ---- gates (1 neuron) ----
def NOT(c, n, a):        return c.neuron(n, {a: -1}, -0.5)
def AND(c, n, a, b):     return c.neuron(n, {a: 1, b: 1}, 1.5)
def OR(c, n, a, b):      return c.neuron(n, {a: 1, b: 1}, 0.5)
def NAND(c, n, a, b):    return c.neuron(n, {a: -1, b: -1}, -1.5)
def NOR(c, n, a, b):     return c.neuron(n, {a: -1, b: -1}, -0.5)


def XOR(c, n, a, b):                                                          # 3 neurons: OR and not AND
    o, d = OR(c, n + ".or", a, b), AND(c, n + ".and", a, b)
    return c.neuron(n, {o: 1, d: -1}, 0.5)


# ---- arithmetic ----
def half_adder(c, n, a, b):
    return XOR(c, n + ".sum", a, b), AND(c, n + ".carry", a, b)


def full_adder(c, n, a, b, cin):
    s1, c1 = half_adder(c, n + ".h1", a, b)
    s, c2 = half_adder(c, n + ".h2", s1, cin)
    return s, OR(c, n + ".carry", c1, c2)


def adder4(c, n, A, Bs):
    carry, out = None, []
    for i in range(4):
        if carry is None:
            s, carry = half_adder(c, f"{n}.b{i}", A[i], Bs[i])
        else:
            s, carry = full_adder(c, f"{n}.b{i}", A[i], Bs[i], carry)
        out.append(s)
    return out, carry


# ---- routing ----
def mux2(c, n, a, b, sel):                                                    # sel 0 -> a, sel 1 -> b
    pa = c.neuron(n + ".a", {a: 1, sel: -1}, 0.5)                             # a AND NOT sel
    pb = AND(c, n + ".b", b, sel)
    return OR(c, n, pa, pb)


def greater2(c, n, A, Bs):                                                    # A = (a1 a0) > B = (b1 b0)
    hi = c.neuron(n + ".hi", {A[1]: 1, Bs[1]: -1}, 0.5)                       # a1 AND NOT b1
    eq_hi = c.neuron(n + ".eqhi", {n + ".x1": -1}, -0.5)                      # NOT (a1 XOR b1)
    XOR(c, n + ".x1", A[1], Bs[1])
    lo = c.neuron(n + ".lo", {A[0]: 1, Bs[0]: -1}, 0.5)                       # a0 AND NOT b0
    both = AND(c, n + ".both", eq_hi, lo)
    return OR(c, n, hi, both)


# ---- memory, timing, counting ----
def latch(c, n, set_, reset):
    """Q next = 1 if set + Q - reset > 0.5: set -> 1, reset -> 0, neither -> holds, both -> holds."""
    return c.neuron(n, {set_: 1, n: 1, reset: -1}, 0.5)


def clock(c, n):
    return c.neuron(n, {n: -1}, -0.5)                                         # NOT of itself: 0 1 0 1 ...


def counter(c, n, event, reset, N):
    """stage 1 sets on the first event; stage k sets on an event when stage k-1 was already set (and holds)."""
    stages = [c.neuron(f"{n}.1", {event: 1, f"{n}.1": 1, reset: -1}, 0.5)]
    for k in range(2, N + 1):
        prev = stages[-1]
        stages.append(c.neuron(f"{n}.{k}", {event: 1, prev: 1, f"{n}.{k}": 1, reset: -1}, 1.5))
    return stages                                                              # stages[k-1] = "at least k events"


# ---- exhaustive checks ----
def check():
    ok = []
    gates = {"NOT": (NOT, 1, lambda a: 1 - a), "AND": (AND, 2, lambda a, b: a & b), "OR": (OR, 2, lambda a, b: a | b),
             "NAND": (NAND, 2, lambda a, b: 1 - (a & b)), "NOR": (NOR, 2, lambda a, b: 1 - (a | b)), "XOR": (XOR, 2, lambda a, b: a ^ b)}
    for name, (fn, k, truth) in gates.items():
        c = Circuit()
        fn(c, "g", *["x0", "x1"][:k])
        for xs in itertools.product((0, 1), repeat=k):
            got = c.settle({f"x{i}": v for i, v in enumerate(xs)}, 3)["g"]
            assert got == truth(*xs), (name, xs, got)
        ok.append(f"{name} ({len(c.neurons)} neuron{'s' if len(c.neurons) > 1 else ''})")
    c = Circuit()
    s, co = full_adder(c, "fa", "a", "b", "ci")
    for a, b, ci in itertools.product((0, 1), repeat=3):
        st = c.settle({"a": a, "b": b, "ci": ci}, 6)
        assert st[s] + 2 * st[co] == a + b + ci
    ok.append(f"full adder ({len(c.neurons)} neurons, 8 cases)")
    c = Circuit()
    A, Bs = [f"a{i}" for i in range(4)], [f"b{i}" for i in range(4)]
    out, carry = adder4(c, "add", A, Bs)
    for x, y in itertools.product(range(16), repeat=2):
        st = c.settle({**{A[i]: x >> i & 1 for i in range(4)}, **{Bs[i]: y >> i & 1 for i in range(4)}}, 16)
        assert sum(st[o] << i for i, o in enumerate(out)) + (st[carry] << 4) == x + y, (x, y)
    ok.append(f"4-bit adder ({len(c.neurons)} neurons, all 256 sums)")
    c = Circuit()
    m = mux2(c, "mux", "a", "b", "s")
    for a, b, s_ in itertools.product((0, 1), repeat=3):
        assert c.settle({"a": a, "b": b, "s": s_}, 3)[m] == (b if s_ else a)
    ok.append(f"multiplexer ({len(c.neurons)} neurons)")
    c = Circuit()
    g = greater2(c, "gt", ["a0", "a1"], ["b0", "b1"])
    for x, y in itertools.product(range(4), repeat=2):
        assert c.settle({"a0": x & 1, "a1": x >> 1, "b0": y & 1, "b1": y >> 1}, 5)[g] == int(x > y), (x, y)
    ok.append(f"2-bit comparator ({len(c.neurons)} neurons, 16 cases)")
    c = Circuit()
    q = latch(c, "q", "S", "R")
    seq = [({"S": 1, "R": 0}, 1), ({"S": 0, "R": 0}, 1), ({"S": 0, "R": 0}, 1), ({"S": 0, "R": 1}, 0), ({"S": 0, "R": 0}, 0),
           ({"S": 1, "R": 0}, 1), ({"S": 1, "R": 1}, 1)]
    for inp, want in seq:
        assert c.tick(inp)[q] == want, (inp, want)
    ok.append("latch (1 neuron: set / hold / reset / hold / set / both = hold)")
    c = Circuit()
    k = clock(c, "clk")
    assert [c.tick({})[k] for _ in range(6)] == [1, 0, 1, 0, 1, 0]
    ok.append("clock (1 neuron, toggles every tick)")
    c = Circuit()
    st = counter(c, "cnt", "e", "r", 3)
    pattern = [1, 0, 0, 1, 0, 0, 0, 1, 0, 0]                                   # 3 events, spaced
    seen = []
    for e in pattern:
        seen.append(c.tick({"e": e, "r": 0})[st[2]])
    assert seen.index(1) == 7 + 1 - 1 and all(seen[seen.index(1):]), seen         # "3 events" sets on the 3rd and holds
    c.tick({"e": 0, "r": 1})
    assert c.state[st[0]] == c.state[st[2]] == 0
    ok.append(f"count-to-3 ({len(st)} neurons; sets on the 3rd event, holds, resets)")
    for line in ok:
        print("  OK  " + line)
    return ok


if __name__ == "__main__":
    check()
