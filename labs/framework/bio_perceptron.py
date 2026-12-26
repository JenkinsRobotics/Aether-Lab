"""
UNIVERSAL BIO-PERCEPTRON - the front door. The code itself lives in demos/demo_0_logic_neuron/ (bio_neuron.py: the
membrane; universal_neuron.py: the neuron with body="bio"; single_cycle.py: stacked networks), where every demo
imports it from; this file gathers the bio settings in one place.

    from bio_perceptron import SETTINGS, make, network
    layer = make("JR-Bio-BitNet", 784, 256)        # one layer of bio-perceptrons in a named setting
    net = network("JR-Bio-Spike-Cap", 784, 10)     # a single-cycle network of them

    python3 bio_perceptron.py     # list every setting, then prove the passive ones equal their originals exactly
"""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_D0 = _ROOT / "demos" / "demo_0_logic_neuron"
if not _D0.exists():
    _D0 = _ROOT / "Archive" / "legacy_demos" / "demo_0_logic_neuron"
sys.path.insert(0, str(_D0))
import universal_neuron as U  # noqa: E402
import single_cycle as S  # noqa: E402

SETTINGS = {n: c for n, c in U.CONFIGS.items() if c.get("body") == "bio"}


def kind(cfg):
    if (cfg.get("bio_knobs") or {}).get("g_Na", 1) != 0:
        return "active: spikes emerge"
    return "passive + leaky" if cfg.get("memory", True) else "passive + instant"


def make(name, n_in, h):
    return U.Universal(n_in, h, **SETTINGS[name])


def network(name, n_in, n_out, **kw):
    return S.SingleCycleNet(name, n_in, n_out, **kw)


if __name__ == "__main__":
    print("Universal Bio-Perceptron settings:")
    for n, c in SETTINGS.items():
        twin = U.TWINS.get(n) or {"JR-Bio-Step": "Trinary In, Perceptron (step)", "JR-Bio-BitNet": "JR-BitNet",
                                  "JR-Bio-BitNet-b1.58": "JR-BitNet-b1.58", "JR-Bio-TrinaryIO": "TrinaryIO"}.get(n, "-")
        print(f"  {n:22s} {kind(c):24s} output {c['out']:12s} matches {twin}")
    U.check_fold()
    U.check()
