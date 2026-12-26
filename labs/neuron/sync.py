"""The neuron files in this folder are COPIES of the ones in the Neural Networks Playground, where the neuron is
developed. This script makes the copies and checks they have not drifted.

    python3 labs/neuron/sync.py            # copy from the playground (needs the playground on this machine)
    python3 labs/neuron/sync.py --check    # exit 1 if a copy here, or its source there, has changed since the copy

Copied unchanged: universal_neuron.py, neurons.py, bio_neuron.py, circuits.py, bio_pattern_hebbian.py.
output_levels.py is copied WITHOUT its own benchmark (its `job` and `main`, and the image-test import they need),
because that benchmark pulls in the playground's datasets. Everything the neuron uses from it is kept.
"""
import hashlib
import json
import os
import sys
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLAYGROUND = Path(os.environ.get("NEURAL_PLAYGROUND", Path.home() / "GITHUB" / "Neural Networks Playground"))
sha = lambda text: hashlib.sha256(text.encode()).hexdigest()

SOURCE_CANDIDATES = {
    "universal_neuron.py": [
        Path("Universal Perceptron") / "Primitives" / "universal_neuron.py",
        Path("Archive") / "legacy_demos" / "demo_0_logic_neuron" / "universal_neuron.py",
        Path("demos") / "demo_0_logic_neuron" / "universal_neuron.py",
    ],
    "neurons.py": [
        Path("Universal Perceptron") / "Primitives" / "neurons.py",
        Path("Archive") / "legacy_demos" / "demo_0_logic_neuron" / "neurons.py",
        Path("demos") / "demo_0_logic_neuron" / "neurons.py",
    ],
    "circuits.py": [
        Path("Universal Perceptron") / "Primitives" / "circuits.py",
        Path("Archive") / "legacy_demos" / "demo_0_logic_neuron" / "circuits.py",
        Path("demos") / "demo_0_logic_neuron" / "circuits.py",
    ],
    "bio_neuron.py": [
        Path("Universal Bio-Perceptron") / "bio_neuron.py",
        Path("Archive") / "legacy_demos" / "demo_0_logic_neuron" / "bio_neuron.py",
        Path("demos") / "demo_0_logic_neuron" / "bio_neuron.py",
    ],
    "bio_pattern_hebbian.py": [
        Path("Archive") / "legacy_demos" / "demo_0_logic_neuron" / "bio_pattern_hebbian.py",
        Path("demos") / "demo_0_logic_neuron" / "bio_pattern_hebbian.py",
    ],
    "output_levels.py": [
        Path("Archive") / "legacy_demos" / "demo_1_handwritten_digits" / "output_levels.py",
        Path("demos") / "demo_1_handwritten_digits" / "output_levels.py",
    ],
}


def resolve_source(name: str) -> Path:
    for rel in SOURCE_CANDIDATES[name]:
        candidate = PLAYGROUND / rel
        if candidate.is_file():
            return candidate
    tried = ", ".join(str(PLAYGROUND / rel) for rel in SOURCE_CANDIDATES[name])
    raise FileNotFoundError(f"Could not locate {name} in Neural Networks Playground (tried: {tried})")


def sources():
    return {name: resolve_source(name).read_text() for name in SOURCE_CANDIDATES}


def trimmed(text):
    assert "import bitmap_test as B\n" in text and "\ndef job(" in text, "output_levels.py changed shape; update sync.py"
    return text.replace("import bitmap_test as B\n", "").split("\ndef job(")[0].rstrip() + "\n"


if __name__ == "__main__":
    src = sources()
    want = {n: (trimmed(t) if n == "output_levels.py" else t) for n, t in src.items()}
    if "--check" in sys.argv:
        rec = json.loads((HERE / "SOURCE.json").read_text())["sha256"]
        bad = [n for n in want if sha(src[n]) != rec[n]] + [n + " (the copy here)" for n in want if (HERE / n).read_text() != want[n]]
        print("in step with the playground" if not bad else "DRIFTED: " + ", ".join(bad))
        sys.exit(1 if bad else 0)
    for n, t in want.items():
        (HERE / n).write_text(t)
    (HERE / "SOURCE.json").write_text(json.dumps({
        "copied": str(date.today()),
        "from": "Neural Networks Playground (Universal Perceptron/Primitives, Universal Bio-Perceptron, Archive/legacy_demos)",
        "sha256": {n: sha(t) for n, t in src.items()},
    }, indent=1))
    print("copied", ", ".join(want))
