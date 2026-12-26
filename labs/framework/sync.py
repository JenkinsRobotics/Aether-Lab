"""The Omni Brain framework in this folder is a COPY of the one in the Neural Networks Playground, where it is
developed (`Universal Networks/universal_networks`), plus the Playground files it imports. This script makes the copy
and checks it has not drifted. The neuron files it also needs come from `labs/neuron/` (see `labs/neuron/sync.py`).

    python3 labs/framework/sync.py            # copy from the playground (needs the playground on this machine)
    python3 labs/framework/sync.py --check    # exit 1 if a copy here, or its source there, has changed since the copy

Episodes load it with `import framework_path` (labs/framework_path.py), then `import universal_networks`.
Copied unchanged, except the few lines in PATCHES (each one only tells a file where its data sits in this folder).
Data files the code reads when imported are copied into `artifacts/`. Saved weights (the Playground's `Models/`) are not
copied.
"""
import hashlib
import json
import os
import sys
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLAYGROUND = Path(os.environ.get("NEURAL_PLAYGROUND", Path.home() / "GITHUB" / "Neural Networks Playground"))
UN = Path("Universal Networks")
EMERGE = UN / "Brain & Robotics Demos" / "Emergence Demos"
sha = lambda text: hashlib.sha256(text.encode()).hexdigest()

# the files `import universal_networks` loads from the Playground, beyond the package and labs/neuron
EXTRA = {
    "modules.py": Path("Universal Bio-Perceptron") / "modules.py",
    "bio_perceptron.py": Path("Universal Bio-Perceptron") / "bio_perceptron.py",
    "single_cycle.py": Path("Archive") / "legacy_demos" / "demo_0_logic_neuron" / "single_cycle.py",
    "ladder_v1_mlp.py": Path("Archive") / "legacy_demos" / "demo_1_handwritten_digits" / "ladder_v1_mlp.py",
    "all_designs_mlp.py": Path("Archive") / "legacy_demos" / "demo_1_handwritten_digits" / "all_designs_mlp.py",
    "pair_monitor.py": UN / "Column & Stack Demos" / "demo_13_pair_monitor" / "pair_monitor.py",
    "specialist_column.py": UN / "Column & Stack Demos" / "demo_14_specialist_column" / "specialist_column.py",
    "embodied_organism_maze.py": EMERGE / "demo_18_embodied_organism_maze" / "embodied_organism_maze.py",
    "standard_brain_v3.py": EMERGE / "demo_24_unified_cortex_lifespan_v3" / "standard_brain_v3.py",
    "standard_brain_v4.py": EMERGE / "demo_25_sparse_concept_language_brain_v4" / "standard_brain_v4.py",
}

# data files read at import time: {name in artifacts/: source in the Playground}
DATA = {"bio_pattern_hebbian.json": Path("Archive") / "legacy_demos" / "demo_0_logic_neuron" / "artifacts" / "bio_pattern_hebbian.json"}
# {file: [(text in the Playground, text here)]}; sync fails loudly if the Playground text moves
PATCHES = {"modules.py": [('C = json.loads(_HEBB_JSON.read_text())["C"]',
                           'if (Path(__file__).resolve().parent / "artifacts" / "bio_pattern_hebbian.json").exists():  # Aether Lab copy\n'
                           '    _HEBB_JSON = Path(__file__).resolve().parent / "artifacts" / "bio_pattern_hebbian.json"\n'
                           'C = json.loads(_HEBB_JSON.read_text())["C"]')]}


def patched(name, text):
    for old, new in PATCHES.get(name, []):
        assert text.count(old) == 1, f"{name} changed shape around {old!r}; update PATCHES in sync.py"
        text = text.replace(old, new)
    return text


def sources():
    """{path here (relative): source path in the Playground}"""
    pkg = PLAYGROUND / UN / "universal_networks"
    if not pkg.is_dir():
        raise FileNotFoundError(f"Neural Networks Playground framework not found at {pkg} (set NEURAL_PLAYGROUND)")
    out = {f"universal_networks/{p.name}": p for p in sorted(pkg.glob("*.py"))}
    out.update({name: PLAYGROUND / rel for name, rel in EXTRA.items()})
    out.update({f"artifacts/{name}": PLAYGROUND / rel for name, rel in DATA.items()})
    return out


if __name__ == "__main__":
    src = {n: p.read_text() for n, p in sources().items()}
    want = {n: patched(n, t) for n, t in src.items()}
    if "--check" in sys.argv:
        rec = json.loads((HERE / "SOURCE.json").read_text())["sha256"]
        here = {str(p.relative_to(HERE)) for p in HERE.rglob("*") if p.is_file() and "__pycache__" not in p.parts} - {"sync.py", "SOURCE.json"}
        bad = sorted({n for n in src if sha(src[n]) != rec.get(n)} | (set(rec) ^ set(src)) |
                     {n + " (the copy here)" for n in src if not (HERE / n).is_file() or (HERE / n).read_text() != want[n]} |
                     {n + " (extra file here)" for n in here - set(src)})
        print("in step with the playground" if not bad else "DRIFTED: " + ", ".join(bad))
        sys.exit(1 if bad else 0)
    for n, t in want.items():
        (HERE / n).parent.mkdir(parents=True, exist_ok=True)
        (HERE / n).write_text(t)
    (HERE / "SOURCE.json").write_text(json.dumps({
        "copied": str(date.today()),
        "from": "Neural Networks Playground (Universal Networks/universal_networks and the files it imports)",
        "sha256": {n: sha(t) for n, t in src.items()},
    }, indent=1))
    print(f"copied {len(src)} files")
