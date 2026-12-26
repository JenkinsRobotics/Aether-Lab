"""Where the episodes find the neuron: the copy in labs/neuron/ (see labs/neuron/sync.py)."""
from pathlib import Path

NEURON = Path(__file__).resolve().parent / "neuron"
