"""Where the episodes find the Omni Brain framework: the copy in labs/framework/ (see labs/framework/sync.py),
with the neuron from labs/neuron/. `import framework_path` puts both first on the import path."""
import sys
from pathlib import Path

LABS = Path(__file__).resolve().parent
for p in (LABS / "neuron", LABS / "framework"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
