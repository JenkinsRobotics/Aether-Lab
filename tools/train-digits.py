"""Train the digit lesson's network (784 → 16 → 16 → 10) on MNIST and export it for Lab.

    python3 -m venv .venv && .venv/bin/pip install torch
    .venv/bin/python tools/train-digits.py          # reads .mnist/*.gz, writes src/digits/net.json

The four MNIST files come from https://storage.googleapis.com/cvdf-datasets/mnist/.
"""
import gzip, json, pathlib, struct
import torch
from torch import nn

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA, OUT = ROOT / ".mnist", ROOT / "src/digits/net.json"


def idx(name):
    raw = gzip.decompress((DATA / f"{name}.gz").read_bytes())
    dims = struct.unpack(f">{raw[3]}I", raw[4:4 + 4 * raw[3]])
    return torch.frombuffer(bytearray(raw[4 + 4 * raw[3]:]), dtype=torch.uint8).reshape(dims)


train_x, train_y = idx("train-images-idx3-ubyte").reshape(-1, 784).float() / 255, idx("train-labels-idx1-ubyte").long()
test_x, test_y = idx("t10k-images-idx3-ubyte").reshape(-1, 784).float() / 255, idx("t10k-labels-idx1-ubyte").long()

torch.manual_seed(0)
# The 3Blue1Brown network: two hidden layers of 16 sigmoid neurons, one output per digit.
model = nn.Sequential(nn.Linear(784, 16), nn.Sigmoid(), nn.Linear(16, 16), nn.Sigmoid(), nn.Linear(16, 10))
opt = torch.optim.Adam(model.parameters(), lr=3e-3)
for epoch in range(15):
    for batch in torch.randperm(len(train_x)).split(64):
        opt.zero_grad()
        nn.functional.cross_entropy(model(train_x[batch]), train_y[batch]).backward()
        opt.step()
    with torch.no_grad():
        acc = (model(test_x).argmax(1) == test_y).float().mean().item()
    print(f"epoch {epoch + 1}: test accuracy {acc:.4f}")

# One correctly classified test image per digit, for "try an example".
with torch.no_grad():
    right = model(test_x).argmax(1) == test_y
samples = [bytes((test_x[(right & (test_y == d)).nonzero()[0, 0]] * 255).round().byte().tolist()).hex() for d in range(10)]

layers = [{"weights": [[round(w, 4) for w in row] for row in m.weight.tolist()], "bias": [round(b, 4) for b in m.bias.tolist()]}
          for m in model if isinstance(m, nn.Linear)]
OUT.parent.mkdir(exist_ok=True)
OUT.write_text(json.dumps({"sizes": [784, 16, 16, 10], "testAccuracy": round(acc, 4), "layers": layers, "samples": samples},
                          separators=(",", ":")))
print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size // 1024} KB)")
