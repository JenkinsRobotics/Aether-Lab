"""Save lesson 2's digit network in the three formats Lab opens: ONNX, PyTorch and safetensors.

    .venv/bin/pip install torch onnx onnxscript
    .venv/bin/python tools/export-digits.py

Writes public/networks/digits.onnx (Lab's "open an example") and the test fixtures in src/models/fixtures/.
"""
import json, pathlib, struct
import onnx, torch
from torch import nn

ROOT = pathlib.Path(__file__).resolve().parent.parent
net = json.loads((ROOT / "src/digits/net.json").read_text())
model = nn.Sequential(nn.Linear(784, 16), nn.Sigmoid(), nn.Linear(16, 16), nn.Sigmoid(), nn.Linear(16, 10))
with torch.no_grad():
    for linear, layer in zip((m for m in model if isinstance(m, nn.Linear)), net["layers"]):
        linear.weight.copy_(torch.tensor(layer["weights"])); linear.bias.copy_(torch.tensor(layer["bias"]))
model.eval()

fixtures = ROOT / "src/models/fixtures"; fixtures.mkdir(parents=True, exist_ok=True)
(ROOT / "public/networks").mkdir(parents=True, exist_ok=True)
torch.onnx.export(model, (torch.zeros(1, 784),), ROOT / "public/networks/digits.onnx", input_names=["pixels"], output_names=["scores"],
                  dynamo=True, external_data=False)
# The exporter records stack traces with this computer's folder paths; the file is public, so drop them.
exported = onnx.load(ROOT / "public/networks/digits.onnx")
for part in [exported, exported.graph, *exported.graph.node, *exported.graph.value_info]:
    part.ClearField("metadata_props")
onnx.save(exported, ROOT / "public/networks/digits.onnx")
torch.save(model.state_dict(), fixtures / "digits.pt")      # the usual way: a state dict
torch.save(model, fixtures / "digits-model.pt")             # the whole module object

# safetensors is an 8-byte header length, a JSON header, then raw little-endian tensors.
header, blobs, offset = {"__metadata__": {"format": "pt"}}, [], 0
for name, tensor in model.state_dict().items():
    data = tensor.contiguous().numpy().astype("<f4").tobytes()
    header[name] = {"dtype": "F32", "shape": list(tensor.shape), "data_offsets": [offset, offset + len(data)]}
    blobs.append(data); offset += len(data)
text = json.dumps(header).encode(); text += b" " * (-len(text) % 8)
(fixtures / "digits.safetensors").write_bytes(struct.pack("<Q", len(text)) + text + b"".join(blobs))
for p in [ROOT / "public/networks/digits.onnx", *sorted(fixtures.iterdir())]:
    print(p.relative_to(ROOT), p.stat().st_size)
