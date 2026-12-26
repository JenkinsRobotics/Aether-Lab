import { useEffect, useRef, useState } from "react";
import { AetherIcon, Button, DataTable, EmptyState, FieldRow, type DataTableColumn } from "@aether/ui";
import type { LessonView } from "../App";
import { getSavedModel, useSavedModels } from "../train/savedModels";
import { learned, shapeText, size, widths, type Layer, type Network } from "./network";
import { ACCEPT, readNetwork } from "./open";

const MAX = 16; // neurons drawn per column; wider layers show the first few and a gap

const CODE = `# Save a PyTorch network so Lab can open it
torch.onnx.export(model, example_input, "model.onnx")   # ONNX: every operation and shape (best)
torch.save(model, "model.pt")                           # whole module: layer classes and weights
torch.save(model.state_dict(), "model.pt")              # weights only: Lab infers the layers
safetensors.torch.save_file(model.state_dict(), "model.safetensors")`;

/** Fully connected stacks drawn as neurons, like lesson 2; click a gap between columns to pick that layer. */
function NeuronDiagram({ cols, names, picked, onPick }: { cols: number[]; names: string[]; picked: number; onPick: (i: number) => void }) {
  const W = 640, H = 300, x = (c: number) => 40 + (c * (W - 80)) / (cols.length - 1);
  const ys = (n: number) => Array.from({ length: Math.min(n, MAX) }, (_, i) => H / 2 - 6 + (i - (Math.min(n, MAX) - 1) / 2) * 15);
  return <svg className="lab-diagram" viewBox={`0 0 ${W} ${H + 24}`} role="img" aria-label={`Fully connected network: ${cols.join(" → ")} neurons`}>
    {cols.slice(1).map((n, c) => <g key={c} className="lab-band" data-picked={c === picked} onClick={() => onPick(c)}>
      <rect x={x(c)} y={0} width={x(c + 1) - x(c)} height={H} fill="transparent" />
      {ys(cols[c]).flatMap((a, i) => ys(n).map((b, j) => <line key={`${i}-${j}`} x1={x(c)} y1={a} x2={x(c + 1)} y2={b} />))}
      <text x={(x(c) + x(c + 1)) / 2} y={H + 18} textAnchor="middle">{names[c]}</text>
    </g>)}
    {cols.map((n, c) => <g key={c}>
      {ys(n).map((y, i) => <circle key={i} className="lab-node" cx={x(c)} cy={y} r={5} data-more={n > MAX && i === MAX - 1} />)}
      <text x={x(c)} y={14} textAnchor="middle">{n.toLocaleString()}</text>
    </g>)}
  </svg>;
}

/** Open a trained network (ONNX, PyTorch, safetensors, or saved Aether Lab .json) and see its shape at once. Nothing in the file is run. */
export function useModelViewer(presetSavedId?: string | null): LessonView {
  const savedModels = useSavedModels();
  const [net, setNet] = useState<Network | null>(null);
  const [file, setFile] = useState("");
  const [error, setError] = useState("");
  const [picked, setPicked] = useState<number | null>(null);
  const input = useRef<HTMLInputElement>(null);

  const load = (name: string, bytes: Uint8Array) => {
    try { setNet(readNetwork(name, bytes)); setFile(name); setError(""); setPicked(null); }
    catch (e) { setError(`${name}: ${e instanceof Error ? e.message : String(e)}`); }
  };
  const openSaved = (id: string) => {
    const rec = getSavedModel(id);
    if (!rec) return;
    const bytes = new TextEncoder().encode(JSON.stringify(rec.data));
    load(`${rec.data.name}.json`, bytes);
  };

  useEffect(() => {
    if (presetSavedId) openSaved(presetSavedId);
  }, [presetSavedId]);

  const openFile = async (f?: File) => { if (f) load(f.name, new Uint8Array(await f.arrayBuffer())); };
  const example = async () => load("digits.onnx", new Uint8Array(await (await fetch("networks/digits.onnx")).arrayBuffer()));

  const cols = net && widths(net);
  const dense = net ? net.layers.map((l, i) => [l, i] as const).filter(([l]) => learned(l)) : [];
  const layer = net && picked !== null ? net.layers[picked] : null;
  const columns: DataTableColumn<Layer>[] = [
    { id: "op", header: "Operation", cell: l => l.op, width: 84 },
    { id: "name", header: "Name", cell: l => l.name, width: 120 },
    { id: "weights", header: "Weights", cell: l => l.params.map(t => shapeText(t.shape)).join(", ") || "—", width: 120 },
    { id: "out", header: "Output", cell: l => (l.out ? shapeText(l.out) : "—"), width: 92 },
  ];

  return {
    passed: false,
    group: { id: "network", label: "Network", tools: [
      { id: "open", label: "Open a network…", icon: <AetherIcon name="open" /> },
      { id: "example", label: "Open the lesson 2 network", icon: <AetherIcon name="brain" /> },
    ] },
    run: id => {
      if (id === "open") { input.current?.click(); return ""; }
      if (id === "example") { void example(); return ""; }
      if (id === "check") return "The network viewer has no challenge — open a network to explore it.";
    },
    center: (_workspace, notice) => <div className="lab-model" onDragOver={e => e.preventDefault()} onDrop={e => { e.preventDefault(); void openFile(e.dataTransfer.files[0]); }}>
      <input ref={input} type="file" accept={ACCEPT} hidden onChange={e => { void openFile(e.target.files?.[0]); e.target.value = ""; }} />
      {!net ? <div style={{ display: "flex", flexDirection: "column", alignItems: "center", gap: 14, maxWidth: 520 }}>
        <EmptyState icon={<AetherIcon name="brain" />} title="Open a trained network"
          description={<>Drop a file here to see its shape: ONNX (.onnx), PyTorch (.pt, .pth), safetensors, or an exported Aether Lab trained network (.json). Lab reads the file without running anything in it.{error && <><br /><b>{error}</b></>}</>}
          primaryAction={<Button primary onClick={() => input.current?.click()}>Open a network…</Button>}
          secondaryAction={<Button onClick={() => void example()}>Open the lesson 2 network</Button>} />
        {savedModels.length > 0 && (
          <section className="lab-card" style={{ width: "100%" }} aria-label="Saved workspace models">
            <span className="lab-step">Saved Trained Models ({savedModels.length})</span>
            <div className="bio-row">
              {savedModels.slice(0, 6).map(m => (
                <Button key={m.id} onClick={() => openSaved(m.id)}>
                  {m.data.name} ({m.data.sizes.join("→")} · {Math.round(m.data.accuracy * 100)}%)
                </Button>
              ))}
            </div>
          </section>
        )}
      </div> : <>
        <section className="lab-card" aria-label="Network summary">
          <h2>{file}</h2>
          <p className="lab-dim">{net.format}{net.producer ? ` · ${net.producer}` : ""}</p>
          <p><b>{net.params.toLocaleString()}</b> parameters in <b>{net.layers.length}</b> {net.layers.length === 1 ? "operation" : "operations"}{dense.length !== net.layers.length ? ` (${dense.length} with weights)` : ""}.</p>
          {net.inputs.map(t => <p key={t.name} className="lab-formula">in  {t.name}: {shapeText(t.shape)}</p>)}
          {net.outputs.map(t => <p key={t.name} className="lab-formula">out {t.name}: {shapeText(t.shape)}</p>)}
          <p className="lab-dim">{cols ? "A plain stack of fully connected layers, so it's drawn as neurons. Click between two columns to pick a layer." : "Not a plain stack of fully connected layers, so it's shown as a list of operations."} Drop another file to compare.</p>
          {error && <output>{error}</output>}
          {notice}
        </section>
        <div className="lab-model-main">
          {cols && <NeuronDiagram cols={cols} names={dense.map(([l]) => l.op)} picked={dense.findIndex(([, i]) => i === picked)} onPick={c => setPicked(dense[c][1])} />}
          <DataTable ariaLabel="Layers" rows={net.layers} rowID={l => String(net.layers.indexOf(l))} columns={columns}
            selectedIDs={new Set(picked === null ? [] : [String(picked)])} onSelect={ids => setPicked(ids[0] === undefined ? null : Number(ids[0]))} className="lab-layers" />
        </div>
      </>}
    </div>,
    inspector: layer ? <>
      <FieldRow label="Selection"><span>{layer.op} · {layer.name}</span></FieldRow>
      <FieldRow label="Parameters"><span>{layer.params.reduce((n, t) => n + size(t.shape), 0).toLocaleString()}</span></FieldRow>
      {layer.out && <FieldRow label="Output"><span>{shapeText(layer.out)}</span></FieldRow>}
      {layer.params.map(t => <FieldRow key={t.name} label={t.name.slice(t.name.lastIndexOf(".") + 1) || t.name}><span>{shapeText(t.shape)} {t.dtype}</span></FieldRow>)}
    </> : net ? <>
      <FieldRow label="File"><span>{file}</span></FieldRow>
      <FieldRow label="Format"><span>{net.format}</span></FieldRow>
      <FieldRow label="Parameters"><span>{net.params.toLocaleString()}</span></FieldRow>
      {cols && <FieldRow label="Neurons"><span>{cols.join(" → ")}</span></FieldRow>}
      <p className="lab-note">Pick a layer to see its weights.</p>
    </> : <p className="lab-note">Open a network to inspect it.</p>,
    properties: <p className="lab-note">Nothing to adjust: the viewer shows the file as saved.</p>,
    appearance: <p className="lab-note">Nothing to adjust yet.</p>,
    code: CODE,
  };
}
