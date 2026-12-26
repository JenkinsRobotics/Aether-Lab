import { useMemo, useState } from "react";
import { AetherIcon, Button, Checkbox, FieldRow, Slider } from "@aether/ui";
import type { LessonView } from "../App";
import { FiringDistributionChart } from "../kit/AnalyticsCharts";
import { LiveNetworkCanvas, type LiveLayerSnapshot, type LiveNetworkSnapshot, type NeuronPick } from "../kit/LiveNetworkCanvas";
import { useTicker } from "../kit/useTicker";
import { NETWORK_CATALOG, TIER_ORDER, networkById, type DemoTargetId, type NetworkSpec, type NetworkTier } from "./catalog";
import "./networks.css";

/** Mini SVG schematic of a network's layer stack for Tile View cards. */
export function MiniTopology({ spec }: { spec: NetworkSpec }) {
  const cols = spec.topology;
  const W = 220, H = 62;
  const x = (i: number) => (cols.length === 1 ? W / 2 : 24 + ((W - 48) * i) / (cols.length - 1));
  const ys = (n: number) => {
    const k = Math.min(n, 6);
    const gap = Math.min(9, (H - 18) / Math.max(1, k));
    return Array.from({ length: k }, (_, i) => H / 2 + (i - (k - 1) / 2) * gap);
  };
  return (
    <svg className="net-mini-svg" viewBox={`0 0 ${W} ${H}`} aria-hidden="true">
      {cols.slice(0, -1).map((c, ci) =>
        ys(c.display).flatMap((ay, i) =>
          ys(cols[ci + 1].display).map((by, j) => (
            <line
              key={`${ci}-${i}-${j}`}
              x1={x(ci)} y1={ay} x2={x(ci + 1)} y2={by}
              stroke="var(--aether-color-border)" strokeOpacity={0.5} strokeWidth={0.8}
            />
          ))
        )
      )}
      {cols.map((c, ci) =>
        ys(c.display).map((y, i) => (
          <circle
            key={`${ci}-${i}`}
            cx={x(ci)} cy={y} r={3.2}
            fill={ci === cols.length - 1 ? "var(--aether-color-accent)" : ci === 0 ? "var(--aether-color-text-dim)" : "var(--aether-color-bg-panel)"}
            stroke="var(--aether-color-text-dim)" strokeWidth={1}
          />
        ))
      )}
    </svg>
  );
}

/** Synthesize live firing snapshot for inspecting any network in the catalog. */
function makeSnapshot(spec: NetworkSpec, tick: number, drive: number, noise: number): LiveNetworkSnapshot {
  const isTrinary = spec.tier === "trinary" || spec.tier === "frontier" || spec.id === "universal-perceptron";
  const layers: LiveLayerSnapshot[] = spec.topology.map((layer, li) => {
    let pos = 0, zero = 0, neg = 0;
    const activations = Array.from({ length: layer.display }, (_, i) => {
      const wave = Math.sin(tick * 0.22 - li * 0.85 + i * 0.67) * drive + Math.cos(tick * 0.13 + i * 1.3 + li * 2.1) * noise * 0.6;
      const v = isTrinary ? (wave > 0.38 ? 1 : wave < -0.38 ? -1 : 0) : Math.max(-1, Math.min(1, wave));
      if (v > 0.25) pos++;
      else if (v < -0.25) neg++;
      else zero++;
      return v;
    });
    const potentials = layer.kind === "spiking" || layer.kind === "recurrent"
      ? activations.map((a, i) => Math.max(-1, Math.min(1, a * 0.7 + 0.3 * Math.sin(tick * 0.35 + i))))
      : undefined;
    return {
      id: `${spec.id}-l${li}`,
      name: layer.name,
      kind: layer.kind,
      totalNeurons: layer.width,
      activations,
      potentials,
      weightFormat: spec.weightFormat,
      tritCounts: { pos, zero, neg },
    };
  });
  return { name: spec.name, tick, layers };
}

/** Standalone reusable Tile/List browser component (used on Home page AND inside the Networks workspace). */
export function NetworksBrowser({
  onInspect,
  onLaunchDemo,
  onOpenFile,
}: {
  onInspect: (networkId: string) => void;
  onLaunchDemo: (demoId: DemoTargetId, presetKey?: string) => void;
  onOpenFile?: () => void;
}) {
  const [viewMode, setViewMode] = useState<"tiles" | "list">("tiles");
  const [tier, setTier] = useState<NetworkTier | "all">("all");
  const [query, setQuery] = useState("");

  const items = useMemo(() => {
    const q = query.trim().toLowerCase();
    return NETWORK_CATALOG.filter(n => {
      if (tier !== "all" && n.tier !== tier) return false;
      if (!q) return true;
      return (
        n.name.toLowerCase().includes(q) ||
        n.tagline.toLowerCase().includes(q) ||
        n.neuronBody.toLowerCase().includes(q) ||
        n.weightFormat.toLowerCase().includes(q) ||
        n.traits.some(t => t.toLowerCase().includes(q))
      );
    });
  }, [tier, query]);

  return (
    <div className="net-page">
      <div className="net-toolbar">
        <div className="net-filters" role="group" aria-label="Filter by complexity tier">
          {TIER_ORDER.map(t => (
            <button key={t.id} type="button" className="net-pill" data-on={tier === t.id} onClick={() => setTier(t.id)}>
              {t.label}
            </button>
          ))}
        </div>
        <div className="net-controls">
          <input
            type="search"
            className="net-search"
            value={query}
            onChange={e => setQuery(e.target.value)}
            placeholder="Search networks…"
            aria-label="Search networks"
          />
          <div className="net-view-toggle" role="group" aria-label="Display layout">
            <button type="button" data-on={viewMode === "tiles"} onClick={() => setViewMode("tiles")} title="Tile view">
              <AetherIcon name="grid-2" /> Tiles
            </button>
            <button type="button" data-on={viewMode === "list"} onClick={() => setViewMode("list")} title="List view">
              <AetherIcon name="list" /> List
            </button>
          </div>
          {onOpenFile && (
            <Button onClick={onOpenFile}>
              <AetherIcon name="open" /> Open file…
            </Button>
          )}
        </div>
      </div>

      {viewMode === "tiles" ? (
        <div className="net-grid">
          {items.map(spec => (
            <article key={spec.id} className="net-tile">
              <div className="net-tile-head">
                <h3>{spec.name}</h3>
                <span className="net-tier" data-tier={spec.tier}>{spec.tierLabel}</span>
              </div>
              <MiniTopology spec={spec} />
              <p className="net-tile-desc">{spec.tagline}</p>
              <div className="net-meta">
                <span>{spec.neuronBody}</span>
                <span>{spec.weightFormat}</span>
                <span>{spec.memoryFootprint}</span>
              </div>
              <span className="net-metric">{spec.keyMetric}</span>
              <div className="net-actions">
                <Button primary onClick={() => onInspect(spec.id)}>Inspect</Button>
                {spec.compatibleDemos[0] && (
                  <Button onClick={() => onLaunchDemo(spec.compatibleDemos[0].id, spec.compatibleDemos[0].presetKey)}>
                    Test: {spec.compatibleDemos[0].label}
                  </Button>
                )}
              </div>
            </article>
          ))}
        </div>
      ) : (
        <div className="net-list-wrap">
          <table className="net-list" aria-label="Neural networks catalog">
            <thead>
              <tr>
                <th>Network</th>
                <th>Tier</th>
                <th>Neuron body</th>
                <th>Weights</th>
                <th>Footprint</th>
                <th>Benchmark</th>
                <th>Actions</th>
              </tr>
            </thead>
            <tbody>
              {items.map(spec => (
                <tr key={spec.id}>
                  <td>
                    <div className="net-list-name">
                      <strong>{spec.name}</strong>
                      <small>{spec.tagline}</small>
                    </div>
                  </td>
                  <td><span className="net-tier" data-tier={spec.tier}>{spec.tierLabel}</span></td>
                  <td>{spec.neuronBody}</td>
                  <td><code>{spec.weightFormat}</code></td>
                  <td>{spec.memoryFootprint}</td>
                  <td className="net-metric">{spec.keyMetric}</td>
                  <td>
                    <div className="net-list-actions">
                      <Button primary onClick={() => onInspect(spec.id)}>Inspect</Button>
                      {spec.compatibleDemos[0] && (
                        <Button onClick={() => onLaunchDemo(spec.compatibleDemos[0].id, spec.compatibleDemos[0].presetKey)}>
                          Test
                        </Button>
                      )}
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

/** Workspace view for the Networks Catalog + interactive Network Architecture Inspector. */
export function useNetworksCatalogView(
  initialNetworkId: string | null,
  onLaunchDemo: (demoId: DemoTargetId, presetKey?: string) => void,
  onOpenFileViewer: () => void,
): LessonView {
  const [selectedId, setSelectedId] = useState<string | null>(initialNetworkId);
  const [playing, setPlaying] = useState(true);
  const [tick, setTick] = useState(0);
  const [drive, setDrive] = useState(0.85);
  const [noise, setNoise] = useState(0.15);
  const [zoom, setZoom] = useState(1);
  const [showWires, setShowWires] = useState(true);
  const [showLabels, setShowLabels] = useState(true);
  const [threshold, setThreshold] = useState(0.15);
  const [colorMode, setColorMode] = useState<"trinary" | "heat">("trinary");
  const [focusLayer, setFocusLayer] = useState<number | null>(null);
  const [picked, setPicked] = useState<NeuronPick>(null);

  const spec = selectedId ? networkById(selectedId) ?? null : null;
  useTicker(Boolean(spec && playing), 12, () => setTick(t => t + 1), () => {});

  const snapshot = useMemo(
    () => (spec ? makeSnapshot(spec, tick, drive, noise) : null),
    [spec, tick, drive, noise],
  );

  const pickedLayer = snapshot && picked ? snapshot.layers[picked.layer] : null;
  const pickedVal = pickedLayer && picked ? pickedLayer.activations[picked.index] : null;

  return {
    passed: false,
    hideWorkspaces: true,
    tabs: [
      {
        id: "networks",
        label: "Networks",
        groups: [
          {
            id: "catalog",
            label: "Catalog",
            tools: [
              { id: "all", label: "All networks", icon: <AetherIcon name="grid-2" />, active: !spec },
              { id: "open-file", label: "Open .onnx / .pt file", icon: <AetherIcon name="open" /> },
            ],
          },
          ...(spec
            ? [
                {
                  id: "sim",
                  label: "Activity",
                  tools: [
                    { id: "play", label: playing ? "Pause activity" : "Run activity", icon: <AetherIcon name={playing ? "pause" : "play"} />, active: playing },
                    { id: "step", label: "Step tick", icon: <AetherIcon name="step" /> },
                  ],
                },
              ]
            : []),
        ],
      },
      {
        id: "view",
        label: "View",
        groups: spec
          ? [
              {
                id: "zoom",
                label: "Zoom",
                tools: [
                  { id: "zoom-in", label: "Zoom in", icon: <AetherIcon name="zoom-in" /> },
                  { id: "zoom-out", label: "Zoom out", icon: <AetherIcon name="zoom-out" /> },
                  { id: "zoom-fit", label: "Fit view", icon: <AetherIcon name="fit" /> },
                ],
              },
            ]
          : [],
      },
    ],
    environment: spec
      ? {
          actions: [
            { id: "zoom-in", label: "Zoom in", icon: <AetherIcon name="zoom-in" /> },
            { id: "zoom-out", label: "Zoom out", icon: <AetherIcon name="zoom-out" /> },
            { id: "zoom-fit", label: "Fit network", icon: <AetherIcon name="fit" /> },
            { id: "toggle-wires", label: "Toggle wires", icon: <AetherIcon name="waveform" />, pressed: showWires },
          ],
        }
      : undefined,
    run: id => {
      if (id === "all") { setSelectedId(null); setPicked(null); setFocusLayer(null); return ""; }
      if (id === "open-file") { onOpenFileViewer(); return ""; }
      if (id === "play") { setPlaying(p => !p); return ""; }
      if (id === "step") { setPlaying(false); setTick(t => t + 1); return ""; }
      if (id === "zoom-in") { setZoom(z => Math.min(3.5, Math.round(z * 1.25 * 100) / 100)); return ""; }
      if (id === "zoom-out") { setZoom(z => Math.max(0.45, Math.round((z / 1.25) * 100) / 100)); return ""; }
      if (id === "zoom-fit") { setZoom(1); setFocusLayer(null); return ""; }
      if (id === "toggle-wires") { setShowWires(w => !w); return ""; }
      if (id === "check") return spec ? `Inspecting ${spec.name}. Launch one of its compatible demos to benchmark it live.` : "Browse the networks catalog or click Inspect on any network.";
    },
    center: (_ws, notice) =>
      !spec ? (
        <div className="net-page">
          <NetworksBrowser
            onInspect={id => { setSelectedId(id); setPicked(null); setFocusLayer(null); setZoom(1); }}
            onLaunchDemo={onLaunchDemo}
            onOpenFile={onOpenFileViewer}
          />
          {notice}
        </div>
      ) : (
        <div className="net-inspect">
          <div className="net-inspect-head">
            <div className="net-inspect-title">
              <Button onClick={() => setSelectedId(null)}><AetherIcon name="chevron-left" /> All networks</Button>
              <h2>{spec.name}</h2>
              <span className="net-tier" data-tier={spec.tier}>{spec.tierLabel}</span>
            </div>
            <div className="net-actions">
              <Button onClick={() => setPlaying(p => !p)}>{playing ? "Pause firing" : "Animate firing"}</Button>
              {spec.compatibleDemos.map(d => (
                <Button key={d.id} primary onClick={() => onLaunchDemo(d.id, d.presetKey)}>
                  Test in {d.label}
                </Button>
              ))}
            </div>
          </div>
          <div className="net-traits">
            {spec.traits.map(t => <span key={t}>{t}</span>)}
            <span>{spec.keyMetric}</span>
          </div>
          <div className="net-inspect-stage">
            {snapshot && (
              <LiveNetworkCanvas
                snapshot={snapshot}
                selected={picked}
                onSelect={setPicked}
                focusLayer={focusLayer}
                onFocusLayer={setFocusLayer}
                zoom={zoom}
                onZoomChange={setZoom}
                showWires={showWires}
                weightThreshold={threshold}
                showLabels={showLabels}
                colorMode={colorMode}
              />
            )}
          </div>
          {notice}
        </div>
      ),
    inspector: spec && snapshot ? (
      pickedLayer && picked && pickedVal !== null ? (
        <>
          <FieldRow label="Selected neuron"><span>{pickedLayer.name} · #{picked.index + 1}</span></FieldRow>
          <FieldRow label="Layer type"><span>{pickedLayer.kind}</span></FieldRow>
          <FieldRow label="Live output"><span>{pickedVal.toFixed(2)} ({pickedVal > 0.25 ? "+1 firing" : pickedVal < -0.25 ? "−1 inhibitory" : "0 silent"})</span></FieldRow>
          <FieldRow label="Weights"><span>{spec.weightFormat}</span></FieldRow>
          <p className="lab-note">Click empty space in the canvas to return to the whole-network summary.</p>
        </>
      ) : (
        <>
          <FieldRow label="Architecture"><span>{spec.name}</span></FieldRow>
          <FieldRow label="Complexity tier"><span>{spec.tierLabel}</span></FieldRow>
          <FieldRow label="Neuron body"><span>{spec.neuronBody}</span></FieldRow>
          <FieldRow label="Weight format"><span>{spec.weightFormat}</span></FieldRow>
          <FieldRow label="Scale"><span>{spec.paramScale}</span></FieldRow>
          <FieldRow label="Footprint"><span>{spec.memoryFootprint}</span></FieldRow>
          <FieldRow label="Key result"><span>{spec.keyMetric}</span></FieldRow>
          <FieldRow label="Source"><span>{spec.sourcePath}</span></FieldRow>
          <p className="lab-note">{spec.description}</p>
        </>
      )
    ) : (
      <>
        <FieldRow label="Catalog size"><span>{NETWORK_CATALOG.length} architectures</span></FieldRow>
        <FieldRow label="Complexity tiers"><span>Simple → Trinary → Bio → Emergent</span></FieldRow>
        <p className="lab-note">Switch between Tile and List views, filter by tier, inspect live layer topology, or launch any network directly inside a benchmark demo.</p>
      </>
    ),
    properties: spec ? (
      <>
        <FieldRow label={`Input stimulus: ${drive.toFixed(2)}`}><Slider ariaLabel="Input stimulus" value={drive} onChange={setDrive} min={0.1} max={1.2} step={0.05} /></FieldRow>
        <FieldRow label={`Sensor noise: ${noise.toFixed(2)}`}><Slider ariaLabel="Sensor noise" value={noise} onChange={setNoise} min={0} max={0.8} step={0.05} /></FieldRow>
        <p className="lab-note">Adjust stimulus and noise to preview how activity propagates through {spec.shortName}. Click "Test in …" to benchmark it on real data.</p>
      </>
    ) : (
      <p className="lab-note">Click Inspect on any network tile or row to tune its live firing preview.</p>
    ),
    appearance: spec ? (
      <>
        <FieldRow label="Connections"><Checkbox label="Show active wires & pulses" checked={showWires} onChange={e => setShowWires(e.target.checked)} /></FieldRow>
        <FieldRow label="Labels"><Checkbox label="Show neuron labels" checked={showLabels} onChange={e => setShowLabels(e.target.checked)} /></FieldRow>
        <FieldRow label={`Wire cutoff: ${threshold.toFixed(2)}`}><Slider ariaLabel="Wire threshold" value={threshold} onChange={setThreshold} min={0} max={0.8} step={0.05} /></FieldRow>
        <FieldRow label="Palette">
          <div className="bio-row">
            <Button primary={colorMode === "trinary"} onClick={() => setColorMode("trinary")}>Trinary ±</Button>
            <Button primary={colorMode === "heat"} onClick={() => setColorMode("heat")}>Heat</Button>
          </div>
        </FieldRow>
      </>
    ) : (
      <p className="lab-note">Use the Tiles / List buttons above the catalog to switch views.</p>
    ),
    transform: spec && snapshot ? (
      <>
        <FieldRow label={`Zoom: ${Math.round(zoom * 100)}%`}><Slider ariaLabel="Zoom" value={zoom} onChange={setZoom} min={0.45} max={3.5} step={0.05} /></FieldRow>
        <p className="lab-brain-head">Layers — click to zoom & focus</p>
        <div className="demo-layer-list">
          {snapshot.layers.map((l, idx) => (
            <button key={l.id} type="button" className="demo-layer-btn" data-on={focusLayer === idx} onClick={() => setFocusLayer(focusLayer === idx ? null : idx)}>
              <strong>{l.name}</strong>
              <span>{l.totalNeurons} · {l.kind}</span>
            </button>
          ))}
        </div>
      </>
    ) : (
      <p className="lab-note">Select a network to inspect its layer stack and zoom controls.</p>
    ),
    effects: spec && snapshot ? (
      <>
        <p className="lab-brain-head">Live firing sparsity</p>
        <FiringDistributionChart
          layers={snapshot.layers.map(l => ({
            name: l.name,
            pos: l.tritCounts?.pos ?? 0,
            zero: l.tritCounts?.zero ?? 0,
            neg: l.tritCounts?.neg ?? 0,
          }))}
        />
      </>
    ) : (
      <p className="lab-note">Open a network or run a demo test to inspect firing sparsity and post-test analytics.</p>
    ),
    code: spec
      ? `# ${spec.name} (${spec.sourcePath})\n# Tier: ${spec.tierLabel} | Neuron body: ${spec.neuronBody} | Weights: ${spec.weightFormat}\n# Topology: ${spec.topology.map(l => `${l.name}(${l.width})`).join(" -> ")}\n# Benchmark: ${spec.keyMetric}`
      : `# Aether Lab Networks Registry (${NETWORK_CATALOG.length} architectures)\n# Ordered Simple -> Trinary & BitNet -> Universal & Bio -> Cortical & Emergent`,
  };
}
