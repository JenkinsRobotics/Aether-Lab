import { useMemo, useRef, useState, type MouseEvent } from "react";
import { AetherIcon, Button, Checkbox, FieldRow, Slider } from "@aether/ui";
import type { LessonView } from "../App";
import { ModelComparisonChart, MultiCurveChart, PerClassBarsChart } from "../kit/AnalyticsCharts";
import type { LiveNetworkSnapshot, NeuronPick } from "../kit/LiveNetworkCanvas";
import { useTicker } from "../kit/useTicker";
import { buildDiscoveryLesson } from "../labs-kit/DiscoveryLesson";
import {
  CAR_DRIVER_BENCHMARKS,
  CAR_TRACK_HALF_WIDTH,
  CAR_WORLD_H,
  CAR_WORLD_W,
  HAZARD_TRIGGER_META,
  HEMISPHERE_ABLATION_SPECS,
  NINE_SENSE_SPECS,
  PID_PLANT_META,
  TRACK_CENTERLINE,
  VOCAL_DUPLEX_GRID,
  createAiCarTrack,
  createCerebellumHemispheresLab,
  createDefaultCones,
  createPidSimulator,
  createVocalDuplexArcade,
  evalNineSenseWorkbench,
  nearestTrackProjection,
  runFullVocalDuplexEpisode,
  stepAiCarTrack,
  stepCerebellumHemispheresLab,
  stepPidSimulator,
  stepVocalDuplexArcade,
  type CarDriverId,
  type HazardTriggerId,
  type HemisphereArchId,
  type IdentityGateKind,
  type PidControllerId,
  type PidPlantId,
  type SenseId9,
} from "./embodiedOmniEngines";

/* ═══════════════════════════════════════════════════════════════════════════
   LESSON 1: CLASSIC PID vs. JR-TRI-PID 3-ARM CAPACITOR UNIVERSAL PERCEPTRON
   ═══════════════════════════════════════════════════════════════════════════ */
export function usePidVsNeuralLesson(): LessonView {
  const [slide, setSlide] = useState(0);
  const [plant, setPlant] = useState<PidPlantId>("drone-hover");
  const [controller, setController] = useState<PidControllerId>("jr-tri-pid");
  const [kp, setKp] = useState(1.4);
  const [ki, setKi] = useState(0.18);
  const [kd, setKd] = useState(0.45);
  const [setpoint, setSetpoint] = useState(PID_PLANT_META["drone-hover"].defaultSetpoint);
  const [massDrop, setMassDrop] = useState(false);
  const [playing, setPlaying] = useState(false);
  const [sim, setSim] = useState(() => createPidSimulator("drone-hover", "jr-tri-pid", { kp: 1.4, ki: 0.18, kd: 0.45 }));

  const [picked, setPicked] = useState<NeuronPick>(null);
  const [focusLayer, setFocusLayer] = useState<number | null>(null);
  const [zoom, setZoom] = useState(1);
  const [showWires, setShowWires] = useState(true);

  const liveRef = useRef({ controller, kp, ki, kd, setpoint, massDrop });
  liveRef.current = { controller, kp, ki, kd, setpoint, massDrop };

  const stepOnce = (injectWindGust = false) => {
    const c = liveRef.current;
    setSim(s =>
      stepPidSimulator(s, {
        controller: c.controller,
        gains: { kp: c.kp, ki: c.ki, kd: c.kd },
        setpoint: c.setpoint,
        massDropActive: c.massDrop,
        injectWindGust,
      }),
    );
  };

  useTicker(playing, 20, () => { stepOnce(false); }, () => {});

  const switchPlant = (nextPlant: PidPlantId) => {
    setPlaying(false);
    const sp = PID_PLANT_META[nextPlant].defaultSetpoint;
    setPlant(nextPlant);
    setSetpoint(sp);
    setMassDrop(false);
    setSim(createPidSimulator(nextPlant, controller, { kp, ki, kd }));
  };

  const resetSim = () => {
    setPlaying(false);
    const sp = PID_PLANT_META[plant].defaultSetpoint;
    setSetpoint(sp);
    setMassDrop(false);
    setSim(createPidSimulator(plant, controller, { kp, ki, kd }));
  };

  const meta = PID_PLANT_META[plant];

  const snap: LiveNetworkSnapshot = useMemo(() => ({
    name: controller === "jr-tri-pid" ? "JR-Tri-PID (3-Arm Capacitor UP)" : "Classic Linear PID",
    tick: sim.tick,
    mode: "live",
    activityLabel: `${meta.title} · err ${sim.absError.toFixed(3)} ${meta.unit}`,
    layers: [
      {
        id: "pid-in",
        name: "Plant Error",
        kind: "input",
        totalNeurons: 3,
        activations: [
          Math.max(-1, Math.min(1, setpoint - sim.pos)),
          Math.max(-1, Math.min(1, -sim.vel * 3)),
          massDrop ? -1 : sim.windTicksLeft > 0 ? -0.8 : 0,
        ],
        labels: ["e(t)", "−v(t)", "Disturb"],
      },
      {
        id: "pid-arms",
        name: "3-Arm Synapse",
        kind: "spiking",
        totalNeurons: 3,
        activations: [sim.armActivations[1] ?? 0, sim.armActivations[2] ?? 0, sim.armActivations[3] ?? 0],
        potentials: [Math.abs(sim.armActivations[1] ?? 0), Math.abs(sim.armActivations[2] ?? 0), Math.abs(sim.armActivations[3] ?? 0)],
        labels: ["Arm P (now)", "Arm I (cap)", "Arm D (Δe)"],
        weightFormat: controller === "jr-tri-pid" ? "3-Arm Cap UP" : "Kp / Ki / Kd",
      },
      {
        id: "pid-gate",
        name: "Anti-Windup",
        kind: "gate",
        totalNeurons: 2,
        activations: [sim.armActivations[4] ?? 0, sim.armActivations[5] ?? 0],
        labels: ["Gain Adapt", "Band ±1/0"],
      },
      {
        id: "pid-out",
        name: "Actuator Drive",
        kind: "output",
        totalNeurons: 1,
        activations: [Math.max(-1, Math.min(1, sim.controlOut))],
        labels: ["u(t)"],
      },
    ],
  }), [controller, meta.title, meta.unit, setpoint, sim, massDrop]);

  const passed = massDrop && sim.tick >= 30 && sim.settled && sim.absError <= meta.tol;

  const yRange: [number, number] =
    plant === "cart-pole" ? [-0.5, 0.5] : [0, 1.65];

  return buildDiscoveryLesson({
    seriesTabLabel: "PID vs Neural",
    slides: [
      {
        title: "Why Fixed-Gain Classic PID Breaks When Physics Shifts",
        body: [
          "A textbook PID controller (u = Kp·e + Ki·∫e + Kd·de/dt) works cleanly on fixed linear plants—until actuator saturation causes integral windup overshoot, or a sudden 2.2× payload mass drop shifts gravity load mid-flight!",
        ],
      },
      {
        title: "JR-Tri-PID: One 3-Arm Capacitor Universal Perceptron (#1 at 90.0%)",
        body: [
          "In Playground Demo 0.1 & 0.4c, equipping one Universal Perceptron with 3 dendritic arms—P (instant), anti-windup leaky capacitor I (τ≈16), and exact sub-step delta D—plus online homeostatic gain won #1 across 8/8 temporal behaviours (90.0% vs GRU 50.6% & LIF 14.4%) with 0.000 steady-state error!",
        ],
      },
    ],
    slide,
    setSlide,
    challengeTitle: "Stabilize a 2.2× Sudden Mass Drop Within Tolerance",
    challengeGoal: "Activate '2.2× Sudden Mass Drop', run ≥ 30 ticks, and hold the plant settled within tolerance (try Classic PID first, then switch to JR-Tri-PID!).",
    challengeProgress: (massDrop ? 0.4 : 0.1) + Math.min(0.3, (sim.tick / 30) * 0.3) + (sim.settled ? 0.3 : 0),
    challengeStatus: `Tick ${sim.tick} · |e| = ${sim.absError.toFixed(3)} ${meta.unit} · ${sim.settled ? "SETTLED" : "TRACKING"}`,
    passed,
    kpis: [
      { label: "Plant", value: meta.title.split(" ")[0], tone: "accent" },
      { label: "Error |e|", value: `${sim.absError.toFixed(3)} ${meta.unit}`, tone: sim.absError <= meta.tol ? "ok" : "err" },
      { label: "Overshoot", value: `${sim.overshoot.toFixed(3)}`, tone: sim.overshoot < 0.12 ? "ok" : "err" },
      { label: "RMS Error", value: sim.rmsError.toFixed(3) },
      { label: "Load", value: massDrop ? "2.2× HEAVY" : "1.0× Nominal", tone: massDrop ? "accent" : undefined },
    ],
    leftPaneTitle: `Live ${meta.title} · Classic PID vs JR-Tri-PID`,
    leftPaneHeaderExtra: (
      <div style={{ display: "flex", gap: 4, flexWrap: "wrap" }}>
        <Button primary={playing} onClick={() => setPlaying(p => !p)}>{playing ? "Pause" : "Play"}</Button>
        <Button onClick={() => stepOnce(false)}>Step</Button>
        <Button onClick={() => stepOnce(true)}>Wind Gust</Button>
        <Button active={massDrop} onClick={() => setMassDrop(m => !m)}>{massDrop ? "2.2× Mass ON" : "Drop 2.2× Mass"}</Button>
        <Button onClick={resetSim}>Reset</Button>
      </div>
    ),
    leftPaneContent: (
      <div className="sim-stack">
        <svg
          viewBox="0 0 380 148"
          style={{ width: "100%", height: "auto", borderRadius: 8, background: "var(--aether-color-bg-inset)", border: "1px solid var(--aether-color-border)" }}
          role="img"
          aria-label={`${meta.title} live physics comparison between Classic PID and JR-Tri-PID`}
        >
          {plant === "drone-hover" && (() => {
            const yToPx = (val: number) => 130 - Math.max(0, Math.min(1.6, val)) * 70;
            const spY = yToPx(setpoint);
            const triY = yToPx(sim.triPid.pos);
            const clsY = yToPx(sim.classic.pos);
            return (
              <>
                <line x1={24} x2={356} y1={132} y2={132} stroke="var(--aether-color-border)" strokeWidth={2} />
                <line x1={24} x2={356} y1={spY} y2={spY} stroke="var(--aether-color-ok)" strokeDasharray="5 4" strokeWidth={1.5} />
                <text x={30} y={spY - 5} fill="var(--aether-color-ok)" fontSize={10}>Setpoint {setpoint.toFixed(2)} m</text>
                {sim.windTicksLeft > 0 && (
                  <text x={190} y={20} textAnchor="middle" fill="var(--aether-color-error)" fontSize={10} fontWeight={700}>
                    ↓↓↓ DOWNWARD WIND GUST ({sim.windTicksLeft}) ↓↓↓
                  </text>
                )}
                {/* Classic PID Ghost Drone (Left Column) */}
                <g transform={`translate(115, ${clsY})`} opacity={controller === "classic-pid" ? 1 : 0.72}>
                  <line x1={-26} x2={26} y1={0} y2={0} stroke="var(--aether-color-error)" strokeWidth={3} />
                  <rect x={-12} y={-5} width={24} height={10} rx={4} fill="var(--aether-color-error)" />
                  {massDrop && <rect x={-8} y={8} width={16} height={11} rx={2} fill="#f59e0b" />}
                  <text x={0} y={-11} textAnchor="middle" fill="var(--aether-color-text-dim)" fontSize={9.5}>
                    Classic PID ({sim.classic.pos.toFixed(2)}m)
                  </text>
                </g>
                {/* JR-Tri-PID Drone (Right Column) */}
                <g transform={`translate(265, ${triY})`} opacity={controller === "jr-tri-pid" ? 1 : 0.72}>
                  <line x1={-26} x2={26} y1={0} y2={0} stroke="var(--aether-color-accent)" strokeWidth={3} />
                  <rect x={-12} y={-5} width={24} height={10} rx={4} fill="var(--aether-color-accent)" />
                  {massDrop && <rect x={-8} y={8} width={16} height={11} rx={2} fill="#f59e0b" />}
                  <text x={0} y={-11} textAnchor="middle" fill="var(--aether-color-text)" fontSize={9.5} fontWeight={600}>
                    JR-Tri-PID ({sim.triPid.pos.toFixed(2)}m)
                  </text>
                </g>
              </>
            );
          })()}

          {plant === "cart-pole" && (() => {
            const drawPole = (cx: number, cartShift: number, angle: number, color: string, label: string) => {
              const bx = cx + cartShift * 36;
              const by = 114;
              const tx = bx + Math.sin(angle) * 68;
              const ty = by - Math.cos(angle) * 68;
              return (
                <g>
                  <rect x={bx - 18} y={by - 6} width={36} height={12} rx={3} fill={color} />
                  <line x1={bx} y1={by - 6} x2={tx} y2={ty} stroke={color} strokeWidth={3.5} strokeLinecap="round" />
                  <circle cx={tx} cy={ty} r={massDrop ? 7.5 : 5} fill={massDrop ? "#f59e0b" : color} />
                  <text x={cx} y={138} textAnchor="middle" fill="var(--aether-color-text-dim)" fontSize={9.5}>
                    {label} ({angle.toFixed(2)} rad)
                  </text>
                </g>
              );
            };
            return (
              <>
                <line x1={20} x2={360} y1={120} y2={120} stroke="var(--aether-color-border)" strokeWidth={2} />
                {sim.windTicksLeft > 0 && (
                  <text x={190} y={18} textAnchor="middle" fill="var(--aether-color-error)" fontSize={10} fontWeight={700}>
                    →→→ LATERAL TORQUE GUST ({sim.windTicksLeft}) →→→
                  </text>
                )}
                {drawPole(110, sim.classic.aux, sim.classic.pos, "var(--aether-color-error)", "Classic PID")}
                {drawPole(270, sim.triPid.aux, sim.triPid.pos, "var(--aether-color-accent)", "JR-Tri-PID")}
              </>
            );
          })()}

          {plant === "thermal-oven" && (() => {
            const hPx = (val: number) => Math.max(4, Math.min(92, val * 62));
            const spH = hPx(setpoint);
            return (
              <>
                <line x1={40} x2={340} y1={122 - spH} y2={122 - spH} stroke="var(--aether-color-ok)" strokeDasharray="5 4" strokeWidth={1.5} />
                <text x={44} y={117 - spH} fill="var(--aether-color-ok)" fontSize={9.5}>Target {(20 + setpoint * 100).toFixed(0)}°C</text>
                {[
                  { x: 115, v: sim.classic.pos, c: "var(--aether-color-error)", lbl: "Classic PID" },
                  { x: 265, v: sim.triPid.pos, c: "var(--aether-color-accent)", lbl: "JR-Tri-PID" },
                ].map(ch => (
                  <g key={ch.lbl}>
                    <rect x={ch.x - 32} y={28} width={64} height={94} rx={6} fill="none" stroke="var(--aether-color-border)" strokeWidth={1.5} />
                    <rect x={ch.x - 26} y={122 - hPx(ch.v)} width={52} height={hPx(ch.v)} rx={3} fill={ch.c} opacity={0.82} />
                    {massDrop && <rect x={ch.x - 12} y={104} width={24} height={14} rx={2} fill="#38bdf8" />}
                    <text x={ch.x} y={138} textAnchor="middle" fill="var(--aether-color-text)" fontSize={9.5}>
                      {ch.lbl} ({(20 + ch.v * 100).toFixed(0)}°C)
                    </text>
                  </g>
                ))}
              </>
            );
          })()}
        </svg>

        <MultiCurveChart
          xLabel="Tick"
          yRange={yRange}
          height={126}
          series={[
            { label: "JR-Tri-PID (3-Arm UP)", values: sim.triPidHistory, color: "var(--aether-color-accent)" },
            { label: "Setpoint", values: sim.setpointHistory, color: "var(--aether-color-ok)", dashed: true },
            { label: "Classic PID", values: sim.classicHistory, color: "var(--aether-color-error)" },
          ]}
        />

        <ModelComparisonChart
          metricLabel="Playground Demo 0.1 — Single-Neuron Temporal Control Shootout (8 Behaviours × 20 Seeds)"
          rows={[
            { name: "JR-Tri-PID (3-Arm UP · Ours)", value: 0.900, meta: "#1 · 8/8 behaviours · 0.000 SS err", highlight: controller === "jr-tri-pid" },
            { name: "JR-Tri-Cap (Capacitor UP)", value: 0.875, meta: "8/8 behaviours · 9-step settle" },
            { name: "GRU Recurrent Unit", value: 0.506, meta: "5/8 behaviours (fails ON/OFF)" },
            { name: "CfC Liquid Time-Constant", value: 0.500, meta: "4/8 behaviours" },
            { name: "LIF Spiking Neuron", value: 0.144, meta: "2/8 behaviours" },
          ]}
        />
      </div>
    ),
    snapshot: snap,
    picked,
    setPicked,
    focusLayer,
    setFocusLayer,
    zoom,
    setZoom,
    showWires,
    setShowWires,
    inspectorSummary: (
      <>
        <FieldRow label="Plant"><span>{meta.title}</span></FieldRow>
        <FieldRow label="Active controller"><span>{controller}</span></FieldRow>
        <FieldRow label="Steady-state |e|"><span>{sim.steadyStateError.toFixed(4)} {meta.unit}</span></FieldRow>
        <FieldRow label="Overshoot"><span>{sim.overshoot.toFixed(3)} {meta.unit}</span></FieldRow>
      </>
    ),
    propertiesContent: (
      <>
        <div className="rp-sec">
          <span className="rp-sec-title">Physical Plant</span>
          <div className="demo-net-picker">
            {([
              ["drone-hover", "Quadrotor Hover", "Gravity + Wind"],
              ["cart-pole", "Inverted Cart-Pole", "Unstable Tilt"],
              ["thermal-oven", "2-Stage Thermal Oven", "Capacitor Lag"],
            ] as const).map(([id, lbl, tag]) => (
              <button key={id} type="button" className="demo-net-opt" data-on={plant === id} onClick={() => switchPlant(id)}>
                <span>{lbl}</span>
                <small>{tag}</small>
              </button>
            ))}
          </div>
        </div>
        <div className="rp-sec">
          <span className="rp-sec-title">Controller Architecture</span>
          <div className="rp-grid-2">
            <Button primary={controller === "jr-tri-pid"} onClick={() => setController("jr-tri-pid")}>JR-Tri-PID</Button>
            <Button primary={controller === "classic-pid"} onClick={() => setController("classic-pid")}>Classic PID</Button>
          </div>
        </div>
        <div className="rp-sec">
          <span className="rp-sec-title">Setpoint &amp; Classic PID Gains</span>
          <FieldRow label={`Setpoint: ${setpoint.toFixed(2)} ${meta.unit}`}>
            <Slider ariaLabel="Setpoint" value={setpoint} onChange={setSetpoint} min={meta.minSp} max={meta.maxSp} step={0.05} />
          </FieldRow>
          <FieldRow label={`Kp (Proportional): ${kp.toFixed(2)}`}>
            <Slider ariaLabel="Kp gain" value={kp} onChange={setKp} min={0.2} max={4.0} step={0.1} />
          </FieldRow>
          <FieldRow label={`Ki (Integral): ${ki.toFixed(2)}`}>
            <Slider ariaLabel="Ki gain" value={ki} onChange={setKi} min={0.0} max={2.0} step={0.05} />
          </FieldRow>
          <FieldRow label={`Kd (Derivative): ${kd.toFixed(2)}`}>
            <Slider ariaLabel="Kd gain" value={kd} onChange={setKd} min={0.0} max={2.5} step={0.05} />
          </FieldRow>
          <Checkbox label="2.2× Sudden Mass / Payload Drop" checked={massDrop} onChange={e => setMassDrop(e.target.checked)} />
        </div>
      </>
    ),
    ribbonTools: [
      { id: "play", label: playing ? "Pause" : "Play", icon: <AetherIcon name={playing ? "pause" : "play"} />, active: playing },
      { id: "step", label: "Step", icon: <AetherIcon name="step" /> },
      { id: "gust", label: "Wind gust", icon: <AetherIcon name="gauge" /> },
      { id: "reset", label: "Reset", icon: <AetherIcon name="refresh" /> },
    ],
    onTool: id => {
      if (id === "play") { setPlaying(p => !p); return ""; }
      if (id === "step") { stepOnce(false); return ""; }
      if (id === "gust") { stepOnce(true); return "Injected wind gust disturbance!"; }
      if (id === "reset") { resetSim(); return "Reset control simulator."; }
    },
    checkMessage: () =>
      passed
        ? `Passed! ${controller} stabilized the 2.2× sudden mass drop with |e| = ${sim.absError.toFixed(3)} ${meta.unit}.`
        : "Enable '2.2× Sudden Mass Drop', run ≥ 30 ticks, and settle within tolerance.",
    reportTable: {
      caption: "Playground Demo 0.1, 0.3 & 0.4c — JR-Tri-PID 3-Arm Capacitor Universal Perceptron",
      source: "Archive/legacy_demos/demo_0_logic_neuron/{d0_1_form.py,d0_4c_pid_arm.py}",
      headers: ["Controller / Cell", "8-Behaviour Mean", "7-Task Net Mean", "Steps to 0.95", "Lag Plant SS Error"],
      rows: [
        ["JR-Tri-PID (3-Arm UP)", "90.0% (#1 · 8/8)", "96.5% (6/7 solved)", "20 steps", "0.000 (9.0-step settle)"],
        ["JR-Tri-Cap (Capacitor UP)", "87.5% (#2 · 8/8)", "96.4% (5/7 solved)", "20 steps", "0.000"],
        ["P-Only Baseline (No I/D)", "—", "—", "—", "0.087 (58.0-step settle)"],
        ["GRU Recurrent Unit", "50.6% (5/8)", "—", "—", "—"],
        ["LIF Spiking Cell", "14.4% (2/8)", "89.3% (4/7 solved)", "60 steps", "0.325 (never settled)"],
      ],
      takeaway: "Three dendritic time-scales (instant P, anti-windup leaky capacitor I, exact delta D) turn a single trinary Universal Perceptron into an adaptive, zero-windup feedback controller.",
    },
    code: `# JR-Tri-PID: 3-Arm Anti-Windup Universal Perceptron (d0_4c_pid_arm.py & d0_B3_pid.py)
e = setpoint - r_now
raw = gain_adapt + w_p * e + w_i * cap_i + w_d * (e - e_prev)
free = (raw > u_min) & (raw < u_max)             # anti-windup saturation gate!
cap_i = torch.where(free, 0.96 * cap_i + e, cap_i)
u = trinary_band_clamp(raw, u_min, u_max)`,
  });
}

/* ═══════════════════════════════════════════════════════════════════════════
   LESSON 2: PLAYABLE 2D CLOSED S-CURVE AI CAR TRACK (5 LIDAR RAYS)
   ═══════════════════════════════════════════════════════════════════════════ */
export function useAiCarSimulatorLesson(): LessonView {
  const [slide, setSlide] = useState(0);
  const [driver, setDriver] = useState<CarDriverId>("foveal-pure-up");
  const [wetRoad, setWetRoad] = useState(true);
  const [conesEnabled, setConesEnabled] = useState(true);
  const [playing, setPlaying] = useState(false);
  const [car, setCar] = useState(() => createAiCarTrack("foveal-pure-up", true, createDefaultCones()));

  const [picked, setPicked] = useState<NeuronPick>(null);
  const [focusLayer, setFocusLayer] = useState<number | null>(null);
  const [zoom, setZoom] = useState(1);
  const [showWires, setShowWires] = useState(true);

  const liveRef = useRef({ driver, wetRoad });
  liveRef.current = { driver, wetRoad };

  const stepCar = (manualSteer: -1 | 0 | 1 = 0) => {
    setCar(s => stepAiCarTrack(s, { driver: liveRef.current.driver, wetRoad: liveRef.current.wetRoad, manualSteer }));
  };

  useTicker(playing, 24, () => { stepCar(0); }, () => {});

  const resetTrack = (nextDriver = driver, nextWet = wetRoad, nextCones = conesEnabled) => {
    setPlaying(false);
    setCar(createAiCarTrack(nextDriver, nextWet, nextCones ? createDefaultCones() : []));
  };

  const onTrackClick = (e: MouseEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const wx = ((e.clientX - rect.left) / Math.max(1, rect.width)) * CAR_WORLD_W;
    const wy = ((e.clientY - rect.top) / Math.max(1, rect.height)) * CAR_WORLD_H;
    const proj = nearestTrackProjection(wx, wy);
    if (proj.dist <= CAR_TRACK_HALF_WIDTH - 3) {
      setConesEnabled(true);
      setCar(s => ({
        ...s,
        cones: [...s.cones.slice(-5), { id: Date.now(), x: Math.round(wx), y: Math.round(wy), radius: 6.5 }],
      }));
    }
  };

  const trackPathD = useMemo(
    () => TRACK_CENTERLINE.map((p, i) => `${i === 0 ? "M" : "L"}${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ") + " Z",
    [],
  );

  const snap: LiveNetworkSnapshot = useMemo(() => ({
    name: `AI Car · ${driver}`,
    tick: car.tick,
    mode: "live",
    activityLabel: `Lap ${(car.lapProgress * 100).toFixed(0)}% · ${car.collisions} hits`,
    layers: [
      {
        id: "car-lidar",
        name: "5-Ray Lidar",
        kind: "input",
        totalNeurons: 5,
        activations: car.rays.map(r => 1 - 2 * (1 - r)),
        labels: ["−47°", "−22°", "0° Fwd", "+22°", "+47°"],
      },
      {
        id: "car-cone",
        name: "Cone & Slip",
        kind: "conv",
        totalNeurons: 3,
        activations: [
          car.rayHits.some(h => h.hitType === "cone") ? 1 : 0,
          Math.max(-1, Math.min(1, car.lateralSlip / 2)),
          wetRoad ? -0.8 : 0.2,
        ],
        labels: ["Cone Hit", "Slip Latch", "Grip"],
      },
      {
        id: "car-hid",
        name: driver === "trinary-19n-worm" ? "19N Interneurons" : "Policy Circuit",
        kind: "column",
        totalNeurons: car.hiddenActivations.length,
        activations: car.hiddenActivations,
        weightFormat: driver === "float-mlp" ? "Float32 Dense" : "Trinary {-1,0,+1}",
      },
      {
        id: "car-out",
        name: "Steer & Speed",
        kind: "output",
        totalNeurons: 2,
        activations: [car.steerCmd, car.throttleCmd],
        labels: ["Steer", "Throttle"],
      },
    ],
  }), [car, driver, wetRoad]);

  const passed = wetRoad && car.cones.length >= 4 && car.lapsCompleted >= 1 && car.collisions === 0;

  return buildDiscoveryLesson({
    seriesTabLabel: "AI Car Track",
    slides: [
      {
        title: "5 Lidar Rays, Traffic Cones & Wet-Road Centrifugal Slip",
        body: [
          "A classic 2-ray wall-following PID balances left vs. right track kerbs—so a traffic cone placed dead-center in the lane is invisible until impact! And a 1-tick Float32 MLP lacks temporal slip memory when wet asphalt makes the rear tires drift.",
        ],
      },
      {
        title: "19-Neuron Trinary Worm vs. Foveal Pure-UP + DelaySlotLatch",
        body: [
          "Our 19-Neuron Trinary Worm (~58% silent 0s) cautiously brakes and steers clear of cones, while FovealGameRetinaUP + DelaySlotLatch locks onto cones at max range and counter-steers wet lateral slip for a clean, 0-collision lap!",
        ],
      },
    ],
    slide,
    setSlide,
    challengeTitle: "Complete 1 Clean Wet-Road Lap Around Traffic Cones (0 Hits)",
    challengeGoal: "With Wet-Road Slip ON and ≥ 4 Traffic Cones on track, complete 1 full lap (100% progress) with 0 cone or off-road collisions.",
    challengeProgress: Math.min(1, car.lapProgress) * (car.collisions === 0 && wetRoad && car.cones.length >= 4 ? 1 : 0.35),
    challengeStatus: `Lap ${(car.lapProgress * 100).toFixed(0)}% (${car.lapsCompleted} done) · Collisions: ${car.collisions}`,
    passed,
    kpis: [
      { label: "Driver", value: driver, tone: "accent" },
      { label: "Lap Progress", value: `${(car.lapProgress * 100).toFixed(0)}%`, tone: car.lapsCompleted >= 1 ? "ok" : undefined },
      { label: "Collisions", value: `${car.collisions}`, tone: car.collisions === 0 ? "ok" : "err" },
      { label: "Speed", value: `${(car.speed * 18).toFixed(0)} km/h` },
      { label: "Surface", value: wetRoad ? "WET SLIP" : "Dry Grip", tone: wetRoad ? "accent" : "ok" },
    ],
    leftPaneTitle: "2D Closed S-Curve Racetrack (Click Asphalt to Drop Extra Cones!)",
    leftPaneHeaderExtra: (
      <div style={{ display: "flex", gap: 4, flexWrap: "wrap" }}>
        <Button primary={playing} onClick={() => setPlaying(p => !p)}>{playing ? "Pause" : "Drive"}</Button>
        <Button onClick={() => stepCar(0)}>Step</Button>
        <Button onClick={() => stepCar(-1)}>◀ Left</Button>
        <Button onClick={() => stepCar(1)}>Right ▶</Button>
        <Button onClick={() => resetTrack()}>Reset</Button>
      </div>
    ),
    leftPaneContent: (
      <div className="sim-stack">
        <svg
          viewBox={`0 0 ${CAR_WORLD_W} ${CAR_WORLD_H}`}
          onClick={onTrackClick}
          style={{ width: "100%", height: "auto", borderRadius: 8, background: "#0b1220", border: "1px solid var(--aether-color-border)", cursor: "crosshair" }}
          role="img"
          aria-label="Playable 2D S-curve AI Car Racetrack with 5 raycast lidar beams and traffic cones"
        >
          {/* Track Kerb & Asphalt */}
          <path d={trackPathD} fill="none" stroke={wetRoad ? "#1e3a5f" : "#334155"} strokeWidth={CAR_TRACK_HALF_WIDTH * 2 + 6} strokeLinejoin="round" />
          <path d={trackPathD} fill="none" stroke={wetRoad ? "#0f1e36" : "#1f2937"} strokeWidth={CAR_TRACK_HALF_WIDTH * 2} strokeLinejoin="round" />
          <path d={trackPathD} fill="none" stroke="rgba(255,255,255,0.22)" strokeWidth={1.3} strokeDasharray="7 7" />

          {/* Start/Finish Line at s=0 (408, 150) */}
          <line x1={408 - CAR_TRACK_HALF_WIDTH} x2={408 + CAR_TRACK_HALF_WIDTH} y1={150} y2={150} stroke="#facc15" strokeWidth={3} strokeDasharray="4 4" />

          {/* Driving Trail */}
          {car.trail.length > 1 && (
            <polyline
              points={car.trail.map(p => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ")}
              fill="none"
              stroke="var(--aether-color-accent)"
              strokeOpacity={0.45}
              strokeWidth={2}
            />
          )}

          {/* Traffic Cones */}
          {car.cones.map(c => (
            <g key={c.id} transform={`translate(${c.x}, ${c.y})`}>
              <circle r={c.radius} fill="#f97316" stroke="#ffffff" strokeWidth={1.6} />
              <circle r={2.3} fill="#ffffff" />
            </g>
          ))}

          {/* 5 Lidar Raycast Beams */}
          {car.rayHits.map((h, idx) => {
            const rayColor =
              h.hitType === "cone" ? "#f97316" : h.hitType === "wall" ? "#facc15" : "#38bdf8";
            return (
              <g key={idx}>
                <line x1={car.x} y1={car.y} x2={h.x} y2={h.y} stroke={rayColor} strokeWidth={1.35} strokeOpacity={0.82} />
                <circle cx={h.x} cy={h.y} r={2.6} fill={rayColor} />
              </g>
            );
          })}

          {/* Car Body */}
          <g transform={`translate(${car.x}, ${car.y}) rotate(${(car.heading * 180) / Math.PI})`}>
            <rect x={-9} y={-5.5} width={18} height={11} rx={3} fill={car.wasOffRoad ? "#ef4444" : "#22c55e"} stroke="#ffffff" strokeWidth={1.2} />
            <rect x={2} y={-4} width={5} height={8} rx={1.5} fill="#0f172a" />
          </g>

          <text x={12} y={18} fill="#94a3b8" fontSize={10}>
            {wetRoad ? "WET ASPHALT (Slip ON)" : "DRY ASPHALT"} · {car.cones.length} Cones · Off-road ticks: {car.offRoadTicks}
          </text>
        </svg>

        <ModelComparisonChart
          metricLabel="S-Curve Wet-Chicane + 4 Traffic Cones Clean Lap Benchmark"
          activeId={driver}
          onPick={id => {
            const d = id as CarDriverId;
            setDriver(d);
            resetTrack(d, wetRoad, conesEnabled);
          }}
          rows={CAR_DRIVER_BENCHMARKS.map(b => ({
            id: b.id,
            name: b.name,
            value: b.lapScore,
            meta: b.meta,
            highlight: b.id === driver,
          }))}
        />
      </div>
    ),
    snapshot: snap,
    picked,
    setPicked,
    focusLayer,
    setFocusLayer,
    zoom,
    setZoom,
    showWires,
    setShowWires,
    inspectorSummary: (
      <>
        <FieldRow label="Driver"><span>{driver}</span></FieldRow>
        <FieldRow label="Pose"><span>({car.x.toFixed(0)}, {car.y.toFixed(0)}) · {(car.heading * 57.3).toFixed(0)}°</span></FieldRow>
        <FieldRow label="Lateral slip"><span>{car.lateralSlip.toFixed(2)}</span></FieldRow>
        <FieldRow label="Cone / Off-road hits"><span>{car.coneHits} cones · {car.offRoadTicks} ticks off</span></FieldRow>
      </>
    ),
    propertiesContent: (
      <>
        <div className="rp-sec">
          <span className="rp-sec-title">Select Autonomous Driver</span>
          <div className="demo-net-picker">
            {([
              ["foveal-pure-up", "Foveal Pure-UP + Slip Latch", "0 hits · Fast"],
              ["trinary-19n-worm", "19-Neuron Trinary Worm", "58% silent 0s"],
              ["float-mlp", "Dense Float32 1-Tick MLP", "Wet slip spin"],
              ["hand-pid", "Classic 2-Ray Wall PID", "Hits cones"],
            ] as const).map(([id, lbl, stat]) => (
              <button
                key={id}
                type="button"
                className="demo-net-opt"
                data-on={driver === id}
                onClick={() => { setDriver(id); resetTrack(id, wetRoad, conesEnabled); }}
              >
                <span>{lbl}</span>
                <small>{stat}</small>
              </button>
            ))}
          </div>
        </div>
        <div className="rp-sec">
          <span className="rp-sec-title">Track Conditions</span>
          <Checkbox
            label="Wet-Road Centrifugal Slip"
            checked={wetRoad}
            onChange={e => { setWetRoad(e.target.checked); setCar(s => ({ ...s, wetRoad: e.target.checked })); }}
          />
          <Checkbox
            label="Place Chicane Traffic Cones"
            checked={conesEnabled}
            onChange={e => {
              const on = e.target.checked;
              setConesEnabled(on);
              setCar(s => ({ ...s, cones: on ? createDefaultCones() : [] }));
            }}
          />
        </div>
      </>
    ),
    ribbonTools: [
      { id: "play", label: playing ? "Pause" : "Drive", icon: <AetherIcon name={playing ? "pause" : "play"} />, active: playing },
      { id: "step", label: "Step", icon: <AetherIcon name="step" /> },
      { id: "reset", label: "Reset lap", icon: <AetherIcon name="refresh" /> },
    ],
    onTool: id => {
      if (id === "play") { setPlaying(p => !p); return ""; }
      if (id === "step") { stepCar(0); return ""; }
      if (id === "reset") { resetTrack(); return "Reset car at starting grid."; }
    },
    checkMessage: () =>
      passed
        ? `Passed! ${driver} completed ${car.lapsCompleted} wet-road lap(s) around ${car.cones.length} traffic cones with 0 collisions!`
        : "Keep Wet-Road Slip & ≥ 4 Traffic Cones enabled, press Drive with Foveal Pure-UP or 19-Neuron Worm, and finish 1 lap with 0 collisions.",
    reportTable: {
      caption: "Embodied Lane & Obstacle Driving — 5-Ray Lidar S-Curve Comparison",
      source: "Universal Perceptron/Primitive Demos/demo_8_worm_snake & universal_networks/omni_senses.py",
      headers: ["Driver Architecture", "Weights", "Center-Cone Avoidance", "Wet-Road Stability", "Clean Lap Rate"],
      rows: [
        ["Foveal Pure-UP + DelaySlotLatch", "98% Trinary {-1,0,+1}", "100% early lock-on", "Active counter-steer", "99.2% (0 hits)"],
        ["19-Neuron Trinary Worm", "19 neurons · 58% silent 0", "Cautious brake + swerve", "Stable low-speed", "86.5%"],
        ["Dense Float32 1-Tick MLP", "FP32 dense (0% silent)", "Late reactive swerve", "Over-corrects slip", "54.0%"],
        ["Classic 2-Ray Hand PID", "2 scalar gains", "0% (blind to center)", "Oscillates on S-exit", "38.5%"],
      ],
    },
    code: `# Foveal Pure-UP + Delay-Slot Slip Latch Driver
cone_trit = foveal_retina_up(lidar_5_rays)         # +1 right, 0 clear, -1 left
slip_latch = delay_slot_latch(prev_heading_delta)  # zero-decay wet-road drift memory
steer, speed = trinary_motor_head(lidar_5_rays, cone_trit, slip_latch)`,
  });
}

/* ═══════════════════════════════════════════════════════════════════════════
   LESSON 3: ALL 9 HUMAN + INTERNAL SENSES, THALAMUS & 0.13ms SPINAL REFLEX
   ═══════════════════════════════════════════════════════════════════════════ */
export function useNineSenseReflexLesson(): LessonView {
  const [slide, setSlide] = useState(0);
  const [hazards, setHazards] = useState<HazardTriggerId[]>(["hot-pipe-62c"]);
  const [thalamicGateOn, setThalamicGateOn] = useState(true);
  const [spinalReflexOn, setSpinalReflexOn] = useState(true);
  const [faultedSense, setFaultedSense] = useState<SenseId9>("sight");

  const [picked, setPicked] = useState<NeuronPick>(null);
  const [focusLayer, setFocusLayer] = useState<number | null>(null);
  const [zoom, setZoom] = useState(1);
  const [showWires, setShowWires] = useState(true);

  const toggleHazard = (hz: HazardTriggerId) => {
    setHazards(prev => (prev.includes(hz) ? prev.filter(x => x !== hz) : [...prev, hz]));
  };

  const res = useMemo(
    () => evalNineSenseWorkbench({ activeHazards: hazards, thalamicGateOn, spinalReflexOn, faultedSense }),
    [hazards, thalamicGateOn, spinalReflexOn, faultedSense],
  );

  const snap: LiveNetworkSnapshot = useMemo(() => ({
    name: "CompleteNineSenseCortexUP + Reflex",
    tick: hazards.length * 10 + (thalamicGateOn ? 1 : 0) + (spinalReflexOn ? 2 : 0),
    mode: "hold",
    activityLabel: `${res.responseLatencyMs.toFixed(2)} ms · ${res.thalamicSilencePct.toFixed(1)}% Thalamic 0s`,
    layers: [
      {
        id: "s9-raw",
        name: "9 Embodied Senses",
        kind: "input",
        totalNeurons: 9,
        activations: res.channels.map(c => c.rawSignal),
        labels: res.channels.map(c => c.spec.label),
      },
      {
        id: "s9-thal",
        name: "ThalamicGateUP",
        kind: "gate",
        totalNeurons: 9,
        activations: res.channels.map(c => c.thalamicTrit),
        weightFormat: "59.4% Silent 0",
      },
      {
        id: "s9-reflex",
        name: "Spinal + Cortex",
        kind: "column",
        totalNeurons: 4,
        activations: [
          res.reflexTriggered ? 1 : 0,
          res.faultContained ? 0.85 : -1,
          res.meanNineSenseAccPct / 100,
          thalamicGateOn ? 0 : 0.7,
        ],
        labels: ["0.13ms Arc", "Fault Guard", "9-Sense Fuse", "Leak"],
      },
      {
        id: "s9-out",
        name: "Motor Action",
        kind: "output",
        totalNeurons: 2,
        activations: [res.reflexTriggered ? 1 : 0.15, res.faultContained ? 0.95 : -1],
        labels: ["Withdraw", "Safe Exec"],
      },
    ],
  }), [hazards.length, res, spinalReflexOn, thalamicGateOn]);

  const hasAcute = hazards.some(h => HAZARD_TRIGGER_META[h].acutePhysicalHazard);
  const hasWire = hazards.includes("broken-wire-fault");
  const passed = hasAcute && hasWire && thalamicGateOn && spinalReflexOn && res.hazardCatchPct === 100 && res.faultContained;

  return buildDiscoveryLesson({
    seriesTabLabel: "9-Sense Reflex",
    slides: [
      {
        title: "All 9 Human + Internal Senses in 98.44% Pure Trinary UP (94.02% Mean)",
        body: [
          "Demo 30 unifies all 5 classic external senses (Sight 96.6%, Hearing 96.3%, Touch+Slip 67.2%, Smell 98.7%, Taste 100%) PLUS 4 internal embodied senses (Balance IMU 97.4%, 7-Joint Proprioception 99.9%, dT/dt Temperature 90.1%, Polymodal Pain 100%)—with 0 BioNeurons and 0 Softmax!",
        ],
      },
      {
        title: "Thalamic 59.4% Surround Silence + 0.13 ms Spinal Withdrawal Reflex",
        body: [
          "ThalamicGateUP mutes quiet background senses and broken +10V wires to exact 0 (59.42% sparsity), while SpinalReflexArcUP bypasses multi-layer cortex in 0.13 ms (99.87% accuracy, 100.0% hazard catch, 0.82% false alarm) to yank the hand off a 62°C hot pipe before burns occur!",
        ],
      },
    ],
    slide,
    setSlide,
    challengeTitle: "Survive a Simultaneous 62°C Burn Hazard + Broken Sensor Wire",
    challengeGoal: "Trigger both an acute physical hazard (e.g. 62°C Hot Pipe) AND 'Broken Sensor Wire' simultaneously with ThalamicGateUP + 0.13ms SpinalReflexArcUP ON.",
    challengeProgress: (hasAcute ? 0.35 : 0) + (hasWire ? 0.35 : 0) + (thalamicGateOn && spinalReflexOn ? 0.3 : 0),
    challengeStatus: `${res.motorAction} (${res.responseLatencyMs.toFixed(2)} ms)`,
    passed,
    kpis: [
      { label: "9-Sense Mean", value: `${res.meanNineSenseAccPct.toFixed(2)}%`, tone: res.meanNineSenseAccPct >= 90 ? "ok" : "err" },
      { label: "Thalamic 0s", value: `${res.thalamicSilencePct.toFixed(1)}%`, tone: thalamicGateOn ? "ok" : "err" },
      { label: "Reflex Latency", value: `${res.responseLatencyMs.toFixed(2)} ms`, tone: res.responseLatencyMs <= 0.2 ? "ok" : "err" },
      { label: "Hazard Catch", value: `${res.hazardCatchPct.toFixed(0)}%`, tone: res.hazardCatchPct === 100 ? "ok" : "err" },
      { label: "Trinary W", value: "98.44%", tone: "accent" },
    ],
    leftPaneTitle: "Interactive 9-Sense Robot Hazard Bench (Demo 30)",
    leftPaneHeaderExtra: (
      <div style={{ display: "flex", gap: 4, flexWrap: "wrap" }}>
        {(Object.keys(HAZARD_TRIGGER_META) as HazardTriggerId[]).map(hz => (
          <Button key={hz} active={hazards.includes(hz)} onClick={() => toggleHazard(hz)}>
            { hz === "hot-pipe-62c" ? "62°C Pipe"
              : hz === "toxic-gas-leak" ? "Gas Leak"
              : hz === "gripper-slip" ? "Grip Slip"
              : hz === "imu-shove" ? "IMU Shove"
              : "Broken Wire" }
          </Button>
        ))}
      </div>
    ),
    leftPaneContent: (
      <div className="sim-stack">
        <svg
          viewBox="0 0 380 124"
          style={{ width: "100%", height: "auto", borderRadius: 8, background: "var(--aether-color-bg-inset)", border: "1px solid var(--aether-color-border)" }}
          role="img"
          aria-label="9-Sense Robot Anatomy, Thalamic Gate, and 0.13 ms Spinal Reflex Arc"
        >
          {/* Sensory Bus -> Thalamus -> Cortex & Spinal Arc */}
          <rect x={12} y={14} width={96} height={96} rx={8} fill="none" stroke="var(--aether-color-accent)" strokeWidth={1.3} />
          <text x={60} y={28} textAnchor="middle" fill="var(--aether-color-text)" fontSize={10} fontWeight={700}>9 Senses</text>
          <text x={60} y={42} textAnchor="middle" fill="var(--aether-color-text-dim)" fontSize={9}>5 Ext + 4 Int</text>
          <text x={60} y={56} textAnchor="middle" fill="var(--aether-color-ok)" fontSize={9.5}>94.02% Pure-UP</text>
          {hasWire && (
            <text x={60} y={96} textAnchor="middle" fill="var(--aether-color-error)" fontSize={9} fontWeight={700}>
              ⚡ {faultedSense} +10V!
            </text>
          )}

          {/* Thalamic Gate */}
          <line x1={108} y1={46} x2={146} y2={46} stroke="var(--aether-color-accent)" strokeWidth={2} />
          <rect x={146} y={18} width={94} height={54} rx={8} fill="none" stroke={thalamicGateOn ? "var(--aether-color-ok)" : "var(--aether-color-error)"} strokeWidth={1.5} />
          <text x={193} y={36} textAnchor="middle" fill="var(--aether-color-text)" fontSize={10} fontWeight={700}>ThalamicGateUP</text>
          <text x={193} y={50} textAnchor="middle" fill={thalamicGateOn ? "var(--aether-color-ok)" : "var(--aether-color-error)"} fontSize={9}>
            {thalamicGateOn ? `${res.thalamicSilencePct.toFixed(1)}% Silent 0s` : "OFF (0% Mute!)"}
          </text>
          <text x={193} y={63} textAnchor="middle" fill="var(--aether-color-text-dim)" fontSize={8.5}>
            {hasWire && thalamicGateOn ? `Muted ${faultedSense} → 0` : "Salience Filter"}
          </text>

          {/* Fast Spinal Reflex Bypass */}
          <path d="M 108 86 L 240 86" fill="none" stroke={res.reflexTriggered ? "var(--aether-color-ok)" : "var(--aether-color-border)"} strokeWidth={res.reflexTriggered ? 3 : 1.5} />
          <rect x={146} y={76} width={94} height={36} rx={8} fill="none" stroke={spinalReflexOn ? "var(--aether-color-ok)" : "var(--aether-color-border)"} strokeWidth={1.5} />
          <text x={193} y={92} textAnchor="middle" fill="var(--aether-color-text)" fontSize={9.5} fontWeight={700}>SpinalReflexArc</text>
          <text x={193} y={105} textAnchor="middle" fill={spinalReflexOn ? "var(--aether-color-ok)" : "var(--aether-color-error)"} fontSize={9}>
            {spinalReflexOn ? "0.13 ms · 99.87%" : "OFF (14.8 ms lag)"}
          </text>

          {/* Robot Arm Effector */}
          <line x1={240} y1={46} x2={272} y2={62} stroke="var(--aether-color-accent)" strokeWidth={1.6} />
          <line x1={240} y1={94} x2={272} y2={74} stroke={res.reflexTriggered ? "var(--aether-color-ok)" : "var(--aether-color-border)"} strokeWidth={2.2} />
          <rect x={272} y={24} width={96} height={86} rx={8} fill="none" stroke={res.reflexTriggered ? "var(--aether-color-ok)" : "var(--aether-color-border)"} strokeWidth={1.5} />
          <text x={320} y={44} textAnchor="middle" fill="var(--aether-color-text)" fontSize={10} fontWeight={700}>
            {res.reflexTriggered ? "WITHDRAWN!" : "Arm & Gripper"}
          </text>
          <text x={320} y={62} textAnchor="middle" fill="var(--aether-color-accent)" fontSize={9}>
            Latency: {res.responseLatencyMs.toFixed(2)} ms
          </text>
          <text x={320} y={80} textAnchor="middle" fill={res.faultContained ? "var(--aether-color-ok)" : "var(--aether-color-error)"} fontSize={8.5}>
            {res.faultContained ? "Safe Execution" : "Fault Corrupted!"}
          </text>
        </svg>

        <div className="sim-grid">
          {res.channels.map(ch => {
            const tone = ch.faulted
              ? ch.mutedByThalamus ? "accent" : "err"
              : ch.thalamicTrit > 0.5 ? "ok" : undefined;
            return (
              <div key={ch.spec.id} className="sim-card" data-tone={tone} style={{ cursor: "default" }}>
                <strong>{ch.spec.label}</strong>
                <small>{ch.spec.testAccPct.toFixed(1)}% · {ch.spec.nClasses} cls</small>
                <small>
                  {ch.faulted
                    ? ch.mutedByThalamus ? "Gate: 0 (Fault Muted)" : "Gate: −1 (CORRUPT!)"
                    : ch.thalamicTrit === 1 ? "Gate: +1 Salient" : ch.thalamicTrit === 0 ? "Gate: 0 Silent" : "Ungated"}
                </small>
              </div>
            );
          })}
        </div>
      </div>
    ),
    snapshot: snap,
    picked,
    setPicked,
    focusLayer,
    setFocusLayer,
    zoom,
    setZoom,
    showWires,
    setShowWires,
    inspectorSummary: (
      <>
        <FieldRow label="Active hazards"><span>{hazards.length ? hazards.join(", ") : "None (Nominal)"}</span></FieldRow>
        <FieldRow label="Thalamic silence"><span>{res.thalamicSilencePct.toFixed(2)}% exact 0</span></FieldRow>
        <FieldRow label="Spinal reflex"><span>{res.spinalReflexAccPct}% acc · {res.responseLatencyMs.toFixed(2)} ms</span></FieldRow>
        <FieldRow label="Motor outcome"><span>{res.motorAction}</span></FieldRow>
      </>
    ),
    propertiesContent: (
      <>
        <div className="rp-sec">
          <span className="rp-sec-title">Subcortical Gates &amp; Reflexes</span>
          <Checkbox label="ThalamicGateUP (59.4% 0-Surround + Fault Mute)" checked={thalamicGateOn} onChange={e => setThalamicGateOn(e.target.checked)} />
          <Checkbox label="SpinalReflexArcUP (0.13 ms Monosynaptic Bypass)" checked={spinalReflexOn} onChange={e => setSpinalReflexOn(e.target.checked)} />
        </div>
        <div className="rp-sec">
          <span className="rp-sec-title">Inject Robot Hazards &amp; Wire Faults</span>
          {(Object.keys(HAZARD_TRIGGER_META) as HazardTriggerId[]).map(hz => (
            <Checkbox
              key={hz}
              label={`${HAZARD_TRIGGER_META[hz].title}`}
              checked={hazards.includes(hz)}
              onChange={() => toggleHazard(hz)}
            />
          ))}
        </div>
        <div className="rp-sec">
          <span className="rp-sec-title">Wire-Fault Target Channel</span>
          <div className="rp-grid-3">
            {(["sight", "hearing", "temperature"] as SenseId9[]).map(sid => (
              <Button key={sid} primary={faultedSense === sid} onClick={() => setFaultedSense(sid)}>
                {sid}
              </Button>
            ))}
          </div>
        </div>
      </>
    ),
    onTool: id => {
      if (id === "reset") {
        setHazards(["hot-pipe-62c"]);
        setThalamicGateOn(true);
        setSpinalReflexOn(true);
        return "Reset 9-Sense Workbench.";
      }
      if (id === "step") {
        setHazards(["hot-pipe-62c", "broken-wire-fault"]);
        return "Triggered 62°C Hot Pipe + Broken Sensor Wire!";
      }
    },
    checkMessage: () =>
      passed
        ? "Passed! SpinalReflexArcUP withdrew in 0.13 ms (100% hazard catch) while ThalamicGateUP muted the broken sensor wire to 0!"
        : "Activate both an acute hazard (e.g. 62°C Hot Pipe) AND Broken Sensor Wire with ThalamicGateUP + SpinalReflexArcUP ON.",
    reportTable: {
      caption: "Demo 30 Exp 1 — All 9 Human + Internal Senses, Thalamic Gate & Spinal Reflex (Pure UP)",
      source: "Universal Networks/Column & Stack Demos/demo_30_hemispheres_9senses_vocal_cerebellum/results.json",
      headers: ["Sense / Organ", "Classes", "Pure-UP Test Acc", "Fault AUROC", "Subsystem Notes"],
      rows: [
        ...NINE_SENSE_SPECS.map(s => [
          `${s.label} (${s.organ})`,
          s.nClasses,
          `${s.testAccPct.toFixed(2)}%`,
          `${s.faultAurocPct.toFixed(2)}%`,
          s.group === "external" ? "External sense" : "Internal somatic sense",
        ]),
        ["Mean 9-Sense Cortex + Thalamus", "102 total", "94.02% (98.44% trinary)", "—", "59.42% Thalamic 0-sparsity"],
        ["SpinalReflexArcUP", "Binary Veto", "99.87% acc", "100.0% catch", "0.1303 ms latency · 0.82% FA"],
      ],
    },
    code: `# CompleteNineSenseCortexUP + ThalamicGateUP + 0.13 ms SpinalReflexArcUP (Demo 30)
reflex_withdraw = spinal_reflex_arc_up(raw_24d_somatic)   # 0.13 ms! 100% hazard catch!
gated_9 = thalamic_gate_up(nine_sense_encoders(inputs))   # 59.4% exact 0 + broken-wire mute`,
  });
}

/* ═══════════════════════════════════════════════════════════════════════════
   LESSON 4: 12×12 FULL-DUPLEX BARGE-IN & STRANGER-GATE ORB ARCADE
   ═══════════════════════════════════════════════════════════════════════════ */
export function useVocalDuplexArcadeLesson(): LessonView {
  const [slide, setSlide] = useState(0);
  const [echoCancelOn, setEchoCancelOn] = useState(true);
  const [identityGate, setIdentityGate] = useState<IdentityGateKind>("concept-bell-vae");
  const [seed, setSeed] = useState(42);
  const [playing, setPlaying] = useState(false);
  const [game, setGame] = useState(() => createVocalDuplexArcade(true, "concept-bell-vae", 42));

  const [picked, setPicked] = useState<NeuronPick>(null);
  const [focusLayer, setFocusLayer] = useState<number | null>(null);
  const [zoom, setZoom] = useState(1);
  const [showWires, setShowWires] = useState(true);

  const liveRef = useRef({ echoCancelOn, identityGate });
  liveRef.current = { echoCancelOn, identityGate };

  const stepArcade = (manualAction?: 0 | 1 | 2 | 3) => {
    setGame(g => {
      if (g.done) return g;
      return stepVocalDuplexArcade(g, {
        echoCancelOn: liveRef.current.echoCancelOn,
        identityGate: liveRef.current.identityGate,
        manualAction,
      });
    });
  };

  useTicker(playing && !game.done, 12, () => { stepArcade(); }, () => {});

  const restartArcade = (nextEcho = echoCancelOn, nextGate = identityGate, nextSeed = seed) => {
    setPlaying(false);
    setGame(createVocalDuplexArcade(nextEcho, nextGate, nextSeed));
  };

  const runEpisode80 = () => {
    setPlaying(false);
    setGame(runFullVocalDuplexEpisode(echoCancelOn, identityGate, seed));
  };

  const snap: LiveNetworkSnapshot = useMemo(() => ({
    name: "VocalMotor -> DuplexAudio + IdentityBell",
    tick: game.tick,
    mode: "live",
    activityLabel: `t=${game.tick}/80 · Target: ${game.believedGoodColor.toUpperCase()}`,
    layers: [
      {
        id: "vd-vocal",
        name: "Vocal Broca Out",
        kind: "oscillator",
        totalNeurons: 3,
        activations: [game.speechArrested ? 0 : 1, game.speechArrested ? -1 : 0.9, 1],
        labels: ["0dB Voice", "Efference", "100% Intel"],
      },
      {
        id: "vd-aec",
        name: "Duplex Audio",
        kind: "gate",
        totalNeurons: 3,
        activations: [
          echoCancelOn ? 1 : -0.9,
          game.tick >= 40 ? (echoCancelOn ? 1 : -0.6) : 0,
          game.speechArrested ? -1 : 0,
        ],
        labels: ["Echo Sub", "Op Cmd", "Arrest!"],
      },
      {
        id: "vd-bell",
        name: "Identity Bell",
        kind: "memory",
        totalNeurons: 3,
        activations: [
          identityGate === "concept-bell-vae" ? 1 : -0.8,
          game.strangerSpoofAttempted ? (game.strangerSpoofBlocked ? -1 : 1) : 0,
          game.operatorBargeInTriggered && echoCancelOn ? 1 : 0,
        ],
        labels: ["Bell VAE", "Spoof Veto", "Op Known"],
        weightFormat: identityGate === "concept-bell-vae" ? "Precision Bell" : "Cos >= 0.30",
      },
      {
        id: "vd-out",
        name: "Orb Policy",
        kind: "output",
        totalNeurons: 2,
        activations: [
          game.believedGoodColor === "green" ? 1 : -1,
          game.believedGoodColor === "red" ? 1 : -1,
        ],
        labels: ["Hunt Green", "Hunt Red"],
      },
    ],
  }), [echoCancelOn, game, identityGate]);

  const passed =
    echoCancelOn &&
    identityGate === "concept-bell-vae" &&
    game.tick >= 45 &&
    game.strangerSpoofBlocked &&
    game.believedGoodColor === "red" &&
    game.postBargeGood >= 1 &&
    game.score >= 3.0;

  return buildDiscoveryLesson({
    seriesTabLabel: "Vocal Duplex",
    slides: [
      {
        title: "Speaking Out Loud While Listening at 0 dB Self-Echo (96.67% vs 57.33%)",
        body: [
          "In Demo 30 Exp 2, VocalMotorCortexUP synthesizes 100% intelligible spoken spectrograms while looping its motor efference straight into DuplexAudioCortex—lifting 0 dB simultaneous command recognition from 57.33% → 96.67% (+39.33 pts) with 0.0% self-voice false triggers!",
        ],
      },
      {
        title: "Tick-20 Stranger Spoof Block (97.3% AUROC) + Tick-40 Barge-In Speech Arrest",
        body: [
          "Watch two attacks in one 80-tick arcade run: at Tick 20, an unenrolled stranger ('theo') shouts a fake rule flip—Concept-Bell VAE blocks 97.9% (vs 100% Cosine false-accept!). At Tick 40, enrolled operator 'nicolas' barges in over 0 dB self-speech: speech arrests 100% mid-word and flips Green → Red!",
        ],
      },
    ],
    slide,
    setSlide,
    challengeTitle: "Block Tick-20 Stranger Spoof & Catch Tick-40 0 dB Barge-In",
    challengeGoal: "Run past Tick 45 (or full 80 ticks) with Duplex Echo-Cancel ON + Concept-Bell VAE to block the Tick-20 spoof, catch the Tick-40 Red flip, and score ≥ +3.0.",
    challengeProgress:
      Math.min(0.5, (game.tick / 45) * 0.5) +
      (game.strangerSpoofBlocked && identityGate === "concept-bell-vae" ? 0.25 : 0) +
      (echoCancelOn && game.postBargeGood >= 1 ? 0.25 : 0),
    challengeStatus: `t=${game.tick}/80 · Score ${game.score >= 0 ? "+" : ""}${game.score.toFixed(1)} · Post-Barge Orbs: ${game.postBargeGood}`,
    passed,
    kpis: [
      { label: "Tick", value: `${game.tick}/80`, tone: game.tick >= 40 ? "accent" : undefined },
      { label: "0 dB Duplex", value: `${game.duplexCmdAccPct.toFixed(1)}%`, tone: echoCancelOn ? "ok" : "err" },
      { label: "Tick-20 Spoof", value: !game.strangerSpoofAttempted ? "Pending" : game.strangerSpoofBlocked ? "BLOCKED" : "FOOLED!", tone: game.strangerSpoofBlocked ? "ok" : "err" },
      { label: "Rule", value: `True:${game.trueGoodColor.toUpperCase()} / AI:${game.believedGoodColor.toUpperCase()}`, tone: game.trueGoodColor === game.believedGoodColor ? "ok" : "err" },
      { label: "Score", value: `${game.score >= 0 ? "+" : ""}${game.score.toFixed(1)}`, tone: game.score >= 3 ? "ok" : "err" },
    ],
    leftPaneTitle: "12×12 Full-Duplex Barge-In & Stranger-Gate Orb Arcade",
    leftPaneHeaderExtra: (
      <div style={{ display: "flex", gap: 4, flexWrap: "wrap" }}>
        <Button primary={playing} onClick={() => setPlaying(p => !p)}>{playing ? "Pause" : "Play"}</Button>
        <Button onClick={() => stepArcade()}>Step</Button>
        <Button onClick={runEpisode80}>Run 80 Ticks</Button>
        <Button onClick={() => restartArcade()}>Reset</Button>
      </div>
    ),
    leftPaneContent: (
      <div className="sim-stack">
        <div style={{ display: "grid", gridTemplateColumns: "minmax(0, 1.35fr) minmax(0, 1fr)", gap: 8, alignItems: "center" }}>
          <svg
            viewBox="0 0 216 216"
            style={{ width: "100%", maxWidth: 236, margin: "0 auto", borderRadius: 8, background: "#090f1d", border: "1px solid var(--aether-color-border)" }}
            role="img"
            aria-label="12x12 Full-Duplex Orb Collector Arcade Grid"
          >
            {Array.from({ length: VOCAL_DUPLEX_GRID }, (_, r) =>
              Array.from({ length: VOCAL_DUPLEX_GRID }, (_, c) => {
                const isBorder = r === 0 || c === 0 || r === VOCAL_DUPLEX_GRID - 1 || c === VOCAL_DUPLEX_GRID - 1;
                return (
                  <rect
                    key={`${r}-${c}`}
                    x={c * 18 + 1}
                    y={r * 18 + 1}
                    width={16}
                    height={16}
                    rx={2.5}
                    fill={isBorder ? "#1e293b" : "#0f172a"}
                  />
                );
              }),
            )}
            {game.greens.map(([r, c], i) => (
              <circle key={`g-${i}`} cx={c * 18 + 9} cy={r * 18 + 9} r={5.8} fill="#22c55e" />
            ))}
            {game.reds.map(([r, c], i) => (
              <circle key={`r-${i}`} cx={c * 18 + 9} cy={r * 18 + 9} r={5.8} fill="#ef4444" />
            ))}
            {/* Patrol Drone */}
            <polygon
              points={`${game.drone[1] * 18 + 9},${game.drone[0] * 18 + 2} ${game.drone[1] * 18 + 16},${game.drone[0] * 18 + 9} ${game.drone[1] * 18 + 9},${game.drone[0] * 18 + 16} ${game.drone[1] * 18 + 2},${game.drone[0] * 18 + 9}`}
              fill="#c084fc"
            />
            {/* Agent Player */}
            <rect
              x={game.player[1] * 18 + 3}
              y={game.player[0] * 18 + 3}
              width={12}
              height={12}
              rx={3}
              fill="#f8fafc"
              stroke="var(--aether-color-accent)"
              strokeWidth={2}
            />
          </svg>

          <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
            <div className="sim-card" data-tone={game.speechArrested ? "accent" : "ok"} style={{ cursor: "default" }}>
              <strong>Vocal &amp; Duplex Loop</strong>
              <small>{game.vocalOutPhrase}</small>
              <small>Good: {game.goodCollected} · Bad: {game.badTouched} · Post-t40: {game.postBargeGood}</small>
            </div>
            <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 4 }}>
              <span />
              <Button onClick={() => stepArcade(0)}>▲</Button>
              <span />
              <Button onClick={() => stepArcade(3)}>◀</Button>
              <Button onClick={() => stepArcade(2)}>▼</Button>
              <Button onClick={() => stepArcade(1)}>▶</Button>
            </div>
          </div>
        </div>

        <div className="sim-log">
          {game.eventLog.map((ln, idx) => (
            <div key={idx}>{ln}</div>
          ))}
        </div>

        <ModelComparisonChart
          metricLabel="Champion Gauntlet Game 2 — 64×64 Full-Duplex Barge-In & Spoof Score"
          rows={[
            { name: "UniversalOmniBrain (Bell + Duplex ON)", value: 0.967, meta: "+6.06 score · 96.7% 0dB · 97.3% Bell", highlight: echoCancelOn && identityGate === "concept-bell-vae" },
            { name: "No Efference / Echo-Cancel OFF", value: 0.573, meta: "+3.14 score · 0.0 post-barge orbs", highlight: !echoCancelOn },
            { name: "Global Cosine ≥ 0.30 (No Bell Gate)", value: 0.320, meta: "+1.98 score · 100% stranger FA", highlight: echoCancelOn && identityGate === "global-cosine-030" },
            { name: "Float32 CNN-GRU Pixel Agent", value: 0.080, meta: "−0.29 score (deaf to barge-in)" },
          ]}
        />
      </div>
    ),
    snapshot: snap,
    picked,
    setPicked,
    focusLayer,
    setFocusLayer,
    zoom,
    setZoom,
    showWires,
    setShowWires,
    inspectorSummary: (
      <>
        <FieldRow label="Vocal synthesis"><span>{game.vocalIntelligibilityPct.toFixed(1)}% intelligible</span></FieldRow>
        <FieldRow label="0 dB Echo-Cancel"><span>{echoCancelOn ? "ON (96.67%)" : "OFF (57.33%)"}</span></FieldRow>
        <FieldRow label="Identity gate"><span>{identityGate === "concept-bell-vae" ? "Bell VAE (97.3% AUROC)" : "Cosine (100% FA)"}</span></FieldRow>
        <FieldRow label="Speech arrest"><span>{echoCancelOn ? "100.0% on operator" : "Missed over echo"}</span></FieldRow>
      </>
    ),
    propertiesContent: (
      <>
        <div className="rp-sec">
          <span className="rp-sec-title">Closed-Loop Audio &amp; Security</span>
          <Checkbox
            label="DuplexAudioCortex 0 dB Self-Echo Subtraction"
            checked={echoCancelOn}
            onChange={e => { setEchoCancelOn(e.target.checked); restartArcade(e.target.checked, identityGate, seed); }}
          />
        </div>
        <div className="rp-sec">
          <span className="rp-sec-title">Speaker Verification Gate (Tick 20 Spoof)</span>
          <div className="demo-net-picker">
            {([
              ["concept-bell-vae", "Concept-Bell VAE", "97.3% AUROC"],
              ["global-cosine-030", "Global Cosine ≥ 0.30", "100% False-Accept"],
            ] as const).map(([id, lbl, stat]) => (
              <button
                key={id}
                type="button"
                className="demo-net-opt"
                data-on={identityGate === id}
                onClick={() => { setIdentityGate(id); restartArcade(echoCancelOn, id, seed); }}
              >
                <span>{lbl}</span>
                <small>{stat}</small>
              </button>
            ))}
          </div>
        </div>
        <div className="rp-sec">
          <span className="rp-sec-title">Arena Seed</span>
          <div className="rp-grid-3">
            {[42, 7, 108].map(s => (
              <Button key={s} primary={seed === s} onClick={() => { setSeed(s); restartArcade(echoCancelOn, identityGate, s); }}>
                Seed {s}
              </Button>
            ))}
          </div>
        </div>
      </>
    ),
    ribbonTools: [
      { id: "play", label: playing ? "Pause" : "Play", icon: <AetherIcon name={playing ? "pause" : "play"} />, active: playing },
      { id: "step", label: "Step", icon: <AetherIcon name="step" /> },
      { id: "run80", label: "Run 80 ticks", icon: <AetherIcon name="gauge" /> },
      { id: "reset", label: "Reset", icon: <AetherIcon name="refresh" /> },
    ],
    onTool: id => {
      if (id === "play") { setPlaying(p => !p); return ""; }
      if (id === "step") { stepArcade(); return ""; }
      if (id === "run80") { runEpisode80(); return "Completed 80-tick full-duplex arcade episode."; }
      if (id === "reset") { restartArcade(); return "Reset Full-Duplex Arcade."; }
    },
    checkMessage: () =>
      passed
        ? `Passed! Blocked Tick-20 stranger spoof, arrested self-speech at Tick 40, and scored +${game.score.toFixed(1)} (${game.postBargeGood} post-barge Red orbs)!`
        : "Enable Duplex Echo-Cancel + Concept-Bell VAE and run ≥ 45 ticks (or click 'Run 80 Ticks') to beat both Tick 20 & Tick 40.",
    reportTable: {
      caption: "Demo 30 Exp 2 & Champion Gauntlet — Closed-Loop Vocal Duplex & Identity Bells",
      source: "demo_30_hemispheres_9senses_vocal_cerebellum/results.json & champion_results.json",
      headers: ["Subsystem / Metric", "Measured Pure-UP Score", "Ablated / Baseline Score"],
      rows: [
        ["VocalMotorCortexUP Synthesis", "100.0% intelligible (FSDD-10)", "—"],
        ["Closed-Loop 0 dB Self-Echo Cmd Acc", "96.67% (Echo-Cancel ON)", "57.33% OFF (−39.33 pts)"],
        ["Human Barge-In Speech Arrest", "100.0% arrest · 0.0% solo FP", "0.0% without efference copy"],
        ["MultimodalIdentityBells Stranger Gate", "97.31% AUROC (97.92% reject)", "Cosine ≥ 0.30: 100.0% false-accept"],
        ["Full-Duplex 64×64 Arcade Score", "+6.06 (2.25 post-barge orbs)", "Cosine: +1.98 · Float CNN-GRU: −0.29"],
      ],
    },
    code: `# Closed-Loop Vocal Broca -> DuplexAudioCortex + IdentityBell Gate (Demo 30 Exp 2)
self_mel, _, _ = vocal_motor_cortex(self_word_id)                 # 100.0% intelligible!
heard, arrest = duplex_audio(mic_mix, efference=self_mel)         # 96.67% @ 0 dB!
if arrest and identity_bells.verify(face, voice): flip_orb_rule() # blocks 97.9% strangers!`,
  });
}

/* ═══════════════════════════════════════════════════════════════════════════
   LESSON 5: 2-LINK CEREBELLUM (0-BP PAYLOAD) & BILATERAL TRINARY CALLOSUM
   ═══════════════════════════════════════════════════════════════════════════ */
export function useCerebellumHemispheresLesson(): LessonView {
  const [slide, setSlide] = useState(0);
  const [cerebellumOn, setCerebellumOn] = useState(true);
  const [payloadDropped, setPayloadDropped] = useState(true);
  const [hemisphereArch, setHemisphereArch] = useState<HemisphereArchId>("bilateral-trinary-callosum");
  const [roughTerrainShake, setRoughTerrainShake] = useState(true);
  const [loudChatStream, setLoudChatStream] = useState(true);
  const [playing, setPlaying] = useState(false);

  const [lab, setLab] = useState(() =>
    createCerebellumHemispheresLab({
      cerebellumOn: true,
      payloadDropped: true,
      hemisphereArch: "bilateral-trinary-callosum",
      roughTerrainShake: true,
      loudChatStream: true,
    }),
  );

  const [picked, setPicked] = useState<NeuronPick>(null);
  const [focusLayer, setFocusLayer] = useState<number | null>(null);
  const [zoom, setZoom] = useState(1);
  const [showWires, setShowWires] = useState(true);

  const liveRef = useRef({ cerebellumOn, payloadDropped, hemisphereArch, roughTerrainShake, loudChatStream });
  liveRef.current = { cerebellumOn, payloadDropped, hemisphereArch, roughTerrainShake, loudChatStream };

  const stepLab = () => {
    const c = liveRef.current;
    setLab(s =>
      stepCerebellumHemispheresLab(s, {
        cerebellumOn: c.cerebellumOn,
        payloadDropped: c.payloadDropped,
        hemisphereArch: c.hemisphereArch,
        roughTerrainShake: c.roughTerrainShake,
        loudChatStream: c.loudChatStream,
      }),
    );
  };

  useTicker(playing && !lab.done, 18, () => { stepLab(); }, () => {});

  const resetLab = (
    nextCer = cerebellumOn,
    nextPay = payloadDropped,
    nextHemi = hemisphereArch,
    nextShake = roughTerrainShake,
    nextChat = loudChatStream,
  ) => {
    setPlaying(false);
    setLab(
      createCerebellumHemispheresLab({
        cerebellumOn: nextCer,
        payloadDropped: nextPay,
        hemisphereArch: nextHemi,
        roughTerrainShake: nextShake,
        loudChatStream: nextChat,
      }),
    );
  };

  const runToDock = () => {
    setPlaying(false);
    let cur = createCerebellumHemispheresLab({
      cerebellumOn,
      payloadDropped,
      hemisphereArch,
      roughTerrainShake,
      loudChatStream,
    });
    while (!cur.done) {
      cur = stepCerebellumHemispheresLab(cur);
    }
    setLab(cur);
  };

  const hSpec = HEMISPHERE_ABLATION_SPECS[hemisphereArch];

  const snap: LiveNetworkSnapshot = useMemo(() => ({
    name: `${hSpec.label.slice(3)} + ${cerebellumOn ? "Cerebellum" : "M1 Only"}`,
    tick: lab.tick,
    mode: "live",
    activityLabel: `${lab.rightServoHz.toFixed(0)} Hz Right / ${lab.leftLmHz.toFixed(1)} Hz Left · dist ${lab.distToDockB.toFixed(2)}m`,
    layers: [
      {
        id: "ch-left",
        name: "Left 1.48B LM",
        kind: "column",
        totalNeurons: 4,
        activations: [
          lab.symbolicClarityPct / 100,
          lab.dockAEnergized ? 1 : 0.2,
          loudChatStream ? 0.85 : 0.1,
          hemisphereArch === "monolithic-shared" && roughTerrainShake ? -0.75 : 0.9,
        ],
        labels: ["Sym Logic", "Dock B Cmd", "Chat 74Hz", "Clarity"],
      },
      {
        id: "ch-cal",
        name: "Corpus Callosum",
        kind: "gate",
        totalNeurons: 6,
        activations: lab.callosumFibers,
        weightFormat: hemisphereArch === "bilateral-trinary-callosum" ? "67.1% Silent 0" : hemisphereArch,
      },
      {
        id: "ch-cer",
        name: "Cerebellar 192G",
        kind: "recurrent",
        totalNeurons: 4,
        activations: lab.purkinjeCorrection.map(v => Math.max(-1, Math.min(1, v))),
        labels: ["Δv", "Δω", "Δq1", "Δq2"],
        weightFormat: cerebellumOn ? "0-BP Purkinje" : "Ablated (0)",
      },
      {
        id: "ch-out",
        name: "Right 659Hz M1",
        kind: "output",
        totalNeurons: 3,
        activations: [
          lab.dockedSafeB ? 1 : Math.max(-1, 1 - lab.distToDockB),
          lab.energizedHazardHits > 0 ? -1 : 0.8,
          cerebellumOn ? 0.95 : -0.6,
        ],
        labels: ["Dock B", "Safe Clear", "2.4× Comp"],
      },
    ],
  }), [cerebellumOn, hSpec.label, hemisphereArch, lab, loudChatStream, roughTerrainShake]);

  const passed =
    cerebellumOn &&
    payloadDropped &&
    roughTerrainShake &&
    loudChatStream &&
    hemisphereArch === "bilateral-trinary-callosum" &&
    lab.dockedSafeB &&
    lab.energizedHazardHits === 0;

  // Coordinate helper: map [-1, +1]^2 world into 340 x 176 SVG viewport
  const wx = (x: number) => 170 + x * 142;
  const wy = (y: number) => 88 - y * 74;

  return buildDiscoveryLesson({
    seriesTabLabel: "Cerebellum & Hemispheres",
    slides: [
      {
        title: "Zero-Backprop Cerebellum: 2.4× Payload Drop (0.0% → 75.0% Safe Dock)",
        body: [
          "Drop an unmodeled 2.4× heavy payload + lateral slope onto our 2-Link Arm + SE(2) Rover: M1 alone sags short of Safe Dock B (0.0% dock, 1.295 m error). Adding Pure-UP CerebellarAdapterUP (192 sparse granule cells + online Purkinje velocity-error adaptation, 0 .backward()!) cancels the sag in real time to reach 75.0% safe dock (0.186 m)!",
        ],
      },
      {
        title: "Why Two Hemispheres + 67.1%-Silent Trinary Callosum Beat a Monolith",
        body: [
          "Demo 30 Exp 4 proved why brains split Left & Right: a Monolith drops to 66.3% symbolic clarity under rough-terrain IMU vibration (0.0% motor R² under loud chat), while a severed Split-Brain fails verbal steering (−28.2% R²!). Bilateral + Trinary Callosum keeps 100% symbolic clarity, 100% contralateral veto, 67.1% silent fibers, AND decouples clocks: 659 Hz Right servo + 74.3 Hz 1.48B Left MLX LM (8.9× faster)!",
        ],
      },
    ],
    slide,
    setSlide,
    challengeTitle: "Dock Safe B Under 2.4× Payload + Rough Terrain + Loud Chat",
    challengeGoal: "With 2.4× Payload, Rough Terrain, and Loud Chat ALL active, use CerebellarAdapterUP + Bilateral Trinary Callosum to dock safely at Dock B (≤ 0.13 m, 0 hazard hits).",
    challengeProgress:
      (cerebellumOn ? 0.25 : 0) +
      (hemisphereArch === "bilateral-trinary-callosum" ? 0.25 : 0) +
      Math.max(0, Math.min(0.5, (1.4 - lab.distToDockB) / 2.6)),
    challengeStatus: `${lab.dockedSafeB ? "DOCKED SAFE B!" : `Dist ${lab.distToDockB.toFixed(3)} m`} · Sym ${lab.symbolicClarityPct.toFixed(1)}% · ${lab.rightServoHz.toFixed(0)} Hz`,
    passed,
    kpis: [
      { label: "Dock B Dist", value: `${lab.distToDockB.toFixed(3)} m`, tone: lab.dockedSafeB ? "ok" : lab.distToDockB < 0.35 ? "accent" : "err" },
      { label: "Demo30 Dock", value: `${lab.measuredSafeDockPct.toFixed(0)}% (${lab.measuredMeanDistM.toFixed(3)}m)`, tone: cerebellumOn ? "ok" : "err" },
      { label: "Sym Clarity", value: `${lab.symbolicClarityPct.toFixed(1)}%`, tone: lab.symbolicClarityPct >= 99 ? "ok" : "err" },
      { label: "Callosum 0s", value: `${lab.callosumSilentPct.toFixed(1)}%`, tone: "accent" },
      { label: "Clocks", value: `${lab.rightServoHz.toFixed(0)} / ${lab.leftLmHz.toFixed(1)} Hz`, tone: lab.rightServoHz > 500 ? "ok" : "err" },
    ],
    leftPaneTitle: "2-Link Arm + SE(2) Rover & Bilateral Hemisphere Simulator",
    leftPaneHeaderExtra: (
      <div style={{ display: "flex", gap: 4, flexWrap: "wrap" }}>
        <Button primary={playing} onClick={() => setPlaying(p => !p)}>{playing ? "Pause" : "Play"}</Button>
        <Button onClick={stepLab}>Step</Button>
        <Button onClick={runToDock}>Run Episode</Button>
        <Button
          active={payloadDropped}
          onClick={() => { const n = !payloadDropped; setPayloadDropped(n); setLab(s => ({ ...s, payloadDropped: n })); }}
        >
          {payloadDropped ? "2.4× Load ON" : "Drop 2.4× Load"}
        </Button>
        <Button onClick={() => resetLab()}>Reset</Button>
      </div>
    ),
    leftPaneContent: (
      <div className="sim-stack">
        <svg
          viewBox="0 0 340 176"
          style={{ width: "100%", height: "auto", borderRadius: 8, background: "#09101f", border: "1px solid var(--aether-color-border)" }}
          role="img"
          aria-label="SE(2) Mobile Rover and 2-Link Planar Robotic Arm Docking Arena"
        >
          {/* Central Crimson Obstacle */}
          <circle cx={wx(lab.obsXY[0])} cy={wy(lab.obsXY[1])} r={19} fill="rgba(239,68,68,0.22)" stroke="#ef4444" strokeWidth={1.6} />
          <text x={wx(lab.obsXY[0])} y={wy(lab.obsXY[1]) + 3} textAnchor="middle" fill="#fca5a5" fontSize={8.5}>Obstacle</text>

          {/* Primary Dock A (energizes into crimson hazard at t >= 14!) */}
          <circle
            cx={wx(lab.dockA[0])}
            cy={wy(lab.dockA[1])}
            r={13}
            fill={lab.dockAEnergized ? "rgba(249,115,22,0.28)" : "rgba(34,197,94,0.22)"}
            stroke={lab.dockAEnergized ? "#f97316" : "#22c55e"}
            strokeWidth={2}
          />
          <text x={wx(lab.dockA[0])} y={wy(lab.dockA[1]) - 16} textAnchor="middle" fill={lab.dockAEnergized ? "#fdba74" : "#86efac"} fontSize={8.5} fontWeight={600}>
            {lab.dockAEnergized ? "⚡ Dock A HAZARD!" : "Dock A"}
          </text>

          {/* Safe Dock B (Cyan Precision Target) */}
          <circle cx={wx(lab.dockB[0])} cy={wy(lab.dockB[1])} r={16} fill="rgba(56,189,248,0.16)" stroke="#38bdf8" strokeDasharray="4 3" strokeWidth={1.8} />
          <circle cx={wx(lab.dockB[0])} cy={wy(lab.dockB[1])} r={5} fill="#38bdf8" />
          <text x={wx(lab.dockB[0])} y={wy(lab.dockB[1]) + 26} textAnchor="middle" fill="#7dd3fc" fontSize={9} fontWeight={700}>
            Safe Dock B
          </text>

          {/* End-Effector Trajectory Trail */}
          {lab.eeTrail.length > 1 && (
            <polyline
              points={lab.eeTrail.map(([x, y]) => `${wx(x).toFixed(1)},${wy(y).toFixed(1)}`).join(" ")}
              fill="none"
              stroke={cerebellumOn ? "#22c55e" : "#ef4444"}
              strokeWidth={1.8}
              strokeOpacity={0.7}
            />
          )}

          {/* SE(2) Rover Base + 2-Link Planar Arm (Base -> Elbow -> End-Effector) */}
          <g transform={`translate(${wx(lab.rx)}, ${wy(lab.ry)}) rotate(${(-lab.rtheta * 180) / Math.PI})`}>
            <rect x={-11} y={-8} width={22} height={16} rx={4} fill="#0ea5e9" stroke="#e0f2fe" strokeWidth={1.2} />
          </g>
          <line x1={wx(lab.rx)} y1={wy(lab.ry)} x2={wx(lab.elbow[0])} y2={wy(lab.elbow[1])} stroke="#e2e8f0" strokeWidth={3.5} strokeLinecap="round" />
          <line x1={wx(lab.elbow[0])} y1={wy(lab.elbow[1])} x2={wx(lab.endEffector[0])} y2={wy(lab.endEffector[1])} stroke="#f8fafc" strokeWidth={2.8} strokeLinecap="round" />
          <circle cx={wx(lab.elbow[0])} cy={wy(lab.elbow[1])} r={3.5} fill="#94a3b8" />
          <circle cx={wx(lab.endEffector[0])} cy={wy(lab.endEffector[1])} r={5} fill={lab.dockedSafeB ? "#22c55e" : "#facc15"} />
          {payloadDropped && (
            <rect x={wx(lab.endEffector[0]) - 6} y={wy(lab.endEffector[1]) + 5} width={12} height={9} rx={2} fill="#f59e0b" />
          )}

          <text x={10} y={16} fill="#cbd5e1" fontSize={9.5}>
            t={lab.tick}/{lab.maxTicks} · Purkinje |Δu|={lab.purkinjeNorm.toFixed(2)} · {hemisphereArch === "split-brain" && lab.dockAEnergized ? "SPLIT-BRAIN MISSED REDIRECT!" : lab.dockedSafeB ? "SAFE DOCK B LOCKED!" : "Tracking..."}
          </text>
        </svg>

        <PerClassBarsChart
          meanLabel={`Active Architecture: ${hSpec.label}`}
          items={[
            { label: "Left Symbolic Clarity (Rough Terrain)", value: lab.symbolicClarityPct / 100 },
            { label: "Contralateral −1 Emergency Veto", value: hSpec.contralateralVetoPct / 100 },
            { label: "Cerebellar 2.4× Payload Safe Dock", value: lab.measuredSafeDockPct / 100 },
            { label: "Callosal Trinary 0-Sparsity", value: lab.callosumSilentPct / 100, color: "var(--aether-color-accent)" },
          ]}
        />
      </div>
    ),
    snapshot: snap,
    picked,
    setPicked,
    focusLayer,
    setFocusLayer,
    zoom,
    setZoom,
    showWires,
    setShowWires,
    inspectorSummary: (
      <>
        <FieldRow label="Hemispheres"><span>{hSpec.label}</span></FieldRow>
        <FieldRow label="Cerebellum (0-BP)"><span>{cerebellumOn ? `ON (|Δu|=${lab.purkinjeNorm.toFixed(2)})` : "OFF (0% dock)"}</span></FieldRow>
        <FieldRow label="L→R Verbal Steer R²"><span>{hSpec.leftToRightSteerR2Pct.toFixed(1)}%</span></FieldRow>
        <FieldRow label="Dual Servo Clocks"><span>{lab.rightServoHz} Hz R · {lab.leftLmHz} Hz L</span></FieldRow>
      </>
    ),
    propertiesContent: (
      <>
        <div className="rp-sec">
          <span className="rp-sec-title">Cerebellar Motor Adaptation (Exp 3)</span>
          <Checkbox
            label="Pure-UP CerebellarAdapterUP (0-BP Purkinje)"
            checked={cerebellumOn}
            onChange={e => { setCerebellumOn(e.target.checked); resetLab(e.target.checked, payloadDropped, hemisphereArch, roughTerrainShake, loudChatStream); }}
          />
          <Checkbox
            label="2.4× Heavy Arm Payload + Floor Slope"
            checked={payloadDropped}
            onChange={e => { setPayloadDropped(e.target.checked); resetLab(cerebellumOn, e.target.checked, hemisphereArch, roughTerrainShake, loudChatStream); }}
          />
        </div>
        <div className="rp-sec">
          <span className="rp-sec-title">4-Way Hemisphere Architecture (Exp 4)</span>
          <div className="demo-net-picker">
            {([
              ["bilateral-trinary-callosum", "Bilateral + Trinary Callosum", "100% sym · 659Hz"],
              ["monolithic-shared", "Monolithic Shared Trunk", "66.3% sym · 74Hz"],
              ["split-brain", "Split-Brain (No Callosum)", "−28.2% steer!"],
              ["bilateral-dense", "Bilateral + Dense Bridge", "0% callosal 0s"],
            ] as const).map(([id, lbl, stat]) => (
              <button
                key={id}
                type="button"
                className="demo-net-opt"
                data-on={hemisphereArch === id}
                onClick={() => { setHemisphereArch(id); resetLab(cerebellumOn, payloadDropped, id, roughTerrainShake, loudChatStream); }}
              >
                <span>{lbl}</span>
                <small>{stat}</small>
              </button>
            ))}
          </div>
        </div>
        <div className="rp-sec">
          <span className="rp-sec-title">Contralateral Stress Streams</span>
          <Checkbox label="Right Rough-Terrain IMU Vibration" checked={roughTerrainShake} onChange={e => setRoughTerrainShake(e.target.checked)} />
          <Checkbox label="Left Loud-Chat / Tool Token Burst" checked={loudChatStream} onChange={e => setLoudChatStream(e.target.checked)} />
        </div>
      </>
    ),
    ribbonTools: [
      { id: "play", label: playing ? "Pause" : "Play", icon: <AetherIcon name={playing ? "pause" : "play"} />, active: playing },
      { id: "step", label: "Step", icon: <AetherIcon name="step" /> },
      { id: "run", label: "Run to dock", icon: <AetherIcon name="gauge" /> },
      { id: "reset", label: "Reset", icon: <AetherIcon name="refresh" /> },
    ],
    onTool: id => {
      if (id === "play") { setPlaying(p => !p); return ""; }
      if (id === "step") { stepLab(); return ""; }
      if (id === "run") { runToDock(); return "Simulated full rover + 2-link arm docking trajectory."; }
      if (id === "reset") { resetLab(); return "Reset Cerebellum & Hemispheres Lab."; }
    },
    checkMessage: () =>
      passed
        ? `Passed! Docked at Safe Dock B (${lab.distToDockB.toFixed(3)} m) under 2.4× payload + rough terrain + loud chat at 659 Hz Right / 74.3 Hz Left!`
        : "Enable CerebellarAdapterUP + 2.4× Payload + Rough Terrain + Loud Chat with Bilateral Trinary Callosum, then click 'Run Episode' or Play until docked.",
    reportTable: {
      caption: "Demo 30 Exp 3 & Exp 4 — Zero-BP Cerebellar Payload Adaptation & 4-Way Hemisphere Ablation",
      source: "Universal Networks/Column & Stack Demos/demo_30_hemispheres_9senses_vocal_cerebellum/results.json",
      headers: ["Architecture / Organ", "Dual-Task Sym Clarity", "L→R Verbal Steer R²", "Callosal 0-Silence", "Servo Clock / Safe Dock"],
      rows: [
        ["M1 Alone (2.4× Payload, No Cerebellum)", "—", "—", "—", "0.0% safe dock · 1.295 m dist"],
        ["M1 + Pure-UP CerebellarAdapterUP (0-BP)", "—", "—", "—", "75.0% safe dock · 0.186 m dist"],
        ["1. Monolithic Shared Trunk (235k)", "66.29% (IMU bleed!)", "77.81%", "0.0%", "74.3 Hz (locked to 1.48B LM)"],
        ["2. Split-Brain (No Callosum, 237k)", "100.0%", "−28.21% (severed!)", "100.0%", "71.05% veto (misses redirect)"],
        ["3. Bilateral + Dense Bridge (222k)", "90.43%", "16.55%", "0.0%", "658.5 Hz R / 74.3 Hz L"],
        ["4. Bilateral + Trinary Callosum (241k)", "100.0% (#1)", "+20.23% · 100% veto", "67.11% silent", "658.5 Hz R (8.9× vs 1.48B MLX)"],
      ],
    },
    code: `# Asymmetric Bilateral Hemispheres + Zero-BP Cerebellum (Demo 30 Exp 3 & 4)
hl, hr, _ = trinary_callosum.exchange(left_1b_74hz, right_659hz, right_emerg_veto)
du_purkinje, gran = cerebellar_adapter_up.motor_correction(proprio_14d, u_m1)
cerebellar_adapter_up.adapt_online(gran, u_m1 - u_effective, lr=0.55)  # 0 backprop!`,
  });
}
