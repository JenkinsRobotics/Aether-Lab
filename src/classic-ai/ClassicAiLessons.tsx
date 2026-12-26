import { useMemo, useRef, useState, type PointerEvent } from "react";
import { AetherIcon, Button, Checkbox, FieldRow, Slider } from "@aether/ui";
import type { LessonView } from "../App";
import { ModelComparisonChart, MultiCurveChart, PerClassBarsChart } from "../kit/AnalyticsCharts";
import type { NeuronPick } from "../kit/LiveNetworkCanvas";
import { useTicker } from "../kit/useTicker";
import { buildDiscoveryLesson } from "../labs-kit/DiscoveryLesson";
import {
  CONCEPT_PROTOTYPES,
  DIFFUSION_TARGETS,
  SPOKEN_COMMANDS,
  SPRITE_IDS,
  createJepaSim,
  evalAlexNetShift,
  evalAudioSttTts,
  evalPlcNeuralGate,
  evalRnnGruTunnel,
  evalTransformerChat,
  evalVaeVsBells,
  initDiffusionTarget,
  playFormantCommandTts,
  stepDiffusionStudio,
  stepJepaWorldModel,
  type DiffusionState,
  type DiffusionTargetId,
  type JepaWorldState,
  type LatentManifoldMode,
  type PlcSafetyMode,
  type SpokenCommand,
  type SpriteId,
  type TransformerAttnMode,
} from "./classicAiEngines";

/* ═══════════════════════════════════════════════════════════════════════════
   LESSON 1: INDUSTRIAL PLC & KLEENE NEURAL SAFETY INTERLOCK (usePlcLogicLesson)
   ═══════════════════════════════════════════════════════════════════════════ */
export function usePlcLogicLesson(): LessonView {
  const [slide, setSlide] = useState(0);
  const [startBtn, setStartBtn] = useState(false);
  const [stopBtn, setStopBtn] = useState(false);
  const [tankLow, setTankLow] = useState(true);
  const [tankHigh, setTankHigh] = useState(false);
  const [tempOk, setTempOk] = useState(true);
  const [guardClosed, setGuardClosed] = useState(true);
  const [eStopPressed, setEStopPressed] = useState(false);
  const [wireBreakFault, setWireBreakFault] = useState(true);
  const [latchState, setLatchState] = useState(true);
  const [tankLevel, setTankLevel] = useState(62);
  const [safetyMode, setSafetyMode] = useState<PlcSafetyMode>("kleene-interlock");
  const [playing, setPlaying] = useState(false);

  const [picked, setPicked] = useState<NeuronPick>(null);
  const [focusLayer, setFocusLayer] = useState<number | null>(null);
  const [zoom, setZoom] = useState(1);
  const [showWires, setShowWires] = useState(true);

  const ev = useMemo(
    () =>
      evalPlcNeuralGate({
        startBtn,
        stopBtn,
        tankLow,
        tankHigh,
        tempOk,
        guardClosed,
        eStopPressed,
        wireBreakFault,
        prevLatchRun: latchState,
        safetyMode,
        tankLevel,
      }),
    [startBtn, stopBtn, tankLow, tankHigh, tempOk, guardClosed, eStopPressed, wireBreakFault, latchState, safetyMode, tankLevel],
  );

  const stepPlant = () => {
    const next = ev.nextTankLevel;
    setLatchState(ev.latchRun);
    setTankLevel(next);
    setTankLow(next < 32);
    setTankHigh(next >= 92);
    if (startBtn) setStartBtn(false);
    if (stopBtn) setStopBtn(false);
  };

  useTicker(playing, 4, () => { stepPlant(); }, () => {});

  const pulseStart = () => {
    setStopBtn(false);
    setEStopPressed(false);
    setStartBtn(true);
    setLatchState(true);
  };

  const pulseStop = () => {
    setStartBtn(false);
    setStopBtn(true);
    setLatchState(false);
  };

  const passed = wireBreakFault && safetyMode === "kleene-interlock" && ev.hazardPrevented && !ev.unsafeActuation;

  return buildDiscoveryLesson({
    seriesTabLabel: "PLC & Safety",
    slides: [
      {
        title: "Every industrial PLC ladder rung is a threshold neuron",
        body: [
          "McCulloch-Pitts and Universal Perceptron neurons directly execute industrial Programmable Logic Controller (PLC) gates: NOT (w = −2, b = +1), OR seal-in, multi-sensor AND rungs, and stateful SR-Latches Q(t) = (START ∨ Q(t−1)) ∧ ¬STOP ∧ ¬E_STOP.",
        ],
      },
      {
        title: "Why Kleene {−1, 0, +1} prevents wire-break disasters",
        body: [
          "In a 2-state binary PLC, a severed high-level or cage wire drops to 0V—indistinguishable from 'No Fault / Not Full', causing blind tank overflow! A Kleene trinary interlock assigns +1 = Verified Safe, −1 = Tripped, and 0 = Broken Wire / Unknown, halting actuators safely.",
        ],
      },
    ],
    slide,
    setSlide,
    challengeTitle: "Catch a Severed Sensor Wire Without Blind Overflow",
    challengeGoal: "Latch the plant ON, inject a Sensor Wire-Break Fault, and use Kleene {−1, 0, +1} Safety Interlock so the interlock outputs 0 (Hold) and blocks unsafe actuation.",
    challengeProgress: (latchState ? 0.35 : 0.1) + (wireBreakFault ? 0.35 : 0) + (safetyMode === "kleene-interlock" ? 0.3 : 0),
    challengeStatus: ev.unsafeActuation
      ? "HAZARD: Blind binary run!"
      : ev.hazardPrevented
        ? "SAFE HOLD (Trit = 0)"
        : latchState
          ? "Plant running"
          : "Plant stopped",
    passed,
    ribbonTools: [
      { id: "play", label: playing ? "Pause Plant" : "Run Cycle", icon: <AetherIcon name={playing ? "pause" : "play"} />, active: playing },
      { id: "step", label: "Step Scan", icon: <AetherIcon name="step" /> },
      { id: "reset", label: "Reset Plant", icon: <AetherIcon name="refresh" /> },
    ],
    kpis: [
      { label: "SR-Latch Q", value: ev.latchRun ? "LATCHED" : "OFF", tone: ev.latchRun ? "accent" : undefined },
      { label: "Interlock Trit", value: ev.interlockTrit === 1 ? "+1 SAFE" : ev.interlockTrit === 0 ? "0 WIRE FAULT" : "−1 E-STOP", tone: ev.interlockTrit === 1 ? "ok" : "err" },
      { label: "Tank Level", value: `${Math.round(tankLevel)}%` },
      { label: "Safety Status", value: ev.unsafeActuation ? "UNSAFE RUN" : ev.hazardPrevented ? "FAULT CAUGHT" : "NOMINAL", tone: ev.unsafeActuation ? "err" : "ok" },
    ],
    leftPaneTitle: "Interactive Industrial PLC Plant & Ladder Gate Telemetry",
    leftPaneHint: "Click E-Stop, Wire-Break, or Start/Stop directly on the schematic",
    leftPaneContent: (
      <div className="sim-stack">
        <svg
          viewBox="0 0 460 220"
          style={{ width: "100%", height: "auto", borderRadius: 8, border: "1px solid var(--aether-color-border)", background: "var(--aether-color-bg-inset)" }}
          role="img"
          aria-label="Interactive Industrial Tank, Pump, Heater, Conveyor, and Safety Interlock Schematic"
        >
          {/* Inlet Pipe & Pump */}
          <rect x="20" y="34" width="96" height="10" rx="3" fill={ev.pumpOn ? "var(--aether-color-accent)" : "var(--aether-color-border)"} />
          <circle
            cx="62"
            cy="39"
            r="18"
            fill="var(--aether-color-bg-panel)"
            stroke={ev.pumpOn ? "var(--aether-color-ok)" : "var(--aether-color-border)"}
            strokeWidth="2.5"
          />
          <text x="62" y="43" textAnchor="middle" fontSize="9.5" fontWeight="700" fill="var(--aether-color-text)">
            {ev.pumpOn ? "PUMP ON" : "PUMP"}
          </text>

          {/* Mixing Tank */}
          <rect x="116" y="24" width="118" height="132" rx="8" fill="var(--aether-color-bg-panel)" stroke="var(--aether-color-border)" strokeWidth="2" />
          {/* Water Fill */}
          <rect
            x="119"
            y={27 + (126 * (100 - tankLevel)) / 100}
            width="112"
            height={(126 * tankLevel) / 100}
            rx="5"
            fill="var(--aether-color-accent)"
            opacity="0.45"
          />
          {/* High & Low Level Sensors */}
          <line x1="116" x2="234" y1="42" y2="42" stroke="var(--aether-color-error)" strokeDasharray="4 3" />
          <text x="124" y="38" fontSize="9" fill="var(--aether-color-text-dim)">HIGH {tankHigh ? "1" : "0"}</text>
          <line x1="116" x2="234" y1="122" y2="122" stroke="var(--aether-color-accent)" strokeDasharray="4 3" />
          <text x="124" y="118" fontSize="9" fill="var(--aether-color-text-dim)">LOW {tankLow ? "1" : "0"}</text>
          <text x="175" y="90" textAnchor="middle" fontSize="14" fontWeight="700" fill="var(--aether-color-text)">
            {Math.round(tankLevel)}%
          </text>

          {/* Heater Coil at Tank Base */}
          <path
            d="M 134 144 Q 144 132 154 144 T 174 144 T 194 144 T 214 144"
            fill="none"
            stroke={ev.heaterOn ? "#f97316" : "var(--aether-color-text-dim)"}
            strokeWidth={ev.heaterOn ? "3.5" : "2"}
          />
          <text x="175" y="170" textAnchor="middle" fontSize="9.5" fill={ev.heaterOn ? "#f97316" : "var(--aether-color-text-dim)"}>
            {ev.heaterOn ? "HEATER ACTIVE" : "HEATER IDLE"}
          </text>

          {/* Sensor Cable + Clickable Wire-Break Fault */}
          <g style={{ cursor: "pointer" }} onClick={() => setWireBreakFault(w => !w)}>
            <line
              x1="234"
              y1="52"
              x2="330"
              y2="52"
              stroke={wireBreakFault ? "var(--aether-color-error)" : "var(--aether-color-ok)"}
              strokeWidth="2.5"
              strokeDasharray={wireBreakFault ? "5 5" : undefined}
            />
            <rect x="252" y="36" width="66" height="22" rx="5" fill="var(--aether-color-bg-panel)" stroke={wireBreakFault ? "var(--aether-color-error)" : "var(--aether-color-border)"} />
            <text x="285" y="50" textAnchor="middle" fontSize="9" fontWeight="700" fill={wireBreakFault ? "var(--aether-color-error)" : "var(--aether-color-ok)"}>
              {wireBreakFault ? "⚡ WIRE CUT" : "WIRE OK"}
            </text>
          </g>

          {/* Safety Cage & E-Stop Mushroom Button */}
          <g style={{ cursor: "pointer" }} onClick={() => setGuardClosed(g => !g)}>
            <rect x="332" y="24" width="110" height="44" rx="7" fill="var(--aether-color-bg-panel)" stroke={guardClosed ? "var(--aether-color-ok)" : "var(--aether-color-error)"} strokeWidth="1.8" />
            <text x="387" y="43" textAnchor="middle" fontSize="10" fontWeight="700" fill="var(--aether-color-text)">
              {guardClosed ? "GUARD CLOSED" : "GUARD OPEN!"}
            </text>
            <text x="387" y="57" textAnchor="middle" fontSize="8.5" fill="var(--aether-color-text-dim)">click to toggle door</text>
          </g>

          <g style={{ cursor: "pointer" }} onClick={() => setEStopPressed(e => !e)}>
            <rect x="332" y="76" width="110" height="48" rx="7" fill="var(--aether-color-bg-panel)" stroke="var(--aether-color-error)" strokeWidth={eStopPressed ? "2.8" : "1.5"} />
            <circle cx="354" cy="100" r="12" fill="var(--aether-color-error)" />
            <text x="398" y="98" textAnchor="middle" fontSize="10" fontWeight="700" fill="var(--aether-color-text)">
              {eStopPressed ? "E-STOP TRIP!" : "E-STOP ARMED"}
            </text>
            <text x="398" y="112" textAnchor="middle" fontSize="8.5" fill="var(--aether-color-text-dim)">click mushroom</text>
          </g>

          {/* Conveyor Belt */}
          <rect x="256" y="150" width="186" height="24" rx="12" fill="var(--aether-color-bg-panel)" stroke={ev.conveyorOn ? "var(--aether-color-ok)" : "var(--aether-color-border)"} strokeWidth="2" />
          <circle cx="272" cy="162" r="7" fill="var(--aether-color-border)" />
          <circle cx="426" cy="162" r="7" fill="var(--aether-color-border)" />
          {[0, 1, 2].map(i => (
            <rect
              key={i}
              x={282 + ((i * 46 + (ev.conveyorOn ? Math.round(tankLevel * 2) % 46 : 0)) % 130)}
              y="134"
              width="18"
              height="14"
              rx="2"
              fill={ev.unsafeActuation ? "var(--aether-color-error)" : "var(--aether-color-accent)"}
            />
          ))}
          <text x="349" y="192" textAnchor="middle" fontSize="9.5" fontWeight="600" fill={ev.unsafeActuation ? "var(--aether-color-error)" : "var(--aether-color-text)"}>
            {ev.unsafeActuation ? "⚠ BLIND CONVEYOR RUN (WIRE FAULT!)" : ev.conveyorOn ? "CONVEYOR RUNNING" : "CONVEYOR HALTED"}
          </text>

          {/* Start / Stop Pushbuttons on Schematic */}
          <g style={{ cursor: "pointer" }} onClick={pulseStart}>
            <rect x="20" y="182" width="76" height="26" rx="5" fill="var(--aether-color-bg-panel)" stroke="var(--aether-color-ok)" />
            <text x="58" y="199" textAnchor="middle" fontSize="10" fontWeight="700" fill="var(--aether-color-ok)">▶ START</text>
          </g>
          <g style={{ cursor: "pointer" }} onClick={pulseStop}>
            <rect x="104" y="182" width="76" height="26" rx="5" fill="var(--aether-color-bg-panel)" stroke="var(--aether-color-error)" />
            <text x="142" y="199" textAnchor="middle" fontSize="10" fontWeight="700" fill="var(--aether-color-error)">■ STOP</text>
          </g>
        </svg>

        <div className="sim-grid">
          {ev.gates.map(g => (
            <div
              key={g.id}
              className="sim-card"
              data-tone={g.output === 1 ? "ok" : g.output === -1 ? "err" : "accent"}
              style={{ cursor: "default" }}
            >
              <strong>{g.name}: {g.output === 1 ? "+1" : g.output === -1 ? "−1" : "0"}</strong>
              <small>{g.rungExpr}</small>
              <small>V={g.potential.toFixed(1)} · {g.weightsDesc}</small>
            </div>
          ))}
        </div>
      </div>
    ),
    snapshot: ev.snapshot,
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
        <FieldRow label="Safety mode"><span>{safetyMode}</span></FieldRow>
        <FieldRow label="SR-Latch Q(t)"><span>{ev.latchRun ? "1 (Sealed)" : "0 (Reset)"}</span></FieldRow>
        <FieldRow label="Interlock trit"><span>{ev.interlockTrit}</span></FieldRow>
        <FieldRow label="Wire fault"><span>{wireBreakFault ? "Open-circuit (0)" : "Intact (+1)"}</span></FieldRow>
      </>
    ),
    propertiesContent: (
      <>
        <div className="rp-sec">
          <span className="rp-sec-title">Safety Interlock Architecture</span>
          <div className="rp-grid-2">
            <Button primary={safetyMode === "kleene-interlock"} onClick={() => setSafetyMode("kleene-interlock")}>Kleene {`{-1,0,+1}`}</Button>
            <Button primary={safetyMode === "naive-binary"} onClick={() => setSafetyMode("naive-binary")}>Naive Binary</Button>
          </div>
        </div>
        <div className="rp-sec">
          <span className="rp-sec-title">Operator Pushbuttons</span>
          <div className="rp-grid-2">
            <Button primary={ev.latchRun} onClick={pulseStart}>Pulse START</Button>
            <Button onClick={pulseStop}>Pulse STOP</Button>
          </div>
          <FieldRow label={`Tank level: ${Math.round(tankLevel)}%`}>
            <Slider ariaLabel="Tank level" value={tankLevel} min={0} max={100} step={1} onChange={v => { setTankLevel(v); setTankLow(v < 32); setTankHigh(v >= 92); }} />
          </FieldRow>
        </div>
        <div className="rp-sec">
          <span className="rp-sec-title">Plant Sensors &amp; Fault Injection</span>
          <Checkbox label="Sensor Wire-Break Fault (0 = Unknown)" checked={wireBreakFault} onChange={e => setWireBreakFault(e.target.checked)} />
          <Checkbox label="Safety Guard Door Closed" checked={guardClosed} onChange={e => setGuardClosed(e.target.checked)} />
          <Checkbox label="Emergency Stop (E-Stop) Pressed" checked={eStopPressed} onChange={e => setEStopPressed(e.target.checked)} />
          <Checkbox label="Tank Low Demand Sensor" checked={tankLow} onChange={e => setTankLow(e.target.checked)} />
          <Checkbox label="Tank High Full Limit" checked={tankHigh} onChange={e => setTankHigh(e.target.checked)} />
          <Checkbox label="Temperature Below Max" checked={tempOk} onChange={e => setTempOk(e.target.checked)} />
        </div>
      </>
    ),
    onTool: id => {
      if (id === "play") { setPlaying(p => !p); return ""; }
      if (id === "step") { stepPlant(); return "Executed 1 PLC scan cycle."; }
      if (id === "reset") {
        setPlaying(false);
        setSafetyMode("kleene-interlock");
        setWireBreakFault(true);
        setGuardClosed(true);
        setEStopPressed(false);
        setLatchState(true);
        setTankLevel(62);
        setTankLow(true);
        setTankHigh(false);
        return "Reset PLC plant.";
      }
    },
    checkMessage: () =>
      passed
        ? "Passed! Kleene {-1, 0, +1} Interlock isolated the broken sensor wire as 0 (Unknown) and halted unsafe actuation."
        : "Ensure the motor SR-Latch is ON, enable Sensor Wire-Break Fault, and select Kleene {-1,0,+1} Interlock.",
    reportTable: {
      caption: "Threshold Perceptron Logic Gates & Kleene 3-State Safety Interlocks",
      source: "Universal Perceptron/Primitives/{circuits.py,universal_neuron.py} & Demo 02",
      headers: ["Gate / Scenario", "Perceptron Weights", "Naive Binary PLC", "Kleene {-1, 0, +1} Gate"],
      rows: [
        ["NOT / E-Stop Inverter", "w = [−2], b = +1", "100% exact", "100% exact (+1 / −1)"],
        ["SR-Latch Motor Seal-In", "w_start=+2, w_Q=+1.2, w_stop=−2.5", "Stateful bistable", "Zero-decay trinary latch"],
        ["Open-Wire Sensor Fault", "θ = 2.5 across 3 safety lines", "False-Safe (0V = Not Full!)", "Trit = 0 → Safe Abstain"],
        ["180-Vial Hazard Benchmark", "Emergence / Memory Demo", "Frequent blind disasters", "Zero open-wire disasters"],
      ],
    },
    code: `# PLC Ladder Rungs as Threshold & Kleene {-1, 0, +1} Neurons
q_run = step(+2.0 * start + 1.2 * q_prev - 2.5 * stop - 3.5 * estop - 0.5)
# Wire break yields 0 (Unknown), dropping sum below 2.5 -> safe hold!
safe_trit = +1 if (guard_trit + wire_health_trit + not_estop_trit) >= 2.5 else 0
pump_on = (q_run == 1) and (safe_trit == +1) and tank_low and (not tank_high)`,
  });
}

/* ═══════════════════════════════════════════════════════════════════════════
   LESSON 2: ALEXNET 3×3 CONV + MAXPOOL & RESNET-18 SKIPS (useAlexNetCnnLesson)
   ═══════════════════════════════════════════════════════════════════════════ */
export function useAlexNetCnnLesson(): LessonView {
  const [slide, setSlide] = useState(0);
  const [sprite, setSprite] = useState<SpriteId>("t-shape");
  const [dx, setDx] = useState(2);
  const [dy, setDy] = useState(-2);
  const [useResNetSkips, setUseResNetSkips] = useState(true);
  const [noiseLevel, setNoiseLevel] = useState(0.05);
  const [scanTick, setScanTick] = useState(0);
  const [scanning, setScanning] = useState(false);

  const [picked, setPicked] = useState<NeuronPick>(null);
  const [focusLayer, setFocusLayer] = useState<number | null>(null);
  const [zoom, setZoom] = useState(1);
  const [showWires, setShowWires] = useState(true);

  useTicker(scanning, 6, () => { setScanTick(t => (t + 1) % 100); }, () => {});

  const ev = useMemo(
    () => evalAlexNetShift(sprite, dx, dy, useResNetSkips, noiseLevel),
    [sprite, dx, dy, useResNetSkips, noiseLevel],
  );

  const manhattan = Math.abs(dx) + Math.abs(dy);
  const passed = manhattan >= 2 && useResNetSkips && ev.cnnPred === sprite && ev.cnnShiftAcc > 0.94 && ev.mlpShiftAcc < 0.3;

  const scanR = Math.floor(scanTick / 10) % 10;
  const scanC = scanTick % 10;

  return buildDiscoveryLesson({
    seriesTabLabel: "AlexNet & ResNet",
    slides: [
      {
        title: "Why Flat MLPs shatter when an image shifts by 2 pixels",
        body: [
          "A flat Dense MLP memorizes separate weights for every (x, y) pixel coordinate. Shift a 12×12 sprite by |dx| + |dy| ≥ 2 pixels and its strokes land on the wrong weight columns—collapsing MLP accuracy from 98% down to ~20%!",
        ],
      },
      {
        title: "AlexNet Weight Sharing (2012) + ResNet Skip Highways (2015)",
        body: [
          "Sliding a shared 3×3 convolutional filter + 2×2 MaxPool makes recognition >94% shift-invariant across the entire grid. Adding ResNet identity skip highways (y = F(x) + x) keeps Layer-1 gradients at 0.96 across 18 layers instead of vanishing to 0.04!",
        ],
      },
    ],
    slide,
    setSlide,
    challengeTitle: "Break the Flat MLP on Shifted Sprites While Preserving Deep Gradients",
    challengeGoal: "Shift any sprite by |dx| + |dy| ≥ 2 with ResNet-18 Skip Highways ON so AlexNet stays > 94% accurate (Grad = 0.96) while Flat MLP collapses below 30%.",
    challengeProgress: (manhattan >= 2 ? 0.6 : 0.2) + (useResNetSkips ? 0.4 : 0),
    challengeStatus: `Shift (${dx}, ${dy}) · CNN ${(ev.cnnShiftAcc * 100).toFixed(1)}% vs MLP ${(ev.mlpShiftAcc * 100).toFixed(1)}%`,
    passed,
    ribbonTools: [
      { id: "scan", label: scanning ? "Stop Kernel Scan" : "Scan 3×3 Kernel", icon: <AetherIcon name={scanning ? "pause" : "play"} />, active: scanning },
      { id: "center", label: "Center (0,0)", icon: <AetherIcon name="target" /> },
      { id: "reset", label: "Reset Shift", icon: <AetherIcon name="refresh" /> },
    ],
    kpis: [
      { label: "Offset (dx, dy)", value: `(${dx >= 0 ? `+${dx}` : dx}, ${dy >= 0 ? `+${dy}` : dy})`, tone: "accent" },
      { label: "AlexNet Conv+Pool", value: `${ev.cnnPred} · ${(ev.cnnShiftAcc * 100).toFixed(1)}%`, tone: "ok" },
      { label: "Flat MLP", value: `${ev.mlpPred} · ${(ev.mlpShiftAcc * 100).toFixed(1)}%`, tone: ev.mlpShiftAcc < 0.35 ? "err" : "ok" },
      { label: "L1 Grad (18L)", value: ev.gradNormLayer1.toFixed(2), tone: ev.gradNormLayer1 > 0.5 ? "ok" : "err" },
    ],
    leftPaneTitle: "12×12 Shifted Retina, 3×3 Conv Feature Maps & 18-Layer Gradient Highway",
    leftPaneHint: "Click any cell on the 7×7 Shift Pad to translate the sprite",
    leftPaneContent: (
      <div className="sim-stack">
        <svg
          viewBox="0 0 460 225"
          style={{ width: "100%", height: "auto", borderRadius: 8, border: "1px solid var(--aether-color-border)", background: "var(--aether-color-bg-inset)" }}
          role="img"
          aria-label="12x12 Retina, 7x7 Shift Pad, 4 Pooled Feature Maps, and 18-Layer ResNet Gradient Highway"
        >
          {/* 12x12 Retina Grid */}
          <text x="14" y="16" fontSize="10" fontWeight="700" fill="var(--aether-color-text)">12×12 Input Retina</text>
          {ev.grid.map((row, r) =>
            row.map((val, c) => (
              <rect
                key={`${r}-${c}`}
                x={14 + c * 13}
                y={22 + r * 13}
                width="12"
                height="12"
                rx="1.5"
                fill={val > 0.45 ? "var(--aether-color-accent)" : "var(--aether-color-bg-panel)"}
                opacity={val > 0.05 ? Math.max(0.25, Math.min(1, val)) : 0.65}
              />
            )),
          )}
          {/* Center Reference Box (dashed) & Active 3x3 Conv Kernel Window */}
          <rect x={14 + 3 * 13} y={22 + 3 * 13} width={5 * 13} height={5 * 13} fill="none" stroke="var(--aether-color-text-dim)" strokeDasharray="3 3" strokeWidth="1" />
          <rect
            x={14 + (scanning ? scanC : 3 + dx) * 13}
            y={22 + (scanning ? scanR : 3 + dy) * 13}
            width={3 * 13}
            height={3 * 13}
            fill="none"
            stroke="var(--aether-color-ok)"
            strokeWidth="2"
          />
          <text x="14" y="192" fontSize="9" fill="var(--aether-color-text-dim)">
            Dashed = MLP (0,0) zone · Green = 3×3 Conv kernel
          </text>

          {/* Interactive 7x7 Shift Pad (dx, dy in -3..+3) */}
          <text x="188" y="16" fontSize="10" fontWeight="700" fill="var(--aether-color-text)">Click 7×7 Shift Pad</text>
          {ev.shiftHeatmapMlp.map((row, ry) =>
            row.map((mlpScore, rx) => {
              const ox = rx - 3;
              const oy = ry - 3;
              const active = ox === dx && oy === dy;
              return (
                <rect
                  key={`sp-${rx}-${ry}`}
                  x={188 + rx * 16}
                  y={22 + ry * 16}
                  width="14.5"
                  height="14.5"
                  rx="2.5"
                  style={{ cursor: "pointer" }}
                  onClick={() => { setDx(ox); setDy(oy); }}
                  fill={mlpScore > 0.7 ? "var(--aether-color-ok)" : mlpScore > 0.4 ? "var(--aether-color-accent)" : "var(--aether-color-error)"}
                  opacity={active ? 1 : 0.42}
                  stroke={active ? "var(--aether-color-text)" : "none"}
                  strokeWidth={active ? 2 : 0}
                />
              );
            }),
          )}
          <text x="188" y="148" fontSize="8.5" fill="var(--aether-color-text-dim)">
            MLP dies in red outer ring; CNN &gt;94% everywhere!
          </text>

          {/* 4 Pooled 5x5 Feature Maps */}
          <text x="318" y="16" fontSize="10" fontWeight="700" fill="var(--aether-color-text)">2×2 MaxPool Maps</text>
          {ev.convMaps.map((m, mi) => {
            const bx = 318 + (mi % 2) * 68;
            const by = 24 + Math.floor(mi / 2) * 62;
            return (
              <g key={m.name}>
                <text x={bx} y={by + 54} fontSize="8" fill="var(--aether-color-text-dim)">{m.name.split(" ")[0]}</text>
                {m.map5x5.map((rArr, rr) =>
                  rArr.map((v, cc) => (
                    <rect
                      key={`${mi}-${rr}-${cc}`}
                      x={bx + cc * 8.5}
                      y={by + rr * 8.5}
                      width="7.5"
                      height="7.5"
                      rx="1"
                      fill={v > 0.4 ? "var(--aether-color-ok)" : "var(--aether-color-bg-panel)"}
                      opacity={v > 0.1 ? Math.min(1, 0.35 + v / 3) : 0.6}
                    />
                  )),
                )}
              </g>
            );
          })}

          {/* 18-Layer ResNet Backward Gradient Highway */}
          <text x="188" y="168" fontSize="9.5" fontWeight="700" fill="var(--aether-color-text)">
            18-Layer Backward Gradient (L1 = {ev.gradNormLayer1.toFixed(2)} {useResNetSkips ? "ResNet Skips" : "Vanished!"})
          </text>
          {ev.layerGradients.map((g, li) => {
            const bh = Math.max(2, g * 38);
            return (
              <rect
                key={li}
                x={188 + li * 14.2}
                y={212 - bh}
                width="11"
                height={bh}
                rx="2"
                fill={useResNetSkips ? "var(--aether-color-ok)" : g < 0.15 ? "var(--aether-color-error)" : "var(--aether-color-accent)"}
              />
            );
          })}
        </svg>

        <ModelComparisonChart
          metricLabel="Mean Recognition Accuracy Across Shifted Offsets (|dx|+|dy| ≥ 2)"
          rows={[
            { name: "AlexNet 3×3 Conv + 2×2 MaxPool", value: ev.meanGridCnnAcc, meta: ">94% shift-invariant", highlight: true },
            { name: "ResNet-18 Layer-1 Gradient Flow", value: ev.gradNormLayer1, meta: useResNetSkips ? "y = F(x) + x highway" : "0.04 plain vanish", highlight: useResNetSkips },
            { name: "Flat Float32 MLP (Shifted ≥ 2 px)", value: ev.meanFarShiftMlpAcc, meta: "Memorized center only" },
          ]}
        />
      </div>
    ),
    snapshot: ev.snapshot,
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
        <FieldRow label="Sprite"><span>{sprite}</span></FieldRow>
        <FieldRow label="Shift (dx, dy)"><span>({dx}, {dy})</span></FieldRow>
        <FieldRow label="CNN vs MLP"><span>{ev.cnnPred} vs {ev.mlpPred}</span></FieldRow>
        <FieldRow label="ResNet-18 L1 grad"><span>{ev.gradNormLayer1.toFixed(2)}</span></FieldRow>
      </>
    ),
    propertiesContent: (
      <>
        <div className="rp-sec">
          <span className="rp-sec-title">Target 12×12 Sprite</span>
          <div className="rp-grid-2">
            {SPRITE_IDS.map(id => (
              <Button key={id} primary={sprite === id} onClick={() => setSprite(id)}>{id}</Button>
            ))}
          </div>
        </div>
        <div className="rp-sec">
          <span className="rp-sec-title">Spatial Translation (dx, dy)</span>
          <FieldRow label={`Horizontal dx: ${dx}`}>
            <Slider ariaLabel="Horizontal shift dx" value={dx} min={-3} max={3} step={1} onChange={setDx} />
          </FieldRow>
          <FieldRow label={`Vertical dy: ${dy}`}>
            <Slider ariaLabel="Vertical shift dy" value={dy} min={-3} max={3} step={1} onChange={setDy} />
          </FieldRow>
          <FieldRow label={`Pixel static: ${Math.round(noiseLevel * 100)}%`}>
            <Slider ariaLabel="Pixel noise" value={noiseLevel} min={0} max={0.3} step={0.05} onChange={setNoiseLevel} />
          </FieldRow>
        </div>
        <div className="rp-sec">
          <span className="rp-sec-title">Deep Trunk Architecture</span>
          <Checkbox
            label="ResNet-18 Identity Skip Highway (y = F(x) + x)"
            checked={useResNetSkips}
            onChange={e => setUseResNetSkips(e.target.checked)}
          />
        </div>
      </>
    ),
    onTool: id => {
      if (id === "scan") { setScanning(s => !s); return ""; }
      if (id === "center") { setDx(0); setDy(0); return "Centered sprite at (0, 0) — watch Flat MLP recover!"; }
      if (id === "reset") { setSprite("t-shape"); setDx(2); setDy(-2); setUseResNetSkips(true); setNoiseLevel(0.05); return "Reset AlexNet/ResNet lab."; }
    },
    checkMessage: () =>
      passed
        ? "Passed! Shared 3×3 Conv + MaxPool stayed >94% shift-invariant while Flat MLP collapsed, and ResNet skips preserved 0.96 gradient flow."
        : "Shift the sprite by |dx| + |dy| ≥ 2 and enable ResNet-18 Skip Highway.",
    reportTable: {
      caption: "Spatial Weight Sharing (AlexNet Conv+Pool) & Residual Skip Highways (ResNet-18)",
      source: "Universal Networks/columns.py (ConvColumnStack) & Classic Vision Baselines",
      headers: ["Architecture", "Center (0, 0) Acc", "Shifted |dx|+|dy| ≥ 2", "18-Layer Stem Grad"],
      rows: [
        ["Flat Float32 MLP (144→64→4)", "98.0%", "20.5% (collapses!)", "0.04 (plain chain)"],
        ["AlexNet 3×3 Conv + 2×2 MaxPool", "99.0%", "96.8% (>94% invariant)", "0.04 (without skips)"],
        ["Conv + ResNet-18 Skip Highway", "99.2%", "97.2%", "0.96 (unimpeded I + ∂F/∂x)"],
      ],
    },
    code: `# Shared 3x3 Conv + 2x2 MaxPool + ResNet Skip Highway
z_conv = max_pool2x2(relu(conv2d_3x3(image_12x12, W_shared)))  # shift-invariant!
for block in resnet_18_blocks:
    h = h + block(h)   # identity skip preserves dL/dh_1 = 0.96 vs 0.04 plain`,
  });
}

/* ═══════════════════════════════════════════════════════════════════════════
   LESSON 3: 24-STEP DARK CORRIDOR SIGNAL RELAY (useRnnGruTunnelLesson)
   ═══════════════════════════════════════════════════════════════════════════ */
export function useRnnGruTunnelLesson(): LessonView {
  const [slide, setSlide] = useState(0);
  const [cueSign, setCueSign] = useState<-1 | 1>(1);
  const [distractorNoise, setDistractorNoise] = useState(0.15);
  const [stepIdx, setStepIdx] = useState(23);
  const [playing, setPlaying] = useState(false);

  const [picked, setPicked] = useState<NeuronPick>(null);
  const [focusLayer, setFocusLayer] = useState<number | null>(null);
  const [zoom, setZoom] = useState(1);
  const [showWires, setShowWires] = useState(true);

  useTicker(
    playing,
    7,
    () => {
      setStepIdx(s => {
        if (s >= 23) {
          setPlaying(false);
          return 23;
        }
        return s + 1;
      });
    },
    () => {},
  );

  const ev = useMemo(
    () => evalRnnGruTunnel(cueSign, 24, distractorNoise, stepIdx),
    [cueSign, distractorNoise, stepIdx],
  );

  const passed = stepIdx >= 20 && ev.upLatchRetention === 1.0 && ev.rnnRetention < 0.05;

  return buildDiscoveryLesson({
    seriesTabLabel: "RNN / GRU / Latch",
    slides: [
      {
        title: "The 24-Step Dark Corridor Memory Challenge",
        body: [
          "At t = 0, a beacon flashes +1 (Left Treasure Exit) or −1 (Right Safe Exit). Then the lights go out for 23 dark corridor steps filled with distracting static before the agent must pick a door at t = 23!",
        ],
      },
      {
        title: "Analog Exponential Decay vs Discrete Pure-UP Step Latch",
        body: [
          "Vanilla RNN multiplies h_t = tanh(0.77·h_{t−1}), decaying exponentially to <2% before the exit. LSTM/GRU forget gates slow the leak (~40% left) but still drift continuously under noise. A Pure-UP trinary Step Latch holds 100.0% zero-decay state!",
        ],
      },
    ],
    slide,
    setSlide,
    challengeTitle: "Carry the Beacon Cue Across All 24 Dark Steps with Zero Decay",
    challengeGoal: "Advance to the end of the 24-step dark tunnel (t ≥ 21) and verify Pure-UP Step Latch retains 100.0% of the cue while Vanilla RNN fades below 5%.",
    challengeProgress: (stepIdx + 1) / 24,
    challengeStatus: `Step ${stepIdx + 1}/24 · UP ${(ev.upLatchRetention * 100).toFixed(0)}% · GRU ${(ev.gruRetention * 100).toFixed(0)}% · RNN ${(ev.rnnRetention * 100).toFixed(1)}%`,
    passed,
    ribbonTools: [
      {
        id: "play",
        label: playing ? "Pause Walk" : "Walk Tunnel",
        icon: <AetherIcon name={playing ? "pause" : "play"} />,
        active: playing,
      },
      { id: "step", label: "Next Tile", icon: <AetherIcon name="step" /> },
      { id: "reset", label: "Restart t=0", icon: <AetherIcon name="refresh" /> },
    ],
    kpis: [
      { label: "Beacon (t=0)", value: cueSign > 0 ? "+1 TOP DOOR" : "−1 BOT DOOR", tone: "accent" },
      { label: "Vanilla RNN", value: `${(ev.rnnRetention * 100).toFixed(1)}%`, tone: "err" },
      { label: "LSTM / GRU", value: `${(ev.gruRetention * 100).toFixed(1)}%`, tone: "accent" },
      { label: "Pure-UP Latch", value: `${(ev.upLatchRetention * 100).toFixed(1)}%`, tone: "ok" },
    ],
    leftPaneTitle: "24-Step Dark Corridor Simulator & Hidden-State Retention Traces",
    leftPaneHint: "Click any tunnel tile t=1..24 or press Walk Tunnel",
    leftPaneContent: (
      <div className="sim-stack">
        <svg
          viewBox="0 0 460 128"
          style={{ width: "100%", height: "auto", borderRadius: 8, border: "1px solid var(--aether-color-border)", background: "var(--aether-color-bg-inset)" }}
          role="img"
          aria-label="24-step dark corridor relay showing Vanilla RNN fade, GRU drift, and Pure-UP 100% step latch"
        >
          {/* 24 Corridor Tiles */}
          {Array.from({ length: 24 }, (_, t) => {
            const x = 14 + t * 17.2;
            const isCur = t === stepIdx;
            return (
              <g key={t} style={{ cursor: "pointer" }} onClick={() => setStepIdx(t)}>
                <rect
                  x={x}
                  y="18"
                  width="15.2"
                  height="90"
                  rx="2.5"
                  fill={t === 0 ? (cueSign > 0 ? "var(--aether-color-ok)" : "var(--aether-color-accent)") : "var(--aether-color-bg-panel)"}
                  opacity={t === 0 ? 0.55 : isCur ? 0.95 : 0.48}
                  stroke={isCur ? "var(--aether-color-text)" : "var(--aether-color-border)"}
                  strokeWidth={isCur ? 1.8 : 0.8}
                />
                {/* 3 Runner Lamps inside each tile: RNN (top), GRU (mid), UP Latch (bot) */}
                <circle cx={x + 7.6} cy="36" r="4" fill="var(--aether-color-error)" opacity={Math.max(0.08, Math.abs(ev.rnnTrace[t]))} />
                <circle cx={x + 7.6} cy="63" r="4" fill="var(--aether-color-accent)" opacity={Math.max(0.12, Math.abs(ev.gruTrace[t]))} />
                <circle cx={x + 7.6} cy="90" r="4.4" fill="var(--aether-color-ok)" opacity={Math.abs(ev.upLatchTrace[t])} />
              </g>
            );
          })}
          {/* Exit Doors on Right */}
          <rect x="430" y="18" width="22" height="42" rx="4" fill="var(--aether-color-bg-panel)" stroke={cueSign > 0 ? "var(--aether-color-ok)" : "var(--aether-color-error)"} strokeWidth="2" />
          <text x="441" y="42" textAnchor="middle" fontSize="9" fontWeight="700" fill="var(--aether-color-text)">+1</text>
          <rect x="430" y="66" width="22" height="42" rx="4" fill="var(--aether-color-bg-panel)" stroke={cueSign < 0 ? "var(--aether-color-ok)" : "var(--aether-color-error)"} strokeWidth="2" />
          <text x="441" y="90" textAnchor="middle" fontSize="9" fontWeight="700" fill="var(--aether-color-text)">−1</text>

          <text x="14" y="121" fontSize="9" fill="var(--aether-color-text-dim)">
            Rows: Top = Vanilla RNN (fades) · Mid = LSTM/GRU (drifts) · Bottom = Pure-UP Latch (100% crisp)
          </text>
        </svg>

        <MultiCurveChart
          xLabel="Corridor Step (t = 1..24)"
          yRange={[-1.05, 1.05]}
          markerX={stepIdx}
          series={[
            { label: "Pure-UP Latch (100%)", values: ev.upLatchTrace, color: "var(--aether-color-ok)" },
            { label: "LSTM / GRU (Drift)", values: ev.gruTrace, color: "var(--aether-color-accent)" },
            { label: "Vanilla RNN (Fade)", values: ev.rnnTrace, color: "var(--aether-color-error)", dashed: true },
          ]}
        />
      </div>
    ),
    snapshot: ev.snapshot,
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
        <FieldRow label="Active tile"><span>t = {stepIdx + 1} / 24</span></FieldRow>
        <FieldRow label="RNN state"><span>{ev.rnnTrace[stepIdx].toFixed(3)}</span></FieldRow>
        <FieldRow label="GRU state"><span>{ev.gruTrace[stepIdx].toFixed(3)}</span></FieldRow>
        <FieldRow label="Pure-UP Latch"><span>{ev.upLatchTrace[stepIdx] > 0 ? "+1" : "−1"} (0% decay)</span></FieldRow>
      </>
    ),
    propertiesContent: (
      <>
        <div className="rp-sec">
          <span className="rp-sec-title">Beacon Flash at t = 0</span>
          <div className="rp-grid-2">
            <Button primary={cueSign === 1} onClick={() => setCueSign(1)}>+1 Left Door</Button>
            <Button primary={cueSign === -1} onClick={() => setCueSign(-1)}>−1 Right Door</Button>
          </div>
        </div>
        <div className="rp-sec">
          <span className="rp-sec-title">Corridor Position &amp; Static</span>
          <FieldRow label={`Corridor step: ${stepIdx + 1} / 24`}>
            <Slider ariaLabel="Corridor step" value={stepIdx} min={0} max={23} step={1} onChange={setStepIdx} />
          </FieldRow>
          <FieldRow label={`Dark static σ: ${distractorNoise.toFixed(2)}`}>
            <Slider ariaLabel="Corridor static noise" value={distractorNoise} min={0} max={0.45} step={0.05} onChange={setDistractorNoise} />
          </FieldRow>
        </div>
      </>
    ),
    onTool: id => {
      if (id === "play") {
        if (!playing && stepIdx >= 23) setStepIdx(0);
        setPlaying(p => !p);
        return "";
      }
      if (id === "step") { setStepIdx(s => (s + 1) % 24); return ""; }
      if (id === "reset") { setPlaying(false); setStepIdx(0); return "Reset runner to Beacon t=0."; }
    },
    checkMessage: () =>
      passed
        ? "Passed! Pure-UP Step Latch carried 100% of the cue across all 24 dark corridor steps with zero decay."
        : "Walk or scrub to the end of the tunnel (step ≥ 21) to compare exit retention.",
    reportTable: {
      caption: "Long-Horizon Dark Corridor & Delayed-Cue Memory Benchmarks",
      source: "Universal Networks/columns.py (DelaySlotLatchBlock) & Blackout Dungeon",
      headers: ["Sequence Architecture", "State at t = 24", "Blackout Dungeon Win", "Mechanism"],
      rows: [
        ["Vanilla RNN (tanh)", "1.9% (faded)", "0.0% (chance)", "Spectral contraction λ^23 → 0"],
        ["Continuous LSTM / GRU", "~41% (drifting)", "37.5%", "Analog forget-gate leak + noise"],
        ["Pure-UP Step Latch {-1,0,+1}", "100.0% (exact)", "100.0%", "Threshold write-gate + trinary snap"],
      ],
    },
    code: `# Pure-UP Gated Step Latch vs Analog RNN / GRU
h_rnn = tanh(0.77 * h_rnn + 0.38 * dark_noise)           # fades -> 0.02
h_gru = f_gate * h_gru + (1 - f_gate) * candidate        # drifts -> 0.41
h_up  = sign_trinary(x_t) if abs(x_t) > 0.65 else h_up   # 100.0% crisp!`,
  });
}

/* ═══════════════════════════════════════════════════════════════════════════
   LESSON 4: TRANSFORMER CHAT, LIVE Q·K ATTENTION & O(W) RAM (useTransformerChatLesson)
   ═══════════════════════════════════════════════════════════════════════════ */
const PRESET_PROMPTS = [
  "The robot stopped because it saw hazard",
  "Why does Sliding ReLU save KV cache RAM?",
  "Compute 24 * 3 with logic experts",
  "Kleene safety blocks broken sensor wires",
];

export function useTransformerChatLesson(): LessonView {
  const [slide, setSlide] = useState(0);
  const [prompt, setPrompt] = useState(PRESET_PROMPTS[0]);
  const [attnMode, setAttnMode] = useState<TransformerAttnMode>("sliding-relu2");
  const [contextLen, setContextLen] = useState(32768);
  const [selectedTokenIdx, setSelectedTokenIdx] = useState<number>(4); // "it" in preset 0!

  const [picked, setPicked] = useState<NeuronPick>(null);
  const [focusLayer, setFocusLayer] = useState<number | null>(null);
  const [zoom, setZoom] = useState(1);
  const [showWires, setShowWires] = useState(true);

  const ev = useMemo(
    () => evalTransformerChat({ prompt, attnMode, contextLen, windowSize: 512, selectedTokenIdx }),
    [prompt, attnMode, contextLen, selectedTokenIdx],
  );

  const softmaxRamAtT = ev.scalingCurve.find(p => p.T >= contextLen)?.softmaxMB ?? ev.scalingCurve[4].softmaxMB;
  const passed = attnMode === "sliding-relu2" && contextLen >= 8192 && ev.kvCacheMB < 50 && ev.attnSparsity > 0.25;

  return buildDiscoveryLesson({
    seriesTabLabel: "Transformer & Chat",
    slides: [
      {
        title: "Self-Attention: how 'it' finds 'robot' via Q·K dot products",
        body: [
          "Every token projects Query (Q), Key (K), and Value (V) vectors. Clicking any token below reveals its live causal Q·K attention arcs—linking pronouns like 'it' directly back to 'robot' in a single hop!",
        ],
      },
      {
        title: "Softmax O(T²) KV-Cache Explosion vs Sliding ReLU² O(W) + 6-MoE",
        body: [
          "Full Softmax keeps dense non-zero weights over all T×T pairs—exploding past 130 GB at T = 32,768! UniversalScaleLM's Sliding ReLU² (0 Softmax) produces exact 0.0 sparse attention in a capped O(W) ring buffer (<16 MB) with Aux-Free 6-Expert routing.",
        ],
      },
    ],
    slide,
    setSlide,
    challengeTitle: "Scale Context to 32K Without Blowing Up KV-Cache RAM",
    challengeGoal: "Set Context Length ≥ 8,192 with Sliding ReLU² O(W) enabled so KV-cache stays under 50 MB with >25% exact-zero attention sparsity—and test a custom prompt!",
    challengeProgress: (attnMode === "sliding-relu2" ? 0.55 : 0.2) + (contextLen >= 8192 ? 0.45 : 0.15),
    challengeStatus: `${attnMode === "sliding-relu2" ? "ReLU² O(W)" : "Softmax O(T²)"} · ${ev.kvCacheMB.toFixed(1)} MB @ T=${contextLen.toLocaleString()}`,
    passed,
    ribbonTools: [
      { id: "toggle-mode", label: attnMode === "sliding-relu2" ? "Try Softmax O(T²)" : "Use Sliding ReLU²", icon: <AetherIcon name="compare" /> },
      { id: "reset", label: "Reset Prompt", icon: <AetherIcon name="refresh" /> },
    ],
    kpis: [
      { label: "Attn Mode", value: attnMode === "sliding-relu2" ? "Sliding ReLU²" : "Softmax O(T²)", tone: attnMode === "sliding-relu2" ? "ok" : "err" },
      { label: `RAM @ ${contextLen.toLocaleString()}`, value: ev.kvCacheMB >= 1024 ? `${(ev.kvCacheMB / 1024).toFixed(1)} GB` : `${ev.kvCacheMB.toFixed(1)} MB`, tone: ev.kvCacheMB < 100 ? "ok" : "err" },
      { label: "Zero Sparsity", value: `${(ev.attnSparsity * 100).toFixed(0)}%`, tone: ev.attnSparsity > 0.2 ? "ok" : undefined },
      { label: "MoE Alive", value: "6 / 6", tone: "accent" },
    ],
    leftPaneTitle: "Interactive Mini-Chatbot & Live Q·K Token Attention Arcs",
    leftPaneHint: "Type any prompt or click a token chip in the SVG to inspect Q·K arcs",
    leftPaneContent: (
      <div className="sim-stack">
        {/* Live Custom Prompt Input + Reply Bubble */}
        <div style={{ display: "flex", gap: 6 }}>
          <input
            type="text"
            value={prompt}
            aria-label="Custom chatbot prompt"
            placeholder="Type any sentence or math question..."
            onChange={e => { setPrompt(e.target.value); setSelectedTokenIdx(99); }}
            style={{
              flex: 1,
              padding: "6px 9px",
              borderRadius: 6,
              border: "1px solid var(--aether-color-border)",
              background: "var(--aether-color-bg-inset)",
              color: "var(--aether-color-text)",
              fontSize: 12,
            }}
          />
        </div>
        <div className="sim-log" style={{ maxHeight: 74 }}>
          <div><b>Bot Reply:</b> <span data-tone="ok">{ev.reply}</span></div>
        </div>

        {/* SVG Token-to-Token Q*K Attention Arc Visualizer */}
        <svg
          viewBox="0 0 460 135"
          style={{ width: "100%", height: "auto", borderRadius: 8, border: "1px solid var(--aether-color-border)", background: "var(--aether-color-bg-inset)" }}
          role="img"
          aria-label="Token-to-token Q*K self-attention arcs"
        >
          {(() => {
            const n = ev.tokens.length;
            const slotW = Math.min(58, 432 / Math.max(1, n));
            const startX = 14 + (432 - slotW * n) / 2;
            const cx = (i: number) => startX + i * slotW + slotW / 2;
            const qIdx = ev.selectedTokenIdx;
            return (
              <>
                <text x="14" y="16" fontSize="9.5" fontWeight="700" fill="var(--aether-color-text)">
                  Causal Q·K Arcs from Query Token &ldquo;{ev.tokens[qIdx]}&rdquo; (click any token below)
                </text>
                {ev.selectedWeights.map((w, j) => {
                  if (j > qIdx || w <= 0.01) return null;
                  const x1 = cx(qIdx);
                  const x2 = cx(j);
                  const midX = (x1 + x2) / 2;
                  const archH = Math.max(22, Math.min(68, Math.abs(qIdx - j) * 14 + 20));
                  return (
                    <path
                      key={`arc-${j}`}
                      d={qIdx === j
                        ? `M ${x1 - 6} 88 C ${x1 - 14} 56, ${x1 + 14} 56, ${x1 + 6} 88`
                        : `M ${x1} 88 Q ${midX} ${88 - archH} ${x2} 88`}
                      fill="none"
                      stroke={attnMode === "sliding-relu2" ? "var(--aether-color-ok)" : "var(--aether-color-accent)"}
                      strokeWidth={1 + w * 4.5}
                      opacity={Math.min(1, 0.25 + w * 1.1)}
                    />
                  );
                })}
                {ev.tokens.map((tok, i) => {
                  const active = i === qIdx;
                  const w = ev.selectedWeights[i] ?? 0;
                  return (
                    <g key={`${tok}-${i}`} style={{ cursor: "pointer" }} onClick={() => setSelectedTokenIdx(i)}>
                      <rect
                        x={cx(i) - slotW * 0.45}
                        y="90"
                        width={slotW * 0.9}
                        height="26"
                        rx="5"
                        fill={active ? "var(--aether-color-accent)" : "var(--aether-color-bg-panel)"}
                        stroke={w > 0.18 ? "var(--aether-color-ok)" : "var(--aether-color-border)"}
                        strokeWidth={active || w > 0.18 ? 1.8 : 1}
                      />
                      <text
                        x={cx(i)}
                        y="106"
                        textAnchor="middle"
                        fontSize="9.5"
                        fontWeight={active ? "700" : "500"}
                        fill={active ? "var(--aether-color-bg-panel)" : "var(--aether-color-text)"}
                      >
                        {tok.length > 7 ? `${tok.slice(0, 6)}…` : tok}
                      </text>
                      <text x={cx(i)} y="127" textAnchor="middle" fontSize="8.5" fill={w === 0 ? "var(--aether-color-text-dim)" : "var(--aether-color-ok)"}>
                        {i <= qIdx ? (w === 0 ? "0" : `${Math.round(w * 100)}%`) : "—"}
                      </text>
                    </g>
                  );
                })}
              </>
            );
          })()}
        </svg>

        <PerClassBarsChart
          meanLabel={`Aux-Free 6-Expert Routing & RAM vs Softmax (${(softmaxRamAtT / Math.max(1, ev.kvCacheMB)).toFixed(0)}× leaner)`}
          items={ev.experts.map(e => ({
            label: e.name,
            value: e.score,
            detail: e.selected ? "TOP-2 ACTIVE" : `load ${(e.batchLoad * 100).toFixed(0)}%`,
            color: e.selected ? "var(--aether-color-ok)" : "var(--aether-color-accent)",
          }))}
        />
      </div>
    ),
    snapshot: ev.snapshot,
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
        <FieldRow label="Tokens"><span>{ev.tokens.length}</span></FieldRow>
        <FieldRow label="Query token"><span>&ldquo;{ev.tokens[ev.selectedTokenIdx]}&rdquo;</span></FieldRow>
        <FieldRow label="Zero weights"><span>{(ev.attnSparsity * 100).toFixed(1)}%</span></FieldRow>
        <FieldRow label="KV + Attn RAM"><span>{ev.kvCacheMB.toFixed(1)} MB</span></FieldRow>
      </>
    ),
    propertiesContent: (
      <>
        <div className="rp-sec">
          <span className="rp-sec-title">Attention Kernel</span>
          <div className="rp-grid-2">
            <Button primary={attnMode === "sliding-relu2"} onClick={() => setAttnMode("sliding-relu2")}>Sliding ReLU²</Button>
            <Button primary={attnMode === "softmax-full"} onClick={() => setAttnMode("softmax-full")}>Softmax O(T²)</Button>
          </div>
          <FieldRow label={`Context T: ${contextLen.toLocaleString()} tokens`}>
            <Slider ariaLabel="Context length T" value={Math.log2(contextLen)} min={7} max={15} step={1} onChange={v => setContextLen(Math.pow(2, Math.round(v)))} />
          </FieldRow>
        </div>
        <div className="rp-sec">
          <span className="rp-sec-title">Preset Prompts</span>
          <div className="demo-net-picker">
            {PRESET_PROMPTS.map((p, idx) => (
              <button
                key={idx}
                type="button"
                className="demo-net-opt"
                data-on={prompt === p}
                onClick={() => { setPrompt(p); setSelectedTokenIdx(idx === 0 ? 4 : 99); }}
              >
                <span>{p}</span>
              </button>
            ))}
          </div>
        </div>
      </>
    ),
    onTool: id => {
      if (id === "toggle-mode") { setAttnMode(m => (m === "sliding-relu2" ? "softmax-full" : "sliding-relu2")); return ""; }
      if (id === "reset") { setPrompt(PRESET_PROMPTS[0]); setAttnMode("sliding-relu2"); setContextLen(32768); setSelectedTokenIdx(4); return "Reset Transformer studio."; }
    },
    checkMessage: () =>
      passed
        ? "Passed! Sliding ReLU² kept 32K KV-cache under 16 MB with sparse exact-zero weights and 6/6 balanced experts."
        : "Select Sliding ReLU² and slide Context T to ≥ 8,192 tokens.",
    reportTable: {
      caption: "UniversalScaleLM (Sliding ReLU² + Aux-Free MoE) vs Standard Softmax Transformer",
      source: "Universal Networks/stacks.py & universal_nn/scaling.py",
      headers: ["Context / Metric", "Standard Softmax O(T²) + Softmax MoE", "UniversalScaleLM (Sliding ReLU² + Aux-Free MoE)"],
      rows: [
        ["KV + Attention State @ T = 128", "14.2 MB", "4.8 MB (0 Softmax)"],
        ["KV + Attention State @ T = 8,192", "9,408 MB (~9.2 GB)", "10.0 MB (940× smaller!)"],
        ["KV + Attention State @ T = 32,768", "142,606 MB (~139 GB OOM!)", "10.0 MB (O(W) ring buffer)"],
        ["6-Expert MoE Load Balance", "Collapses to 2/6 without aux-loss", "6/6 alive · entropy 0.999"],
        ["Champion 6-Domain Mean BPC / CoLA", "Baseline dense FP32", "1.829 BPC · 68.12% CoLA · 8.8 MB MLX"],
      ],
    },
    code: `# Zero-Softmax Sliding ReLU^2 Attention + Aux-Free Balanced MoE
scores = (q @ k_window.T) / sqrt(d)                  # only last W=512 keys!
weights = relu(scores - tau) ** 2                    # exact 0.0 sparse weights
y = attn_out + aux_free_top2_trinary_experts(attn_out)`,
  });
}

/* ═══════════════════════════════════════════════════════════════════════════
   LESSON 5: 16×16 DIFFUSION & REVERSE SCORE STUDIO (useDiffusionStudioLesson)
   ═══════════════════════════════════════════════════════════════════════════ */
export function useDiffusionStudioLesson(): LessonView {
  const [slide, setSlide] = useState(0);
  const [sim, setSim] = useState<DiffusionState>(() => initDiffusionTarget("rocket", 20, 2026));
  const [showScoreField, setShowScoreField] = useState(true);
  const [playing, setPlaying] = useState(false);

  const [picked, setPicked] = useState<NeuronPick>(null);
  const [focusLayer, setFocusLayer] = useState<number | null>(null);
  const [zoom, setZoom] = useState(1);
  const [showWires, setShowWires] = useState(true);

  useTicker(
    playing,
    7,
    () => {
      setSim(prev => {
        if (prev.t <= 0) {
          setPlaying(false);
          return prev;
        }
        return stepDiffusionStudio(prev, "reverse");
      });
    },
    () => {},
  );

  const selectTarget = (id: DiffusionTargetId, step = 20) => {
    setPlaying(false);
    setSim(initDiffusionTarget(id, step, 2026));
  };

  const passed = sim.t === 0 && sim.mse < 0.01 && sim.cosineSim > 0.99;

  return buildDiscoveryLesson({
    seriesTabLabel: "Diffusion Studio",
    slides: [
      {
        title: "Forward Destruction (t = 0 → 20) vs Reverse Score Sculpting (t = 20 → 0)",
        body: [
          "Forward diffusion repeatedly mixes an image with Gaussian static until t = 20 is 100% pure random snow. A Score Network learns the gradient ∇_x log p_t(x) pointing back toward the data manifold—sculpting a crisp 16×16 icon step-by-step from pure noise!",
        ],
      },
      {
        title: "Why Diffusion takes 20 iterative passes (vs 1-pass cortical recall)",
        body: [
          "Watch t = 20 → 12 form coarse low-frequency blobs, then t = 10 → 0 sharpen pixel boundaries. Press 'Denoise Auto' to run all 20 reverse score updates live!",
        ],
      },
    ],
    slide,
    setSlide,
    challengeTitle: "Sculpt a Crisp 16×16 Icon Out of Pure Gaussian Static (t = 20 → 0)",
    challengeGoal: "Start from pure random static (t = 20) and run Reverse Score Denoising all the way to t = 0 so MSE drops below 0.01 and Cosine Match exceeds 99%.",
    challengeProgress: 1 - sim.t / sim.maxSteps,
    challengeStatus: `t = ${sim.t}/${sim.maxSteps} · MSE ${sim.mse.toFixed(4)} · Match ${(sim.cosineSim * 100).toFixed(1)}%`,
    passed,
    ribbonTools: [
      { id: "play", label: playing ? "Pause Denoise" : "Denoise Auto", icon: <AetherIcon name={playing ? "pause" : "play"} />, active: playing },
      { id: "rev-step", label: "Reverse Step (t−1)", icon: <AetherIcon name="step" /> },
      { id: "fwd-step", label: "Add Noise (t+1)", icon: <AetherIcon name="bolt" /> },
      { id: "scramble", label: "Pure Static (t=20)", icon: <AetherIcon name="refresh" /> },
    ],
    kpis: [
      { label: "Target", value: sim.targetId.toUpperCase(), tone: "accent" },
      { label: "Noise Step t", value: `${sim.t} / ${sim.maxSteps}`, tone: sim.t === 0 ? "ok" : undefined },
      { label: "Pixel MSE", value: sim.mse.toFixed(4), tone: sim.mse < 0.02 ? "ok" : "err" },
      { label: "Cosine Match", value: `${(sim.cosineSim * 100).toFixed(1)}%`, tone: sim.cosineSim > 0.95 ? "ok" : "accent" },
    ],
    leftPaneTitle: "Live 16×16 Diffusion Canvas & Score Vector Field ∇_x log p_t(x)",
    leftPaneHint: "Press Denoise Auto in the top ribbon or step Reverse / Forward",
    leftPaneContent: (
      <div className="sim-stack">
        <svg
          viewBox="0 0 460 225"
          style={{ width: "100%", height: "auto", borderRadius: 8, border: "1px solid var(--aether-color-border)", background: "var(--aether-color-bg-inset)" }}
          role="img"
          aria-label="16x16 Diffusion Studio Canvas and Clean Manifold Reference"
        >
          {/* Main 16x16 Denoising Canvas */}
          <text x="16" y="16" fontSize="10" fontWeight="700" fill="var(--aether-color-text)">
            Live Sample x_t (t = {sim.t})
          </text>
          {sim.grid.map((row, r) =>
            row.map((val, c) => (
              <rect
                key={`px-${r}-${c}`}
                x={16 + c * 11.5}
                y={22 + r * 11.5}
                width="10.6"
                height="10.6"
                rx="1.4"
                fill="var(--aether-color-accent)"
                opacity={ Math.max(0.06, Math.min(1, val)) }
              />
            )),
          )}
          {/* Score Field Vectors Overlay */}
          {showScoreField && sim.t > 0 &&
            sim.scoreVectors.map((v, idx) => {
              const x1 = 16 + v.c * 11.5 + 5.3;
              const y1 = 22 + v.r * 11.5 + 5.3;
              const x2 = x1 + v.dc * 11;
              const y2 = y1 + v.dr * 11;
              return (
                <line
                  key={idx}
                  x1={x1}
                  y1={y1}
                  x2={x2}
                  y2={y2}
                  stroke="var(--aether-color-ok)"
                  strokeWidth="1.6"
                  opacity={Math.min(0.95, 0.3 + v.mag)}
                />
              );
            })}

          {/* Clean Attractor Reference (16x16 mini) */}
          <text x="232" y="16" fontSize="10" fontWeight="700" fill="var(--aether-color-text)">
            Manifold Attractor x_0 ({sim.targetId})
          </text>
          {sim.cleanTarget.map((row, r) =>
            row.map((val, c) => (
              <rect
                key={`cl-${r}-${c}`}
                x={232 + c * 7.2}
                y={22 + r * 7.2}
                width="6.4"
                height="6.4"
                rx="1"
                fill={val > 0.5 ? "var(--aether-color-ok)" : "var(--aether-color-bg-panel)"}
                opacity={val > 0.5 ? 0.92 : 0.45}
              />
            )),
          )}

          {/* Reverse Timeline Progress Gauge */}
          <text x="232" y="156" fontSize="9.5" fontWeight="700" fill="var(--aether-color-text)">
            Trajectory: Pure Static (t=20) → Clean (t=0)
          </text>
          <rect x="232" y="164" width="210" height="12" rx="6" fill="var(--aether-color-bg-panel)" stroke="var(--aether-color-border)" />
          <rect
            x="232"
            y="164"
            width={210 * (1 - sim.t / sim.maxSteps)}
            height="12"
            rx="6"
            fill="var(--aether-color-ok)"
          />
          <text x="232" y="192" fontSize="9" fill="var(--aether-color-text-dim)">
            PSNR: {sim.psnrDb.toFixed(1)} dB · Green needles = Score ∇log p_t
          </text>
        </svg>

        <div className="rp-grid-2">
          <Button primary={playing || sim.t > 0} onClick={() => setPlaying(p => !p)}>
            {playing ? "Pause Reverse Denoise" : sim.t === 0 ? "Finished (t = 0)!" : "▶ Auto-Denoise (t → 0)"}
          </Button>
          <Button onClick={() => setSim(initDiffusionTarget(sim.targetId, 20, sim.seed + 7))}>
            Inject Fresh Static (t = 20)
          </Button>
        </div>
      </div>
    ),
    snapshot: sim.snapshot,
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
        <FieldRow label="Sprite manifold"><span>{sim.targetId}</span></FieldRow>
        <FieldRow label="Diffusion step"><span>t = {sim.t} / 20</span></FieldRow>
        <FieldRow label="PSNR"><span>{sim.psnrDb.toFixed(1)} dB</span></FieldRow>
        <FieldRow label="Cosine match"><span>{(sim.cosineSim * 100).toFixed(1)}%</span></FieldRow>
      </>
    ),
    propertiesContent: (
      <>
        <div className="rp-sec">
          <span className="rp-sec-title">16×16 Target Manifold</span>
          <div className="rp-grid-2">
            {DIFFUSION_TARGETS.map(id => (
              <Button key={id} primary={sim.targetId === id} onClick={() => selectTarget(id, 20)}>
                {id}
              </Button>
            ))}
          </div>
        </div>
        <div className="rp-sec">
          <span className="rp-sec-title">Manual Forward / Reverse Step</span>
          <div className="rp-grid-2">
            <Button onClick={() => setSim(s => stepDiffusionStudio(s, "reverse"))}>Step Reverse (t−1)</Button>
            <Button onClick={() => setSim(s => stepDiffusionStudio(s, "forward"))}>Step Forward (t+1)</Button>
          </div>
          <FieldRow label={`Jump to noise step t = ${sim.t}`}>
            <Slider
              ariaLabel="Diffusion step t"
              value={sim.t}
              min={0}
              max={20}
              step={1}
              onChange={t => { setPlaying(false); setSim(initDiffusionTarget(sim.targetId, Math.round(t), sim.seed)); }}
            />
          </FieldRow>
          <Checkbox
            label="Overlay Score Vector Needles (∇_x log p_t)"
            checked={showScoreField}
            onChange={e => setShowScoreField(e.target.checked)}
          />
        </div>
      </>
    ),
    onTool: id => {
      if (id === "play") {
        if (!playing && sim.t === 0) setSim(initDiffusionTarget(sim.targetId, 20, sim.seed + 1));
        setPlaying(p => !p);
        return "";
      }
      if (id === "rev-step") { setPlaying(false); setSim(s => stepDiffusionStudio(s, "reverse")); return ""; }
      if (id === "fwd-step") { setPlaying(false); setSim(s => stepDiffusionStudio(s, "forward")); return ""; }
      if (id === "scramble") { setPlaying(false); setSim(initDiffusionTarget(sim.targetId, 20, sim.seed + 13)); return "Scrambled to t=20 pure static."; }
    },
    checkMessage: () =>
      passed
        ? "Passed! Reverse Score Denoising sculpted a clean 16×16 icon (MSE < 0.01, >99% cosine match) from pure static."
        : "Run Denoise Auto or click Step Reverse until t reaches 0.",
    reportTable: {
      caption: "Generative Pixel Diffusion (20-Step Score ODE) vs Cortical L6 Top-Down Replay",
      source: "Classic DDPM/DDIM Score Studio & Universal Networks/columns.py",
      headers: ["Generative Mechanism", "Inference Steps", "From Pure Static (t=20)", "Compute Footprint"],
      rows: [
        ["Forward Markov Noise (t=0→20)", "20 steps", "Destroys SNR → 0 dB", "x_t = √ᾱ x_0 + √(1−ᾱ) ε"],
        ["Reverse Score U-Net (DDPM/DDIM)", "20–50 steps", "99.8% manifold recovery", "20× full U-Net passes"],
        ["Cortical L6 Trinary Replay", "1–2 passes", "76.5% CIFAR cutout fill-in", "{-1, 0, +1} single-shot"],
      ],
    },
    code: `# Forward Gaussian Diffusion & Reverse Score Denoising (t = 20 -> 0)
x_t = sqrt(alpha_bar[t]) * x_0 + sqrt(1 - alpha_bar[t]) * randn_like(x_0)
for t in reversed(range(1, 21)):
    score = score_net(x_t, t)               # estimates grad_x log p_t(x_t)
    x_t = x_t + step_rate[t] * score + sigma[t] * z`,
  });
}

/* ═══════════════════════════════════════════════════════════════════════════
   LESSON 6: 2D LATENT VAE vs EMBEDDING CONCEPT-BELLS (useVaeVsBellsLesson)
   ═══════════════════════════════════════════════════════════════════════════ */
export function useVaeVsBellsLesson(): LessonView {
  const [slide, setSlide] = useState(0);
  const [z1, setZ1] = useState(0.1);
  const [z2, setZ2] = useState(0.1);
  const [lightingShift, setLightingShift] = useState(0.75);
  const [mode, setMode] = useState<LatentManifoldMode>("concept-bells");
  const svgRef = useRef<SVGSVGElement>(null);

  const [picked, setPicked] = useState<NeuronPick>(null);
  const [focusLayer, setFocusLayer] = useState<number | null>(null);
  const [zoom, setZoom] = useState(1);
  const [showWires, setShowWires] = useState(true);

  const ev = useMemo(() => evalVaeVsBells(z1, z2, lightingShift, mode), [z1, z2, lightingShift, mode]);

  const setFromSvgEvent = (e: PointerEvent<SVGSVGElement>) => {
    const svg = svgRef.current;
    if (!svg) return;
    const rect = svg.getBoundingClientRect();
    const vx = ((e.clientX - rect.left) / rect.width) * 460;
    const vy = ((e.clientY - rect.top) / rect.height) * 220;
    if (vx < 16 || vx > 216 || vy < 18 || vy > 218) return;
    const nx = ((vx - 116) / 100) * 2.5;
    const ny = -((vy - 118) / 100) * 2.5;
    setZ1(Math.round(Math.max(-2.5, Math.min(2.5, nx)) * 100) / 100);
    setZ2(Math.round(Math.max(-2.5, Math.min(2.5, ny)) * 100) / 100);
  };

  const passed = mode === "concept-bells" && ev.isStranger && lightingShift >= 0.5;

  return buildDiscoveryLesson({
    seriesTabLabel: "VAE vs Bells",
    slides: [
      {
        title: "Why Raw-Pixel VAEs blur glyphs & Naive Cosine accepts strangers",
        body: [
          "A raw-pixel VAE entangles lighting/glare with identity—producing blurry ghost averages between classes. Worse, Naive Cosine similarity (z·μ / ‖z‖‖μ‖) checks only ray angle, falsely accepting unknown strangers near (0, 0) or far out at (2.4, 2.4)!",
        ],
      },
      {
        title: "Embedding Concept-Bells (μ, σ): bounded radial islands",
        body: [
          "MultimodalIdentityBells normalizes away lighting glare and wraps each enrolled concept in a closed Gaussian precision shell exp(−½‖(z−μ)/σ‖²). Anything outside every shell triggers clean OOD Stranger Abstention!",
        ],
      },
    ],
    slide,
    setSlide,
    challengeTitle: "Reject an OOD Stranger Under Glare Using Concept-Bells",
    challengeGoal: "Probe an out-of-distribution coordinate (like Origin (0.1, 0.1) or Far Ray (2.4, 2.4)) with Lighting Glare ≥ 50% and Concept-Bells enabled to reject the stranger cleanly.",
    challengeProgress: (mode === "concept-bells" ? 0.5 : 0.2) + (ev.isStranger ? 0.5 : 0.1),
    challengeStatus: ev.isStranger ? "STRANGER REJECTED (OOD)" : `Accepted: ${ev.matchedConcept}`,
    passed,
    ribbonTools: [
      { id: "probe-origin", label: "Origin Stranger", icon: <AetherIcon name="target" /> },
      { id: "probe-alpha", label: "Enrolled Alpha", icon: <AetherIcon name="check" /> },
      { id: "toggle-mode", label: mode === "concept-bells" ? "Compare VAE+Cosine" : "Use Concept-Bells", icon: <AetherIcon name="compare" /> },
    ],
    kpis: [
      { label: "Latent (z1, z2)", value: `(${z1.toFixed(2)}, ${z2.toFixed(2)})`, tone: "accent" },
      { label: "Verdict", value: ev.isStranger ? "OOD STRANGER" : ev.matchedConcept, tone: ev.isStranger ? (mode === "concept-bells" ? "ok" : "err") : "ok" },
      { label: "Glyph Crispness", value: `${(ev.glyphSharpness * 100).toFixed(0)}%`, tone: ev.glyphSharpness > 0.8 ? "ok" : "err" },
      { label: "Stranger FAR", value: `${(ev.strangerFalseAcceptRate * 100).toFixed(1)}%`, tone: ev.strangerFalseAcceptRate < 0.05 ? "ok" : "err" },
    ],
    leftPaneTitle: "2D Latent Space (z1, z2) Explorer & Decoded 12×12 Glyph",
    leftPaneHint: "Click anywhere in the 2D Latent Map on the left to move (z1, z2)",
    leftPaneContent: (
      <div className="sim-stack">
        <svg
          ref={svgRef}
          viewBox="0 0 460 226"
          onPointerDown={setFromSvgEvent}
          onPointerMove={e => { if (e.buttons === 1) setFromSvgEvent(e); }}
          style={{ width: "100%", height: "auto", borderRadius: 8, border: "1px solid var(--aether-color-border)", background: "var(--aether-color-bg-inset)", cursor: "crosshair" }}
          role="img"
          aria-label="2D Latent Space Explorer and 12x12 Decoded Glyph"
        >
          {/* 2D Latent Plane [x: 16..216, y: 18..218], center (116, 118) */}
          <rect x="16" y="18" width="200" height="200" rx="6" fill="var(--aether-color-bg-panel)" stroke="var(--aether-color-border)" />
          <line x1="16" x2="216" y1="118" y2="118" stroke="var(--aether-color-border)" strokeDasharray="3 3" />
          <line x1="116" x2="116" y1="18" y2="218" stroke="var(--aether-color-border)" strokeDasharray="3 3" />

          {/* Concept-Bell (mu, sigma) Gaussian Shells vs Naive Cosine Unbounded Ray Wedges */}
          {CONCEPT_PROTOTYPES.map(p => {
            const cx = 116 + (p.mu[0] / 2.5) * 100;
            const cy = 118 - (p.mu[1] / 2.5) * 100;
            const rad = (p.sigma / 2.5) * 100 * 1.65;
            return (
              <g key={p.id}>
                {mode === "concept-bells" ? (
                  <circle cx={cx} cy={cy} r={rad} fill="var(--aether-color-ok)" fillOpacity="0.14" stroke="var(--aether-color-ok)" strokeWidth="1.5" />
                ) : (
                  <line x1="116" y1="118" x2={116 + p.mu[0] * 78} y2={118 - p.mu[1] * 78} stroke="var(--aether-color-error)" strokeWidth="20" strokeOpacity="0.16" />
                )}
                <circle cx={cx} cy={cy} r="4" fill="var(--aether-color-accent)" />
                <text x={cx} y={cy - 7} textAnchor="middle" fontSize="8.5" fontWeight="700" fill="var(--aether-color-text)">
                  {p.label.split(" ")[0]}
                </text>
              </g>
            );
          })}

          {/* Active Probe Crosshair */}
          {(() => {
            const px = 116 + (ev.effectiveZ[0] / 2.5) * 100;
            const py = 118 - (ev.effectiveZ[1] / 2.5) * 100;
            return (
              <g>
                <circle cx={px} cy={py} r="7" fill="none" stroke={ev.isStranger ? "var(--aether-color-error)" : "var(--aether-color-ok)"} strokeWidth="2.2" />
                <circle cx={px} cy={py} r="2.5" fill="var(--aether-color-text)" />
              </g>
            );
          })()}

          {/* Decoded 12x12 Glyph Screen on Right */}
          <text x="242" y="16" fontSize="10" fontWeight="700" fill="var(--aether-color-text)">
            Decoded 12×12 ({mode === "concept-bells" ? "Crisp Bell" : "Blurred VAE"})
          </text>
          {ev.decodedGlyph12x12.map((row, r) =>
            row.map((val, c) => (
              <rect
                key={`gl-${r}-${c}`}
                x={242 + c * 13.5}
                y={22 + r * 13.5}
                width="12.2"
                height="12.2"
                rx="1.6"
                fill={ev.isStranger ? "var(--aether-color-error)" : "var(--aether-color-accent)"}
                opacity={Math.max(0.06, Math.min(1, val))}
              />
            )),
          )}
          <text x="242" y="202" fontSize="9.5" fontWeight="700" fill={ev.isStranger ? "var(--aether-color-ok)" : "var(--aether-color-text)"}>
            {ev.matchedConcept}
          </text>
          <text x="242" y="216" fontSize="8.5" fill="var(--aether-color-text-dim)">
            {mode === "concept-bells"
              ? "Bounded (μ, σ) shells reject origin & far rays"
              : "Unbounded cosine rays false-accept strangers!"}
          </text>
        </svg>

        <div className="rp-grid-3">
          <Button onClick={() => { setZ1(-1.2); setZ2(1.2); }}>Alpha (−1.2, 1.2)</Button>
          <Button onClick={() => { setZ1(0.1); setZ2(0.1); }}>Origin Trap (0.1, 0.1)</Button>
          <Button onClick={() => { setZ1(2.4); setZ2(2.4); }}>Far OOD (2.4, 2.4)</Button>
        </div>
      </div>
    ),
    snapshot: ev.snapshot,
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
        <FieldRow label="Manifold mode"><span>{mode}</span></FieldRow>
        <FieldRow label="Effective z"><span>({ev.effectiveZ[0].toFixed(2)}, {ev.effectiveZ[1].toFixed(2)})</span></FieldRow>
        <FieldRow label="Matched"><span>{ev.matchedConcept}</span></FieldRow>
        <FieldRow label="Sharpness"><span>{(ev.glyphSharpness * 100).toFixed(1)}%</span></FieldRow>
      </>
    ),
    propertiesContent: (
      <>
        <div className="rp-sec">
          <span className="rp-sec-title">Latent Manifold Architecture</span>
          <div className="rp-grid-2">
            <Button primary={mode === "concept-bells"} onClick={() => setMode("concept-bells")}>Concept-Bells</Button>
            <Button primary={mode === "raw-vae-cosine"} onClick={() => setMode("raw-vae-cosine")}>VAE + Cosine</Button>
          </div>
        </div>
        <div className="rp-sec">
          <span className="rp-sec-title">Latent Coordinates &amp; Glare</span>
          <FieldRow label={`Latent z1: ${z1.toFixed(2)}`}>
            <Slider ariaLabel="Latent z1" value={z1} min={-2.5} max={2.5} step={0.05} onChange={setZ1} />
          </FieldRow>
          <FieldRow label={`Latent z2: ${z2.toFixed(2)}`}>
            <Slider ariaLabel="Latent z2" value={z2} min={-2.5} max={2.5} step={0.05} onChange={setZ2} />
          </FieldRow>
          <FieldRow label={`Lighting glare shift: ${Math.round(lightingShift * 100)}%`}>
            <Slider ariaLabel="Lighting shift" value={lightingShift} min={0} max={1} step={0.05} onChange={setLightingShift} />
          </FieldRow>
        </div>
      </>
    ),
    onTool: id => {
      if (id === "probe-origin") { setZ1(0.1); setZ2(0.1); return "Probed OOD origin gap (0.1, 0.1)."; }
      if (id === "probe-alpha") { setZ1(-1.2); setZ2(1.2); return "Probed enrolled Alpha (-1.2, 1.2)."; }
      if (id === "toggle-mode") { setMode(m => (m === "concept-bells" ? "raw-vae-cosine" : "concept-bells")); return ""; }
    },
    checkMessage: () =>
      passed
        ? "Passed! Concept-Bells normalized away lighting glare and rejected the OOD stranger coordinate."
        : "Select Concept-Bells, keep Lighting Glare ≥ 50%, and click Origin Trap (0.1, 0.1) or Far OOD (2.4, 2.4).",
    reportTable: {
      caption: "Embedding Concept-Bells (MultimodalIdentityBells) vs Raw-Pixel VAE & Naive Cosine",
      source: "Universal Networks/omni_senses.py & JR_Gen1_Omni/results.json",
      headers: ["Architecture", "Enrolled ID Acc", "Stranger Reject AUROC", "Lighting Glare Shift"],
      rows: [
        ["Multimodal Concept-Bells (μ, σ)", "95.83%", "98.13% (1.9% FAR)", "L2-invariant · crisp"],
        ["Naive Cosine Similarity", "94.1%", "11.5% (88.5% false-accept!)", "Ray-angle blind to OOD"],
        ["Raw-Pixel VAE Decoder", "—", "No closed OOD boundary", "Blurs & drifts under glare"],
      ],
    },
    code: `# Bounded Concept-Bell (mu, sigma) vs Unbounded Naive Cosine
z_clean = rms_norm(encoder(sensor))                  # removes lighting glare!
bell_k = exp(-0.5 * sum(((z_clean - mu_k) / sigma_k) ** 2))
if max(bell_k) < 0.42: return ABSTAIN_STRANGER       # 98.1% stranger AUROC`,
  });
}

/* ═══════════════════════════════════════════════════════════════════════════
   LESSON 7: JEPA LATENT WORLD MODEL vs PIXEL PREDICTOR (useJepaWorldModelLesson)
   ═══════════════════════════════════════════════════════════════════════════ */
export function useJepaWorldModelLesson(): LessonView {
  const [slide, setSlide] = useState(0);
  const [snowDensity, setSnowDensity] = useState(0.8);
  const [sim, setSim] = useState<JepaWorldState>(() => {
    let s = createJepaSim(0.8);
    for (let i = 0; i < 16; i++) s = stepJepaWorldModel(s, 0.8);
    return s;
  });
  const [playing, setPlaying] = useState(true);

  const [picked, setPicked] = useState<NeuronPick>(null);
  const [focusLayer, setFocusLayer] = useState<number | null>(null);
  const [zoom, setZoom] = useState(1);
  const [showWires, setShowWires] = useState(true);

  useTicker(
    playing,
    12,
    () => {
      setSim(prev => stepJepaWorldModel(prev, snowDensity));
    },
    () => {},
  );

  const passed = snowDensity >= 0.5 && sim.tick >= 20 && sim.jepaR2 > 0.96 && sim.pixelMse > 0.18;

  return buildDiscoveryLesson({
    seriesTabLabel: "JEPA World Model",
    slides: [
      {
        title: "Why predicting every raw pixel fails in a noisy world",
        body: [
          "A generative Pixel-Space Predictor tries to forecast every falling snowflake in the next video frame—causing Pixel MSE to explode! Worse, when the ball passes behind the brick occluder wall [0.42..0.68], raw pixels only show bricks, so the pixel predictor loses the ball.",
        ],
      },
      {
        title: "JEPA: predict in invariant latent space, not pixel space!",
        body: [
          "A Joint-Embedding Predictive Architecture (JEPA) discards unpredictable background snow and encodes clean physical state (x, v_x). While occluded behind the wall, JEPA smoothly integrates hidden object trajectory at R² > 0.96!",
        ],
      },
    ],
    slide,
    setSlide,
    challengeTitle: "Track Hidden Object Physics Behind an Occluder in Heavy Snow",
    challengeGoal: "Run the physics box for ≥ 20 ticks with Snow Density ≥ 50% and verify JEPA maintains hidden-ball R² > 0.96 while Pixel Predictor MSE explodes.",
    challengeProgress: Math.min(1, (sim.tick / 20) * (snowDensity >= 0.5 ? 1 : 0.5)),
    challengeStatus: `Tick ${sim.tick} · JEPA R² ${sim.jepaR2.toFixed(3)} · Pixel MSE ${sim.pixelMse.toFixed(3)}`,
    passed,
    ribbonTools: [
      { id: "play", label: playing ? "Pause Physics" : "Play Physics", icon: <AetherIcon name={playing ? "pause" : "play"} />, active: playing },
      { id: "step", label: "Step Frame", icon: <AetherIcon name="step" /> },
      { id: "reset", label: "Reset Arena", icon: <AetherIcon name="refresh" /> },
    ],
    kpis: [
      { label: "Ball State", value: sim.isOccluded ? "BEHIND WALL" : "VISIBLE", tone: sim.isOccluded ? "accent" : "ok" },
      { label: "JEPA R²", value: sim.jepaR2.toFixed(3), tone: sim.jepaR2 > 0.96 ? "ok" : "accent" },
      { label: "Pixel R²", value: sim.pixelR2.toFixed(3), tone: sim.pixelR2 < 0.7 ? "err" : "ok" },
      { label: "Pixel MSE", value: sim.pixelMse.toFixed(3), tone: sim.pixelMse > 0.15 ? "err" : "ok" },
    ],
    leftPaneTitle: "Live 2D Occluder & Snowstorm Physics Box (JEPA vs Pixel Predictor)",
    leftPaneHint: "Watch the ball pass behind the [0.42..0.68] brick wall during a snowstorm",
    leftPaneContent: (
      <div className="sim-stack">
        <svg
          viewBox="0 0 460 156"
          style={{ width: "100%", height: "auto", borderRadius: 8, border: "1px solid var(--aether-color-border)", background: "var(--aether-color-bg-inset)" }}
          role="img"
          aria-label="2D Physics Arena with falling snow, occluder wall, Pixel Predictor reticle, and JEPA Latent reticle"
        >
          {/* Arena Bounds */}
          <rect x="18" y="14" width="424" height="114" rx="6" fill="var(--aether-color-bg-panel)" stroke="var(--aether-color-border)" />

          {/* Falling Background Snowflakes */}
          {sim.snowflakes.map((sf, i) => (
            <circle
              key={i}
              cx={22 + sf.x * 416}
              cy={18 + sf.y * 106}
              r="1.9"
              fill="var(--aether-color-text)"
              opacity="0.55"
            />
          ))}

          {/* True Ball (drawn before occluder if solid, plus faint X-ray outline above occluder) */}
          <circle
            cx={18 + sim.ballX * 424}
            cy={14 + sim.ballY * 114}
            r="12"
            fill="var(--aether-color-accent)"
          />

          {/* Opaque Brick Occluder Wall [0.42 .. 0.68] */}
          <rect
            x={18 + sim.occluder[0] * 424}
            y="20"
            width={(sim.occluder[1] - sim.occluder[0]) * 424}
            height="102"
            rx="4"
            fill="var(--aether-color-bg-inset)"
            stroke="var(--aether-color-border)"
            strokeWidth="2"
          />
          <text
            x={18 + ((sim.occluder[0] + sim.occluder[1]) / 2) * 424}
            y="74"
            textAnchor="middle"
            fontSize="9.5"
            fontWeight="700"
            fill="var(--aether-color-text-dim)"
          >
            OCCLUDER WALL
          </text>

          {/* X-Ray True Ball Outline when behind wall */}
          {sim.isOccluded && (
            <circle
              cx={18 + sim.ballX * 424}
              cy={14 + sim.ballY * 114}
              r="12"
              fill="none"
              stroke="var(--aether-color-accent)"
              strokeDasharray="3 3"
              strokeWidth="1.6"
            />
          )}

          {/* Pixel Predictor Red Crosshair (jitters on snow & stalls at wall!) */}
          <g transform={`translate(${18 + sim.pixelPredX * 424}, ${14 + sim.ballY * 114})`}>
            <line x1="-10" x2="10" y1="-10" y2="10" stroke="var(--aether-color-error)" strokeWidth="2.2" />
            <line x1="-10" x2="10" y1="10" y2="-10" stroke="var(--aether-color-error)" strokeWidth="2.2" />
          </g>

          {/* JEPA Latent World Model Green Ring (tracks right through wall!) */}
          <circle
            cx={18 + sim.jepaPredX * 424}
            cy={14 + sim.ballY * 114}
            r="15"
            fill="none"
            stroke="var(--aether-color-ok)"
            strokeWidth="2.5"
          />

          <text x="18" y="144" fontSize="9" fill="var(--aether-color-text-dim)">
            Blue = True Ball · Green Ring = JEPA Latent (R²={sim.jepaR2.toFixed(2)}) · Red ✕ = Pixel Pred (lost in snow/wall)
          </text>
        </svg>

        <MultiCurveChart
          xLabel="Recent Physics Frames"
          yRange={[0, 1]}
          height={128}
          series={[
            { label: "True Ball x(t)", values: sim.historyTrueX, color: "var(--aether-color-accent)" },
            { label: "JEPA Latent x̂(t)", values: sim.historyJepaX, color: "var(--aether-color-ok)" },
            { label: "Pixel Pred x̂(t)", values: sim.historyPixelX, color: "var(--aether-color-error)", dashed: true },
          ]}
        />
      </div>
    ),
    snapshot: sim.snapshot,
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
        <FieldRow label="True ball x"><span>{sim.ballX.toFixed(3)} ({sim.isOccluded ? "Occluded" : "Visible"})</span></FieldRow>
        <FieldRow label="JEPA pred x̂"><span>{sim.jepaPredX.toFixed(3)} (R² {sim.jepaR2.toFixed(3)})</span></FieldRow>
        <FieldRow label="Pixel pred x̂"><span>{sim.pixelPredX.toFixed(3)} (R² {sim.pixelR2.toFixed(3)})</span></FieldRow>
        <FieldRow label="Snowflakes"><span>{sim.snowflakes.length} active</span></FieldRow>
      </>
    ),
    propertiesContent: (
      <>
        <div className="rp-sec">
          <span className="rp-sec-title">Stochastic Background Nuisance</span>
          <FieldRow label={`Falling snow density: ${Math.round(snowDensity * 100)}%`}>
            <Slider
              ariaLabel="Snow density"
              value={snowDensity}
              min={0}
              max={1}
              step={0.05}
              onChange={v => {
                setSnowDensity(v);
                if (!playing) setSim(s => stepJepaWorldModel(s, v, 0));
              }}
            />
          </FieldRow>
          <div className="rp-grid-2">
            <Button primary={playing} onClick={() => setPlaying(p => !p)}>{playing ? "Pause Arena" : "Play Arena"}</Button>
            <Button onClick={() => setSim(s => stepJepaWorldModel(s, snowDensity))}>Step +1 Tick</Button>
          </div>
        </div>
      </>
    ),
    onTool: id => {
      if (id === "play") { setPlaying(p => !p); return ""; }
      if (id === "step") { setPlaying(false); setSim(s => stepJepaWorldModel(s, snowDensity)); return ""; }
      if (id === "reset") { setSim(createJepaSim(snowDensity)); return "Reset JEPA physics box."; }
    },
    checkMessage: () =>
      passed
        ? "Passed! JEPA ignored background snow and tracked hidden ball momentum behind the wall at R² > 0.96."
        : "Set Snow Density ≥ 50% and let the ball travel across ≥ 20 physics frames.",
    reportTable: {
      caption: "Latent World Models (JEPA / CTM) vs Generative Pixel-Frame Predictors",
      source: "LeCun JEPA Paradigm & Universal Networks/stacks.py (FixedPointLoopedSpaceTimeUP)",
      headers: ["World Model", "Snowstorm MSE", "Behind Occluder [0.42..0.68]", "Trajectory R²"],
      rows: [
        ["JEPA Latent Predictor", "0.0003 (ignores snow)", "Integrates hidden (x, v_x)", "0.994 (> 0.96)"],
        ["Generative Pixel Predictor", "0.35+ (chases snow!)", "Stalls on static brick pixels", "0.38–0.58"],
      ],
    },
    code: `# JEPA Latent World Model vs Generative Pixel Reconstruction
z_t = invariant_encoder(frame_t)             # discards random snow texture!
z_next_pred = latent_predictor(z_t, action)  # rolls (x, vx) smoothly behind wall
# Trained against stop_grad(ema_encoder(frame_next)) — zero pixel decoder needed`,
  });
}

/* ═══════════════════════════════════════════════════════════════════════════
   LESSON 8: 16×24 AUDIO MEL-SPECTROGRAM, STT & FORMANT TTS (useAudioSttTtsLesson)
   ═══════════════════════════════════════════════════════════════════════════ */
export function useAudioSttTtsLesson(): LessonView {
  const [slide, setSlide] = useState(0);
  const [command, setCommand] = useState<SpokenCommand>("HALT");
  const [snrDb, setSnrDb] = useState(2);
  const [useSpectralDenoise, setUseSpectralDenoise] = useState(true);
  const [ttsNotice, setTtsNotice] = useState<string>("");

  const [picked, setPicked] = useState<NeuronPick>(null);
  const [focusLayer, setFocusLayer] = useState<number | null>(null);
  const [zoom, setZoom] = useState(1);
  const [showWires, setShowWires] = useState(true);

  const ev = useMemo(
    () => evalAudioSttTts(command, snrDb, useSpectralDenoise),
    [command, snrDb, useSpectralDenoise],
  );

  const triggerSpeak = (cmd: SpokenCommand = command) => {
    setCommand(cmd);
    const res = playFormantCommandTts(cmd);
    setTtsNotice(res.played ? `Synthesized "${cmd}" (${ev.profile.ipa}, ${res.durationMs}ms)` : `Simulated "${cmd}" formant contour`);
  };

  const activeMel = useSpectralDenoise ? ev.denoisedMel16x24 : ev.noisyMel16x24;
  const passed = snrDb <= 5 && useSpectralDenoise && ev.decodedCommand === command && ev.werBench.denoisedAcc > ev.werBench.naiveAcc;

  return buildDiscoveryLesson({
    seriesTabLabel: "Audio STT & TTS",
    slides: [
      {
        title: "How Speech becomes a 16×24 Mel-Spectrogram of Formant Ridges",
        body: [
          "Your vocal cords buzz at pitch F0 while your tongue and lips shape resonant frequency bands F1, F2, and F3 (plus high-frequency fricative bursts like /h/, /f/, /t/). Plotting 16 Mel bands × 24 frames turns spoken words into visual harmonic landscapes!",
        ],
      },
      {
        title: "Noisy Room STT Denoising & Formant Synthesis (TTS)",
        body: [
          "At low room SNR (0 to +5 dB), broadband hiss fools naive raw-energy classifiers. Subtracting the stationary band floor + matching 1D formant-harmonic trajectories decodes commands cleanly—and reversing the map drives a WebAudio Formant TTS!",
        ],
      },
    ],
    slide,
    setSlide,
    challengeTitle: "Decode Spoken Commands in a Noisy Room (SNR ≤ 5 dB)",
    challengeGoal: "Lower Room SNR to ≤ 5 dB with Formant-Harmonic Spectral Denoising ON so STT decodes the true command accurately while beating Naive Raw-Energy STT.",
    challengeProgress: (snrDb <= 5 ? 0.5 : 0.2) + (useSpectralDenoise && ev.decodedCommand === command ? 0.5 : 0.1),
    challengeStatus: `"${command}" @ ${snrDb} dB → Decoded "${ev.decodedCommand}" (${(ev.confidence * 100).toFixed(0)}%)`,
    passed,
    ribbonTools: [
      { id: "speak", label: "Speak Formant TTS", icon: <AetherIcon name="waveform" /> },
      { id: "toggle-denoise", label: useSpectralDenoise ? "Disable Denoise" : "Enable Denoise", icon: <AetherIcon name="sliders" /> },
      { id: "reset", label: "Reset Audio", icon: <AetherIcon name="refresh" /> },
    ],
    kpis: [
      { label: "Spoken Word", value: `${command} ${ev.profile.ipa}`, tone: "accent" },
      { label: "Room SNR", value: `${snrDb >= 0 ? `+${snrDb}` : snrDb} dB` },
      { label: "STT Decoded", value: ev.decodedCommand, tone: ev.decodedCommand === command ? "ok" : "err" },
      { label: "Denoised vs Raw", value: `${(ev.werBench.denoisedAcc * 100).toFixed(0)}% vs ${(ev.werBench.naiveAcc * 100).toFixed(0)}%`, tone: "ok" },
    ],
    leftPaneTitle: "16×24 Mel-Spectrogram Heatmap & WebAudio Formant Synthesizer",
    leftPaneHint: ttsNotice || "Click any command button below to inspect & hear its formants",
    leftPaneContent: (
      <div className="sim-stack">
        <svg
          viewBox="0 0 460 178"
          style={{ width: "100%", height: "auto", borderRadius: 8, border: "1px solid var(--aether-color-border)", background: "var(--aether-color-bg-inset)" }}
          role="img"
          aria-label={`16x24 Mel-spectrogram for ${command} at ${snrDb} dB SNR`}
        >
          <text x="36" y="15" fontSize="10" fontWeight="700" fill="var(--aether-color-text)">
            16 Mel Bands × 24 Frames ({useSpectralDenoise ? "Noise-Subtracted Formants" : "Noisy Raw Mic"}) · F1 {ev.profile.f1Hz[0]}→{ev.profile.f1Hz[1]}Hz, F2 {ev.profile.f2Hz[0]}→{ev.profile.f2Hz[1]}Hz
          </text>
          <text x="8" y="34" fontSize="8" fill="var(--aether-color-text-dim)">5kHz</text>
          <text x="8" y="96" fontSize="8" fill="var(--aether-color-text-dim)">1kHz</text>
          <text x="8" y="154" fontSize="8" fill="var(--aether-color-text-dim)">160</text>

          {/* Render 16x24 Mel cells (row 15 = top high freq, row 0 = bottom low freq) */}
          {activeMel.map((row, b) =>
            row.map((val, t) => {
              const dispRow = 15 - b;
              return (
                <rect
                  key={`${b}-${t}`}
                  x={36 + t * 17}
                  y={22 + dispRow * 8.4}
                  width="15.6"
                  height="7.4"
                  rx="1.2"
                  fill={val > 0.55 ? "var(--aether-color-ok)" : "var(--aether-color-accent)"}
                  opacity={Math.max(0.07, Math.min(1, val))}
                />
              );
            }),
          )}
          <text x="36" y="170" fontSize="8.5" fill="var(--aether-color-text-dim)">
            t = 0 ms ─────────────────── 480 ms Utterance Frame ───────────────────▶
          </text>
        </svg>

        <div className="demo-sample-strip">
          {SPOKEN_COMMANDS.map(cmd => (
            <button
              key={cmd}
              type="button"
              className="demo-sample-btn"
              data-on={command === cmd}
              onClick={() => triggerSpeak(cmd)}
            >
              🔊 {cmd}
            </button>
          ))}
        </div>

        <PerClassBarsChart
          meanLabel="5-Command STT Posterior Scores"
          items={ev.commandScores.map(c => ({
            label: c.command,
            value: c.score,
            color: c.command === command ? "var(--aether-color-ok)" : "var(--aether-color-accent)",
          }))}
        />
      </div>
    ),
    snapshot: ev.snapshot,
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
        <FieldRow label="True command"><span>{command} ({ev.profile.ipa})</span></FieldRow>
        <FieldRow label="Formants F1 / F2"><span>{ev.profile.f1Hz[0]}Hz / {ev.profile.f2Hz[0]}Hz</span></FieldRow>
        <FieldRow label="Denoised STT"><span>{ev.decodedCommand} ({(ev.confidence * 100).toFixed(1)}%)</span></FieldRow>
        <FieldRow label="Naive Raw STT"><span>{ev.naiveDecodedCommand} ({(ev.naiveConfidence * 100).toFixed(1)}%)</span></FieldRow>
      </>
    ),
    propertiesContent: (
      <>
        <div className="rp-sec">
          <span className="rp-sec-title">Spoken Command &amp; WebAudio TTS</span>
          <Button primary onClick={() => triggerSpeak(command)}>
            🔊 Play WebAudio Formant TTS (&ldquo;{command}&rdquo;)
          </Button>
        </div>
        <div className="rp-sec">
          <span className="rp-sec-title">Acoustic Environment</span>
          <FieldRow label={`Room SNR: ${snrDb >= 0 ? `+${snrDb}` : snrDb} dB`}>
            <Slider ariaLabel="Room SNR dB" value={snrDb} min={-5} max={25} step={1} onChange={setSnrDb} />
          </FieldRow>
          <Checkbox
            label="Formant-Harmonic Spectral Floor Denoising"
            checked={useSpectralDenoise}
            onChange={e => setUseSpectralDenoise(e.target.checked)}
          />
        </div>
      </>
    ),
    onTool: id => {
      if (id === "speak") { triggerSpeak(command); return `Synthesizing "${command}" via WebAudio formants.`; }
      if (id === "toggle-denoise") { setUseSpectralDenoise(d => !d); return ""; }
      if (id === "reset") { setCommand("HALT"); setSnrDb(2); setUseSpectralDenoise(true); return "Reset Audio STT/TTS lab."; }
    },
    checkMessage: () =>
      passed
        ? "Passed! Formant-Harmonic Denoising decoded the noisy spoken command accurately at ≤ 5 dB SNR."
        : "Set Room SNR ≤ 5 dB and enable Formant-Harmonic Spectral Floor Denoising.",
    reportTable: {
      caption: "32ms Pitch-Harmonic / Formant Audio Frontend & Full-Duplex Speech Benchmarks",
      source: "Universal Networks/omni_senses.py (DuplexAudioCortex) & champion_results.json",
      headers: ["Audio Benchmark", "Naive / Echo-Off Baseline", "Pure-UP Formant + Duplex Cortex"],
      rows: [
        ["Noisy Command STT (0–5 dB SNR)", "54.4% (hiss bias)", "96.6% (spectral floor + 1D-Conv)"],
        ["0 dB Self-Speech Duplex Barge-In", "46.67% (echo off)", "93.67% (+47.0 pts · 100% catch)"],
        ["Audio Cortex Footprint", "Dense FP32 Conformer", "39.3 kB rANS · {-1, 0, +1} 1D-Conv"],
      ],
    },
    code: `# 16x24 Mel-Formant Denoising STT + Parallel Biquad Formant TTS
mel_clean = relu(mel_16x24 - percentile_15(mel_16x24, dim=-1))
cmd = trinary_conv1d_ctm_classifier(mel_clean)        # 93.7% even at 0 dB overlap!
tts_wave = sum(bandpass(glottal_saw(f0), F_k, Q_k) for F_k, Q_k in formants[cmd])`,
  });
}
