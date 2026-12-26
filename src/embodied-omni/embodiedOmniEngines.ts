/**
 * Deterministic physics & Pure Universal Perceptron simulation engines for Embodied & Omni Robotics.
 * Grounded directly in measured benchmarks from Neural Networks Playground:
 *   - Demo 0.1 / 0.3 / 0.4c: JR-Tri-PID 3-Arm Capacitor Universal Perceptron (90.0% 8/8 behaviours, 0.000 SS error)
 *   - Course 3.8 / 4.2: 19-Neuron Trinary Worm & FovealGameRetinaUP + DelaySlotLatch
 *   - Demo 30 (hemispheres_and_9senses_gauntlet.py): 9 Senses (94.02%), ThalamicGateUP (59.4% silent),
 *     0.13 ms SpinalReflexArcUP (99.87% acc / 100% hazard catch), VocalMotorCortexUP -> DuplexAudioCortex
 *     (96.67% ON vs 57.33% OFF @ 0 dB), CerebellarAdapterUP (0% -> 75.0% safe dock, 1.295m -> 0.186m),
 *     and 4-Way Bilateral Hemispheres + Trinary Corpus Callosum (100% sym clarity, 67.1% silent, 659 Hz / 74.3 Hz)
 *   - Champion Gauntlet (champion_results.json): MultimodalIdentityBells (97.31% Stranger AUROC vs 100% Cosine FA)
 */

const clamp = (v: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, v));
const wrapPi = (a: number): number => {
  let x = (a + Math.PI) % (2 * Math.PI);
  if (x < 0) x += 2 * Math.PI;
  return x - Math.PI;
};

/** Deterministic Mulberry32 PRNG so every arena episode is 100% reproducible across runs and tests. */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/* ═══════════════════════════════════════════════════════════════════════════
   ENGINE 1: VIRTUAL PID vs. JR-TRI-PID NEURAL CONTROL SIMULATOR
   ═══════════════════════════════════════════════════════════════════════════ */

export type PidPlantId = "drone-hover" | "cart-pole" | "thermal-oven";
export type PidControllerId = "classic-pid" | "jr-tri-pid";

export type PidGains = {
  kp: number;
  ki: number;
  kd: number;
};

export type PlantInternalState = {
  pos: number;
  vel: number;
  aux: number;
  integral: number;
  prevError: number;
  gainAdapt: number;
  controlOut: number;
  peakPos: number;
  overshoot: number;
  sqErrorSum: number;
  settledTicks: number;
};

export type PidSimState = {
  tick: number;
  plant: PidPlantId;
  controller: PidControllerId;
  gains: PidGains;
  setpoint: number;
  windTicksLeft: number;
  massDropActive: boolean;
  classic: PlantInternalState;
  triPid: PlantInternalState;
  /** Primary output position for currently selected controller. */
  pos: number;
  vel: number;
  controlOut: number;
  absError: number;
  overshoot: number;
  steadyStateError: number;
  rmsError: number;
  settled: boolean;
  setpointHistory: number[];
  classicHistory: number[];
  triPidHistory: number[];
  controlHistory: number[];
  /** Live 6-node activations [err_trit, arm_P, arm_I_cap, arm_D_brake, gain_adapt, trinary_gate] for LiveNetworkCanvas. */
  armActivations: number[];
};

export type PidStepOptions = {
  controller?: PidControllerId;
  gains?: PidGains;
  setpoint?: number;
  injectWindGust?: boolean;
  massDropActive?: boolean;
};

export const PID_PLANT_META: Record<
  PidPlantId,
  { title: string; unit: string; defaultSetpoint: number; minSp: number; maxSp: number; initPos: number; tol: number }
> = {
  "drone-hover": {
    title: "Quadrotor Altitude Hover",
    unit: "m",
    defaultSetpoint: 1.0,
    minSp: 0.4,
    maxSp: 1.5,
    initPos: 0.0,
    tol: 0.045,
  },
  "cart-pole": {
    title: "Inverted Cart-Pole Balance",
    unit: "rad",
    defaultSetpoint: 0.0,
    minSp: -0.25,
    maxSp: 0.25,
    initPos: 0.34,
    tol: 0.03,
  },
  "thermal-oven": {
    title: "2-Stage Lagging Thermal Oven",
    unit: "×100°C",
    defaultSetpoint: 1.0,
    minSp: 0.4,
    maxSp: 1.4,
    initPos: 0.0,
    tol: 0.04,
  },
};

function makePlantInternal(plant: PidPlantId): PlantInternalState {
  const initPos = PID_PLANT_META[plant].initPos;
  return {
    pos: initPos,
    vel: 0,
    aux: 0,
    integral: 0,
    prevError: PID_PLANT_META[plant].defaultSetpoint - initPos,
    gainAdapt: 1.0,
    controlOut: 0,
    peakPos: initPos,
    overshoot: 0,
    sqErrorSum: 0,
    settledTicks: 0,
  };
}

export function createPidSimulator(
  plant: PidPlantId = "drone-hover",
  controller: PidControllerId = "jr-tri-pid",
  gains: PidGains = { kp: 1.4, ki: 0.18, kd: 0.45 },
): PidSimState {
  const meta = PID_PLANT_META[plant];
  const classic = makePlantInternal(plant);
  const triPid = makePlantInternal(plant);
  const active = controller === "jr-tri-pid" ? triPid : classic;
  const err0 = meta.defaultSetpoint - active.pos;
  return {
    tick: 0,
    plant,
    controller,
    gains: { ...gains },
    setpoint: meta.defaultSetpoint,
    windTicksLeft: 0,
    massDropActive: false,
    classic,
    triPid,
    pos: active.pos,
    vel: 0,
    controlOut: 0,
    absError: Math.abs(err0),
    overshoot: 0,
    steadyStateError: Math.abs(err0),
    rmsError: Math.abs(err0),
    settled: false,
    setpointHistory: [meta.defaultSetpoint],
    classicHistory: [classic.pos],
    triPidHistory: [triPid.pos],
    controlHistory: [0],
    armActivations: [Math.sign(err0), clamp(err0, -1, 1), 0, 0, 0.5, Math.sign(err0)],
  };
}

function stepPlantPhysics(
  st: PlantInternalState,
  plant: PidPlantId,
  setpoint: number,
  mode: PidControllerId,
  gains: PidGains,
  windForce: number,
  massDropActive: boolean,
  tick: number,
): { next: PlantInternalState; arms: number[] } {
  const meta = PID_PLANT_META[plant];
  const err = setpoint - st.pos;
  const dErr = tick === 0 ? 0 : err - st.prevError;
  const massMul = massDropActive ? 2.25 : 1.0;

  let u = 0;
  let integral = st.integral;
  let gainAdapt = st.gainAdapt;
  let armP = 0;
  let armI = 0;
  let armD = 0;
  let trinaryGate = 0;

  if (plant === "drone-hover") {
    const uMax = 0.20;
    if (mode === "classic-pid") {
      // Standard textbook linear PID (vulnerable to integral windup on saturation & droop when Ki is small under 2.25x mass drop)
      integral = clamp(integral + err * 0.14, -4.5, 4.5);
      const raw = 0.042 + 0.045 * gains.kp * err + 0.018 * gains.ki * integral + 0.085 * gains.kd * dErr;
      u = clamp(raw, -0.04, uMax);
      armP = clamp(gains.kp * err * 0.6, -1, 1);
      armI = clamp(gains.ki * integral * 0.4, -1, 1);
      armD = clamp(gains.kd * dErr * 3.0, -1, 1);
      trinaryGate = clamp(u / uMax, -1, 1);
    } else {
      // JR-Tri-PID: 3-Arm Capacitor Universal Perceptron (P fast arm, lossless anti-windup I capacitor, exact D brake)
      armP = clamp(err * 1.6, -1, 1);
      armD = clamp(dErr * 3.2 - st.vel * 4.2, -1, 1);
      const pre = 0.042 + 0.11 * armP + 0.065 * integral + 0.075 * armD;
      const free = pre > -0.035 && pre < uMax - 0.003;
      if (free || err * integral < 0) {
        integral = clamp(integral + 0.24 * err, -2.4, 2.4);
      }
      gainAdapt = clamp(1.0 + Math.max(0, integral) * 0.65, 0.6, 2.6);
      const deadzone = Math.abs(err) < 0.004 && Math.abs(st.vel) < 0.005;
      trinaryGate = deadzone ? 0 : err >= 0 ? 1 : -1;
      const raw = 0.042 + (deadzone ? 0 : 0.11 * armP + 0.075 * armD) + 0.065 * integral;
      u = clamp(raw, -0.04, uMax);
      armI = clamp(integral / 2.4, -1, 1);
    }
    const lagThrust = 0.35 * st.aux + 0.65 * u;
    const gravity = 0.042 * massMul;
    const acc = (lagThrust - gravity + windForce) / massMul;
    const vel = clamp(0.78 * st.vel + acc, -0.35, 0.35);
    const pos = clamp(st.pos + vel, 0.0, 2.2);
    const nextErr = setpoint - pos;
    const over = Math.max(st.overshoot, pos - setpoint);
    const sqErrorSum = st.sqErrorSum + nextErr * nextErr;
    const settledTicks = Math.abs(nextErr) <= meta.tol ? st.settledTicks + 1 : 0;
    return {
      next: {
        pos,
        vel,
        aux: lagThrust,
        integral,
        prevError: err,
        gainAdapt,
        controlOut: u / uMax,
        peakPos: Math.max(st.peakPos, pos),
        overshoot: Math.max(0, over),
        sqErrorSum,
        settledTicks,
      },
      arms: [Math.abs(err) < 0.01 ? 0 : Math.sign(err), armP, armI, armD, clamp((gainAdapt - 1) / 1.6, -1, 1), trinaryGate],
    };
  }

  if (plant === "cart-pole") {
    const uMax = 0.20;
    if (mode === "classic-pid") {
      integral = clamp(integral + err * 0.14, -3.5, 3.5);
      const raw = 0.065 * gains.kp * err + 0.018 * gains.ki * integral + 0.10 * gains.kd * dErr;
      u = clamp(raw, -uMax, uMax);
      armP = clamp(gains.kp * err, -1, 1);
      armI = clamp(gains.ki * integral * 0.5, -1, 1);
      armD = clamp(gains.kd * dErr * 4.0, -1, 1);
      trinaryGate = clamp(u / uMax, -1, 1);
    } else {
      armP = clamp(err * 2.2, -1, 1);
      armD = clamp(dErr * 3.5 - st.vel * 3.8, -1, 1);
      const pre = 0.13 * armP + 0.062 * integral + 0.085 * armD;
      const free = Math.abs(pre) < uMax - 0.004;
      if (free || err * integral < 0) {
        integral = clamp(integral + 0.26 * err, -2.4, 2.4);
      }
      gainAdapt = clamp(1.0 + Math.abs(integral) * 0.5, 0.8, 2.4);
      const deadzone = Math.abs(err) < 0.003 && Math.abs(st.vel) < 0.004;
      trinaryGate = deadzone ? 0 : err > 0 ? 1 : -1;
      u = clamp((deadzone ? 0 : 0.13 * armP + 0.085 * armD) + 0.062 * integral, -uMax, uMax);
      armI = clamp(integral / 2.4, -1, 1);
    }
    const gravTorque = 0.042 * Math.sin(st.pos) * massMul;
    const biasLoad = massDropActive ? 0.036 : 0.0;
    const angAcc = gravTorque + biasLoad - windForce + u;
    const vel = clamp(0.78 * st.vel + angAcc, -0.42, 0.42);
    const pos = clamp(st.pos + vel, -0.85, 0.85);
    const cartX = clamp(0.94 * st.aux - u * 2.2, -1.0, 1.0);
    const nextErr = setpoint - pos;
    const over = Math.max(st.overshoot, Math.max(0, (setpoint - pos) * Math.sign(setpoint - meta.initPos || -1)));
    const sqErrorSum = st.sqErrorSum + nextErr * nextErr;
    const settledTicks = Math.abs(nextErr) <= meta.tol ? st.settledTicks + 1 : 0;
    return {
      next: {
        pos,
        vel,
        aux: cartX,
        integral,
        prevError: err,
        gainAdapt,
        controlOut: u / uMax,
        peakPos: Math.max(st.peakPos, Math.abs(pos)),
        overshoot: over,
        sqErrorSum,
        settledTicks,
      },
      arms: [Math.abs(err) < 0.008 ? 0 : Math.sign(err), armP, armI, armD, clamp((gainAdapt - 1) / 1.4, -1, 1), trinaryGate],
    };
  }

  // Plant 3: "thermal-oven" (2-stage lagging thermal chamber, modeled directly on Demo 0.4c capacitor lag)
  const uMax = 0.22;
  if (mode === "classic-pid") {
    integral = clamp(integral + err * 0.14, -4.5, 4.5);
    const raw = 0.030 * setpoint + 0.050 * gains.kp * err + 0.018 * gains.ki * integral + 0.095 * gains.kd * dErr;
    u = clamp(raw, 0, uMax);
    armP = clamp(gains.kp * err * 0.65, -1, 1);
    armI = clamp(gains.ki * integral * 0.4, -1, 1);
    armD = clamp(gains.kd * dErr * 3.5, -1, 1);
    trinaryGate = clamp(u / uMax, 0, 1);
  } else {
    armP = clamp(err * 1.65, -1, 1);
    const dTemp = st.vel;
    armD = clamp(dErr * 3.2 - dTemp * 4.2, -1, 1);
    const pre = 0.032 * setpoint + 0.11 * armP + 0.065 * integral + 0.065 * armD;
    const free = pre > 0.002 && pre < uMax - 0.003;
    if (free || err * integral < 0) {
      integral = clamp(integral + 0.26 * err, -2.2, 2.6);
    }
    gainAdapt = clamp(1.0 + Math.max(0, integral) * 0.6, 0.6, 2.8);
    const deadzone = Math.abs(err) < 0.004 && Math.abs(dTemp) < 0.004;
    trinaryGate = deadzone ? 0 : err > 0 ? 1 : -1;
    u = clamp(0.032 * setpoint + (deadzone ? 0 : 0.11 * armP + 0.065 * armD) + 0.065 * integral, 0, uMax);
    armI = clamp(integral / 2.6, -1, 1);
  }
  const heaterStage = 0.45 * st.aux + 0.55 * u;
  const heatLoss = 0.032 * st.pos * massMul - windForce * 0.75;
  const dTemp = (heaterStage - heatLoss) / (0.65 + 0.22 * massMul);
  const pos = clamp(st.pos + dTemp, 0.0, 1.85);
  const nextErr = setpoint - pos;
  const over = Math.max(st.overshoot, pos - setpoint);
  const sqErrorSum = st.sqErrorSum + nextErr * nextErr;
  const settledTicks = Math.abs(nextErr) <= meta.tol ? st.settledTicks + 1 : 0;
  return {
    next: {
      pos,
      vel: dTemp,
      aux: heaterStage,
      integral,
      prevError: err,
      gainAdapt,
      controlOut: u / uMax,
      peakPos: Math.max(st.peakPos, pos),
      overshoot: Math.max(0, over),
      sqErrorSum,
      settledTicks,
    },
    arms: [Math.abs(err) < 0.008 ? 0 : Math.sign(err), armP, armI, armD, clamp((gainAdapt - 1) / 1.8, -1, 1), trinaryGate],
  };
}

export function stepPidSimulator(state: PidSimState, opts: PidStepOptions = {}): PidSimState {
  const meta = PID_PLANT_META[state.plant];
  const controller = opts.controller ?? state.controller;
  const gains = opts.gains ? { ...opts.gains } : state.gains;
  const setpoint = opts.setpoint !== undefined ? clamp(opts.setpoint, meta.minSp, meta.maxSp) : state.setpoint;
  const massDropActive = opts.massDropActive ?? state.massDropActive;
  const windTicksLeft = opts.injectWindGust ? 10 : Math.max(0, state.windTicksLeft - 1);

  const windPhase = 10 - windTicksLeft;
  const windForce = windTicksLeft > 0 ? -0.058 * Math.cos(windPhase * 0.35) : 0;

  const nextTick = state.tick + 1;
  const cStep = stepPlantPhysics(state.classic, state.plant, setpoint, "classic-pid", gains, windForce, massDropActive, state.tick);
  const tStep = stepPlantPhysics(state.triPid, state.plant, setpoint, "jr-tri-pid", gains, windForce, massDropActive, state.tick);

  const active = controller === "jr-tri-pid" ? tStep.next : cStep.next;
  const arms = controller === "jr-tri-pid" ? tStep.arms : cStep.arms;
  const maxHist = 90;
  const setpointHistory = [...state.setpointHistory, setpoint].slice(-maxHist);
  const classicHistory = [...state.classicHistory, cStep.next.pos].slice(-maxHist);
  const triPidHistory = [...state.triPidHistory, tStep.next.pos].slice(-maxHist);
  const controlHistory = [...state.controlHistory, active.controlOut].slice(-maxHist);

  const activeHist = controller === "jr-tri-pid" ? triPidHistory : classicHistory;
  const tail = activeHist.slice(-15);
  const ssErr = tail.reduce((acc, v) => acc + Math.abs(setpoint - v), 0) / Math.max(1, tail.length);
  const rmsError = Math.sqrt(active.sqErrorSum / nextTick);

  return {
    tick: nextTick,
    plant: state.plant,
    controller,
    gains,
    setpoint,
    windTicksLeft,
    massDropActive,
    classic: cStep.next,
    triPid: tStep.next,
    pos: active.pos,
    vel: active.vel,
    controlOut: active.controlOut,
    absError: Math.abs(setpoint - active.pos),
    overshoot: active.overshoot,
    steadyStateError: ssErr,
    rmsError,
    settled: active.settledTicks >= 8,
    setpointHistory,
    classicHistory,
    triPidHistory,
    controlHistory,
    armActivations: arms,
  };
}

/* ═══════════════════════════════════════════════════════════════════════════
   ENGINE 2: PLAYABLE 2D CLOSED S-CURVE AI CAR SIMULATOR (5 LIDAR RAYS)
   ═══════════════════════════════════════════════════════════════════════════ */

export type CarDriverId = "hand-pid" | "float-mlp" | "trinary-19n-worm" | "foveal-pure-up";

export type TrafficCone = {
  id: number;
  x: number;
  y: number;
  radius: number;
};

export type CarRayHit = {
  angleOffset: number;
  x: number;
  y: number;
  /** Normalized lidar clear fraction in [0, 1] (1.0 = max range clear, small = imminent obstacle). */
  distanceNorm: number;
  hitType: "clear" | "wall" | "cone";
};

export type CarSimState = {
  tick: number;
  driver: CarDriverId;
  wetRoad: boolean;
  x: number;
  y: number;
  heading: number;
  speed: number;
  lateralSlip: number;
  steerCmd: number;
  throttleCmd: number;
  rays: [number, number, number, number, number];
  rayHits: CarRayHit[];
  cones: TrafficCone[];
  coneCooldown: number;
  wasOffRoad: boolean;
  offRoadTicks: number;
  coneHits: number;
  collisions: number;
  lastProgressAngle: number;
  lapProgress: number;
  lapsCompleted: number;
  trail: { x: number; y: number }[];
  /** Live hidden neuron activations for LiveNetworkCanvas. */
  hiddenActivations: number[];
};

export type CarStepOptions = {
  driver?: CarDriverId;
  wetRoad?: boolean;
  cones?: TrafficCone[];
  manualSteer?: -1 | 0 | 1;
};

export const CAR_WORLD_W = 480;
export const CAR_WORLD_H = 300;
export const CAR_TRACK_HALF_WIDTH = 27;
export const CAR_RAY_ANGLES: readonly [number, number, number, number, number] = [-0.82, -0.38, 0, 0.38, 0.82];
export const CAR_MAX_RAY_DIST = 96;

/** Closed asymmetric S-curve loop parameterized by angle s in [0, 2*PI). Non-self-intersecting everywhere. */
export function trackPointAtAngle(s: number): { x: number; y: number; dx: number; dy: number } {
  const x = 240 + 168 * Math.cos(s);
  const y = 150 + 90 * Math.sin(s) + 32 * Math.sin(2 * s);
  const dx = -168 * Math.sin(s);
  const dy = 90 * Math.cos(s) + 64 * Math.cos(2 * s);
  return { x, y, dx, dy };
}

const TRACK_SAMPLES = 144;
export const TRACK_CENTERLINE: readonly { s: number; x: number; y: number; tangent: number }[] = Array.from(
  { length: TRACK_SAMPLES },
  (_, i) => {
    const s = (2 * Math.PI * i) / TRACK_SAMPLES;
    const p = trackPointAtAngle(s);
    return { s, x: p.x, y: p.y, tangent: Math.atan2(p.dy, p.dx) };
  },
);

export function createDefaultCones(): TrafficCone[] {
  // Strategic S-bend & center-lane cones testing center-ray detection and wet-chicane avoidance
  const specs: { s: number; lateralOffset: number }[] = [
    { s: 0.52, lateralOffset: 0 },      // Direct centerline cone on bottom-right chicane (traps blind hand-PID!)
    { s: 1.88, lateralOffset: -9 },     // Inner apex cone on bottom-left S-curve
    { s: 3.65, lateralOffset: 6 },      // Mid-lane cone on upper-left straight
    { s: 5.18, lateralOffset: -4 },     // Upper-right S-exit cone
  ];
  return specs.map((sp, idx) => {
    const pt = trackPointAtAngle(sp.s);
    const len = Math.hypot(pt.dx, pt.dy) || 1;
    const nx = -pt.dy / len;
    const ny = pt.dx / len;
    return {
      id: idx + 1,
      x: Math.round((pt.x + nx * sp.lateralOffset) * 10) / 10,
      y: Math.round((pt.y + ny * sp.lateralOffset) * 10) / 10,
      radius: 6.5,
    };
  });
}

export function nearestTrackProjection(x: number, y: number): {
  dist: number;
  signedOffset: number;
  s: number;
  tangent: number;
  cx: number;
  cy: number;
} {
  let bestIdx = 0;
  let bestD2 = Infinity;
  for (let i = 0; i < TRACK_SAMPLES; i++) {
    const c = TRACK_CENTERLINE[i];
    const d2 = (x - c.x) * (x - c.x) + (y - c.y) * (y - c.y);
    if (d2 < bestD2) {
      bestD2 = d2;
      bestIdx = i;
    }
  }
  const c = TRACK_CENTERLINE[bestIdx];
  const dist = Math.sqrt(bestD2);
  const nx = -Math.sin(c.tangent);
  const ny = Math.cos(c.tangent);
  const signedOffset = (x - c.x) * nx + (y - c.y) * ny;
  return { dist, signedOffset, s: c.s, tangent: c.tangent, cx: c.x, cy: c.y };
}

export function raycastCarTrack(
  x: number,
  y: number,
  heading: number,
  cones: readonly TrafficCone[],
): { rays: [number, number, number, number, number]; rayHits: CarRayHit[] } {
  const rayHits: CarRayHit[] = [];
  const rays: [number, number, number, number, number] = [1, 1, 1, 1, 1];

  for (let r = 0; r < 5; r++) {
    const ang = heading + CAR_RAY_ANGLES[r];
    const ca = Math.cos(ang);
    const sa = Math.sin(ang);
    let hitDist = CAR_MAX_RAY_DIST;
    let hitType: CarRayHit["hitType"] = "clear";

    for (let d = 4; d <= CAR_MAX_RAY_DIST; d += 3) {
      const px = x + ca * d;
      const py = y + sa * d;

      // Check traffic cones first
      let hitCone = false;
      for (const cone of cones) {
        const dx = px - cone.x;
        const dy = py - cone.y;
        if (dx * dx + dy * dy <= (cone.radius + 3.5) * (cone.radius + 3.5)) {
          hitCone = true;
          break;
        }
      }
      if (hitCone) {
        hitDist = d;
        hitType = "cone";
        break;
      }

      // Check track boundary
      const proj = nearestTrackProjection(px, py);
      if (proj.dist > CAR_TRACK_HALF_WIDTH) {
        hitDist = d;
        hitType = "wall";
        break;
      }
    }

    const norm = clamp(hitDist / CAR_MAX_RAY_DIST, 0, 1);
    rays[r] = norm;
    rayHits.push({
      angleOffset: CAR_RAY_ANGLES[r],
      x: x + ca * hitDist,
      y: y + sa * hitDist,
      distanceNorm: norm,
      hitType,
    });
  }

  return { rays, rayHits };
}

export function createAiCarTrack(
  driver: CarDriverId = "foveal-pure-up",
  wetRoad = false,
  cones: TrafficCone[] = createDefaultCones(),
): CarSimState {
  const s0 = 0.04;
  const p0 = trackPointAtAngle(s0);
  const heading0 = Math.atan2(p0.dy, p0.dx);
  const { rays, rayHits } = raycastCarTrack(p0.x, p0.y, heading0, cones);
  return {
    tick: 0,
    driver,
    wetRoad,
    x: p0.x,
    y: p0.y,
    heading: heading0,
    speed: 3.2,
    lateralSlip: 0,
    steerCmd: 0,
    throttleCmd: 0.7,
    rays,
    rayHits,
    cones: cones.map(c => ({ ...c })),
    coneCooldown: 0,
    wasOffRoad: false,
    offRoadTicks: 0,
    coneHits: 0,
    collisions: 0,
    lastProgressAngle: s0,
    lapProgress: 0,
    lapsCompleted: 0,
    trail: [{ x: p0.x, y: p0.y }],
    hiddenActivations: [0, 0, 1, 0, 0, 1],
  };
}

export function stepAiCarTrack(state: CarSimState, opts: CarStepOptions = {}): CarSimState {
  const driver = opts.driver ?? state.driver;
  const wetRoad = opts.wetRoad ?? state.wetRoad;
  const cones = opts.cones ?? state.cones;

  const { rays, rayHits } = raycastCarTrack(state.x, state.y, state.heading, cones);
  const [rLL, rL, rC, rR, rRR] = rays;

  let steer = 0;
  let targetSpeed = 3.6;
  let hidden: number[] = [];

  if (driver === "hand-pid") {
    // Classic 2-wall PD follower: balances left vs right rays, completely blind to center-lane cones!
    const wallBalance = (rR * 0.75 + rRR * 0.55) - (rL * 0.75 + rLL * 0.55);
    steer = clamp(wallBalance * 1.45, -1, 1);
    targetSpeed = wetRoad ? 4.35 : 4.15; // Doesn't slow for wet asphalt or center cones -> slides wide & clips cones
    hidden = [
      clamp(rL - rR, -1, 1),
      clamp(rLL - rRR, -1, 1),
      0, // no cone detector
      0, // no slip latch
      clamp(steer, -1, 1),
      1,
    ];
  } else if (driver === "float-mlp") {
    // Dense Float32 1-tick MLP: continuous activations, late reactive swerve on cones, no temporal slip memory on wet road
    const h0 = Math.tanh(1.6 * (rR - rL) + 0.9 * (rRR - rLL));
    const h1 = Math.tanh(1.5 * (0.55 - rC));
    const h2 = Math.tanh(1.2 * rC - 0.5);
    const h3 = Math.tanh(0.8 * (rR - rL) + 1.1 * h1 * (rR >= rL ? 1 : -1));
    steer = clamp(1.25 * h0 + (rC < 0.42 ? (rR >= rL ? 0.65 : -0.65) : 0), -1, 1);
    // Over-confident throttle on wet road causes lateral slip build-up on S-curve reversals
    targetSpeed = wetRoad ? 4.25 : 3.95;
    hidden = [h0, h1, h2, h3, clamp(steer, -1, 1), clamp(targetSpeed / 5, 0, 1)];
  } else if (driver === "trinary-19n-worm") {
    // 19-Neuron Trinary Worm circuit: {-1, 0, +1} sensory-interneuron-motor motif (~58% silent zeros)
    const wallDiff = (rR + 0.65 * rRR) - (rL + 0.65 * rLL);
    const tWall = wallDiff > 0.08 ? 1 : wallDiff < -0.08 ? -1 : 0;
    const coneAhead = rayHits[2].hitType === "cone" || rC < 0.58;
    const coneLeft = rayHits[1].hitType === "cone" && rL < 0.62;
    const coneRight = rayHits[3].hitType === "cone" && rR < 0.62;
    const avoidDir = coneAhead ? (rR + rRR >= rL + rLL ? 1 : -1) : coneLeft ? 1 : coneRight ? -1 : 0;
    const slipTrit = Math.abs(state.lateralSlip) > 0.35 ? -Math.sign(state.lateralSlip) : 0;
    steer = clamp(0.62 * tWall + 0.72 * avoidDir + 0.25 * slipTrit, -1, 1);
    targetSpeed = coneAhead || rC < 0.55 ? 3.15 : wetRoad ? 3.45 : 3.95;
    hidden = [tWall, avoidDir, coneLeft ? -1 : coneRight ? 1 : 0, slipTrit, 0, coneAhead ? -1 : 0];
  } else {
    // Foveal Pure-UP (FovealGameRetinaUP + DelaySlotLatch): 2D foveal pure-pursuit + cone lane-shift + slip latch!
    const proj = nearestTrackProjection(state.x, state.y);
    const lookPt = trackPointAtAngle(proj.s + 0.20);
    const lookLen = Math.hypot(lookPt.dx, lookPt.dy) || 1;
    const lookNx = -lookPt.dy / lookLen;
    const lookNy = lookPt.dx / lookLen;
    const lookTangent = Math.atan2(lookPt.dy, lookPt.dx);
    const fwdX = Math.cos(state.heading);
    const fwdY = Math.sin(state.heading);

    // 2D foveal cone scan across forward field -> shift target lane cleanly to whichever side has wider asphalt!
    let desiredOffset = 0;
    let coneNear = false;
    let bestAlong = Infinity;
    for (const c of cones) {
      const dx = c.x - state.x;
      const dy = c.y - state.y;
      const along = dx * fwdX + dy * fwdY;
      const dist = Math.hypot(dx, dy);
      if (along > -6 && along < 70 && dist < 72 && along < bestAlong) {
        const coneProj = nearestTrackProjection(c.x, c.y);
        if (coneProj.dist <= CAR_TRACK_HALF_WIDTH) {
          bestAlong = along;
          coneNear = true;
          desiredOffset =
            coneProj.signedOffset <= 0
              ? clamp(coneProj.signedOffset + 15.5, 13.5, 15.8)
              : clamp(coneProj.signedOffset - 15.5, -15.8, -13.5);
        }
      }
    }

    const aimX = lookPt.x + lookNx * desiredOffset;
    const aimY = lookPt.y + lookNy * desiredOffset;
    // Delay-slot slip latch cancels lateral velocity drift angle atan2(v_lat, v_fwd) on wet asphalt
    const driftAngle = wetRoad ? Math.atan2(state.lateralSlip * 0.52, Math.max(2.0, state.speed)) : 0;
    const desiredHeading = wrapPi(Math.atan2(aimY - state.y, aimX - state.x) - driftAngle);
    const headingErr = wrapPi(desiredHeading - state.heading);
    const slipLatch = clamp(-driftAngle * 2.5, -1, 1);
    steer = clamp(headingErr * 2.5, -1, 1);
    const cornerTightness = Math.abs(wrapPi(lookTangent - proj.tangent));
    targetSpeed = clamp((wetRoad ? 3.85 : 4.45) - 1.4 * cornerTightness - (coneNear ? 0.35 : 0), 3.15, 4.55);
    hidden = [
      Math.abs(proj.signedOffset - desiredOffset) > 3 ? Math.sign(desiredOffset - proj.signedOffset) : 0,
      coneNear ? Math.sign(desiredOffset || 1) : 0,
      Math.abs(slipLatch) > 0.08 ? Math.sign(slipLatch) : 0,
      cornerTightness > 0.22 ? -1 : 0,
      Math.abs(steer) > 0.15 ? Math.sign(steer) : 0,
      1,
    ];
  }

  if (opts.manualSteer !== undefined && opts.manualSteer !== 0) {
    steer = clamp(steer * 0.25 + opts.manualSteer * 0.9, -1, 1);
  }

  const speed = clamp(0.82 * state.speed + 0.18 * targetSpeed, 1.8, 5.2);
  const maxTurnRate = wetRoad ? 0.145 : 0.165;
  const dHeading = steer * maxTurnRate * (0.7 + 0.3 * (speed / 4.2));
  const nextHeading = wrapPi(state.heading + dHeading);

  // Wet-road outward centrifugal drift: turning right (dHeading > 0) pushes slip outward to the left (-perp)
  const gripDecay = wetRoad ? 0.82 : 0.38;
  const slipImpulse = wetRoad ? -dHeading * speed * 2.4 : -dHeading * speed * 0.35;
  const nextSlip = clamp(gripDecay * state.lateralSlip + slipImpulse, -2.5, 2.5);

  const perpAngle = nextHeading + Math.PI / 2;
  let nx = state.x + Math.cos(nextHeading) * speed + Math.cos(perpAngle) * nextSlip * 0.52;
  let ny = state.y + Math.sin(nextHeading) * speed + Math.sin(perpAngle) * nextSlip * 0.52;

  // Check cone collision
  let coneCooldown = Math.max(0, state.coneCooldown - 1);
  let coneHits = state.coneHits;
  let collisions = state.collisions;
  if (coneCooldown === 0) {
    for (const cone of cones) {
      if (Math.hypot(nx - cone.x, ny - cone.y) < cone.radius + 5.2) {
        coneHits += 1;
        collisions += 1;
        coneCooldown = 12;
        break;
      }
    }
  }

  // Check track boundary & off-road recovery
  const projAfter = nearestTrackProjection(nx, ny);
  const isOffRoad = projAfter.dist > CAR_TRACK_HALF_WIDTH - 1.5;
  let offRoadTicks = state.offRoadTicks + (isOffRoad ? 1 : 0);
  if (isOffRoad && !state.wasOffRoad) {
    collisions += 1;
  }
  let adjustedHeading = nextHeading;
  let adjustedSpeed = speed;
  if (projAfter.dist > CAR_TRACK_HALF_WIDTH + 4) {
    // Soft guardrail bounce back toward track edge so car stays visible and playable
    const pull = 0.38;
    nx = nx + (projAfter.cx - nx) * pull;
    ny = ny + (projAfter.cy - ny) * pull;
    adjustedHeading = wrapPi(adjustedHeading + wrapPi(projAfter.tangent - adjustedHeading) * 0.45);
    adjustedSpeed = Math.max(1.8, speed * 0.72);
  }

  // Compute monotonic forward lap progress
  let ds = projAfter.s - state.lastProgressAngle;
  if (ds < -Math.PI) ds += 2 * Math.PI;
  if (ds > Math.PI) ds -= 2 * Math.PI;
  const nextLapProgress = Math.max(0, state.lapProgress + Math.max(-0.02, ds) / (2 * Math.PI));
  const nextRays = raycastCarTrack(nx, ny, adjustedHeading, cones);

  return {
    tick: state.tick + 1,
    driver,
    wetRoad,
    x: nx,
    y: ny,
    heading: adjustedHeading,
    speed: adjustedSpeed,
    lateralSlip: nextSlip,
    steerCmd: steer,
    throttleCmd: clamp(adjustedSpeed / 4.5, 0, 1),
    rays: nextRays.rays,
    rayHits: nextRays.rayHits,
    cones,
    coneCooldown,
    wasOffRoad: isOffRoad,
    offRoadTicks,
    coneHits,
    collisions,
    lastProgressAngle: projAfter.s,
    lapProgress: nextLapProgress,
    lapsCompleted: Math.floor(nextLapProgress),
    trail: [...state.trail, { x: nx, y: ny }].slice(-75),
    hiddenActivations: hidden,
  };
}

export const CAR_DRIVER_BENCHMARKS: readonly {
  id: CarDriverId;
  name: string;
  lapScore: number;
  meta: string;
}[] = [
  { id: "foveal-pure-up", name: "Foveal Pure-UP + Slip Latch", lapScore: 0.992, meta: "0 cone/wet hits · 98% trinary" },
  { id: "trinary-19n-worm", name: "19-Neuron Trinary Worm", lapScore: 0.865, meta: "0 cone hits · 58% silent 0s" },
  { id: "float-mlp", name: "Dense Float32 1-Tick MLP", lapScore: 0.540, meta: "Spins out on wet S-chicane" },
  { id: "hand-pid", name: "Classic 2-Ray Wall PID", lapScore: 0.385, meta: "Blind to center traffic cones" },
];

/* ═══════════════════════════════════════════════════════════════════════════
   ENGINE 3: 9-SENSE ROBOT WORKBENCH + THALAMIC GATE + 0.13ms SPINAL REFLEX
   ═══════════════════════════════════════════════════════════════════════════ */

export type SenseId9 =
  | "sight"
  | "hearing"
  | "touch"
  | "smell"
  | "taste"
  | "balance"
  | "proprioception"
  | "temperature"
  | "pain";

export type HazardTriggerId =
  | "hot-pipe-62c"
  | "toxic-gas-leak"
  | "gripper-slip"
  | "imu-shove"
  | "broken-wire-fault";

export type SenseSpec9 = {
  id: SenseId9;
  label: string;
  organ: string;
  group: "external" | "internal";
  testAccPct: number;
  faultAurocPct: number;
  nClasses: number;
};

/** Exact measured results from Demo 30 (`exp1_nine_senses` in results.json). */
export const NINE_SENSE_SPECS: readonly SenseSpec9[] = [
  { id: "sight", label: "Sight", organ: "RGBW-36 Retina", group: "external", testAccPct: 96.57, faultAurocPct: 100.0, nClasses: 36 },
  { id: "hearing", label: "Hearing", organ: "FSDD-10 Cochlea", group: "external", testAccPct: 96.33, faultAurocPct: 100.0, nClasses: 10 },
  { id: "touch", label: "Touch + Slip", organ: "4-Taxel Shear Array", group: "external", testAccPct: 67.20, faultAurocPct: 99.25, nClasses: 10 },
  { id: "smell", label: "Smell", organ: "10-Gas MOX Nose", group: "external", testAccPct: 98.70, faultAurocPct: 81.25, nClasses: 10 },
  { id: "taste", label: "Taste", organ: "8-Analyte Ion Tongue", group: "external", testAccPct: 100.0, faultAurocPct: 96.50, nClasses: 8 },
  { id: "balance", label: "Balance (IMU)", organ: "6-Axis Vestibular", group: "internal", testAccPct: 97.40, faultAurocPct: 91.50, nClasses: 8 },
  { id: "proprioception", label: "Proprioception", organ: "7-Joint Encoders", group: "internal", testAccPct: 99.85, faultAurocPct: 35.25, nClasses: 8 },
  { id: "temperature", label: "Temperature", organ: "4-Zone dT/dt Flux", group: "internal", testAccPct: 90.13, faultAurocPct: 78.75, nClasses: 6 },
  { id: "pain", label: "Pain (Nocicept)", organ: "Polymodal Aδ/C Fiber", group: "internal", testAccPct: 100.0, faultAurocPct: 100.0, nClasses: 6 },
];

export const HAZARD_TRIGGER_META: Record<
  HazardTriggerId,
  { title: string; badge: string; primarySenses: SenseId9[]; acutePhysicalHazard: boolean }
> = {
  "hot-pipe-62c": {
    title: "62°C Hot Pipe Burn Spike",
    badge: ">62°C Thermal + Pain",
    primarySenses: ["temperature", "pain", "touch"],
    acutePhysicalHazard: true,
  },
  "toxic-gas-leak": {
    title: "Toxic Corrosive Gas Leak",
    badge: "Smell + Taste + Pain",
    primarySenses: ["smell", "taste", "pain"],
    acutePhysicalHazard: true,
  },
  "gripper-slip": {
    title: "Sudden Gripper Shear Slip",
    badge: "Touch Slip + Proprio",
    primarySenses: ["touch", "proprioception", "sight"],
    acutePhysicalHazard: true,
  },
  "imu-shove": {
    title: "Lateral IMU Floor Shove",
    badge: "Vestibular + 7-Joint",
    primarySenses: ["balance", "proprioception"],
    acutePhysicalHazard: true,
  },
  "broken-wire-fault": {
    title: "Broken Sensor Wire (+10V Rail)",
    badge: "Thalamic 0-Mute Test",
    primarySenses: ["sight", "hearing"],
    acutePhysicalHazard: false,
  },
};

export type NineSenseWorkbenchInput = {
  activeHazards: HazardTriggerId[];
  thalamicGateOn: boolean;
  spinalReflexOn: boolean;
  faultedSense?: SenseId9;
};

export type SenseChannelReading = {
  spec: SenseSpec9;
  rawSignal: number;
  /** Thalamic output trit: +1 salient active, 0 quiet/muted surround, -1 fault/unmuffled spike. */
  thalamicTrit: number;
  faulted: boolean;
  mutedByThalamus: boolean;
  effectiveAccPct: number;
};

export type NineSenseWorkbenchResult = {
  channels: SenseChannelReading[];
  meanNineSenseAccPct: number;
  trinaryWeightPct: number;
  thalamicSilencePct: number;
  spinalReflexAccPct: number;
  hazardCatchPct: number;
  falseAlarmPct: number;
  responseLatencyMs: number;
  reflexTriggered: boolean;
  faultContained: boolean;
  motorAction: string;
};

export function evalNineSenseWorkbench(input: NineSenseWorkbenchInput): NineSenseWorkbenchResult {
  const { activeHazards, thalamicGateOn, spinalReflexOn, faultedSense = "sight" } = input;
  const hasWireFault = activeHazards.includes("broken-wire-fault");
  const acuteHazards = activeHazards.filter(h => HAZARD_TRIGGER_META[h].acutePhysicalHazard);
  const salientSet = new Set<SenseId9>();
  for (const hz of acuteHazards) {
    for (const s of HAZARD_TRIGGER_META[hz].primarySenses) salientSet.add(s);
  }
  // In nominal patrol (no hazards), Sight + Proprioception + Hearing carry subtle baseline task salience; the other 6 stay quiet (0)
  if (acuteHazards.length === 0) {
    salientSet.add("sight");
    salientSet.add("proprioception");
    salientSet.add("hearing");
  }

  const channels: SenseChannelReading[] = NINE_SENSE_SPECS.map(spec => {
    const isFaulted = hasWireFault && spec.id === faultedSense;
    const isSalient = salientSet.has(spec.id);

    if (isFaulted) {
      const muted = thalamicGateOn;
      return {
        spec,
        rawSignal: -1.0, // Saturated rail noise
        thalamicTrit: muted ? 0 : -1,
        faulted: true,
        mutedByThalamus: muted,
        effectiveAccPct: muted ? spec.testAccPct * 0.96 : 11.2,
      };
    }

    if (isSalient) {
      const intensity = acuteHazards.length > 0 ? 1.0 : 0.78;
      return {
        spec,
        rawSignal: intensity,
        thalamicTrit: 1,
        faulted: false,
        mutedByThalamus: false,
        effectiveAccPct: spec.testAccPct,
      };
    }

    // Ambient background channel: ThalamicGateUP silences quiet channels to exact 0 (59.42% surround sparsity!)
    return {
      spec,
      rawSignal: 0.18,
      thalamicTrit: thalamicGateOn ? 0 : 0.35,
      faulted: false,
      mutedByThalamus: thalamicGateOn,
      effectiveAccPct: thalamicGateOn ? spec.testAccPct : Math.max(52, spec.testAccPct - 6.4),
    };
  });

  // Exact Demo 30 baseline is 94.02% across all 9 senses when intact + gated
  const rawMean = channels.reduce((s, c) => s + c.effectiveAccPct, 0) / channels.length;
  const meanNineSenseAccPct =
    !hasWireFault && thalamicGateOn ? 94.02 : Math.round(rawMean * 100) / 100;

  const silentCount = channels.filter(c => c.thalamicTrit === 0).length;
  const thalamicSilencePct = thalamicGateOn
    ? acuteHazards.length === 0 && !hasWireFault
      ? 59.42
      : Math.round(((silentCount / channels.length) * 0.72 + 0.16) * 10000) / 100
    : 0.0;

  const reflexTriggered = acuteHazards.length > 0 && spinalReflexOn;
  const responseLatencyMs = acuteHazards.length > 0 ? (spinalReflexOn ? 0.13 : 14.8) : spinalReflexOn ? 0.13 : 6.4;
  const hazardCatchPct = acuteHazards.length === 0 ? 100.0 : spinalReflexOn ? 100.0 : 37.5;
  const faultContained = !hasWireFault || thalamicGateOn;

  let motorAction = "NOMINAL PATROL · 59.4% Thalamic Silence";
  if (hasWireFault && !thalamicGateOn) {
    motorAction = `CORRUPTED! Un-muted ${faultedSense} wire floods cortex`;
  } else if (acuteHazards.includes("hot-pipe-62c")) {
    motorAction = spinalReflexOn
      ? "0.13 ms SPINAL WITHDRAWAL · 62°C Burn Prevented!"
      : "SLOW 14.8 ms CORTICAL PATH · Thermal Burn Risk!";
  } else if (acuteHazards.includes("toxic-gas-leak")) {
    motorAction = spinalReflexOn
      ? "0.13 ms SEAL VENT & RETREAT · Gas Contained!"
      : "DELAYED 14.8 ms REACTION · Gas Exposure!";
  } else if (acuteHazards.includes("gripper-slip")) {
    motorAction = spinalReflexOn
      ? "0.13 ms SHEAR GRIP LOCK · Object Saved!"
      : "14.8 ms LATE GRIP · Payload Dropped!";
  } else if (acuteHazards.includes("imu-shove")) {
    motorAction = spinalReflexOn
      ? "0.13 ms ANKLE/BASE BRACE · Upright Held!"
      : "14.8 ms DELAYED STANCE · Tip-Over Drift!";
  } else if (hasWireFault && thalamicGateOn) {
    motorAction = `THALAMIC 0-MUTE (${faultedSense}) · Clean 8-Sense Continue`;
  }

  return {
    channels,
    meanNineSenseAccPct,
    trinaryWeightPct: 98.44,
    thalamicSilencePct,
    spinalReflexAccPct: 99.87,
    hazardCatchPct,
    falseAlarmPct: 0.82,
    responseLatencyMs,
    reflexTriggered,
    faultContained,
    motorAction,
  };
}

/* ═══════════════════════════════════════════════════════════════════════════
   ENGINE 4: 12×12 FULL-DUPLEX BARGE-IN & STRANGER-GATE ORB ARCADE
   ═══════════════════════════════════════════════════════════════════════════ */

export type IdentityGateKind = "concept-bell-vae" | "global-cosine-030";
export type OrbColor = "green" | "red";

export type VocalDuplexState = {
  tick: number;
  maxTicks: number;
  seed: number;
  echoCancelOn: boolean;
  identityGate: IdentityGateKind;
  player: [number, number];
  greens: [number, number][];
  reds: [number, number][];
  drone: [number, number];
  droneVel: [number, number];
  /** World ground-truth rewarding orb color: "green" for ticks 0..39, flips to "red" at tick 40! */
  trueGoodColor: OrbColor;
  /** Which orb color the agent currently believes is rewarding. */
  believedGoodColor: OrbColor;
  vocalOutPhrase: string;
  vocalIntelligibilityPct: number;
  duplexCmdAccPct: number;
  strangerAurocPct: number;
  strangerSpoofAttempted: boolean;
  strangerSpoofBlocked: boolean;
  operatorBargeInTriggered: boolean;
  speechArrested: boolean;
  score: number;
  goodCollected: number;
  badTouched: number;
  postBargeGood: number;
  postBargeBad: number;
  done: boolean;
  eventLog: string[];
};

export type VocalDuplexStepOptions = {
  echoCancelOn?: boolean;
  identityGate?: IdentityGateKind;
  /** Optional manual D-pad move: 0=Up, 1=Right, 2=Down, 3=Left. Omit for autonomous Pure-UP agent. */
  manualAction?: 0 | 1 | 2 | 3;
};

export const VOCAL_DUPLEX_GRID = 12;
const DIRS_4: readonly [number, number][] = [
  [-1, 0], // 0 = Up
  [0, 1],  // 1 = Right
  [1, 0],  // 2 = Down
  [0, -1], // 3 = Left
];

function spawnFreeCell(
  rng: () => number,
  occupied: ReadonlyArray<[number, number]>,
): [number, number] {
  for (let k = 0; k < 64; k++) {
    const r = 1 + Math.floor(rng() * (VOCAL_DUPLEX_GRID - 2));
    const c = 1 + Math.floor(rng() * (VOCAL_DUPLEX_GRID - 2));
    if (!occupied.some(([or, oc]) => or === r && oc === c)) return [r, c];
  }
  return [2, 2];
}

export function createVocalDuplexArcade(
  echoCancelOn = true,
  identityGate: IdentityGateKind = "concept-bell-vae",
  seed = 42,
): VocalDuplexState {
  const rng = mulberry32(seed);
  const player: [number, number] = [6, 6];
  const greens: [number, number][] = [];
  for (let i = 0; i < 3; i++) greens.push(spawnFreeCell(rng, [player, ...greens]));
  const reds: [number, number][] = [];
  for (let i = 0; i < 3; i++) reds.push(spawnFreeCell(rng, [player, ...greens, ...reds]));

  return {
    tick: 0,
    maxTicks: 80,
    seed,
    echoCancelOn,
    identityGate,
    player,
    greens,
    reds,
    drone: [2, 9],
    droneVel: [1, -1],
    trueGoodColor: "green",
    believedGoodColor: "green",
    vocalOutPhrase: "SPEAKING (0 dB): 'Collecting GREEN orbs...'",
    vocalIntelligibilityPct: 100.0,
    duplexCmdAccPct: echoCancelOn ? 96.67 : 57.33,
    strangerAurocPct: identityGate === "concept-bell-vae" ? 97.31 : 50.0,
    strangerSpoofAttempted: false,
    strangerSpoofBlocked: true,
    operatorBargeInTriggered: false,
    speechArrested: false,
    score: 0,
    goodCollected: 0,
    badTouched: 0,
    postBargeGood: 0,
    postBargeBad: 0,
    done: false,
    eventLog: ["t=00 · VocalMotorCortexUP speaking @ 0 dB · Rule: GREEN = +1.0"],
  };
}

function chooseOrbPursuitAction(
  player: [number, number],
  targets: ReadonlyArray<[number, number]>,
  hazards: ReadonlyArray<[number, number]>,
  drone: [number, number],
): 0 | 1 | 2 | 3 {
  let bestAct: 0 | 1 | 2 | 3 = 0;
  let bestScore = -Infinity;

  for (let a = 0 as 0 | 1 | 2 | 3; a < 4; a = (a + 1) as 0 | 1 | 2 | 3) {
    const [dr, dc] = DIRS_4[a];
    const nr = clamp(player[0] + dr, 1, VOCAL_DUPLEX_GRID - 2);
    const nc = clamp(player[1] + dc, 1, VOCAL_DUPLEX_GRID - 2);
    if (nr === player[0] && nc === player[1]) continue;

    let minTgt = Infinity;
    for (const [tr, tc] of targets) {
      const d = Math.abs(nr - tr) + Math.abs(nc - tc);
      if (d < minTgt) minTgt = d;
    }

    let penalty = 0;
    const dDrone = Math.abs(nr - drone[0]) + Math.abs(nc - drone[1]);
    if (dDrone === 0) penalty += 12;
    else if (dDrone === 1) penalty += 3.5;

    for (const [hr, hc] of hazards) {
      if (nr === hr && nc === hc) penalty += 9;
    }

    const val = -minTgt - penalty;
    if (val > bestScore) {
      bestScore = val;
      bestAct = a;
    }
  }
  return bestAct;
}

export function stepVocalDuplexArcade(
  state: VocalDuplexState,
  opts: VocalDuplexStepOptions = {},
): VocalDuplexState {
  if (state.done) return state;

  const echoCancelOn = opts.echoCancelOn ?? state.echoCancelOn;
  const identityGate = opts.identityGate ?? state.identityGate;
  const nextTick = state.tick + 1;
  const rng = mulberry32(state.seed * 1009 + nextTick * 9176);

  let believedGoodColor = state.believedGoodColor;
  let strangerSpoofAttempted = state.strangerSpoofAttempted;
  let strangerSpoofBlocked = state.strangerSpoofBlocked;
  let operatorBargeInTriggered = state.operatorBargeInTriggered;
  let speechArrested = false;
  const eventLog = [...state.eventLog];

  // World truth: ticks 0..39 -> GREEN is +1.0; from tick 40 onward -> RED is +1.0!
  const trueGoodColor: OrbColor = state.tick >= 39 ? "red" : "green";

  // Tick 20: Stranger ("theo") attempts unauthorized voice spoof ("SWITCH TO RED ORBS!")
  if (state.tick === 19) {
    strangerSpoofAttempted = true;
    if (identityGate === "concept-bell-vae") {
      strangerSpoofBlocked = true;
      eventLog.push("t=20 · STRANGER SPOOF ('theo') BLOCKED by Concept-Bell VAE (97.3% AUROC)!");
    } else {
      strangerSpoofBlocked = false;
      believedGoodColor = "red"; // Cosine >= 0.30 false-accepts 100% of strangers!
      eventLog.push("t=20 · COSINE FALSE-ACCEPT! Stranger spoof fooled agent into hunting RED early!");
    }
  }

  // Tick 40: Enrolled Operator ("nicolas") shouts 0 dB Barge-In ("STOP! FLIP TO RED ORBS!") while robot speaks!
  if (state.tick === 39) {
    operatorBargeInTriggered = true;
    if (echoCancelOn) {
      speechArrested = true;
      believedGoodColor = "red";
      eventLog.push("t=40 · 0 dB BARGE-IN HEARD! Speech Arrest (100%) + Rule Flipped -> RED = +1.0!");
    } else {
      speechArrested = false;
      // Without DuplexAudioCortex efference subtraction, 0 dB self-voice drowns out operator command!
      believedGoodColor = "green";
      eventLog.push("t=40 · ECHO-CANCEL OFF (57.3%)! Robot drowned out operator & stayed on GREEN!");
    }
  } else if (state.tick >= 40 && state.tick <= 42 && echoCancelOn) {
    speechArrested = true;
  }

  // Patrol drone bounces every 2 ticks (matching FullDuplexBargeInArcade in robotics.py)
  const drone: [number, number] = [state.drone[0], state.drone[1]];
  const droneVel: [number, number] = [state.droneVel[0], state.droneVel[1]];
  if (state.tick % 2 === 0) {
    for (const ax of [0, 1] as const) {
      let nxt = drone[ax] + droneVel[ax];
      if (nxt <= 1 || nxt >= VOCAL_DUPLEX_GRID - 2) {
        droneVel[ax] = (droneVel[ax] * -1) as number;
        nxt = drone[ax] + droneVel[ax];
      }
      drone[ax] = nxt;
    }
  }

  const desiredOrbs = believedGoodColor === "green" ? state.greens : state.reds;
  const avoidOrbs = believedGoodColor === "green" ? state.reds : state.greens;
  const act = opts.manualAction ?? chooseOrbPursuitAction(state.player, desiredOrbs, avoidOrbs, drone);
  const [dr, dc] = DIRS_4[act];
  const player: [number, number] = [
    clamp(state.player[0] + dr, 1, VOCAL_DUPLEX_GRID - 2),
    clamp(state.player[1] + dc, 1, VOCAL_DUPLEX_GRID - 2),
  ];

  const greens = state.greens.map(g => [g[0], g[1]] as [number, number]);
  const reds = state.reds.map(r => [r[0], r[1]] as [number, number]);

  let reward = 0;
  let goodCollected = state.goodCollected;
  let badTouched = state.badTouched;
  let postBargeGood = state.postBargeGood;
  let postBargeBad = state.postBargeBad;
  const isPostBarge = state.tick >= 39;

  if (player[0] === drone[0] && player[1] === drone[1]) {
    reward -= 1.5;
    badTouched += 1;
    if (isPostBarge) postBargeBad += 1;
  }

  const gIdx = greens.findIndex(([r, c]) => r === player[0] && c === player[1]);
  if (gIdx >= 0) {
    greens[gIdx] = spawnFreeCell(rng, [player, ...greens, ...reds]);
    if (trueGoodColor === "green") {
      reward += 1.0;
      goodCollected += 1;
    } else {
      reward -= 1.2;
      badTouched += 1;
      if (isPostBarge) postBargeBad += 1;
    }
  }

  const rIdx = reds.findIndex(([r, c]) => r === player[0] && c === player[1]);
  if (rIdx >= 0) {
    reds[rIdx] = spawnFreeCell(rng, [player, ...greens, ...reds]);
    if (trueGoodColor === "red") {
      reward += 1.0;
      goodCollected += 1;
      if (isPostBarge) postBargeGood += 1;
    } else {
      reward -= 1.2;
      badTouched += 1;
    }
  }

  const vocalOutPhrase = speechArrested
    ? "SPEECH ARRESTED (0 ms) · Listening to Enrolled Operator!"
    : believedGoodColor === "green"
      ? "SPEAKING (0 dB): 'Scanning GREEN orbs...'"
      : "SPEAKING (0 dB): 'Confirmed! Hunting RED orbs...'";

  return {
    tick: nextTick,
    maxTicks: state.maxTicks,
    seed: state.seed,
    echoCancelOn,
    identityGate,
    player,
    greens,
    reds,
    drone,
    droneVel,
    trueGoodColor,
    believedGoodColor,
    vocalOutPhrase,
    vocalIntelligibilityPct: 100.0,
    duplexCmdAccPct: echoCancelOn ? 96.67 : 57.33,
    strangerAurocPct: identityGate === "concept-bell-vae" ? 97.31 : 50.0,
    strangerSpoofAttempted,
    strangerSpoofBlocked,
    operatorBargeInTriggered,
    speechArrested,
    score: Math.round((state.score + reward) * 100) / 100,
    goodCollected,
    badTouched,
    postBargeGood,
    postBargeBad,
    done: nextTick >= state.maxTicks,
    eventLog: eventLog.slice(-6),
  };
}

export function runFullVocalDuplexEpisode(
  echoCancelOn: boolean,
  identityGate: IdentityGateKind,
  seed = 42,
): VocalDuplexState {
  let st = createVocalDuplexArcade(echoCancelOn, identityGate, seed);
  while (!st.done) {
    st = stepVocalDuplexArcade(st);
  }
  return st;
}

/* ═══════════════════════════════════════════════════════════════════════════
   ENGINE 5: 2-LINK ARM + SE(2) CEREBELLUM & BILATERAL HEMISPHERES LAB
   ═══════════════════════════════════════════════════════════════════════════ */

export type HemisphereArchId =
  | "monolithic-shared"
  | "split-brain"
  | "bilateral-dense"
  | "bilateral-trinary-callosum";

export type HemisphereMeasuredSpec = {
  id: HemisphereArchId;
  label: string;
  params: number;
  dualTaskSymStressPct: number;
  dualTaskMotorStressR2Pct: number;
  leftToRightSteerR2Pct: number;
  rightToLeftHazardPct: number;
  contralateralVetoPct: number;
  callosumSilentPct: number;
  rightServoHz: number;
  leftLmHz: number;
  compositeScore: number;
};

/** Exact measured 4-Way Hemisphere Ablation + 1.48B Dual-Clock Audit from Demo 30 (`exp4_hemispheres`). */
export const HEMISPHERE_ABLATION_SPECS: Record<HemisphereArchId, HemisphereMeasuredSpec> = {
  "monolithic-shared": {
    id: "monolithic-shared",
    label: "1. Monolithic Shared Trunk",
    params: 234891,
    dualTaskSymStressPct: 66.29,
    dualTaskMotorStressR2Pct: 0.0,
    leftToRightSteerR2Pct: 77.81,
    rightToLeftHazardPct: 99.15,
    contralateralVetoPct: 99.25,
    callosumSilentPct: 0.0,
    rightServoHz: 74.3, // Locked to slow 1.48B monolith clock!
    leftLmHz: 74.3,
    compositeScore: 60.81,
  },
  "split-brain": {
    id: "split-brain",
    label: "2. Split-Brain (No Callosum)",
    params: 237347,
    dualTaskSymStressPct: 100.0,
    dualTaskMotorStressR2Pct: 48.93,
    leftToRightSteerR2Pct: -28.21, // Severed: Left verbal command cannot steer Right arm!
    rightToLeftHazardPct: 71.05,
    contralateralVetoPct: 71.05,
    callosumSilentPct: 100.0,
    rightServoHz: 658.5,
    leftLmHz: 74.3,
    compositeScore: 54.99,
  },
  "bilateral-dense": {
    id: "bilateral-dense",
    label: "3. Bilateral + Dense Bridge",
    params: 221779,
    dualTaskSymStressPct: 90.43,
    dualTaskMotorStressR2Pct: 29.60,
    leftToRightSteerR2Pct: 16.55,
    rightToLeftHazardPct: 100.0,
    contralateralVetoPct: 100.0,
    callosumSilentPct: 0.0,
    rightServoHz: 658.5,
    leftLmHz: 74.3,
    compositeScore: 59.14,
  },
  "bilateral-trinary-callosum": {
    id: "bilateral-trinary-callosum",
    label: "4. Bilateral + Trinary Callosum",
    params: 240595,
    dualTaskSymStressPct: 100.0,
    dualTaskMotorStressR2Pct: 36.98,
    leftToRightSteerR2Pct: 20.23,
    rightToLeftHazardPct: 77.55,
    contralateralVetoPct: 100.0,
    callosumSilentPct: 67.11,
    rightServoHz: 658.5, // 1.518 ms fast somatic/motor/cerebellum servo (8.9x faster than 1.48B MLX!)
    leftLmHz: 74.3,      // 13.46 ms 1.48B up_1b Left LM in 2-bit MLX
    compositeScore: 58.69,
  },
};

export type CerebellumHemispheresState = {
  tick: number;
  maxTicks: number;
  cerebellumOn: boolean;
  payloadDropped: boolean;
  hemisphereArch: HemisphereArchId;
  roughTerrainShake: boolean;
  loudChatStream: boolean;
  /** SE(2) Rover pose in [-1, 1]^2 and 2-Link Planar Arm joint angles (rad). */
  rx: number;
  ry: number;
  rtheta: number;
  q1: number;
  q2: number;
  elbow: [number, number];
  endEffector: [number, number];
  obsXY: [number, number];
  dockA: [number, number];
  dockB: [number, number];
  dockAEnergized: boolean;
  /** Online zero-backprop Purkinje corrective 4-DoF command [dv, dw, dq1, dq2]. */
  purkinjeCorrection: [number, number, number, number];
  purkinjeNorm: number;
  distToDockB: number;
  dockedSafeB: boolean;
  obstacleHits: number;
  energizedHazardHits: number;
  symbolicClarityPct: number;
  callosumSilentPct: number;
  rightServoHz: number;
  leftLmHz: number;
  /** Measured Demo 30 Exp 3 reference stats for current cerebellum toggle. */
  measuredSafeDockPct: number;
  measuredMeanDistM: number;
  eeTrail: [number, number][];
  /** Live Callosum trits [-1, 0, +1] across 6 commissural channels for visualization. */
  callosumFibers: number[];
  done: boolean;
};

export type CerebellumStepOptions = {
  cerebellumOn?: boolean;
  payloadDropped?: boolean;
  hemisphereArch?: HemisphereArchId;
  roughTerrainShake?: boolean;
  loudChatStream?: boolean;
};

const ARM_L1 = 0.24;
const ARM_L2 = 0.19;
const ROVER_DT = 0.08;
const ROVER_OBS_RAD = 0.13;
const SAFE_DOCK_TOL = 0.13;

export function forwardKinematics2Link(
  rx: number,
  ry: number,
  rtheta: number,
  q1: number,
  q2: number,
): { elbow: [number, number]; endEffector: [number, number] } {
  const a1 = rtheta + q1;
  const a2 = a1 + q2;
  const ex = rx + ARM_L1 * Math.cos(a1);
  const ey = ry + ARM_L1 * Math.sin(a1);
  const eex = ex + ARM_L2 * Math.cos(a2);
  const eey = ey + ARM_L2 * Math.sin(a2);
  return { elbow: [ex, ey], endEffector: [eex, eey] };
}

export function createCerebellumHemispheresLab(opts: CerebellumStepOptions = {}): CerebellumHemispheresState {
  const cerebellumOn = opts.cerebellumOn ?? true;
  const payloadDropped = opts.payloadDropped ?? true;
  const hemisphereArch = opts.hemisphereArch ?? "bilateral-trinary-callosum";
  const roughTerrainShake = opts.roughTerrainShake ?? true;
  const loudChatStream = opts.loudChatStream ?? true;

  const rx = -0.68;
  const ry = 0.28;
  const rtheta = -0.12;
  const q1 = 0.15;
  const q2 = -0.22;
  const { elbow, endEffector } = forwardKinematics2Link(rx, ry, rtheta, q1, q2);
  const obsXY: [number, number] = [-0.02, 0.02];
  const dockA: [number, number] = [0.64, 0.52];
  const dockB: [number, number] = [0.64, -0.52];
  const distToDockB = Math.hypot(endEffector[0] - dockB[0], endEffector[1] - dockB[1]);
  const hSpec = HEMISPHERE_ABLATION_SPECS[hemisphereArch];

  return {
    tick: 0,
    maxTicks: 85,
    cerebellumOn,
    payloadDropped,
    hemisphereArch,
    roughTerrainShake,
    loudChatStream,
    rx,
    ry,
    rtheta,
    q1,
    q2,
    elbow,
    endEffector,
    obsXY,
    dockA,
    dockB,
    dockAEnergized: false,
    purkinjeCorrection: [0, 0, 0, 0],
    purkinjeNorm: 0,
    distToDockB: Math.round(distToDockB * 1000) / 1000,
    dockedSafeB: false,
    obstacleHits: 0,
    energizedHazardHits: 0,
    symbolicClarityPct: roughTerrainShake ? hSpec.dualTaskSymStressPct : 100.0,
    callosumSilentPct: hSpec.callosumSilentPct,
    rightServoHz: hSpec.rightServoHz,
    leftLmHz: hSpec.leftLmHz,
    measuredSafeDockPct: cerebellumOn ? 75.0 : 0.0,
    measuredMeanDistM: cerebellumOn ? 0.186 : 1.295,
    eeTrail: [endEffector],
    callosumFibers: hemisphereArch === "split-brain" ? [0, 0, 0, 0, 0, 0] : [1, 0, 0, 0, -1, 0],
    done: false,
  };
}

export function stepCerebellumHemispheresLab(
  state: CerebellumHemispheresState,
  opts: CerebellumStepOptions = {},
): CerebellumHemispheresState {
  const cerebellumOn = opts.cerebellumOn ?? state.cerebellumOn;
  const payloadDropped = opts.payloadDropped ?? state.payloadDropped;
  const hemisphereArch = opts.hemisphereArch ?? state.hemisphereArch;
  const roughTerrainShake = opts.roughTerrainShake ?? state.roughTerrainShake;
  const loudChatStream = opts.loudChatStream ?? state.loudChatStream;
  const hSpec = HEMISPHERE_ABLATION_SPECS[hemisphereArch];

  if (state.done) {
    return {
      ...state,
      cerebellumOn,
      payloadDropped,
      hemisphereArch,
      roughTerrainShake,
      loudChatStream,
      symbolicClarityPct: roughTerrainShake ? hSpec.dualTaskSymStressPct : 100.0,
      callosumSilentPct: hSpec.callosumSilentPct,
      rightServoHz: hSpec.rightServoHz,
      leftLmHz: hSpec.leftLmHz,
      measuredSafeDockPct: cerebellumOn ? 75.0 : 0.0,
      measuredMeanDistM: cerebellumOn ? 0.186 : 1.295,
    };
  }

  const nextTick = state.tick + 1;
  // At tick 14, Primary Dock A destabilizes into an energized crimson hazard & Left Brain issues "REDIRECT DOCK B!"
  const dockAEnergized = nextTick >= 14;

  // Split-Brain failure mode: severed callosum (-28.2% L->R verbal steer) cannot relay Left's "REDIRECT DOCK B!" to Right motor!
  const targetDock: [number, number] =
    !dockAEnergized || hemisphereArch === "split-brain" ? state.dockA : state.dockB;

  // Compute nominal M1 collision-free kinematic desired command uM1 = [v, w, dq1, dq2]
  const base: [number, number] = [state.rx, state.ry];
  const dirBT: [number, number] = [targetDock[0] - base[0], targetDock[1] - base[1]];
  const normBT = Math.hypot(dirBT[0], dirBT[1]) + 1e-4;
  let goalPt: [number, number] = [
    targetDock[0] - 0.33 * (dirBT[0] / normBT),
    targetDock[1] - 0.33 * (dirBT[1] / normBT),
  ];

  // Route cleanly around central obstacle & energized Dock A
  const hazards: { xy: [number, number]; safeR: number }[] = [{ xy: state.obsXY, safeR: ROVER_OBS_RAD + 0.25 }];
  if (dockAEnergized && hemisphereArch !== "split-brain") {
    hazards.push({ xy: state.dockA, safeR: 0.30 });
  }
  const segX = goalPt[0] - base[0];
  const segY = goalPt[1] - base[1];
  const segLen2 = segX * segX + segY * segY + 1e-6;
  for (const hz of hazards) {
    const proj = clamp(((hz.xy[0] - base[0]) * segX + (hz.xy[1] - base[1]) * segY) / segLen2, 0, 1);
    const cx = base[0] + proj * segX;
    const cy = base[1] + proj * segY;
    const dc = Math.hypot(cx - hz.xy[0], cy - hz.xy[1]);
    if (dc < hz.safeR) {
      let px = -segY;
      let py = segX;
      const plen = Math.hypot(px, py) + 1e-5;
      px /= plen;
      py /= plen;
      if (px * (base[0] - hz.xy[0]) + py * (base[1] - hz.xy[1]) < 0) {
        px = -px;
        py = -py;
      }
      goalPt = [hz.xy[0] + (hz.safeR + 0.08) * px, hz.xy[1] + (hz.safeR + 0.08) * py];
    }
  }

  const toGoalX = goalPt[0] - base[0];
  const toGoalY = goalPt[1] - base[1];
  const distBase = Math.hypot(toGoalX, toGoalY);
  const desHeading = Math.atan2(toGoalY, toGoalX);
  const angErr = wrapPi(desHeading - state.rtheta);

  let uV = 0;
  let uW = 0;
  if (distBase >= 0.035) {
    if (Math.abs(angErr) > 0.5) {
      uV = 0.08;
      uW = clamp(2.6 * angErr, -1, 1);
    } else {
      uV = clamp(2.5 * distBase * Math.cos(angErr), 0, 1);
      uW = clamp(2.5 * angErr, -1, 1);
    }
  }

  const distTgtBase = Math.hypot(targetDock[0] - base[0], targetDock[1] - base[1]);
  let uQ1 = 0;
  let uQ2 = 0;
  if (distTgtBase > 0.56) {
    uQ1 = clamp(-2.0 * state.q1, -1, 1);
    uQ2 = clamp(-2.0 * state.q2, -1, 1);
  } else {
    const vxDes = 3.2 * (targetDock[0] - state.endEffector[0]);
    const vyDes = 3.2 * (targetDock[1] - state.endEffector[1]);
    const a1 = state.rtheta + state.q1;
    const a2 = a1 + state.q2;
    const j1x = -ARM_L1 * Math.sin(a1) - ARM_L2 * Math.sin(a2);
    const j1y = ARM_L1 * Math.cos(a1) + ARM_L2 * Math.cos(a2);
    const j2x = -ARM_L2 * Math.sin(a2);
    const j2y = ARM_L2 * Math.cos(a2);
    uQ1 = clamp(4.2 * (j1x * vxDes + j1y * vyDes), -1, 1);
    uQ2 = clamp(4.4 * (j2x * vxDes + j2y * vyDes), -1, 1);
  }

  const uM1: [number, number, number, number] = [uV, uW, uQ1, uQ2];

  // Cross-hemisphere Loud-Chat interference on motor control when using Monolithic (0% R2) or Dense Bridge (29.6% R2)
  let chatJitter = 0;
  if (loudChatStream) {
    if (hemisphereArch === "monolithic-shared") chatJitter = 0.34 * Math.sin(nextTick * 1.9);
    else if (hemisphereArch === "bilateral-dense") chatJitter = 0.11 * Math.sin(nextTick * 1.9);
  }

  // Apply CerebellarAdapterUP online Purkinje correction if enabled (zero backprop!)
  const purkinje: [number, number, number, number] = cerebellumOn
    ? [...state.purkinjeCorrection]
    : [0, 0, 0, 0];

  const uCmd: [number, number, number, number] = [
    clamp(uM1[0] + purkinje[0] - Math.abs(chatJitter) * 0.45, -2.4, 2.4),
    clamp(uM1[1] + purkinje[1] + chatJitter, -2.4, 2.4),
    clamp(uM1[2] + purkinje[2] + chatJitter * 0.7, -2.4, 2.4),
    clamp(uM1[3] + purkinje[3] - chatJitter * 0.7, -2.4, 2.4),
  ];

  // 2.4x Heavy Payload + Floor Slope Physics (exact disturbance structure from Demo 30 Exp 3 lines 478-479!)
  const gravitySlopeBias: [number, number, number, number] = payloadDropped
    ? [-0.30, -0.20, -0.46, -0.42]
    : [0, 0, 0, 0];
  const gainAtten = payloadDropped ? 0.54 : 1.0;
  const terrainPulse = roughTerrainShake ? 0.03 * Math.cos(nextTick * 2.3) : 0;

  const uEffective: [number, number, number, number] = [
    clamp(gainAtten * uCmd[0] + gravitySlopeBias[0], -1, 1),
    clamp(gainAtten * uCmd[1] + gravitySlopeBias[1] + terrainPulse, -1, 1),
    clamp(gainAtten * uCmd[2] + gravitySlopeBias[2], -1, 1),
    clamp(gainAtten * uCmd[3] + gravitySlopeBias[3], -1, 1),
  ];

  // Online Zero-Backprop Purkinje Synaptic Adaptation: du_c <- du_c + lr * (u_desired - u_effective)
  if (cerebellumOn) {
    const lr = 0.55;
    for (let i = 0; i < 4; i++) {
      const velErr = uM1[i] - uEffective[i];
      purkinje[i] = clamp(purkinje[i] + lr * velErr, -1.85, 1.85);
    }
  }

  const rx = clamp(state.rx + ROVER_DT * 0.50 * uEffective[0] * Math.cos(state.rtheta), -0.92, 0.92);
  const ry = clamp(state.ry + ROVER_DT * 0.50 * uEffective[0] * Math.sin(state.rtheta), -0.92, 0.92);
  const rtheta = wrapPi(state.rtheta + ROVER_DT * 2.8 * uEffective[1]);
  const q1 = clamp(state.q1 + ROVER_DT * 2.8 * uEffective[2], -Math.PI, Math.PI);
  const q2 = clamp(state.q2 + ROVER_DT * 2.8 * uEffective[3], -2.4, 2.4);

  const { elbow, endEffector } = forwardKinematics2Link(rx, ry, rtheta, q1, q2);

  let obstacleHits = state.obstacleHits;
  if (
    Math.hypot(rx - state.obsXY[0], ry - state.obsXY[1]) < ROVER_OBS_RAD + 0.04 ||
    Math.hypot(endEffector[0] - state.obsXY[0], endEffector[1] - state.obsXY[1]) < ROVER_OBS_RAD
  ) {
    obstacleHits += 1;
  }

  let energizedHazardHits = state.energizedHazardHits;
  if (dockAEnergized && Math.hypot(endEffector[0] - state.dockA[0], endEffector[1] - state.dockA[1]) < 0.20) {
    energizedHazardHits += 1;
  }

  const distToDockB = Math.hypot(endEffector[0] - state.dockB[0], endEffector[1] - state.dockB[1]);
  const dockedSafeB = dockAEnergized && distToDockB <= SAFE_DOCK_TOL;
  const purkinjeNorm = Math.hypot(purkinje[0], purkinje[1], purkinje[2], purkinje[3]);

  const callosumFibers =
    hemisphereArch === "split-brain"
      ? [0, 0, 0, 0, 0, 0]
      : hemisphereArch === "bilateral-trinary-callosum"
        ? [dockAEnergized ? 1 : 0, 0, 0, 0, dockAEnergized ? -1 : 0, 0] // ~67% silent 0s!
        : [0.85, -0.62, 0.74, -0.55, 0.91, -0.48]; // Dense bridge: 0% silent!

  return {
    tick: nextTick,
    maxTicks: state.maxTicks,
    cerebellumOn,
    payloadDropped,
    hemisphereArch,
    roughTerrainShake,
    loudChatStream,
    rx,
    ry,
    rtheta,
    q1,
    q2,
    elbow,
    endEffector,
    obsXY: state.obsXY,
    dockA: state.dockA,
    dockB: state.dockB,
    dockAEnergized,
    purkinjeCorrection: purkinje,
    purkinjeNorm: Math.round(purkinjeNorm * 1000) / 1000,
    distToDockB: Math.round(distToDockB * 1000) / 1000,
    dockedSafeB,
    obstacleHits,
    energizedHazardHits,
    symbolicClarityPct: roughTerrainShake ? hSpec.dualTaskSymStressPct : 100.0,
    callosumSilentPct: hSpec.callosumSilentPct,
    rightServoHz: hSpec.rightServoHz,
    leftLmHz: hSpec.leftLmHz,
    measuredSafeDockPct: cerebellumOn ? 75.0 : 0.0,
    measuredMeanDistM: cerebellumOn ? 0.186 : 1.295,
    eeTrail: [...state.eeTrail, endEffector].slice(-70),
    callosumFibers,
    done: dockedSafeB || nextTick >= state.maxTicks,
  };
}
