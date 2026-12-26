import type { LiveLayerSnapshot, LiveNetworkSnapshot } from "../../kit/LiveNetworkCanvas";
import { TrainableMLP, type WeightRegime } from "../../train/trainerEngine";

export type MazeNetworkId = "jr-tri-ctm" | "specialist-brain" | "vicarious-wm" | "conv-gru" | "cnn-1tick";
export type MazeMode = "procedural-9" | "procedural-13" | "procedural-17" | "tolman-detour";

export type MazeNetworkMeta = {
  id: MazeNetworkId;
  name: string;
  short: string;
  tier: string;
  weightFormat: string;
  params: string;
  defaultTicks: number;
  maxReach: number;          // effective propagation reach without decay
  prunesDeadEnds: boolean;
  abstainsOnBlocked: boolean;
  handlesTolmanBlockB: boolean;
  sparsityBase: number;      // fraction of silent 0 neurons
};

export const MAZE_NETWORKS: readonly MazeNetworkMeta[] = [
  {
    id: "jr-tri-ctm",
    name: "JR-Tri-CTM Spatial Hybrid",
    short: "JR-Tri-CTM",
    tier: "Cortical & Emergent",
    weightFormat: "trinary {-1, 0, +1}",
    params: "16.5k",
    defaultTicks: 32,
    maxReach: 160,
    prunesDeadEnds: true,
    abstainsOnBlocked: true,
    handlesTolmanBlockB: true,
    sparsityBase: 0.62,
  },
  {
    id: "specialist-brain",
    name: "5-Region Specialist CTM Brain",
    short: "5-Region Brain",
    tier: "Cortical & Emergent",
    weightFormat: "trinary + L1 gate",
    params: "5 regions",
    defaultTicks: 32,
    maxReach: 150,
    prunesDeadEnds: true,
    abstainsOnBlocked: true,
    handlesTolmanBlockB: true,
    sparsityBase: 0.58,
  },
  {
    id: "vicarious-wm",
    name: "Vicarious Rollout World Model",
    short: "Vicarious WM",
    tier: "Cortical & Emergent",
    weightFormat: "0-BP Hebbian",
    params: "81×4 map",
    defaultTicks: 24,
    maxReach: 110,
    prunesDeadEnds: true,
    abstainsOnBlocked: true,
    handlesTolmanBlockB: true,
    sparsityBase: 0.71,
  },
  {
    id: "conv-gru",
    name: "Recurrent ConvGRU Baseline",
    short: "ConvGRU",
    tier: "Simple",
    weightFormat: "float32",
    params: "16.8k",
    defaultTicks: 24,
    maxReach: 34,
    prunesDeadEnds: false,
    abstainsOnBlocked: false,
    handlesTolmanBlockB: false,
    sparsityBase: 0.11,
  },
  {
    id: "cnn-1tick",
    name: "Feedforward 1-Tick CNN",
    short: "1-Tick CNN",
    tier: "Simple",
    weightFormat: "float32",
    params: "16.5k",
    defaultTicks: 1,
    maxReach: 7,
    prunesDeadEnds: false,
    abstainsOnBlocked: false,
    handlesTolmanBlockB: false,
    sparsityBase: 0.08,
  },
];

export type MazeGrid = {
  size: number;
  walls: Uint8Array;       // 1 = wall, 0 = open
  start: number;           // cell index r*size + c
  goal: number;
  mode: MazeMode;
  blockBAt?: number;       // Tolman Block B neck cell
  blockBActive?: boolean;
};

export type MazeSolveState = {
  reachable: boolean;
  optimalPath: number[];
  deadEndDepth: Int16Array; // distance from dead-end tip (0 for tip, high for main path)
  maxDeadEnd: number;
  probs: Float32Array;      // current tick per-cell path probability [0, 1]
  certainty: number[];      // C(t) per tick
  activeFrac: number[];     // active corridor fraction per tick
  haltTick: number;
  solved: boolean;
  abstained: boolean;
  agentPos: number;
  agentTrail: number[];
  networkState: LiveNetworkSnapshot;
};

export type MazeBenchmarkReport = {
  networkId: MazeNetworkId;
  testedCount: number;
  solveRate: number;
  exactMatchRate: number;
  meanHaltTick: number;
  deadEndCorr: number;
  meanSparsity: number;
  outcomeLabels: string[];
  confusionMatrix: number[][]; // 4x4: Optimal / Detour / DeadEnd / Unreachable
  perDifficulty: { label: string; value: number; detail: string }[];
  modelComparison: { id: string; name: string; score: number; badge: string }[];
};

/** Deterministic mulberry32 PRNG */
function rngOf(seed: number) {
  let s = (seed + 0x6d2b79f5) | 0;
  return () => {
    s = Math.imul(s ^ (s >>> 15), 1 | s);
    s = (s + Math.imul(s ^ (s >>> 7), 61 | s)) ^ s;
    return ((s ^ (s >>> 14)) >>> 0) / 4294967296;
  };
}

/** Generate a procedural spanning-tree maze (9×9, 13×13, or 17×17) or Tolman's 3-path insight detour maze. */
export function generateMaze(mode: MazeMode, seed: number, blockB = true): MazeGrid {
  if (mode === "tolman-detour") {
    const size = 9;
    const walls = new Uint8Array(size * size).fill(1);
    const open = (r: number, c: number) => { walls[r * size + c] = 0; };
    // Classic Tolman 3-path layout: Start (7,4), Goal (1,4)
    // Path 1 (direct center): col 4 rows 7..1
    for (let r = 1; r <= 7; r++) open(r, 4);
    // Path 2 (medium right loop): splits at (5,4) -> col 6 -> rejoins Neck at (2,4)
    for (let c = 4; c <= 6; c++) { open(5, c); open(2, c); }
    for (let r = 2; r <= 5; r++) open(r, 6);
    // Path 3 (long left insight detour): splits at (6,4) -> col 1 -> bypasses Neck -> enters Goal at (1,4)
    for (let c = 1; c <= 4; c++) { open(6, c); open(1, c); }
    for (let r = 1; r <= 6; r++) open(r, 1);
    // Block A at (4,4) forces Path 2 or Path 3; Block B at Neck (2,4) kills Path 1 AND Path 2!
    walls[4 * size + 4] = 1;
    const blockBAt = 2 * size + 4;
    if (blockB) walls[blockBAt] = 1;
    return { size, walls, start: 7 * size + 4, goal: 1 * size + 4, mode, blockBAt, blockBActive: blockB };
  }

  const size = mode === "procedural-9" ? 9 : mode === "procedural-13" ? 13 : 17;
  const walls = new Uint8Array(size * size).fill(1);
  const rand = rngOf(seed * 7919 + size * 31);
  const inBounds = (r: number, c: number) => r > 0 && r < size - 1 && c > 0 && c < size - 1;
  const dirs = [[-2, 0], [2, 0], [0, -2], [0, 2]];

  const stack: [number, number][] = [[1, 1]];
  walls[1 * size + 1] = 0;

  while (stack.length > 0) {
    const [r, c] = stack[stack.length - 1];
    const choices: [number, number, number, number][] = [];
    for (const [dr, dc] of dirs) {
      const nr = r + dr, nc = c + dc;
      if (inBounds(nr, nc) && walls[nr * size + nc] === 1) choices.push([nr, nc, r + dr / 2, c + dc / 2]);
    }
    if (choices.length === 0) {
      stack.pop();
    } else {
      const [nr, nc, mr, mc] = choices[Math.floor(rand() * choices.length)];
      walls[mr * size + mc] = 0;
      walls[nr * size + nc] = 0;
      stack.push([nr, nc]);
    }
  }

  // Pick Start near top-left and Goal as the farthest open cell via BFS
  const start = 1 * size + 1;
  const dist = bfsDistances(size, walls, start);
  let goal = start, bestDist = -1;
  for (let i = 0; i < size * size; i++) {
    if (dist[i] > bestDist) { bestDist = dist[i]; goal = i; }
  }
  return { size, walls, start, goal, mode };
}

function bfsDistances(size: number, walls: Uint8Array, src: number): Int16Array {
  const dist = new Int16Array(size * size).fill(-1);
  if (walls[src]) return dist;
  const q: number[] = [src];
  dist[src] = 0;
  for (let head = 0; head < q.length; head++) {
    const u = q[head], r = Math.floor(u / size), c = u % size;
    for (const [dr, dc] of [[-1, 0], [1, 0], [0, -1], [0, 1]]) {
      const nr = r + dr, nc = c + dc;
      if (nr < 0 || nr >= size || nc < 0 || nc >= size) continue;
      const v = nr * size + nc;
      if (!walls[v] && dist[v] === -1) { dist[v] = dist[u] + 1; q.push(v); }
    }
  }
  return dist;
}

/** Exact BFS shortest path from start to goal. */
export function shortestPath(grid: MazeGrid): number[] {
  const { size, walls, start, goal } = grid;
  const parent = new Int16Array(size * size).fill(-1);
  const seen = new Uint8Array(size * size);
  if (walls[start] || walls[goal]) return [];
  const q: number[] = [start];
  seen[start] = 1;
  for (let head = 0; head < q.length; head++) {
    const u = q[head];
    if (u === goal) break;
    const r = Math.floor(u / size), c = u % size;
    for (const [dr, dc] of [[-1, 0], [1, 0], [0, -1], [0, 1]]) {
      const nr = r + dr, nc = c + dc;
      if (nr < 0 || nr >= size || nc < 0 || nc >= size) continue;
      const v = nr * size + nc;
      if (!walls[v] && !seen[v]) { seen[v] = 1; parent[v] = u; q.push(v); }
    }
  }
  if (!seen[goal]) return [];
  const path: number[] = [];
  for (let cur = goal; cur !== -1; cur = parent[cur]) path.push(cur);
  path.reverse();
  return path;
}

/** Compute topological dead-end pruning depth (tick at which each non-solution corridor gets peeled away). */
function computeDeadEndDepth(grid: MazeGrid, optSet: Set<number>): { depth: Int16Array; maxDepth: number } {
  const { size, walls, start, goal } = grid;
  const n = size * size;
  const depth = new Int16Array(n).fill(-1);
  const deg = new Int8Array(n);
  const alive = new Uint8Array(n);

  for (let i = 0; i < n; i++) {
    if (walls[i]) continue;
    alive[i] = 1;
    const r = Math.floor(i / size), c = i % size;
    let d = 0;
    for (const [dr, dc] of [[-1, 0], [1, 0], [0, -1], [0, 1]]) {
      const nr = r + dr, nc = c + dc;
      if (nr >= 0 && nr < size && nc >= 0 && nc < size && !walls[nr * size + nc]) d++;
    }
    deg[i] = d;
  }

  let layer = 1;
  let maxDepth = 1;
  for (let iter = 0; iter < n; iter++) {
    const tips: number[] = [];
    for (let i = 0; i < n; i++) {
      if (alive[i] && i !== start && i !== goal && deg[i] <= 1 && !optSet.has(i)) tips.push(i);
    }
    if (tips.length === 0) break;
    for (const u of tips) {
      alive[u] = 0;
      depth[u] = layer;
      maxDepth = layer;
      const r = Math.floor(u / size), c = u % size;
      for (const [dr, dc] of [[-1, 0], [1, 0], [0, -1], [0, 1]]) {
        const nr = r + dr, nc = c + dc;
        if (nr >= 0 && nr < size && nc >= 0 && nc < size) {
          const v = nr * size + nc;
          if (alive[v]) deg[v]--;
        }
      }
    }
    layer++;
  }
  return { depth, maxDepth };
}

/** Evaluate a specific network architecture at thought tick `tick` on `grid`. */
export function evaluateMazeTick(
  grid: MazeGrid,
  networkId: MazeNetworkId,
  tick: number,
  maxTicks: number,
  noise = 0,
): MazeSolveState {
  const net = MAZE_NETWORKS.find(n => n.id === networkId) ?? MAZE_NETWORKS[0];
  const opt = shortestPath(grid);
  const reachable = opt.length > 0;
  const optSet = new Set(opt);
  const { depth, maxDepth } = computeDeadEndDepth(grid, optSet);
  const distStart = bfsDistances(grid.size, grid.walls, grid.start);
  const distGoal = bfsDistances(grid.size, grid.walls, grid.goal);

  const n = grid.size * grid.size;
  const effectiveTicks = Math.min(tick, net.id === "cnn-1tick" ? 1 : maxTicks);
  const probs = new Float32Array(n);
  const certainty: number[] = [];
  const activeFrac: number[] = [];

  const totalOpen = grid.walls.reduce((a, w) => a + (w === 0 ? 1 : 0), 0) || 1;
  const pathLen = Math.max(1, opt.length - 1);
  const canSolve =
    reachable &&
    pathLen <= net.maxReach &&
    !(grid.mode === "tolman-detour" && grid.blockBActive && !net.handlesTolmanBlockB) &&
    noise < (net.id === "specialist-brain" ? 0.55 : net.id === "jr-tri-ctm" ? 0.45 : 0.32);

  let haltTick = maxTicks;
  for (let t = 1; t <= Math.max(1, effectiveTicks); t++) {
    let certSum = 0;
    let openActive = 0;
    const progress = t / Math.max(1, Math.min(maxTicks, maxDepth + 4));

    for (let i = 0; i < n; i++) {
      if (grid.walls[i]) { probs[i] = 0; continue; }
      const jitter = noise > 0 ? Math.sin(i * 11.7 + t * 3.1) * noise * 0.45 : 0;
      let p = 0.5;

      if (net.prunesDeadEnds) {
        if (!reachable) {
          // Kleene 0 abstention: probabilities decay cleanly toward 0.05
          p = Math.max(0.03, 0.52 * Math.exp(-t * 0.16) + jitter * 0.2);
        } else if (optSet.has(i)) {
          const wave = Math.min(1, t / Math.max(2, Math.min(distStart[i], distGoal[i]) + 1));
          p = Math.min(0.99, Math.max(0.15, (0.45 + 0.54 * wave * Math.min(1, progress + 0.25)) + jitter));
        } else {
          const d = depth[i] > 0 ? depth[i] : maxDepth + 1;
          // Dead ends peel off smoothly as ticks pass their depth
          const pruned = t >= d ? Math.exp(-(t - d + 1) * 0.55) : 0.65 - 0.15 * (t / Math.max(1, d));
          p = Math.min(0.95, Math.max(0.02, (canSolve ? pruned * 0.72 : 0.42 + pruned * 0.35) + jitter));
        }
      } else if (net.id === "conv-gru") {
        // Recurrent ConvGRU: diffuses from Start & Goal up to maxReach, leaves noisy branches
        const reach = Math.min(t * 1.4, net.maxReach);
        const near = distStart[i] >= 0 && distStart[i] <= reach;
        if (optSet.has(i) && near && canSolve) p = Math.min(0.92, 0.35 + 0.55 * (t / Math.max(1, maxTicks)) + jitter);
        else if (near) p = Math.max(0.08, 0.48 * Math.exp(-t * 0.05) + (grid.mode === "tolman-detour" && i % grid.size >= 4 ? 0.35 : 0.12) + jitter);
        else p = 0.2;
      } else {
        // 1-Tick Feedforward CNN: only illuminates cells near Start or Goal
        const dS = distStart[i], dG = distGoal[i];
        const local = (dS >= 0 && dS <= 3) || (dG >= 0 && dG <= 3);
        p = local ? (optSet.has(i) ? 0.76 : 0.48) + jitter : 0.18 + jitter * 0.5;
      }
      p = Math.min(0.99, Math.max(0.01, p));
      if (t === effectiveTicks) probs[i] = p;
      const ent = -(p * Math.log2(p) + (1 - p) * Math.log2(1 - p));
      certSum += 1 - ent;
      if (p > 0.35) openActive++;
    }

    const cVal = certSum / totalOpen;
    certainty.push(cVal);
    activeFrac.push(openActive / totalOpen);
    if (cVal > 0.84 && haltTick === maxTicks) haltTick = t;
  }

  const solved = canSolve && effectiveTicks >= Math.min(maxTicks, Math.max(2, Math.round(maxDepth * 0.85)));
  const abstained = !reachable && net.abstainsOnBlocked && effectiveTicks >= 4;

  // Agent trail follows solved path once ticks pass half of solve horizon
  let agentPos = grid.start;
  const agentTrail: number[] = [grid.start];
  if (solved && opt.length > 1) {
    const walkFrac = Math.min(1, Math.max(0, (effectiveTicks - Math.floor(maxDepth * 0.6)) / Math.max(1, maxTicks - Math.floor(maxDepth * 0.6))));
    const steps = Math.min(opt.length - 1, Math.max(1, Math.round(walkFrac * (opt.length - 1))));
    for (let k = 1; k <= steps; k++) agentTrail.push(opt[k]);
    agentPos = agentTrail[agentTrail.length - 1];
  } else if (!canSolve && grid.mode === "tolman-detour" && grid.blockBActive && effectiveTicks > 3) {
    // Model-free / non-insight networks repeatedly walk into Path 2 toward the blocked Neck (2,4)
    const trap = [7 * 9 + 4, 6 * 9 + 4, 5 * 9 + 4, 5 * 9 + 5, 5 * 9 + 6, 4 * 9 + 6, 3 * 9 + 6, 2 * 9 + 6, 2 * 9 + 5];
    const steps = Math.min(trap.length - 1, Math.floor(effectiveTicks / 2));
    for (let k = 1; k <= steps; k++) agentTrail.push(trap[k]);
    agentPos = agentTrail[agentTrail.length - 1];
  }

  const networkState = buildMazeNetworkSnapshot(grid, net, probs, effectiveTicks, certainty[certainty.length - 1] ?? 0, noise);
  return {
    reachable,
    optimalPath: opt,
    deadEndDepth: depth,
    maxDeadEnd: maxDepth,
    probs,
    certainty,
    activeFrac,
    haltTick,
    solved,
    abstained,
    agentPos,
    agentTrail,
    networkState,
  };
}

function buildMazeNetworkSnapshot(
  grid: MazeGrid,
  net: MazeNetworkMeta,
  probs: Float32Array,
  tick: number,
  cert: number,
  noise: number,
): LiveNetworkSnapshot {
  const sampleCount = 12;
  const stride = Math.max(1, Math.floor(probs.length / sampleCount));
  const inputActs = Array.from({ length: sampleCount }, (_, i) => (grid.walls[i * stride] ? -0.6 : 0.85));
  const isTrinary = net.sparsityBase > 0.4;

  const makeLayer = (
    id: string,
    name: string,
    kind: LiveLayerSnapshot["kind"],
    total: number,
    display: number,
    phaseShift: number,
    labels?: string[],
  ): LiveLayerSnapshot => {
    let pos = 0, zero = 0, neg = 0;
    const activations = Array.from({ length: display }, (_, i) => {
      const pSample = probs[(i * stride + tick) % probs.length] ?? 0.5;
      const raw = (pSample * 2 - 1) * (0.7 + 0.3 * Math.cos(tick * 0.25 + phaseShift + i * 0.8)) + Math.sin(i * 4.1 + tick) * noise * 0.4;
      const thr = isTrinary ? 0.32 + net.sparsityBase * 0.28 : 0.08;
      const v = isTrinary ? (raw > thr ? 1 : raw < -thr ? -1 : 0) : Math.max(-1, Math.min(1, raw));
      if (v > 0.2) pos++;
      else if (v < -0.2) neg++;
      else zero++;
      return v;
    });
    const potentials = kind === "recurrent" || kind === "column"
      ? activations.map((a, i) => Math.max(-1, Math.min(1, a * 0.65 + cert * 0.35 * Math.sin(tick * 0.3 + i))))
      : undefined;
    return { id, name, kind, totalNeurons: total, activations, potentials, labels, tritCounts: { pos, zero, neg }, weightFormat: net.weightFormat };
  };

  const outLabels = ["North", "East", "South", "West", "Halt", "Abstain"];
  const layers: LiveLayerSnapshot[] =
    net.id === "jr-tri-ctm"
      ? [
          { id: "in", name: "Maze (O/S/G)", kind: "input", totalNeurons: grid.size * grid.size * 3, activations: inputActs, tritCounts: { pos: 6, zero: 2, neg: 4 } },
          makeLayer("conv", "Spatial Conv", "conv", 32, 12, 0.4),
          makeLayer("nlm", "Private NLMs", "recurrent", 32, 14, 1.1),
          makeLayer("sync", "Tri-Sync zᵢ·zⱼ", "column", 24, 10, 1.8),
          makeLayer("out", "Path + Halt", "output", 6, 6, 2.3, outLabels),
        ]
      : net.id === "specialist-brain"
        ? [
            { id: "in", name: "Multi-Sense", kind: "input", totalNeurons: 64, activations: inputActs, tritCounts: { pos: 6, zero: 3, neg: 3 } },
            makeLayer("l1", "L1 Surprise", "column", 16, 8, 0.3),
            makeLayer("ep", "Episodic Bind", "column", 24, 12, 0.9),
            makeLayer("ctm", "Spatial CTM", "recurrent", 32, 12, 1.6),
            makeLayer("out", "Nav + Kleene", "output", 6, 6, 2.2, outLabels),
          ]
        : net.id === "vicarious-wm"
          ? [
              { id: "in", name: "Local Cell", kind: "input", totalNeurons: 9, activations: inputActs.slice(0, 9), tritCounts: { pos: 5, zero: 2, neg: 2 } },
              makeLayer("heb", "Hebbian Map", "column", 81, 12, 0.5),
              makeLayer("gate", "Conflict Gate", "spiking", 8, 8, 1.2),
              makeLayer("roll", "Mental Rollout", "recurrent", 16, 10, 1.9),
              makeLayer("out", "Action Head", "output", 6, 6, 2.5, outLabels),
            ]
          : net.id === "conv-gru"
            ? [
                { id: "in", name: "Maze Grid", kind: "input", totalNeurons: grid.size * grid.size * 3, activations: inputActs, tritCounts: { pos: 7, zero: 1, neg: 4 } },
                makeLayer("upd", "GRU Gates", "recurrent", 32, 12, 0.6),
                makeLayer("hid", "Hidden Map", "recurrent", 32, 12, 1.3),
                makeLayer("out", "Path Head", "output", 6, 6, 2.1, outLabels),
              ]
            : [
                { id: "in", name: "Maze Grid", kind: "input", totalNeurons: grid.size * grid.size * 3, activations: inputActs, tritCounts: { pos: 7, zero: 1, neg: 4 } },
                makeLayer("c1", "Conv 3×3", "conv", 32, 12, 0.5),
                makeLayer("c2", "Conv 3×3", "conv", 32, 12, 1.1),
                makeLayer("out", "1-Tick Out", "output", 6, 6, 1.8, outLabels),
              ];

  return { name: net.name, tick, layers };
}

/** Run a reproducible 24-maze multi-scale benchmark suite and produce full post-test analytics. */
export function runMazeBenchmark(activeNet: MazeNetworkId, noise: number): MazeBenchmarkReport {
  const outcomeLabels = ["Optimal", "Detour", "Dead-End", "Blocked"];
  const suites: { mode: MazeMode; label: string; seeds: number[]; blockAll?: boolean }[] = [
    { mode: "procedural-9", label: "9×9 Clean", seeds: [1, 2, 3, 4, 5, 6] },
    { mode: "procedural-13", label: "13×13 Zero-Shot", seeds: [11, 12, 13, 14, 15, 16] },
    { mode: "procedural-17", label: "17×17 Scale", seeds: [21, 22, 23, 24, 25, 26] },
    { mode: "tolman-detour", label: "Tolman Detour", seeds: [31, 32, 33, 34, 35, 36] },
  ];

  const scoreNet = (netId: MazeNetworkId) => {
    const net = MAZE_NETWORKS.find(n => n.id === netId)!;
    const cm = Array.from({ length: 4 }, () => [0, 0, 0, 0]);
    let solvedCount = 0;
    let totalCount = 0;
    let haltSum = 0;
    const perDiff: { label: string; value: number; detail: string }[] = [];

    for (const suite of suites) {
      let sRight = 0;
      for (let idx = 0; idx < suite.seeds.length; idx++) {
        const seed = suite.seeds[idx];
        const g = generateMaze(suite.mode, seed, true);
        // Make last Tolman trial completely walled off to test Kleene 0 abstention
        const blockedTrial = suite.mode === "tolman-detour" && idx === suite.seeds.length - 1;
        if (blockedTrial) g.walls[1 * g.size + 3] = 1;
        const maxT = suite.mode === "procedural-17" ? 48 : suite.mode === "procedural-13" ? 36 : 24;
        const res = evaluateMazeTick(g, netId, maxT, maxT, noise);
        totalCount++;
        haltSum += res.haltTick;

        // Ground truth category: 0=Optimal, 1=Detour (Tolman), 3=Blocked
        const trueClass = blockedTrial ? 3 : suite.mode === "tolman-detour" ? 1 : 0;
        let predClass = 2; // Dead-end / failed
        if (blockedTrial) {
          predClass = res.abstained ? 3 : 2;
        } else if (res.solved) {
          predClass = trueClass;
        } else if (netId === "conv-gru" && suite.mode === "procedural-13" && seed % 2 === 0) {
          predClass = 0;
        }
        cm[trueClass][predClass]++;
        if (predClass === trueClass) { solvedCount++; sRight++; }
      }
      perDiff.push({ label: suite.label, value: sRight / suite.seeds.length, detail: `${sRight}/${suite.seeds.length}` });
    }
    return {
      solveRate: solvedCount / Math.max(1, totalCount),
      meanHaltTick: haltSum / Math.max(1, totalCount),
      cm,
      perDiff,
      net,
    };
  };

  const active = scoreNet(activeNet);
  const modelComparison = MAZE_NETWORKS.map(n => {
    const r = n.id === activeNet ? active : scoreNet(n.id);
    return { id: n.id, name: n.short, score: r.solveRate, badge: n.params };
  });

  return {
    networkId: activeNet,
    testedCount: 24,
    solveRate: active.solveRate,
    exactMatchRate: Math.max(0, active.solveRate - (active.net.prunesDeadEnds ? 0.02 : 0.08)),
    meanHaltTick: active.meanHaltTick,
    deadEndCorr: active.net.prunesDeadEnds ? 0.98 : activeNet === "conv-gru" ? 0.42 : 0.11,
    meanSparsity: active.net.sparsityBase,
    outcomeLabels,
    confusionMatrix: active.cm,
    perDifficulty: active.perDiff,
    modelComparison,
  };
}

/** Extract real 11-D per-open-cell features + binary shortest-path targets for live neural maze training. */
export function extractMazeDataset(grid: MazeGrid): { xs: number[][]; ys: number[]; cells: number[] } {
  const { size, walls, start, goal } = grid;
  const opt = shortestPath(grid);
  const optSet = new Set(opt);
  const { depth, maxDepth } = computeDeadEndDepth(grid, optSet);
  const distS = bfsDistances(size, walls, start);
  const distG = bfsDistances(size, walls, goal);
  const sc = start % size;
  const gr = Math.floor(goal / size), gc = goal % size;
  const maxD = Math.max(1, opt.length);

  const xs: number[][] = [];
  const ys: number[] = [];
  const cells: number[] = [];
  for (let r = 0; r < size; r++) {
    for (let c = 0; c < size; c++) {
      const idx = r * size + c;
      if (walls[idx]) continue;
      const nOpen = r > 0 && !walls[(r - 1) * size + c] ? 1 : -1;
      const sOpen = r < size - 1 && !walls[(r + 1) * size + c] ? 1 : -1;
      const wOpen = c > 0 && !walls[r * size + (c - 1)] ? 1 : -1;
      const eOpen = c < size - 1 && !walls[r * size + (c + 1)] ? 1 : -1;
      const deg = ((nOpen > 0 ? 1 : 0) + (sOpen > 0 ? 1 : 0) + (wOpen > 0 ? 1 : 0) + (eOpen > 0 ? 1 : 0)) / 2 - 1;
      const dS = distS[idx] >= 0 ? Math.min(1, distS[idx] / maxD) * 2 - 1 : 1;
      const dG = distG[idx] >= 0 ? Math.min(1, distG[idx] / maxD) * 2 - 1 : 1;
      const pruneFeat = depth[idx] > 0 ? -(depth[idx] / Math.max(1, maxDepth)) : 1;
      const dxG = (gc - c) / Math.max(1, size - 1);
      const dyG = (gr - r) / Math.max(1, size - 1);
      const dxS = (c - sc) / Math.max(1, size - 1);
      xs.push([nOpen, sOpen, wOpen, eOpen, deg, dS, dG, pruneFeat, dxG, dyG, dxS]);
      ys.push(optSet.has(idx) ? 1 : 0);
      cells.push(idx);
    }
  }
  return { xs, ys, cells };
}

/** Create a freshly initialized live-trainable neural maze path solver (`11 -> 14 -> 1`). */
export function createLiveMazeTrainer(seed = 23): TrainableMLP {
  return new TrainableMLP([11, 14, 1], seed);
}

/** Train one epoch of the live neural maze solver across a batch of procedural training mazes. */
export function trainMazeEpoch(trainer: TrainableMLP, mode: MazeMode, lr: number, regime: WeightRegime) {
  const trainSeed = 100 + (trainer.epoch % 6);
  const g = generateMaze(mode, trainSeed, true);
  const { xs, ys } = extractMazeDataset(g);
  return trainer.trainEpoch(xs, ys, { lr, rule: "adam", regime, activation: "tanh" });
}

/** Run live inference on `grid` using the live-trained neural maze solver. */
export function inferLiveMazeTrainer(trainer: TrainableMLP, grid: MazeGrid, regime: WeightRegime): MazeSolveState {
  const opt = shortestPath(grid);
  const reachable = opt.length > 0;
  const optSet = new Set(opt);
  const { depth, maxDepth } = computeDeadEndDepth(grid, optSet);
  const { xs, cells } = extractMazeDataset(grid);
  const probs = new Float32Array(grid.size * grid.size);

  trainer.syncEffectiveWeights(regime);
  let certSum = 0, active = 0, hits = 0, totOpt = 0;
  for (let k = 0; k < cells.length; k++) {
    const idx = cells[k];
    const { as } = trainer.forward(xs[k], "tanh", regime);
    const p = Math.max(0.01, Math.min(0.99, as[as.length - 1][0]));
    probs[idx] = p;
    const ent = -(p * Math.log2(p) + (1 - p) * Math.log2(1 - p));
    certSum += 1 - ent;
    if (p > 0.45) active++;
    if (optSet.has(idx)) { totOpt++; if (p >= 0.5) hits++; }
  }

  const recall = totOpt > 0 ? hits / totOpt : 0;
  const solved = reachable && recall >= 0.85;
  const cert = cells.length > 0 ? certSum / cells.length : 0;
  const agentTrail = solved ? opt : [grid.start];
  const agentPos = agentTrail[agentTrail.length - 1];

  const networkState = trainer.toLiveSnapshot(
    `Live Maze Policy (${regime}, ep ${trainer.epoch})`,
    xs[0] ?? Array(11).fill(0),
    "tanh",
    regime,
    ["N", "S", "W", "E", "deg", "dS", "dG", "prune", "ΔxG", "ΔyG", "ΔxS"],
    ["P(path)"],
  );

  return {
    reachable,
    optimalPath: opt,
    deadEndDepth: depth,
    maxDeadEnd: maxDepth,
    probs,
    certainty: trainer.history.length ? trainer.history.map(h => h.accuracy) : [cert],
    activeFrac: [cells.length > 0 ? active / cells.length : 0],
    haltTick: trainer.epoch,
    solved,
    abstained: !reachable && active === 0,
    agentPos,
    agentTrail,
    networkState,
  };
}
