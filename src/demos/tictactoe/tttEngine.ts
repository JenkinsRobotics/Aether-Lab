import type { LiveEdge, LiveLayerSnapshot, LiveNetworkSnapshot } from "../../kit/LiveNetworkCanvas";

export type Cell = 0 | 1 | -1; // 0 empty, 1 = X, -1 = O
export type TTTRegime = "float32" | "bitnet-b158";

export const LINES: [number, number, number][] = [
  [0, 1, 2], [3, 4, 5], [6, 7, 8],
  [0, 3, 6], [1, 4, 7], [2, 5, 8],
  [0, 4, 8], [2, 4, 6],
];

export function checkWinner(b: readonly Cell[]): Cell | "draw" | null {
  for (const [a, c, d] of LINES) {
    if (b[a] !== 0 && b[a] === b[c] && b[a] === b[d]) return b[a];
  }
  return b.every(v => v !== 0) ? "draw" : null;
}

export function legalMoves(b: readonly Cell[]): number[] {
  const out: number[] = [];
  for (let i = 0; i < 9; i++) if (b[i] === 0) out.push(i);
  return out;
}

function makeRng(seed: number) {
  let s = (seed >>> 0) || 1;
  return () => {
    s = (Math.imul(1664525, s) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

/**
 * Encode the 3x3 board from `side`'s perspective into 18 raw binary board neurons:
 * [0..8] = my marks (1 where b[i] === side), [9..17] = opponent marks (1 where b[i] === -side).
 * Pure spatial board representation — zero hardcoded Tic-Tac-Toe rules or line heuristics.
 */
export function encodeBoard(b: readonly Cell[], side: 1 | -1): Float32Array {
  const x = new Float32Array(18);
  for (let i = 0; i < 9; i++) {
    if (b[i] === side) x[i] = 1;
    else if (b[i] === -side) x[9 + i] = 1;
  }
  return x;
}

/** Real 2-layer neural value network (`18 -> H -> 1`, Float32 or BitNet b1.58 STE ternary) for Tic-Tac-Toe. */
export class DualTTTNet {
  readonly label: string;
  readonly side: 1 | -1;
  readonly inDim = 18;
  readonly hidDim = 36;
  regime: TTTRegime;

  w1: Float32Array; // hidDim * inDim
  b1: Float32Array; // hidDim
  w2: Float32Array; // hidDim
  b2: number;

  // Compact self-play experience replay ring buffer so co-evolving nets don't catastrophically forget openings
  private replayX: Float32Array[] = [];
  private replayY: number[] = [];
  private replayPtr = 0;
  private readonly replayCap = 240;

  // Adam first/second moments for crisp, stable TD self-play convergence
  private mW1: Float32Array;
  private vW1: Float32Array;
  private mB1: Float32Array;
  private vB1: Float32Array;
  private mW2: Float32Array;
  private vW2: Float32Array;
  private mB2 = 0;
  private vB2 = 0;
  private adamStep = 0;

  // Cached effective weights for BitNet b1.58 quantized forward passes
  private effW1: Float32Array;
  private effW2: Float32Array;
  private dirty = true;

  updates = 0;

  constructor(label: string, side: 1 | -1, seed: number, regime: TTTRegime = "float32") {
    this.label = label;
    this.side = side;
    this.regime = regime;
    const rng = makeRng(seed);
    const s1 = Math.sqrt(2 / (this.inDim + this.hidDim));
    const s2 = Math.sqrt(2 / (this.hidDim + 1));

    this.w1 = new Float32Array(this.hidDim * this.inDim);
    this.b1 = new Float32Array(this.hidDim);
    this.w2 = new Float32Array(this.hidDim);
    this.b2 = 0;

    for (let i = 0; i < this.w1.length; i++) this.w1[i] = (rng() * 2 - 1) * s1;
    for (let i = 0; i < this.w2.length; i++) this.w2[i] = (rng() * 2 - 1) * s2;

    this.mW1 = new Float32Array(this.w1.length);
    this.vW1 = new Float32Array(this.w1.length);
    this.mB1 = new Float32Array(this.hidDim);
    this.vB1 = new Float32Array(this.hidDim);
    this.mW2 = new Float32Array(this.hidDim);
    this.vW2 = new Float32Array(this.hidDim);

    this.effW1 = new Float32Array(this.w1.length);
    this.effW2 = new Float32Array(this.hidDim);
    this.syncEffective();
  }

  setRegime(next: TTTRegime) {
    if (this.regime !== next) {
      this.regime = next;
      this.dirty = true;
      this.syncEffective();
    }
  }

  private syncEffective() {
    if (!this.dirty) return;
    if (this.regime === "bitnet-b158") {
      let sum1 = 0;
      for (let i = 0; i < this.w1.length; i++) sum1 += Math.abs(this.w1[i]);
      const sc1 = Math.max(1e-4, sum1 / this.w1.length);
      for (let i = 0; i < this.w1.length; i++) {
        const q = Math.max(-1, Math.min(1, Math.round(this.w1[i] / sc1)));
        this.effW1[i] = q * sc1;
      }
      let sum2 = 0;
      for (let i = 0; i < this.w2.length; i++) sum2 += Math.abs(this.w2[i]);
      const sc2 = Math.max(1e-4, sum2 / this.w2.length);
      for (let i = 0; i < this.w2.length; i++) {
        const q = Math.max(-1, Math.min(1, Math.round(this.w2[i] / sc2)));
        this.effW2[i] = q * sc2;
      }
    } else {
      this.effW1.set(this.w1);
      this.effW2.set(this.w2);
    }
    this.dirty = false;
  }

  /** Run exact neural forward pass on an encoded 18-neuron board vector. */
  forward(x: Float32Array): { hidden: Float32Array; value: number } {
    this.syncEffective();
    const h = new Float32Array(this.hidDim);
    for (let j = 0; j < this.hidDim; j++) {
      let sum = this.b1[j];
      const off = j * this.inDim;
      for (let i = 0; i < this.inDim; i++) {
        if (x[i] !== 0) sum += this.effW1[off + i] * x[i];
      }
      h[j] = Math.tanh(sum);
    }
    let out = this.b2;
    for (let j = 0; j < this.hidDim; j++) out += this.effW2[j] * h[j];
    return { hidden: h, value: Math.tanh(out) };
  }

  evaluateBoard(b: readonly Cell[]): number {
    return this.forward(encodeBoard(b, this.side)).value;
  }

  /** Score every legal move by running a real forward pass on each candidate afterstate. */
  moveValues(b: readonly Cell[]): (number | null)[] {
    const out: (number | null)[] = new Array(9).fill(null);
    for (let i = 0; i < 9; i++) {
      if (b[i] !== 0) continue;
      const nb = b.slice() as Cell[];
      nb[i] = this.side;
      out[i] = this.evaluateBoard(nb);
    }
    return out;
  }

  /** Choose a move using the network's real value head (multiplied by `goal` = +1 WIN or -1 LOSE). */
  chooseMove(b: readonly Cell[], goal: 1 | -1 = 1, explore = 0, rng?: () => number): { move: number; values: (number | null)[] } {
    const legal = legalMoves(b);
    const values = this.moveValues(b);
    if (!legal.length) return { move: -1, values };
    const r = rng ?? Math.random;
    if (explore > 0 && r() < explore) {
      return { move: legal[Math.floor(r() * legal.length)], values };
    }
    let best = legal[0];
    let bestScore = -Infinity;
    for (const idx of legal) {
      const sc = goal * (values[idx] ?? 0) + (r() - 0.5) * 1e-4;
      if (sc > bestScore) {
        bestScore = sc;
        best = idx;
      }
    }
    return { move: best, values };
  }

  /** Store self-play transitions in replay buffer and run a mini-batch Adam+STE update on this network's weights. */
  trainTrajectory(states: Float32Array[], targets: number[], lr = 0.015, rng?: () => number) {
    if (!states.length) return;
    for (let t = 0; t < states.length; t++) {
      if (this.replayX.length < this.replayCap) {
        this.replayX.push(states[t]);
        this.replayY.push(targets[t]);
      } else {
        this.replayX[this.replayPtr] = states[t];
        this.replayY[this.replayPtr] = targets[t];
        this.replayPtr = (this.replayPtr + 1) % this.replayCap;
      }
    }

    // Combine current game's states with a replay mini-batch for stable co-evolution
    const batchX: Float32Array[] = [...states];
    const batchY: number[] = [...targets];
    const r = rng ?? Math.random;
    const extra = Math.min(20, this.replayX.length);
    for (let k = 0; k < extra; k++) {
      const idx = Math.floor(r() * this.replayX.length);
      batchX.push(this.replayX[idx]);
      batchY.push(this.replayY[idx]);
    }

    const gW1 = new Float32Array(this.w1.length);
    const gB1 = new Float32Array(this.hidDim);
    const gW2 = new Float32Array(this.hidDim);
    let gB2 = 0;

    for (let t = 0; t < batchX.length; t++) {
      const x = batchX[t];
      const { hidden, value } = this.forward(x);
      // MSE loss = 0.5 * (value - target)^2 -> dL/dz_out = (value - target) * (1 - value^2)
      const err = value - batchY[t];
      const dOut = err * (1 - value * value + 0.05); // slight leaky slope avoids tanh saturation stalls
      gB2 += dOut;
      for (let j = 0; j < this.hidDim; j++) {
        gW2[j] += dOut * hidden[j];
        const dh = dOut * this.effW2[j] * (1 - hidden[j] * hidden[j] + 0.02);
        gB1[j] += dh;
        const off = j * this.inDim;
        for (let i = 0; i < this.inDim; i++) {
          if (x[i] !== 0) gW1[off + i] += dh * x[i];
        }
      }
    }

    const invN = 1 / batchX.length;
    this.adamStep++;
    const b1 = 0.9, b2 = 0.999, eps = 1e-8;
    const bc1 = 1 - Math.pow(b1, this.adamStep);
    const bc2 = 1 - Math.pow(b2, this.adamStep);

    for (let i = 0; i < this.w1.length; i++) {
      const g = gW1[i] * invN;
      this.mW1[i] = b1 * this.mW1[i] + (1 - b1) * g;
      this.vW1[i] = b2 * this.vW1[i] + (1 - b2) * g * g;
      this.w1[i] -= (lr * (this.mW1[i] / bc1)) / (Math.sqrt(this.vW1[i] / bc2) + eps);
    }
    for (let j = 0; j < this.hidDim; j++) {
      const gb = gB1[j] * invN;
      this.mB1[j] = b1 * this.mB1[j] + (1 - b1) * gb;
      this.vB1[j] = b2 * this.vB1[j] + (1 - b2) * gb * gb;
      this.b1[j] -= (lr * (this.mB1[j] / bc1)) / (Math.sqrt(this.vB1[j] / bc2) + eps);

      const gw = gW2[j] * invN;
      this.mW2[j] = b1 * this.mW2[j] + (1 - b1) * gw;
      this.vW2[j] = b2 * this.vW2[j] + (1 - b2) * gw * gw;
      this.w2[j] -= (lr * (this.mW2[j] / bc1)) / (Math.sqrt(this.vW2[j] / bc2) + eps);
    }
    const gb2 = gB2 * invN;
    this.mB2 = b1 * this.mB2 + (1 - b1) * gb2;
    this.vB2 = b2 * this.vB2 + (1 - b2) * gb2 * gb2;
    this.b2 -= (lr * (this.mB2 / bc1)) / (Math.sqrt(this.vB2 / bc2) + eps);

    this.dirty = true;
    this.updates++;
  }

  /** Build a genuine fire-and-hold LiveNetworkSnapshot of this neural network on the current board. */
  toSnapshot(b: readonly Cell[], goal: 1 | -1, tick: number, activityLabel: string): LiveNetworkSnapshot {
    const x = encodeBoard(b, this.side);
    const { hidden, value } = this.forward(x);
    const mvVals = this.moveValues(b);

    // Compact 9-square board view (+1 my mark, -1 opp mark, 0 empty) for clean 9 -> 14 -> 1/9 layout
    const boardActs = b.map(c => (c === this.side ? 1 : c === -this.side ? -1 : 0));
    const hidShown = Array.from(hidden.slice(0, 14));
    const countTrits = (arr: readonly number[]) => ({
      pos: arr.filter(v => v > 0.25).length,
      zero: arr.filter(v => Math.abs(v) <= 0.25).length,
      neg: arr.filter(v => v < -0.25).length,
    });

    const layers: LiveLayerSnapshot[] = [
      {
        id: "board",
        name: "Board (18→9)",
        kind: "input",
        totalNeurons: 18,
        activations: boardActs,
        labels: b.map((c, i) => (c === 1 ? "X" : c === -1 ? "O" : `·${i + 1}`)),
        tritCounts: countTrits(boardActs),
      },
      {
        id: "hid",
        name: this.regime === "bitnet-b158" ? "BitNet Hid (36)" : "MLP Hidden (36)",
        kind: "dense",
        totalNeurons: this.hidDim,
        activations: hidShown,
        tritCounts: countTrits(Array.from(hidden)),
        weightFormat: this.regime === "bitnet-b158" ? "1.58-bit {-1,0,+1}" : "float32",
        params: this.w1.length + this.hidDim,
      },
      {
        id: "val",
        name: "Value Head",
        kind: "gate",
        totalNeurons: 1,
        activations: [goal * value],
        labels: [`V=${(goal * value >= 0 ? "+" : "") + (goal * value).toFixed(2)}`],
        tritCounts: countTrits([goal * value]),
        weightFormat: this.regime === "bitnet-b158" ? "1.58-bit" : "float32",
        params: this.hidDim + 1,
      },
      {
        id: "moves",
        name: "Move Scores",
        kind: "output",
        totalNeurons: 9,
        activations: mvVals.map(v => (v === null ? 0 : Math.max(-1, Math.min(1, goal * v)))),
        labels: mvVals.map((v, i) => (v === null ? `#${i + 1} ·` : `#${i + 1} ${goal * v >= 0 ? "+" : ""}${(goal * v).toFixed(2)}`)),
        tritCounts: countTrits(mvVals.map(v => (v === null ? 0 : goal * v))),
      },
    ];

    // Real learned edges between board inputs -> hidden -> value head
    const edges: LiveEdge[] = [];
    for (let j = 0; j < 14; j++) {
      const off = j * this.inDim;
      for (let i = 0; i < 9; i++) {
        const w = b[i] === this.side ? this.effW1[off + i] : b[i] === -this.side ? this.effW1[off + 9 + i] : (this.effW1[off + i] - this.effW1[off + 9 + i]) * 0.25;
        const sig = boardActs[i] !== 0 ? Math.max(-1, Math.min(1, w * boardActs[i] * 1.4)) : 0;
        if (Math.abs(sig) > 0.14) {
          edges.push({ fromLayer: 0, fromIdx: i, toLayer: 1, toIdx: j, weight: Math.sign(w), signal: sig });
        }
      }
      const sig2 = Math.max(-1, Math.min(1, this.effW2[j] * hidden[j] * goal * 1.5));
      if (Math.abs(sig2) > 0.08) {
        edges.push({ fromLayer: 1, fromIdx: j, toLayer: 2, toIdx: 0, weight: Math.sign(this.effW2[j] * goal), signal: sig2 });
      }
    }
    for (let m = 0; m < 9; m++) {
      const v = mvVals[m];
      if (v !== null) {
        edges.push({ fromLayer: 2, fromIdx: 0, toLayer: 3, toIdx: m, weight: Math.sign(goal * v || 1), signal: Math.max(-1, Math.min(1, goal * v)) });
      }
    }

    return {
      name: `${this.label} (${this.regime})`,
      tick,
      layers,
      edges,
      mode: "hold",
      activityLabel,
    };
  }
}

export type DualHistoryPoint = {
  games: number;
  xWinRate: number;
  drawRate: number;
  oWinRate: number;
  xLossVsRand: number;
  oLossVsRand: number;
};

/**
 * Dual Neural Network Tic-Tac-Toe Arena:
 * Two independent neural networks (Network X vs Network O) play against each other,
 * learn simultaneously via TD(λ) self-play, can be fast-forwarded thousands of games,
 * and can be challenged directly by the human on either side.
 */
export class DualTTTArena {
  netX: DualTTTNet;
  netO: DualTTTNet;
  gamesPlayed = 0;
  totalXWins = 0;
  totalDraws = 0;
  totalOWins = 0;
  history: DualHistoryPoint[] = [];

  // Live watched-match state
  liveBoard: Cell[] = [0, 0, 0, 0, 0, 0, 0, 0, 0];
  liveTurn: 1 | -1 = 1;
  lastMover: 1 | -1 = 1;
  lastMoveIdx: number | null = null;
  lastCandidateScores: (number | null)[] = new Array(9).fill(null);
  private liveTrajX: Float32Array[] = [];
  private liveTrajO: Float32Array[] = [];
  private rng = makeRng(202607);

  constructor(regimeX: TTTRegime = "float32", regimeO: TTTRegime = "bitnet-b158") {
    this.netX = new DualTTTNet("Network X", 1, 101, regimeX);
    this.netO = new DualTTTNet("Network O", -1, 709, regimeO);
  }

  private applyTrajectoryUpdate(net: DualTTTNet, states: Float32Array[], outcome: number, lr: number) {
    if (!states.length) return;
    const targets = new Array<number>(states.length);
    const gamma = 0.95;
    const lambda = 0.75;
    let nextTarget = outcome;
    for (let t = states.length - 1; t >= 0; t--) {
      targets[t] = nextTarget;
      const vHere = net.forward(states[t]).value;
      nextTarget = gamma * (lambda * nextTarget + (1 - lambda) * vHere);
    }
    net.trainTrajectory(states, targets, lr, this.rng);
  }

  /** Run one complete training match where Network X and Network O play against each other. */
  playSelfPlayGame(learn = true): Cell | "draw" {
    const b: Cell[] = [0, 0, 0, 0, 0, 0, 0, 0, 0];
    let turn: 1 | -1 = 1;
    const statesX: Float32Array[] = [];
    const statesO: Float32Array[] = [];

    // Smooth exploration decay so both nets explore diverse lines early and sharpen late
    const explore = Math.max(0.08, 0.34 * Math.exp(-this.gamesPlayed / 1400));
    const lr = Math.max(0.008, 0.022 * Math.exp(-this.gamesPlayed / 4000));

    let winner: Cell | "draw" | null = null;
    while (winner === null) {
      const activeNet = turn === 1 ? this.netX : this.netO;
      // 15% of opponent turns use a noisy random-tactical probe so both networks learn to punish rare blunders too
      let mv = -1;
      if (learn && this.rng() < 0.08) {
        const leg = legalMoves(b);
        mv = leg[Math.floor(this.rng() * leg.length)];
      } else {
        mv = activeNet.chooseMove(b, 1, learn ? explore : 0, this.rng).move;
      }
      b[mv] = turn;
      if (turn === 1) statesX.push(encodeBoard(b, 1));
      else statesO.push(encodeBoard(b, -1));
      winner = checkWinner(b);
      turn = (turn === 1 ? -1 : 1) as 1 | -1;
    }

    if (learn) {
      const rX = winner === 1 ? 1 : winner === -1 ? -1 : 0;
      const rO = -rX;
      this.applyTrajectoryUpdate(this.netX, statesX, rX, lr);
      this.applyTrajectoryUpdate(this.netO, statesO, rO, lr);
    }

    this.gamesPlayed++;
    if (winner === 1) this.totalXWins++;
    else if (winner === -1) this.totalOWins++;
    else this.totalDraws++;
    return winner;
  }

  /** Advance the live visual match between Network X and Network O by ONE move. */
  stepWatchMatch(learn = true): { winner: Cell | "draw" | null; mover: 1 | -1; moveIdx: number | null } {
    const existing = checkWinner(this.liveBoard);
    if (existing !== null) {
      this.liveBoard = [0, 0, 0, 0, 0, 0, 0, 0, 0];
      this.liveTurn = 1;
      this.liveTrajX = [];
      this.liveTrajO = [];
      this.lastMoveIdx = null;
      this.lastCandidateScores = new Array(9).fill(null);
      return { winner: null, mover: 1, moveIdx: null };
    }

    const mover = this.liveTurn;
    const net = mover === 1 ? this.netX : this.netO;
    const explore = learn ? Math.max(0.06, 0.25 * Math.exp(-this.gamesPlayed / 1400)) : 0;
    const { move, values } = net.chooseMove(this.liveBoard, 1, explore, this.rng);
    if (move < 0) return { winner: "draw", mover, moveIdx: null };

    this.liveBoard = this.liveBoard.slice() as Cell[];
    this.liveBoard[move] = mover;
    this.lastMover = mover;
    this.lastMoveIdx = move;
    this.lastCandidateScores = values;

    if (mover === 1) this.liveTrajX.push(encodeBoard(this.liveBoard, 1));
    else this.liveTrajO.push(encodeBoard(this.liveBoard, -1));

    const winner = checkWinner(this.liveBoard);
    if (winner !== null) {
      const rX = winner === 1 ? 1 : winner === -1 ? -1 : 0;
      if (learn) {
        const lr = Math.max(0.008, 0.022 * Math.exp(-this.gamesPlayed / 4000));
        this.applyTrajectoryUpdate(this.netX, this.liveTrajX, rX, lr);
        this.applyTrajectoryUpdate(this.netO, this.liveTrajO, -rX, lr);
      }
      this.gamesPlayed++;
      if (winner === 1) this.totalXWins++;
      else if (winner === -1) this.totalOWins++;
      else this.totalDraws++;
    } else {
      this.liveTurn = (mover === 1 ? -1 : 1) as 1 | -1;
    }
    return { winner, mover, moveIdx: move };
  }

  /** Fast-forward N self-play games between Network X and Network O, recording learning checkpoints. */
  fastForward(games: number): DualHistoryPoint {
    const chunks = Math.max(1, Math.min(10, Math.floor(games / 100) || 1));
    const perChunk = Math.max(1, Math.round(games / chunks));
    let lastPt: DualHistoryPoint = { games: this.gamesPlayed, xWinRate: 0.5, drawRate: 0.15, oWinRate: 0.35, xLossVsRand: 0.35, oLossVsRand: 0.45 };

    for (let c = 0; c < chunks; c++) {
      let xw = 0, dr = 0, ow = 0;
      for (let i = 0; i < perChunk; i++) {
        const w = this.playSelfPlayGame(true);
        if (w === 1) xw++;
        else if (w === -1) ow++;
        else dr++;
      }
      const evX = this.evaluateNetVsRandom(this.netX, 50, 1);
      const evO = this.evaluateNetVsRandom(this.netO, 50, 1);
      lastPt = {
        games: this.gamesPlayed,
        xWinRate: xw / perChunk,
        drawRate: dr / perChunk,
        oWinRate: ow / perChunk,
        xLossVsRand: evX.loss,
        oLossVsRand: evO.loss,
      };
      this.history.push(lastPt);
    }
    return lastPt;
  }

  /** Evaluate either Network X or Network O against a deterministic random opponent (with optional Goal Flip). */
  evaluateNetVsRandom(net: DualTTTNet, nGames = 80, goal: 1 | -1 = 1): { win: number; draw: number; loss: number } {
    const erng = makeRng(4242 + (net.side === 1 ? 11 : 73) + (goal < 0 ? 500 : 0));
    let win = 0, draw = 0, loss = 0;
    for (let g = 0; g < nGames; g++) {
      const b: Cell[] = [0, 0, 0, 0, 0, 0, 0, 0, 0];
      let turn: 1 | -1 = 1; // Standard Tic-Tac-Toe: X moves first
      while (true) {
        let mv = -1;
        if (turn === net.side) {
          mv = net.chooseMove(b, goal, 0, erng).move;
        } else {
          const leg = legalMoves(b);
          mv = leg[Math.floor(erng() * leg.length)];
        }
        b[mv] = turn;
        const w = checkWinner(b);
        if (w !== null) {
          if (w === net.side) win++;
          else if (w === -net.side) loss++;
          else draw++;
          break;
        }
        turn = (turn === 1 ? -1 : 1) as 1 | -1;
      }
    }
    return { win: win / nGames, draw: draw / nGames, loss: loss / nGames };
  }
}
