import { useEffect, useMemo, useRef, useState } from "react";
import { AetherIcon, Button, FieldRow } from "@aether/ui";
import type { LessonView } from "../../App";
import { FiringDistributionChart, MultiCurveChart } from "../../kit/AnalyticsCharts";
import type { LiveNetworkSnapshot, NeuronPick } from "../../kit/LiveNetworkCanvas";
import { useTicker } from "../../kit/useTicker";
import { buildDiscoveryLesson } from "../../labs-kit/DiscoveryLesson";
import {
  DualTTTArena,
  checkWinner,
  type Cell,
  type TTTRegime,
} from "./tttEngine";

type ArenaMode = "watch" | "play-vs-o" | "play-vs-x";

/** Interactive Demo — Dual Neural Network Tic-Tac-Toe Arena (Network X vs Network O self-play, fast-forward & human challenge). */
export function useTicTacToeDemo(): LessonView {
  const [slide, setSlide] = useState(0);
  const [mode, setMode] = useState<ArenaMode>("watch");
  const [watching, setWatching] = useState(true);
  const [watchHz, setWatchHz] = useState(2); // 1x = 1.5Hz, 4x = 5Hz, 15x = 16Hz
  const [learnWhileWatching, setLearnWhileWatching] = useState(true);
  const [regimeX, setRegimeX] = useState<TTTRegime>("float32");
  const [regimeO, setRegimeO] = useState<TTTRegime>("bitnet-b158");
  const [inspectSide, setInspectSide] = useState<"active" | "x" | "o">("active");
  const [aiGoal, setAiGoal] = useState<1 | -1>(1);
  const [flippedGoal, setFlippedGoal] = useState(false);

  // Human-vs-AI board state
  const [humanBoard, setHumanBoard] = useState<Cell[]>([0, 0, 0, 0, 0, 0, 0, 0, 0]);
  const [humanLastMove, setHumanLastMove] = useState<number | null>(null);
  const [humanStatus, setHumanStatus] = useState("Click any empty square to play against the trained neural network.");

  const [ver, setVer] = useState(0);
  const [evalX, setEvalX] = useState({ win: 0.58, draw: 0.08, loss: 0.34 });
  const [evalO, setEvalO] = useState({ win: 0.44, draw: 0.1, loss: 0.46 });
  const [picked, setPicked] = useState<NeuronPick>(null);
  const [focusLayer, setFocusLayer] = useState<number | null>(null);
  const [zoom, setZoom] = useState(1);
  const [showWires, setShowWires] = useState(true);

  const arenaRef = useRef<DualTTTArena>(null!);
  arenaRef.current ??= new DualTTTArena("float32", "bitnet-b158");
  const arena = arenaRef.current;

  const refreshEvals = () => {
    setEvalX(arena.evaluateNetVsRandom(arena.netX, 80, 1));
    setEvalO(arena.evaluateNetVsRandom(arena.netO, 80, 1));
  };

  // Step-by-step watched self-play loop (only ticks in Watch mode when playing)
  useTicker(
    mode === "watch" && watching,
    watchHz,
    () => {
      const res = arena.stepWatchMatch(learnWhileWatching);
      if (res.winner !== null && arena.gamesPlayed % 5 === 0) refreshEvals();
      setVer(v => v + 1);
    },
    () => {},
  );

  // When switching into "Play vs Net X (You = O)", let Network X make the opening move on a fresh board
  const startHumanMode = (target: "play-vs-o" | "play-vs-x") => {
    setMode(target);
    setWatching(false);
    const fresh: Cell[] = [0, 0, 0, 0, 0, 0, 0, 0, 0];
    if (target === "play-vs-x") {
      const { move, values } = arena.netX.chooseMove(fresh, aiGoal, 0);
      if (move >= 0) {
        fresh[move] = 1;
        setHumanLastMove(move);
        const v = values[move] ?? 0;
        setHumanStatus(`Network X (${arena.netX.regime}) opened on #${move + 1} (V = ${v >= 0 ? "+" : ""}${v.toFixed(2)}). Your turn (O).`);
      }
    } else {
      setHumanLastMove(null);
      setHumanStatus(`Your turn (X) against trained Network O (${arena.netO.regime}, ${arena.gamesPlayed} self-play games).`);
    }
    setHumanBoard(fresh);
    setVer(v => v + 1);
  };

  // Re-sync regimes without losing games
  useEffect(() => {
    arena.netX.setRegime(regimeX);
    arena.netO.setRegime(regimeO);
    setVer(v => v + 1);
  }, [regimeX, regimeO, arena]);

  const fastForward = (games: number) => {
    arena.fastForward(games);
    refreshEvals();
    setVer(v => v + 1);
  };

  const resetArena = (rx = regimeX, ro = regimeO) => {
    arenaRef.current = new DualTTTArena(rx, ro);
    setHumanBoard([0, 0, 0, 0, 0, 0, 0, 0, 0]);
    setHumanLastMove(null);
    setEvalX(arenaRef.current.evaluateNetVsRandom(arenaRef.current.netX, 80, 1));
    setEvalO(arenaRef.current.evaluateNetVsRandom(arenaRef.current.netO, 80, 1));
    setVer(v => v + 1);
  };

  const playHumanCell = (idx: number) => {
    if (mode === "watch") return;
    if (humanBoard[idx] !== 0 || checkWinner(humanBoard) !== null) return;

    const humanSide: 1 | -1 = mode === "play-vs-o" ? 1 : -1;
    const aiSide: 1 | -1 = humanSide === 1 ? -1 : 1;
    const aiNet = aiSide === 1 ? arena.netX : arena.netO;

    const next = humanBoard.slice() as Cell[];
    next[idx] = humanSide;
    let w = checkWinner(next);
    if (w === null) {
      const { move, values } = aiNet.chooseMove(next, aiGoal, 0);
      if (move >= 0) {
        next[move] = aiSide;
        setHumanLastMove(move);
        w = checkWinner(next);
        const v = values[move] ?? 0;
        if (w === null) {
          setHumanStatus(`${aiNet.label} (${aiNet.regime}) played #${move + 1} (V = ${v >= 0 ? "+" : ""}${v.toFixed(2)}). Your turn.`);
        }
      }
    } else {
      setHumanLastMove(idx);
    }

    if (w === humanSide) setHumanStatus(`You beat ${aiNet.label}! Fast-forward more self-play games to make it stronger.`);
    else if (w === aiSide) setHumanStatus(`${aiNet.label} (${aiNet.regime}) won!`);
    else if (w === "draw") setHumanStatus(`Draw against ${aiNet.label}!`);

    setHumanBoard(next);
    setVer(v => v + 1);
  };

  const activeBoard = mode === "watch" ? arena.liveBoard : humanBoard;
  const activeWinner = checkWinner(activeBoard);
  const activeLastMove = mode === "watch" ? arena.lastMoveIdx : humanLastMove;

  // Which neural network is currently shown in the LiveNetworkCanvas
  const shownNet = useMemo(() => {
    if (inspectSide === "x") return arena.netX;
    if (inspectSide === "o") return arena.netO;
    if (mode === "play-vs-o") return arena.netO;
    if (mode === "play-vs-x") return arena.netX;
    return arena.lastMover === 1 ? arena.netX : arena.netO;
  }, [inspectSide, mode, ver, arena]);

  const shownGoal: 1 | -1 = mode === "watch" ? 1 : aiGoal;
  const boardCandidateScores = useMemo(
    () => (mode === "watch" ? arena.lastCandidateScores : shownNet.moveValues(activeBoard)),
    [mode, activeBoard, shownNet, ver, arena],
  );

  const snap: LiveNetworkSnapshot = useMemo(() => {
    const label =
      mode === "watch"
        ? watching
          ? `TURN: ${shownNet.label} (${shownNet.regime})`
          : `HELD · ${shownNet.label} paused`
        : `HELD · ${shownNet.label} (Goal ${shownGoal > 0 ? "+1" : "−1"})`;
    return shownNet.toSnapshot(activeBoard, shownGoal, ver, label);
  }, [shownNet, activeBoard, shownGoal, ver, mode, watching]);

  const bestLoss = Math.min(evalX.loss, evalO.loss);
  const passed = arena.gamesPlayed >= 500 && bestLoss <= 0.14 && flippedGoal;

  const watchNarration = (() => {
    if (activeWinner === 1) return `Network X (${arena.netX.regime}) won! Next self-play match starts on next tick.`;
    if (activeWinner === -1) return `Network O (${arena.netO.regime}) won! Next self-play match starts on next tick.`;
    if (activeWinner === "draw") return `Draw — both neural networks blocked every threat!`;
    if (arena.lastMoveIdx !== null) {
      const moverNet = arena.lastMover === 1 ? arena.netX : arena.netO;
      const v = arena.lastCandidateScores[arena.lastMoveIdx] ?? 0;
      return `${moverNet.label} (${moverNet.regime}) played #${arena.lastMoveIdx + 1} (V=${v >= 0 ? "+" : ""}${v.toFixed(2)}) · Next: ${arena.liveTurn === 1 ? "Network X" : "Network O"}`;
    }
    return `Fresh board — Network X (${arena.netX.regime}) to open vs Network O (${arena.netO.regime}).`;
  })();

  return buildDiscoveryLesson({
    seriesTabLabel: "Dual Net Arena",
    slides: [
      {
        title: "Two real neural networks (Net X vs Net O) learn by playing each other",
        body: [
          "Both agents start from random 18→36→1 neural weights with zero hardcoded rules. Watch them play live step-by-step, or click Fast-Forward (+500 / +2,000 games) to co-evolve both networks in milliseconds.",
        ],
      },
      {
        title: "Step onto the board and challenge either trained neural network",
        body: [
          "Click 'Play vs Net O' or 'Play vs Net X' right above the board to play against the exact weights you just trained—or click 'Flip Goal' to invert the AI's value head (+1 Win ↔ −1 Lose) live!",
        ],
      },
    ],
    slide,
    setSlide,
    challengeTitle: "Co-Evolve Dual Neural Networks & Test Goal Flip",
    challengeGoal: "Fast-forward ≥ 500 self-play games between Network X and Network O until loss vs Random ≤ 14%, then play against a trained network and flip its Goal (+1 ↔ −1).",
    challengeProgress: (arena.gamesPlayed >= 500 && bestLoss <= 0.14 ? 0.65 : Math.min(0.55, arena.gamesPlayed / 600)) + (flippedGoal ? 0.35 : 0),
    challengeStatus: `${arena.gamesPlayed} games · Net X loss ${(evalX.loss * 100).toFixed(0)}% · Net O loss ${(evalO.loss * 100).toFixed(0)}%`,
    passed,
    kpis: [
      { label: "Self-Play Games", value: `${arena.gamesPlayed}`, tone: "accent" },
      { label: `Net X (${regimeX === "bitnet-b158" ? "1.58b" : "fp32"})`, value: `${(evalX.loss * 100).toFixed(0)}% loss`, tone: evalX.loss <= 0.14 ? "ok" : undefined },
      { label: `Net O (${regimeO === "bitnet-b158" ? "1.58b" : "fp32"})`, value: `${(evalO.loss * 100).toFixed(0)}% loss`, tone: evalO.loss <= 0.18 ? "ok" : undefined },
      { label: "Match Tally", value: `X:${arena.totalXWins} · D:${arena.totalDraws} · O:${arena.totalOWins}` },
      { label: "AI Goal", value: aiGoal > 0 ? "+1 WIN" : "−1 LOSE", tone: aiGoal > 0 ? "ok" : "err" },
    ],
    leftPaneTitle:
      mode === "watch"
        ? "Dual Self-Play (Net X vs Net O)"
        : mode === "play-vs-o"
          ? "You (X) vs Trained Net O"
          : "Trained Net X vs You (O)",
    leftPaneHeaderExtra: (
      <div className="bio-row">
        <Button primary={mode === "watch"} onClick={() => { setMode("watch"); setWatching(true); }}>AI vs AI</Button>
        <Button primary={mode === "play-vs-o"} onClick={() => startHumanMode("play-vs-o")}>vs Net O</Button>
        <Button primary={mode === "play-vs-x"} onClick={() => startHumanMode("play-vs-x")}>vs Net X</Button>
      </div>
    ),
    leftPaneContent: (
      <div className="sim-stack">
        <div className="demo-canvas-box" style={{ minHeight: 226, flexDirection: "column", gap: 6, padding: "8px 10px" }}>
          <div className="ttt-board" role="grid" aria-label="Dual Neural Network Tic-Tac-Toe board">
            {activeBoard.map((cell, i) => {
              const sc = boardCandidateScores[i];
              const clickable = mode !== "watch" && cell === 0 && activeWinner === null;
              return (
                <button
                  key={i}
                  type="button"
                  className="ttt-cell"
                  data-mark={cell === 1 ? "X" : cell === -1 ? "O" : undefined}
                  data-last={activeLastMove === i}
                  disabled={!clickable}
                  onClick={() => playHumanCell(i)}
                  style={activeLastMove === i ? { borderColor: "var(--aether-color-ok)", boxShadow: "0 0 0 1px var(--aether-color-ok)" } : undefined}
                >
                  <span>{cell === 1 ? "X" : cell === -1 ? "O" : ""}</span>
                  {cell === 0 && sc !== null && (
                    <small>{(shownGoal * sc >= 0 ? "+" : "") + (shownGoal * sc).toFixed(2)}</small>
                  )}
                </button>
              );
            })}
          </div>
          <div className="bio-row" style={{ flexWrap: "wrap", justifyContent: "center" }}>
            {mode === "watch" ? (
              <>
                <Button primary onClick={() => setWatching(w => !w)}>{watching ? "Pause Match" : "Watch Live"}</Button>
                <Button onClick={() => { setWatching(false); arena.stepWatchMatch(learnWhileWatching); setVer(v => v + 1); }}>Step 1 Move</Button>
                <Button primary onClick={() => fastForward(500)}>Fast-Forward +500</Button>
                <Button onClick={() => fastForward(2000)}>+2,000</Button>
              </>
            ) : (
              <>
                <Button primary onClick={() => startHumanMode(mode)}>New Game</Button>
                <Button onClick={() => fastForward(500)}>Fast-Forward AI +500</Button>
                <Button onClick={() => { setAiGoal(g => (g === 1 ? -1 : 1)); setFlippedGoal(true); }}>
                  Flip AI Goal ({aiGoal > 0 ? "WIN→LOSE" : "LOSE→WIN"})
                </Button>
              </>
            )}
          </div>
        </div>

        <div className="sim-log" aria-label="Dual arena live match log">
          <div><b>Status:</b> {mode === "watch" ? watchNarration : humanStatus}</div>
          <div>
            <b>Net X ({arena.netX.regime}):</b> 18→36→1 ({arena.netX.updates} updates) · vs Random:{" "}
            <span data-tone="ok">W {(evalX.win * 100).toFixed(0)}%</span> / D {(evalX.draw * 100).toFixed(0)}% /{" "}
            <span data-tone={evalX.loss <= 0.14 ? "ok" : "err"}>L {(evalX.loss * 100).toFixed(0)}%</span>
          </div>
          <div>
            <b>Net O ({arena.netO.regime}):</b> 18→36→1 ({arena.netO.updates} updates) · vs Random:{" "}
            <span data-tone="ok">W {(evalO.win * 100).toFixed(0)}%</span> / D {(evalO.draw * 100).toFixed(0)}% /{" "}
            <span data-tone={evalO.loss <= 0.18 ? "ok" : "err"}>L {(evalO.loss * 100).toFixed(0)}%</span>
          </div>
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
        <FieldRow label="Inspecting"><span>{shownNet.label} ({shownNet.regime})</span></FieldRow>
        <FieldRow label="Architecture"><span>18 board → 36 tanh → 1 value (685 params)</span></FieldRow>
        <FieldRow label="Self-play games"><span>{arena.gamesPlayed} (X:{arena.totalXWins} · D:{arena.totalDraws} · O:{arena.totalOWins})</span></FieldRow>
        <FieldRow label="Net X vs Random"><span>W {(evalX.win * 100).toFixed(0)}% · D {(evalX.draw * 100).toFixed(0)}% · L {(evalX.loss * 100).toFixed(0)}%</span></FieldRow>
        <FieldRow label="Net O vs Random"><span>W {(evalO.win * 100).toFixed(0)}% · D {(evalO.draw * 100).toFixed(0)}% · L {(evalO.loss * 100).toFixed(0)}%</span></FieldRow>
        <div className="rp-sec" style={{ marginTop: 8 }}>
          <span className="rp-sec-title">Inspect Network</span>
          <div className="rp-grid-3">
            <Button primary={inspectSide === "active"} onClick={() => setInspectSide("active")}>Active</Button>
            <Button primary={inspectSide === "x"} onClick={() => setInspectSide("x")}>Net X</Button>
            <Button primary={inspectSide === "o"} onClick={() => setInspectSide("o")}>Net O</Button>
          </div>
        </div>
      </>
    ),
    propertiesContent: (
      <>
        <div className="rp-sec">
          <span className="rp-sec-title">Arena Mode</span>
          <Button primary={mode === "watch"} onClick={() => { setMode("watch"); setWatching(true); }}>Watch Net X vs Net O</Button>
          <div className="rp-grid-2">
            <Button primary={mode === "play-vs-o"} onClick={() => startHumanMode("play-vs-o")}>Play vs Net O</Button>
            <Button primary={mode === "play-vs-x"} onClick={() => startHumanMode("play-vs-x")}>Play vs Net X</Button>
          </div>
        </div>

        <div className="rp-sec">
          <span className="rp-sec-title">Fast-Forward Dual Self-Play</span>
          <div className="rp-grid-3">
            <Button onClick={() => fastForward(100)}>+100</Button>
            <Button primary onClick={() => fastForward(500)}>+500</Button>
            <Button onClick={() => fastForward(2000)}>+2,000</Button>
          </div>
          <Button onClick={() => resetArena()}>Reset Both Networks (Random)</Button>
        </div>

        <div className="rp-sec">
          <span className="rp-sec-title">Watch Speed (AI vs AI)</span>
          <div className="rp-grid-3">
            <Button primary={watchHz === 1.5} onClick={() => { setMode("watch"); setWatchHz(1.5); setWatching(true); }}>1× Slow</Button>
            <Button primary={watchHz === 5} onClick={() => { setMode("watch"); setWatchHz(5); setWatching(true); }}>4× Med</Button>
            <Button primary={watchHz === 16} onClick={() => { setMode("watch"); setWatchHz(16); setWatching(true); }}>15× Fast</Button>
          </div>
          <Button onClick={() => setLearnWhileWatching(l => !l)}>
            Learn during live watch: {learnWhileWatching ? "ON" : "OFF (Showcase)"}
          </Button>
        </div>

        <div className="rp-sec">
          <span className="rp-sec-title">Dual Network Weight Regimes</span>
          <FieldRow label="Network X">
            <div className="bio-row">
              <Button primary={regimeX === "float32"} onClick={() => setRegimeX("float32")}>Float32</Button>
              <Button primary={regimeX === "bitnet-b158"} onClick={() => setRegimeX("bitnet-b158")}>BitNet</Button>
            </div>
          </FieldRow>
          <FieldRow label="Network O">
            <div className="bio-row">
              <Button primary={regimeO === "float32"} onClick={() => setRegimeO("float32")}>Float32</Button>
              <Button primary={regimeO === "bitnet-b158"} onClick={() => setRegimeO("bitnet-b158")}>BitNet</Button>
            </div>
          </FieldRow>
        </div>

        <div className="rp-sec">
          <span className="rp-sec-title">Zero-Relearning Intention Flip</span>
          <Button primary onClick={() => { setAiGoal(g => (g === 1 ? -1 : 1)); setFlippedGoal(true); }}>
            Flip AI Goal: {aiGoal > 0 ? "+1 WIN → −1 LOSE" : "−1 LOSE → +1 WIN"}
          </Button>
        </div>
      </>
    ),
    windows: [
      {
        id: "ttt-coevolution",
        title: "Dual-Network Self-Play Co-Evolution",
        icon: <AetherIcon name="waveform" />,
        width: 390,
        content: arena.history.length > 0 ? (
          <MultiCurveChart
            xLabel="Self-Play Checkpoints"
            yRange={[0, 1]}
            series={[
              { label: "Net X Loss vs Rand", values: arena.history.map(h => h.xLossVsRand), color: "var(--aether-color-accent)" },
              { label: "Net O Loss vs Rand", values: arena.history.map(h => h.oLossVsRand), color: "var(--aether-color-error)" },
              { label: "AI vs AI Draw %", values: arena.history.map(h => h.drawRate), color: "var(--aether-color-ok)" },
            ]}
          />
        ) : (
          <p className="lab-note">Click Fast-Forward (+500 or +2,000) to plot real-time co-evolution curves for Network X and Network O.</p>
        ),
      },
      {
        id: "ttt-sparsity",
        title: "Active Network Layer Firing & Sparsity",
        icon: <AetherIcon name="layers" />,
        width: 350,
        content: (
          <FiringDistributionChart
            layers={snap.layers.map(l => ({
              name: l.name,
              pos: l.tritCounts?.pos ?? 0,
              zero: l.tritCounts?.zero ?? 0,
              neg: l.tritCounts?.neg ?? 0,
            }))}
          />
        ),
      },
    ],
    ribbonTools: [
      { id: "ff500", label: "Fast-Forward +500", icon: <AetherIcon name="play" /> },
      { id: "play-o", label: "Play vs Net O", icon: <AetherIcon name="target" />, active: mode === "play-vs-o" },
      { id: "flip", label: "Flip goal", icon: <AetherIcon name="compare" /> },
      { id: "reset", label: "Reset nets", icon: <AetherIcon name="refresh" /> },
    ],
    onTool: id => {
      if (id === "ff500") { fastForward(500); return `Fast-forwarded to ${arena.gamesPlayed} self-play games.`; }
      if (id === "play-o") { startHumanMode("play-vs-o"); return "Now playing X against trained Network O."; }
      if (id === "flip") { setAiGoal(g => (g === 1 ? -1 : 1)); setFlippedGoal(true); return "Inverted AI value-head goal without relearning."; }
      if (id === "reset") { resetArena(); return "Reset both Network X and Network O to random weights."; }
    },
    checkMessage: () =>
      passed
        ? `Passed! Co-evolved Net X & Net O for ${arena.gamesPlayed} games (best loss ${(bestLoss * 100).toFixed(0)}%) and tested Goal Flip.`
        : "Fast-forward ≥ 500 self-play games until loss vs Random ≤ 14%, then click Flip Goal.",
    reportTable: {
      caption: "Dual-Network Self-Play vs. Playground Learning Module Reference",
      source: "src/demos/tictactoe/tttEngine.ts · labs/stacks/ep08_learning_module/LESSON.md",
      headers: ["Agent", "Architecture", "Training Signal", "Params", "Goal Flip"],
      rows: [
        ["Network X (First)", "18→36→1 MLP (Float32 / BitNet b1.58)", "Dual self-play TD(λ) + replay", "685", "Instant (−V)"],
        ["Network O (Second)", "18→36→1 MLP (Float32 / BitNet b1.58)", "Dual self-play TD(λ) + replay", "685", "Instant (−V)"],
        ["Stacks Ep 8 Module", "Line-cue associative table", "Surprise = outcome + now − before", "200 cues", "65.2% loss"],
      ],
    },
    code: `# Dual Neural Network Tic-Tac-Toe Self-Play (Network X vs Network O)
# Each agent owns independent 18 -> 36 -> 1 weights (Float32 or BitNet b1.58 STE)
value_X = net_X(encode_board(afterstate, side=+1))  # raw 18 binary square inputs
value_O = net_O(encode_board(afterstate, side=-1))  # zero hardcoded rules
move    = argmax(goal * value(afterstate) for afterstate in legal_moves)`,
  });
}
