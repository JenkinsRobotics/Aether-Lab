import type { EpochMetrics } from "./trainerEngine";

/** Compact inline SVG sparkline showing live Loss (red) and Accuracy (green) curves during training. */
export function TrainingSparkline({
  history,
  accLabel = "Acc",
}: {
  history: readonly EpochMetrics[];
  accLabel?: string;
}) {
  const W = 216, H = 48, P = 4;
  if (history.length < 2) {
    return (
      <div className="train-spark" aria-label="Training history sparkline">
        <span className="train-spark-empty">Press Train to plot live loss &amp; accuracy</span>
      </div>
    );
  }
  const maxLoss = Math.max(1.0, ...history.map(h => h.loss));
  const xAt = (i: number) => P + (i / Math.max(1, history.length - 1)) * (W - P * 2);
  const yLoss = (v: number) => H - P - (Math.min(maxLoss, Math.max(0, v)) / maxLoss) * (H - P * 2);
  const yAcc = (v: number) => H - P - Math.min(1, Math.max(0, v)) * (H - P * 2);

  const lossPath = history.map((h, i) => `${i === 0 ? "M" : "L"}${xAt(i).toFixed(1)},${yLoss(h.loss).toFixed(1)}`).join(" ");
  const accPath = history.map((h, i) => `${i === 0 ? "M" : "L"}${xAt(i).toFixed(1)},${yAcc(h.accuracy).toFixed(1)}`).join(" ");
  const last = history[history.length - 1];

  return (
    <div className="train-spark" aria-label={`Training curves: epoch ${last.epoch}, loss ${last.loss.toFixed(3)}, accuracy ${(last.accuracy * 100).toFixed(0)}%`}>
      <div className="train-spark-head">
        <span>ep {last.epoch}</span>
        <span style={{ color: "var(--aether-color-error)" }}>L {last.loss.toFixed(2)}</span>
        <span style={{ color: "var(--aether-color-ok)" }}>{accLabel} {(last.accuracy * 100).toFixed(0)}%</span>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" height={H} role="img" aria-hidden="true">
        <line x1={P} y1={H - P} x2={W - P} y2={H - P} stroke="var(--aether-color-border)" strokeWidth="1" />
        <path d={lossPath} fill="none" stroke="var(--aether-color-error)" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" />
        <path d={accPath} fill="none" stroke="var(--aether-color-ok)" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" />
      </svg>
    </div>
  );
}
