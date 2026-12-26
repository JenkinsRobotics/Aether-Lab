import { useState } from "react";
import "./analytics.css";

/** Interactive normalized / raw Confusion Matrix heatmap with hover inspection and summary metrics. */
export function ConfusionMatrixChart({
  labels,
  matrix,
  title = "Confusion matrix",
  onCellPick,
}: {
  labels: string[];
  matrix: number[][];
  title?: string;
  onCellPick?: (trueIdx: number, predIdx: number) => void;
}) {
  const [normalized, setNormalized] = useState(true);
  const [hover, setHover] = useState<{ r: number; c: number } | null>(null);

  const rowSums = matrix.map(row => row.reduce((a, b) => a + b, 0));
  const total = rowSums.reduce((a, b) => a + b, 0);
  const correct = matrix.reduce((a, row, i) => a + (row[i] ?? 0), 0);
  const acc = total > 0 ? correct / total : 0;

  // Macro-F1 across classes
  const f1s = labels.map((_, i) => {
    const tp = matrix[i]?.[i] ?? 0;
    const fn = (rowSums[i] ?? 0) - tp;
    const fp = matrix.reduce((s, row, r) => s + (r === i ? 0 : row[i] ?? 0), 0);
    return tp + fp + fn === 0 ? 1 : (2 * tp) / (2 * tp + fp + fn);
  });
  const macroF1 = f1s.length ? f1s.reduce((a, b) => a + b, 0) / f1s.length : 0;

  // Find biggest off-diagonal error
  let topErr = { r: -1, c: -1, count: 0 };
  matrix.forEach((row, r) => row.forEach((v, c) => {
    if (r !== c && v > topErr.count) topErr = { r, c, count: v };
  }));

  const maxCount = Math.max(1, ...matrix.flat());
  const dense = labels.length > 6;

  return (
    <div className="anl-block">
      <div className="anl-head">
        <div className="anl-kpis">
          <span><b>{(acc * 100).toFixed(1)}%</b> acc</span>
          <span><b>{(macroF1 * 100).toFixed(1)}%</b> macro-F1</span>
          <span><b>{total.toLocaleString()}</b> samples</span>
        </div>
        <div className="anl-seg" role="group" aria-label="Matrix values">
          <button type="button" data-on={normalized} onClick={() => setNormalized(true)}>%</button>
          <button type="button" data-on={!normalized} onClick={() => setNormalized(false)}>Count</button>
        </div>
      </div>

      <div className="anl-cm-scroll">
        <table className="anl-cm" data-dense={dense} aria-label={title}>
          <thead>
            <tr>
              <th className="anl-cm-corner">True \ Pred</th>
              {labels.map((lbl, c) => <th key={c} title={lbl}>{lbl.length > 5 && dense ? lbl.slice(0, 4) : lbl}</th>)}
            </tr>
          </thead>
          <tbody>
            {labels.map((lbl, r) => (
              <tr key={r}>
                <th title={lbl}>{lbl.length > 6 && dense ? lbl.slice(0, 5) : lbl}</th>
                {labels.map((_, c) => {
                  const count = matrix[r]?.[c] ?? 0;
                  const frac = rowSums[r] > 0 ? count / rowSums[r] : 0;
                  const intensity = normalized ? frac : count / maxCount;
                  const isDiag = r === c;
                  const bg = count === 0
                    ? "transparent"
                    : isDiag
                      ? `color-mix(in srgb, var(--aether-color-accent) ${Math.round(18 + intensity * 72)}%, transparent)`
                      : `color-mix(in srgb, var(--aether-color-error) ${Math.round(14 + intensity * 76)}%, transparent)`;
                  return (
                    <td
                      key={c}
                      style={{ background: bg }}
                      data-diag={isDiag}
                      data-hover={hover?.r === r && hover?.c === c}
                      onMouseEnter={() => setHover({ r, c })}
                      onMouseLeave={() => setHover(null)}
                      onClick={() => onCellPick?.(r, c)}
                      title={`True ${lbl} → Pred ${labels[c]}: ${count} (${(frac * 100).toFixed(1)}%)`}
                    >
                      {normalized ? (count ? `${Math.round(frac * 100)}` : "·") : (count || "·")}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="anl-foot">
        {hover ? (
          <span>True <b>{labels[hover.r]}</b> → Predicted <b>{labels[hover.c]}</b>: <b>{matrix[hover.r]?.[hover.c] ?? 0}</b> ({rowSums[hover.r] ? (((matrix[hover.r]?.[hover.c] ?? 0) / rowSums[hover.r]) * 100).toFixed(1) : "0.0"}%)</span>
        ) : topErr.count > 0 ? (
          <span>Top confusion: <b>{labels[topErr.r]}</b> misread as <b>{labels[topErr.c]}</b> ({topErr.count}×)</span>
        ) : (
          <span>Perfect diagonal — zero misclassifications on this test set.</span>
        )}
      </div>
    </div>
  );
}

/** Per-class horizontal accuracy / IoU / F1 bar chart. */
export function PerClassBarsChart({
  items,
  unit = "%",
  meanLabel = "Mean",
}: {
  items: { label: string; value: number; detail?: string; color?: string }[];
  unit?: string;
  meanLabel?: string;
}) {
  const mean = items.length ? items.reduce((a, x) => a + x.value, 0) / items.length : 0;
  return (
    <div className="anl-block">
      <div className="anl-head">
        <span className="anl-sub">{meanLabel}: <b>{(mean * 100).toFixed(1)}{unit}</b></span>
      </div>
      <div className="anl-bars">
        {items.map((item, i) => (
          <div key={i} className="anl-bar-row">
            <span className="anl-bar-lbl" title={item.label}>{item.label}</span>
            <div className="anl-bar-track">
              <div
                className="anl-bar-fill"
                style={{
                  width: `${Math.max(2, Math.min(100, item.value * 100))}%`,
                  background: item.color ?? (item.value >= 0.85 ? "var(--aether-color-ok)" : item.value >= 0.65 ? "var(--aether-color-accent)" : "var(--aether-color-error)"),
                }}
              />
              <i className="anl-bar-mean" style={{ left: `${Math.min(100, mean * 100)}%` }} />
            </div>
            <span className="anl-bar-val">{(item.value * 100).toFixed(1)}{unit}{item.detail ? ` · ${item.detail}` : ""}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

/** Multi-series SVG line chart (certainty C(t), convergence loss/acc, dead-end pruning). */
export function MultiCurveChart({
  series,
  xLabel = "Tick",
  yRange = [0, 1],
  height = 148,
  markerX,
}: {
  series: { label: string; values: number[]; color?: string; dashed?: boolean }[];
  xLabel?: string;
  yRange?: [number, number];
  height?: number;
  markerX?: number;
}) {
  const W = 320, H = height, L = 32, R = 10, T = 14, B = 22;
  const maxLen = Math.max(2, ...series.map(s => s.values.length));
  const [lo, hi] = yRange;
  const x = (i: number) => L + ((W - L - R) * i) / Math.max(1, maxLen - 1);
  const y = (v: number) => H - B - ((H - T - B) * (Math.min(hi, Math.max(lo, v)) - lo)) / (hi - lo || 1);
  const palette = ["var(--aether-color-accent)", "var(--aether-color-ok)", "var(--aether-color-error)", "var(--aether-color-text)"];

  return (
    <div className="anl-block">
      <div className="anl-legend">
        {series.map((s, i) => (
          <span key={s.label}>
            <i style={{ background: s.color ?? palette[i % palette.length] }} />
            {s.label}
          </span>
        ))}
      </div>
      <svg className="anl-svg" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Curves over ${xLabel}`}>
        {[lo, (lo + hi) / 2, hi].map((v, k) => (
          <g key={k}>
            <line x1={L} x2={W - R} y1={y(v)} y2={y(v)} className="anl-grid" />
            <text x={L - 5} y={y(v) + 3} textAnchor="end" className="anl-axis-txt">{v.toFixed(hi <= 2 ? 1 : 0)}</text>
          </g>
        ))}
        {[0, Math.floor((maxLen - 1) / 2), maxLen - 1].map((t, k) => (
          <text key={k} x={x(t)} y={H - 5} textAnchor="middle" className="anl-axis-txt">{t + 1}</text>
        ))}
        {markerX !== undefined && markerX >= 0 && markerX < maxLen && (
          <line x1={x(markerX)} x2={x(markerX)} y1={T} y2={H - B} className="anl-marker" />
        )}
        {series.map((s, si) => {
          if (s.values.length < 2) return null;
          const pts = s.values.map((v, i) => `${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(" ");
          return (
            <polyline
              key={s.label}
              points={pts}
              fill="none"
              stroke={s.color ?? palette[si % palette.length]}
              strokeWidth={si === 0 ? 2 : 1.5}
              strokeDasharray={s.dashed ? "4 3" : undefined}
              strokeLinejoin="round"
            />
          );
        })}
      </svg>
    </div>
  );
}

/** Per-layer -1 / 0 / +1 trinary firing distribution and sparsity energy breakdown. */
export function FiringDistributionChart({
  layers,
}: {
  layers: { name: string; pos: number; zero: number; neg: number }[];
}) {
  const totPos = layers.reduce((a, l) => a + l.pos, 0);
  const totZero = layers.reduce((a, l) => a + l.zero, 0);
  const totNeg = layers.reduce((a, l) => a + l.neg, 0);
  const all = Math.max(1, totPos + totZero + totNeg);
  const sparsity = (totZero / all) * 100;

  return (
    <div className="anl-block">
      <div className="anl-head">
        <div className="anl-kpis">
          <span><b className="lab-pos">+1</b> {Math.round((totPos / all) * 100)}%</span>
          <span><b>0 (silent)</b> {sparsity.toFixed(1)}%</span>
          <span><b className="lab-neg">−1</b> {Math.round((totNeg / all) * 100)}%</span>
        </div>
      </div>
      <div className="anl-bars">
        {layers.map((l, i) => {
          const sum = Math.max(1, l.pos + l.zero + l.neg);
          const pPos = (l.pos / sum) * 100;
          const pZero = (l.zero / sum) * 100;
          const pNeg = (l.neg / sum) * 100;
          return (
            <div key={i} className="anl-bar-row">
              <span className="anl-bar-lbl" title={l.name}>{l.name}</span>
              <div className="anl-stack-track" title={`+1: ${pPos.toFixed(0)}% · 0: ${pZero.toFixed(0)}% · -1: ${pNeg.toFixed(0)}%`}>
                <span className="anl-seg-pos" style={{ width: `${pPos}%` }} />
                <span className="anl-seg-zero" style={{ width: `${pZero}%` }} />
                <span className="anl-seg-neg" style={{ width: `${pNeg}%` }} />
              </div>
              <span className="anl-bar-val">{pZero.toFixed(0)}% idle</span>
            </div>
          );
        })}
      </div>
      <div className="anl-foot">
        <span>Silent neurons skip downstream multiply-adds (~{(1 / Math.max(0.15, 1 - sparsity / 100)).toFixed(1)}× sparse compute reduction).</span>
      </div>
    </div>
  );
}

/** Side-by-side Model Comparison chart across architectures on the same benchmark. */
export function ModelComparisonChart({
  rows,
  activeId,
  metricLabel,
  onPick,
}: {
  rows: { id?: string; name: string; score?: number; value?: number; badge?: string; meta?: string; highlight?: boolean }[];
  activeId?: string;
  metricLabel: string;
  onPick?: (id: string) => void;
}) {
  return (
    <div className="anl-block">
      <div className="anl-head">
        <span className="anl-sub">{metricLabel}</span>
      </div>
      <div className="anl-bars">
        {rows.map((r, i) => {
          const rid = r.id ?? `${r.name}-${i}`;
          const sc = r.score ?? r.value ?? 0;
          const bdg = r.badge ?? r.meta ?? "";
          const isAct = Boolean(r.highlight || (activeId && rid === activeId));
          return (
            <button
              key={rid}
              type="button"
              className="anl-cmp-row"
              data-active={isAct}
              onClick={() => onPick?.(rid)}
            >
              <span className="anl-bar-lbl" title={r.name}>{r.name}</span>
              <div className="anl-bar-track">
                <div
                  className="anl-bar-fill"
                  style={{
                    width: `${Math.max(3, Math.min(100, sc * 100))}%`,
                    background: isAct ? "var(--aether-color-accent)" : "var(--aether-color-text-dim)",
                  }}
                />
              </div>
              <span className="anl-bar-val" title={bdg ? `${(sc * 100).toFixed(1)}% · ${bdg}` : `${(sc * 100).toFixed(1)}%`}>
                <b>{(sc * 100).toFixed(1)}%</b>{bdg ? ` · ${bdg}` : ""}
              </span>
            </button>
          );
        })}
      </div>
    </div>
  );
}
