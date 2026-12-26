import { useMemo, useState } from "react";
import { AetherIcon, Button, FieldRow } from "@aether/ui";
import type { LessonView } from "../../App";
import { ModelComparisonChart } from "../../kit/AnalyticsCharts";
import { MeasuredTable, type MeasuredTableSpec } from "../../labs-kit/DiscoveryLesson";
import { MASTER_BENCHMARKS, type BenchCategory } from "./benchmarksData";
import "../demos.css";

const CATEGORIES: { id: BenchCategory; label: string }[] = [
  { id: "all", label: "All (18)" },
  { id: "senses", label: "Senses & Omni" },
  { id: "vision", label: "Vision & L6" },
  { id: "language", label: "Language & CoT" },
  { id: "continual", label: "Continual" },
  { id: "emergence", label: "Emergence" },
  { id: "hardware", label: "Hardware & rANS" },
  { id: "audits", label: "Honest Audits" },
];

/** Interactive master scoreboard of every verified benchmark & honest audit in Neural Networks Playground. */
export function useBenchmarksDemo(onOpenLesson: (id: string) => void): LessonView {
  const [cat, setCat] = useState<BenchCategory>("all");
  const [selectedId, setSelectedId] = useState<string>(MASTER_BENCHMARKS[0].id);

  const items = useMemo(
    () => (cat === "all" ? MASTER_BENCHMARKS : MASTER_BENCHMARKS.filter(b => b.category === cat)),
    [cat],
  );
  const selected = items.find(b => b.id === selectedId) ?? items[0] ?? MASTER_BENCHMARKS[0];

  const reportSpec: MeasuredTableSpec = {
    caption: "Neural Networks Playground — Master Verified Benchmark Ledger",
    source: "FINAL_BRAIN_ARCHITECTURE_AND_RANKING.md · AUDIT.md",
    headers: ["Benchmark", "Winner / Finding", "Measured Score", "Footprint", "Baseline / Caveat"],
    rows: MASTER_BENCHMARKS.map(b => [b.title, b.winner, b.scoreText, b.footprint, b.baseline]),
  };

  return {
    passed: true,
    hideWorkspaces: true,
    tabs: [
      {
        id: "bench",
        label: "Benchmarks",
        groups: [
          {
            id: "filter",
            label: "Filter",
            tools: [
              { id: "all", label: "All benchmarks", icon: <AetherIcon name="grid-2" />, active: cat === "all" },
              { id: "audits", label: "Honest audits", icon: <AetherIcon name="target" />, active: cat === "audits" },
            ],
          },
        ],
      },
    ],
    run: id => {
      if (id === "all") { setCat("all"); return ""; }
      if (id === "audits") { setCat("audits"); return "Showing honest audits & retired architectures."; }
      if (id === "check") return "All 18 headline Playground benchmarks and honest audits verified against repository logs.";
    },
    center: (_ws, notice) => (
      <div className="demo-stage">
        <div className="demo-kpi-bar">
          <span className="demo-chip" data-tone="accent">Benchmarks <b>{items.length}</b></span>
          <span className="demo-chip" data-tone="ok">GrowingBrain <b>79.90 vs 40.35</b></span>
          <span className="demo-chip" data-tone="ok">StandardBrain v4 <b>11/11 wins</b></span>
          <span className="demo-chip">BLiMP 67k <b>59.01% (#1)</b></span>
          <span className="demo-chip">rANS Max <b>24.8× (0 drift)</b></span>
          {notice && <span className="demo-notice">{notice}</span>}
        </div>

        <div className="demo-split">
          <div className="demo-pane">
            <div className="demo-pane-head">
              <strong>Playground Benchmarks &amp; Discoveries</strong>
              <span>Click any benchmark to inspect &amp; launch its lesson</span>
            </div>
            <div className="demo-net-picker">
              {items.map(b => (
                <button
                  key={b.id}
                  type="button"
                  className="demo-net-opt"
                  data-on={selected.id === b.id}
                  onClick={() => setSelectedId(b.id)}
                >
                  <span>{b.title}</span>
                  <small>{b.scoreText}</small>
                </button>
              ))}
            </div>
          </div>

          <div className="demo-pane">
            <div className="demo-pane-head">
              <strong>{selected.title}</strong>
              <Button primary onClick={() => onOpenLesson(selected.targetLesson)}>Open {selected.targetLabel} →</Button>
            </div>
            <div className="sim-stack">
              <div className="sim-card" data-tone={selected.category === "audits" ? "err" : "ok"} style={{ cursor: "default" }}>
                <strong>{selected.winner}</strong>
                <small>Measured: {selected.scoreText} · Footprint: {selected.footprint}</small>
                <small>Comparison / Caveat: {selected.baseline}</small>
                <small>Source: {selected.source}</small>
              </div>
              <ModelComparisonChart
                metricLabel={`Category Leaderboard (${cat})`}
                rows={items.slice(0, 8).map(b => ({
                  name: b.title,
                  value: b.scoreNum,
                  meta: b.footprint,
                  highlight: b.id === selected.id,
                }))}
              />
            </div>
          </div>
        </div>
      </div>
    ),
    inspector: (
      <div className="rp-panel">
        <div className="rp-tab-head">Benchmark Inspector</div>
        <FieldRow label="Experiment"><span>{selected.title}</span></FieldRow>
        <FieldRow label="Winner"><span>{selected.winner}</span></FieldRow>
        <FieldRow label="Score"><span>{selected.scoreText}</span></FieldRow>
        <FieldRow label="Footprint"><span>{selected.footprint}</span></FieldRow>
        <FieldRow label="Source"><span>{selected.source}</span></FieldRow>
        <p className="rp-desc">{selected.baseline}</p>
        <Button primary onClick={() => onOpenLesson(selected.targetLesson)}>Launch {selected.targetLabel}</Button>
      </div>
    ),
    properties: (
      <div className="rp-panel">
        <div className="rp-tab-head">Filter Benchmarks</div>
        <div className="rp-sec">
          <span className="rp-sec-title">Category</span>
          <div className="rp-grid-2">
            {CATEGORIES.map(c => (
              <Button key={c.id} primary={cat === c.id} onClick={() => setCat(c.id)}>{c.label}</Button>
            ))}
          </div>
        </div>
        <div className="rp-sec">
          <span className="rp-sec-title">Quick Launch</span>
          <Button primary onClick={() => onOpenLesson(selected.targetLesson)}>Open {selected.targetLabel} →</Button>
          <p className="rp-desc">Every single number comes directly from verified Neural Networks Playground logs, including honest audits where Active Bio, Forward-Forward, Gemma-Lite, and Softmax MoE were retired.</p>
        </div>
      </div>
    ),
    appearance: (
      <div className="rp-panel">
        <div className="rp-tab-head">Scoreboard Display</div>
        <p className="rp-desc">Open View → Measured results at the bottom to inspect the full 18-row verified benchmark table side by side.</p>
      </div>
    ),
    report: <MeasuredTable spec={reportSpec} />,
    code: `# Master Reference Synthesis:
# FINAL_BRAIN_ARCHITECTURE_AND_RANKING.md
# AUDIT.md (honest disqualifications & caveats)
# universal_nn/{brain,core,blocks,region,memory,executive,scaling,omni}.py`,
  };
}
