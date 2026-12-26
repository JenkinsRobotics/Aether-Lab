import type { ReactNode } from "react";
import { BoardView, type Column, type Wire } from "../kit/BoardView";
import { SpikeScope, type SpikeRow } from "../kit/SpikeScope";
import "./bio.css";

/** The live view every Bio-Perceptron lesson shares: neurons lighting when they spike, and under them the membrane
 *  voltages and spike trains over time. `values` is each node's glow (0-1) since its last spike. */
export function Stage({ columns, wires, values, labels, focus, rows, frame, height, onPick, children }: {
  columns: Column[]; wires: Wire[]; values: Record<string, number>; labels?: Record<string, string>; focus?: string;
  rows: SpikeRow[]; frame: number; height?: number; onPick?: (name: string) => void; children?: ReactNode;
}) {
  return <div className="bio-stage">
    <div className="lab-network-wrap"><BoardView columns={columns} wires={wires} values={values} labels={labels} frame={frame}
      focus={focus ? [focus] : undefined} onPick={onPick} /></div>
    {children}
    <SpikeScope className="bio-scope" rows={rows} frame={frame} height={height} />
  </div>;
}

export const hz = (v: number) => `${Math.round(v)} Hz`;
