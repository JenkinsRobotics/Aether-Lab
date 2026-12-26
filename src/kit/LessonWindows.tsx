import { type CSSProperties, type ReactNode, useEffect, useRef, useState } from "react";
import { FloatingPanel } from "@aether/ui";

/** A pop-up window a lesson floats over its game: the suite's FloatingPanel, placed by the app. */
export type LessonWindow = {
  id: string; title: string; content: ReactNode;
  /** CSS pixels; never wider than the clear rectangle */
  width?: number;
  /** for its toggle in the ribbon and the center tray */
  icon?: ReactNode;
  /** open the first time the lesson is shown; closed if left out */
  open?: boolean;
  /** why the window cannot be shown right now (its toggle is disabled with this reason) */
  unavailable?: string;
};
/** what the app remembers about one window: `x`, `y` only once the learner has moved it */
export type WindowPlace = { open?: boolean; x?: number; y?: number };

const GAP = 8;
/** a window dropped this near its own place at the top right goes back to it */
const SNAP = 24;
const clamp = (v: number, lo: number, hi: number) => Math.min(Math.max(v, lo), Math.max(lo, hi));

/** The open windows of one lesson. The layer is the clear rectangle (inside the shell's ribbon, side cards and
 *  bottom tray; see `.lab-windows`), so a window's `x`, `y` are measured from that rectangle's top left corner.
 *  A window nobody has moved sits at the top right, under the windows before it (over the end of them, where
 *  there is no room below). `onReserve` is told how wide that column of unmoved windows is, so the game can be framed
 *  beside it and not under it. A moved window floats over the game and stays where it was put, pulled back
 *  inside the rectangle when the app is resized; dropped on its place at the top right, it is unmoved again. */
export function LessonWindows({ windows, placeOf, onPlace, onReserve }: {
  windows: LessonWindow[]; placeOf: (id: string) => WindowPlace; onPlace: (id: string, patch: WindowPlace) => void; onReserve: (width: number) => void }) {
  const layer = useRef<HTMLDivElement>(null);
  const [room, setRoom] = useState({ w: 0, h: 0 });
  const [tall, setTall] = useState<Record<string, number>>({});
  const shown = windows.filter(w => !w.unavailable && (placeOf(w.id).open ?? w.open ?? false));
  const ids = shown.map(w => w.id).join("/");
  useEffect(() => {
    const el = layer.current;
    if (!el) return;
    const panels = () => [...el.children].flatMap(slot => slot.firstElementChild ? [[(slot as HTMLElement).dataset.window!, slot.firstElementChild as HTMLElement] as const] : []);
    const measure = () => {
      setRoom(was => was.w === el.clientWidth && was.h === el.clientHeight ? was : { w: el.clientWidth, h: el.clientHeight });
      const next = Object.fromEntries(panels().map(([id, panel]) => [id, panel.offsetHeight]));
      setTall(was => Object.keys(next).length === Object.keys(was).length && Object.keys(next).every(id => was[id] === next[id]) ? was : next);
    };
    measure();
    if (typeof ResizeObserver === "undefined") return;
    const seen = new ResizeObserver(measure);
    seen.observe(el);
    for (const [, panel] of panels()) seen.observe(panel);
    return () => seen.disconnect();
  }, [ids, room.w > 0]);

  // lay the windows out: unmoved ones down a column from the top right
  let next = 0, reserve = 0;
  const maxCol = room.w < 960 ? Math.max(230, Math.min(310, Math.round(room.w * 0.36))) : Math.max(280, Math.round(room.w * 0.44));
  const laid = shown.map(w => {
    const at = placeOf(w.id), height = tall[w.id] ?? 0;
    const width = Math.min(w.width ?? 320, maxCol, Math.max(200, room.w));       // leave room for the stage beside unmoved windows
    const moved = at.x !== undefined && at.y !== undefined;
    const maxX = Math.max(0, room.w - width), maxY = Math.max(0, room.h - Math.max(height, 36));
    const home = { x: maxX, y: clamp(next, 0, maxY) };       // its place if nobody has moved it
    if (!moved) { next = home.y + height + GAP; reserve = Math.max(reserve, width + GAP); }
    return { w, width, maxX, maxY, home, x: clamp(moved ? at.x! : home.x, 0, maxX), y: clamp(moved ? at.y! : home.y, 0, maxY) };
  });
  reserve = room.w > 0 ? Math.min(reserve, room.w) : 0;
  useEffect(() => { onReserve(reserve); }, [reserve]);
  useEffect(() => () => onReserve(0), []);

  return <div ref={layer} className="lab-windows" style={{ "--lab-window-room": `${room.h}px` } as CSSProperties}>
    {room.w > 0 && laid.map(({ w, width, maxX, maxY, home, x, y }) => <div key={w.id} data-window={w.id} style={{ display: "contents" }}>
      <FloatingPanel title={w.title} x={x} y={y} width={width}
        onMove={(nx, ny) => onPlace(w.id, { x: clamp(nx, 0, maxX), y: clamp(ny, 0, maxY) })}
        onDragEnd={(nx, ny) => { if (Math.abs(nx - home.x) < SNAP && Math.abs(ny - home.y) < SNAP) onPlace(w.id, { x: undefined, y: undefined }); }}
        onClose={() => onPlace(w.id, { open: false })}>{w.content}</FloatingPanel>
    </div>)}
  </div>;
}
