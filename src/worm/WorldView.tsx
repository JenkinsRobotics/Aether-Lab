import { type ReactNode, useEffect, useRef, useState } from "react";
import { useSafeFrame } from "../kit/useSafeFrame";
import { groundBackdrop } from "./backdrop";
import { type Event, type Game, LIFE, S } from "./life";
import { buildAtlas } from "./worldArt";
import { dealSeed } from "./worldGround";
import type { WorldRenderer } from "./worldRenderer";
import { FOLLOW_HALF, type Inset, SpriteBatch, WorldAnim } from "./worldScene";
import "./life.css";

const R = LIFE.rules;
/** a small pixel drawing for the HUD, as one SVG path of unit squares. */
const pixels = (rows: string[]) => rows.flatMap((row, y) => [...row].map((ch, x) => ch === "#" ? `M${x} ${y}h1v1h-1z` : "")).join("");
const HEART = pixels([".##.##.", "#######", "#######", ".#####.", "..###..", "...#..."]);
const BERRY = pixels(["...##.", ".####.", "######", "######", ".####."]);
const Icon = ({ d, w, h }: { d: string; w: number; h: number }) =>
  <svg viewBox={`0 0 ${w} ${h}`} width={w * 2} height={h * 2} shapeRendering="crispEdges" aria-hidden="true"><path d={d} fill="currentColor" /></svg>;

/** the height of the HUD rows at the top of the clear rectangle, kept out of the camera's frame */
const HUD = 62;
/** when following, a cell is never drawn smaller than this many CSS pixels: a small window shows fewer cells instead */
const MIN_CELL = 22;
export const NO_GPU = "2D canvas (no WebGPU or WebGL2 here)";

/** The world of "One worm's life" as a top-down pixel-art scene that fills the app's viewport, edge to edge behind
 *  the shell's floating bars and cards. The camera frames the snake (or the whole field) in the rectangle those
 *  leave clear, and the health and meal counts sit at the top of that rectangle. `card` says a lesson card floats at
 *  its left, so the frame starts to the right of it. `caption` and `note` are short lines about this life.
 *  The renderer lives exactly as long as this component is mounted: when another lesson shows, nothing is drawn
 *  and the GPU resources are gone. `fallback` (the plain grid) is shown only if no renderer could be made. */
export function WorldView({ game, events, speed, follow, fallback, onBackend, card = false, caption, note }: {
  game: Game; events: readonly Event[]; speed: number; follow: boolean; fallback: ReactNode; onBackend: (label: string) => void;
  card?: boolean; caption?: ReactNode; note?: ReactNode }) {
  const outer = useRef<HTMLDivElement>(null), safe = useRef<HTMLDivElement>(null);
  const host = useRef<HTMLDivElement>(null);
  const [failed, setFailed] = useState(false);
  const frame = useSafeFrame(outer, safe);
  const live = useRef({ game, events, speed, follow, onBackend, frame });
  live.current = { game, events, speed, follow, onBackend, frame };

  useEffect(() => {
    const box = host.current;
    if (!box) return;
    let dead = false, raf = 0, renderer: WorldRenderer | null = null, last = 0, seed = -1, framed: unknown = null;
    let batch: SpriteBatch, anim: WorldAnim;
    const inset: Inset = { left: 0, right: 0, top: 0, bottom: 0 };
    const fail = (why: unknown) => {
      if (dead) return;
      dead = true;
      cancelAnimationFrame(raf);
      try { renderer?.dispose(); } catch { /* already gone */ }
      renderer = null;
      console.warn("One worm's life: the world renderer is not available, showing the plain grid.", why);
      setFailed(true);
      live.current.onBackend(NO_GPU);
    };
    const frame = (ms: number) => {
      if (dead || !renderer) return;
      raf = requestAnimationFrame(frame);
      const { game, events, speed, follow, frame: f } = live.current, width = f.width, height = f.height;
      if (width < 2 || height < 2) return;
      try {
        const now = ms / 1000, dt = last ? Math.min(0.1, now - last) : 0;
        inset.left = f.left / width; inset.right = f.right / width; inset.bottom = f.bottom / height;
        inset.top = (f.top + HUD) / height;
        last = now;
        const fresh = anim.sync(game, events, now, speed);
        if (fresh || seed < 0) {                                     // a new life: paint its field
          const next = dealSeed(game.deal);
          if (next !== seed) { seed = next; renderer.setGround(seed); }
        }
        // A new life, or a clear rectangle that has changed (a card or a window opened, the app was resized): the
        // camera goes straight there. Gliding would show the snake outside the clear rectangle on the way.
        if (fresh || f !== framed) anim.snap();
        framed = f;
        const clear = Math.min(width - f.left - f.right, height - f.top - HUD - f.bottom);     // the shorter side of the clear rectangle
        anim.camera(dt, follow, renderer.resize(width, height, window.devicePixelRatio), inset, Math.max(6, Math.min(FOLLOW_HALF, clear / 2 / MIN_CELL)));
        anim.draw(batch, now);
        renderer.render(anim);
      } catch (error) { fail(error); }
    };
    (async () => {
      try {
        const atlas = buildAtlas();
        batch = new SpriteBatch(atlas, S * S + 192);
        anim = new WorldAnim(atlas);
        const { WorldRenderer } = await import("./worldRenderer");
        const made = await WorldRenderer.create(box, atlas, batch);
        if (dead) { made.dispose(); return; }
        renderer = made;
        made.onLost = () => fail("the GPU device was lost");
        live.current.onBackend(made.backendLabel);
        raf = requestAnimationFrame(frame);
      } catch (error) { fail(error); }
    })();
    return () => {
      dead = true;
      cancelAnimationFrame(raf);
      try { renderer?.dispose(); } catch { /* already gone */ }
      renderer = null;
    };
  }, []);

  const health = Math.max(game.health, 0);
  return <div ref={outer} className="lab-viewport" style={{ backgroundImage: groundBackdrop() }}>
    {!failed && <div ref={host} className="lab-viewport-host" role="img" aria-label="The snake, three coloured berries and the predator in a 64 by 64 field" />}
    <div ref={safe} className="lab-safe" data-card={card}>
      {failed && fallback}
      <div className="life-hud">
        <div className="life-hud-chip" data-low={health < 30} role="meter" aria-label="Health" aria-valuemin={0} aria-valuemax={R.bonusTo} aria-valuenow={health}>
          <Icon d={HEART} w={7} h={6} />
          <span className="life-hud-bar"><i style={{ width: `${Math.min(100, 100 * health / R.bonusTo)}%` }} /></span>
          <b>{health.toFixed(0)}</b>
        </div>
        {caption && <div className="life-hud-chip life-hud-caption">{caption}</div>}
        <div className="life-hud-chip" title="Berries eaten that raised its health, and its length in cells">
          <Icon d={BERRY} w={6} h={5} />
          <b>{game.count[0] + game.count[1]}</b><span>meals</span><b>{game.length}</b><span>long</span>
        </div>
      </div>
      {(note || !game.alive || game.stuck > 0) && <div className="life-hud-status">{!game.alive ? "Died of hunger" : game.stuck > 0 ? `Cannot move for ${game.stuck}` : note}</div>}
    </div>
  </div>;
}
