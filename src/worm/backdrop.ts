/** The land outside the field as a still picture for CSS: the backdrop of a game viewport before its renderer has
 *  drawn, of the first Snake's board, and of the evolution lab's pages that play no game. Painted once. */
import { WILD, paintWild } from "./worldGround";

let made: string | undefined;
export function groundBackdrop(): string {
  if (made !== undefined) return made;
  try {
    const cv = document.createElement("canvas");
    cv.width = cv.height = WILD;
    const ctx = cv.getContext("2d")!, image = ctx.createImageData(WILD, WILD);
    image.data.set(paintWild(1));
    ctx.putImageData(image, 0, 0);
    made = `url(${cv.toDataURL("image/png")})`;
  } catch { made = "none"; }                    // no canvas here: the viewport keeps its plain colour
  return made;
}
