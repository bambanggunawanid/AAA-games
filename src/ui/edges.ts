/** The dark upper and lower edge on which the numbers of a ride stand. As a layer of the page it would be blended over nearly the whole screen in every picture, and weak chips feel that; the light way
 *  of drawing has it in its last pass instead (`EDGES` in engine/lite.ts). These are the gradients of `.dk::before` in ui.css as four ramps; tests/ui/edges.test.ts compares both. */

/** How dark it is at the very top, and then four ramps: where each begins, how long it is, and how much darker or brighter it gets there. In shares of the height; `rem` as in the first line of ui.css. */
export function ramps(width: number, height: number, rem = Math.min(40, Math.max(13, 7 + height / 100))): { top: number; from: number[]; long: number[]; more: number[] } {
  const r = rem / height, foot = 1 - 9 * r;
  if (width <= height) return { top: .42, from: [0, 8 * r, 15 * r, foot], long: [8 * r, 7 * r, 7 * r, 9 * r], more: [-.12, -.18, -.12, .3] };
  if (height <= 480) return { top: .4, from: [0, 5 * r, 9 * r, foot], long: [5 * r, 4 * r, 4 * r, 9 * r], more: [-.14, -.16, -.1, .3] };
  return { top: .34, from: [0, .09, .78, .91], long: [.09, .13, .13, .09], more: [-.18, -.16, .16, .2] };
}

/** The sixteen numbers the last pass reads. `dark` 0..1 how far the edges have come up, `hurt` 0..1 the red one after a hit. */
export function edges(width: number, height: number, dark: number, hurt: number, out = new Float32Array(16)): Float32Array {
  const { top, from, long, more } = ramps(width, height); out[0] = top; out[1] = hurt; out[2] = dark; for (let i = 0; i < 4; i++) { out[4 + i] = from[i]; out[8 + i] = 1 / long[i]; out[12 + i] = more[i]; } return out;
}
