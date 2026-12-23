/** Small portraits of the characters, drawn in the flat manner of the decks and in the colours of their usual outfit.
 *  The outline alone has to tell who it is: that is all a locked one shows. Box 48 x 56, cut off at the chest. */
import { CHARACTERS } from '../game/roster.ts';
import { hex } from './format.ts';

/** `by` below 1 darkens, above 1 lightens. */
const tone = (c: number, by: number) => hex([16, 8, 0].reduce((all, s) => all | Math.min(255, Math.round((c >> s & 255) * by)) << s, 0));
const chest = (half: number, c: number) => `<path fill="${hex(c)}" d="M${24 - half} 57V52C${24 - half} 46 ${29 - half} 43 19 41H29C${19 + half} 43 ${24 + half} 46 ${24 + half} 52V57z"/>`;
const neck = (c: number, half = 4) => `<path fill="${tone(c, .78)}" d="M${24 - half} 31h${2 * half}v11a${half} 3 0 0 1-${2 * half} 0z"/>`;
const head = (c: number, rx = 8.4, ry = 10.4) => `<ellipse cx="24" cy="26" rx="${rx}" ry="${ry}" fill="${hex(c)}"/>`;
const strap = '<path fill="none" stroke="#241c18" stroke-width="1.1" d="M16 23l5 13h6l5-13"/>';
const shell = (c: number, wide = 0) => `<path fill="${hex(c)}" d="M${13.4 - wide} 23.4C${12.4 - wide} 11 18 5.6 24 5.6S${35.6 + wide} 11 ${34.6 + wide} 23.4C31 21 17 21 ${13.4 - wide} 23.4z"/><path fill="${tone(c, 1.35)}" opacity=".55" d="M26 6.4C32 7.4 34.4 13 34.4 20.6C32.6 14 30.6 9.6 26 6.4z"/>`;
const shades = '<path fill="#1d1a1c" d="M15.6 24.4h16.8l-.8 3.6q-.7 1.9-3 1.9t-3-2l-.6-1.7h-2l-.6 1.7q-.7 2-3 2t-3-1.9z"/>';

type Colors = (typeof CHARACTERS)[number]['outfit'];
const DRAW: readonly ((o: Colors) => string)[] = [
  o => chest(15, o.shirt) + neck(o.skin) + head(o.skin) + `<path fill="${hex(o.hair)}" d="M15.4 22h2.2v7l-1.6 1.4zM32.6 22h-2.2v7l1.6 1.4z"/>` + strap + shell(o.helmet) + shades,
  o => chest(12.5, o.shirt) + neck(o.skin, 3.4) + head(o.skin, 7.8) + strap + shell(o.helmet, -.4)
    + `<path fill="none" stroke="${hex(o.hair)}" stroke-width="5.4" stroke-linecap="round" d="M15.4 25C10.6 31 11 40 13.4 50"/><path fill="none" stroke="${tone(o.hair, 1.5)}" stroke-width="1.1" d="M10.4 33l5.4 2.6M10 39l5.8 2M10.6 45l5.6 1.4"/>`,
  o => chest(21.5, o.shirt) + neck(o.skin, 7) + head(o.skin, 11, 11) + shell(o.helmet, 2.2)
    + `<path fill="${hex(o.hair)}" d="M13 25C14.6 29 17 29.6 20 28.6Q24 27 28 28.6C31 29.6 33.4 29 35 25C36.4 35 33 46 24 47.6C15 46 11.6 35 13 25z"/><path fill="${tone(o.skin, .6)}" d="M20.6 31.8q3.4 1.6 6.8 0q-3.4 3.4-6.8 0z"/>`,
  o => chest(10.5, o.shirt) + neck(o.skin, 3) + [[14, 27], [13, 31], [34, 27], [35, 31], [15.6, 34], [32.4, 34]].map(([x, y]) => `<circle cx="${x}" cy="${y}" r="3.5" fill="${hex(o.hair)}"/>`).join('') + head(o.skin, 7.6, 9.6)
    + `<path fill="${hex(o.helmet)}" d="M11 24.6C9.4 9 16.6 4.4 24 4.4S38.6 9 37 24.6C33 21.4 15 21.4 11 24.6z"/><path fill="${hex(o.shirt)}" d="M21.6 4.6h4.8v17.6h-4.8z"/><path fill="none" stroke="#f4ead6" stroke-width="1.3" stroke-linecap="round" d="M20.4 30.6q3.6 3 7.2 0"/>`,
  o => chest(15, o.shirt) + `<path fill="${hex(o.helmet)}" d="M17 41h14v-5H17z"/><path fill="${hex(o.helmet)}" d="M4.6 17.6C12 6.4 20 4.4 26 5C34.6 6 37.6 14 36.6 25C36 32.6 33 38 28 39.6H20C15.6 38.6 13.6 34 13.4 27.6C12 23 8 20.4 4.6 17.6z"/><path fill="#17202e" d="M17.4 21.4C22 18.6 31 18.6 36.4 20.6C36.8 25 36 28.6 34.8 30.8C29 32 22 31.6 18.6 29.4z"/><path fill="#8fb6c8" opacity=".7" d="M29 20.2l5.6.8-3.4 8.6-4 .2z"/><path fill="#d8402c" d="M8 17.4C17 12.4 27 11.6 36 14l.4 2.4C27 14.4 18 15 11 19.4z"/>`,
  o => chest(14, o.shirt) + `<path fill="${tone(o.shirt, .72)}" d="M16.6 41.6L24 48l7.4-6.4-2-2.2H18.6z"/>` + neck(o.skin, 3.6) + `<path fill="${hex(o.hair)}" d="M14.6 21C13 30 14.6 36 17.4 38.4L19 28zM33.4 21C35 30 33.4 36 30.6 38.4L29 28z"/>` + head(o.skin, 7.8) + shell(o.helmet)
    + `<path fill="#2c2724" d="M12.8 14.6h22.4v2H12.8z"/><rect x="15.4" y="11.6" width="8.2" height="7" rx="3.2" fill="#ee9a34" stroke="#2c2724" stroke-width="1.5"/><rect x="24.4" y="11.6" width="8.2" height="7" rx="3.2" fill="#ee9a34" stroke="#2c2724" stroke-width="1.5"/><rect x="33" y="20.6" width="4.6" height="8" rx="2" fill="#2c2724"/><path fill="none" stroke="#2c2724" stroke-width="1.2" d="M35.4 28q-1 5.4-7 5.6"/>`,
  o => chest(11.5, o.shirt) + neck(o.skin, 2.6) + `<path fill="${hex(o.helmet)}" d="M18 13C12.6 9 11 4.6 11.6 .8C16 3.4 20 7 22 11zM30 13C35.4 9 37 4.6 36.4 .8C32 3.4 28 7 26 11z"/>`
    + `<path fill="${hex(o.skin)}" d="M24 5.4C33.6 5.4 36.8 13.6 35.2 21C33.6 28.6 27.6 37.4 24 37.4S14.4 28.6 12.8 21C11.2 13.6 14.4 5.4 24 5.4z"/><path fill="#17122a" d="M14.8 19.4C18 18.8 21.6 21.6 22.6 26.4C18.6 27 15.4 24 14.8 19.4zM33.2 19.4C30 18.8 26.4 21.6 25.4 26.4C29.4 27 32.6 24 33.2 19.4z"/><path fill="#b9a4ff" d="M16.4 20.6l2.6 1-.6 1.8zM31.6 20.6l-2.6 1 .6 1.8z"/><path fill="none" stroke="${hex(o.helmet)}" stroke-width="1.5" d="M15.6 44.4L24 50l8.4-5.6"/>`,
  o => chest(22.5, o.shirt) + `<path fill="${tone(o.shirt, 1.45)}" d="M5 48C7 41 12 38.6 24 38.6S41 41 43 48C34 44.4 14 44.4 5 48z"/><path fill="${hex(o.skin)}" d="M24 10C33 10 37 15.6 37.4 23C39.6 32 34.6 42 24 42S8.4 32 10.6 23C11 15.6 15 10 24 10z"/>`
    + `<path fill="${hex(o.helmet)}" d="M20.4 14.6L17 5.4l4.8 3L24 2.4l2.2 6 4.8-3-3.4 9.2q-3.6-1.4-7.2 0z"/><path fill="${tone(o.skin, .66)}" d="M12.6 20.4L22.8 23.6l-.6 2.2-9.8-2.6zM35.4 20.4L25.2 23.6l.6 2.2 9.8-2.6z"/><circle cx="17.8" cy="26.4" r="1.9" fill="#ffb060"/><circle cx="30.2" cy="26.4" r="1.9" fill="#ffb060"/><path fill="${tone(o.skin, .5)}" d="M14.6 33q9.4-3 18.8 0q-9.4 5.4-18.8 0z"/><path fill="#f3e8cc" d="M16.6 33.4l1.2-4.4 1.6 4zM31.4 33.4l-1.2-4.4-1.6 4z"/>`,
];
const drawn = CHARACTERS.map((c, i) => `<svg class="face" viewBox="0 0 48 56" aria-hidden="true">${(DRAW[i] ?? DRAW[0])(c.outfit)}</svg>`);
export const face = (who: number): string => drawn[who] ?? drawn[0];

/** The sign for "one of them" in lists, on name tags and in the row of foes. Takes its colour from --c. */
export const alienSign = '<svg class="alien" viewBox="-1 -1 18 20" aria-hidden="true"><path class="skull" d="M8 .4C13.4 .4 16 4 15.6 8.4C15.2 12.8 10.6 17.6 8 17.6S.8 12.8 .4 8.4C0 4 2.6 .4 8 .4z"/><path class="eyes" d="M2.4 7.6C4.6 7.4 6.6 9 7 11.8C4.6 12 2.8 10.4 2.4 7.6zM13.6 7.6C11.4 7.4 9.4 9 9 11.8C11.4 12 13.2 10.4 13.6 7.6z"/></svg>';
export const rocketSign = '<svg class="rocket" viewBox="0 0 12 26" aria-hidden="true"><path d="M6 0C9 3 9.8 7 9.6 12L12 16.6V21L8.8 19.4H3.2L0 21v-4.4L2.4 12C2.2 7 3 3 6 0z"/><path class="flame" d="M4 21h4L6 26z"/></svg>';
export const droneSign = '<svg class="drone" viewBox="0 0 32 18" aria-hidden="true"><path d="M1 2.4h11v1.8H7.6v3H11l1.6-1.8h6.8L21 7.2h3.4v-3H20V2.4h11v1.8h-4.2v4.4q0 1.4-1.4 1.4H21.4L20 13.2h-8L10.6 10H6.6q-1.4 0-1.4-1.4V4.2H1zM14 14.4h4v2.6h-4z"/></svg>';
export const lampSign = '<svg class="lamp" viewBox="0 0 30 22" aria-hidden="true"><path d="M15 2C21.6 2 25 6.4 25 11S21.6 20 15 20C12.8 15 12.8 7 15 2z"/><path class="beam" d="M10.4 5L2 3M9.6 11H0M10.4 17L2 19"/></svg>';
