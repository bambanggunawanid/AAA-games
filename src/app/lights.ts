/** Lamps. Hundreds stand along the coast; each picture is lit by the few that matter most, the others are only seen as points of light.
 *  Whatever moves and shines (head lamps, headlights, jets, explosions) is added anew every frame. */
import type { Engine } from '../engine/engine.ts';
import { type V3, quat, smooth, v3 } from '../engine/math.ts';

interface Lamp { p: V3; d: V3; inner: number; outer: number; reach: number; power: number; rgb: number[]; kind: number; phase: number; /** The player's own: always first in the list and never dimmed. */ own?: boolean }
/** `kind` of the lamps in dress.json. */
const enum Kind { Street, Window, String, Fire, Beacon, Flood }
const STREET = 42, DOWN: V3 = [0, -1, 0], RAD = Math.PI / 180;
export const linear = (c: number): number[] => [c >> 16 & 255, c >> 8 & 255, c & 255].map(x => { x /= 255; return x <= 0.04045 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4; });
/** Lamps that belong to models of the first list: place in the model, colour, power, reach, half angle. */
const FITTED: [RegExp, [V3, number, number, number, number, Kind][]][] = [
  [/^arch_/, [[[-3.2, 5.7, 0], 0xffe2b8, 2.2, 26, 62, Kind.Flood], [[3.2, 5.7, 0], 0xffe2b8, 2.2, 26, 62, Kind.Flood]]],
  [/^beach_shack/, [[[0, 2.5, 2.6], 0xffb45e, 0.9, 14, 180, Kind.Window]]], [/^lifeguard/, [[[0, 4.2, 1.4], 0xffd9a0, 0.6, 12, 180, Kind.Window]]],
  [/^pier/, [[[0, 3.2, 12], 0xffcf94, 1, 18, 180, Kind.String], [[0, 3.2, 30], 0xffcf94, 1, 18, 180, Kind.String], [[0, 3.2, 48], 0xffcf94, 1, 18, 180, Kind.String]]],
];

export interface Lights {
  /** Starts the list of this frame. */
  begin(eye: V3, ahead: V3, time: number): void;
  /** Something that shines now. Without a direction it shines all around; `cone` is the half angle in degrees. */
  add(p: V3, rgb: readonly number[], power: number, reach: number, d?: V3, cone?: number, own?: boolean): void;
  /** Hands the lamps that matter to the engine. */
  end(): void;
}

export function createLights(engine: Engine): Lights {
  const standing: Lamp[] = [], later: Lamp[] = [], make = (p: V3, d: V3, cone: number, reach: number, power: number, rgb: number[], kind: number): Lamp => ({ p, d, inner: cone >= 179 ? -1.5 : Math.cos(cone * 0.25 * RAD), outer: cone >= 179 ? -2 : Math.cos(Math.min(88, cone * 1.25) * RAD), reach, power, rgb, kind, phase: (p[0] * 7.3 + p[2] * 3.1) % 6.28 });
  for (const f of engine.late) for (const l of f.lamps ?? []) later.push(make([l[0], l[1], l[2]], v3.norm([l[3], l[4], l[5]]), l[6], l[7], l[8], linear(l[9]), l[10]));
  const f = engine.shared.scene.instances.file; for (let i = 0; i < f.count; i++) for (const [re, list] of FITTED) if (re.test(f.types[f.type[i]])) {
    const q = quat.norm(f.quat.slice(i * 4, i * 4 + 4)); for (const [at, c, power, reach, cone, kind] of list) { const o = quat.rot(q, at); standing.push(make([f.pos[i * 3] / 100 + o[0], f.pos[i * 3 + 1] / 100 + o[1], f.pos[i * 3 + 2] / 100 + o[2]], DOWN, cone, reach, power, linear(c), kind)); }
  }
  let whole = false;                                           // the lamps of the later part shine once their posts and houses stand
  const most = engine.quality.lite ? 8 : 24, out = new Float32Array(most * 12), moving: Lamp[] = [], near: { l: Lamp; far: number }[] = []; let eye: V3 = [0, 0, 0], ahead: V3 = [0, 0, 1], time = 0;
  const flicker = (l: Lamp) => (l.kind === Kind.Fire ? 0.78 + 0.16 * Math.sin(time * 11 + l.phase) + 0.12 * Math.sin(time * 23.7 + l.phase * 3) : 1);
  return {
    begin(e, a, t) { eye = e; ahead = a; time = t; moving.length = 0; },
    add(p, rgb, power, reach, d, cone = 180, own = false) { const l = make(p, d ?? DOWN, d ? cone : 180, reach, power, rgb as number[], -1); l.own = own; moving.push(l); },
    end() {
      near.length = 0; const night = engine.night, G = engine.glows; if (!whole && engine.enriched) { whole = true; standing.push(...later); }
      const consider = (l: Lamp) => { const x = l.p[0] - eye[0], y = l.p[1] - eye[1], z = l.p[2] - eye[2], d = Math.hypot(x, y, z); if (d > 420 + l.reach || x * ahead[0] + y * ahead[1] + z * ahead[2] < -l.reach) return; near.push({ l, far: l.own ? -1 : Math.hypot(x - ahead[0] * 4, y - ahead[1] * 4, z - ahead[2] * 4) / l.reach - (l.kind < 0 ? 0.15 : 0) }); };          // from where the player is, in reaches: the glow of a board beside him counts more than a head lamp forty metres away
      for (const l of moving) consider(l);
      if (night) for (const l of standing) {
        const d = Math.hypot(l.p[0] - eye[0], l.p[2] - eye[2]);
        if (l.kind === Kind.Beacon) { // a lighthouse: the beam sweeps, and blinds when it meets the eye
          const a = time * 0.55 + l.phase, b: V3 = [Math.sin(a), -0.012, Math.cos(a)], hit = Math.max(0, v3.dot(b, v3.norm(v3.sub(eye, l.p)))) ** 90; for (const s of [1, -1]) G.cone(l.p, [b[0] * s, b[1], b[2] * s], 900, 34, l.rgb, 0.035, 0.6); G.orb(l.p, 2.2 + 10 * hit, l.rgb, 2.5 + 14 * hit); continue;
        }
        if (d < 5200) G.orb(l.p, l.kind === Kind.Window ? 0.55 : l.kind === Kind.Fire ? 0.9 : l.kind === Kind.String ? 0.22 : 0.42, l.rgb, (l.kind === Kind.Window ? 0.35 : l.kind === Kind.Flood ? 2.2 : 1.7) * flicker(l) * smooth(5200, 3800, d));
        if ((l.kind === Kind.Street || l.kind === Kind.Flood) && d < 130) G.cone(l.p, l.d, Math.min(7, l.reach * 0.5), 3.1, l.rgb, 0.028 * smooth(130, 80, d), 0.12);
        if (d < 420) consider(l);
      }
      near.sort((a, b) => a.far - b.far); const n = Math.min(most, near.length), edge = near.length > most ? near[most].far : 0;
      for (let i = 0; i < n; i++) { const { l } = near[i], k = l.power * STREET * flicker(l) * (near.length > most && !l.own ? smooth(edge, edge - 0.15, near[i].far) : 1); out.set([l.p[0], l.p[1], l.p[2], l.kind < 0 ? -l.reach : l.reach, l.rgb[0] * k, l.rgb[1] * k, l.rgb[2] * k, l.outer, l.d[0], l.d[1], l.d[2], l.inner], i * 12); }
      engine.lamps(out, n);
    },
  };
}
