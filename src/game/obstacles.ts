import type { Obstacle, Track } from './types.ts';

/** public/assets/world/instances.json: centimetres, quaternion times 32767, scale times 1000. */
export interface InstanceData {
  types: readonly string[];
  pos: ArrayLike<number>; quat: ArrayLike<number>; scale: ArrayLike<number>; type: ArrayLike<number>;
}

type Shape = { kind: Obstacle['kind']; r: number; h: number; at?: readonly (readonly [number, number])[] };   // at: circle centres (x, z) in the model
const row = (half: number, n: number, z = 0) => Array.from({ length: n }, (_, i) => [-half + (2 * half * i) / (n - 1), z] as const);

/** What stops a rider, by model name. First match wins; anything not listed (shrubs, cones, delineators, pebbles) is ridden through. */
const SHAPES: [RegExp, Shape][] = [
  [/^oak/, { kind: 'tree', r: 0.34, h: 5 }], [/^cypress/, { kind: 'tree', r: 0.3, h: 5 }],
  [/^rock/, { kind: 'rock', r: 0.45, h: 0.7 }], [/^outcrop/, { kind: 'rock', r: 1.05, h: 2.4, at: row(0.85, 3) }],
  [/^cliff/, { kind: 'cliff', r: 1.25, h: 5, at: row(2.9, 4) }],                        // cut face 8 m wide, 3 m deep
  [/^pole/, { kind: 'pole', r: 0.15, h: 9.5 }], [/^(sign|chevron)/, { kind: 'sign', r: 0.06, h: 2.2 }],
  [/^boulder_sign/, { kind: 'sign', r: 0.35, h: 1.4, at: row(0.7, 3) }], [/^arch/, { kind: 'pole', r: 0.25, h: 5.5, at: [[-5.75, 0], [5.75, 0]] }],
  [/^mailbox/, { kind: 'pole', r: 0.1, h: 1.2 }], [/^trash/, { kind: 'prop', r: 0.32, h: 1 }], [/^haybale/, { kind: 'prop', r: 0.5, h: 0.5, at: [[-0.25, 0], [0.25, 0]] }],
  [/^fence/, { kind: 'prop', r: 0.12, h: 1.2, at: row(1.4, 7) }], [/^(bench|picnic|surf_rack)/, { kind: 'prop', r: 0.5, h: 0.9, at: row(0.5, 2) }],
  [/^lifeguard/, { kind: 'prop', r: 1.4, h: 4 }], [/^beach_shack/, { kind: 'prop', r: 1.8, h: 4, at: [[-1.6, -1], [1.6, -1], [-1.6, 1], [1.6, 1]] }],
];

/** The list, and how far outside the asphalt the placed guard rails stand (undefined without any). Pass it to createSession as it is. */
export type Placed = Obstacle[] & { rail?: number };

/** Farther than this from the asphalt nobody gets before they crash or stop. */
const REACH = 16;

/** Circles a rider can hit, from the placed models beside the road. */
export function collectObstacles(instances: InstanceData, types: readonly string[], track: Track): Placed {
  const shapes = types.map(name => SHAPES.find(([re]) => re.test(name))?.[1]), isRail = types.map(name => name === 'guardrail');
  const out: Placed = [], rails: number[] = [];
  let hint = 0;
  for (let i = 0; i < instances.type.length; i++) {
    const shape = shapes[instances.type[i]], rail = isRail[instances.type[i]];
    if (!shape && !rail) continue;
    const x = instances.pos[i * 3] / 100, y = instances.pos[i * 3 + 1] / 100, z = instances.pos[i * 3 + 2] / 100;
    const at = track.project(x, z, hint); hint = at.s;
    if (!shape) { const road = track.at(at.s); rails.push(Math.abs(at.d) - (at.d < 0 ? road.hwl : road.hwr)); continue; }
    if (Math.abs(at.d) > REACH + 6) continue;
    const k = instances.scale[i] / 1000, qx = instances.quat[i * 4] / 32767, qy = instances.quat[i * 4 + 1] / 32767;
    const qz = instances.quat[i * 4 + 2] / 32767, qw = instances.quat[i * 4 + 3] / 32767;
    for (const [cx, cz] of shape.at ?? [[0, 0]]) {
      const wx = x + k * ((1 - 2 * (qy * qy + qz * qz)) * cx + 2 * (qx * qz + qw * qy) * cz);
      const wz = z + k * (2 * (qx * qz - qw * qy) * cx + (1 - 2 * (qx * qx + qy * qy)) * cz);
      const p = track.project(wx, wz, at.s), road = track.at(p.s), over = Math.abs(p.d) - (p.d < 0 ? road.hwl : road.hwr);
      if (over > REACH) continue;
      // never let a circle hang over the asphalt: what looks clear must be clear
      const r = Math.min(shape.r * k, over - 0.25);
      if (r > 0.02) out.push({ x: wx, y, z: wz, r, h: shape.h * k, kind: shape.kind });
    }
  }
  // the beam stands about ten centimetres in front of its posts
  if (rails.length) out.rail = Math.min(2.6, Math.max(0.45, rails.sort((a, b) => a - b)[rails.length >> 1] - 0.1));
  return out;
}

export interface Hazards {
  /** The obstacle a body of radius r at (x, y, z) touches, or null. */
  hit(x: number, y: number, z: number, r: number): Obstacle | null;
}

const CELL = 8, MARGIN = 0.6;
const key = (i: number, j: number) => (i + 4096) * 8192 + j + 4096;

/** Uniform grid over the obstacles; every cell lists all circles that reach into it, so a query looks at one cell only. */
export function createHazards(list: readonly Obstacle[]): Hazards {
  const cells = new Map<number, Obstacle[]>();
  for (const o of list) {
    const r = o.r + MARGIN;
    for (let i = Math.floor((o.x - r) / CELL); i <= Math.floor((o.x + r) / CELL); i++)
      for (let j = Math.floor((o.z - r) / CELL); j <= Math.floor((o.z + r) / CELL); j++) {
        const k = key(i, j), c = cells.get(k);
        if (c) c.push(o); else cells.set(k, [o]);
      }
  }
  return {
    hit(x, y, z, r) {
      const c = cells.get(key(Math.floor(x / CELL), Math.floor(z / CELL)));
      if (!c) return null;
      let best: Obstacle | null = null, depth = 0;
      for (let i = 0; i < c.length; i++) {
        const o = c[i], dx = x - o.x, dz = z - o.z, reach = o.r + r;
        if (y > o.y + o.h || y + 1.7 < o.y) continue;
        const d2 = dx * dx + dz * dz;
        if (d2 < reach * reach) { const p = reach - Math.sqrt(d2); if (p > depth) { depth = p; best = o; } }
      }
      return best;
    },
  };
}
