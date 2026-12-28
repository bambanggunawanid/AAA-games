import type { Obstacle, Track } from './types.ts';
import { NATURE, type CarKind } from './shapes.ts';

/** public/assets/world/instances.json, dress.json, crowd.json: centimetres, quaternion times 32767, scale times 1000. */
export interface InstanceData {
  types: readonly string[];
  pos: ArrayLike<number>; quat: ArrayLike<number>; scale: ArrayLike<number>; type: ArrayLike<number>;
}

export type Stuff = 'steel' | 'stone' | 'wood' | 'rock';
export type Light = 'cone' | 'post' | 'bush' | 'bale' | 'sign';

/** An obstacle that knows its name, for the words after a crash. With `box` it is an oriented box and r is the circle around it. */
export type Solid = Obstacle & {
  what?: string;
  soft?: boolean;                              // catches a rider who is not too fast
  stuff?: Stuff;                               // what sparks or splinters
  box?: { hx: number; hz: number; ux: number; uz: number };       // half sizes, and the box's own X axis in the world; its Z axis is (-uz, ux)
  light?: Light;                               // is knocked; cones, posts and bushes let him through, bales and signs also hold him
  id?: number;                                 // index of the placed model, counted through all lists in the order they were given
  car?: { kind: CarKind; frame: Float64Array };                   // a parked car: what falls on it finds its real shape (shapes.ts), not the box
  /** A rock or a tree: a body that falls finds what is drawn, `k` times the model, which reaches `reach` metres around (x, z). Riders keep out of the cylinder. */
  form?: { model: string; frame: Float64Array; k: number; reach: number };
  covered?: boolean;                           // another cylinder of something that has a form
  low?: boolean;                               // a stone that wheels roll over: only somebody who lies there feels it
};

type Part = readonly [number, number, number?, number?];        // centre (x, z) in the model; with half sizes (x, z) it is a box, without a circle of radius r
interface Shape { kind: Obstacle['kind']; h: number; r?: number; at?: readonly Part[]; what?: string; soft?: boolean; stuff?: Stuff; light?: Light; /** Metres around its middle that its form reaches. */ form?: number }
const box = (hx: number, hz: number, x = 0, z = 0): readonly Part[] => [[x, z, hx, hz]];
const house = (what: string, w: number, d: number, stuff: Stuff = 'wood', h = 5): Shape => ({ kind: 'wall', h, at: box(w / 2, d / 2), what, stuff });
const wall = (what: string, stuff: Stuff, h: number, hx: number, hz: number, x = 0, z = 0): Shape => ({ kind: 'wall', h, at: box(hx, hz, x, z), what, stuff });
const prop = (what: string, stuff: Stuff, h: number, hx: number, hz: number, x = 0, z = 0): Shape => ({ kind: 'prop', h, at: box(hx, hz, x, z), what, stuff });
const post = (what: string, r: number, h: number, stuff: Stuff = 'steel', at?: readonly Part[]): Shape => ({ kind: 'pole', r, h, what, stuff, at });
const sign = (what: string, h: number, at: readonly Part[], r = 0.06): Shape => ({ kind: 'sign', r, h, what, soft: true, light: 'sign', stuff: 'steel', at });
const bush = (r: number, h: number): Shape => ({ kind: 'prop', r, h, what: 'the bushes', light: 'bush' });
const tree = (r: number, form = 3.1): Shape => ({ kind: 'tree', r, h: 5, stuff: 'wood', form });
const rock = (r: number, h: number, at?: readonly Part[], form = 1.1): Shape => ({ kind: 'rock', r, h, stuff: 'rock', at, form });
/** Cut faces lean out at the front (+Z); `face` is as far as their knees stick out below head height. */
const cliff = (face: number): Shape => ({ kind: 'cliff', h: 5, stuff: 'rock', at: box(4.2, (face + 1.5) / 2, 0, (face - 1.5) / 2) });

/** What stands in the way, by model name; measured on the models, or their footprints in docs/CHAPTER_TWO.md. First match wins. */
const SHAPES: readonly (readonly [RegExp, Shape])[] = [
  // the land
  [/^oak/, tree(0.45)], [/^cypress/, tree(0.34)], [/^pine_a$/, tree(0.4)], [/^pine_b$/, tree(0.32)], [/^euca_a$/, tree(0.5)], [/^euca_b$/, tree(0.38)], [/^palm/, tree(0.25)],
  [/^rock_[abd]$/, rock(0.65, 0.75)], [/^rock_c$/, rock(0.72, 0.8)], [/^rock/, rock(0.6, 0.75)], [/^outcrop/, rock(1.9, 2.2, [[-0.7, 0], [0.7, 0]], 3.3)],
  [/^cliff_a$/, cliff(1.74)], [/^cliff_c$/, cliff(1.86)], [/^cliff/, cliff(2)],
  [/^shrub_toyon/, bush(1, 2.2)], [/^shrub_coyote/, bush(0.75, 1.3)], [/^shrub_chamise/, bush(0.62, 1.4)], [/^shrub_(sage|dry)/, bush(0.55, 0.9)], [/^agave/, bush(0.5, 0.72)],
  [/^pampas/, bush(0.6, 1.6)], [/^ceanothus/, bush(0.8, 1.5)], [/^manzanita/, bush(0.75, 1.5)], [/^(fern|reeds)/, bush(0.4, 0.7)],
  [/^log_/, prop('a log', 'wood', 0.45, 1.3, 0.25)], [/^stump/, post('a tree stump', 0.35, 0.5, 'wood')], [/^driftwood/, prop('driftwood', 'wood', 0.35, 0.9, 0.2)],
  [/^(cow|horse)/, prop('a farm animal', 'wood', 1.6, 0.4, 1.15)], [/^deer/, prop('a deer', 'wood', 1.4, 0.22, 0.7)], [/^seal/, prop('a seal', 'wood', 0.7, 0.35, 0.8)],
  // along the road
  [/^cone$/, { kind: 'prop', r: 0.17, h: 0.69, light: 'cone' }], [/^delineator$/, { kind: 'pole', r: 0.05, h: 1.2, light: 'post' }],
  [/^chevron/, sign('a sign', 1.84, box(0.25, 0.05))], [/^sign_speed/, sign('a sign', 2.3, box(0.31, 0.05))], [/^sign/, sign('a sign', 2.7, [[0, 0]])], [/^flag_/, sign('a flag', 4, [[0, 0]], 0.05)],
  [/^lantern/, sign('a lantern', 1, [[0, 0]], 0.12)], [/^road_work/, sign('the road works', 1.1, box(0.95, 0.25))],
  [/^haybale/, { kind: 'prop', h: 0.47, what: 'the hay bales', soft: true, light: 'bale', stuff: 'wood', at: box(0.58, 0.32) }],
  [/^guardrail_end/, { kind: 'wall', h: 0.86, what: 'the end of the rail', stuff: 'steel', at: box(0.17, 0.58, 0, 0.04) }],
  [/^bridge$/, { kind: 'wall', h: 1.6, what: 'the parapet', stuff: 'stone', at: [-5.06, 5.06].flatMap(x => [0, 160].map(z => [x, z, 0.3, 0.46] as const)) }],       // the four end posts; between them the rider knows the line itself
  [/^pole/, post('a pole', 0.15, 9.5, 'wood')], [/^lamp_post/, post('a lamp post', 0.12, 6.5)], [/^string_lights/, post('a pole', 0.07, 3, 'wood', [[-4, 0], [4, 0]])], [/^bunting/, post('a pole', 0.05, 3, 'wood', [[-5, 0], [5, 0]])],
  [/^radio_mast/, post('the mast', 0.7, 42)], [/^windpump$/, post('the wind pump', 0.9, 9)], [/^turbine$/, post('the turbine', 2.2, 80)], [/^telescope/, post('the telescope', 0.25, 1.5)], [/^campfire/, post('the camp fire', 0.6, 0.4, 'stone')],
  [/^mailbox/, prop('a mailbox', 'wood', 1.3, 0.1, 0.25)], [/^mail_row/, prop('the mailboxes', 'wood', 1.3, 0.8, 0.25)], [/^trash/, { kind: 'prop', r: 0.32, h: 0.9, what: 'a trash can', stuff: 'steel' }],
  [/^boulder_sign/, { kind: 'sign', h: 1.6, what: 'the sign', stuff: 'stone', at: box(1.4, 0.42, 0, 0.08) }], [/^billboard/, wall('the billboard', 'wood', 5, 4, 0.3)],
  [/^arch/, { kind: 'pole', h: 5.5, what: 'the arch', stuff: 'wood', at: [[-6.27, 0, 0.85, 1.23], [6.27, 0, 0.85, 1.23]] }],
  [/^fence/, wall('the fence', 'wood', 1.3, 1.55, 0.08)], [/^picket_fence/, wall('the fence', 'wood', 1, 1.5, 0.06)], [/^wood_gate/, wall('the gate', 'wood', 1.3, 2, 0.1)],
  [/^stone_wall_end/, wall('the wall', 'stone', 0.95, 0.35, 0.3)], [/^stone_wall/, wall('the wall', 'stone', 0.9, 1.5, 0.28)], [/^barrier/, wall('the barrier', 'steel', 1.1, 1.1, 0.25)],
  // cars, furniture and houses
  [/^wagon$/, prop('a parked car', 'steel', 1.6, 0.98, 2.78)], [/^(van|pickup)$/, prop('a parked car', 'steel', 1.8, 0.98, 2.45)],
  [/^bench/, prop('a bench', 'wood', 0.9, 0.9, 0.33)], [/^picnic/, prop('a picnic table', 'wood', 0.85, 0.94, 0.88)], [/^surf_rack/, prop('the surf rack', 'wood', 2.9, 1.86, 0.57)], [/^bus_stop/, prop('the bus stop', 'wood', 2.5, 1.6, 0.9)],
  [/^fruit_stand/, prop('the fruit stand', 'wood', 2.4, 1.5, 1)], [/^podium/, prop('the podium', 'wood', 1, 1.6, 0.6)], [/^speakers/, prop('the speakers', 'wood', 2.4, 0.65, 0.5)], [/^tent/, prop('the tent', 'wood', 3, 1.5, 1.5)],
  [/^bleachers/, wall('the stand', 'steel', 2.2, 4, 1.95, 0, -2)], [/^lifeguard/, wall('the tower', 'wood', 4, 2, 3.2, 0, -1)], [/^beach_shack/, house('the shack', 6.8, 6.8)],
  [/^farmhouse/, house('the farmhouse', 11, 9)], [/^ranch_a/, house('the house', 14, 8)], [/^ranch_b/, house('the house', 12, 8)], [/^barn/, house('the barn', 14, 10)], [/^cabin/, house('the cabin', 6, 5)],
  [/^gas_station/, house('the gas station', 16, 12, 'stone')], [/^diner/, house('the diner', 14, 8, 'steel')], [/^greenhouse/, house('the greenhouse', 8, 4, 'steel', 3)], [/^lighthouse/, { ...post('the lighthouse', 3.5, 19, 'stone'), kind: 'wall' }], [/^water_tower/, { ...post('the water tower', 2, 11, 'wood'), kind: 'wall' }],
];

/** Ridden through or over, or never within reach. Parts of other models ("van/wheel_fl") are harmless too. The guard rails themselves are a line along the road that the rider knows. */
const HARMLESS = /^(guardrail|pebbles|iceplant|weed|grass|branch_litter|leaf_litter|fan_|pelican|gull|dog|balloon|plane|propeller|banner|windpump_rotor|turbine_rotor|pier|seastack|sail_|fishing_boat|buoy)|\//;

const shapeOf = (name: string): Shape | undefined => (name.includes('/') ? undefined : SHAPES.find(([re]) => re.test(name))?.[1]);
/** Model names that have no rule and are not on the list of harmless things. Should be empty. */
export const unruled = (types: readonly string[]): string[] => types.filter(t => !shapeOf(t) && !HARMLESS.test(t));

/** Farther than this from the asphalt nobody gets before they crash or stop. */
const REACH = 16;
/** Stones lower than this are ridden over, bushes lower than the second are only stalks. Lower than the third nobody feels a stone, not even in the ribs. */
const LOW = 0.26, LOW_BUSH = 0.5, PEBBLE = 0.12;
/** Nothing solid comes closer to the asphalt than this: what looks clear must be clear. */
const CLEAR = 0.25;
/** How far long and heavy things reach into the ground. */
const FOOT = 3;

/** Everything a rider can hit, from the placed models beside the road. Several lists count as one: Solid.id and the id of 'knock' events go on from list to list. */
export function collectObstacles(lists: InstanceData | readonly InstanceData[], track: Track): Solid[];
/** The names given apart from a single list. */
export function collectObstacles(list: InstanceData, types: readonly string[], track: Track): Solid[];
export function collectObstacles(given: InstanceData | readonly InstanceData[], b: Track | readonly string[], c?: Track): Solid[] {
  const track = c ?? b as Track, lists = 'pos' in given ? [given] : given, out: Solid[] = [];
  let first = 0;
  for (const list of lists) { collect(list, c ? b as readonly string[] : list.types, track, first, out); first += list.type.length; }
  return out;
}

function collect(list: InstanceData, types: readonly string[], track: Track, first: number, out: Solid[]): void {
  const shapes = types.map(shapeOf), size = shapes.map(s => Math.max(0, ...(s?.at ?? [[0, 0]]).map(p => Math.hypot(p[0], p[1]) + (p[2] === undefined ? s?.r ?? 0 : Math.hypot(p[2], p[3]!)))));
  let hint = 0;
  const beyond = (x: number, z: number, s: number) => { const p = track.project(x, z, s), road = track.at(p.s); return Math.abs(p.d) - (p.d < 0 ? road.hwl : road.hwr); };
  for (let i = 0; i < list.type.length; i++) {
    const t = list.type[i], shape = shapes[t], k = list.scale[i] / 1000;
    if (!shape || shape.h * k < (shape.light === 'bush' ? LOW_BUSH : shape.kind === 'rock' ? PEBBLE : LOW)) continue; const low = shape.h * k < LOW && !shape.light;
    const x = list.pos[i * 3] / 100, y = list.pos[i * 3 + 1] / 100, z = list.pos[i * 3 + 2] / 100;
    const at = track.project(x, z, hint); hint = at.s;
    if (Math.abs(at.d) > REACH + 6 + size[t] * k) continue;
    const qx = list.quat[i * 4] / 32767, qy = list.quat[i * 4 + 1] / 32767, qz = list.quat[i * 4 + 2] / 32767, qw = list.quat[i * 4 + 3] / 32767;
    const xx = 1 - 2 * (qy * qy + qz * qz), xy = 2 * (qx * qy + qw * qz), xz = 2 * (qx * qz - qw * qy), zx = 2 * (qx * qz + qw * qy), zy = 2 * (qy * qz - qw * qx), zz = 1 - 2 * (qx * qx + qy * qy);
    if (low && !NATURE.includes(types[t])) continue; const at0 = out.length, natural = shape.form && NATURE.includes(types[t]) ? { model: types[t], frame: Float64Array.of(xx, xy, xz, 2 * (qx * qy - qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz + qw * qx), zx, zy, zz, x, y, z), k, reach: 0 } : null;
    for (const [cx, cz, px, pz] of shape.at ?? [[0, 0]]) {
      const wx = x + k * (xx * cx + zx * cz), wz = z + k * (xz * cx + zz * cz), over = beyond(wx, wz, at.s);
      const o: Solid = { x: wx, y: y + k * (xy * cx + zy * cz), z: wz, r: (shape.r ?? 0) * k, h: shape.h * k, kind: shape.kind, what: shape.what, soft: shape.soft, stuff: shape.stuff, light: shape.light, id: first + i }; if (low) o.low = true;
      if (px === undefined || pz === undefined) {
        o.r = Math.min(o.r, over - CLEAR);
        if (over > REACH || o.r <= 0.02) continue;
        if (natural && out.length === at0) { o.form = natural; natural.reach = shape.form! * k + Math.hypot(wx - x, wz - z); } else if (natural) o.covered = true;
        out.push(o); continue;
      }
      // the heading of the longer side: upright things lean a little with the slope
      const long = px >= pz, ax = long ? xx : zz, az = long ? xz : -zx, l = Math.hypot(ax, az) || 1, ux = ax / l, uz = az / l;
      let hx = px * k, hz = pz * k;
      if (over - Math.hypot(hx, hz) > REACH) continue;
      for (let n = 0; n < 12 && [[1, 1], [1, -1], [-1, 1], [-1, -1], [1, 0], [-1, 0], [0, 1], [0, -1]].some(([a, b]) => beyond(wx + a * hx * ux - b * hz * uz, wz + a * hx * uz + b * hz * ux, at.s) < CLEAR); n++) { hx *= 0.85; hz *= 0.85; }
      o.box = { hx, hz, ux, uz }; o.r = Math.hypot(hx, hz);
      if (shape.what === 'a parked car' && k === 1) o.car = { kind: types[t] as CarKind, frame: Float64Array.of(xx, xy, xz, 2 * (qx * qy - qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz + qw * qx), zx, zy, zz, x, y, z) };
      if (Math.max(px, pz) > 2.5) { o.y -= FOOT; o.h += FOOT; }                 // a house on a slope has foundations, nobody rides under it
      if (over > CLEAR && hx > 0.02) out.push(o);
    }
  }
}

export interface Hazards {
  /** The firm obstacle a body of radius r at (x, y, z) touches, or null. Cones, posts and bushes do not count. */
  hit(x: number, y: number, z: number, r: number): Solid | null;
  /** Everything within an arm's length of (x, z), in no order, some a little farther. */
  near(x: number, z: number): readonly Solid[];
  /** The same for a body that falls: with the low stones. */
  under(x: number, z: number): readonly Solid[];
}

const CELL = 8, MARGIN = 0.95, NONE: readonly Solid[] = [];
const key = (i: number, j: number) => (i + 4096) * 8192 + j + 4096;

/** Uniform grid over the obstacles; every cell lists all that reach into it, so a query looks at one cell only. */
export function createHazards(list: readonly Solid[]): Hazards { const it = hazardsInPieces(list); for (;;) { const r = it.next(); if (r.done) return r.value; } }
/** The same with a stop now and then, for a list that grows while somebody rides. Done once, and then `createHazards` has it at hand. */
export function* hazardsInPieces(list: readonly Solid[]): Generator<void, Hazards> {
  const had = made.get(list); if (had) return had; let n = 0;
  const cells = new Map<number, Solid[]>(), all = new Map<number, Solid[]>();
  const put = (m: Map<number, Solid[]>, o: Solid, r: number): void => {
    const b = o.box, rx = (b ? Math.abs(b.ux) * b.hx + Math.abs(b.uz) * b.hz : r) + MARGIN, rz = (b ? Math.abs(b.uz) * b.hx + Math.abs(b.ux) * b.hz : r) + MARGIN;
    for (let i = Math.floor((o.x - rx) / CELL); i <= Math.floor((o.x + rx) / CELL); i++)
      for (let j = Math.floor((o.z - rz) / CELL); j <= Math.floor((o.z + rz) / CELL); j++) { const k = key(i, j), c = m.get(k); if (c) c.push(o); else m.set(k, [o]); }
  };
  for (const o of list) { put(all, o, Math.max(o.r, o.form?.reach ?? 0)); if (!o.low) put(cells, o, o.r); if (++n % 200 === 0) yield; }
  const near = (x: number, z: number) => cells.get(key(Math.floor(x / CELL), Math.floor(z / CELL))) ?? NONE;
  const own: Hazards = {
    near, under: (x, z) => all.get(key(Math.floor(x / CELL), Math.floor(z / CELL))) ?? NONE,
    hit(x, y, z, r) {
      const c = near(x, z);
      let best: Solid | null = null, depth = 0;
      for (let i = 0; i < c.length; i++) {
        const o = c[i];
        if (y > o.y + o.h || y + 1.7 < o.y || (o.light && !o.soft)) continue;
        const p = r - gap(o, x, z);
        if (p > depth) { depth = p; best = o; }
      }
      return best;
    },
  }; made.set(list, own); return own;
}
const made = new WeakMap<readonly Solid[], Hazards>();

/** Metres from (x, z) to the face of o, negative inside. */
export function gap(o: Solid, x: number, z: number): number {
  const dx = x - o.x, dz = z - o.z, b = o.box;
  if (!b) return Math.hypot(dx, dz) - o.r;
  const a = Math.abs(dx * b.ux + dz * b.uz) - b.hx, c = Math.abs(dz * b.ux - dx * b.uz) - b.hz;
  return a > 0 && c > 0 ? Math.hypot(a, c) : Math.max(a, c);
}
