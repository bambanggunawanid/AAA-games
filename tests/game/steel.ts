/** What is really drawn: cars as fine grids and riders down to every vertex of skin, clothes, board and gear. For tests that ask whether anything is inside a car. */
import { existsSync, readFileSync } from 'node:fs';
import type { Shared } from '../../src/engine/engine.ts';
import { decodePng, parseGltf, type Files, type Gltf } from '../../src/engine/files.ts';
import { createRiders, type RiderView, type Riders } from '../../src/engine/riders.ts';
import type { SkinDraw } from '../../src/engine/scene.ts';
import type { CarView, RiderState } from '../../src/game/types.ts';
import { blankRider } from '../../src/game/rider.ts';
import { usualLook, type GearId } from '../../src/game/roster.ts';
import { boxShapes, readNature, readShapes, type Shapes } from '../../src/game/shapes.ts';
import type { Road } from '../../src/game/track.ts';
import type { RiderNetState } from '../../src/net/types.ts';

const folder = new URL('../../public/assets/models/', import.meta.url), files = { bytes: async (p: string) => { const b = readFileSync(new URL(p, folder)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); } } as unknown as Files;
const RIDERS = ['rider_a', 'rider_b', 'rider_c', 'rider_d', 'rider_e', 'rider_f', 'alien_a', 'alien_b', 'rider_anim', 'board', 'gear', 'hover'], KINDS = ['wagon', 'van', 'pickup'] as const;
export const drawable = [...RIDERS, ...KINDS].every(n => existsSync(new URL(`${n}.glb`, folder)));

/** The shapes on which bodies fall, as the game loads them. */
export const carShapes = async (): Promise<Shapes> => { const f = new URL('../world/cars.png', folder); const g = new URL('../world/nature.png', folder), nature = existsSync(g) ? readNature(await decodePng(await files.bytes('../world/nature.png')))! : undefined; return { ...(existsSync(f) ? readShapes(await decodePng(await files.bytes('../world/cars.png')))! : boxShapes()), nature }; };

/* ---------- cars ---------- */

/** Size of a cell in metres, and how wide a crack may be, in cells, for the inside of the car still to be closed. */
const CELL = 0.03, CRACK = 2.5, MARGIN = 0.15;
interface Grid { nx: number; ny: number; nz: number; x0: number; z0: number; deep: Float32Array }

/** Distance of every cell to the nearest one marked with `want`, in cells (lower envelope of parabolas, one axis after the other). */
function distance(mark: Uint8Array, want: number, size: readonly [number, number, number]): Float32Array {
  const out = Float32Array.from(mark, m => (m === want ? 0 : 1e9)), n = Math.max(...size), f = new Float64Array(n), v = new Int32Array(n), z = new Float64Array(n + 1), step = [1, size[0], size[0] * size[1]];
  for (let a = 0; a < 3; a++) {
    const len = size[a], [b, c] = [0, 1, 2].filter(k => k !== a);
    for (let i = 0; i < size[b]; i++) for (let j = 0; j < size[c]; j++) {
      const o = i * step[b] + j * step[c], s = step[a]; for (let q = 0; q < len; q++) f[q] = out[o + q * s];
      let k = 0; v[0] = 0; z[0] = -1e20; z[1] = 1e20;
      for (let q = 1; q < len; q++) { let x = 0; do { x = (f[q] + q * q - f[v[k]] - v[k] * v[k]) / (2 * q - 2 * v[k]); } while (x <= z[k] && k-- > 0); k++; v[k] = q; z[k] = x; z[k + 1] = 1e20; }
      k = 0; for (let q = 0; q < len; q++) { while (z[k + 1] < q) k++; out[o + q * s] = (q - v[k]) ** 2 + f[v[k]]; }
    }
  }
  return out.map(Math.sqrt);
}
/** Everything that is reached from the corner without coming nearer than `room` cells to a marked one. */
function flood(gap: Float32Array, room: number, [nx, ny, nz]: readonly [number, number, number]): Uint8Array {
  const got = new Uint8Array(gap.length), todo = [gap.length - 1]; got[todo[0]] = 1;
  while (todo.length) {
    const c = todo.pop()!, i = c % nx, j = ((c / nx) | 0) % ny, k = (c / (nx * ny)) | 0;
    const go = (n: number) => { if (!got[n] && gap[n] > room) { got[n] = 1; todo.push(n); } };
    if (i > 0) go(c - 1); if (i < nx - 1) go(c + 1); if (j > 0) go(c - nx); if (j < ny - 1) go(c + nx); if (k > 0) go(c - nx * ny); if (k < nz - 1) go(c + nx * ny);
  }
  return got;
}
async function gridOf(kind: CarView['kind']): Promise<Grid> {
  const g = await parseGltf(files, `${kind}.glb`), tris: number[][] = [], lo = [9, 0, 9], hi = [-9, -9, -9];
  for (const n of g.nodes) if (n.mesh >= 0 && (n.name === `${kind}_LOD0` || n.name.startsWith('wheel'))) for (const p of g.meshes[n.mesh].prims) {
    const P = p.attrs.POSITION.data, corner = (i: number) => [0, 1, 2].map(a => { const v = P[i * 3 + a] + n.t[a]; lo[a] = Math.min(lo[a], v); hi[a] = Math.max(hi[a], v); return v; });
    for (let i = 0; i < p.indices.length; i += 3) tris.push([0, 1, 2].flatMap(k => corner(p.indices[i + k])));
  }
  const x0 = lo[0] - MARGIN, z0 = lo[2] - MARGIN, nx = Math.ceil((hi[0] + MARGIN - x0) / CELL), ny = Math.ceil((hi[1] + MARGIN) / CELL), nz = Math.ceil((hi[2] + MARGIN - z0) / CELL);
  const size = [nx, ny, nz] as const, cell = new Uint8Array(nx * ny * nz), plan = new Uint8Array(nx * nz);
  for (const t of tris) {
    const side = (a: number, b: number) => Math.hypot(t[a] - t[b], t[a + 1] - t[b + 1], t[a + 2] - t[b + 2]), m = Math.max(1, Math.ceil(Math.max(side(0, 3), side(3, 6), side(6, 0)) / (CELL * 0.45)));
    for (let a = 0; a <= m; a++) for (let b = 0; a + b <= m; b++) {
      const u = a / m, v = b / m, w = 1 - u - v, y = t[1] * w + t[4] * u + t[7] * v, j = Math.max(0, Math.floor(y / CELL));
      const i = Math.floor((t[0] * w + t[3] * u + t[6] * v - x0) / CELL), k = Math.floor((t[2] * w + t[5] * u + t[8] * v - z0) / CELL);
      cell[(k * ny + j) * nx + i] = 1; if (y < 0.62) plan[k * nx + i] = 1;
    }
  }
  // the models are open below: within the outline of sills, bumpers and wheels the car reaches down to the road
  const flat = [nx, 1, nz] as const, open = distance(flood(distance(plan, 1, flat), CRACK, flat), 1, flat);
  for (let c = 0; c < nx * nz; c++) if (open[c] > CRACK) for (let j = 0; j * CELL < 0.23; j++) cell[(((c / nx) | 0) * ny + j) * nx + c % nx] = 1;
  const near = distance(flood(distance(cell, 1, size), CRACK, size), 1, size), air = Uint8Array.from(near, (d, c) => (d <= CRACK && !cell[c] ? 1 : 0));
  return { nx, ny, nz, x0, z0, deep: distance(air, 1, size).map(d => Math.max(0, (d - 0.5) * CELL)) };
}
let grids: Record<CarView['kind'], Grid> | null = null;

/** How many metres a point of the world is inside car c as it is drawn, 0 outside. Good to about 2 cm. */
export function deepIn(c: CarView, x: number, y: number, z: number): number {
  const g = grids![c.kind], dx = x - c.x, dy = y - c.y, dz = z - c.z, sy = Math.sin(c.yaw), cy = Math.cos(c.yaw), sp = Math.sin(c.pitch), cp = Math.cos(c.pitch), sr = Math.sin(c.roll), cr = Math.cos(c.roll);
  const x1 = cy * dx - sy * dz, z1 = sy * dx + cy * dz, y2 = cp * dy - sp * z1;
  const i = Math.floor((cr * x1 + sr * y2 - g.x0) / CELL), j = Math.max(0, Math.floor((cr * y2 - sr * x1) / CELL)), k = Math.floor((sp * dy + cp * z1 - g.z0) / CELL);
  return i < 0 || k < 0 || i >= g.nx || j >= g.ny || k >= g.nz ? 0 : g.deep[(k * g.ny + j) * g.nx + i];
}

/* ---------- riders ---------- */

const store = new Map<string, Gltf>();
export async function load(): Promise<void> {
  if (grids) return; for (const n of RIDERS) store.set(n, await parseGltf(files, `${n}.glb`)); grids = { wagon: await gridOf('wagon'), van: await gridOf('van'), pickup: await gridOf('pickup') };
}
export type Person = Omit<RiderView, 'look' | 'up'> & { who: number; gear: GearId; up?: RiderView['up'] };
interface Drawn { skin: SkinDraw; parts: { model: string; m: Float32Array }[] }

/** What createRiders wants to know about every model: the box around it and where it is fixed. */
function measured(): Map<string, unknown> {
  const out = new Map<string, unknown>();
  for (const [n, g] of store) for (const o of g.nodes) if (o.mesh >= 0) {
    const min = [9, 9, 9], max = [-9, -9, -9];
    for (const p of g.meshes[o.mesh].prims) { const P = p.attrs.POSITION.data; for (let i = 0; i < P.length; i++) { min[i % 3] = Math.min(min[i % 3], P[i]); max[i % 3] = Math.max(max[i % 3], P[i]); } }
    out.set(/^(.+?)_LOD\d$/.exec(o.name)?.[1] ?? `${n}/${o.name}`, { pivot: o.t, min, max });
  }
  return out;
}
/** Triangles of a model: its own file, or the one that has it among others ("board/wheel_fl", "skate_l"). */
function meshOf(model: string) {
  const g = store.get(model) ?? [...store.values()].find(q => q.nodes.some(n => n.name.startsWith(`${model}_LOD`))) ?? store.get(model.split('/')[0])!, named = (n: string) => g.nodes.find(o => o.name === n && o.mesh >= 0);
  return g.meshes[(named(`${model}_LOD1`) ?? named(`${model}_LOD0`) ?? named(model.split('/')[1]))!.mesh].prims;
}

/** Draws riders as the game does, cars at their side included, and keeps what went to the scene. */
export function createStage(track?: Road) {
  const drawn = new Map<string, Drawn>(); let list: Drawn[] = [], time = 0;
  const scene = { addSkinned: (skin: SkinDraw) => list.push({ skin, parts: [] }), add: (p: Drawn['parts'][number]) => list[list.length - 1].parts.push(p) };
  const riders = createRiders({ lib: { gltf: store, models: measured() }, scene, need: (f: string) => store.has(f) } as unknown as Shared, true)!;
  const ground = (x: number, z: number, s: number) => { if (!track) return 0; const p = track.project(x, z, s); return track.surfaceY(p.s, p.d); };
  /** How somebody was drawn last, for his fall. */
  const figure: Riders['figure'] = id => riders.figure(id);
  const up = (s: RiderNetState): RiderView['up'] => { if (!track) return [0, 1, 0]; const r = track.at(s.s); return [r.nx, r.ny, r.nz]; };
  return {
    figure,
    draw(people: readonly Person[], dt: number, cars: readonly CarView[]): void {
      const e = people[0].state, views = people.map(p => ({ ...p, look: { ...usualLook(p.who), gear: p.gear }, up: p.up ?? up(p.state) })); list = []; time += dt;
      riders.draw(views, dt, time, [e.x, e.y + 1.4, e.z + 3], ground, cars); drawn.clear(); views.forEach((v, i) => drawn.set(v.id, list[i]));
    },
    /** Every vertex drawn of somebody, in the world; `arm`: it belongs to an arm or a hand. */
    each(id: string, fn: (x: number, y: number, z: number, arm: boolean, part?: string) => void): void {
      const { skin, parts } = drawn.get(id)!, m = skin.joints, g = store.get(skin.model)!, arms = g.skins[0].joints.map(j => /^(upperarm|lowerarm|hand|thumb|index|middle|ring|pinky)/.test(g.nodes[j].name));
      for (const p of meshOf(skin.model)) {
        const P = p.attrs.POSITION.data, J = p.attrs.JOINTS_0?.data, W = p.attrs.WEIGHTS_0?.data; if (!J || !W) continue; const one = W instanceof Float32Array ? 1 : W instanceof Uint8Array ? 255 : 65535;
        for (let i = 0; i < p.attrs.POSITION.count; i++) {
          const at = [0, 0, 0]; let most = 0, bone = 0;
          for (let k = 0; k < 4; k++) {
            const w = W[i * 4 + k] / one, j = J[i * 4 + k]; if (!w) continue; if (w > most) { most = w; bone = j; }
            for (let r = 0; r < 3; r++) { const o = j * 12 + r * 4; at[r] += w * (m[o] * P[i * 3] + m[o + 1] * P[i * 3 + 1] + m[o + 2] * P[i * 3 + 2] + m[o + 3]); }
          }
          fn(at[0], at[1], at[2], arms[bone]);
        }
      }
      for (const { model, m: n } of parts) for (const p of meshOf(model)) {
        const P = p.attrs.POSITION.data, at = (i: number, r: number) => n[r] * P[i] + n[4 + r] * P[i + 1] + n[8 + r] * P[i + 2] + n[12 + r]; for (let i = 0; i < P.length; i += 3) fn(at(i, 0), at(i, 1), at(i, 2), false, model);
      }
    },
    /** How deep the deepest vertex of somebody at `o` is inside any of the cars: arms, and all the rest of him with his board, which may lie at `board`. */
    inside(id: string, o: { x: number; z: number }, cars: readonly CarView[], board = o): { body: number; arms: number } {
      const near = cars.filter(c => Math.hypot(c.x - o.x, c.z - o.z) < 5.5 || Math.hypot(c.x - board.x, c.z - board.z) < 4), out = { body: 0, arms: 0 };
      if (near.length) this.each(id, (x, y, z, arm) => { for (const c of near) { const d = deepIn(c, x, y, z); if (arm) out.arms = Math.max(out.arms, d); else out.body = Math.max(out.body, d); } });
      return out;
    },
  };
}
/** A rider on his wheels, for whatever a test says about him. */
export const stateOf = (o: Partial<RiderState>): RiderState => ({ ...blankRider(), ...o });
