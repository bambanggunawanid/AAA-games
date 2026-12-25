/** What is really drawn: cars as fine grids and riders down to every vertex of skin, clothes, board and gear. For tests that ask whether anything is inside a car. */
import { existsSync, readFileSync } from 'node:fs';
import type { Shared } from '../../src/engine/engine.ts';
import { parseGltf, type Files, type Gltf } from '../../src/engine/files.ts';
import { createRiders, type RiderView } from '../../src/engine/riders.ts';
import type { SkinDraw } from '../../src/engine/scene.ts';
import type { CarView, RiderState } from '../../src/game/types.ts';
import { usualLook, type GearId } from '../../src/game/roster.ts';
import type { Road } from '../../src/game/track.ts';
import type { RiderNetState } from '../../src/net/types.ts';

const folder = new URL('../../public/assets/models/', import.meta.url), files = { bytes: async (p: string) => { const b = readFileSync(new URL(p, folder)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); } } as unknown as Files;
const RIDERS = ['rider_a', 'rider_b', 'rider_c', 'rider_d', 'rider_e', 'rider_f', 'alien_a', 'alien_b', 'rider_anim', 'board', 'gear', 'hover'], KINDS = ['wagon', 'van', 'pickup'] as const;
export const drawable = [...RIDERS, ...KINDS].every(n => existsSync(new URL(`${n}.glb`, folder)));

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
    const c = todo.pop()!, i = c % nx, j = ((c / nx) | 0) % ny, k = (c / (nx * ny)) | 0, go = (n: number) => { if (!got[n] && gap[n] > room) { got[n] = 1; todo.push(n); } };
    if (i > 0) go(c - 1); if (i < nx - 1) go(c + 1); if (j > 0) go(c - nx); if (j < ny - 1) go(c + nx); if (k > 0) go(c - nx * ny); if (k < nz - 1) go(c + nx * ny);
  }
  return got;
}
async function gridOf(kind: CarView['kind']): Promise<Grid> {
  const g = await parseGltf(files, `${kind}.glb`), tris: number[][] = [], lo = [9, 0, 9], hi = [-9, -9, -9];
  for (const n of g.nodes) if (n.mesh >= 0 && (n.name === `${kind}_LOD0` || n.name.startsWith('wheel'))) for (const p of g.meshes[n.mesh].prims) {
    const P = p.attrs.POSITION.data; for (let i = 0; i < p.indices.length; i += 3) tris.push([0, 1, 2].flatMap(k => [0, 1, 2].map(a => { const v = P[p.indices[i + k] * 3 + a] + n.t[a]; lo[a] = Math.min(lo[a], v); hi[a] = Math.max(hi[a], v); return v; })));
  }
  const x0 = lo[0] - MARGIN, z0 = lo[2] - MARGIN, nx = Math.ceil((hi[0] + MARGIN - x0) / CELL), ny = Math.ceil((hi[1] + MARGIN) / CELL), nz = Math.ceil((hi[2] + MARGIN - z0) / CELL), size = [nx, ny, nz] as const, cell = new Uint8Array(nx * ny * nz), plan = new Uint8Array(nx * nz);
  for (const t of tris) {
    const side = (a: number, b: number) => Math.hypot(t[a] - t[b], t[a + 1] - t[b + 1], t[a + 2] - t[b + 2]), m = Math.max(1, Math.ceil(Math.max(side(0, 3), side(3, 6), side(6, 0)) / (CELL * 0.45)));
    for (let a = 0; a <= m; a++) for (let b = 0; a + b <= m; b++) {
      const u = a / m, v = b / m, w = 1 - u - v, y = t[1] * w + t[4] * u + t[7] * v, i = Math.floor((t[0] * w + t[3] * u + t[6] * v - x0) / CELL), j = Math.max(0, Math.floor(y / CELL)), k = Math.floor((t[2] * w + t[5] * u + t[8] * v - z0) / CELL);
      cell[(k * ny + j) * nx + i] = 1; if (y < 0.62) plan[k * nx + i] = 1;
    }
  }
  // the models are open below: within the outline of sills, bumpers and wheels the car reaches down to the road
  const flat = [nx, 1, nz] as const, open = distance(flood(distance(plan, 1, flat), CRACK, flat), 1, flat); for (let c = 0; c < nx * nz; c++) if (open[c] > CRACK) for (let j = 0; j * CELL < 0.23; j++) cell[(((c / nx) | 0) * ny + j) * nx + c % nx] = 1;
  const near = distance(flood(distance(cell, 1, size), CRACK, size), 1, size), air = Uint8Array.from(near, (d, c) => (d <= CRACK && !cell[c] ? 1 : 0));
  return { nx, ny, nz, x0, z0, deep: distance(air, 1, size).map(d => Math.max(0, (d - 0.5) * CELL)) };
}
let grids: Record<CarView['kind'], Grid> | null = null;

/** How many metres a point of the world is inside car c as it is drawn, 0 outside. Good to about 2 cm. */
export function deepIn(c: CarView, x: number, y: number, z: number): number {
  const g = grids![c.kind], dx = x - c.x, dy = y - c.y, dz = z - c.z, sy = Math.sin(c.yaw), cy = Math.cos(c.yaw), x1 = cy * dx - sy * dz, z1 = sy * dx + cy * dz, sp = Math.sin(c.pitch), cp = Math.cos(c.pitch), y2 = cp * dy - sp * z1, sr = Math.sin(c.roll), cr = Math.cos(c.roll);
  const i = Math.floor((cr * x1 + sr * y2 - g.x0) / CELL), j = Math.max(0, Math.floor((cr * y2 - sr * x1) / CELL)), k = Math.floor((sp * dy + cp * z1 - g.z0) / CELL);
  return i < 0 || k < 0 || i >= g.nx || j >= g.ny || k >= g.nz ? 0 : g.deep[(k * g.ny + j) * g.nx + i];
}

/* ---------- riders ---------- */

const store = new Map<string, Gltf>();
export async function load(): Promise<void> {
  if (grids) return; for (const n of RIDERS) store.set(n, await parseGltf(files, `${n}.glb`)); grids = { wagon: await gridOf('wagon'), van: await gridOf('van'), pickup: await gridOf('pickup') };
}
export type Person = Omit<RiderView, 'look' | 'up'> & { who: number; gear: GearId; up?: RiderView['up'] };
export type Stage = ReturnType<typeof createStage>;
/** Draws riders as the game does, cars at their side included, and keeps what went to the scene. */
export function createStage(track?: Road) {
  const models = new Map<string, unknown>(), drawn = new Map<string, { skin: SkinDraw; parts: { model: string; m: Float32Array }[] }>(); let list: { skin: SkinDraw; parts: { model: string; m: Float32Array }[] }[] = [];
  for (const [n, g] of store) for (const o of g.nodes) if (o.mesh >= 0) {
    const min = [9, 9, 9], max = [-9, -9, -9]; for (const p of g.meshes[o.mesh].prims) { const P = p.attrs.POSITION.data; for (let i = 0; i < P.length; i++) { min[i % 3] = Math.min(min[i % 3], P[i]); max[i % 3] = Math.max(max[i % 3], P[i]); } } models.set(/^(.+?)_LOD\d$/.exec(o.name)?.[1] ?? `${n}/${o.name}`, { pivot: o.t, min, max });
  }
  const riders = createRiders({ lib: { gltf: store, models }, scene: { addSkinned: (skin: SkinDraw) => list.push({ skin, parts: [] }), add: (p: { model: string; m: Float32Array }) => list[list.length - 1].parts.push(p) }, need: (f: string) => store.has(f) } as unknown as Shared, true)!; let time = 0;
  const ground = (x: number, z: number, s: number) => { if (!track) return 0; const p = track.project(x, z, s); return track.surfaceY(p.s, p.d); }, road = (s: RiderNetState): RiderView['up'] => { if (!track) return [0, 1, 0]; const r = track.at(s.s); return [r.nx, r.ny, r.nz]; };
  const mesh = (model: string, lod: number) => { const g = store.get(model) ?? [...store.values()].find(q => q.nodes.some(n => n.name.startsWith(`${model}_LOD`))) ?? store.get(model.split('/')[0])!; return g.meshes[(g.nodes.find(n => n.name === `${model}_LOD${lod}` && n.mesh >= 0) ?? g.nodes.find(n => n.name === `${model}_LOD0`) ?? g.nodes.find(n => n.name === model.split('/')[1]))!.mesh].prims; };
  return {
    riders,
    draw(people: readonly Person[], dt: number, cars: readonly CarView[]): void {
      list = []; drawn.clear(); time += dt; const e = people[0]?.state; if (!e) return; const views = people.map(p => ({ ...p, look: { ...usualLook(p.who), gear: p.gear }, up: p.up ?? road(p.state) }));
      riders.draw(views, dt, time, [e.x, e.y + 1.4, e.z + 3], ground, cars); views.forEach((v, i) => drawn.set(v.id, list[i]));
    },
    /** Every vertex drawn of somebody, in the world; `arm`: it belongs to an arm or a hand. */
    each(id: string, fn: (x: number, y: number, z: number, arm: boolean) => void): void {
      const { skin, parts } = drawn.get(id)!, m = skin.joints, g = store.get(skin.model)!, arms = g.skins[0].joints.map(j => /^(upperarm|lowerarm|hand|thumb|index|middle|ring|pinky)/.test(g.nodes[j].name));
      for (const p of mesh(skin.model, 1)) {
        const P = p.attrs.POSITION.data, J = p.attrs.JOINTS_0?.data, W = p.attrs.WEIGHTS_0?.data; if (!J || !W) continue; const one = W instanceof Float32Array ? 1 : W instanceof Uint8Array ? 255 : 65535;
        for (let i = 0; i < p.attrs.POSITION.count; i++) {
          const a = P[i * 3], b = P[i * 3 + 1], c = P[i * 3 + 2]; let x = 0, y = 0, z = 0, most = 0, bone = 0;
          for (let k = 0; k < 4; k++) { const w = W[i * 4 + k] / one; if (!w) continue; const j = J[i * 4 + k], o = j * 12; if (w > most) { most = w; bone = j; } x += w * (m[o] * a + m[o + 1] * b + m[o + 2] * c + m[o + 3]); y += w * (m[o + 4] * a + m[o + 5] * b + m[o + 6] * c + m[o + 7]); z += w * (m[o + 8] * a + m[o + 9] * b + m[o + 10] * c + m[o + 11]); }
          fn(x, y, z, arms[bone]);
        }
      }
      for (const q of parts) { const n = q.m; for (const p of mesh(q.model, 1)) { const P = p.attrs.POSITION.data; for (let i = 0; i < P.length; i += 3) fn(n[0] * P[i] + n[4] * P[i + 1] + n[8] * P[i + 2] + n[12], n[1] * P[i] + n[5] * P[i + 1] + n[9] * P[i + 2] + n[13], n[2] * P[i] + n[6] * P[i + 1] + n[10] * P[i + 2] + n[14], false); } }
    },
    /** How deep the deepest vertex of somebody is inside any of the cars: arms, and all the rest of him with his board. */
    inside(id: string, at: { x: number; z: number }, cars: readonly CarView[]): { body: number; arms: number } {
      const near = cars.filter(c => Math.hypot(c.x - at.x, c.z - at.z) < 5.5), out = { body: 0, arms: 0 }; if (near.length) this.each(id, (x, y, z, arm) => { for (const c of near) { const d = deepIn(c, x, y, z); if (arm) out.arms = Math.max(out.arms, d); else out.body = Math.max(out.body, d); } }); return out;
    },
  };
}
export const stateOf = (o: Partial<RiderState>): RiderState => ({ t: 0, x: 0, y: 0, z: 0, vx: 0, vy: 0, vz: 0, yaw: 0, board: 0, lean: 0, crouch: 0, slide: 0, steer: 0, s: 0, flags: 0, score: 0, speed: 0, d: 0, nx: 0, ny: 1, nz: 0, grounded: true, surface: 'asphalt', hand: 0, handX: 0, handY: 0, handZ: 0, push: -1, brake: 0, bump: 0, draft: 0, wobble: 0, crash: null, ...o });
