/** Pictures of a falling body without a browser: a hit from the test harness (tests/game/falls.ts), drawn in software with the real character and car, several moments on one sheet, in about three seconds.
 *
 *    node tools/falls.ts sheet.png [--road] [--seed 1] [--hit 0] [--at 0,0.1,0.3,...] [--eye 5.5,1.4,3]
 *
 *  --road takes the real road and its traffic instead of an even one, --hit the number of the hit in the list that this seed gives (the tests name it when something is wrong with it), --at the seconds,
 *  --eye where the camera is, seen from him: metres to the right, up and back up the road. Prints what was measured. The left limbs are light, the right ones dark. For the look of a fall in the
 *  game itself, with camera and light, take pictures of the game. */
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import sharp from 'sharp';
import { parseGltf, type Files } from '../src/engine/files.ts';
import { quat, v3, type Quat, type V3 } from '../src/engine/math.ts';
import { makeWorld } from '../src/engine/skeleton.ts';
import { newPose, PARTS } from '../src/game/body.ts';
import { frameOf } from '../src/game/shapes.ts';
import type { CarView } from '../src/game/types.ts';
import { carShapes, hitCases, people, realRoad, run, skinned, trafficCases, type Case } from '../tests/game/falls.ts';

const args = process.argv.slice(2), option = (name: string, none: string) => { const i = args.indexOf(`--${name}`); return i < 0 ? none : args[i + 1]; }, numbers = (s: string) => s.split(',').map(Number);
const file = args.find((a, i) => !a.startsWith('--') && (i === 0 || !/^--(seed|hit|at|eye)$/.test(args[i - 1]))) ?? 'falls.png', seed = +option('seed', '1'), n = +option('hit', '0');
const at = numbers(option('at', '0,0.03,0.07,0.1,0.15,0.2,0.3,0.45,0.6,0.8,1,1.25,1.5,1.9,2.4,3')), eye = numbers(option('eye', '5.5,1.4,3')), WIDE = 400, HIGH = 330, ACROSS = 5, FOV = 42;
type Tint = readonly [number, number, number];
interface Mesh { p: Float32Array; i: ArrayLike<number>; tint: (vertex: number) => Tint }

/** One picture: triangles with a depth buffer and one lamp. */
class View {
  rgb = new Uint8Array(WIDE * HIGH * 3); far = new Float32Array(WIDE * HIGH).fill(1e9); eye: V3; f: V3; r: V3; u: V3; k = HIGH / 2 / Math.tan(FOV * Math.PI / 360);
  constructor(from: V3, to: V3) {
    this.eye = from; this.f = v3.norm(v3.sub(to, from)); this.r = v3.norm(v3.cross(this.f, [0, 1, 0])); this.u = v3.cross(this.r, this.f);
    for (let i = 0; i < WIDE * HIGH; i++) { const y = Math.floor(i / WIDE) / HIGH; this.rgb.set([205 - 40 * y, 215 - 35 * y, 228 - 30 * y], i * 3); }
  }
  triangle(a: V3, b: V3, c: V3, tint: Tint, flat = 0): void {
    const seen = (p: V3): V3 => { const d = v3.sub(p, this.eye), z = v3.dot(d, this.f); return [WIDE / 2 + v3.dot(d, this.r) / z * this.k, HIGH / 2 - v3.dot(d, this.u) / z * this.k, z]; }, A = seen(a), B = seen(b), C = seen(c);
    if (Math.min(A[2], B[2], C[2]) < 0.15) return; const D = (B[0] - A[0]) * (C[1] - A[1]) - (B[1] - A[1]) * (C[0] - A[0]); if (Math.abs(D) < 1e-9) return;
    const x0 = Math.max(0, Math.floor(Math.min(A[0], B[0], C[0]))), x1 = Math.min(WIDE - 1, Math.ceil(Math.max(A[0], B[0], C[0]))), y0 = Math.max(0, Math.floor(Math.min(A[1], B[1], C[1]))),
      y1 = Math.min(HIGH - 1, Math.ceil(Math.max(A[1], B[1], C[1])));
    const m = v3.norm(v3.cross(v3.sub(b, a), v3.sub(c, a))), side = v3.dot(m, this.f) > 0 ? -1 : 1, light = flat || 0.5 + 0.55 * Math.max(0, v3.dot(m, [0.45, 0.8, -0.4]) * side) + 0.1 * m[1] * side;
    for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
      const px = x + 0.5 - A[0], py = y + 0.5 - A[1], s = (px * (C[1] - A[1]) - py * (C[0] - A[0])) / D, t = ((B[0] - A[0]) * py - (B[1] - A[1]) * px) / D; if (s < 0 || t < 0 || s + t > 1) continue;
      const z = 1 / ((1 - s - t) / A[2] + s / B[2] + t / C[2]), o = y * WIDE + x; if (z >= this.far[o]) continue; this.far[o] = z; for (let k = 0; k < 3; k++) this.rgb[o * 3 + k] = Math.min(255, tint[k] * light);
    }
  }
  /** `frame`: three axes and the origin. */
  mesh(m: Mesh, frame?: ArrayLike<number>): void {
    const point = (i: number): V3 => { const x = m.p[i * 3], y = m.p[i * 3 + 1], z = m.p[i * 3 + 2]; return frame ? [0, 1, 2].map(c => frame[c] * x + frame[3 + c] * y + frame[6 + c] * z + frame[9 + c]) as unknown as V3 : [x, y, z]; };
    for (let i = 0; i < m.i.length; i += 3) this.triangle(point(m.i[i]), point(m.i[i + 1]), point(m.i[i + 2]), m.tint(m.i[i]));
  }
  ground(c: Case, to: V3): void {
    const h = c.ground, x0 = Math.floor(to[0]) - 16, z0 = Math.floor(to[2]) - 16;
    for (let x = x0; x < x0 + 32; x++) for (let z = z0; z < z0 + 32; z++) {
      const k = (x + z) & 1 ? 112 : 122, tint: Tint = [k, k, k + 4], p = (a: number, b: number): V3 => [x + a, h(x + a, z + b), z + b]; this.triangle(p(0, 0), p(1, 0), p(1, 1), tint, 1); this.triangle(p(0, 0), p(1, 1), p(0, 1), tint, 1);
    }
  }
}

const assets = join(import.meta.dirname, '../public/assets'), files = { bytes: async (p: string) => { const b = readFileSync(join(assets, p)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); } } as unknown as Files;
/** All that stands still in a model, in its finest level. */
async function still(name: string, tint: Tint): Promise<Mesh[]> {
  const g = await parseGltf(files, `models/${name}.glb`); return g.nodes.filter(o => o.mesh >= 0 && !/LOD[1-9]/.test(o.name)).flatMap(o => g.meshes[o.mesh].prims.map(q => {
    const p = Float32Array.from(q.attrs.POSITION.data, (v, i) => v + o.t[i % 3]), dark = /glass/i.test(g.materials[q.material]?.name ?? ''); return { p, i: q.indices, tint: () => (dark ? [60, 75, 90] : tint) as Tint };
  }));
}
const tintOf = (bone: string): Tint => (/head|neck|hair/.test(bone) ? [235, 190, 60] : /spine|clavicle/.test(bone) ? [205, 95, 40] : /pelvis/.test(bone) ? [70, 75, 95] : /thigh|calf|foot|ball/.test(bone)
  ? (bone.endsWith('_l') ? [70, 160, 80] : [35, 95, 55])
  : bone.endsWith('_l') ? [60, 140, 220] : [30, 70, 130]);

if (!existsSync(join(assets, 'world/cars.png'))) throw new Error('no models here; the shapes of the cars come from tools/bake-cars.mjs');
const crowd = await people(), shapes = await carShapes(), c: Case & { note: string } = args.includes('--road') ? trafficCases(await realRoad(), crowd, shapes, n + 1, seed)[n] : hitCases(crowd, shapes, n + 1, seed)[n];
const { who } = c, w = makeWorld(who.rig), g = await parseGltf(files, `models/${who.name}.glb`), prims = g.meshes[g.nodes.find(o => o.skin >= 0 && o.name.endsWith('LOD0'))!.mesh].prims, cars = new Map<string, Mesh[]>(),
  board = await still('board', [225, 150, 50]);
for (const k of ['wagon', 'van', 'pickup']) cars.set(k, await still(k, [150, 165, 190]));
c.place.look(c.at.root[12], c.at.root[14]); const { tx, tz } = c.place, tiles: { rgb: Uint8Array; text: string }[] = [], pose = newPose(), frame = new Float64Array(12);
const report = run({ ...c, every: (fall, ms, i) => {
  if (!at.some(t => Math.abs(t - i / 120) < 0.0042) && fall.still < 0.4) return; fall.pose(1, pose); const o: V3 = [pose.p[0], pose.p[1], pose.p[2]], from: V3 = [o[0] - tz * eye[0] - tx * eye[2], o[1] + eye[1], o[2] + tx * eye[0] - tz * eye[2]];
  from[1] = Math.max(from[1], c.ground(from[0], from[2]) + 0.4); const v = new View(from, o); v.ground(c, o); who.link.bones(pose, o, w);
  skinned(who, w, o).forEach((p, k) => { const s = who.skin[k], tints = Array.from({ length: p.length / 3 }, (_, q) => {
    let m = 0; for (let a = 1; a < 4; a++) if (s.share[q * 4 + a] > s.share[q * 4 + m]) m = a; return tintOf(who.rig.names[s.bone[q * 4 + m]]); }); v.mesh({ p, i: prims[k].indices, tint: q => tints[q] }); });
  const T = c.place.traffic;
  if (T) for (let k = 0; k < T.count; k++) { const car = {} as CarView; if (T.where(k, ms) >= 0 && T.pose(k, ms, car) && Math.hypot(car.x - o[0], car.z - o[2]) < 40) for (const m of cars.get(car.kind)!) v.mesh(m, frameOf(car, frame)); }
  const b = PARTS * 4, q: Quat = [pose.q[b], pose.q[b + 1], pose.q[b + 2], pose.q[b + 3]], axes = ([[1, 0, 0], [0, 1, 0], [0, 0, 1]] as V3[]).flatMap(a => quat.rot(q, a));
  for (const m of board) v.mesh(m, [...axes, pose.p[PARTS * 3], pose.p[PARTS * 3 + 1], pose.p[PARTS * 3 + 2]]);
  tiles.push({ rgb: v.rgb, text: `${(i / 120).toFixed(2)} s   ${Math.hypot(...fall.vel).toFixed(1)} m/s   ${fall.high.toFixed(1)} m high` });
} }, shapes);
const label = (t: string) => Buffer.from(`<svg xmlns="http://www.w3.org/2000/svg" width="${WIDE}" height="${HIGH}"><rect width="${WIDE}" height="20" fill="#fff" opacity="0.7"/><text x="6" y="15" font-size="13" font-family="sans-serif">${t}</text></svg>`);
const parts = await Promise.all(tiles.map(async ({ rgb, text },
  i) => ({ input: await sharp(rgb, { raw: { width: WIDE, height: HIGH, channels: 3 } }).composite([{ input: label(text) }]).png().toBuffer(), left: i % ACROSS * WIDE, top: Math.floor(i / ACROSS) * HIGH })));
await sharp({ create: { width: ACROSS * WIDE, height: Math.ceil(tiles.length / ACROSS) * HIGH, channels: 3, background: '#fff' } }).composite(parts).png().toFile(file);
const cm = (v: number) => `${(v * 100).toFixed(1)} cm`;
console.log(`${c.note}\n${report.hit ? `hit with ${report.hit.hard.toFixed(1)} m/s, ${report.hit.way}` : 'not hit hard'}: ${report.high.toFixed(1)} m high, ${report.far.toFixed(1)} m far, lies still after ${report.rest.toFixed(1)} s`);
console.log(`deepest in the car ${cm(report.car)}, in the ground ${cm(report.ground)}, in a thing ${cm(report.thing)}, the board ${cm(report.board)}; joints open by ${cm(report.gap)} and ${(report.strain * 57.3).toFixed(0)} degrees too far\n${file}`);
