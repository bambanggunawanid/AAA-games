/** Cameras on the real road and everything that stands beside it, for tests of what is chosen and planted. */
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import type { Kind } from '../../src/engine/gl/cull.ts';
import { frustumPlanes, m4, quat, rng, v3, type Mat4, type V3 } from '../../src/engine/math.ts';
import { type InstanceFile, joinInstances, squares } from '../../src/engine/scene.ts';
import { real } from '../game/world.ts';

const world = join(import.meta.dirname, '../../public/assets/world'), read = (n: string) => JSON.parse(readFileSync(join(world, n), 'utf8')) as InstanceFile;
/** All things with made-up models: sizes, levels and reaches of every sort. */
export function things(): { kinds: Kind[]; sizes: Float32Array; kindOf: Uint32Array; n: number } {
  const f = joinInstances([read('instances.json'), read('dress.json')]), n = f.count, sizes = new Float32Array(n * 12), kindOf = new Uint32Array(n), rnd = rng(5), own: number[][] = f.types.map(() => []);
  for (let i = 0; i < n; i++) { const q = quat.norm(f.quat.slice(i * 4, i * 4 + 4)); sizes.set([f.pos[i * 3] / 100, f.pos[i * 3 + 1] / 100, f.pos[i * 3 + 2] / 100, f.scale[i] / 1000, ...q, 0, f.type[i], rnd(), 0], i * 12); kindOf[i] = f.type[i]; own[f.type[i]].push(i); }
  const kinds = f.types.map((name, k): Kind => {
    const big = /^(oak|cypress|pine|euca|palm|cliff|barn|farm|light|turbine|bridge)/.test(name), radius = big ? 3 + rnd() * 9 : 0.3 + rnd() * 1.5, center = [rnd() - 0.5, radius * 0.7, rnd() - 0.5], levels = 1 + Math.floor(rnd() * 4), last = big ? 9000 : 60 + rnd() * 900, a = 5 + rnd() * 20, lod = [1e9, 1e9, 1e9, last], r = [a, a * 3, a * 9]; for (let i = 0; i < levels - 1; i++) lod[i] = r[i];
    return { center, radius, lod, levels, casts: rnd() < 0.85, small: !big && rnd() < 0.5, stretch: rnd() < 0.5 ? 1.05 : 1.1, ...squares(own[k], sizes, radius + Math.hypot(...center)) };
  });
  return { kinds, sizes, kindOf, n };
}
export interface Shot { planes: Float32Array; boxes: Mat4[]; eye: V3; scale: number }
/** What the engine hands over for a camera behind a place on the road; the shadow boxes as in `fitBox` of engine.ts. */
export function shot(s: number, look = 0, fov = 0.95): Shot {
  const a = real!.at(s), b = real!.at(s + 14), eye: V3 = [a.x, a.y + 1.9, a.z], to = v3.sub([b.x, b.y + 0.9, b.z], eye), c = Math.cos(look), d = Math.sin(look), dir = v3.norm([to[0] * c + to[2] * d, to[1], to[2] * c - to[0] * d]), at = v3.add(eye, dir);
  const proj = m4.perspective(m4.make(), fov, 16 / 9, 0.08), view = m4.look(m4.make(), eye, at, 0), planes = new Float32Array(24); frustumPlanes(m4.mul(m4.make(), proj, view), planes); const sun = v3.norm([-0.95, 0.0958, 0.309]), right = v3.norm(v3.cross([0, 1, 0], sun)), up = v3.cross(sun, right), BOX = 900;
  const boxes = [8, 34].map((far, i) => { const r = far * (i ? 0.8 : 0.9), m = v3.mad(eye, dir, far * 0.55), o = v3.add(v3.add(v3.mul(right, v3.dot(m, right)), v3.mul(up, v3.dot(m, up))), v3.mul(sun, v3.dot(m, sun) + BOX / 2)); return Float32Array.from([right[0] / r, up[0] / r, -sun[0] / BOX, 0, right[1] / r, up[1] / r, -sun[1] / BOX, 0, right[2] / r, up[2] / r, -sun[2] / BOX, 0, -v3.dot(right, o) / r, -v3.dot(up, o) / r, v3.dot(sun, o) / BOX, 1]); });
  return { planes, boxes, eye, scale: 0.56 * 0.577 / Math.tan(fov / 2) };
}
export const onRoad = !!real && existsSync(join(world, 'dress.json'));
